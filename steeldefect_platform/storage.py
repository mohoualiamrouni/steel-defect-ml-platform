"""One storage interface for the data contract's tables: Spark and Delta on Databricks,
SQLite and Parquet on a laptop and in the CI.

A job reaches its tables through a :class:`Store` and nothing else: create a table from the
contract's DDL, add the columns an older table lacks, read its columns, run a query, append
rows, merge rows by key, replace the rows of a whole (a plan's pieces), register a temporary
relation, write and read embeddings. A job that receives a SparkSession wraps it with
:func:`as_store`, so the Databricks entry points do not change.

The SQL a job runs through :meth:`Store.query` is written once. Spark SQL and SQLite both
read named parameters (``:name``), and the queries keep to what both dialects share: joins,
aggregates, ``IN`` lists, ``IS NULL``.

On SQLite the contract's tables live in the database file ``steeldefect.sqlite``, attached
as the schema ``steeldefect``, so that their names (``steeldefect.coils``) are the same as
on Databricks. Each value is checked against its column's type before it is written, as
Spark checks a DataFrame against its schema: a TIMESTAMP column takes a datetime (stored as
ISO 8601 text, in UTC), an INT column an integer, a STRING column a string. An ARRAY
column (the OBT's embedding) is not stored in SQLite: the embeddings are Parquet files, one
per model, beside the database, and a read returns the vectors of one model only.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import math
import numbers
import sqlite3
from pathlib import Path, PurePath
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd

from steeldefect_platform.obt_schema import (
    COMPANION_DDL, OBT_DDL, OBT_TABLE, not_null_columns, table_columns,
)

#: The Spark SQL types of the contract and the SQLite type each is stored as.
SQLITE_TYPES = {"STRING": "TEXT", "INT": "INTEGER", "BIGINT": "INTEGER", "DOUBLE": "REAL",
                "FLOAT": "REAL", "BOOLEAN": "INTEGER", "TIMESTAMP": "TEXT", "DATE": "TEXT"}
SCHEMA = "steeldefect"


class Store(Protocol):
    """What a job may do with the contract's tables."""

    def create_table(self, table: str) -> None:
        """Create ``table`` from the contract's DDL, unless it exists."""

    def has_table(self, table: str) -> bool:
        """Whether ``table`` exists."""

    def columns(self, table: str) -> List[str]:
        """The column names of an existing table."""

    def add_columns(self, table: str, columns: Sequence[Tuple[str, str]]) -> None:
        """Add ``(name, type)`` columns to an existing table; its rows keep NULL there."""

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Run a query with named parameters (``:name``) and return its rows."""

    def append(self, table: str, rows: Sequence[Dict[str, Any]]) -> None:
        """Append rows, each a mapping from column to value, with the table's types."""

    def merge(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        """Write rows by key: a row replaces the table's row with the same key, if any."""

    def replace(self, table: str, column: str, values: Sequence[Any],
                rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        """Make ``rows`` the table's only rows whose ``column``, a part of the key, is one of
        ``values``, in one step: the pieces of a plan made again replace those it had, however
        many they were."""

    def update(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        """Set, in the table's row with each row's key, the columns the row carries and no
        other. Every row carries the same columns; a key the table lacks raises, and nothing
        is written."""

    def temp_view(self, name: str, rows: Sequence[Tuple], schema: str) -> None:
        """Register ``rows`` as the temporary relation ``name`` (``schema``: Spark DDL)."""

    def write_embeddings(self, model_uri: str, segmentation_ids: Sequence[str],
                         vectors: np.ndarray) -> None:
        """Store one model's embedding of each segmentation."""

    def read_embeddings(self, model_uri: Optional[str] = None,
                        segmentation_ids: Optional[Sequence[str]] = None
                        ) -> Tuple[List[str], np.ndarray, str]:
        """``(ids, vectors, model_uri)`` of one model's embeddings; several models raise."""

    def embedding_models(self) -> List[str]:
        """The URIs of the models whose embeddings the store holds."""


def _native(value: Any) -> Any:
    """A numpy scalar as the Python value it holds; anything else as it is."""
    return value.item() if isinstance(value, np.generic) else value


def _check_keys(rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
    """Raise unless every row has a key of its own."""
    held = [tuple(_native(row.get(k)) for k in keys) for row in rows]
    if any(None in key for key in held):
        raise ValueError(f"a row has no value for the key {list(keys)}")
    if len(set(held)) != len(held):
        raise ValueError(f"two rows share a key {list(keys)}")


def _whole(column: str, values: Sequence[Any], rows: Sequence[Dict[str, Any]],
           keys: Sequence[str]) -> List[Any]:
    """The values whose rows a replacement writes; raise if it writes a row of another one, or if
    a row that stays could share the key of a new one."""
    if column not in keys:
        raise ValueError(f"{column} is not part of the key {list(keys)}: a row that stays could "
                         f"share the key of a new one")
    values = sorted({_native(v) for v in values})
    others = {_native(row.get(column)) for row in rows} - set(values)
    if others:
        raise ValueError(f"a row of the replacement has a {column} that is not replaced, e.g. "
                         f"{sorted(map(str, others))[0]!r}")
    _check_keys(rows, keys)
    return values


def _update_columns(rows: Sequence[Dict[str, Any]], keys: Sequence[str]
                    ) -> Tuple[List[str], List[str]]:
    """The columns an update's rows carry, and those it sets (all but the key)."""
    if not keys:
        raise ValueError("an update needs a key")
    columns = list(rows[0])
    if any(set(row) != set(columns) for row in rows):
        raise ValueError("every row of an update carries the same columns")
    missing = [k for k in keys if k not in columns]
    if missing:
        raise ValueError(f"the rows of an update carry no value for the key {missing}")
    sets = [c for c in columns if c not in keys]
    if not sets:
        raise ValueError("an update sets at least one column")
    return columns, sets


def as_store(target: Any) -> "Store":
    """``target`` if it is a :class:`SQLiteStore` or a :class:`SparkStore`, else a
    :class:`SparkStore` around it (a SparkSession)."""
    return target if isinstance(target, (SQLiteStore, SparkStore)) else SparkStore(target)


def one_embedding_space(model_uris: Sequence[Optional[str]], dims: Sequence[Optional[int]],
                        lengths: Sequence[int]) -> str:
    """The one model URI of a set of embeddings; raise if they mix models or dimensions.

    Each row's vector must have the dimension that its row declares, and all rows the same
    URI and dimension: vectors of two models are not comparable, whatever their sizes.
    """
    if any(u is None or (isinstance(u, float) and math.isnan(u)) for u in model_uris):
        raise ValueError("an embedding has no model URI")
    uris = sorted({str(u) for u in model_uris})
    if len(uris) != 1:
        raise ValueError(f"one embedding space per read: these rows come from {len(uris)} "
                         f"models {uris}; select one with model_uri")
    if any(d is None or (isinstance(d, float) and math.isnan(d)) for d in dims):
        raise ValueError(f"an embedding of {uris[0]} declares no dimension")
    declared = {int(d) for d in dims}
    if len(declared) > 1:
        raise ValueError(f"the embeddings of {uris[0]} declare dimensions {sorted(declared)}")
    if declared and set(lengths) != declared:
        raise ValueError(f"the embeddings of {uris[0]} declare dimension {declared.pop()} but "
                         f"have lengths {sorted(set(lengths))}")
    return uris[0]


def _parse_schema(schema: str) -> List[Tuple[str, str]]:
    """``"a STRING, b INT"`` as ``[("a", "STRING"), ("b", "INT")]``."""
    return [tuple(part.split(None, 1)) for part in (p.strip() for p in schema.split(","))]


# ---------------------------------------------------------------------------
# SQLite and Parquet
# ---------------------------------------------------------------------------

def _sqlite_value(value: Any, kind: str, column: str) -> Any:
    """``value`` as SQLite stores it in a column of Spark type ``kind``; raise on a value
    that Spark's schema check would refuse."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    kind = kind.upper()
    if kind == "STRING":
        if not isinstance(value, str):
            raise TypeError(f"{column} is STRING: {value!r} is a {type(value).__name__}")
        return value
    if kind in ("INT", "BIGINT"):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{column} is {kind}: {value!r} is a {type(value).__name__}")
        return int(value)
    if kind in ("DOUBLE", "FLOAT"):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{column} is {kind}: {value!r} is a {type(value).__name__}")
        value = float(value)
        return None if math.isnan(value) else value      # SQLite stores NaN as NULL
    if kind == "BOOLEAN":
        if not isinstance(value, bool):
            raise TypeError(f"{column} is BOOLEAN: {value!r} is a {type(value).__name__}")
        return int(value)
    if kind == "TIMESTAMP":
        if not isinstance(value, _dt.datetime):
            raise TypeError(f"{column} is TIMESTAMP: {value!r} is a {type(value).__name__}, "
                            f"not a datetime")
        if value.tzinfo is None:
            raise ValueError(f"{column} is TIMESTAMP: {value!r} has no time zone")
        return value.astimezone(_dt.timezone.utc).isoformat()
    if kind == "DATE":
        if not isinstance(value, _dt.date) or isinstance(value, _dt.datetime):
            raise TypeError(f"{column} is DATE: {value!r} is a {type(value).__name__}")
        return value.isoformat()
    raise TypeError(f"{column}: type {kind} has no SQLite column")


def time_zone(store: Any) -> Optional[str]:
    """The time zone of the times that a store reads back without one: that of a Spark session.
    None for SQLite, whose times say theirs."""
    spark = getattr(store, "spark", None)
    return None if spark is None else spark.conf.get("spark.sql.session.timeZone")


def in_utc(value: Any, zone: Optional[str] = None) -> Optional[pd.Timestamp]:
    """A time read back from either store, in UTC; None for NULL. SQLite returns text with its UTC
    offset; Spark returns a naive Timestamp in its session's time zone (``zone``). In the hour that
    the end of summer time repeats, such a Timestamp is that of two times, and the earlier one is
    returned: a session in UTC tells them apart."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(zone or "UTC", ambiguous=True)
    return stamp.tz_convert("UTC")


def read_only_address(path: PurePath) -> str:
    """The address at which SQLite opens a file to read it only. It takes no server there: that of a
    Windows share goes into the path."""
    address = path.as_uri()
    if not address.startswith("file:///"):
        address = address.replace("file://", "file:////", 1)
    return f"{address}?mode=ro"


class SQLiteStore:
    """The contract's tables in SQLite, their embeddings in Parquet, under one folder."""

    def __init__(self, root: Any, read_only: bool = False):
        """``read_only`` opens a store that exists: nothing can be written to it, and no folder is
        made."""
        self.root, self.read_only = Path(root), read_only
        held = self.root / f"{SCHEMA}.sqlite"
        if not read_only:
            (self.root / "embeddings").mkdir(parents=True, exist_ok=True)
        # The tables live in steeldefect.sqlite; the main database, in memory, holds only
        # the temporary relations of the session.
        self.db = sqlite3.connect(":memory:", uri=read_only)
        self.db.execute("ATTACH DATABASE ? AS " + SCHEMA,
                        (read_only_address(held.absolute()) if read_only else str(held),))

    def close(self) -> None:
        self.db.close()

    # -- tables ---------------------------------------------------------------
    def _split(self, table: str) -> Tuple[str, str]:
        schema, _, name = table.rpartition(".")
        if schema != SCHEMA:
            raise ValueError(f"{table} is not a table of the {SCHEMA} schema")
        return schema, name

    def _stored_columns(self, table: str) -> List[Tuple[str, str]]:
        """The table's DDL columns that SQLite stores (all but the ARRAY ones)."""
        return [(n, k) for n, k in table_columns(table) if not k.upper().startswith("ARRAY")]

    def create_table(self, table: str) -> None:
        if table != OBT_TABLE and table not in COMPANION_DDL:
            raise KeyError(f"{table} is not a table of the contract")
        required = set(not_null_columns(table))
        columns = ", ".join(f"{name} {SQLITE_TYPES[kind.upper()]}"
                            f"{' NOT NULL' if name in required else ''}"
                            for name, kind in self._stored_columns(table))
        self.db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({columns})")
        self.db.commit()

    def has_table(self, table: str) -> bool:
        schema, name = self._split(table)
        return bool(self.db.execute(f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table'"
                                    f" AND name = ?", (name,)).fetchall())

    def columns(self, table: str) -> List[str]:
        schema, name = self._split(table)
        found = [row[1] for row in self.db.execute(f"PRAGMA {schema}.table_info({name})")]
        if not found:
            raise KeyError(f"{table} does not exist")
        return found

    def add_columns(self, table: str, columns: Sequence[Tuple[str, str]]) -> None:
        for name, kind in columns:
            if not kind.upper().startswith("ARRAY"):              # not stored here: see above
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name}"
                                f" {SQLITE_TYPES[kind.upper()]}")
        self.db.commit()

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.db, params=dict(params or {}))

    def _rows(self, table: str, rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[tuple]]:
        """The column names a write fills and its values, checked against their types."""
        kinds = dict(table_columns(table))
        stored = [name for name, _ in self._stored_columns(table)]
        unknown = sorted({key for row in rows for key in row} - set(kinds))
        if unknown:
            raise ValueError(f"{table} has no column {unknown}")
        arrays = sorted({key for row in rows for key in row
                         if key not in stored and row[key] is not None})
        if arrays:
            raise ValueError(f"{arrays} of {table} are not stored in SQLite: write the "
                             f"embeddings with write_embeddings")
        have = set(self.columns(table))
        absent = sorted({key for row in rows for key in row
                         if key not in have and row[key] is not None})
        if absent:
            raise ValueError(f"{table} has no column {absent} yet: add them with add_columns")
        names = [name for name in stored if name in have]
        values = [tuple(_sqlite_value(row.get(name), kinds[name], name) for name in names)
                  for row in rows]
        return names, values

    def append(self, table: str, rows: Sequence[Dict[str, Any]]) -> None:
        if not rows:
            return
        names, values = self._rows(table, rows)
        with self.db:
            self.db.executemany(f"INSERT INTO {table} ({', '.join(names)}) "
                                f"VALUES ({', '.join('?' * len(names))})", values)

    def merge(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        if not rows:
            return
        if not keys:
            raise ValueError("a merge needs a key")
        names, values = self._rows(table, rows)
        missing = [k for k in keys if k not in names]
        if missing:
            raise ValueError(f"the key {missing} is not a column of {table}")
        positions = [names.index(k) for k in keys]
        key_values = [tuple(v[p] for p in positions) for v in values]
        if any(None in kv for kv in key_values):
            raise ValueError(f"a row has no value for the key {list(keys)}")
        if len(set(key_values)) != len(key_values):
            raise ValueError(f"two rows share a key {list(keys)}")
        where = " AND ".join(f"{k} = ?" for k in keys)
        with self.db:      # one transaction: the old rows go only if the new ones arrive
            self.db.executemany(f"DELETE FROM {table} WHERE {where}", key_values)
            self.db.executemany(f"INSERT INTO {table} ({', '.join(names)}) "
                                f"VALUES ({', '.join('?' * len(names))})", values)

    def replace(self, table: str, column: str, values: Sequence[Any],
                rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        values = _whole(column, values, rows, keys)
        names, new = self._rows(table, rows)
        with self.db:      # one transaction: the old rows go only if the new ones arrive
            self.db.executemany(f"DELETE FROM {table} WHERE {column} = ?", [(v,) for v in values])
            self.db.executemany(f"INSERT INTO {table} ({', '.join(names)}) "
                                f"VALUES ({', '.join('?' * len(names))})", new)

    def update(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        if not rows:
            return
        columns, sets = _update_columns(rows, keys)
        names, values = self._rows(table, rows)     # every value checked against its type
        if set(columns) - set(names):
            raise ValueError(f"{sorted(set(columns) - set(names))} of {table} cannot be set "
                             f"here")
        position = {n: j for j, n in enumerate(names)}
        key_values = [tuple(v[position[k]] for k in keys) for v in values]
        if any(None in kv for kv in key_values):
            raise ValueError(f"a row has no value for the key {list(keys)}")
        if len(set(key_values)) != len(key_values):
            raise ValueError(f"two rows share a key {list(keys)}")
        sql = (f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in sets)}"
               f" WHERE {' AND '.join(f'{k} = ?' for k in keys)}")
        with self.db:      # one transaction: a key the table lacks undoes the whole update
            counts = [self.db.execute(sql, tuple(v[position[c]] for c in sets) + kv).rowcount
                      for v, kv in zip(values, key_values)]
            lacking = sum(n == 0 for n in counts)
            if lacking:
                raise KeyError(f"{lacking} row(s) of the update have no row in {table}")
            if any(n > 1 for n in counts):
                raise ValueError(f"a key of the update holds several rows of {table}")

    def temp_view(self, name: str, rows: Sequence[Tuple], schema: str) -> None:
        columns = _parse_schema(schema)
        with self.db:
            self.db.execute(f"DROP TABLE IF EXISTS temp.{name}")
            self.db.execute(f"CREATE TEMP TABLE {name} ("
                            + ", ".join(f"{n} {SQLITE_TYPES[k.upper()]}" for n, k in columns)
                            + ")")
            self.db.executemany(f"INSERT INTO temp.{name} VALUES ({', '.join('?' * len(columns))})",
                                [tuple(_sqlite_value(v, k, n) for v, (n, k) in zip(row, columns))
                                 for row in rows])

    # -- embeddings (Parquet) ---------------------------------------------------
    def _embedding_file(self, model_uri: str) -> Path:
        digest = hashlib.sha256(model_uri.encode("utf-8")).hexdigest()[:16]
        return self.root / "embeddings" / f"{digest}.parquet"

    def write_embeddings(self, model_uri: str, segmentation_ids: Sequence[str],
                         vectors: np.ndarray) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.read_only:          # as SQLite refuses a row
            raise sqlite3.OperationalError("attempt to write a readonly store")
        if not isinstance(model_uri, str) or not model_uri:
            raise ValueError("an embedding needs its model URI")
        vectors = np.asarray(vectors, dtype=np.float32)
        ids = [str(i) for i in segmentation_ids]
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError(f"{len(ids)} ids for vectors of shape {vectors.shape}")
        if len(set(ids)) != len(ids):
            raise ValueError("two vectors share a segmentation_id")
        path = self._embedding_file(model_uri)
        if path.exists():           # a write replaces the vectors of the same ids
            old_ids, old = self._read_file(path, model_uri)
            keep = [j for j, i in enumerate(old_ids) if i not in set(ids)]
            if keep and old.shape[1] != vectors.shape[1]:
                raise ValueError(f"{model_uri} has dimension {old.shape[1]}, not "
                                 f"{vectors.shape[1]}")
            ids = [old_ids[j] for j in keep] + ids
            vectors = np.vstack([old[keep], vectors]) if keep else vectors
        table = pa.table({
            "segmentation_id": pa.array(ids, pa.string()),
            "model_uri": pa.array([model_uri] * len(ids), pa.string()),
            "dim": pa.array([vectors.shape[1]] * len(ids), pa.int32()),
            "vector": pa.array(list(vectors), pa.list_(pa.float32())),
        })
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)

    def _read_file(self, path: Path, model_uri: Optional[str] = None
                   ) -> Tuple[List[str], np.ndarray]:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        uris = table.column("model_uri").to_pylist()
        dims = table.column("dim").to_pylist()
        vectors = table.column("vector").to_pylist()
        one_embedding_space(uris, dims, [len(v) for v in vectors])
        if model_uri is not None and uris and uris[0] != model_uri:
            raise ValueError(f"{path.name} holds {uris[0]}, not {model_uri}")
        ids = table.column("segmentation_id").to_pylist()
        dim = dims[0] if dims else 0
        return ids, np.asarray(vectors, dtype=np.float32).reshape(len(ids), dim)

    def read_embeddings(self, model_uri: Optional[str] = None,
                        segmentation_ids: Optional[Sequence[str]] = None
                        ) -> Tuple[List[str], np.ndarray, str]:
        if model_uri is None:
            files = sorted((self.root / "embeddings").glob("*.parquet"))
            if not files:
                raise KeyError("no embeddings in this store")
            models = sorted({_uri_of(f) for f in files})
            if len(models) != 1:
                raise ValueError(f"one embedding space per read: this store holds "
                                 f"{len(models)} models {models}; select one with model_uri")
            model_uri = models[0]
        path = self._embedding_file(model_uri)
        if not path.exists():
            raise KeyError(f"no embeddings of {model_uri}")
        ids, vectors = self._read_file(path, model_uri)
        if segmentation_ids is None:
            return ids, vectors, model_uri
        where = {i: j for j, i in enumerate(ids)}
        missing = [str(i) for i in segmentation_ids if str(i) not in where]
        if missing:
            raise KeyError(f"{len(missing)} segmentations have no {model_uri} embedding, "
                           f"e.g. {missing[:3]}")
        order = [where[str(i)] for i in segmentation_ids]
        return [ids[j] for j in order], vectors[order], model_uri

    def embedding_models(self) -> List[str]:
        return _sqlite_embedding_models(self)


def _sqlite_embedding_models(store: "SQLiteStore") -> List[str]:
    return sorted({_uri_of(f) for f in (store.root / "embeddings").glob("*.parquet")})


def _uri_of(path: Path) -> str:
    import pyarrow.parquet as pq

    uris = pq.read_table(path, columns=["model_uri"]).column("model_uri").to_pylist()
    return uris[0] if uris else path.stem


# ---------------------------------------------------------------------------
# Spark and Delta
# ---------------------------------------------------------------------------

def _spark_value(value: Any, kind: str) -> Any:
    """``value`` as Spark's schema check takes it in a column of type ``kind``, where the SQLite
    store takes more: a numpy scalar is unboxed, and a whole number for a DOUBLE is a float."""
    value = _native(value)
    if kind.upper() in ("DOUBLE", "FLOAT") and isinstance(value, int) \
            and not isinstance(value, bool):
        return float(value)
    return value


class SparkStore:
    """The contract's tables in Delta, through a SparkSession."""

    def __init__(self, spark: Any):
        self.spark = spark

    def create_table(self, table: str) -> None:
        if table == OBT_TABLE:
            self.spark.sql(OBT_DDL)
        elif table in COMPANION_DDL:
            self.spark.sql(COMPANION_DDL[table])
        else:
            raise KeyError(f"{table} is not a table of the contract")

    def has_table(self, table: str) -> bool:
        return bool(self.spark.catalog.tableExists(table))

    def columns(self, table: str) -> List[str]:
        return list(self.spark.table(table).columns)

    def add_columns(self, table: str, columns: Sequence[Tuple[str, str]]) -> None:
        if columns:
            self.spark.sql(f"ALTER TABLE {table} ADD COLUMNS "
                           f"({', '.join(f'{name} {kind}' for name, kind in columns)})")

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        return self.spark.sql(sql, args=dict(params or {})).toPandas()

    def _frame(self, table: str, rows: Sequence[Dict[str, Any]],
               columns: Optional[Sequence[str]] = None):
        """``rows`` as a DataFrame with the table's own schema: Spark does not infer the type
        of a column that is None on every row, and a TIMESTAMP column takes a datetime.

        A value for a column that the table lacks (one written before its DDL had it) raises, as
        on SQLite: a merge on Delta drops such a column without a word.

        With ``columns``, the frame holds those columns only: an update leaves the others,
        the OBT's NOT NULL ones among them, out of its rows."""
        kinds = dict(table_columns(table))
        unknown = sorted({key for row in rows for key in row} - set(kinds))
        if unknown:
            raise ValueError(f"{table} has no column {unknown}")
        have = set(self.columns(table))
        absent = sorted({key for row in rows for key in row
                         if key not in have and row[key] is not None})
        if absent:
            raise ValueError(f"{table} has no column {absent} yet: add them with add_columns")
        names = [name for name in (kinds if columns is None else columns) if name in have]
        if table == OBT_TABLE:
            from pyspark.sql.types import StructType

            from steeldefect_platform.obt_schema import obt_struct_type
            fields = obt_struct_type()
            schema = StructType([fields[name] for name in names])
        else:
            schema = ", ".join(f"{name} {kinds[name]}" for name in names)
        if table == OBT_TABLE:
            # The OBT's StructType carries date_key as text ('YYYY-MM-DD'), its DDL as DATE:
            # the frame is built with the text and cast, as seed_obt does.
            rows = [{**row, "date_key": row["date_key"].isoformat()}
                    if isinstance(row.get("date_key"), _dt.date) else row for row in rows]
        data = [tuple(_spark_value(row.get(name), kinds[name]) for name in names) for row in rows]
        frame = self.spark.createDataFrame(data, schema=schema)
        if table == OBT_TABLE and "date_key" in names:
            from pyspark.sql import functions as F
            frame = frame.withColumn("date_key", F.to_date("date_key"))
        return frame

    def append(self, table: str, rows: Sequence[Dict[str, Any]]) -> None:
        if rows:
            self._frame(table, rows).write.format("delta").mode("append").saveAsTable(table)

    def merge(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        if not rows:
            return
        if not keys:
            raise ValueError("a merge needs a key")
        _check_keys(rows, keys)
        merge, new = self._merge(table, rows, " AND ".join(f"t.{k} = s.{k}" for k in keys))
        # a column that the DDL no longer has is emptied, as when the row is written again
        gone = {name: "NULL" for name in self.columns(table) if name not in new}
        merge.whenMatchedUpdate(set={**new, **gone}).whenNotMatchedInsert(values=new).execute()

    def _merge(self, table: str, rows: Sequence[Dict[str, Any]], on: str):
        """A merge of ``rows`` (``s``) into the table (``t``) to be completed, and the value of
        each column that they fill. The columns are named: ``updateAll`` and ``insertAll`` fail on
        a table that has a column more than its DDL."""
        from delta.tables import DeltaTable

        frame = self._frame(table, rows)
        return (DeltaTable.forName(self.spark, table).alias("t").merge(frame.alias("s"), on),
                {name: f"s.{name}" for name in frame.columns})

    def replace(self, table: str, column: str, values: Sequence[Any],
                rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        values = _whole(column, values, rows, keys)
        from pyspark.sql import functions as F

        # One commit. No row matches: every new one is inserted and every old one of these values
        # deleted, so that a key that the table held twice is held once.
        merge, new = self._merge(table, rows, "false")
        (merge.whenNotMatchedInsert(values=new)
         .whenNotMatchedBySourceDelete(F.col(f"t.{column}").isin(values)).execute())

    def update(self, table: str, rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
        if not rows:
            return
        from delta.tables import DeltaTable

        columns, sets = _update_columns(rows, keys)
        frame = self._frame(table, rows, columns)
        if frame.select(*keys).distinct().count() != len(rows):
            raise ValueError(f"two rows share a key {list(keys)}")
        lacking = frame.join(self.spark.table(table).select(*keys), on=list(keys),
                             how="left_anti").count()
        if lacking:
            raise KeyError(f"{lacking} row(s) of the update have no row in {table}")
        on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
        (DeltaTable.forName(self.spark, table).alias("t").merge(frame.alias("s"), on)
         .whenMatchedUpdate(set={c: f"s.{c}" for c in sets}).execute())

    def temp_view(self, name: str, rows: Sequence[Tuple], schema: str) -> None:
        self.spark.createDataFrame(list(rows), schema=schema).createOrReplaceTempView(name)

    def write_embeddings(self, model_uri: str, segmentation_ids: Sequence[str],
                         vectors: np.ndarray) -> None:
        """Set the OBT's ``cnn_vector``, ``cnn_dim`` and ``cnn_model_uri`` of rows that exist."""
        from delta.tables import DeltaTable

        vectors = np.asarray(vectors, dtype=np.float32)
        ids = [str(i) for i in segmentation_ids]
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError(f"{len(ids)} ids for vectors of shape {vectors.shape}")
        self.temp_view("embedding_ids", [(i,) for i in ids], "segmentation_id STRING")
        found = self.query(f"SELECT COUNT(DISTINCT o.segmentation_id) AS n FROM {OBT_TABLE} o"
                           f" JOIN embedding_ids e ON o.segmentation_id = e.segmentation_id")
        if int(found["n"].iloc[0]) != len(set(ids)):
            raise KeyError("some segmentations are not in the OBT: write their rows first")
        frame = self.spark.createDataFrame(
            [(i, [float(x) for x in v], int(vectors.shape[1]), model_uri)
             for i, v in zip(ids, vectors)],
            schema="segmentation_id STRING, cnn_vector ARRAY<FLOAT>, cnn_dim INT, "
                   "cnn_model_uri STRING")
        (DeltaTable.forName(self.spark, OBT_TABLE).alias("t")
         .merge(frame.alias("s"), "t.segmentation_id = s.segmentation_id")
         .whenMatchedUpdate(set={"cnn_vector": "s.cnn_vector", "cnn_dim": "s.cnn_dim",
                                 "cnn_model_uri": "s.cnn_model_uri"})
         .execute())

    def read_embeddings(self, model_uri: Optional[str] = None,
                        segmentation_ids: Optional[Sequence[str]] = None
                        ) -> Tuple[List[str], np.ndarray, str]:
        sql = (f"SELECT o.segmentation_id AS segmentation_id, o.cnn_vector AS cnn_vector,"
               f" o.cnn_dim AS cnn_dim, o.cnn_model_uri AS cnn_model_uri FROM {OBT_TABLE} o")
        params: Dict[str, Any] = {}
        if segmentation_ids is not None:
            self.temp_view("embedding_ids", [(str(i),) for i in segmentation_ids],
                           "segmentation_id STRING")
            sql += " JOIN embedding_ids e ON o.segmentation_id = e.segmentation_id"
        sql += " WHERE o.cnn_vector IS NOT NULL"
        if model_uri is not None:
            sql += " AND o.cnn_model_uri = :model_uri"
            params["model_uri"] = model_uri
        rows = self.query(sql, params)
        if rows.empty:
            raise KeyError(f"no embeddings{f' of {model_uri}' if model_uri else ''}")
        uri = one_embedding_space(list(rows["cnn_model_uri"]), list(rows["cnn_dim"]),
                                  [len(v) for v in rows["cnn_vector"]])
        if segmentation_ids is not None:
            where = {i: j for j, i in enumerate(rows["segmentation_id"])}
            missing = [str(i) for i in segmentation_ids if str(i) not in where]
            if missing:
                raise KeyError(f"{len(missing)} segmentations have no {uri} embedding, "
                               f"e.g. {missing[:3]}")
            rows = rows.iloc[[where[str(i)] for i in segmentation_ids]]
        vectors = np.asarray(list(rows["cnn_vector"]), dtype=np.float32)
        return [str(i) for i in rows["segmentation_id"]], vectors, uri

    def embedding_models(self) -> List[str]:
        if not self.has_table(OBT_TABLE):
            return []
        found = self.query(f"SELECT DISTINCT cnn_model_uri AS uri FROM {OBT_TABLE}"
                           f" WHERE cnn_vector IS NOT NULL AND cnn_model_uri IS NOT NULL")
        return sorted(str(u) for u in found["uri"])
