"""The drift check of one campaign of the OBT against a reference campaign.

The platform's ``drift_monitor`` task (``steeldefect_platform.run_task``; the bundle's
``steeldefect_drift_check`` job, run on demand) calls :func:`main`. The test is
:class:`steeldefect_monitoring.drift.DriftMonitor`: the unbiased MMD^2 between the two
campaigns' embeddings, aggregated over six bandwidths, with a p-value from permutations of
whole coils. ``docs/protocols/h7-monitoring.md`` measured why whole coils: on windows of coils,
a test that permutes single images alarmed on every window of its D3 runs, the coil-permuted
test held its level.

**What is tested.** The null is that the coils of the two campaigns are exchangeable:
independent draws from one population of coils, each coil complete. An alarm (``p <= alpha``)
says that the two sets of coils differ more than random splits of them do. Every difference
counts: products, grades, lines, customers, the season or the schedule, the pipeline that
computed the embeddings, as well as the camera or the model. Consecutive coils on a line are
not independent (roll wear, grade blocks, shifts): dependence between the coils of a campaign
raises the false-alarm rate above alpha, by an amount that no data of this repository
measures. Before acting on alarms, check pairs of past campaigns believed unchanged. ``drift =
false`` means "not detected": a check on few coils has little power, and the power of this
configuration (coils capped at ``max_rows_per_coil`` rows) was not measured.

**A campaign is checked once.** Checking a pair again, as rows keep arriving, in the other order
or under another embedding model, until it alarms or until it stops alarming, is a multiple test
that alpha does not cover. So the job refuses:
- a pair that ``steeldefect.drift_checks`` already holds, in either order;
- a check whose complete current coils, drawn or not, were current coils of a recorded check;
- the same two sets of coils compared the other way round under other campaign names.
A reference may serve several checks; their alarms are then not independent evidence (an
atypical reference makes them alarm together). Check a campaign once it is complete:
``dry_run=true`` reports what the check would compare and spends nothing.

**What can be refused, and when.** Every refusal comes before the statistic, and nothing
counts until the check's row is written, last, after its coils and rows. A run that failed
after writing its coils and rows may be repaired under the same run id only if it would
record the same coils and rows; otherwise a new run is needed (the earlier attempt's records
join no check and count for nothing). The check refuses too few coils: the smallest exact
p-value must be at most alpha / 20 and the most extreme data must alarm with probability 0.99
(:func:`feasible`). The margin covers the monitor's tie tolerance, absolute (1e-12) where the
statistic's rounding grows with the rows: an uncounted tie lowers a p-value by at most the
smallest exact one. In practice it takes about six complete coils on each side.

**Which rows.** A coil enters a cohort only if it is complete: every row of the coil in the OBT
belongs to the campaign and holds a vector of the check's embedding model. The same rule applies
to both campaigns, before any draw, and the excluded coils are counted. At most ``max_coils``
coils are drawn per campaign, uniformly; at most ``max_rows_per_coil`` rows per drawn coil,
uniformly, by the same rule for every coil. Under the null the drawn coils, each with its drawn
rows, stay exchangeable, and the test stays exact. The draws and the permutations come from two
streams of one seed, a function of the pair, the model and the parameters (not of the run id):
a run repeated on the same data gives the same check. A campaign that changes while the check
reads it (a drawn coil without the rows counted) is refused.

**What is recorded.** The row of ``steeldefect.drift_checks`` (``DriftMonitor``'s, plus the
number of coils drawn, the permutations, the SHA-256 of what was compared and the details as
JSON: parameters, seed, counts, each campaign's context, effect sizes, the SHA-256 of this
script, of the monitor and of the vectors compared), every coil of both campaigns in
``steeldefect.drift_check_coils`` and the rows compared in ``steeldefect.drift_check_rows``. An
alarm is a result, not an error: the task does not fail on it, and nothing is triggered; a
person reads the row.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The most rows the two cohorts may hold together: the test keeps about nine float64 matrices
#: of that size squared (1.15 GB at 4,000 rows).
MAX_ROWS = 4000
#: The least probability that the most extreme possible split alarms, for a check to run.
CEILING_POWER = 0.99
#: The smallest exact p-value must be at most alpha / P_MIN_MARGIN: the monitor counts a tie
#: within an absolute 1e-12, and an uncounted tie class lowers a p-value by at most p_min.
P_MIN_MARGIN = 20
#: Splits beyond which the ceiling power is taken as 1 (the observed split is redrawn with
#: probability below 1e-12 per permutation).
SPLITS_CERTAIN = 10 ** 15
SEED_TAG = "steeldefect-drift-check-v1"
REFERENCE, CURRENT = "reference", "current"
#: Temporary relations (``embedding_ids`` is the store's own).
VIEW_CANDIDATES = "drift_check_candidates"
VIEW_REFERENCES = "drift_check_reference_candidates"
VIEW_DRAWN = "drift_check_drawn"
DEFAULTS = {"alpha": 0.05, "permutations": 1999, "max_coils": 200, "max_rows_per_coil": 5}

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class Refused(ValueError):
    """The check cannot run, or must not: nothing was computed or written."""


# -- parameters (Databricks job parameters arrive as strings) --------------------------------

def _name(value: Any, what: str) -> str:
    if (not isinstance(value, str) or not value or value != value.strip()
            or _CONTROL.search(value)):
        raise Refused(f"{what} must be a non-empty string without surrounding spaces or "
                      f"control characters, got {value!r}")
    return value


def _optional_name(value: Any, what: str) -> Optional[str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _name(value, what)


def _integer(value: Any, what: str, least: int) -> int:
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
        raise Refused(f"{what} must be an integer of at least {least}, got {value!r}")
    return int(value)


def _probability(value: Any, what: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise Refused(f"{what} must be a number in (0, 1), got {value!r}") from None
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or not 0 < value < 1):
        raise Refused(f"{what} must be a number in (0, 1), got {value!r}")
    return float(value)


def _flag(value: Any, what: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise Refused(f"{what} must be true or false, got {value!r}")


def alarm_threshold(alpha: float, permutations: int) -> int:
    """The most permuted statistics that may reach the observed one for the test to alarm: the
    largest k with (1 + k) / (B + 1) <= alpha, as ``DriftMonitor`` compares (-1: none)."""
    k = math.floor(alpha * (permutations + 1)) - 1
    while k >= 0 and (1 + k) / (permutations + 1) > alpha:
        k -= 1
    while k + 1 <= permutations and (2 + k) / (permutations + 1) <= alpha:
        k += 1
    return k


def ceiling_power(m_coils: int, n_coils: int, permutations: int,
                  alpha: float) -> Tuple[float, float]:
    """``(p_min, power)`` of the coil-permutation test of ``m_coils`` against ``n_coils``.

    ``p_min`` is the smallest exact p-value: 1 / C(m + n, m), or 2 / C(2m, m) when m = n, since
    the MMD^2 and its standardisation are symmetric in the two cohorts and a split's complement
    then ties with it. With B random permutations the observed split's tie class is redrawn
    Binomial(B, p_min) times, each counted, so even the most extreme data alarm only with
    probability ``power`` = P(Binomial(B, p_min) <= :func:`alarm_threshold`)."""
    if m_coils < 1 or n_coils < 1:
        return 1.0, 0.0
    splits = math.comb(m_coils + n_coils, m_coils)
    ties = 2 if m_coils == n_coils else 1
    p_min = min(1.0, ties / splits)
    k_max = alarm_threshold(alpha, permutations)
    if k_max < 0:
        return p_min, 0.0
    if splits >= SPLITS_CERTAIN:
        return p_min, 1.0
    if p_min >= 1.0:
        return p_min, 1.0 if k_max >= permutations else 0.0
    log_p, log_q = math.log(p_min), math.log1p(-p_min)
    head = math.lgamma(permutations + 1)
    power = sum(math.exp(head - math.lgamma(k + 1) - math.lgamma(permutations - k + 1)
                         + k * log_p + (permutations - k) * log_q)
                for k in range(0, min(k_max, permutations) + 1))
    return p_min, min(1.0, power)


def feasible(m_coils: int, n_coils: int, permutations: int,
             alpha: float) -> Tuple[bool, float, float]:
    """``(ok, p_min, power)``: a check of ``m_coils`` against ``n_coils`` may run if each side has
    two coils at least, the smallest exact p-value is at most alpha / :data:`P_MIN_MARGIN`, and
    the most extreme data alarm with probability :data:`CEILING_POWER` at least."""
    p_min, power = ceiling_power(m_coils, n_coils, permutations, alpha)
    ok = (m_coils >= 2 and n_coils >= 2 and p_min <= alpha / P_MIN_MARGIN
          and power >= CEILING_POWER)
    return ok, p_min, power


def parameters(reference_campaign: Any, current_campaign: Any, run_id: Any,
               embedding_model_uri: Any = None, alpha: Any = DEFAULTS["alpha"],
               permutations: Any = DEFAULTS["permutations"],
               max_coils: Any = DEFAULTS["max_coils"],
               max_rows_per_coil: Any = DEFAULTS["max_rows_per_coil"],
               dry_run: Any = False) -> Dict[str, Any]:
    """The check's parameters, checked one by one and together."""
    p = {"reference_campaign": _name(reference_campaign, "reference_campaign"),
         "current_campaign": _name(current_campaign, "current_campaign"),
         "run_id": _name(run_id, "run_id"),
         "embedding_model_uri": _optional_name(embedding_model_uri, "embedding_model_uri"),
         "alpha": _probability(alpha, "alpha"),
         "permutations": _integer(permutations, "permutations", 1),
         "max_coils": _integer(max_coils, "max_coils", 2),
         "max_rows_per_coil": _integer(max_rows_per_coil, "max_rows_per_coil", 1),
         "dry_run": _flag(dry_run, "dry_run")}
    if p["reference_campaign"] == p["current_campaign"]:
        raise Refused(f"the reference and the current campaign are both "
                      f"{p['current_campaign']!r}")
    if alarm_threshold(p["alpha"], p["permutations"]) < 0:
        raise Refused(f"with {p['permutations']} permutations the smallest p-value is "
                      f"1/{p['permutations'] + 1} > alpha = {p['alpha']}: the test could never "
                      f"alarm")
    rows = 2 * p["max_coils"] * p["max_rows_per_coil"]
    if rows > MAX_ROWS:
        raise Refused(f"max_coils x max_rows_per_coil allows {rows} rows in the two cohorts, "
                      f"more than {MAX_ROWS} (memory)")
    ok, p_min, power = feasible(p["max_coils"], p["max_coils"], p["permutations"], p["alpha"])
    if not ok:
        raise Refused(f"max_coils = {p['max_coils']}: even {p['max_coils']} coils against "
                      f"{p['max_coils']} give a smallest exact p-value of {p_min:.4g} (at most "
                      f"alpha / {P_MIN_MARGIN} needed) and alarm on the most extreme data with "
                      f"probability {power:.3f} ({CEILING_POWER} needed)")
    return p


def check_seed(p: Dict[str, Any], model_uri: str) -> int:
    """The seed of the check's draws and permutations: the pair, the model and the parameters
    (not the run id)."""
    text = json.dumps([SEED_TAG, p["reference_campaign"], p["current_campaign"], model_uri,
                       p["alpha"], p["permutations"], p["max_coils"], p["max_rows_per_coil"]],
                      separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def streams(seed: int) -> Tuple[np.random.Generator, np.random.Generator]:
    """Two independent generators: the draws', then the permutations'."""
    draws, perms = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(draws), np.random.default_rng(perms)


# -- the draws -----------------------------------------------------------------------------

def draw_coils(coils: Sequence[str], max_coils: int, rng: np.random.Generator) -> List[str]:
    """At most ``max_coils`` of ``coils``, drawn uniformly without replacement (sorted)."""
    ordered = sorted(coils)
    if len(ordered) <= max_coils:
        return ordered
    chosen = rng.choice(len(ordered), size=max_coils, replace=False)
    return sorted(ordered[j] for j in chosen)


def draw_rows(rows_by_coil: Dict[str, Sequence[str]], max_rows_per_coil: int,
              rng: np.random.Generator) -> Dict[str, List[str]]:
    """At most ``max_rows_per_coil`` rows of each coil, drawn uniformly without replacement, coil
    by coil in sorted order: the same rule for every coil."""
    out = {}
    for coil in sorted(rows_by_coil):
        rows = sorted(rows_by_coil[coil])
        if len(rows) > max_rows_per_coil:
            chosen = rng.choice(len(rows), size=max_rows_per_coil, replace=False)
            rows = sorted(rows[j] for j in chosen)
        out[coil] = rows
    return out


def cohorts_sha256(model_uri: str, drawn: Dict[str, Dict[str, List[str]]]) -> str:
    """The SHA-256 of what was compared: the model, then each cohort's (coil, row) pairs."""
    text = json.dumps({"model": model_uri,
                       **{role: sorted([coil, row] for coil, rows in drawn[role].items()
                                       for row in rows) for role in (REFERENCE, CURRENT)}},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- the store -----------------------------------------------------------------------------

def _store(target):
    from steeldefect_platform.storage import as_store
    return as_store(target)


def ensure_tables(store) -> None:
    """Create the check's tables when absent; add to an older drift_checks table the columns it
    lacks (its rows keep NULL there)."""
    from steeldefect_platform.contract import DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE, DRIFT_TABLE
    from steeldefect_platform.obt_schema import ddl_columns

    for table in (DRIFT_TABLE, DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE):
        store.create_table(table)
    have = {c.lower() for c in store.columns(DRIFT_TABLE)}
    missing = [(n, k) for n, k in ddl_columns(DRIFT_TABLE) if n.lower() not in have]
    if missing:
        store.add_columns(DRIFT_TABLE, missing)


def _campaign_rows(store, campaign: str) -> int:
    from steeldefect_platform.obt_schema import OBT_TABLE

    found = store.query(f"SELECT COUNT(*) AS n FROM {OBT_TABLE} WHERE campaign_id = :campaign",
                        {"campaign": campaign})
    return int(found["n"].iloc[0])


def embedding_model(store, p: Dict[str, Any]) -> str:
    """The check's embedding model: the one given, else the one model the two campaigns'
    rows declare."""
    from steeldefect_platform.obt_schema import OBT_TABLE

    found = store.query(f"SELECT campaign_id AS campaign, cnn_model_uri AS uri, COUNT(*) AS n"
                        f" FROM {OBT_TABLE} WHERE campaign_id IN (:reference, :current)"
                        f" AND cnn_model_uri IS NOT NULL GROUP BY campaign_id, cnn_model_uri",
                        {"reference": p["reference_campaign"], "current": p["current_campaign"]})
    declared = {(str(r.campaign), str(r.uri)): int(r.n) for r in found.itertuples(index=False)}
    if p["embedding_model_uri"] is not None:
        uri = p["embedding_model_uri"]
        for campaign in (p["reference_campaign"], p["current_campaign"]):
            if (campaign, uri) not in declared:
                raise Refused(f"campaign {campaign!r} has no row with an embedding of {uri!r}")
        return uri
    models = sorted({uri for _, uri in declared})
    if len(models) != 1:
        detail = ", ".join(f"{c!r}: {u!r} ({n} rows)" for (c, u), n in sorted(declared.items()))
        raise Refused(f"the two campaigns declare {len(models)} embedding models "
                      f"({detail or 'none'}): give embedding_model_uri")
    uri = models[0]
    for campaign in (p["reference_campaign"], p["current_campaign"]):
        if (campaign, uri) not in declared:
            raise Refused(f"campaign {campaign!r} has no row with an embedding of {uri!r}")
    return uri


def prior_checks(store, p: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Recorded checks of this pair, in either order, or with this run id and cohort."""
    from steeldefect_platform.contract import DRIFT_TABLE

    found = store.query(
        f"SELECT run_id, cohort, reference_cohort, checked_ts FROM {DRIFT_TABLE}"
        f" WHERE (reference_cohort = :a AND cohort = :b) OR (reference_cohort = :b AND cohort = :a)"
        f" OR (run_id = :run AND cohort = :b)",
        {"a": p["reference_campaign"], "b": p["current_campaign"], "run": p["run_id"]})
    return [{k: (None if v is None else str(v)) for k, v in row.items()}
            for row in found.to_dict("records")]


def coil_counts(store, campaign: str, model_uri: str) -> Dict[str, Dict[str, int]]:
    """Per coil with a row in ``campaign``: its rows in the OBT, in the campaign, in the campaign
    with ``model_uri``, and those of the latter without a vector."""
    from steeldefect_platform.obt_schema import OBT_TABLE

    stored_vectors = "cnn_vector" in {c.lower() for c in store.columns(OBT_TABLE)}
    no_vector = (", SUM(CASE WHEN o.campaign_id = :campaign AND o.cnn_model_uri = :uri"
                 " AND o.cnn_vector IS NULL THEN 1 ELSE 0 END) AS n_no_vector"
                 if stored_vectors else "")
    found = store.query(
        f"SELECT o.coil_id AS coil_id, COUNT(*) AS n_all,"
        f" SUM(CASE WHEN o.campaign_id = :campaign THEN 1 ELSE 0 END) AS n_campaign,"
        f" SUM(CASE WHEN o.campaign_id = :campaign AND o.cnn_model_uri = :uri"
        f" THEN 1 ELSE 0 END) AS n_model{no_vector}"
        f" FROM {OBT_TABLE} o WHERE o.coil_id IN"
        f" (SELECT coil_id FROM {OBT_TABLE} WHERE campaign_id = :campaign)"
        f" GROUP BY o.coil_id", {"campaign": campaign, "uri": model_uri})
    counts = {str(r["coil_id"]): {"n_all": int(r["n_all"]), "n_campaign": int(r["n_campaign"]),
                                  "n_model": int(r["n_model"]),
                                  "n_no_vector": int(r["n_no_vector"]) if stored_vectors else 0}
              for r in found.to_dict("records")}
    if not stored_vectors and counts:
        # SQLite keeps the vectors in Parquet files beside the database.
        declared = store.query(f"SELECT segmentation_id, coil_id FROM {OBT_TABLE}"
                               f" WHERE campaign_id = :campaign AND cnn_model_uri = :uri",
                               {"campaign": campaign, "uri": model_uri})
        try:
            held = set(store.read_embeddings(model_uri)[0])
        except KeyError:
            held = set()
        for row in declared.to_dict("records"):
            if str(row["segmentation_id"]) not in held:
                counts[str(row["coil_id"])]["n_no_vector"] += 1
    return counts


def complete(counts: Dict[str, int]) -> bool:
    """Every row of the coil is in the campaign and holds a vector of the model."""
    return (counts["n_model"] >= 1 and counts["n_all"] == counts["n_campaign"] == counts["n_model"]
            and counts["n_no_vector"] == 0)


def exclusions(counts: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """How many coils each reason excludes (a coil may have several)."""
    return {"coils_with_rows_outside_the_campaign":
            sum(c["n_all"] > c["n_campaign"] for c in counts.values()),
            "coils_with_rows_of_another_model_or_none":
            sum(c["n_campaign"] > c["n_model"] for c in counts.values()),
            "coils_with_rows_without_a_vector": sum(c["n_no_vector"] > 0 for c in counts.values())}


def checked_as_current(store, coils: Sequence[str]) -> Dict[str, str]:
    """The coils of ``coils`` that a recorded check had as complete current coils (drawn or
    not), with that check's run id. Coils of an attempt that wrote no check row count for
    nothing (the join), nor do coils it excluded as incomplete."""
    from steeldefect_platform.contract import DRIFT_COILS_TABLE, DRIFT_TABLE

    if not coils:
        return {}
    store.temp_view(VIEW_CANDIDATES, [(c,) for c in coils], "coil_id STRING")
    found = store.query(
        f"SELECT k.coil_id AS coil_id, k.run_id AS run_id FROM {DRIFT_COILS_TABLE} k"
        f" JOIN {DRIFT_TABLE} d ON d.run_id = k.run_id AND d.cohort = k.cohort"
        f" JOIN {VIEW_CANDIDATES} v ON v.coil_id = k.coil_id"
        f" WHERE k.role = :current AND k.complete = :yes",
        {"current": CURRENT, "yes": True})
    return {str(r["coil_id"]): str(r["run_id"]) for r in found.to_dict("records")}


def compared_the_other_way(store, reference_coils: Sequence[str],
                           current_coils: Sequence[str]) -> List[str]:
    """The recorded checks that had some of ``current_coils`` as complete reference coils and
    some of ``reference_coils`` as complete current coils: the same coils compared the other
    way round, under other campaign names."""
    from steeldefect_platform.contract import DRIFT_COILS_TABLE, DRIFT_TABLE

    if not reference_coils or not current_coils:
        return []
    store.temp_view(VIEW_CANDIDATES, [(c,) for c in current_coils], "coil_id STRING")
    store.temp_view(VIEW_REFERENCES, [(c,) for c in reference_coils], "coil_id STRING")
    found = store.query(
        f"SELECT DISTINCT k1.run_id AS run_id FROM {DRIFT_COILS_TABLE} k1"
        f" JOIN {DRIFT_TABLE} d ON d.run_id = k1.run_id AND d.cohort = k1.cohort"
        f" JOIN {VIEW_CANDIDATES} v1 ON v1.coil_id = k1.coil_id"
        f" JOIN {DRIFT_COILS_TABLE} k2 ON k2.run_id = k1.run_id AND k2.cohort = k1.cohort"
        f" JOIN {VIEW_REFERENCES} v2 ON v2.coil_id = k2.coil_id"
        f" WHERE k1.role = :reference AND k1.complete = :yes"
        f" AND k2.role = :current AND k2.complete = :yes",
        {"reference": REFERENCE, "current": CURRENT, "yes": True})
    return sorted(str(r) for r in found["run_id"])


def recorded_attempt(store, run_id: str, cohort: str) -> Dict[str, List[tuple]]:
    """The coils and rows that an attempt of this run already recorded for ``cohort`` (an
    attempt that failed before writing its check row), as sorted tuples."""
    from steeldefect_platform.contract import DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE

    args = {"run": run_id, "cohort": cohort}
    coils = store.query(f"SELECT role, coil_id, n_rows, complete, n_drawn FROM {DRIFT_COILS_TABLE}"
                        f" WHERE run_id = :run AND cohort = :cohort", args)
    rows = store.query(f"SELECT role, coil_id, segmentation_id FROM {DRIFT_ROWS_TABLE}"
                       f" WHERE run_id = :run AND cohort = :cohort", args)
    return {"coils": sorted((str(r["role"]), str(r["coil_id"]), int(r["n_rows"]),
                             bool(r["complete"]), int(r["n_drawn"]))
                            for r in coils.to_dict("records")),
            "rows": sorted((str(r["role"]), str(r["coil_id"]), str(r["segmentation_id"]))
                           for r in rows.to_dict("records"))}


def drawn_rows(store, campaign: str, model_uri: str, coils: Sequence[str]) -> Dict[str, Any]:
    """The rows of the drawn ``coils`` in ``campaign`` with ``model_uri``: ids by coil, and
    their source versions."""
    from steeldefect_platform.obt_schema import OBT_TABLE

    store.temp_view(VIEW_DRAWN, [(c,) for c in coils], "coil_id STRING")
    found = store.query(f"SELECT o.segmentation_id AS segmentation_id, o.coil_id AS coil_id,"
                        f" o.source_version AS source_version FROM {OBT_TABLE} o"
                        f" JOIN {VIEW_DRAWN} v ON o.coil_id = v.coil_id"
                        f" WHERE o.campaign_id = :campaign AND o.cnn_model_uri = :uri",
                        {"campaign": campaign, "uri": model_uri})
    by_coil: Dict[str, List[str]] = {c: [] for c in coils}
    versions: Dict[str, Any] = {}
    for row in found.to_dict("records"):
        by_coil[str(row["coil_id"])].append(str(row["segmentation_id"]))
        versions[str(row["segmentation_id"])] = row["source_version"]
    return {"by_coil": by_coil, "versions": versions}


def provenance(versions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Each cohort's source versions, and the row's: refuse a row without one, a version with
    '+', and production rows mixed with others."""
    from steeldefect_platform.obt_schema import SOURCE_PROD_PREFIX

    out = {}
    for role, by_row in versions.items():
        missing = sum(1 for v in by_row.values()
                      if v is None or (isinstance(v, float) and math.isnan(v)) or v == "")
        if missing:
            raise Refused(f"{missing} {role} row(s) have no source_version")
        values = sorted({str(v) for v in by_row.values()})
        if any("+" in v for v in values):
            raise Refused(f"a source_version holds '+': {values}")
        out[role] = values
    every = sorted(set(out[REFERENCE]) | set(out[CURRENT]))
    production = [v.startswith(SOURCE_PROD_PREFIX) for v in every]
    if any(production) and not all(production):
        raise Refused(f"production rows ({SOURCE_PROD_PREFIX}*) are mixed with others: {every}")
    return {"by_cohort": out, "row": "+".join(every)}


def _utc_text(value: Any, zone: Optional[str] = None) -> Optional[str]:
    """A time read back from either store as ISO 8601 text in UTC, without its offset; None for
    NULL. SQLite returns text with its UTC offset; Spark returns a naive Timestamp in the
    session's time zone (``zone``)."""
    import pandas as pd

    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(zone or "UTC")
    return stamp.tz_convert("UTC").tz_localize(None).isoformat()


def _session_zone(store) -> Optional[str]:
    """The Spark session's time zone, for a store over a SparkSession (None otherwise)."""
    spark = getattr(store, "spark", None)
    return None if spark is None else spark.conf.get("spark.sql.session.timeZone")


def context(store, campaign: str) -> Dict[str, Any]:
    """What the campaign is made of, to read an alarm: its rows and coils, its first and last
    event, its coils by line and by grade, its rows by defect kind."""
    from steeldefect_platform.obt_schema import OBT_TABLE

    args = {"campaign": campaign}
    zone = _session_zone(store)
    span = store.query(f"SELECT COUNT(*) AS n_rows, COUNT(DISTINCT coil_id) AS n_coils,"
                       f" MIN(event_ts) AS first_ts, MAX(event_ts) AS last_ts FROM {OBT_TABLE}"
                       f" WHERE campaign_id = :campaign", args).iloc[0]

    def tally(column: str, count: str) -> Dict[str, int]:
        found = store.query(f"SELECT {column} AS value, COUNT({count}) AS n FROM {OBT_TABLE}"
                            f" WHERE campaign_id = :campaign GROUP BY {column}", args)
        pairs = sorted(((("null" if v is None or (isinstance(v, float) and math.isnan(v))
                          else str(v)), int(n)) for v, n in zip(found["value"], found["n"])),
                       key=lambda kv: (-kv[1], kv[0]))
        head = dict(pairs[:20])
        if len(pairs) > 20:
            head["other"] = sum(n for _, n in pairs[20:])
        return head

    return {"rows": int(span["n_rows"]), "coils": int(span["n_coils"]),
            "first_event_utc": _utc_text(span["first_ts"], zone),
            "last_event_utc": _utc_text(span["last_ts"], zone),
            "coils_by_line": tally("line_id", "DISTINCT coil_id"),
            "coils_by_grade": tally("grade", "DISTINCT coil_id"),
            "rows_by_defect_kind": tally("defect_kind", "*")}


def _file_sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def code_digests() -> Dict[str, str]:
    """The SHA-256 of this script and of the monitor module it imports, and numpy's version."""
    import inspect

    from steeldefect_monitoring import drift

    return {"drift_check_py_sha256": _file_sha256(os.path.abspath(__file__)),
            "drift_py_sha256": _file_sha256(inspect.getsourcefile(drift)),
            "numpy": np.__version__}


def vectors_sha256(vectors: np.ndarray) -> str:
    """The SHA-256 of vectors as little-endian float32, in the order compared."""
    return hashlib.sha256(np.ascontiguousarray(vectors, dtype="<f4").tobytes()).hexdigest()


# -- the check -----------------------------------------------------------------------------

def main(spark, reference_campaign: str, current_campaign: str, run_id: str,
         embedding_model_uri: Optional[str] = None, alpha=DEFAULTS["alpha"],
         permutations=DEFAULTS["permutations"], max_coils=DEFAULTS["max_coils"],
         max_rows_per_coil=DEFAULTS["max_rows_per_coil"], dry_run=False) -> Dict[str, Any]:
    """Check ``current_campaign`` against ``reference_campaign`` (a SparkSession or a store).

    Returns the check's row (with the counts before the draws), or with ``dry_run`` what the
    check would compare, writing nothing. Raises :class:`Refused` when the check cannot run or
    must not."""
    from steeldefect_monitoring.drift import BANDWIDTHS, DriftMonitor, mmd_test
    from steeldefect_platform.contract import DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE, DRIFT_TABLE

    p = parameters(reference_campaign, current_campaign, run_id, embedding_model_uri, alpha,
                   permutations, max_coils, max_rows_per_coil, dry_run)
    store = _store(spark)
    campaigns = {REFERENCE: p["reference_campaign"], CURRENT: p["current_campaign"]}
    for role, campaign in campaigns.items():
        if _campaign_rows(store, campaign) == 0:
            raise Refused(f"the {role} campaign {campaign!r} has no row in the OBT")
    if not p["dry_run"]:
        ensure_tables(store)
    uri = embedding_model(store, p)
    if store.has_table(DRIFT_TABLE):
        prior = prior_checks(store, p)
        if prior:
            first = prior[0]
            raise Refused(f"already checked by run {first['run_id']} at {first['checked_ts']} "
                          f"({first['cohort']!r} against {first['reference_cohort']!r}): one "
                          f"check per campaign pair, in either order")

    counts = {role: coil_counts(store, campaign, uri) for role, campaign in campaigns.items()}
    candidates = {role: sorted(c for c, n in counts[role].items() if complete(n))
                  for role in campaigns}
    if store.has_table(DRIFT_COILS_TABLE) and store.has_table(DRIFT_TABLE):
        seen = checked_as_current(store, candidates[CURRENT])
        if seen:
            coil, earlier = sorted(seen.items())[0]
            raise Refused(f"{len(seen)} complete current coil(s) were current coils, drawn or "
                          f"not, of a recorded check (e.g. {coil!r}, run {earlier}): a campaign "
                          f"is checked once, and each coil once as current")
        swapped = compared_the_other_way(store, candidates[REFERENCE], candidates[CURRENT])
        if swapped:
            raise Refused(f"run {swapped[0]} already compared these coils the other way round: "
                          f"one check per pair of campaigns, whatever their names")

    seed = check_seed(p, uri)
    draws, perms = streams(seed)
    drawn_coils = {role: draw_coils(candidates[role], p["max_coils"], draws)
                   for role in (REFERENCE, CURRENT)}
    m_c, n_c = len(drawn_coils[REFERENCE]), len(drawn_coils[CURRENT])
    ok, p_min, power = feasible(m_c, n_c, p["permutations"], p["alpha"])
    if not ok:
        raise Refused(f"{m_c} complete reference coil(s) against {n_c} current: the smallest "
                      f"exact p-value is {p_min:.4g} (at most alpha / {P_MIN_MARGIN} needed), "
                      f"and the most extreme data would alarm with probability {power:.3f} "
                      f"({CEILING_POWER} needed); excluded coils: reference "
                      f"{exclusions(counts[REFERENCE])}, current {exclusions(counts[CURRENT])}")

    fetched = {role: drawn_rows(store, campaigns[role], uri, drawn_coils[role])
               for role in (REFERENCE, CURRENT)}
    for role in (REFERENCE, CURRENT):
        for coil in drawn_coils[role]:
            if len(fetched[role]["by_coil"][coil]) != counts[role][coil]["n_model"]:
                raise Refused(f"the {role} campaign changed while it was read (coil {coil!r} had "
                              f"{counts[role][coil]['n_model']} rows, then "
                              f"{len(fetched[role]['by_coil'][coil])}): run the check again")
    drawn = {role: draw_rows(fetched[role]["by_coil"], p["max_rows_per_coil"], draws)
             for role in (REFERENCE, CURRENT)}
    versions = provenance({role: {r: fetched[role]["versions"][r]
                                  for rows in drawn[role].values() for r in rows}
                           for role in (REFERENCE, CURRENT)})
    ids = {role: [r for coil in sorted(drawn[role]) for r in drawn[role][coil]]
           for role in (REFERENCE, CURRENT)}
    groups = {role: [coil for coil in sorted(drawn[role]) for _ in drawn[role][coil]]
              for role in (REFERENCE, CURRENT)}
    before = {role: {"coils": len(counts[role]), "complete_coils": len(candidates[role]),
                     "rows_with_the_model": sum(n["n_model"] for n in counts[role].values()),
                     "excluded": exclusions(counts[role])} for role in campaigns}
    details = {"parameters": {k: p[k] for k in ("alpha", "permutations", "max_coils",
                                                 "max_rows_per_coil")},
               "seed": seed, "p_min": p_min, "ceiling_power": power,
               "before_the_draws": before,
               "drawn": {role: {"coils": len(drawn[role]), "rows": len(ids[role])}
                         for role in (REFERENCE, CURRENT)},
               "source_versions": versions["by_cohort"],
               "context": {role: context(store, campaigns[role]) for role in campaigns},
               "cohorts_sha256": cohorts_sha256(uri, drawn)}
    if p["dry_run"]:
        report = {"dry_run": True, "reference_campaign": p["reference_campaign"],
                  "current_campaign": p["current_campaign"], "embedding_model_uri": uri,
                  **details}
        print(f"[drift_check] dry run: {p['current_campaign']} against "
              f"{p['reference_campaign']} ({uri}) would compare {m_c} + {n_c} coils, "
              f"{len(ids[REFERENCE])} + {len(ids[CURRENT])} rows; nothing written")
        return report

    vectors = {}
    for role in (REFERENCE, CURRENT):
        got, vectors[role], _ = store.read_embeddings(uri, ids[role])
        if got != ids[role]:
            raise RuntimeError(f"the store returned other {role} rows than asked")
    monitor = DriftMonitor(vectors[REFERENCE], uri, p["reference_campaign"], alpha=p["alpha"],
                           permutations=p["permutations"], reference_groups=groups[REFERENCE])
    row = monitor.check(vectors[CURRENT], p["current_campaign"], perms,
                        current_groups=groups[CURRENT], run_id=p["run_id"],
                        source_version=versions["row"])
    sizes = mmd_test(vectors[REFERENCE], vectors[CURRENT], 1, np.random.default_rng(0),
                     groups[REFERENCE], groups[CURRENT], BANDWIDTHS)
    details["effect"] = {"bandwidths": list(sizes.bandwidths), "mmd2": list(sizes.mmd2),
                         "median_squared_distance": sizes.median_squared_distance}
    details["code"] = code_digests()
    details["vectors_sha256"] = {role: vectors_sha256(vectors[role])
                                 for role in (REFERENCE, CURRENT)}
    row.update({"n_reference_coils": m_c, "n_current_coils": n_c,
                "permutations": p["permutations"], "cohorts_sha256": details["cohorts_sha256"],
                "job_json": json.dumps(details, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False)})

    coil_rows = [{"run_id": p["run_id"], "cohort": p["current_campaign"], "role": role,
                  "coil_id": coil, "n_rows": n["n_model"], "complete": complete(n),
                  "n_drawn": len(drawn[role].get(coil, []))}
                 for role in (REFERENCE, CURRENT) for coil, n in sorted(counts[role].items())]
    compared = [{"run_id": p["run_id"], "cohort": p["current_campaign"], "role": role,
                 "coil_id": coil, "segmentation_id": r}
                for role in (REFERENCE, CURRENT) for coil in sorted(drawn[role])
                for r in drawn[role][coil]]
    # An attempt of this run that failed before its check row may have recorded its coils, or
    # its coils and its rows (each merge is atomic): a repair goes on only if it records the
    # same ones, which the merges then rewrite.
    earlier = recorded_attempt(store, p["run_id"], p["current_campaign"])
    now = {"coils": sorted((r["role"], r["coil_id"], r["n_rows"], r["complete"], r["n_drawn"])
                           for r in coil_rows),
           "rows": sorted((r["role"], r["coil_id"], r["segmentation_id"]) for r in compared)}
    if any(earlier[k] and earlier[k] != now[k] for k in ("coils", "rows")):
        raise Refused(f"an earlier attempt of run {p['run_id']} recorded other coils or rows "
                      f"for {p['current_campaign']!r} and wrote no check: start a new run")
    # The coils and the rows first, by key; the check's row last: until it is written, nothing
    # counts.
    store.merge(DRIFT_COILS_TABLE, coil_rows, keys=["run_id", "cohort", "role", "coil_id"])
    store.merge(DRIFT_ROWS_TABLE, compared, keys=["run_id", "cohort", "segmentation_id"])
    store.append(DRIFT_TABLE, [row])
    print(f"[drift_check] {p['current_campaign']} against {p['reference_campaign']} ({uri}): "
          f"p = {row['p_value']:.4f}, {'DRIFT' if row['drift'] else 'no drift detected'} at "
          f"alpha {p['alpha']}; {m_c} + {n_c} coils, {len(ids[REFERENCE])} + "
          f"{len(ids[CURRENT])} rows; run {p['run_id']}")
    out = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
    out["before_the_draws"] = before
    return out
