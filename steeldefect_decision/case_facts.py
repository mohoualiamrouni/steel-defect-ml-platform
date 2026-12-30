"""What the store holds of a complaint: the facts of its case file (``case.py`` writes them).

A complaint names a coil, the run of the decision step whose plan it was cut by, and a place on it,
known to within a tolerance. From the store alone, :func:`case_file` gathers the facts for three
parts of an 8D report: the problem (D2), what else was sold with it (D3), and why the inspection
promised this quality (D4). What a file quotes stays in a :class:`Row`, with the table and the key
that hold it, and what it computes names its tables: each figure that a person or a program takes
from the file can be checked against the store.

No model is loaded, no label is read and nothing of the simulator's truth, and no cause is named:
the store says what the inspection knew when it promised a quality, not why a defect was made. What
else the store cannot tell is in :data:`NOTES`, which the text and the JSON of a file both give.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from datamining.cutting.plan_rows import settings_of
from steeldefect_platform.contract import (
    CHAMPION_MOVES_TABLE, COILS_TABLE, DECISION_IMAGES_TABLE, DECISIONS_TABLE, DRIFT_COILS_TABLE,
    DRIFT_TABLE, IMAGES_TABLE, KEYS, MANIFEST_TABLE, PLAN_DEFECTS_TABLE, PLAN_PIECES_TABLE,
    PLANS_TABLE, plan_faults,
)
from steeldefect_platform.obt_schema import OBT_TABLE, table_columns
from steeldefect_platform.storage import in_utc, time_zone

#: What the parts of a ``source_version`` say of the rows that carry it.
SOURCES = {
    "neu-det-v1": "The images of the defects are real and public (NEU-DET).",
    "sim-coil-v1": "The coil, its customer, its steel grade, the places of the defects and the "
                   "times of the inspection are simulated. So are the severities that taught the "
                   "severity model: the qualities and their chances follow the simulator's rule, "
                   "and are no measurement of steel. The times of the plan, of the moves and of "
                   "the drift checks are those at which they were made.",
    "ci-fixture": "The vectors that the classifier read are synthetic: the classes that it gives "
                  "say nothing of the images."}
#: What a reader must know of the facts, and cannot see in them.
NOTES = {
    "place": "Places are counted in metres from the head of the coil, the end that the inspection "
             "saw first, and across it from the edge where the inspection counts 0, which the "
             "store does not name. From the other end of the coil, a place is its length minus "
             "what was counted.",
    "pieces": "The complaint may be about any of the pieces that its tolerance reaches.",
    "missed": "The store cannot tell a defect that the inspection missed from one made after it.",
    "taught": "What a model says of an image that taught it is no test of it. Nor is what the "
              "classifier says of an image on which the A/B gate judged its promotion: it may have "
              "been chosen for that.",
    "sold": "Every piece of the run that is not scrap is taken as sold: the store does not say "
            "what was delivered. A coil of which the store holds no plan of this run is in no "
            "total, and the file does not name it: the decision step plans none without a recorded "
            "defect and none kept to test the models, and a plan may have been lost. A coil whose "
            "customer the store does not state is in the totals of the run only. The pieces of a "
            "plan that does not say which defects it was made from (P3's) count as pieces without "
            "a recorded defect.",
    "faults": "A plan at fault is left by a run that did not finish, by rows that were lost or are "
              "held twice, by a new inspection of its coil, or by another job that planned under "
              "the name of the run. The totals count its rows as the store holds them: they may be "
              "too small, too large or right.",
    "chances": "A chance is what the models saw in the defects recorded on a piece, taken as "
               "independent. It allows for no defect that was not recorded, and for nothing that "
               "the severity model was not taught, such as the scrap bands of a simulated coil. "
               "No model was asked about a piece without a recorded defect.",
    "scrapped": "A complaint about a scrapped piece means another run, coil or place, or a piece "
                "that left although it was scrapped.",
    "moves": "`@champion` names the version of the classifier in use. A move made by hand in the "
             "registry leaves no row in the store, and the row of one that is `pending` or "
             "`unknown` does not give its outcome: it may have been applied.",
    "plans": "That the coil was cut by this plan is what the complaint says, not the store.",
    "drift": "A drift check compares the images of a campaign with those of another, its "
             "reference. A campaign, or a coil without one, for which no check is given here was "
             "not checked: its images may have drifted, and the store does not say.",
    "cause": "Why a defect was made is not in the store.",
    "computed": "A row of the store is quoted with its table and its key. The class and the "
                "severity of a defect are those of its row in `cutting_plan_defects`: "
                "`obt_segmentations` holds those that the last classifier gave it. The rest is "
                "computed: the distances, and what is said of the inspection, from "
                "`obt_segmentations`; the chances and the counts of defects from "
                "`cutting_plan_defects`; the totals from the `cutting_plans` of the run, their "
                "`cutting_plan_pieces` and the customers of `coils`; the faults of these plans by "
                "the checks of `steeldefect_platform/contract.py` that read no table but these, "
                "`cutting_plan_defects` and `obt_segmentations`; whether an image taught a model "
                "from `model_training_images`, and whether the gate judged the promotion of the "
                "classifier on it from `ab_decision_images`."}
#: What a file quotes of a row besides its key, by table: the columns that must hold a value for the
#: file to say what it says, then those that it can do without.
QUOTED: Dict[str, Tuple[Sequence[str], Sequence[str]]] = {
    COILS_TABLE: ((), ("customer", "grade", "length_m", "width_m", "source_version")),
    PLANS_TABLE: ((), ("run_id", "coil_id", "n_pieces", "policy", "cut_cost", "config_json",
                       "classifier_model_version", "severity_model_version", "source_version",
                       "created_ts")),
    PLAN_PIECES_TABLE: (("x0_m", "x1_m", "y0_m", "y1_m", "area_m2", "grade"), ("grade_chance",)),
    PLAN_DEFECTS_TABLE: (("piece_idx", "area_frac", "class_probabilities", "severity",
                          "severity_lo", "severity_hi", "p_grade_a", "p_grade_b", "p_grade_c",
                          "p_scrap"), ()),
    OBT_TABLE: (("image_id", "line_id", "event_ts", "pos_x_m", "pos_y_m"),
                ("campaign_id", "source_version")),
    IMAGES_TABLE: ((), ("image_uri", "source_version")),
    CHAMPION_MOVES_TABLE: (("kind", "status", "moved_ts"), ("detail", "reason", "champion_after")),
    DECISIONS_TABLE: ((), ("promotion_status", "promotion_detail", "champion_after")),
    DRIFT_COILS_TABLE: (("n_drawn",), ()),
    DRIFT_TABLE: (("reference_cohort", "drift"),
                  ("embedding_model_uri", "p_value", "alpha", "checked_ts")),
}
#: What the row of a plan must hold: the plans of P3's job have no models.
WHOLE_PLAN = ("n_pieces", "policy", "config_json", "classifier_model_version",
              "severity_model_version", "created_ts")
#: A decision has one row for each event, and a promotion that failed may be tried again.
_KEYS = {**KEYS, DECISIONS_TABLE: ("decision_id", "event", "event_ts")}
#: The columns that say of a move of ``@champion`` when it was, of what kind, its status and what
#: was done, by the table that holds it.
_MOVE = {CHAMPION_MOVES_TABLE: ("moved_ts", "kind", "status", "detail"),
         DECISIONS_TABLE: ("event_ts", "event", "promotion_status", "promotion_detail")}
APPLIED = "applied"
SCRAP = "scrap"
#: The tables that say what a plan cut and what was recorded there: the contract's checks that read
#: no other tell a plan whose rows do not agree.
OF_A_PLAN = (PLANS_TABLE, PLAN_PIECES_TABLE, PLAN_DEFECTS_TABLE, COILS_TABLE, OBT_TABLE)
#: A place this close to a piece (m) is on it: the ends of the pieces are printed to the centimetre,
#: and a place on a cut belongs to the pieces on both sides.
ON_THE_CUT_M = 0.01


@dataclass(frozen=True)
class Complaint:
    """What the customer says: the plan that the coil was cut by (its run), where on the coil, to
    within ``tolerance_m``, and their ``words``, kept as they are."""
    run_id: str
    coil_id: str
    x_m: float
    y_m: float
    tolerance_m: float = 1.0
    words: str = ""
    origin: str = "simulated"


@dataclass(frozen=True)
class Row:
    """A row of the store: its table, its key, and the values that the file quotes."""
    table: str
    key: Mapping[str, Any]
    values: Mapping[str, Any]

    def __getitem__(self, column: str) -> Any:
        return self.values[column] if column in self.values else self.key[column]

    @property
    def address(self) -> str:
        """Where the row is, as a text cites it."""
        key = ", ".join(f"{name}={value}" for name, value in self.key.items())
        return f"`{self.table.split('.')[-1]}` ({key})"


def _plain(value: Any, kind: str, zone: Optional[str] = None) -> Any:
    """A value of a column of this type in plain Python: NULL and NaN as None, a time as text in
    UTC (``zone`` is that of a time that does not say its own)."""
    if pd.isna(value):
        return None
    if kind == "BOOLEAN":
        return bool(value)
    if kind in ("INT", "BIGINT"):
        return int(value)
    if kind == "TIMESTAMP":
        return in_utc(value, zone).isoformat()
    return float(value) if kind in ("DOUBLE", "FLOAT") else str(value)


def rows(store, table: str, where: str, params: Mapping[str, Any]) -> List[Row]:
    """The rows of a table that meet a condition, by key; none if the store has no such table. A
    table from before the decision step gave it its columns raises LookupError, and so does a row
    without a value that the file cannot do without."""
    if not store.has_table(table):
        return []
    keys, kinds, zone = _KEYS[table], dict(table_columns(table)), time_zone(store)
    needed, optional = QUOTED[table]
    columns = [*keys, *(c for c in (*needed, *optional) if c not in keys)]
    absent = sorted(set(columns) - set(store.columns(table)))
    if absent:
        raise LookupError(f"{table} has no column {', '.join(absent)}: this store is from before "
                          f"the decision step")
    found = store.query(f"SELECT {', '.join(columns)} FROM {table} WHERE {where}"
                        f" ORDER BY {', '.join(keys)}", dict(params))
    out = []
    for values in found.itertuples(index=False, name=None):
        row = {c: _plain(v, kinds[c], zone) for c, v in zip(columns, values)}
        out.append(Row(table, {c: row.pop(c) for c in keys}, row))
        empty = [c for c in (*keys, *needed) if out[-1][c] is None]
        if empty:
            raise LookupError(f"{out[-1].address} does not give its {', '.join(empty)}")
    return out


def _coil_and_plans(store, complaint: Complaint) -> Tuple[Row, Row, List[str]]:
    """The coil, the plan that the complaint's run made of it, and its other plans."""
    coils = rows(store, COILS_TABLE, "coil_id = :coil", {"coil": complaint.coil_id})
    if not coils:
        raise LookupError(f"the store has no coil {complaint.coil_id!r}")
    plans = rows(store, PLANS_TABLE, "coil_id = :coil", {"coil": complaint.coil_id})
    of_the_run = [p for p in plans if p["run_id"] == complaint.run_id]
    if len(of_the_run) != 1:
        planned = ", ".join(p["run_id"] or "one without a name" for p in plans) or "none"
        clean = "" if plans or _recorded(store, complaint.coil_id) else (
            ". It holds no recorded defect of this coil, and the decision step plans no such coil")
        raise LookupError(f"the store has {len(of_the_run)} plans of the coil "
                          f"{complaint.coil_id!r} from the run {complaint.run_id!r}, not one; the "
                          f"runs that planned it: {planned}{clean}")
    [plan] = of_the_run
    empty = [c for c in WHOLE_PLAN if plan[c] is None]
    if empty:
        raise LookupError(f"the plan {plan['plan_id']!r} is not one of the decision step: its row "
                          f"does not give its {', '.join(empty)}")
    return coils[0], plan, [p["plan_id"] for p in plans if p is not plan]


def _recorded(store, coil_id: str) -> List[Row]:
    """The defects that the inspection recorded on a coil, each with its place."""
    return rows(store, OBT_TABLE, "coil_id = :coil AND defect_kind = 'local'", {"coil": coil_id})


def how_far(piece: Row, x: float, y: float) -> float:
    """The distance from a place to a piece (m): 0 inside it and on its edges."""
    return float(np.hypot(max(piece["x0_m"] - x, x - piece["x1_m"], 0.0),
                          max(piece["y0_m"] - y, y - piece["y1_m"], 0.0)))


def _registered(model_uri: str) -> Dict[str, Any]:
    """The name and the version in the address of a model, ``models:/name/version``."""
    name, version = model_uri[len("models:/"):].rsplit("/", 1)
    return {"name": name, "version": int(version)}


def _taught_by(store, model_uri: str) -> Optional[set]:
    """The images in the training manifest of a registered version, or None if the store holds no
    manifest of it."""
    if not store.has_table(MANIFEST_TABLE):
        return None
    held = store.query(f"SELECT image_id FROM {MANIFEST_TABLE}"
                       f" WHERE model_name = :name AND model_version = :version",
                       _registered(model_uri))
    return set(held["image_id"]) or None


def _judged_on(store, model_uri: str) -> set:
    """The images on which the A/B gate judged whether a registered version should be promoted."""
    if not (store.has_table(DECISIONS_TABLE) and store.has_table(DECISION_IMAGES_TABLE)):
        return set()
    held = store.query(f"SELECT i.image_id FROM {DECISION_IMAGES_TABLE} i JOIN {DECISIONS_TABLE} d"
                       f" ON d.decision_id = i.decision_id WHERE d.model_name = :name"
                       f" AND d.model_b_version = :version", _registered(model_uri))
    return set(held["image_id"])


def _defects(store, plan: Row, cut: Mapping[int, Row], x: float, y: float) -> List[Dict[str, Any]]:
    """The defects that the plan was made from, the nearest to the place first: their rows, that
    of their piece, their distance to the place, whether their image taught the two models that
    the plan names, and whether the gate judged the promotion of the classifier on it. A plan that
    has not one row for each defect of its coil, as when its run stopped on its way, raises
    LookupError: its file would say that nothing is recorded where a defect is, or count one
    twice."""
    places = {r["segmentation_id"]: r for r in _recorded(store, plan["coil_id"])}
    found = rows(store, PLAN_DEFECTS_TABLE, "plan_id = :plan", {"plan": plan["plan_id"]})
    if (sorted(known["segmentation_id"] for known in found) != sorted(places)
            or len(cut) != plan["n_pieces"]):
        raise LookupError(f"the plan {plan['plan_id']!r} has {len(cut)} of its {plan['n_pieces']} "
                          f"pieces and {len(found)} defects, and its coil has {len(places)}: its "
                          f"run did not finish, the store lost rows or holds one twice, or the "
                          f"coil was inspected again since")
    images = {r["image_id"]: r for r in rows(
        store, IMAGES_TABLE, f"image_id IN (SELECT image_id FROM {OBT_TABLE} WHERE coil_id ="
                             f" :coil)", {"coil": plan["coil_id"]})}
    taught = {"classifier": _taught_by(store, plan["classifier_model_version"]),
              "severity_model": _taught_by(store, plan["severity_model_version"])}
    judged = _judged_on(store, plan["classifier_model_version"])
    out = []
    for known in found:
        place = places[known["segmentation_id"]]
        image = place["image_id"]
        out.append({
            "known": known, "place": place, "image": images[image],
            "piece": cut[known["piece_idx"]],
            "distance_m": float(np.hypot(place["pos_x_m"] - x, place["pos_y_m"] - y)),
            "taught": {what: None if held is None else image in held
                       for what, held in taught.items()},
            "judged_the_promotion": image in judged})
    return sorted(out, key=lambda d: (d["distance_m"], d["known"]["segmentation_id"]))


def chances(defects: Sequence[Row]) -> Optional[Dict[str, float]]:
    """The chance that a piece with these defects is of each quality or better, as its plan
    computed it; None without a defect, about which no model was asked."""
    if not defects:
        return None
    each = np.cumsum([[d["p_grade_a"], d["p_grade_b"], d["p_grade_c"]] for d in defects], axis=1)
    return dict(zip("ABC", np.minimum(each, 1.0).prod(axis=0).tolist()))


def _pieces(cut: Mapping[int, Row], defects: Sequence[Mapping[str, Any]], x: float, y: float
            ) -> List[Dict[str, Any]]:
    """The pieces of a plan: their row, their distance to the place, and what their recorded
    defects say."""
    on: Dict[int, List[Row]] = {piece: [] for piece in cut}
    for d in defects:
        on[d["known"]["piece_idx"]].append(d["known"])
    return [{"piece": piece, "distance_m": how_far(piece, x, y), "recorded_defects": len(on[k]),
             "chances": chances(on[k])} for k, piece in cut.items()]


def _inspection(store, coil_id: str, defects: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the rows of a coil's defects say of its inspection: how many it recorded, on which
    lines, from when to when, and in which campaigns; and how many groups of defects, which have
    no place."""
    seen = [d["place"] for d in defects]
    times = sorted((p["event_ts"] for p in seen), key=pd.Timestamp)
    groups = store.query(f"SELECT COUNT(*) AS n FROM {OBT_TABLE} WHERE coil_id = :coil"
                         f" AND defect_kind = 'group'", {"coil": coil_id})
    return {"recorded_defects": len(seen), "recorded_groups": int(groups["n"].iloc[0]),
            "lines": sorted({p["line_id"] for p in seen}),
            "first_ts": times[0] if times else None, "last_ts": times[-1] if times else None,
            "campaigns": sorted({p["campaign_id"] for p in seen} - {None})}


def _sold_in_the_run(store, run_id: str, customer: Optional[str] = None) -> List[Dict[str, Any]]:
    """The pieces of a run, or those of a customer's coils, by the quality they are sold as: how
    many, their area (None if one does not state it), how many have a recorded defect, and how many
    of these the models expect to be worse than that quality (None if there is none, or if one has
    no chance on record)."""
    theirs = "" if customer is None else (f" AND p.coil_id IN (SELECT coil_id FROM {COILS_TABLE}"
                                          f" WHERE customer = :customer)")
    found = store.query(
        f"SELECT k.grade, COUNT(*) AS pieces, SUM(k.area_m2) AS area_m2,"
        f" COUNT(k.area_m2) AS measured, COUNT(d.n) AS with_defects,"
        f" SUM(CASE WHEN d.n IS NULL THEN 0.0 ELSE 1.0 - k.grade_chance END) AS worse,"
        f" SUM(CASE WHEN d.n IS NOT NULL AND k.grade_chance IS NULL THEN 1 ELSE 0 END) AS unstated"
        f" FROM {PLAN_PIECES_TABLE} k JOIN {PLANS_TABLE} p ON p.plan_id = k.plan_id"
        f" LEFT JOIN (SELECT plan_id, piece_idx, COUNT(*) AS n FROM {PLAN_DEFECTS_TABLE}"
        f" GROUP BY plan_id, piece_idx) d ON d.plan_id = k.plan_id AND d.piece_idx = k.piece_idx"
        f" WHERE p.run_id = :run AND k.grade <> '{SCRAP}'{theirs}"
        f" GROUP BY k.grade ORDER BY k.grade",
        {"run": run_id, **({} if customer is None else {"customer": customer})})
    return [{"quality": r.grade, "pieces": int(r.pieces),
             "area_m2": float(r.area_m2) if r.measured == r.pieces else None,
             "with_a_recorded_defect": int(r.with_defects),
             "expected_worse": None if r.unstated or not r.with_defects else float(r.worse)}
            for r in found.itertuples(index=False)]


def _at_fault(store, run_id: str, customer: Optional[str], faults: Mapping[str, List[str]]
              ) -> List[Dict[str, Any]]:
    """The plans of a run in which the contract finds ``faults``, with their coil, and whether it is
    one of the ``customer`` (None if the store does not state one of the two). The other customers
    are not named: what is written from the file goes to this one."""
    found = store.query(f"SELECT DISTINCT p.plan_id, p.coil_id, c.customer FROM {PLANS_TABLE} p"
                        f" LEFT JOIN {COILS_TABLE} c ON c.coil_id = p.coil_id"
                        f" WHERE p.run_id = :run ORDER BY p.plan_id", {"run": run_id})
    return [{"plan_id": p.plan_id, "coil_id": p.coil_id, "of_the_customer":
             None if customer is None or pd.isna(p.customer) else p.customer == customer,
             "found": faults[p.plan_id]}
            for p in found.itertuples(index=False) if p.plan_id in faults]


def move_of(row: Row) -> Tuple[pd.Timestamp, str, str, Optional[str]]:
    """When a move of ``@champion`` was, its kind, its status, and what the store says was done."""
    when, kind, status, detail = (row[column] for column in _MOVE[row.table])
    return pd.Timestamp(when), kind, status, detail


def _tried(known: Sequence[Row]) -> List[Row]:
    """The moves of ``@champion`` that these rows tell, in time: the first champion, the rollbacks,
    the gate's promotions, and a decision to promote as long as no row gives its outcome."""
    settled = {r["decision_id"] for r in known
               if r.table == DECISIONS_TABLE and r["event"] == "promotion"}
    return sorted((r for r in known if r.table == CHAMPION_MOVES_TABLE or r["event"] == "promotion"
                   or r["promotion_status"] == "pending" and r["decision_id"] not in settled),
                  key=lambda r: move_of(r)[0])


def _champion(store, model_uri: str, planned: pd.Timestamp) -> Tuple[List[Row], Optional[Row]]:
    """The moves of ``@champion`` that were applied or may have been, in time, and the last row on
    record of it when the plan was made. That one may be of a move that was refused or failed: it
    moved nothing, but its row holds what the alias read. It may also be a decision whose outcome
    came after the plan."""
    known = [row for table in (CHAMPION_MOVES_TABLE, DECISIONS_TABLE) for row in rows(
        store, table, "model_name = :name", {"name": _registered(model_uri)["name"]})]
    then = _tried([row for row in known if move_of(row)[0] <= planned])
    return ([move for move in _tried(known) if move_of(move)[2] in (APPLIED, "unknown", "pending")],
            then[-1] if then else None)


def _checks(store, coil_id: str) -> List[Dict[str, Row]]:
    """The drift checks that this coil was in, as one of the campaign that was checked or of its
    reference."""
    return [{"coil": coil, "check": check}
            for coil in rows(store, DRIFT_COILS_TABLE, "coil_id = :coil", {"coil": coil_id})
            for check in rows(store, DRIFT_TABLE, "run_id = :run AND cohort = :cohort",
                              {"run": coil["run_id"], "cohort": coil["cohort"]})]


def _every_row(part: Any) -> Iterator[Row]:
    """The rows that a part of the file holds."""
    if isinstance(part, Row):
        yield part
    elif isinstance(part, (dict, list)):
        for held in part.values() if isinstance(part, dict) else part:
            yield from _every_row(held)


def case_file(store, complaint: Complaint) -> Dict[str, Any]:
    """The facts of a complaint. Its own coil or plan raises LookupError if the store does not hold
    it whole, or if the rows of the plan do not agree; a place farther than the tolerance from the
    coil, or a tolerance that is no distance, ValueError."""
    within = complaint.tolerance_m
    if not 0 <= within < np.inf:
        raise ValueError(f"the tolerance is a distance in metres, not {within}")
    coil, plan, other_plans = _coil_and_plans(store, complaint)
    x, y = complaint.x_m, complaint.y_m
    cut = {p["piece_idx"]: p for p in rows(store, PLAN_PIECES_TABLE, "plan_id = :plan",
                                           {"plan": plan["plan_id"]})}
    defects = _defects(store, plan, cut, x, y)
    faults = plan_faults(store, complaint.run_id, OF_A_PLAN)
    if plan["plan_id"] in faults:
        raise LookupError(f"the rows of the plan {plan['plan_id']!r} do not agree: "
                          f"{'; '.join(faults[plan['plan_id']])}")
    pieces = _pieces(cut, defects, x, y)
    near = sorted((p for p in pieces if p["distance_m"] <= max(within, ON_THE_CUT_M)),
                  key=lambda p: (p["distance_m"], p["piece"]["piece_idx"]))
    if not near:
        raise ValueError(f"({x}, {y}) is not on the coil {complaint.coil_id!r}, which is "
                         f"{coil['length_m']} m long and {coil['width_m']} m wide")
    reached = {p["piece"]["piece_idx"] for p in near}
    constraints, _, _, promise = settings_of(plan["config_json"])
    moves, then = _champion(store, plan["classifier_model_version"],
                            pd.Timestamp(plan["created_ts"]))
    parts = {
        "D2": {"coil": coil, "inspection": _inspection(store, complaint.coil_id, defects),
               "pieces": near,
               "defects_at_the_place": [d for d in defects if d["distance_m"] <= within],
               "other_defects_of_the_pieces": [d for d in defects if d["distance_m"] > within
                                               and d["known"]["piece_idx"] in reached],
               "nearest_defect": defects[0] if defects else None},
        "D3": {"other_pieces_of_the_coil": [p for p in pieces if p["piece"]["grade"] != SCRAP
                                            and p["piece"]["piece_idx"] not in reached],
               "sold_to_the_customer": None if coil["customer"] is None else _sold_in_the_run(
                   store, complaint.run_id, coil["customer"]),
               "sold_in_the_run": _sold_in_the_run(store, complaint.run_id),
               "plans_at_fault": _at_fault(store, complaint.run_id, coil["customer"], faults)},
        "D4": {"plan": plan, "other_plans_of_the_coil": other_plans,
               "severity_below": dict(zip(constraints.grade_names,
                                          constraints.quality_thresholds)),
               "chance_asked": promise,
               "champion_on_record_at_the_plan": then, "champion_moves": moves,
               "drift_checks": _checks(store, complaint.coil_id)}}
    sources = sorted({r["source_version"] for r in _every_row(parts)
                      if r.values.get("source_version") is not None})
    said = [text for part, text in SOURCES.items() if any(part in s for s in sources)]
    return {"complaint": dataclasses.asdict(complaint), "sources": sources,
            "notes": {"sources": " ".join([f"The complaint is {complaint.origin}.", *said]),
                      **NOTES}, **parts}
