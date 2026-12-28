"""The decision step: a cutting plan for each coil, from the predictions of a registered head,
written to the store with the versions that made it.

For every coil of the splits it plans, :func:`decide`

1. reads from the store where the coil's defects lie and their embeddings, and gets the class
   probabilities that a registered head gives them (by default the version at ``@champion``);
2. plans the coil by the configured policy (:mod:`steeldefect_decision.planning`) for what the
   registered severity model makes of them, and writes the plan (``cutting_plans``), its pieces
   (``cutting_plan_pieces``) and what it was made from, defect by defect
   (``cutting_plan_defects``): the plan can be made again from its rows, and a piece traced to its
   defects and their images;
3. writes each defect's severity and its interval (nominal 90%:
   :mod:`steeldefect_decision.severity` says what that is worth), at the head's likeliest class, in
   its OBT row, if that row names the head that planned: a row never holds the class of one head
   and the severity of another.

It reads no true severity and no label. The severity model was taught before
(:mod:`steeldefect_decision.campaign`), and the store must say by which images. The caller gives
the area of each defect, as a measurement would. What the rows say of a plan's value is what the
models believe:
``expected_value`` is no measure of a head, and what a plan is worth under the simulator's rule is
elsewhere (:mod:`steeldefect_decision.evaluation`).
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from datamining.cutting.constraints import CuttingConstraints, severity_grades
from datamining.cutting.guillotine_optimizer import describe
from datamining.cutting.plan_rows import (
    bring_up_to_date, coil_sources, config_of, plan_rows, source_of,
)
from steeldefect_decision import planning
from steeldefect_platform.contract import (
    IMAGES_TABLE, KEYS, MANIFEST_TABLE, PLAN_DEFECTS_TABLE, PLAN_PIECES_TABLE, PLANS_TABLE,
    TEST_SPLIT,
)
from steeldefect_platform.obt_schema import OBT_TABLE

#: The columns of ``cutting_plan_defects`` that hold the chance of each grade, best first.
CHANCES = ("p_grade_a", "p_grade_b", "p_grade_c", "p_scrap")


@dataclass(frozen=True)
class DecisionConfig:
    """What the step plans with. The cost of a cut (in m² of grade A) and the grid of cut positions
    have no default. With free cuts the best plan cuts out every defect, whatever its class, and
    what the models say hardly matters: the cost is a price that whoever plans has to name."""
    cut_cost: float
    grid: Tuple[int, int]
    policy: str = planning.EXPECTED
    splits: Tuple[str, ...] = ("pool", "ab_slice")
    model_name: str = "steeldefect_perception"
    severity_name: str = "steeldefect_severity"

    def __post_init__(self) -> None:
        if TEST_SPLIT in self.splits:
            raise ValueError("no coil of the test is planned in a store: a registered evaluation "
                             "reads the test, once")
        if self.policy not in planning.POLICIES:
            raise ValueError(f"{self.policy!r} is not one of the policies {planning.POLICIES}")
        if len(self.grid) != 2 or min(self.grid) < 1:
            raise ValueError(f"a grid is two whole numbers, 1 or more, not {self.grid}")
        self.constraints                            # refuses a cost that is no price

    @property
    def constraints(self) -> CuttingConstraints:
        return CuttingConstraints(cut_cost=self.cut_cost)

    @property
    def columns(self) -> Dict[str, Any]:
        """What the row of a plan says of this configuration. Two of the policies take a defect's
        grade for certain: they promise nothing."""
        promise = planning.PROMISE if self.policy == planning.EXPECTED else None
        return config_of(self.constraints, self.grid, self.policy, promise)


def defects_to_plan(store, splits: Sequence[str]) -> pd.DataFrame:
    """The local defects of the coils that hold the images of these ``splits``, coil by coil. A
    coil that also holds an image of another split raises, or a defect whose image the store does
    not hold: its plan would need that one too."""
    found = store.query(
        f"SELECT o.coil_id, o.segmentation_id, o.pos_x_m, o.pos_y_m, o.coil_length_m,"
        f" o.coil_width_m, o.defect_type, o.classifier_model_version, o.source_version, i.split"
        f" FROM {OBT_TABLE} o LEFT JOIN {IMAGES_TABLE} i ON i.image_id = o.image_id"
        f" WHERE o.defect_kind = 'local' ORDER BY o.coil_id, o.segmentation_id")
    wanted = found["split"].isin(splits)
    mixed = sorted(set(found["coil_id"][wanted]) & set(found["coil_id"][~wanted]))
    if mixed:
        raise ValueError(f"{len(mixed)} coil(s) also hold an image of a split that is not planned, "
                         f"or a defect whose image is unknown, e.g. {mixed[:3]}: a plan needs "
                         f"every defect of its coil")
    if not wanted.any():
        raise ValueError(f"the store holds no defect of the splits {tuple(splits)}")
    return found[wanted].reset_index(drop=True)


def coils_of(defects: pd.DataFrame) -> List[planning.Coil]:
    """The coils that these defects lie on, sorted; ``defects`` has the columns of the OBT."""
    size = defects[["coil_length_m", "coil_width_m"]].to_numpy(dtype=float)
    x, y = (defects[c].to_numpy(dtype=float) for c in ("pos_x_m", "pos_y_m"))
    out = []
    for coil_id, mine in defects.groupby("coil_id", sort=True).indices.items():
        if not (size[mine] == size[mine[0]]).all():                         # nor is a NULL one
            raise ValueError(f"the defects of the coil {coil_id} do not state one size of it")
        out.append(planning.Coil(str(coil_id), *size[mine[0]].tolist(), mine, x[mine], y[mine]))
    return out


def _known(model, config: DecisionConfig, p: np.ndarray, area: np.ndarray) -> Dict[str, np.ndarray]:
    """What the step knows of each defect: the class probabilities ``p``, the area, the severity and
    its interval at the likeliest class, the chance of each grade, and what the policy believes of
    the grade."""
    thresholds = config.constraints.quality_thresholds
    severity, low, high = model.severity(p.argmax(axis=1), area)
    return {"classes": p, "area": area, "severity": severity, "low": low, "high": high,
            "chances": model.grade_chances(p, area, thresholds),
            "believed": planning.believed_grades(config.policy, model, p[None], area,
                                                 thresholds)[0]}


def _rows_of(coil: planning.Coil, known: Mapping[str, np.ndarray], names: Sequence[str],
             class_names: Sequence[str], config: DecisionConfig, plan_id: str,
             stamp: Mapping[str, Any]):
    """The rows of one coil's plan: the plan's, its pieces', its defects' (``names``).

    A piece has the grade that the plan promises (:func:`planning.promised_grades`), with the
    chance that it is at least that good. Its severity interval goes from the worst lower end to
    the worst upper end of its defects', and it is uncertain when the two are of different
    grades."""
    constraints = config.constraints
    planner = coil.planner(constraints, config.grid)
    [plan] = planning.plans(planner, known["believed"][None])
    promised = planning.promised_grades(planner, plan, known["believed"])
    row, pieces = plan_rows(describe(planner, plan, promised, known["severity"], constraints),
                            plan_id, coil.coil_id, **stamp)
    held = planner.inside(plan)                                       # (pieces, defects)
    chance = planner.piece_chances(plan, known["chances"])[np.arange(len(plan)), promised]
    expected = planner.expected_piece_values(plan, known["chances"])
    low, high = (np.where(held, known[end], 0.0).max(axis=1, initial=0.0)
                 for end in ("low", "high"))
    uncertain = np.not_equal(*(severity_grades(end, constraints.quality_thresholds)
                               for end in (low, high)))
    for k, piece in enumerate(pieces):
        piece.update(sev_lo=float(low[k]), sev_hi=float(high[k]),
                     grade_uncertain=bool(uncertain[k]), grade_chance=float(chance[k]),
                     expected_value=float(expected[k]))
    row.update(n_uncertain_pieces=int(uncertain.sum()),
               expected_value=float(expected.sum() - constraints.cut_cost * row["n_cuts"]))
    defects = [{"plan_id": plan_id, "segmentation_id": str(name),
                "piece_idx": int(held[:, d].argmax()), "area_frac": float(known["area"][d]),
                "class_probabilities": json.dumps(dict(zip(class_names,
                                                           known["classes"][d].tolist()))),
                "severity": float(known["severity"][d]), "severity_lo": float(known["low"][d]),
                "severity_hi": float(known["high"][d]),
                **{column: float(v) for column, v in zip(CHANCES, known["chances"][d])}}
               for d, name in enumerate(names)]
    return row, pieces, defects


def declared_versions(store, model_name: str) -> Set[int]:
    """The versions of ``model_name`` that the store names the training images of."""
    if not store.has_table(MANIFEST_TABLE):
        return set()
    found = store.query(f"SELECT DISTINCT model_version FROM {MANIFEST_TABLE}"
                        f" WHERE model_name = :name", {"name": model_name})
    return {int(v) for v in found["model_version"]}


def _settings(config_json: str) -> Dict[str, Any]:
    """A plan's configuration as one mapping, the constraints beside the rest."""
    config = json.loads(config_json)
    return {**config.pop("constraints"), **config}


def _check_run(store, run_id: str, made_with: Mapping[str, str]) -> None:
    """A run plans with one head, one severity model and one configuration: raise if its plans
    in the store were made with others."""
    held = store.query(f"SELECT DISTINCT {', '.join(made_with)} FROM {PLANS_TABLE}"
                       f" WHERE run_id = :run_id", {"run_id": run_id})
    for row in held.to_dict("records"):
        other = {name for name, value in made_with.items() if row[name] != value}
        if "config_json" in other and isinstance(row["config_json"], str):
            mine, its = _settings(made_with["config_json"]), _settings(row["config_json"])
            other.remove("config_json")
            other |= {name for name in {**mine, **its} if mine.get(name) != its.get(name)}
        if other:
            raise ValueError(f"the run {run_id!r} has plans made with another "
                             f"{', '.join(sorted(other))}: planning with these needs another "
                             f"run_id")


def open_run(store, run_id: str, config: DecisionConfig,
             head_version: Optional[int] = None) -> str:
    """The registry URI of the head that the run ``run_id`` plans with, ``head_version`` or the one
    at ``@champion``. The plans' tables are created or brought up to date; a head that the registry
    does not hold raises, and so does a name that plans made otherwise already have."""
    from mlflow.tracking import MlflowClient

    from steeldefect_active_learning.ab_testing.promotion import version_uri
    from steeldefect_platform.mlflow_registry import alias_version

    held = {int(v.version) for v in
            MlflowClient().search_model_versions(f"name = '{config.model_name}'")}
    if not held:
        raise ValueError(f"the registry holds no version of {config.model_name}")
    version = alias_version(config.model_name) if head_version is None else int(head_version)
    if version is None:
        raise ValueError(f"{config.model_name} has no @champion: name the version to plan with")
    if version not in held:
        raise ValueError(f"the registry holds the versions {sorted(held)} of {config.model_name}, "
                         f"and no {version}")
    head_uri = version_uri(config.model_name, version)
    bring_up_to_date(store, (PLANS_TABLE, PLAN_PIECES_TABLE, PLAN_DEFECTS_TABLE))
    _check_run(store, run_id, {"classifier_model_version": head_uri,
                               "config_json": config.columns["config_json"]})
    return head_uri


def decide(store, areas: Mapping[str, float], run_id: str, severity_version: int,
           config: DecisionConfig, head_version: Optional[int] = None,
           now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Plan the coils of ``config.splits`` with the head ``head_version`` (default: the one at
    ``@champion``) and the severity model ``severity_version``, both loaded from the registry: a
    plan names the artifacts that made it. ``areas`` gives each defect's area, a share of its
    image's (above 0, at most 1). Returns the step's summary.

    A plan is identified by the run and its coil. A run that failed on its way is completed by the
    same call: each plan replaces the rows it had. The plans are written first, so that nothing is
    left without its plan, and the contract reports a plan whose pieces did not follow, and the
    values that the plans before these were given."""
    import mlflow

    from steeldefect_active_learning.ab_testing.promotion import version_uri

    severity_uri = version_uri(config.severity_name, int(severity_version))
    head_uri = open_run(store, run_id, config, head_version)
    _check_run(store, run_id, {"severity_model_version": severity_uri})
    if int(severity_version) not in declared_versions(store, config.severity_name):
        raise ValueError(f"{MANIFEST_TABLE} does not say which images taught {severity_uri}")
    model, head = (mlflow.sklearn.load_model(uri) for uri in (severity_uri, head_uri))
    found = defects_to_plan(store, config.splits)
    ids = found["segmentation_id"].tolist()
    area = np.array([areas.get(i, np.nan) for i in ids], dtype=float)
    unmeasured = [i for i, a in zip(ids, area) if not 0.0 < a <= 1.0]
    if unmeasured:
        raise ValueError(f"{len(unmeasured)} defect(s) have no area that is a share of their "
                         f"image, e.g. {unmeasured[:3]}")
    _, vectors, _ = store.read_embeddings(head.backbone_uri, ids)
    p = head.predict_proba(vectors)
    scored = (found["classifier_model_version"] == head_uri).to_numpy()
    likeliest = np.array(model.class_names, dtype=object)[p.argmax(axis=1)]
    if (found["defect_type"].to_numpy()[scored] != likeliest[scored]).any():
        raise ValueError(f"the OBT's classes are not the ones that {head_uri} gives in the order "
                         f"of the severity model's, {model.class_names}")
    known, sources = _known(model, config, p, area), coil_sources(store)
    stamp = {**config.columns, "classifier_model_version": head_uri,
             "severity_model_version": severity_uri, "model_uri": severity_uri, "run_id": run_id,
             "created_ts": now or _dt.datetime.now(_dt.timezone.utc)}
    rows: Dict[str, List[Dict[str, Any]]] = {PLANS_TABLE: [], PLAN_PIECES_TABLE: [],
                                             PLAN_DEFECTS_TABLE: []}
    for coil in coils_of(found):
        of = found.iloc[coil.defects]
        plan, pieces, defects = _rows_of(
            coil, {k: v[coil.defects] for k, v in known.items()}, of["segmentation_id"],
            model.class_names, config, f"{run_id}-{coil.coil_id}",
            {**stamp, "source_version": source_of(of["source_version"].dropna(),
                                                  sources.get(coil.coil_id))})
        rows[PLANS_TABLE].append(plan)
        rows[PLAN_PIECES_TABLE] += pieces
        rows[PLAN_DEFECTS_TABLE] += defects
    plan_ids = [plan["plan_id"] for plan in rows[PLANS_TABLE]]
    for table, its_rows in rows.items():
        store.replace(table, "plan_id", plan_ids, its_rows, KEYS[table])
    # the head is a part of the key: a row that the loop scored again meanwhile raises
    store.update(OBT_TABLE, [
        {"segmentation_id": ids[k], "classifier_model_version": head_uri,
         "severity": float(known["severity"][k]),
         "severity_lo": float(known["low"][k]), "severity_hi": float(known["high"][k]),
         "severity_model_version": severity_uri} for k in np.flatnonzero(scored)],
        keys=(*KEYS[OBT_TABLE], "classifier_model_version"))
    images = store.query(f"SELECT DISTINCT coil_id, split FROM {IMAGES_TABLE}")
    coils = set(images["coil_id"][images["split"].isin(config.splits)])
    return {"run_id": run_id, "classifier_model_version": head_uri,
            "severity_model_version": severity_uri, "policy": config.policy,
            "cut_cost": float(config.cut_cost), "grid": list(config.grid),
            "plans": len(plan_ids), "coils_without_a_defect": len(coils - set(found["coil_id"])),
            "pieces": len(rows[PLAN_PIECES_TABLE]), "defects": len(ids),
            "severities_written": int(scored.sum()),
            "expected_value_per_coil": float(np.mean([r["expected_value"]
                                                      for r in rows[PLANS_TABLE]]))}
