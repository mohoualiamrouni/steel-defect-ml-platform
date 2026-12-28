"""The inspection loop, cycle after cycle, on one store and one model registry.

    manifest.write_layout(store, frames, world.alpha)        # the simulator's coils and images
    with local_registry(folder / "registry") as experiment_id:
        summary = run(store, world, oracle, LoopConfig(seed=0), experiment_id)

Cycle 0: the oracle labels its initial set (``initial_per_class`` pool images of each class);
the training node fits the first head on them, registers it with its manifest, and the
registry's ``@champion`` is set on it, from no champion, by compare-and-set (recorded in
``steeldefect.champion_moves``).

Each cycle c = 1, ..., ``cycles``:

1. the champion, the version this run left at ``@champion`` (the alias must still point at
   it), loaded from the registry, scores the images of the subsets ``scored`` (the pool and
   the A/B subset by default) into their OBT rows;
2. the strategy picks ``batch`` pool images not labeled yet (:mod:`steeldefect_loop.selection`:
   TypiClust from their stored embeddings, or uniform draws), written to
   ``steeldefect.al_candidates``;
3. the oracle labels them, at cycle c;
4. the training node fits a challenger on every label this run acquired, registers it and
   writes its manifest;
5. champion and challenger, both loaded from the registry, score the slice's scored images
   under an eval_dataset_id of their own: the gate judges the artifacts it would promote;
6. the A/B decision job (``steeldefect_active_learning/databricks/02_ab_decision.py``, the one
   the bundle runs) decides on the challenger and, on promote_B, moves ``@champion`` to it by
   compare-and-set.

**A second production campaign.** If the world's pool comes in two simulated campaigns
(:func:`steeldefect_loop.world.in_campaigns`), cycle 0 sees, of the pool, the first alone: its
images are inspected, as those of the A/B subset, and the oracle's initial set is drawn among them.
Cycle 1 opens with the arrival of the second: the rows and the vectors of its images are written,
then the platform's drift check (``steeldefect_monitoring/databricks/01_drift_check.py``, the one
the bundle runs) compares the two campaigns, once. If it alarms, the cycle's batch is picked in the
new campaign alone, as in a pool where nothing is labeled yet. Told of the first campaign's labels,
one for each class by default, TypiClust would take every class that they show for covered, although
what they cover is what the alarm puts in doubt. The alarm decides where this one batch goes and
nothing else: the cycle trains one challenger either way, on every label of the run, and the gate
decides. A check that the job refuses ends the run: not checked is not "no alarm".

Every cycle's decision is taken on the same 188 images, and the champion that a promotion
leaves was chosen on them: the gate's level covers one decision, not the ``cycles`` decisions
of a run. After the last cycle the champion scores the images once more.

Only the oracle and the training node read the labels table; the gate reads the slice's
labels, which the oracle gives. No step reads a test image's label. :meth:`Loop.rollback`
moves ``@champion`` back, by the same compare-and-set, to a version that held it earlier in the
run, if it still points where the run left it.

A run has no resume: it needs a store and a registry of its own, and refuses a store that holds
labels, defects or the tables of an earlier run, and a registry that holds its model. A step
that fails leaves the run unable to go on (a run that stopped is run again elsewhere). The loop
calls its steps directly; it is not a task of ``steeldefect_platform.jobs`` yet.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import functools
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from steeldefect_loop import champion, scoring, selection, slices, training
from steeldefect_perception.protocol import TEMPERATURE_FOLDS
from steeldefect_platform.contract import DECISIONS_TABLE, KEYS

GATE_CI = str(Path(__file__).resolve().parent / "gate_ci.yaml")
STRATEGIES = ("typiclust", "random")
DECISION_JOB = "steeldefect_active_learning/databricks/02_ab_decision.py"
DRIFT_JOB = "steeldefect_monitoring/databricks/01_drift_check.py"
#: What the strategy's name takes in ``al_candidates`` when an alarm chose where to look.
ON_ALARM = "+alarm"
EXPERIMENT = "steeldefect-loop"
_URI_VARIABLES = ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI")


@dataclass(frozen=True)
class LoopConfig:
    """A loop run: its strategy and seed, the initial set's size per class, the images per
    cycle and the number of cycles, the registered model, the gate's configuration, and the
    subsets the champion scores into the OBT. Every cycle's challenger is decided on the same
    slice: ``cycles`` is the number of decisions taken on it."""
    strategy: str = "typiclust"
    seed: int = 0
    initial_per_class: int = 1
    batch: int = 11
    cycles: int = 4
    model_name: str = training.MODEL_NAME
    gate_config: str = GATE_CI
    scored: Tuple[str, ...] = ("pool", "ab_slice")
    run_id: Optional[str] = None

    @property
    def run_name(self) -> str:
        return self.run_id or f"loop-{self.strategy}-s{self.seed}"


@contextlib.contextmanager
def local_registry(folder) -> Iterator[str]:
    """MLflow on an SQLite store in ``folder`` for the time of the block, as tracking store and
    as model registry, with the loop's experiment and its artifacts there; yields the
    experiment's id. The URIs and their environment variables are put back as they were after
    the block, and no experiment is made active."""
    import mlflow
    import mlflow.tracking._model_registry.utils as registry_utils
    import mlflow.tracking._tracking_service.utils as tracking_utils

    folder = Path(folder).resolve()                  # an artifact location is a full URI
    folder.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
    environment = {name: os.environ.get(name) for name in _URI_VARIABLES}
    module_state = [(tracking_utils, "_tracking_uri"), (registry_utils, "_registry_uri")]
    saved = [(module, name, getattr(module, name)) for module, name in module_state
             if hasattr(module, name)]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    try:
        found = mlflow.get_experiment_by_name(EXPERIMENT)
        yield (found.experiment_id if found is not None else mlflow.create_experiment(
            EXPERIMENT, artifact_location=(folder / "artifacts").as_uri()))
    finally:
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        for module, name, value in saved:
            setattr(module, name, value)


def _git_sha() -> str:
    """The commit the code runs at, with "+dirty" when the checkout differs from it (a file
    changed or not tracked); "unknown" outside a git checkout."""
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                             text=True, timeout=10)
        status = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain"],
                                cwd=here, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if sha.returncode != 0 or status.returncode != 0:
        return "unknown"
    return sha.stdout.strip() + ("+dirty" if status.stdout.strip() else "")


class Refused(ValueError):
    """A step asked for that the run refuses before it writes anything: the run goes on."""


def _one_step(method):
    """A step of the run: refused once a step has failed, and the run marked as failed when
    this one raises, unless it refused before writing anything (:class:`Refused`)."""
    @functools.wraps(method)
    def step(self, *args, **kwargs):
        if self.failed is not None:
            raise RuntimeError(f"an earlier step failed ({self.failed}): this run cannot go "
                               f"on; run it again in a store and a registry of their own")
        try:
            return method(self, *args, **kwargs)
        except Refused:
            raise
        except BaseException as exc:
            self.failed = f"{method.__name__}: {type(exc).__name__}: {exc}"
            raise
    return step


class Loop:
    """One run of the loop on ``store``, which holds the world's layout and nothing more,
    registering its heads in the experiment ``experiment_id`` of the active registry."""

    def __init__(self, store, world, oracle, config: LoopConfig = LoopConfig(),
                 experiment_id: Optional[str] = None):
        if config.strategy not in STRATEGIES:
            raise ValueError(f"strategy {config.strategy!r} is not one of {STRATEGIES}")
        if config.batch < 1 or config.cycles < 0:
            raise ValueError("a cycle labels at least one image, and cycles is not negative")
        if tuple(oracle.class_names) != tuple(world.class_names):
            raise ValueError(f"the oracle numbers the classes {oracle.class_names}, the world "
                             f"{world.class_names}")
        wanted = config.initial_per_class * len(world.class_names) + config.cycles * config.batch
        if wanted > len(world.ids("pool")):
            raise ValueError(f"the run labels {wanted} images; the pool holds "
                             f"{len(world.ids('pool'))}")
        self.store, self.world, self.oracle, self.config = store, world, oracle, config
        self._jobs: Dict[str, Any] = {}
        if world.campaigns:
            self._check_campaigns()
        self.experiment_id = experiment_id
        self.run_id = config.run_name
        self.labeled: Dict[str, int] = {}
        self.history: List[Dict[str, Any]] = []
        self.rollbacks = 0
        self.failed: Optional[str] = None
        #: The version this run left at @champion, and every version that held it in the run.
        self.champion: Optional[int] = None
        self.champions: List[int] = []
        settings = dataclasses.asdict(config)
        settings["gate_config"] = Path(config.gate_config).name
        self._tags = {"loop_run_id": self.run_id, "loop_strategy": config.strategy,
                      "loop_seed": str(config.seed), "loop_config": json.dumps(settings),
                      "git_sha": _git_sha()}
        if world.campaigns:
            self._tags["loop_campaigns"] = json.dumps({n: len(c) for n, c in world.campaigns})

    # -- the steps --------------------------------------------------------------------------

    def _check_campaigns(self) -> None:
        """What would stop the run half-way, or leave the second campaign out without a word:
        said before anything is written."""
        (reference, first), (name, second) = self.world.campaigns
        held = len(self.world.of_campaign(name))
        if self.config.cycles < 1:
            raise ValueError(f"the campaign {name!r} arrives at the first cycle: the run has none")
        if self.config.batch > held:
            raise ValueError(f"a batch of {self.config.batch} images: the campaign {name!r} "
                             f"holds {held}")
        if set(self.config.scored) - {"pool", "ab_slice"}:
            raise ValueError(f"no test image is inspected in campaigns: {self.config.scored} "
                             f"cannot all be scored")
        labels = len(self.oracle.initial_set(self.config.initial_per_class, self.config.seed,
                                             among=self.world.inspected_first()))
        classes = labels // self.config.initial_per_class
        if classes < 2 or labels < TEMPERATURE_FOLDS:
            raise ValueError(f"the campaign {reference!r} gives {labels} labels, of {classes} "
                             f"class(es), to start with: a head needs {TEMPERATURE_FOLDS}, of two")
        job = self._script(DRIFT_JOB)
        job.parameters(reference, name, self.config.run_name)         # the names that it refuses
        ok, p_min, _ = job.feasible(len(first), len(second), job.DEFAULTS["permutations"],
                                    job.DEFAULTS["alpha"])
        if not ok:
            raise ValueError(f"the drift check refuses {len(first)} coils against {len(second)}: "
                             f"its smallest p-value would be {p_min:.3g}")

    def _script(self, path: str):
        """A job's script, the file that the platform's task runs."""
        if path not in self._jobs:
            from steeldefect_platform.jobs import _load_script

            self._jobs[path] = _load_script(path)
        return self._jobs[path]

    def _arrive(self) -> Dict[str, Any]:
        """The second campaign's inspection reaches the store, and the drift check compares it
        with the first campaign: what the check found."""
        (reference, _), (campaign, _) = self.world.campaigns
        scoring.inspect(self.store, self.world, self.run_id, self.world.of_campaign(campaign))
        row = self._script(DRIFT_JOB).main(self.store, reference, campaign, run_id=self.run_id)
        return {"campaign": campaign, "reference": reference, "p_value": float(row["p_value"]),
                "alarm": bool(row["drift"])}

    def _register(self, head, ids: List[str], cycle: int) -> int:
        example = scoring.embeddings(self.store, self.world, ids[:3])
        tags = {**self._tags, "loop_step": f"{self.run_id}-c{cycle}", "loop_cycle": str(cycle),
                "n_labeled": str(len(ids))}
        version = training.register(head, example, self.config.model_name, tags,
                                    experiment_id=self.experiment_id)
        training.write_manifest(self.store, self.world, self.config.model_name, version, ids)
        return version

    def _alias(self) -> Optional[int]:
        from steeldefect_platform.mlflow_registry import alias_version

        return alias_version(self.config.model_name)

    def _load(self, version: int):
        import mlflow

        return mlflow.sklearn.load_model(f"models:/{self.config.model_name}/{int(version)}")

    def _check_champion(self) -> None:
        """The alias must still point where this run left it."""
        found = self._alias()
        if found != self.champion:
            raise RuntimeError(f"@champion of {self.config.model_name} reads "
                               f"{'unset' if found is None else f'v{found}'}, but this run left "
                               f"it at v{self.champion}: it moved outside the run")

    def _score(self, head, version: int) -> None:
        from steeldefect_active_learning.ab_testing.promotion import version_uri

        ids = [i for i in self.world.image_ids if self.world.subset[i] in self.config.scored]
        scoring.score(self.store, self.world, head, version_uri(self.config.model_name, version),
                      ids, self.labeled)

    def _select(self, cycle: int, alarmed: Optional[str] = None) -> List[str]:
        """The cycle's batch, picked in the whole pool, or in the campaign ``alarmed`` alone if it
        set off the check. The strategy is then not told of the images labeled in the other one:
        what they cover is what the alarm puts in doubt."""
        pool = self.world.ids("pool") if alarmed is None else self.world.of_campaign(alarmed)
        labeled = np.array([i in self.labeled for i in pool])
        if self.config.strategy == "typiclust":
            X = scoring.embeddings(self.store, self.world, pool)
            picks, scores = selection.typiclust(X, labeled, self.config.batch,
                                                self.config.seed, cycle)
        else:
            picks = selection.uniform(labeled, self.config.batch, self.config.seed)
            scores = [None] * len(picks)
        chosen = [pool[k] for k in picks]
        now = _dt.datetime.now(_dt.timezone.utc)
        strategy = self.config.strategy + ("" if alarmed is None else ON_ALARM)
        rows = [{"segmentation_id": scoring.segmentation_id(i), "image_id": i,
                 "al_cycle": cycle, "strategy": strategy,
                 "score_diversity": None if s is None else float(s),
                 "score_total": None if s is None else float(s), "rank": rank,
                 "selected": True, "model_uri": self.world.backbone_uri, "created_ts": now}
                for rank, (i, s) in enumerate(zip(chosen, scores))]
        self.store.create_table(scoring.CANDIDATES_TABLE)
        self.store.merge(scoring.CANDIDATES_TABLE, rows, keys=KEYS[scoring.CANDIDATES_TABLE])
        return chosen

    def _label(self, ids: List[str], cycle: int) -> None:
        self.oracle.label(self.store, ids, cycle, self.run_id)
        self.labeled.update({i: cycle for i in ids})

    def _fit(self):
        return training.fit(self.store, self.world, self.config.seed, self.run_id)

    def _decision(self, dataset_id: str) -> Dict[str, Any]:
        found = self.store.query(
            f"SELECT decision, conclusion, failing_criteria FROM {DECISIONS_TABLE}"
            f" WHERE event = 'decision' AND eval_dataset_id = :dataset_id",
            {"dataset_id": dataset_id})
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} decision rows for {dataset_id}")
        # NULL reads back as None under pandas 2 and as NaN under pandas 3 (str(NaN) is "nan")
        return {k: (None if pd.isna(found.iloc[0][k]) else str(found.iloc[0][k]))
                for k in found.columns}

    # -- the cycles ---------------------------------------------------------------------------

    @_one_step
    def start(self) -> Dict[str, Any]:
        """Cycle 0: the store's defects and vectors, the initial set, the first head as
        @champion."""
        from mlflow.tracking import MlflowClient

        if self.history:
            raise Refused("the run has started already")
        if MlflowClient().search_registered_models(
                filter_string=f"name = '{self.config.model_name}'"):
            raise ValueError(f"the registry already holds {self.config.model_name}: a run "
                             f"needs a registry of its own")
        if self.oracle.labels_in(self.store):
            raise ValueError("the store already holds labels: a loop run needs a store of its "
                             "own")
        scoring.prepare(self.store, self.world, self.run_id)
        self._label(self.oracle.initial_set(
            self.config.initial_per_class, self.config.seed,
            among=self.world.inspected_first() if self.world.campaigns else None), 0)
        head, ids = self._fit()
        version = self._register(head, ids, 0)
        champion.first_champion(self.store, self.config.model_name, version, self.run_id,
                                self.world.source_version)
        self.champion, self.champions = version, [version]
        record = {"cycle": 0, "labels": len(ids), "champion_before": None,
                  "challenger": version, "decision": None, "conclusion": None,
                  "failing_criteria": None, "promoted": None, "champion": version}
        self.history.append(record)
        return record

    @_one_step
    def cycle(self, cycle: int) -> Dict[str, Any]:
        """One cycle: score, select, label, train, slice, decide; before them, at the first
        cycle, the arrival of the second campaign and its check, if the world has campaigns."""
        if cycle != len(self.history) or cycle < 1:
            raise Refused(f"cycle {cycle} after {len(self.history)} cycle(s)")
        self._check_champion()
        check = self._arrive() if self.world.campaigns and cycle == 1 else None
        alarmed = check["campaign"] if check is not None and check["alarm"] else None
        champion_version = self.champion
        champion_head = self._load(champion_version)
        self._score(champion_head, champion_version)
        self._label(self._select(cycle, alarmed), cycle)
        head, ids = self._fit()
        version = self._register(head, ids, cycle)
        challenger = self._load(version)
        dataset_id = slices.eval_dataset_id(self.run_id, cycle)
        slices.write_slice(self.store, self.world, self.oracle, champion_head, challenger,
                           champion_version, version, dataset_id)
        promoted = self._script(DECISION_JOB).main(
            self.store, dataset_id, champion_version, version, model_name=self.config.model_name,
            promote=True, config_path=self.config.gate_config)
        expected = version if promoted is not None else champion_version
        now = self._alias()
        if now != expected:
            raise RuntimeError(f"after the decision @champion reads v{now}, not v{expected}")
        if promoted is not None:
            self.champion = version
            self.champions.append(version)
        decision = self._decision(dataset_id)
        record = {"cycle": cycle, "labels": len(ids), "champion_before": champion_version,
                  "challenger": version, **decision, "promoted": promoted is not None,
                  "champion": self.champion}
        if check is not None:
            record["check"] = check
        self.history.append(record)
        return record

    @_one_step
    def rollback(self, version: int, reason: str) -> Dict[str, Any]:
        """Move ``@champion`` back to ``version``, a version that held it earlier in this run,
        if the alias still points where the run left it."""
        version = int(version)
        if version not in self.champions or version == self.champion:
            raise Refused(f"v{version} is not a version that held @champion before in this "
                             f"run ({', '.join(f'v{v}' for v in self.champions) or 'none'}; "
                             f"now v{self.champion})")
        self._check_champion()
        self.rollbacks += 1
        moved = champion.rollback(self.store, self.config.model_name, version, self.champion,
                                  reason, self.run_id, self.world.source_version,
                                  self.rollbacks)
        self.champion = version
        return moved

    @_one_step
    def finish(self) -> Dict[str, Any]:
        """The champion scores the images once more; the run's summary."""
        self._check_champion()
        self._score(self._load(self.champion), self.champion)
        return {"run_id": self.run_id, "strategy": self.config.strategy,
                "seed": self.config.seed, "model_name": self.config.model_name,
                "cycles": list(self.history), "champion": self.champion,
                "labels": len(self.labeled)}


def run(store, world, oracle, config: LoopConfig = LoopConfig(),
        experiment_id: Optional[str] = None) -> Dict[str, Any]:
    """Cycle 0, then ``config.cycles`` cycles; the run's summary."""
    loop = Loop(store, world, oracle, config, experiment_id)
    loop.start()
    for cycle in range(1, config.cycles + 1):
        loop.cycle(cycle)
    return loop.finish()
