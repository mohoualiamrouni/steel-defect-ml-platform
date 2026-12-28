"""``python -m steeldefect_decision FOLDER --cut-cost 10 --grid 100 20``: the decision step on a
finished run of the CI's loop.

FOLDER is the one that ``python -m steeldefect_loop FOLDER`` left: its store and its MLflow
registry. The command teaches a severity model on the simulator's pool and registers it as
``steeldefect_severity_ci``, unless the registry holds one whose training images the store names;
plans every coil of the pool and of the A/B slice that holds a defect, with the head at
``@champion``; and values these plans under the simulator's rule. The loop's vectors are synthetic
there: its heads and these plans say nothing of real images. The summary is printed as JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

#: The severity model's registered name on the CI's world: never the real model's.
CI_SEVERITY = "steeldefect_severity_ci"


def main(argv=None) -> int:
    from steeldefect_decision import campaign, evaluation, planning, step
    from steeldefect_loop import ci_embeddings
    from steeldefect_loop.loop import local_registry
    from steeldefect_loop.scoring import segmentation_id
    from steeldefect_loop.world import from_manifest
    from steeldefect_platform.storage import SQLiteStore
    from steeldefect_simulator import manifest

    parser = argparse.ArgumentParser(
        prog="python -m steeldefect_decision",
        description="Plan the coils of a finished run of the CI's loop with its champion.")
    parser.add_argument("folder", help="the folder of a run of python -m steeldefect_loop")
    parser.add_argument("--cut-cost", type=float, required=True,
                        help="what a cut costs, in m² of grade A: a price to choose")
    parser.add_argument("--grid", type=int, nargs=2, required=True, metavar=("LENGTH", "WIDTH"),
                        help="how many cut positions the optimiser tries along each side")
    parser.add_argument("--policy", choices=planning.POLICIES, default=planning.EXPECTED)
    parser.add_argument("--head-version", type=int,
                        help="the head to plan with (default: the one at @champion)")
    parser.add_argument("--run-id", default="decision", help="names the plans (default: decision)")
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    for part in ("store/steeldefect.sqlite", "registry/mlflow.db"):
        if not (folder / part).is_file():
            parser.error(f"{folder} has no {part}: run python -m steeldefect_loop {folder} first")
    frames = manifest.read()
    images = frames["images"]
    areas = {segmentation_id(i): a for i, a in zip(images["image_id"], images["defect_area"])}
    try:
        config = step.DecisionConfig(
            cut_cost=args.cut_cost, grid=tuple(args.grid), policy=args.policy,
            severity_name=CI_SEVERITY, model_name=ci_embeddings.CI_MODEL)
    except ValueError as exc:
        parser.error(str(exc))
    store = SQLiteStore(folder / "store")
    try:
        with local_registry(folder / "registry") as experiment_id:
            from mlflow.tracking import MlflowClient

            try:                                        # before a severity model is taught
                step.open_run(store, args.run_id, config, args.head_version)
            except ValueError as exc:
                parser.error(f"{exc} (--head-version, --run-id)")
            held = {int(v.version) for v in
                    MlflowClient().search_model_versions(f"name = '{CI_SEVERITY}'")}
            taught = held & step.declared_versions(store, CI_SEVERITY)
            if taught:
                version = max(taught)
            else:
                world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                                      ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
                version = campaign.teach(store, world, frames, CI_SEVERITY, experiment_id)
            summary = step.decide(store, areas, args.run_id, version, config, args.head_version)
        summary["vectors"] = "synthetic: these figures describe the run, and no real image"
        summary["under_the_simulator"] = evaluation.value_plans(store, frames, args.run_id)
    finally:
        store.close()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
