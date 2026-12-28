"""``python -m steeldefect_loop FOLDER``: the loop on the CI's world, in a folder of its own.

The world is the simulator's manifest (its split of NEU-DET's images by near-duplicate group,
on simulated coils) with synthetic vectors in place of DINOv2's
(``steeldefect_loop.ci_embeddings``), its heads registered as ``steeldefect_perception_ci``:
nothing to download. FOLDER, empty or absent, gets the store (``store/steeldefect.sqlite``, the
embeddings in Parquet) and the MLflow registry (``registry/``); pick it outside the repository,
or under an ``outputs/`` folder, which git ignores. The run's summary is printed as JSON: per
cycle, the labels acquired, the champion, the challenger and the gate's decision.

With ``--campaigns`` the pool comes in two simulated production campaigns, the second of which
arrives at the first cycle: that cycle's record says what the platform's drift check found, and
an alarm sends the cycle's batch to the new campaign. ``--campaigns alike`` splits the coils at
random; the name of a class keeps this class out of the first campaign. The split has a seed of its
own: ``--seed`` changes neither the campaigns nor the check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ALIKE = "alike"


def main(argv=None) -> int:
    from steeldefect_loop import ci_embeddings, loop
    from steeldefect_loop.oracle import Oracle
    from steeldefect_loop.world import NEU_CLASSES, from_manifest, in_campaigns
    from steeldefect_platform.storage import SQLiteStore
    from steeldefect_simulator import manifest

    parser = argparse.ArgumentParser(prog="python -m steeldefect_loop",
                                     description="Run the inspection loop on the CI's world.")
    parser.add_argument("folder", help="an empty or absent folder for the store and registry")
    parser.add_argument("--strategy", choices=loop.STRATEGIES, default="typiclust")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--batch", type=int, default=11)
    parser.add_argument("--campaigns", choices=(ALIKE, *NEU_CLASSES),
                        help="two simulated campaigns: alike, or this class only in the second")
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    if folder.exists() and any(folder.iterdir()):
        parser.error(f"{folder} is not empty: a run needs a folder of its own")
    frames = manifest.read()
    world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                          ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
    if args.campaigns:
        world = in_campaigns(world, *ci_embeddings.two_campaigns(
            frames, world.alpha, None if args.campaigns == ALIKE else args.campaigns))
    config = loop.LoopConfig(strategy=args.strategy, seed=args.seed, cycles=args.cycles,
                             batch=args.batch, model_name=ci_embeddings.CI_MODEL)
    oracle = Oracle.from_manifest(frames)
    try:
        loop.Loop(None, world, oracle, config)          # what it refuses, before a file is written
    except ValueError as exc:
        parser.error(str(exc))
    store = SQLiteStore(folder / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(folder / "registry") as experiment_id:
            summary = loop.run(store, world, oracle, config, experiment_id)
    finally:
        store.close()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
