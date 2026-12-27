"""``python -m steeldefect_loop FOLDER``: the loop on the CI's world, in a folder of its own.

The world is the simulator's manifest (its split of NEU-DET's images by near-duplicate group,
on simulated coils) with synthetic vectors in place of DINOv2's
(``steeldefect_loop.ci_embeddings``), its heads registered as ``steeldefect_perception_ci``:
nothing to download. FOLDER, empty or absent, gets the store (``store/steeldefect.sqlite``, the
embeddings in Parquet) and the MLflow registry (``registry/``); pick it outside the repository,
or under an ``outputs/`` folder, which git ignores. The run's summary is printed as JSON: per
cycle, the labels acquired, the champion, the challenger and the gate's decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    from steeldefect_loop import ci_embeddings, loop
    from steeldefect_loop.oracle import Oracle
    from steeldefect_loop.world import from_manifest
    from steeldefect_platform.storage import SQLiteStore
    from steeldefect_simulator import manifest

    parser = argparse.ArgumentParser(prog="python -m steeldefect_loop",
                                     description="Run the inspection loop on the CI's world.")
    parser.add_argument("folder", help="an empty or absent folder for the store and registry")
    parser.add_argument("--strategy", choices=loop.STRATEGIES, default="typiclust")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--batch", type=int, default=11)
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    if folder.exists() and any(folder.iterdir()):
        parser.error(f"{folder} is not empty: a run needs a folder of its own")
    frames = manifest.read()
    world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                          ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
    config = loop.LoopConfig(strategy=args.strategy, seed=args.seed, cycles=args.cycles,
                             batch=args.batch, model_name=ci_embeddings.CI_MODEL)
    store = SQLiteStore(folder / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(folder / "registry") as experiment_id:
            summary = loop.run(store, world, Oracle.from_manifest(frames), config, experiment_id)
    finally:
        store.close()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
