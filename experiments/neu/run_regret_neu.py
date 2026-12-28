"""H9: what the loop's labels are worth to a cutting plan, on NEU-DET's test images laid on
simulated coils (``docs/protocols/h9-cutting-regret.md``).

    python experiments/neu/run_regret_neu.py             # about half an hour
    python experiments/neu/run_regret_neu.py --check     # the checks only: reads no prediction

1. The checks: the libraries are the lock's; the study's code is the one that the pilot ran; the
   module copies what the pilot's summary says, and no number is missing from the protocol; the
   manifest is the one that H6 read, and the predictions are the file that it wrote, by its SHA-256
   alone.
   Unless ``--check``: the protocol, the code and the pilot's summary are committed and pushed, and
   no summary of an earlier run exists.
2. The read: the class probabilities that H6's TypiClust heads gave to the 360 test images. No head
   is fitted or loaded, and no image is opened.
3. One task a setting (a cost and an α), over :data:`PROCESSES` processes of one thread each.
4. The protocol, the code and the inputs have the digests that they had before the read, or the run
   is void. The summary (``results/neu/outputs_regret_neu_summary.json``) is written whatever it
   says, and nothing is printed of it before.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load, here and in each process

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import registered_run as registered  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_regret_pilot_neu as pilot_run  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_decision import h9, regret, study, truth  # noqa: E402
from steeldefect_loop import h6  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

PROTOCOL = registered.Registration(
    protocol="docs/protocols/h9-cutting-regret.md", mark="\n## Notes after the run\n",
    code=("experiments/neu/run_regret_neu.py", "steeldefect_decision/h9.py",
          "steeldefect_loop/h6.py", pilot_run.SUMMARY_FILE, pilot_run.H6_FILE,
          *pilot_run.PLAN.code))
SUMMARY_FILE = "results/neu/outputs_regret_neu_summary.json"
PROCESSES = 3
#: What holds the place of a number of the pilot's in a draft of the protocol.
BLANK = re.compile(r"\b[A-Z]+_[A-Z_]+\b")


def check_filled() -> None:
    """The protocol gives every number that it takes from the pilot."""
    with open(registered.path_of(PROTOCOL.protocol), encoding="utf-8") as fh:
        left = BLANK.findall(fh.read().split(PROTOCOL.mark)[0])
    if left:
        raise Stop(f"{PROTOCOL.protocol} still lacks {left}")


def check_same_study(pilot: dict) -> None:
    """The study is the one that the pilot ran: its modules, those of the pilot's summary and those
    that the pilot registers now, and the locked versions have the digests of that summary."""
    now, ran = PROTOCOL.digests()["code"], pilot["code"]["files"]
    changed = [name for name in sorted({*ran, *pilot_run.PLAN.code})
               if not name.startswith("experiments/") and ran.get(name) != now.get(name)]
    if changed:
        raise Stop(f"changed since the pilot ran: {changed}")


def check_copied(pilot: dict, h6_summary: dict) -> None:
    """What the module copies must be what the pilot's and H6's summaries say."""
    of_datasets = {alpha: {what: pilot["datasets"][f"alpha {alpha:g}"][what]["inflation"]
                           for what in ("gain", "share")} for alpha in (study.ALPHA, *study.ALPHAS)}
    expected = {what: tuple(pilot["rules"][what]["prediction"][end] for end in ("low", "high"))
                for what in ("gain", "share")}
    if not pilot["rules"]["h9_can_be_registered"]:
        raise Stop("the pilot's rules do not let H9 be registered")
    for name, copied, said in (("INFLATION", h9.INFLATION, of_datasets),
                               ("EXPECTED", h9.EXPECTED, expected),
                               ("WARM", h9.WARM, pilot["warm_temperature"]["all"]),
                               ("LAST_LABELS", study.LAST_LABELS,
                                pilot_run.last_labels(h6_summary))):
        if copied != said:
            raise Stop(f"{name} is {copied}, and the summary says {said}")


def heads_on_the_test(frames, recorded: dict) -> np.ndarray:
    """(runs, budgets, images, classes): the probabilities that H6's TypiClust heads gave to the
    test's images, in the order of the manifest's ids."""
    stored = pilot_run.load_stored(recorded)
    images = truth.images_of(frames, h9.SUBSET)
    order = np.argsort(stored["image_id"].astype(str))
    if (not np.array_equal(stored["image_id"].astype(str)[order], images.image_id.astype(str))
            or not np.array_equal(stored["y"][order], images.classes)):
        raise Stop("the stored predictions are not of the manifest's test images")
    if tuple(stored["seeds"]) != h6.SEEDS or h6.BUDGETS != study.BUDGETS:
        raise Stop(f"the stored predictions are of the seeds {stored['seeds'].tolist()} and the "
                   f"budgets {h6.BUDGETS}")
    return stored[f"{pilot_run.STRATEGY}_probs"][:, :, order]


def run(args) -> dict:
    installed = registered.check_environment(pilot_run.LOCKED)
    started = time.time()

    def say(message: str) -> None:
        print(f"{message} ({time.time() - started:.0f} s)", flush=True)

    folder = str(args.manifest or manifest.MANIFEST_DIR)
    frames = manifest.read(folder)
    h6_summary = pilot_run.read_json(pilot_run.H6_FILE)
    pilot = pilot_run.read_json(pilot_run.SUMMARY_FILE)
    check_filled()
    check_same_study(pilot)
    check_copied(pilot, h6_summary)
    recorded = h6_summary["test_read"]["predictions"]
    if not os.path.exists(registered.path_of(recorded["file"])):
        raise Stop(f"{recorded['file']} is absent: experiments/neu/run_loop_h6_neu.py writes it")

    def digests() -> dict:
        names = sorted(frames["record"]["files"])
        return {**PROTOCOL.digests(),
                "predictions": registered.sha256_file(registered.path_of(recorded["file"])),
                "manifest": {n: registered.sha256_file(os.path.join(folder, n)) for n in names}}

    before = digests()
    if any(h6_summary["manifest_files"].get(n) != d for n, d in before["manifest"].items()):
        raise Stop(f"{folder} is not the manifest that H6 read")
    if before["predictions"] != recorded["sha256"]:
        raise Stop(f"{recorded['file']} is not the file that H6's run wrote")
    if args.check:
        return {"checked": True, "environment_locked": installed}
    commit = PROTOCOL.committed_and_pushed()
    if os.path.exists(registered.path_of(SUMMARY_FILE)):
        raise Stop(f"{SUMMARY_FILE} exists: an earlier run left it")
    of = h9.study_of_the_test(frames, heads_on_the_test(frames, recorded))
    say("the predictions are read")
    results = registered.do_all(h9.do, study.settings(), args.processes, h9.give, of, say)
    found = h9.read(results, of)
    if digests() != before:
        raise Stop("the protocol, the code or an input changed during the run: it is void")
    summary = {
        "source_version": neu.SRC, "dataset": "NEU-DET (public): the test, on simulated coils",
        "hypothesis": "H9: under the coil simulator, at 10 m2 of grade A a cut, the plans made "
                      "with the loop's last champion are worth more than those made with its first",
        "classes": list(truth.CLASSES),
        "protocol": {"file": PROTOCOL.protocol, "sha256": before["protocol"]},
        "code": {**commit, "files": before["code"]}, "manifest_files": before["manifest"],
        "manifest_source_version": frames["record"]["source_version"], "predictions": recorded,
        "design": design(of), **found, "processes": args.processes,
        "seconds": round(time.time() - started, 1), "modules": registered.loaded_modules(),
        "environment": neu.environment(), "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def design(of: study.Study) -> dict:
    names = ("BUDGETS", "LAST_LABELS", "COST", "COSTS", "ALPHA", "ALPHAS", "GRID", "LAYOUTS",
             "NEAREST_AREAS", "COVERAGE", "SPLITS")
    return {**{name.lower(): getattr(study, name) for name in names},
            "inflation": {f"alpha {a:g}": k for a, k in h9.INFLATION.items()},
            "expected": h9.EXPECTED, "warm": h9.WARM, "level": h9.LEVEL,
            "dispositions": [min(h9.DISPOSITIONS), max(h9.DISPOSITIONS)],
            "images": len(of.images), "units": int(regret.units_of(of.images).max() + 1),
            "teaching_images": len(of.taught), "severity_model_sha256": of.world.model.sha256}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="H9, on NEU-DET's test images.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--processes", type=int, default=PROCESSES)
    parser.add_argument("--check", action="store_true", help="the checks only")
    args = parser.parse_args(argv)
    if args.processes < 1:
        parser.error("--processes must be 1 or more")
    try:
        summary = run(args)
    except Stop as exc:
        sys.exit(f"stopped: {exc}")
    print(json.dumps(summary if args.check else summary["h9"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
