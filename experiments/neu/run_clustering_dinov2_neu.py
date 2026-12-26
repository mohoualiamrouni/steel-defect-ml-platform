"""H8, clustering on DINOv2 on NEU-DET (``docs/protocols/h8-clustering-dinov2.md``).

    python experiments/neu/run_clustering_dinov2_neu.py            # about two hours, on one thread
    python experiments/neu/run_clustering_dinov2_neu.py --check    # the checks and H2's recomputation only

1. The checks before anything is computed: the libraries are the lock's; the calibration's
   record (``results/neu/checks/outputs_clustering_h8_check.json``) was computed by the code as it is and chose
   the interval :data:`INTERVAL` names; the three caches are the ones the protocol names
   (SHA-256) and were computed from the folder's images; the rows are matched to the manifest
   by file; the units are the protocol's. Then, unless ``--check``: the protocol, the code, the
   calibration and the tests are committed and pushed, no tracked file differs from the commit
   and no file under defect_clustering/ is untracked; no summary of an earlier run exists.
2. H2 computed again from the EfficientNet and morphology caches on the 1,800 images, as
   ``experiments/neu/run_neu_p1p2.py`` computed it: its five published numbers must come back. These are H2's
   numbers recomputed; nothing new is read.
3. The test's 360 rows are set to NaN in the DINOv2 cache when it is loaded, and dropped from
   every cache after H2's recomputation: every representation, clustering and score of H8 sees
   the 1,440 non-test images only. The representations' label-free facts must be the
   protocol's. ``--check`` stops here and writes nothing.
4. H8 (``defect_clustering.analysis.h8``): 20 k-means seeds per representation, the unit
   bootstrap (2,000 resamples, every representation fitted again with one shared seed per
   resample), the secondary analyses, and the bounds' Monte Carlo spread.

The summary (``results/neu/outputs_clustering_dinov2_neu_summary.json``) is written whatever H8 gives.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_loop_h6_neu as h6run  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from defect_clustering.analysis import h8  # noqa: E402
from steeldefect_perception import groups  # noqa: E402

PROTOCOL_FILE = "docs/protocols/h8-clustering-dinov2.md"
PROTOCOL = os.path.join(HERE, *PROTOCOL_FILE.split("/"))
NOTES_MARK = "\n## Notes after the run\n"
SUMMARY = os.path.join(HERE, "results/neu/outputs_clustering_dinov2_neu_summary.json")
CHECK_FILE = "results/neu/checks/outputs_clustering_h8_check.json"
CHECK = os.path.join(HERE, CHECK_FILE)
H2_SUMMARY_FILE = "results/neu/outputs_neu_p1p2_summary.json"
H2_SUMMARY = os.path.join(HERE, H2_SUMMARY_FILE)
#: The caches H8 reads besides DINOv2's (which ``run_loop_h6_neu.load_inputs`` checks against
#: ``414dae7b…``), with the SHA-256 the protocol fixes.
CACHES = {"efficientnet_b0": h5g.CACHES["efficientnet_b0"],
          "morphology_v4": os.path.join(neu.DC_OUT, "neu_morph_v4.npy")}
CACHE_SHA256 = {
    "efficientnet_b0": "dc890eb1a6edf19d4754159171048cb4a8d7eecbab11f7763343237b52b19d8f",
    "morphology_v4": "7d4c41ff4398ab29f71c63a2fa873a9083315dca5eb4066ec3936393fc9cf8c1"}
#: The code the run executes and the published numbers it reads: their SHA-256 are taken before
#: the first computation and before the summary is written.
CODE = ("experiments/neu/run_clustering_dinov2_neu.py", "defect_clustering/analysis/h8.py",
        "defect_clustering/analysis/group_analysis.py",
        "defect_clustering/features/feature_fusion.py", "steeldefect_perception/groups.py",
        "steeldefect_simulator/manifest.py", "experiments/neu/run_loop_h6_neu.py", "experiments/neu/run_neu_p1p2.py",
        "experiments/neu/run_perception_neu_groups.py", H2_SUMMARY_FILE, "requirements-lock.txt")
#: Committed with the protocol, not run by it: tracked and unchanged too.
ARTEFACTS = ("defect_clustering/analysis/h8_check.py", CHECK_FILE,
             "defect_clustering/tests/test_h8.py", "defect_clustering/tests/test_run_h8.py")
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")
#: The calibration the protocol quotes (``defect_clustering.analysis.h8_check``).
CHECK_DESIGN = {"seed": 2708, "replicates": 200, "resamples": 500}
#: The interval H8 reads, the one the calibration chose (its record must name it).
INTERVAL = "percentile"
#: The interval S2 is read on: H2's.
S2_INTERVAL = "basic"
#: The secondary intervals corrected together by Holm's method if one is used to conclude, and
#: the family-wise level; S2, whose bootstrap ignores the units, is left out.
HOLM_FAMILY = ("s1_h2_pair", "s3a_effnet_matched", "s3b_effnet_h2_pair", "s3c_backbones",
               "s4_one_image_per_unit")
HOLM_LEVEL = 0.05
VOID_RUN = "void: the run is void"
#: The near-duplicate units of the 1,440 non-test images (the manifest's groups), fixed with the
#: protocol: their number, the largest's size, the units of two or more images and their images.
UNITS = {"images": 1440, "units": 777, "largest_unit": 107, "multi_image_units": 214,
         "images_in_multi_image_units": 877}
#: The representations' label-free facts on those images, measured before the protocol was
#: written: components, the share of the variance they keep (6 decimals), the PCA's solver.
REPRESENTATIONS = {"dinov2_95": (118, 0.950665, "full"), "fusion_95": (133, 0.950408, "full"),
                   "dinov2_pca50_h2": (50, 0.857571, "randomized"),
                   "effnet_95": (327, 0.950259, "full"),
                   "effnet_pca50_h2": (50, 0.712881, "randomized"),
                   "effnet_fusion_95": (335, 0.950228, "full")}
VARIANCE_TOLERANCE = 1e-6
#: Every representation, fitted in each resample of the unit bootstrap.
ARMS = ("dinov2_95", "fusion_95", "dinov2_pca50_h2", "effnet_95", "effnet_pca50_h2",
        "effnet_fusion_95")
#: The secondary comparisons read from the same resamples: (compared, baseline).
SECONDARY_PAIRS = {"s1_h2_pair": ("fusion_95", "dinov2_pca50_h2"),
                   "s3a_effnet_matched": ("effnet_fusion_95", "effnet_95"),
                   "s3b_effnet_h2_pair": ("effnet_fusion_95", "effnet_pca50_h2"),
                   "s3c_backbones": ("dinov2_95", "effnet_95")}
#: The bootstrap's seed for the primary bounds' Monte Carlo spread, which decides nothing.
SPREAD_STATES = tuple(range(43, 53))
#: H2's published numbers (``results/neu/outputs_neu_p1p2_summary.json``, ``P2_H2``) its recomputation
#: must give.
H2_KEYS = ("cnn_only_nmi", "fusion_nmi", "delta_nmi", "delta_ci", "fusion_ari")
HYPOTHESIS = ("H8: in the DINOv2 ViT-S/14 space, fusing the 48 morphology descriptors raises "
              "the unit-weighted NMI of k-means against NEU-DET's six classes: the lower bound "
              "of the 95% interval of the gain is above 0 and the estimated gain is 0.03 or "
              "more (the 1,440 non-test images)")


class Stop(Exception):
    """A check failed: nothing of H8 was computed, or the inputs changed during the run."""


def sha256_file(path: str) -> str:
    return h5g.sha256_file(path)


def _relative(path: str) -> str:
    return os.path.relpath(path, HERE).replace(os.sep, "/")


def protocol_sha256(path=None) -> str:
    """The SHA-256 of the protocol: the text above its notes after the run."""
    with open(path or PROTOCOL, "rb") as fh:
        parts = fh.read().split(NOTES_MARK.encode("utf-8"))
    if len(parts) != 2:
        raise Stop(f"{PROTOCOL_FILE} must hold its heading of notes after the run exactly once")
    return hashlib.sha256(parts[0]).hexdigest()


def locked_versions(lock=None) -> dict:
    with open(lock or os.path.join(HERE, "requirements-lock.txt"), encoding="utf-8") as fh:
        pins = {line.split("==")[0].strip().lower(): line.split("==")[1].strip()
                for line in fh if "==" in line and not line.lstrip().startswith("#")}
    return {name: pins[name] for name in LOCKED}


def check_environment(installed=None) -> dict:
    installed = installed or {name: metadata.version(name) for name in LOCKED}
    wanted = locked_versions()
    wrong = {name: (installed[name], wanted[name]) for name in LOCKED
             if installed[name].split("+", 1)[0] != wanted[name]}
    if wrong:
        raise Stop(f"the libraries are not the lock's: {wrong} (installed, locked): run it in "
                   f"an environment built from requirements-lock.txt")
    return installed


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Stop(f"git could not tell whether the protocol was committed and pushed: {exc}")


def check_committed_and_pushed() -> dict:
    """The protocol, the code and the artefacts committed with them must be tracked, no file
    under defect_clustering/ untracked, no tracked file different from the commit, and a remote
    branch must hold the commit: the protocol was pushed before the run."""
    files = [PROTOCOL_FILE, *CODE, *ARTEFACTS]
    untracked = [f for f in files if not _git("ls-files", "--", f).strip()]
    untracked += _git("ls-files", "--others", "--exclude-standard", "--",
                      "defect_clustering").split()
    changed = _git("status", "--porcelain", "--untracked-files=no").strip()
    if untracked or changed:
        raise Stop(f"commit the protocol and the code before the run: untracked {untracked}, "
                   f"changed {changed.splitlines()[:5]}")
    remotes = _git("branch", "-r", "--contains", "HEAD").split()
    if not remotes:
        raise Stop("push the commit before the run: no remote branch holds it")
    return {"commit": _git("rev-parse", "HEAD").strip(),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "remote_branches": remotes,
            "protocol_blob": _git("rev-parse", f"HEAD:{PROTOCOL_FILE}").strip()}


def check_folder(summary=None) -> None:
    if os.path.exists(summary or SUMMARY):
        raise Stop(f"{_relative(summary or SUMMARY)} exists: an earlier run left it")


def digests(frames, folder) -> dict:
    """The SHA-256 of the protocol, of each file of :data:`CODE`, and of the manifest's files
    as they are on disk."""
    from steeldefect_simulator import manifest

    names = sorted(frames["record"]["files"]) + [manifest.MANIFEST_JSON]
    return {"protocol": protocol_sha256(),
            "code": {name: sha256_file(os.path.join(HERE, *name.split("/"))) for name in CODE},
            "manifest": {name: sha256_file(os.path.join(folder, name)) for name in names}}


def check_calibration(path=None) -> dict:
    """The calibration's record: computed by the code as it is (its SHA-256 of h8.py, the check
    and the modules they call), with the protocol's design, and its decision the interval
    :data:`INTERVAL` names."""
    from defect_clustering.analysis import h8_check

    path = path or CHECK
    if not os.path.exists(path):
        raise Stop(f"{CHECK_FILE} is absent: run python -m defect_clustering.analysis.h8_check")
    with open(path, encoding="utf-8") as fh:
        recorded = json.load(fh)
    if recorded.get("code") != h8_check.code_digests():
        raise Stop(f"{CHECK_FILE} was computed by other code than the files it records as they "
                   f"are: run the check again")
    design = {key: recorded.get(key) for key in CHECK_DESIGN}
    if design != CHECK_DESIGN:
        raise Stop(f"{CHECK_FILE} ran with {design}, the protocol quotes {CHECK_DESIGN}")
    chosen = recorded["decision"]["interval"]
    if chosen is None:
        raise Stop("the calibration passed no interval: H8 does not run")
    if chosen != INTERVAL or INTERVAL not in h8.INTERVALS:
        raise Stop(f"the calibration chose the {chosen} interval, the runner's INTERVAL is "
                   f"{INTERVAL}")
    return {"file": CHECK_FILE, "sha256": sha256_file(path), "interval": chosen,
            "passing": recorded["decision"]["passing"],
            "largest_share": recorded["decision"]["largest_share"], **design}


def load_inputs(neu_root: str, manifest_dir=None):
    """``run_loop_h6_neu.load_inputs`` (the manifest, the rows matched to it by file, the DINOv2
    cache checked against its SHA-256 and its record), with the test's rows of the DINOv2
    cache set to NaN as soon as it is loaded; a refused record stops the run."""
    try:
        classes, y_all, frames, matched, X, read = h6run.load_inputs(neu_root, manifest_dir)
    except ValueError as exc:
        raise Stop(str(exc)) from None
    X = np.array(X, dtype=np.float32, copy=True)
    X[np.asarray(matched["subset"]) == "test"] = np.nan
    return classes, np.asarray(y_all), frames, matched, X, read


def load_caches(images) -> tuple:
    """The EfficientNet and morphology caches, never computed here: each must exist, have the
    SHA-256 the protocol fixes, and a record of the folder's images."""
    X, read = {}, {}
    for name, path in CACHES.items():
        relative = _relative(path)

        def stop(relative=relative):
            raise Stop(f"{relative} would be computed again: H8 reads the caches only")

        if not os.path.exists(path):
            raise Stop(f"{relative} is absent: run experiments/neu/run_neu_p1p2.py, which computes and caches it")
        found = sha256_file(path)
        if found != CACHE_SHA256[name]:
            raise Stop(f"{relative} is not the cache the protocol names (SHA-256 {found[:12]})")
        try:
            X[name], origin = neu.cached(path, stop, images)
        except ValueError as exc:
            raise Stop(str(exc)) from None
        read[name] = {"file": relative, "array_sha256": found, "origin": origin["origin"],
                      "shape": list(X[name].shape)}
    return X, read


def non_test_rows(matched) -> tuple:
    """The positions of the non-test images in the reading order, their units (numbered by
    their first image in that order) and the units' facts, which must be the protocol's; no unit
    may hold test and non-test images."""
    subset, group = np.asarray(matched["subset"]), np.asarray(matched["group"])
    keep = np.flatnonzero(subset != "test")
    shared = set(group[keep]) & set(group[subset == "test"])
    if shared:
        raise Stop(f"{len(shared)} unit(s) hold test and non-test images")
    units = groups.group_members(group[keep])
    sizes = np.array([len(m) for m in units])
    facts = {"images": int(len(keep)), "units": len(units), "largest_unit": int(sizes.max()),
             "multi_image_units": int((sizes > 1).sum()),
             "images_in_multi_image_units": int(sizes[sizes > 1].sum())}
    if facts != UNITS:
        raise Stop(f"the non-test images' units are {facts}, not the protocol's {UNITS}")
    return keep, units, facts


def non_test(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The non-test rows of a cache; refused unless finite."""
    rows = np.asarray(x)[keep]
    if not np.isfinite(rows).all():
        raise Stop("a non-test row of a cache is not finite")
    return rows


def published_h2(path=None) -> dict:
    with open(path or H2_SUMMARY, encoding="utf-8") as fh:
        return json.load(fh)["P2_H2"]


def reproduce_h2(X_cnn: np.ndarray, X_morph: np.ndarray, y: np.ndarray, published: dict) -> dict:
    """H2 computed again (``run_ablation``, as ``experiments/neu/run_neu_p1p2.py`` ran it, with H2's number of
    resamples): its five published numbers must come back exactly."""
    from defect_clustering.analysis.group_analysis import h2_verdict, run_ablation

    started = time.time()
    table = run_ablation(cnn_features=X_cnn, seg_features=X_morph, labels_expert=y, k=h8.K,
                         random_state=h8.RANDOM_STATE, n_bootstrap=int(published["n_bootstrap"]))
    verdict = h2_verdict(table)
    fusion = table.set_index("feature_set").loc["fusion_block_pca"]
    found = {"cnn_only_nmi": verdict["cnn_nmi"], "fusion_nmi": verdict["fusion_nmi"],
             "delta_nmi": verdict["delta_nmi"], "delta_ci": verdict["delta_ci"],
             "fusion_ari": float(fusion["ari"])}
    wanted = {key: published[key] for key in H2_KEYS}
    if found != wanted or int(fusion["n_seeds"]) != int(published["n_seeds"]):
        raise Stop(f"H2 is not reproduced from these caches in this environment: {found}, "
                   f"published {wanted}")
    columns = ("feature_set", "nmi", "nmi_seed_min", "nmi_seed_max", "ari", "silhouette",
               "n_features", "delta_nmi_vs_cnn", "delta_ci_low", "delta_ci_high")
    rows = [{c: (None if isinstance(v, float) and not math.isfinite(v) else v)
             for c, v in ((c, row[c].item() if hasattr(row[c], "item") else row[c])
                          for c in columns)}
            for _, row in table.iterrows()]
    return {"published": wanted, "recomputed": found, "table": rows, "images": int(len(y)),
            "n_seeds": int(fusion["n_seeds"]), "n_bootstrap": int(fusion["n_bootstrap"]),
            "seconds": round(time.time() - started, 1)}


def check_representations(reps) -> dict:
    """The representations' components, explained variance and solver must be the protocol's."""
    found = {name: (int(r["n_components"]), float(r["explained_variance"]), str(r["solver"]))
             for name, r in reps.items()}
    wrong = {name: found.get(name) for name, (n, v, solver) in REPRESENTATIONS.items()
             if name not in found or found[name][0] != n or found[name][2] != solver
             or not abs(found[name][1] - v) <= VARIANCE_TOLERANCE}
    if wrong or set(found) != set(REPRESENTATIONS):
        raise Stop(f"the representations are not the protocol's: found {found}")
    return {name: {"n_components": n, "explained_variance": v, "solver": solver}
            for name, (n, v, solver) in found.items()}


def p_value(delta: float, gains, method: str) -> float:
    """The two-sided p-value of a gain read on an interval method: the smallest alpha at which
    the (1 - alpha) interval excludes 0, found by bisection (the interval narrows as alpha
    grows). The widest interval the B replicates give is at alpha = 2 / (B + 1); a 0 outside it
    gets that value, a lower bound on the p-value."""
    gains = np.asarray(gains, dtype=np.float64)

    def excludes(alpha):
        low, high = h8.interval(delta, gains, method, alpha=alpha)
        return low > 0 or high < 0

    low_alpha, high_alpha = 2.0 / (len(gains) + 1), 1.0 - 1e-12
    if excludes(low_alpha):
        return float(low_alpha)
    if not excludes(high_alpha):
        return 1.0
    for _ in range(60):
        middle = (low_alpha + high_alpha) / 2.0
        if excludes(middle):
            high_alpha = middle
        else:
            low_alpha = middle
    return float(high_alpha)


def holm(p_values: dict) -> dict:
    """Holm's step-down adjustment of a family of p-values (adjusted values monotone, at most
    1)."""
    order = sorted(p_values, key=lambda name: (p_values[name], name))
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        out[name] = running
    return out


def holm_family(secondary: dict) -> None:
    """Holm's adjusted p-value of each analysis of :data:`HOLM_FAMILY`, and whether it shows a
    difference (adjusted p-value below :data:`HOLM_LEVEL`), written into its entry."""
    adjusted = holm({name: secondary[name]["p_value"] for name in HOLM_FAMILY})
    for name in HOLM_FAMILY:
        secondary[name]["holm_p_value"] = adjusted[name]
        secondary[name]["shows_a_difference"] = bool(adjusted[name] < HOLM_LEVEL)


def comparison(scores, boot, compared: str, baseline: str, read: str = None) -> dict:
    """``h8.compare`` without its replicates (the summary holds each arm's), with both arms'
    mean scores, the interval it is read on, the side of 0 that interval lies on, whether it
    holds the estimate, and its two-sided p-value."""
    read = read or INTERVAL
    out = h8.compare(scores, boot, baseline, compared)
    gains = np.asarray(out.pop("gains"))
    out["baseline_nmi"] = float(np.mean(scores[baseline]["nmi_weighted"]))
    out["compared_nmi"] = float(np.mean(scores[compared]["nmi_weighted"]))
    out["read"] = read
    low, high = out["intervals"][read]
    out["interval_side"] = "above 0" if low > 0 else "below 0" if high < 0 else "holds 0"
    out["estimate_inside_interval"] = bool(low <= out["estimate"] <= high)
    out["p_value"] = p_value(out["estimate"], gains, read)
    return out


def _bootstrap_record(boot, random_state: int) -> dict:
    rows = np.asarray(boot["rows"])
    return {"arms": list(boot["arms"]), "B": int(len(rows)), "random_state": int(random_state),
            "nmi": {arm: boot["nmi"][:, j].tolist() for j, arm in enumerate(boot["arms"])},
            "rows": {"min": int(rows.min()), "mean": float(rows.mean()), "max": int(rows.max())}}


def describe(X, y, weights, scores, seeds, class_names) -> dict:
    """S5, descriptive: per representation, the scores' spread over the seeds, the agreement of
    the seeds' partitions (label-free), the silhouette of the lowest-inertia seed's partition
    (Euclidean, images unweighted; comparable within a representation only); for the primary
    pair, that partition against the classes, in images and in units, and the agreement of the
    two arms' partitions seed by seed. The partitions are fitted again: their inertia must be
    the one ``seed_scores`` recorded (k-means is deterministic on one thread)."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    out, partitions, refits_equal = {}, {}, True
    for arm in ARMS:
        parts = []
        for k, seed in enumerate(seeds):
            fit = h8.kmeans_fit(X[arm], seed, weights)
            refits_equal = refits_equal and float(fit.inertia_) == scores[arm]["inertia"][k]
            parts.append(fit.labels_)
        partitions[arm] = parts
        best = int(np.argmin(scores[arm]["inertia"]))
        agreement = [float(adjusted_rand_score(a, b)) for a, b in itertools.combinations(parts, 2)]
        nmi = scores[arm]["nmi_weighted"]
        out[arm] = {"nmi_weighted": {"mean": float(np.mean(nmi)), "min": float(np.min(nmi)),
                                     "max": float(np.max(nmi))},
                    "nmi_images_mean": float(np.mean(scores[arm]["nmi_images"])),
                    "ari_mean": float(np.mean(scores[arm]["ari"])),
                    "seed_to_seed_ari": {"min": min(agreement),
                                         "mean": float(np.mean(agreement))},
                    "lowest_inertia_seed": int(seeds[best]),
                    "silhouette_lowest_inertia_seed": float(silhouette_score(
                        np.asarray(X[arm], dtype=np.float64), parts[best]))}
    for arm in (h8.BASELINE, h8.COMPARED):
        labels = partitions[arm][int(np.argmin(scores[arm]["inertia"]))]
        images = np.zeros((len(class_names), h8.K), dtype=int)
        units = np.zeros((len(class_names), h8.K))
        np.add.at(images, (y, labels), 1)
        np.add.at(units, (y, labels), weights)
        out[arm]["contingency_lowest_inertia_seed"] = {
            "rows": list(class_names), "images": images.tolist(), "units": units.tolist()}
    same_seed = [float(adjusted_rand_score(a, b))
                 for a, b in zip(partitions[h8.BASELINE], partitions[h8.COMPARED])]
    out["primary_arms_agreement_ari"] = {"min": min(same_seed), "mean": float(np.mean(same_seed)),
                                         "max": max(same_seed)}
    out["refits_equal"] = bool(refits_equal)
    return out


def monte_carlo_spread(X, y, units, delta: float) -> dict:
    """The primary pair's bounds with the bootstrap seeded by each of :data:`SPREAD_STATES`
    instead of ``h8.RANDOM_STATE``, and the readings they would give; it decides nothing."""
    pair = [h8.BASELINE, h8.COMPARED]
    bounds = {}
    for state in SPREAD_STATES:
        boot = h8.unit_bootstrap({arm: X[arm] for arm in pair}, y, units, pair, h8.B, state)
        gains = boot["nmi"][:, 1] - boot["nmi"][:, 0]
        bounds[str(state)] = {method: h8.interval(delta, gains, method)
                              for method in h8.INTERVALS}
    lows = [b[INTERVAL][0] for b in bounds.values()]
    highs = [b[INTERVAL][1] for b in bounds.values()]
    readings = [h8.reading(delta, *b[INTERVAL]) for b in bounds.values()]
    return {"states": list(SPREAD_STATES), "interval": INTERVAL, "bounds": bounds,
            "lower_range": [min(lows), max(lows)], "upper_range": [min(highs), max(highs)],
            "readings": {r: readings.count(r) for r in h8.READINGS if r in readings}}


def analyse(reps, y, units, representatives, class_names, say=None) -> dict:
    """H8's numbers on the non-test images: the primary comparison and its reading, the
    secondary analyses and the Monte Carlo spread, with every score and replicate they come
    from."""
    say = say or (lambda message: None)
    X = {arm: reps[arm]["X"] for arm in ARMS}
    weights = h8.unit_weights(units, len(y))
    seeds = [h8.RANDOM_STATE + s for s in range(h8.N_SEEDS)]
    pair = [h8.BASELINE, h8.COMPARED]
    say("the seeds' partitions")
    scores = {arm: h8.seed_scores(X[arm], y, weights, seeds) for arm in ARMS}
    say("the unit bootstrap")
    boot = h8.unit_bootstrap(X, y, units, list(ARMS), h8.B, h8.RANDOM_STATE)
    primary = comparison(scores, boot, h8.COMPARED, h8.BASELINE)
    low, high = primary["intervals"][INTERVAL]
    primary.update(interval=[low, high], interval_method=INTERVAL,
                   reading=h8.reading(primary["estimate"], low, high),
                   estimate_inside_interval=bool(low <= primary["estimate"] <= high))
    secondary = {name: comparison(scores, boot, compared, baseline)
                 for name, (compared, baseline) in SECONDARY_PAIRS.items()}
    say("S2, H2's statistic and bootstrap")
    singles = [np.array([i]) for i in range(len(y))]
    s2_scores = {arm: h8.seed_scores(X[arm], y, None, seeds) for arm in pair}
    s2_boot = h8.unit_bootstrap({arm: X[arm] for arm in pair}, y, singles, pair, h8.B,
                                h8.RANDOM_STATE, weighted=False)
    secondary["s2_image_bootstrap"] = comparison(s2_scores, s2_boot, h8.COMPARED, h8.BASELINE,
                                                 read=S2_INTERVAL)
    say("S4, one image per unit")
    rows = np.asarray(representatives)
    X4, y4 = {arm: X[arm][rows] for arm in pair}, y[rows]
    s4_scores = {arm: h8.seed_scores(X4[arm], y4, np.ones(len(rows)), seeds) for arm in pair}
    s4_boot = h8.unit_bootstrap(X4, y4, [np.array([i]) for i in range(len(rows))], pair, h8.B,
                                h8.RANDOM_STATE)
    secondary["s4_one_image_per_unit"] = comparison(s4_scores, s4_boot, h8.COMPARED,
                                                    h8.BASELINE)
    holm_family(secondary)
    say("S5, descriptive")
    descriptive = describe(X, y, weights, scores, seeds, class_names)
    say("the Monte Carlo spread")
    spread = monte_carlo_spread(X, y, units, primary["estimate"])
    return {"results": {"primary": primary, "secondary": secondary,
                        "descriptive": descriptive, "spread": spread},
            "scores": scores, "bootstrap": _bootstrap_record(boot, h8.RANDOM_STATE),
            "s2": {"statistic": "image-level NMI of k-means without weights; every image a "
                                "unit of the bootstrap",
                   "scores": s2_scores, "bootstrap": _bootstrap_record(s2_boot, h8.RANDOM_STATE)},
            "s4": {"statistic": "NMI of k-means on one image per unit (the smallest image_id)",
                   "images": int(len(rows)), "scores": s4_scores,
                   "bootstrap": _bootstrap_record(s4_boot, h8.RANDOM_STATE)}}


def design() -> dict:
    return {"k": h8.K, "seeds": [h8.RANDOM_STATE + s for s in range(h8.N_SEEDS)],
            "n_init": h8.N_INIT, "pca_variance": h8.PCA_VARIANCE, "bootstrap_B": h8.B,
            "random_state": h8.RANDOM_STATE, "alpha": h8.ALPHA, "min_gain": h8.MIN_GAIN,
            "baseline": h8.BASELINE, "compared": h8.COMPARED, "interval": INTERVAL,
            "s2_interval": S2_INTERVAL, "quantiles": "weibull", "arms": list(ARMS),
            "secondary_pairs": {name: list(p) for name, p in SECONDARY_PAIRS.items()},
            "holm_family": list(HOLM_FAMILY), "holm_level": HOLM_LEVEL,
            "spread_states": list(SPREAD_STATES)}


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def json_safe(value):
    """``value`` with every non-finite float written as None (JSON null): a NaN must not stop
    the summary from being written after the run (the reading of a non-finite estimate or bound
    is already "void")."""
    if isinstance(value, dict):
        return {key: json_safe(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_summary(summary: dict, path=None) -> None:
    data = _json_bytes(json_safe(summary))   # serialised whole before the file is opened
    with open(path or SUMMARY, "wb") as fh:
        fh.write(data)


def run(args) -> dict:
    from steeldefect_simulator import manifest

    installed = check_environment()
    calibration = check_calibration()
    classes, y_all, frames, matched, X, read = load_inputs(args.neu_root, args.manifest)
    caches, caches_read = load_caches(read["images"])
    keep, units, unit_facts = non_test_rows(matched)
    image_ids = np.asarray(matched["image_id"])[keep]
    file_of = dict(zip(frames["images"]["image_id"].astype(str),
                       frames["images"]["file"].astype(str)))
    files = [file_of[str(i)] for i in image_ids]
    representatives = groups.representatives(image_ids, np.asarray(matched["group"])[keep])
    git = None
    if not args.check:
        git = check_committed_and_pushed()
        check_folder()
    folder = str(args.manifest or manifest.MANIFEST_DIR)
    before = digests(frames, folder)
    started = time.time()

    def say(message):
        print(f"{message} ({time.time() - started:.0f} s)", flush=True)

    with neu.one_thread():
        say("H2 computed again on the 1,800 images")
        h2 = reproduce_h2(caches["efficientnet_b0"], caches["morphology_v4"], y_all,
                          published_h2())
        y = y_all[keep]
        reps = h8.build_representations(non_test(X, keep),
                                        non_test(caches["morphology_v4"], keep),
                                        non_test(caches["efficientnet_b0"], keep))
        facts = check_representations(reps)
        if args.check:
            return {"checked": True, "h2_recomputed": h2, "data": unit_facts,
                    "representations": facts, "calibration": calibration,
                    "environment_locked": installed, **read, "caches": caches_read}
        out = analyse(reps, y, units, representatives, classes, say)
        env = neu.environment()
    after = digests(frames, folder)
    summary = {
        "source_version": h5g.SRC, "dataset": "NEU-DET (public)", "classes": classes,
        "hypothesis": HYPOTHESIS,
        "protocol": {"file": PROTOCOL_FILE, "sha256": before["protocol"]},
        "code": {**git, "files": before["code"]}, "manifest_files": before["manifest"], **read,
        "caches": caches_read, "calibration": calibration, "h2_recomputed": h2,
        "data": {**unit_facts, "test_rows": "set to NaN in the DINOv2 cache when loaded, "
                                            "dropped from every cache: no test image is used",
                 "rows_sha256": hashlib.sha256("\n".join(files).encode("utf-8")).hexdigest(),
                 "representatives": int(len(representatives)),
                 "representatives_sha256": hashlib.sha256(
                     "\n".join(image_ids[representatives]).encode("utf-8")).hexdigest()},
        "design": design(), "representations": facts, **out,
        "seconds": round(time.time() - started, 1), "modules": h6run.loaded_modules(),
        "environment": env, "environment_locked": installed}
    void = []
    if after != before:
        void.append("the protocol, the code or the manifest changed during the run")
    if not out["results"].get("descriptive", {}).get("refits_equal", True):
        void.append("k-means fitted again did not give the recorded inertias")
    if void:
        summary["void"] = "; ".join(void) + ": this run is void"
        summary["results"]["primary"]["reading"] = VOID_RUN
    write_summary(summary)
    if void:
        raise Stop(summary["void"])
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="H8: clustering on DINOv2 on NEU-DET.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--check", action="store_true",
                        help="the checks and H2's recomputation only; writes nothing")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h6run.Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    if args.check:
        print(json.dumps(summary, indent=2))
        return 0
    primary = summary["results"]["primary"]
    low, high = primary["interval"]
    print(f"H8: {primary['estimate']:+.4f} [{low:+.4f}; {high:+.4f}] "
          f"({primary['interval_method']}): {primary['reading']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
