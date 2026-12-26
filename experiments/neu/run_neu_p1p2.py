"""Validate P1 (active learning) and P2 (clustering + CNN/morphology fusion) on the
REAL public NEU-DET dataset, reusing the existing pipeline functions on precomputed
real features. Honest provenance: source_version='neu-det-v1' (public, NOT plant data).

  CNN embedding : torchvision EfficientNet-B0 (ImageNet), GAP + L2, 1280-d  -> stands in for the inspection CNN
  Morphology    : 24 regionprops+Hu+GLCM descriptors (defect_clustering.features) of each
                  8-connected component of the Otsu foreground, aggregated by mean and max
                  over the components (48 columns)
  P2 (H2)       : defect_clustering.analysis.group_analysis.run_ablation (cnn vs fusion),
                  20 k-means seeds, paired bootstrap of the NMI gain over images and seeds
  P1 (H1)       : steeldefect_active_learning.active_learning.budget_curve.* (savings curve)

Outputs (isolated, synthetic untouched):
  defect_clustering/outputs_neu/{ablation_results.csv, cluster_metrics.json}
  steeldefect_active_learning/outputs_neu/{al_budget_savings.json, al_budget_curve.csv}
  results/neu/outputs_neu_p1p2_summary.json  (tracked; includes the per-budget AL curve as P1_curve)

NumPy, SciPy, scikit-learn and torch run on one thread: with several, sums are rounded in
another order, and the fourth decimal of P2 then depends on their number (see one_thread).
The morphology features are still extracted by one process per core, each image on its own.

The embeddings and the morphology features are cached under defect_clustering/outputs_neu,
each with a record of the images and of the versions it was computed from. The next runs
read a cache only with its record and for the same images, and ``--recompute-features``
computes both again. The summary records, under ``environment``, the versions of Python
and of the packages each part was computed with, the thread pools, a fingerprint of the
images, and the origin of each set of features: computed in the run, or read from a cache,
then with the versions that computed it. ``--only p2`` recomputes P2 and keeps P1, with
its record, as the summary holds it. Paths are relative to this file, so the script runs
from any folder.
"""
from __future__ import annotations
import argparse, contextlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
SRC = "neu-det-v1"
NEU_ROOT = os.path.join(HERE, "steeldefect_ssl", "data", "neu_det", "raw")
DC_OUT = os.path.join(HERE, "defect_clustering", "outputs_neu")
AL_OUT = os.path.join(HERE, "steeldefect_active_learning", "outputs_neu")
SUMMARY = os.path.join(HERE, "results/neu/outputs_neu_p1p2_summary.json")


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:  # LF, as the file is tracked
        json.dump(obj, fh, indent=2)


#: Distributions the numbers depend on: images are decoded by Pillow and OpenCV, the
#: features come from torch, torchvision, OpenCV and scikit-image, and the clusterings and
#: classifiers from scikit-learn on NumPy and SciPy.
RECORDED_PACKAGES = ("numpy", "scipy", "scikit-learn", "scikit-image", "pandas", "torch",
                     "torchvision", "pillow")
#: Any of these provides the ``cv2`` module.
OPENCV_BUILDS = ("opencv-python-headless", "opencv-python", "opencv-contrib-python-headless",
                 "opencv-contrib-python")
COMPUTED, FROM_CACHE = "computed in this run", "read from a cache"


@contextlib.contextmanager
def one_thread():
    """Run NumPy, SciPy, scikit-learn and torch on one thread, here and in child processes.

    Several threads add their partial sums in another order than one does, and the rounding
    differs. On NEU-DET, one of the 20 k-means runs on the CNN embedding then ends in
    another partition (an NMI of 0.8761 with 12 threads, 0.8782 with one), which moved the
    fourth decimal of the P2 numbers (with the features before the Hu round-off fix of 15
    December): a gain of +0.0065 with 12 threads, +0.0064 with one.
    With one thread the order of these sums is fixed: a second run gave the same bytes. It
    was the same 12-core machine: another number of cores was not tried. The worker
    processes of the morphology step (one per core, each image on its own) and OpenCV's
    own threads are not limited.
    """
    from threadpoolctl import threadpool_limits
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})    # for the libraries loaded from here on
    try:
        with threadpool_limits(limits=1):                # and for those loaded already
            yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def environment():
    """Python, platform and package versions of this run, to store next to its numbers."""
    import platform
    import sysconfig
    from importlib import metadata
    from threadpoolctl import threadpool_info

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    packages = {name: version(name) for name in RECORDED_PACKAGES}
    # The OpenCV builds installed, under their own names. One is the normal case; several
    # write the same cv2 folder, so "cv2" gives the version of the module that Python
    # loads: None without OpenCV, which a run that reads both caches does not need.
    packages.update({build: version(build) for build in OPENCV_BUILDS if version(build)})
    try:
        import cv2
    except ImportError:
        cv2 = None
    # The BLAS and OpenMP thread pools loaded so far in this process: OpenBLAS picks its
    # code from the processor ("architecture"), and the number of threads sets the order
    # of the sums. Their file paths are left out. OpenCV's own threads and the pools of
    # worker processes are not listed.
    kept = ("internal_api", "version", "architecture", "num_threads")
    pools = [{key: pool[key] for key in kept if pool.get(key) is not None}
             for pool in threadpool_info()]
    # The platform is the one Python and the packages are built for; the machine differs
    # from it under emulation (an x64 Python on an ARM64 processor).
    return {"python": platform.python_version(), "platform": sysconfig.get_platform(),
            "machine": platform.machine(), "packages": packages,
            "cv2": cv2.__version__ if cv2 else None,
            "thread_pools": sorted(pools, key=lambda pool: sorted(pool.items(), key=str))}


def images_fingerprint(root, paths):
    """SHA-256 of the images' names and contents, in the order they are read.

    It identifies the copy of the dataset in the folder: NEU-DET circulates in several
    copies, and a copy with other names, another split into folders or re-encoded images
    gives another fingerprint. A feature cache is saved with the fingerprint of the images
    it was computed from, and refused when the folder holds others. Names are relative to
    ``root`` and written with "/", so neither the folder's location nor the operating
    system counts.
    """
    import hashlib
    digest = hashlib.sha256()
    for p in paths:
        digest.update(os.path.relpath(p, root).replace(os.sep, "/").encode("utf-8") + b"\0")
        with open(p, "rb") as fh:
            digest.update(hashlib.sha256(fh.read()).digest())
    return digest.hexdigest()


def cached(path, compute, images, recompute=False, details=None):
    """The array saved at ``path``, or ``compute()``, then saved there; and its origin.

    ``images`` is the count and the fingerprint of the images. A computed array is saved
    with a record, ``path`` + ".json": these images, the environment and ``details()``.
    The origin returned is what the summary stores for this set of features:
    ``{"origin": "computed in this run", ...}``, or ``{"origin": "read from a cache",
    "computed_with": ..., ...}`` with the environment of the run that computed the array.

    A cache is read only with its record. It is refused, and left as it is, when it has
    none (a cache written before the records existed, or whose record could not be saved),
    when its record names other images, and when it has not one row per image.
    """
    record_path = path + ".json"
    refused = "remove it, or pass --recompute-features"
    if os.path.exists(path) and not recompute:
        if not os.path.exists(record_path):
            raise ValueError(f"{path} has no record of the images and versions it was computed "
                             f"from: {refused}")
        with open(record_path, encoding="utf-8") as fh:
            record = json.load(fh)
        if record["images"] != images:
            raise ValueError(f"{path} was computed from other images (fingerprint "
                             f"{record['images']['sha256'][:12]}, against {images['sha256'][:12]} "
                             f"for these): {refused}")
        X = np.load(path)
        if X.shape[0] != images["count"]:
            raise ValueError(f"{path} holds {X.shape[0]} rows for {images['count']} images: "
                             f"{refused}")
        return X, {"origin": FROM_CACHE, **record["details"],
                   "computed_with": record["environment"]}
    X = compute()
    if X.shape[0] != images["count"]:
        raise ValueError(f"{X.shape[0]} rows of features for {images['count']} images")
    extra = details() if details else {}
    if os.path.exists(record_path):
        os.remove(record_path)      # a save that fails must not leave the record of another array
    np.save(path, X)
    _write_json(record_path, {"images": images, "environment": environment(), "details": extra})
    print(f"  {X.shape} -> {path}")
    return X, {"origin": COMPUTED, **extra}


def list_data(root=NEU_ROOT):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    paths, y = [], []
    for i, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith((".jpg", ".png", ".bmp", ".jpeg")):
                paths.append(os.path.join(root, c, f)); y.append(i)
    return classes, paths, np.array(y, dtype=int)


def cnn_weights():
    """File name of the ImageNet weights: it ends with the first digits of their SHA-256."""
    import torchvision
    return os.path.basename(torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1.url)


def cnn_embeddings(paths):
    import torch, torchvision
    from torch import nn
    from PIL import Image
    w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = torchvision.models.efficientnet_b0(weights=w); model.classifier = nn.Identity()
    model.eval(); tf = w.transforms()
    feats = []
    with torch.no_grad():
        batch = []
        for i, p in enumerate(paths):
            batch.append(tf(Image.open(p).convert("RGB")))
            if len(batch) == 64 or i == len(paths) - 1:
                x = torch.stack(batch)
                e = model(x).numpy()
                feats.append(e); batch = []
                print(f"  CNN embed {i + 1}/{len(paths)}", end="\r")
    X = np.concatenate(feats).astype("float32")
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)   # L2
    print()
    return X


def otsu_mask(img):
    """0/255 mask of a grey image: Otsu's threshold, inverted when its mean exceeds 127.

    The mean is 255 times the share of pixels above the threshold, so the defect, the
    foreground, is the smaller side of the threshold, except when the bright side holds
    between 49.8 % and 50 % of the pixels: the dark side, larger by less than 0.4 % of the
    image, is then the foreground. 13 of the 1,800 NEU-DET images are in that case.
    """
    import cv2
    _, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - m if m.mean() > 127 else m


def morphology(paths, n_jobs=-1):
    import cv2
    from defect_clustering.features.segmentation_features import extract_batch
    masks, intens = [], []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:              # imread returns None instead of raising
            raise OSError(f"OpenCV could not read {p}")
        masks.append(otsu_mask(img)); intens.append(img)
    return np.nan_to_num(extract_batch(masks, intensity_images=intens,
                                       aggregation="mean_max", n_jobs=n_jobs)).astype("float32")


def budget_curve_summary(df):
    """Mean and standard deviation of macro-F1 per strategy and budget, over the seeds."""
    budgets = sorted(int(b) for b in df["budget"].unique())
    strategies = sorted(df["strategy"].unique())
    stats = df.groupby(["strategy", "budget"])["macro_f1"].agg(["mean", "std"])
    return {"source_version": SRC, "metric": "macro_f1", "n_seeds": int(df["seed"].nunique()),
            "budgets": budgets,
            "mean": {s: [round(float(stats.loc[(s, b), "mean"]), 4) for b in budgets] for s in strategies},
            "std": {s: [round(float(stats.loc[(s, b), "std"]), 4) for b in budgets] for s in strategies}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="P1 and P2 on the public NEU-DET dataset.")
    parser.add_argument("--only", choices=("all", "p2"), default="all",
                        help="p2: recompute P2 and keep P1 as the summary holds it")
    parser.add_argument("--neu-root", default=NEU_ROOT,
                        help="folder that holds the six NEU-DET class folders")
    parser.add_argument("--recompute-features", action="store_true",
                        help="compute the embeddings and the morphology features again, "
                             "instead of reading their cache files")
    args = parser.parse_args(argv)
    with one_thread():
        run(args)


def run(args):
    os.makedirs(DC_OUT, exist_ok=True); os.makedirs(AL_OUT, exist_ok=True)

    classes, paths, y = list_data(args.neu_root)
    print(f"NEU-DET: {len(paths)} images, {len(classes)} classes {classes}")
    images = {"count": len(paths), "sha256": images_fingerprint(args.neu_root, paths)}
    X_cnn, cnn_origin = cached(os.path.join(DC_OUT, "neu_cnn.npy"), lambda: cnn_embeddings(paths),
                               images, args.recompute_features, lambda: {"weights": cnn_weights()})
    # v4: Hu invariants that are zero up to round-off are exactly zero; v3 kept their
    # residues, which the signed logarithm turned into features of about +-22. v3 took
    # the Hu moments from the normalised central moments, as Hu defines them; v2 took
    # them from the raw central moments, which grow with the region's size, and
    # neu_morph.npy came from an extractor that read the 0/255 mask as a single region:
    # none of them may be reused.
    X_morph, morph_origin = cached(os.path.join(DC_OUT, "neu_morph_v4.npy"),
                                   lambda: morphology(paths), images, args.recompute_features)
    K = len(classes)

    def record(**features):
        """What the summary stores for a part: taken once the part is computed, when the
        BLAS and OpenMP libraries it used in this process are loaded and show their pools."""
        return {**environment(), "images": images, "features": features}

    # ---- P2: clustering + CNN/morphology fusion ablation (H2) ----
    from defect_clustering.analysis.group_analysis import h2_verdict, run_ablation
    print("\n[P2] fusion ablation (CNN vs morphology vs fusion) ...")
    abl = run_ablation(cnn_features=X_cnn, seg_features=X_morph, labels_expert=y,
                       k=K, random_state=42)
    abl.to_csv(os.path.join(DC_OUT, "ablation_results.csv"), index=False)
    print(abl.to_string(index=False))
    fus = abl.set_index("feature_set").loc["fusion_block_pca"]
    verdict = h2_verdict(abl)
    cluster_metrics = {"source_version": SRC, "n_samples": len(y), "n_clusters": K,
                       "n_seeds": int(fus["n_seeds"]), "n_bootstrap": int(fus["n_bootstrap"]),
                       "cnn_only_nmi": verdict["cnn_nmi"], "fusion_nmi": verdict["fusion_nmi"],
                       "delta_nmi": verdict["delta_nmi"], "delta_ci": verdict["delta_ci"],
                       "fusion_ari": float(fus["ari"]), "H2_pass": verdict["passed"]}
    _write_json(os.path.join(DC_OUT, "cluster_metrics.json"), cluster_metrics)

    if args.only == "p2":
        with open(SUMMARY, encoding="utf-8") as fh:
            summary = json.load(fh)
        summary["P2_H2"] = cluster_metrics
        records = summary.setdefault("environment", {})
        records["P2"] = record(cnn_embedding=cnn_origin, morphology=morph_origin)
        records.setdefault("P1", None)     # a summary older than the records: P1 has none
        _write_json(SUMMARY, summary)
        sav = None
    else:
        # ---- P1: active-learning budget-vs-F1 savings (H1) ----
        from steeldefect_active_learning.active_learning.budget_curve import (
            labeling_budget_curve, budget_savings)
        print("\n[P1] active-learning budget curve ...")
        df = labeling_budget_curve(X_cnn, y, budgets=(20, 50, 100, 200, 400, 800),
                                   n_seeds=5, random_state=42)
        df.to_csv(os.path.join(AL_OUT, "al_budget_curve.csv"), index=False)
        sav = budget_savings(df, reference_strategy="typiclust", baseline="random", ref_budget=100)
        sav["source_version"] = SRC
        _write_json(os.path.join(AL_OUT, "al_budget_savings.json"), sav)
        print("  savings:", json.dumps(sav))
        curve = budget_curve_summary(df)
        summary = {"source_version": SRC, "dataset": "NEU-DET (public)", "classes": classes,
                   "P2_H2": cluster_metrics, "P1_H1": sav, "P1_curve": curve,
                   "environment": {"P2": record(cnn_embedding=cnn_origin, morphology=morph_origin),
                                   "P1": record(cnn_embedding=cnn_origin)}}
        _write_json(SUMMARY, summary)

    print("\n=== SUMMARY ===")
    lo, hi = verdict["delta_ci"]
    print(f"  P2/H2: CNN-only NMI {verdict['cnn_nmi']:.4f} -> fusion {verdict['fusion_nmi']:.4f} "
          f"(gain {verdict['delta_nmi']:+.4f}, 95% CI {lo:+.4f} to {hi:+.4f}), "
          f"H2_pass={verdict['passed']}")
    if sav is not None:
        print(f"  P1/H1: random reaches the macro-F1 of typiclust@{sav['ref_budget']} "
              f"({sav.get('target_macro_f1')}) at {sav.get('baseline_budget_to_match')} labels "
              f"-> savings x{sav.get('savings_ratio')}")
    env = environment()
    versions = ", ".join(f"{name} {v}" for name, v in env["packages"].items())
    print(f"  with Python {env['python']} ({env['platform']}, on {env['machine']}): {versions}; "
          f"cv2 {env['cv2']}")
    threads = sorted({pool["num_threads"] for pool in env["thread_pools"]})
    print(f"  CNN embedding {cnn_origin['origin']}, morphology {morph_origin['origin']}; "
          f"threads of the numerical libraries: {threads}")


if __name__ == "__main__":
    main()
