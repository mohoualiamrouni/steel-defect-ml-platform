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
  outputs_neu_p1p2_summary.json  (tracked; includes the per-budget AL curve as P1_curve)

``--only p2`` recomputes P2 and keeps P1 as the summary holds it. Paths are relative to
this file, so the script runs from any folder.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SRC = "neu-det-v1"
NEU_ROOT = os.path.join(HERE, "steeldefect_ssl", "data", "neu_det", "raw")
DC_OUT = os.path.join(HERE, "defect_clustering", "outputs_neu")
AL_OUT = os.path.join(HERE, "steeldefect_active_learning", "outputs_neu")
SUMMARY = os.path.join(HERE, "outputs_neu_p1p2_summary.json")


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:  # LF, as the file is tracked
        json.dump(obj, fh, indent=2)


def list_data(root=NEU_ROOT):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    paths, y = [], []
    for i, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith((".jpg", ".png", ".bmp", ".jpeg")):
                paths.append(os.path.join(root, c, f)); y.append(i)
    return classes, paths, np.array(y, dtype=int)


def cnn_embeddings(paths, cache=os.path.join(DC_OUT, "neu_cnn.npy")):
    if os.path.exists(cache):
        return np.load(cache)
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
    np.save(cache, X); print(f"\n  CNN embeddings {X.shape} -> {cache}")
    return X


def morphology(paths, cache=os.path.join(DC_OUT, "neu_morph_v3.npy")):
    # v3: Hu moments from the normalised central moments, as Hu defines them. v2 took
    # them from the raw central moments, which grow with the region's size, and
    # neu_morph.npy came from an extractor that read the 0/255 mask as a single region:
    # neither may be reused.
    if os.path.exists(cache):
        return np.load(cache)
    import cv2
    from defect_clustering.features.segmentation_features import extract_batch
    masks, intens = [], []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        _, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if m.mean() > 127:           # ensure defect is foreground (minority)
            m = 255 - m
        masks.append(m); intens.append(img)
    X = np.nan_to_num(extract_batch(masks, intensity_images=intens,
                                    aggregation="mean_max", n_jobs=-1)).astype("float32")
    np.save(cache, X); print(f"  morphology {X.shape} -> {cache}")
    return X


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
    args = parser.parse_args(argv)
    os.makedirs(DC_OUT, exist_ok=True); os.makedirs(AL_OUT, exist_ok=True)

    classes, paths, y = list_data(args.neu_root)
    print(f"NEU-DET: {len(paths)} images, {len(classes)} classes {classes}")
    X_cnn = cnn_embeddings(paths)
    X_morph = morphology(paths)
    K = len(classes)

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
                   "P2_H2": cluster_metrics, "P1_H1": sav, "P1_curve": curve}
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


if __name__ == "__main__":
    main()
