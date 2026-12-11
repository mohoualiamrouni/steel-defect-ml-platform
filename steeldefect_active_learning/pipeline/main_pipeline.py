"""
End-to-end SteelDefect Active Learning + A/B Testing pipeline.

Orchestration steps:
    1. Load configuration
    2. Discover and load images (SteelDefectDataset)
    3. Load model(s)
    4. Active Learning
        a. Compute uncertainty scores  (active_learning.uncertainty_method), at the
           fitted temperature when calibration is enabled
        b. Extract CNN embeddings
        c. Cluster embeddings for diversity  (kmeans / hdbscan)
        d. Select the candidates  (active_learning.selection_method)
        e. Export candidates CSV (for Vision Toolbox)
    5. Pipeline Active Learning (optional, Roth & Small 2008)
        a. Multi-stage β-weight adaptation over N cycles
        b. Export beta history CSV + PDF report
    6. A/B Testing (optional)
        a. Run both models on the same images (or load the demo predictions)
        b. Compute the cascade: the paired counts, then the diagnostics
        c. Run the promotion gate with the configured thresholds and print its verdict
        d. Save the report CSV, ab_metrics.json, ab_decision.json (the verdict), the
           PNGs and the PDF report, whose cover shows the same verdict

CLI usage:
    python -m steeldefect_active_learning.pipeline.main_pipeline \\
        --config config/pipeline_config.yaml

Python usage:
    from steeldefect_active_learning.pipeline.main_pipeline import run_pipeline
    from steeldefect_active_learning.config import load_config

    cfg = load_config("steeldefect_active_learning/config/pipeline_config.yaml")
    run_pipeline(cfg)
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

import pandas as pd

logger = logging.getLogger("steeldefect_active_learning")

from steeldefect_active_learning.ab_testing.ab_pipeline import run_ab_comparison
from steeldefect_active_learning.ab_testing.metrics import (
    compute_all_metrics,
    derive_summary_columns,
    plot_advanced_comparison,
    plot_advanced_comparison_v2,
    plot_comparison,
    statistic_label,
)
from steeldefect_active_learning.ab_testing.promotion import decide_promotion
from steeldefect_active_learning.ab_testing.serialization import dumps as json_dumps
from steeldefect_active_learning.ab_testing.report import generate_ab_report
from steeldefect_active_learning.active_learning.candidate_selector import (
    candidates_to_dataframe,
    select_candidates,
)
from steeldefect_active_learning.active_learning.clustering import cluster_embeddings
from steeldefect_active_learning.active_learning.feature_extractor import extract_features
from steeldefect_active_learning.active_learning.pipeline_al import PipelineActiveLearner
from steeldefect_active_learning.active_learning.uncertainty import compute_uncertainty
from steeldefect_active_learning.config import PipelineConfig, load_config
from steeldefect_active_learning.data.dataset import SteelDefectDataset
from steeldefect_active_learning.models.model_loader import load_model
from steeldefect_platform.optional_steps import OptionalSteps, exit_on_failed_steps


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

_SEP = "=" * 60

def _banner(title: str) -> None:
    print(f"\n{_SEP}")
    print(f"  {title}")
    print(_SEP)

def _row(key: str, value, width: int = 28) -> None:
    print(f"  {key:<{width}} {value}")

def _ok(msg: str)  -> None:
    print(f"  [OK]  {msg}")
    logger.info("OK: %s", msg)

def _info(msg: str) -> None:
    print(f"  [--]  {msg}")
    logger.info(msg)

def _warn(msg: str) -> None:
    print(f"  [!!]  {msg}")
    logger.warning(msg)


# ---------------------------------------------------------------------------
# Reproducibility & observability
# ---------------------------------------------------------------------------

def _set_global_seed(seed: Optional[int]) -> None:
    """Propagate one seed to numpy / torch / random / cudnn for reproducibility.

    None disables seeding (non-deterministic). Sets PYTHONHASHSEED so subprocesses
    inherit the same hash order, and toggles cudnn.deterministic when a CUDA
    device is available. Sklearn / UMAP / KMeans seeds remain explicit at call
    sites — this only sets the *global* state.
    """
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Trade some throughput for determinism on the GPU paths.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure the 'steeldefect_active_learning' logger.

    Adds a stderr console handler at the chosen level. If log_file is given,
    also adds a rotating-style file handler (append mode) so each run extends
    the audit trail. The console banner output (`print` in `_banner` / `_row`)
    is left untouched — this only adds a parallel structured log.
    """
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(lvl)
    # Avoid duplicate handlers when run_pipeline is called more than once
    # in the same process (e.g., from a notebook). A removed handler is closed: a file
    # handler left open kept the previous run's log file open.
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s :: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler()
    sh.setLevel(lvl)
    sh.setFormatter(fmt)
    # Only emit to console at WARNING+ by default — banner prints carry the rest.
    sh.setLevel(logging.WARNING if lvl > logging.DEBUG else lvl)
    logger.addHandler(sh)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setLevel(lvl)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger.propagate = False


# ---------------------------------------------------------------------------
# Pipeline Active Learning sub-routine
# ---------------------------------------------------------------------------

def _run_pipeline_al(
    cfg: PipelineConfig,
    loader: DataLoader,
    device: str,
) -> None:
    """Run one labeling cycle of the Roth & Small 2008 multi-stage pipeline active learning.

    A run is one cycle (:func:`pipeline_al.run_cycle`): the state kept in
    ``cfg.pipeline_al.state_path`` carries β, the stages' certainty and the images
    picked so far from one run to the next, and β moves only when the stage checkpoints
    have changed since the previous cycle, i.e. after the stages were retrained on the
    labels of its picks. The run used to loop over n_cycles without retraining
    anything: the certainty never changed, β never moved, every cycle picked the same
    images, and after three cycles the run reported that β had converged.

    Outputs written to cfg.output.dir:
        pipeline_al_candidates.csv (this cycle's picks)
        pipeline_al_beta_history.csv
        pipeline_al_beta_history_summary.json
        plots/pipeline_al_beta_evolution.png
        reports/pipeline_al_report.pdf
    """
    from steeldefect_active_learning.active_learning.pipeline_al import (
        checkpoint_fingerprint, run_cycle,
    )

    n_stages = len(cfg.pipeline_al.stages)
    _banner("PIPELINE ACTIVE LEARNING  (Roth & Small 2008 Algorithm 1, one cycle per run)")
    _row("Stages",          n_stages)
    _row("Budget/cycle",    cfg.pipeline_al.budget_per_cycle)
    _row("Update rate λ",   cfg.pipeline_al.update_rate)
    _row("State",           cfg.pipeline_al.state_path)

    stage_models = []
    stage_labels = []
    for i, stage_cfg in enumerate(cfg.pipeline_al.stages):
        _info(f"Loading stage {i}: {stage_cfg.arch} "
              f"({stage_cfg.num_classes} classes, task={stage_cfg.task})")
        m = load_model(
            arch=stage_cfg.arch,
            checkpoint=stage_cfg.checkpoint,
            num_classes=stage_cfg.num_classes,
            device=device,
            task=stage_cfg.task,
            dropout=stage_cfg.dropout,
        )
        stage_models.append(m)
        stage_labels.append(stage_cfg.label)

    learner = PipelineActiveLearner(
        models=stage_models,
        tasks=[s.task for s in cfg.pipeline_al.stages],
        uncertainty_methods=[s.uncertainty_method for s in cfg.pipeline_al.stages],
        update_rate=cfg.pipeline_al.update_rate,
    )
    result = run_cycle(
        learner, loader, budget=cfg.pipeline_al.budget_per_cycle,
        state_path=cfg.pipeline_al.state_path,
        fingerprints=[checkpoint_fingerprint(s.checkpoint) for s in cfg.pipeline_al.stages],
        device=device,
    )
    final_candidates = result["picks"]
    beta_str = "  ".join(f"{stage_labels[d]}={learner.beta[d]:.3f}" for d in range(n_stages))
    _info(f"Cycle {result['cycle']}: {result['reason']}")
    (_ok if result["measured"] else _warn)(
        f"beta=[{beta_str}]  ({'updated' if result['beta_updated'] else 'not updated'})")
    _info(f"Selected {len(final_candidates)} candidates, none picked in an earlier cycle.")

    print()
    print(learner.summary())

    # ── Export ────────────────────────────────────────────────────────
    reports_dir = os.path.join(cfg.output.dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    # Candidates
    cand_path = os.path.join(cfg.output.dir, "pipeline_al_candidates.csv")
    pd.DataFrame({"path": final_candidates}).to_csv(cand_path, index=False)
    _ok(f"Candidates saved: {cand_path}")

    # Full history CSV + summary JSON
    hist_path = os.path.join(cfg.output.dir, "pipeline_al_beta_history.csv")
    learner.save_history(hist_path, stage_labels=stage_labels)
    _ok(f"History CSV saved: {hist_path}")
    _ok(f"Summary JSON saved: {hist_path.replace('.csv', '_summary.json')}")

    # Beta evolution PNG
    plot_path = os.path.join(cfg.output.plots_dir, "pipeline_al_beta_evolution.png")
    learner.plot_beta_history(stage_labels=stage_labels, output_path=plot_path)
    _ok(f"Beta plot saved: {plot_path}")

    # PDF report
    pdf_path = os.path.join(reports_dir, "pipeline_al_report.pdf")
    learner.generate_report(pdf_path, stage_labels=stage_labels)
    _ok(f"PDF report saved: {pdf_path}")


# ---------------------------------------------------------------------------
# Active Learning Visualisations
# ---------------------------------------------------------------------------

def _plot_candidate_uncertainty(
    uncertainty_scores: dict,
    selected_candidates: list,
    output_path: str,
) -> None:
    """Histogram of uncertainty scores: selected (red) vs pool (blue).

    Validates that the acquisition function is selecting high-uncertainty
    samples, not random ones (Settles 2010).

    Args:
        uncertainty_scores: {path: float} mapping.
        selected_candidates: list of selected paths.
        output_path: Where to save the PNG.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import ks_2samp

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    all_paths = list(uncertainty_scores.keys())
    all_scores = np.array([uncertainty_scores[p] for p in all_paths])
    selected_set = set(selected_candidates)
    selected_mask = np.array([p in selected_set for p in all_paths])

    fig, ax = plt.subplots(figsize=(8, 5))
    n_pool = int((~selected_mask).sum())
    n_sel = int(selected_mask.sum())

    ax.hist(all_scores[~selected_mask], bins=40, alpha=0.6,
            color="steelblue", label=f"Pool (n={n_pool})", density=True)
    ax.hist(all_scores[selected_mask], bins=40, alpha=0.8,
            color="crimson", label=f"Selected (n={n_sel})", density=True)

    # KS-test: are distributions different?
    if n_sel >= 2 and n_pool >= 2:
        ks_stat, ks_p = ks_2samp(all_scores[selected_mask], all_scores[~selected_mask])
        ax.text(0.97, 0.97,
                f"KS stat = {ks_stat:.3f}\np = {ks_p:.4f}\n"
                + ("Distributions differ" if ks_p < 0.05 else "No significant difference"),
                transform=ax.transAxes, va="top", ha="right", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85, edgecolor="#607D8B"))

    ax.set_xlabel("Uncertainty score")
    ax.set_ylabel("Density")
    ax.set_title("Candidate Selection: Uncertainty Distribution (Settles 2010)\n"
                 "Selected candidates should skew toward higher uncertainty",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_selection_diversity(
    embeddings: dict,
    selected_candidates: list,
    output_path: str,
) -> None:
    """UMAP scatter of all samples coloured by selection status.

    Validates that selected candidates are diverse in feature space,
    not clustered in one region (Sener & Savarese 2018 — CoreSet).

    Args:
        embeddings: {path: np.ndarray} mapping (CNN features).
        selected_candidates: list of selected paths.
        output_path: Where to save the PNG.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        import umap
    except ImportError:
        return  # skip silently if umap-learn not installed

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    all_paths = list(embeddings.keys())
    all_emb = np.array([embeddings[p] for p in all_paths])
    selected_set = set(selected_candidates)
    selected_mask = np.array([p in selected_set for p in all_paths])

    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    emb_2d = reducer.fit_transform(all_emb)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Pool points (grey, small)
    ax.scatter(emb_2d[~selected_mask, 0], emb_2d[~selected_mask, 1],
               s=8, alpha=0.3, color="#B0BEC5", label=f"Pool (n={int((~selected_mask).sum())})")
    # Selected points (red, larger)
    ax.scatter(emb_2d[selected_mask, 0], emb_2d[selected_mask, 1],
               s=30, alpha=0.8, color="crimson", edgecolors="white", linewidths=0.5,
               label=f"Selected (n={int(selected_mask.sum())})", zorder=5)

    ax.set_xlabel("UMAP dim 1")
    ax.set_ylabel("UMAP dim 2")
    ax.set_title("Selection Diversity in Feature Space (Sener & Savarese 2018)\n"
                 "Red = selected candidates  ·  Diverse spread = good selection",
                 fontsize=10)
    ax.legend(fontsize=9, markerscale=1.5)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Anomaly scoring helpers (section 3f)
# ---------------------------------------------------------------------------

def _image_class(path: str) -> str:
    """The class of an image: the name of its folder (``<root>/<class>/<file>``)."""
    return Path(path).parent.name


def _read_rgb(paths):
    """Open each image in RGB; return ``(images, unreadable paths)``. An image that cannot
    be read (an OSError: a missing file, or bytes Pillow does not recognise) is listed."""
    from PIL import Image

    images, unreadable = [], []
    for p in paths:
        try:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        except OSError:
            unreadable.append(p)
    return images, unreadable


def _anomaly_scores(detector, paths) -> np.ndarray:
    """The detector's score of each image, NaN for an image that cannot be read. The
    readable images are scored in one call, and an error of the detector raises."""
    images, unreadable = _read_rgb(paths)
    scores = np.full(len(paths), np.nan)
    missing = set(unreadable)
    readable = [i for i, p in enumerate(paths) if p not in missing]
    if images:
        scores[readable] = np.asarray(detector.score(images), dtype=float)
    return scores


def _anomaly_flags(scores: np.ndarray, threshold: float):
    """Whether each score is above the threshold, as a nullable boolean array: missing
    (NA) where there is no score."""
    scores = np.asarray(scores, dtype=float)
    return pd.array([None if np.isnan(s) else bool(s > threshold) for s in scores],
                    dtype="boolean")


# ---------------------------------------------------------------------------
# The steps of the active-learning block
# ---------------------------------------------------------------------------

def _fit_temperature(cfg: PipelineConfig, model, device: str):
    """Fit the temperature of ``model`` on the labeled validation set and return the scaler.

    ``calibration.val_labels_csv`` lists the validation images ('path') and their class
    ids ('label'). Writes the temperature to ``calibration.temperature_path`` and the
    reliability diagram, with ``calibration.n_bins`` bins, to the plots directory.

    The loop used to read ``batch["image"]`` from a loader that yields (tensor, path)
    pairs, so an enabled calibration stopped the run with a TypeError; and a missing CSV
    was a warning, after which the run scored at temperature 1. It raises
    FileNotFoundError now.
    """
    from steeldefect_active_learning.active_learning.calibration import TemperatureScaler

    _banner("CALIBRATION  (Temperature Scaling — Guo et al. 2017)")
    csv_path = cfg.calibration.val_labels_csv
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"calibration.val_labels_csv not found: '{csv_path}' (a CSV with the columns "
            "'path' and 'label')"
        )
    val_df = pd.read_csv(csv_path)
    _row("Val set size",     len(val_df))
    _row("Temperature path", cfg.calibration.temperature_path)

    _info("Running model on validation set to get logits ...")
    val_dataset = SteelDefectDataset(
        source=val_df["path"].tolist(),
        image_size=tuple(cfg.data.image_size),
        extensions=cfg.data.extensions,
    )
    val_loader = DataLoader(val_dataset, batch_size=cfg.data.batch_size,
                            num_workers=cfg.data.num_workers, shuffle=False)
    model.eval()
    logits = []
    with torch.no_grad():
        for tensors, _paths in val_loader:
            logits.append(model(tensors.to(device)).cpu().numpy())
    logits = np.concatenate(logits, axis=0)
    labels = val_df["label"].to_numpy(dtype=np.int64)

    scaler = TemperatureScaler()
    scaler.calibrate(logits, labels)
    scaler.save(cfg.calibration.temperature_path)
    probs = scaler.scale(logits)
    accuracy = float((probs.argmax(axis=1) == labels).mean())
    _ok(f"Temperature T* = {scaler.temperature_:.4f}, accuracy = {accuracy:.4f}")
    _ok(f"Saved to: {cfg.calibration.temperature_path}")

    diagram = os.path.join(cfg.output.plots_dir, "calibration_reliability.png")
    scaler.reliability_diagram(
        probs, labels, output_path=diagram, n_bins=cfg.calibration.n_bins,
        title=f"Model A Reliability Diagram (T={scaler.temperature_:.3f})",
    )
    _ok(f"Reliability diagram: {diagram}")
    return scaler


def _uncertainty_scores(cfg: PipelineConfig, model, loader: DataLoader, device: str,
                        temperature: float = 1.0) -> Dict[str, float]:
    """The configured uncertainty score of every image of the loader.

    ``cam_contradiction`` has its own function; the other methods are those of
    :func:`compute_uncertainty`, with ``active_learning.mc_passes`` passes for the
    MC-dropout ones. The configuration loader has refused any other name.
    """
    method = cfg.active_learning.uncertainty_method
    if method == "cam_contradiction":
        from steeldefect_active_learning.active_learning.cam_acquisition import (
            compute_cam_contradiction_scores,
        )
        return compute_cam_contradiction_scores(model, loader, device=device)
    return compute_uncertainty(
        model=model,
        dataloader=loader,
        method=method,
        device=device,
        task=cfg.model_a.task,
        normalize=True,
        n_mc_passes=cfg.active_learning.mc_passes,
        temperature=temperature,
    )


# Kirsch et al. (2019) select batches of 5 to 40 images with BatchBALD.
_BATCHBALD_USUAL_BATCH = 40


def _select_candidates(cfg: PipelineConfig, model, loader: DataLoader, device: str,
                       uncertainty_scores: Dict[str, float], cluster_ids: Dict[str, int],
                       embeddings: Dict[str, np.ndarray]) -> list:
    """Select ``active_learning.labeling_budget`` images with the configured method.

    Each method gets the input it works on: the uncertainty scores and the clusters
    (stratified), the scores alone (powerbald), the CNN embeddings (coreset, sensitivity,
    typiclust, similar_submodular), the BADGE gradient embeddings (badge) or the class
    probabilities under MC-dropout passes that share their masks (batchbald). The seed is
    ``runtime.seed``, or a fresh one when it is null.
    """
    al = cfg.active_learning
    method = al.selection_method
    seed = cfg.runtime.seed
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
        _info(f"runtime.seed is null: selection seed {seed}")

    inputs: Dict[str, Any] = {}
    if method in ("coreset", "sensitivity", "typiclust", "similar_submodular"):
        inputs["embeddings_dict"] = embeddings
    elif method == "badge":
        from steeldefect_active_learning.active_learning.uncertainty import (
            compute_badge_embeddings,
        )
        _info("Computing BADGE gradient embeddings ...")
        inputs["embeddings_dict"] = compute_badge_embeddings(model, loader, device=device)
    elif method == "batchbald":
        from steeldefect_active_learning.active_learning.uncertainty_batch import (
            mc_probabilities,
        )
        if al.labeling_budget > _BATCHBALD_USUAL_BATCH:
            _warn(f"BatchBALD with a budget of {al.labeling_budget}: under {al.mc_passes} "
                  f"MC passes its score cannot exceed log({al.mc_passes}) = "
                  f"{np.log(al.mc_passes):.2f} nats, so once the first picks reach it the "
                  "next ones rest on Monte Carlo noise. Kirsch et al. use batches of 5 to "
                  f"{_BATCHBALD_USUAL_BATCH}; powerbald suits larger ones.")
        _info(f"Running {al.mc_passes} MC-dropout passes with consistent masks ...")
        probs, paths = mc_probabilities(model, loader, al.mc_passes, device,
                                        consistent=True, seed=seed)
        inputs["mc_probs"] = dict(zip(paths, probs))

    return select_candidates(
        uncertainty_scores=uncertainty_scores,
        cluster_assignments=cluster_ids,
        labeling_budget=al.labeling_budget,
        method=method,
        random_state=seed,
        **inputs,
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    """Execute the full pipeline according to config.

    Args:
        cfg: Populated PipelineConfig dataclass (from load_config).

    Returns:
        ``{"failed_steps": [...]}``: the optional steps (the two selection figures) that
        failed, also written to ``failed_steps.json`` in the output directory; the
        command line exits with status 1 when there are any.
    """
    run_start = datetime.now()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = OptionalSteps("[pipeline]")

    # Reproducibility + structured logging — must run before any RNG is used.
    _setup_logging(level=cfg.runtime.log_level, log_file=cfg.runtime.log_file)
    _set_global_seed(cfg.runtime.seed)

    _banner(f"STEELDEFECT ACTIVE LEARNING PIPELINE  [{run_start.strftime('%Y-%m-%d %H:%M')}]")
    _row("Device",     device)
    _row("Output dir", cfg.output.dir)
    _row("Seed",       cfg.runtime.seed if cfg.runtime.seed is not None else "—")
    if cfg.runtime.log_file:
        _row("Log file",  cfg.runtime.log_file)
    logger.info(
        "pipeline.start device=%s seed=%s output=%s",
        device, cfg.runtime.seed, cfg.output.dir,
    )

    # Clear all outputs from previous runs so no stale files survive
    _info("Clearing previous outputs...")
    out      = Path(cfg.output.dir)
    plots    = Path(cfg.output.plots_dir)
    reports  = out / "reports"
    for subdir in (plots, reports):
        if subdir.exists():
            shutil.rmtree(subdir)
    for pattern in ("*.csv", "*.json"):
        for f in out.glob(pattern):
            f.unlink()
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    if not os.path.isdir(cfg.data.image_dir):
        raise FileNotFoundError(
            f"Image directory not found: '{cfg.data.image_dir}'\n"
            "  To create sample images there, run from the repository root:\n"
            "  python -m steeldefect_active_learning.data.generate_sample_data "
            f"--output_dir {cfg.data.image_dir}"
        )

    # ── 1. Data ──────────────────────────────────────────────────────
    _banner("DATA")
    dataset = SteelDefectDataset(
        source=cfg.data.image_dir,
        image_size=tuple(cfg.data.image_size),
        extensions=cfg.data.extensions,
    )
    _row("Images found", len(dataset))
    _row("Image dir",    cfg.data.image_dir)

    loader = DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        shuffle=False,
        pin_memory=device == "cuda",
    )

    # ── 2. Models ─────────────────────────────────────────────────────
    _banner("MODELS")
    _row("Model A arch",  cfg.model_a.arch)
    _row("Model A task",  cfg.model_a.task)
    _row("Model A classes", cfg.model_a.num_classes)

    model_a = load_model(
        arch=cfg.model_a.arch,
        checkpoint=cfg.model_a.checkpoint,
        num_classes=cfg.model_a.num_classes,
        device=device,
        task=cfg.model_a.task,
        dropout=cfg.model_a.dropout,
    )

    # ── 2b. Calibration (optional, Guo et al. 2017) ──────────────────
    _temperature = 1.0
    if cfg.calibration.enabled:
        _temperature = float(_fit_temperature(cfg, model_a, device).temperature_)

    # ── 3. Active Learning ───────────────────────────────────────────
    _banner("ACTIVE LEARNING")
    _row("Uncertainty method", cfg.active_learning.uncertainty_method)
    _row("Selection method",   cfg.active_learning.selection_method)
    _row("Feature layer",      cfg.active_learning.feature_layer)
    _row("Clustering method",  cfg.active_learning.clustering_method)
    _row("n_clusters",         cfg.active_learning.n_clusters)
    _row("Labeling budget",    cfg.active_learning.labeling_budget)

    # 3a. Uncertainty, at the fitted temperature when calibration is enabled
    # (Guo 2017, Minderer 2021)
    if cfg.calibration.enabled:
        _info(f"Using calibrated temperature T={_temperature:.4f} for uncertainty scoring")
    _info(f"Computing uncertainty [{cfg.active_learning.uncertainty_method}] ...")
    uncertainty_scores = _uncertainty_scores(cfg, model_a, loader, device, _temperature)
    scores_arr = list(uncertainty_scores.values())
    _ok(f"Uncertainty: n={len(scores_arr)}  "
        f"mean={sum(scores_arr)/len(scores_arr):.4f}  "
        f"max={max(scores_arr):.4f}")

    # Optional: compare a second uncertainty method for diagnostics. BALD is compared with
    # the entropy only on a model with dropout: without it BALD is 0 for every image, and
    # the rank correlation printed here was that of the entropy with rounding noise.
    alt_method = {"entropy": "bald" if cfg.model_a.dropout > 0 else None,
                  "bald": "entropy", "margin": "entropy"}.get(
        cfg.active_learning.uncertainty_method, None
    )
    if alt_method:
        _info(f"Computing comparison uncertainty [{alt_method}] ...")
        alt_scores = compute_uncertainty(
            model=model_a, dataloader=loader,
            method=alt_method, device=device,
            task=cfg.model_a.task, normalize=True,
            n_mc_passes=cfg.active_learning.mc_passes, temperature=_temperature,
        )
        alt_arr = list(alt_scores.values())
        _info(f"  [{alt_method}] mean={sum(alt_arr)/len(alt_arr):.4f}  "
              f"max={max(alt_arr):.4f}")
        # Rank correlation between methods
        from scipy.stats import spearmanr
        paths = list(uncertainty_scores.keys())
        r1 = [uncertainty_scores[p] for p in paths]
        r2 = [alt_scores[p]         for p in paths]
        rho, _ = spearmanr(r1, r2)
        _info(f"  Spearman r ({cfg.active_learning.uncertainty_method} vs {alt_method}): {rho:.4f}")

    # 3b. Feature embeddings
    _info(f"Extracting features (layer='{cfg.active_learning.feature_layer}') ...")
    embeddings = extract_features(
        model=model_a,
        dataloader=loader,
        layer_name=cfg.active_learning.feature_layer,
        device=device,
    )
    _ok(f"Embeddings: {len(embeddings)} images")

    # 3c. Clustering
    _info(f"Clustering [{cfg.active_learning.clustering_method}, "
          f"k={cfg.active_learning.n_clusters}] ...")
    cluster_ids = cluster_embeddings(
        embeddings=embeddings,
        n_clusters=cfg.active_learning.n_clusters,
        method=cfg.active_learning.clustering_method,
    )
    from collections import Counter
    cluster_sizes = Counter(cluster_ids.values())
    _ok(f"Clusters: {len(cluster_sizes)} groups  "
        f"sizes={sorted(cluster_sizes.values(), reverse=True)}")

    # 3d. Candidate selection, with active_learning.selection_method. The run used to
    # select with 'stratified' whatever the configuration, and to print a recommendation
    # computed for an empty labeled set, 'typiclust' at every run.
    selection_method = cfg.active_learning.selection_method
    _info(f"Selecting {cfg.active_learning.labeling_budget} candidates [{selection_method}] ...")
    candidates = _select_candidates(cfg, model_a, loader, device, uncertainty_scores,
                                    cluster_ids, embeddings)
    _ok(f"Selected {len(candidates)} candidates  (method={selection_method})")

    # 3e. Candidate uncertainty histogram (Settles 2010 validation). The two figures are
    # optional steps: one that fails is recorded and fails the command line at the end,
    # where it used to leave a traceback in a run that ended with status 0.
    with steps.run("Candidate uncertainty plot"):
        _plot_candidate_uncertainty(
            uncertainty_scores=uncertainty_scores,
            selected_candidates=candidates,
            output_path=os.path.join(cfg.output.plots_dir, "candidate_uncertainty.png"),
        )
        _ok(f"Candidate uncertainty plot: {cfg.output.plots_dir}/candidate_uncertainty.png")

    # 3f. Selection diversity scatter (Sener & Savarese 2018 CoreSet validation)
    with steps.run("Selection diversity plot"):
        _plot_selection_diversity(
            embeddings=embeddings,
            selected_candidates=candidates,
            output_path=os.path.join(cfg.output.plots_dir, "selection_diversity.png"),
        )
        _ok(f"Selection diversity plot: {cfg.output.plots_dir}/selection_diversity.png")

    # 3g. Export candidates
    candidates_df = candidates_to_dataframe(candidates, uncertainty_scores, cluster_ids,
                                            selection_method=selection_method)
    out_path = os.path.join(cfg.output.dir, cfg.output.candidates_file)
    candidates_df.to_csv(out_path, index=False)
    _ok(f"Candidates CSV: {out_path}")

    # ── 3f. Anomaly detection (optional, PatchCore — Roth et al. 2022) ──
    if cfg.anomaly.enabled:
        _banner("ANOMALY DETECTION  (PatchCore — Roth et al. 2022)")
        _row("Normal class",    cfg.anomaly.normal_class)
        _row("Coreset ratio",   cfg.anomaly.coreset_ratio)
        _row("FPR threshold",   cfg.anomaly.fpr)
        _row("Model path",      cfg.anomaly.model_path)
        if cfg.anomaly.detector != "patchcore" or cfg.anomaly.per_class_fpr:
            _warn(f"anomaly.detector={cfg.anomaly.detector!r}, per_class_fpr="
                  f"{cfg.anomaly.per_class_fpr}: this pipeline implements PatchCore "
                  "with a global threshold only, so that is what runs.")
        try:
            from steeldefect_active_learning.active_learning.anomaly import PatchCoreDetector

            # The normal-class images, by their folder (<root>/<class>/<file>, the layout
            # of data/generate_sample_data.py). The loop read a "metadata" attribute that
            # the dataset's (tensor, path) items do not have, so it never found one.
            normal_paths = [p for p in dataset.paths
                            if _image_class(p) == str(cfg.anomaly.normal_class)]
            _normal_images, unread = _read_rgb(normal_paths)
            if unread:
                _warn(f"{len(unread)} of {len(normal_paths)} normal images could not be "
                      f"read and are left out of the fit (first: {unread[0]})")

            if len(_normal_images) == 0:
                _warn(f"No readable image in a folder named '{cfg.anomaly.normal_class}' — "
                      "trying to load saved PatchCore model.")
                if os.path.exists(cfg.anomaly.model_path):
                    detector = PatchCoreDetector.load(cfg.anomaly.model_path)
                else:
                    _warn("  No saved model either. Skipping anomaly detection.")
                    detector = None
            else:
                _info(f"Fitting PatchCore on {len(_normal_images)} normal images ...")
                detector = PatchCoreDetector(
                    backbone=cfg.anomaly.backbone,
                    device=cfg.anomaly.device,
                    coreset_ratio=cfg.anomaly.coreset_ratio,
                )
                detector.fit(_normal_images)
                detector.save(cfg.anomaly.model_path)
                _ok(f"PatchCore fitted + saved: {cfg.anomaly.model_path}")

            if detector is not None:
                threshold = detector.threshold(fpr=cfg.anomaly.fpr)
                _info(f"Anomaly threshold (FPR={cfg.anomaly.fpr:.2f}): {threshold:.4f}")

                # Score all unlabeled images. One that cannot be read gets no score (NaN)
                # and no flag; a scoring error raises. Both used to give a score of 0.0,
                # below any threshold, so a broken detector reported no anomaly.
                _anom_paths = list(uncertainty_scores.keys())
                anom_scores = _anomaly_scores(detector, _anom_paths)
                anom_flags = _anomaly_flags(anom_scores, threshold)
                n_unscored = int(np.isnan(anom_scores).sum())
                n_anomalies = int(anom_flags.sum())
                _ok(f"Anomaly scoring complete: {n_anomalies}/{len(_anom_paths) - n_unscored} "
                    f"scored images above threshold ({cfg.anomaly.fpr:.0%} FPR)")
                if n_unscored:
                    _warn(f"{n_unscored} of {len(_anom_paths)} images could not be read: "
                          "no anomaly score")

                # Annotate candidates CSV
                by_path = pd.Series(anom_scores, index=_anom_paths)
                candidates_df["anomaly_score"] = candidates_df["path"].map(by_path)
                candidates_df["is_anomaly"] = _anomaly_flags(
                    candidates_df["anomaly_score"].to_numpy(dtype=float), threshold)
                candidates_df.to_csv(out_path, index=False)
                _ok(f"Candidates CSV updated with anomaly scores: {out_path}")

                # Save full anomaly scores CSV
                anom_csv = os.path.join(cfg.output.dir, "anomaly_scores.csv")
                pd.DataFrame({
                    "path": _anom_paths,
                    "anomaly_score": anom_scores,
                    "is_anomaly": anom_flags,
                }).to_csv(anom_csv, index=False)
                _ok(f"Full anomaly scores: {anom_csv}")

        except ImportError as e:
            _warn(f"Anomaly detection requires torch + torchvision: {e}")

    # ── 4. Pipeline Active Learning (Roth & Small 2008) ──────────────
    if cfg.pipeline_al.enabled and len(cfg.pipeline_al.stages) > 0:
        _run_pipeline_al(cfg, loader, device)

    # ── 5. A/B Testing ───────────────────────────────────────────────
    if cfg.ab_testing.enabled:
        _run_ab_testing(cfg, model_a, loader, device)

    # ── Done ─────────────────────────────────────────────────────────
    steps.write(cfg.output.dir)
    if steps.failed:
        _warn(f"{len(steps.failed)} optional step(s) failed: see "
              f"{os.path.join(cfg.output.dir, 'failed_steps.json')}")
    elapsed = (datetime.now() - run_start).total_seconds()
    _banner(f"DONE  (elapsed: {elapsed:.1f}s)")
    return {"failed_steps": list(steps.failed)}


# ---------------------------------------------------------------------------
# A/B testing (section 5)
# ---------------------------------------------------------------------------

def _run_ab_testing(cfg: PipelineConfig, model_a, loader, device: str) -> Dict[str, Any]:
    """Compare A and B on the same images, and run the promotion gate.

    The decision is the gate's (``ab_testing.promotion.decide_promotion``, with the
    thresholds of ``ab_testing.promotion`` in the config); every other number printed
    here is a diagnostic. Writes the comparison CSV, ``ab_metrics.json`` (the cascade),
    ``ab_decision.json`` (the gate's verdict), the figures, and the PDF report, whose
    cover shows the same verdict. Both JSON files are strict JSON.

    ``ab_metrics.json`` keeps the diagnostic blocks as compute_all_metrics returns them.
    None names a decision of its own (the Bayesian blocks say whether a posterior reaches
    a threshold, the entropy and margin blocks which model is the more certain, the
    sequential block whether its test rejects H0): the decision is the one in
    ``ab_decision.json``.

    The gate needs labels. The demo predictions carry them; with model checkpoints,
    ``run_ab_comparison`` reads the images without their labels and returns no ``label``
    column, so the gate fails closed (keep_A, invalid_input) until labels are joined.

    Returns:
        {"metrics": the cascade, "verdict": the gate's verdict, "paths": the files}.
    """
    _banner("A/B TESTING  (paired evaluation)")
    _row("Model B arch",  cfg.model_b.arch)
    _row("Model B task",  cfg.model_b.task)
    _row("iou_threshold", cfg.ab_testing.iou_threshold)

    # ── Demo-data shortcut ────────────────────────────────────────────
    # When both checkpoints are null (no trained weights), random-weight inference
    # produces degenerate results: each model develops a systematic bias toward a
    # single class. Load pre-generated predictions from demo_predictions_path instead.
    both_null = cfg.model_a.checkpoint is None and cfg.model_b.checkpoint is None
    demo_path = cfg.ab_testing.demo_predictions_path
    if both_null and demo_path and os.path.exists(demo_path):
        _info(f"No checkpoints configured - loading demo predictions: {demo_path}")
        ab_df = pd.read_csv(demo_path)
        _ok(f"Demo data: {len(ab_df)} rows  classes={ab_df['pred_a'].nunique()}")
    else:
        model_b = load_model(
            arch=cfg.model_b.arch,
            checkpoint=cfg.model_b.checkpoint,
            num_classes=cfg.model_b.num_classes,
            device=device,
            task=cfg.model_b.task,
            dropout=cfg.model_b.dropout,
        )
        _info("Running A/B comparison ...")
        ab_df = run_ab_comparison(
            model_a=model_a,
            model_b=model_b,
            dataloader=loader,
            task=cfg.model_a.task,
            device=device,
            iou_threshold=cfg.ab_testing.iou_threshold,
            confidence_threshold=cfg.ab_testing.confidence_threshold,
            store_probs=True,
        )

    # ── The cascade, then the gate ────────────────────────────────────
    all_metrics = compute_all_metrics(
        ab_df,
        task=cfg.model_a.task,
        alpha=cfg.ab_testing.alpha,
        correction=cfg.ab_testing.multiple_testing_correction,
        srm_threshold=cfg.ab_testing.srm_threshold,
        expected_ratio=cfg.ab_testing.expected_arm_ratio,
        cuped_covariate=cfg.ab_testing.cuped_covariate,
        bootstrap_n=cfg.ab_testing.bootstrap_n,
        bayesian=True,  # always run; cheap given existing data
        bayesian_decision_threshold=cfg.ab_testing.bayesian_decision_threshold,
        sequential=cfg.ab_testing.sequential,
    )
    verdict = decide_promotion(all_metrics, **cfg.ab_testing.gate_kwargs())
    _print_verdict(verdict)
    _print_diagnostics(all_metrics)

    # ── Export ───────────────────────────────────────────────────────
    # The CSV and the figures read the derived columns, as the cascade does; the report
    # derives them itself from ab_df, and lists on its cover the columns it replaced.
    frame, _ = derive_summary_columns(ab_df)
    reports_dir = os.path.join(cfg.output.dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    paths = {
        "csv": os.path.join(cfg.output.dir, cfg.output.ab_report_file),
        "metrics": os.path.join(cfg.output.dir, "ab_metrics.json"),
        "decision": os.path.join(cfg.output.dir, "ab_decision.json"),
        "report": os.path.join(reports_dir, "ab_report.pdf"),
    }
    frame.to_csv(paths["csv"], index=False)
    _ok(f"A/B report CSV: {paths['csv']}")
    _dump_metrics_json(all_metrics, paths["metrics"])
    _ok(f"Metrics JSON:   {paths['metrics']}")
    _dump_metrics_json(verdict, paths["decision"])
    _ok(f"Decision JSON:  {paths['decision']}")

    plot_comparison(df=frame, output_dir=cfg.output.plots_dir, task=cfg.model_a.task)
    _ok(f"Standard plots: {cfg.output.plots_dir}/ab_*.png")
    plot_advanced_comparison(
        df=frame,
        output_dir=cfg.output.plots_dir,
        model_a_name=cfg.model_a.arch,
        model_b_name=cfg.model_b.arch,
    )
    _ok(f"Advanced plots: {cfg.output.plots_dir}/ab_entropy_*.png etc.")
    plot_advanced_comparison_v2(
        df=frame,
        output_dir=cfg.output.plots_dir,
        prefix="ab",
        model_a_name=cfg.model_a.arch,
        model_b_name=cfg.model_b.arch,
    )
    _ok(f"Deep-dive plots: {cfg.output.plots_dir}/ab_kde_*.png etc.")
    generate_ab_report(
        df=ab_df,                 # the report derives the columns itself, and lists the issues
        output_path=paths["report"],
        model_a_name=cfg.model_a.arch,
        model_b_name=cfg.model_b.arch,
        task=cfg.model_a.task,
        alpha=cfg.ab_testing.alpha,
        verdict=verdict,
        counts=all_metrics["paired_counts"],
    )
    _ok(f"PDF report:     {paths['report']}")
    return {"metrics": all_metrics, "verdict": verdict, "paths": paths}


def _print_verdict(verdict: Dict[str, Any]) -> None:
    """The gate's decision, then every criterion with the comparison it made."""
    print()
    _row("Promotion decision", f"{verdict['decision']}  ({verdict['conclusion']})")
    for reason in verdict["reasons"]:
        _row(f"  {'PASS' if reason['passed'] else 'FAIL'} {reason['criterion']}",
             reason["detail"])
    for warning in verdict["warnings"]:
        _warn(f"gate: {warning}")


def _print_diagnostics(metrics: Dict[str, Any]) -> None:
    """The diagnostic blocks that were computed; none of them decides promotion."""
    print()
    _info("Diagnostics (they do not decide promotion):")
    srm = metrics.get("srm")
    if srm is not None:
        if not srm.get("applicable", True):
            _row("SRM check", f"not applicable ({srm.get('reason')})")
        else:
            _row("SRM check",
                 f"observed_ratio_a={srm['observed_ratio_a']:.3f} "
                 f"(expected {srm['expected_ratio']:.3f})  p={srm['p_value']:.3g}"
                 + ("  mismatch detected" if srm.get("srm_detected") else ""))
    if "disagreement" in metrics:
        _row("Disagreement rate", f"{metrics['disagreement']['rate']:.1%}")
    stat = metrics.get("statistical")
    if stat is not None:
        _row("Confidence B - A", f"{stat['mean_diff']:+.4f}  ({stat['ci_level']:.0%} CI "
                                 f"{stat['ci_low']:+.4f}, {stat['ci_high']:+.4f})")
        _row("Paired t-test", f"{statistic_label(stat)}  df={stat['df']}  "
                              f"p={stat['p_value']:.4g}")
        _row("Wilcoxon signed-rank", f"p={stat['wilcoxon_p']:.4g}")
        _row("Effect size d_z / d_av",
             f"{stat['d_z']:.4f} / {stat['d_av']:.4f}  ({stat['effect_magnitude']})")
    pwr = metrics.get("power")
    if pwr is not None:
        _row("Detectable shift", f"{pwr['detectable_shift']:.4f}  "
                                 f"(paired t-test, {pwr['power']:.0%} power)")
    delta = metrics.get("delta")
    if delta is not None:
        _row("Conf delta mean/p90", f"{delta['mean']:.4f} / {delta['p90']:.4f}")
    if "mcnemar" in metrics:
        mc = metrics["mcnemar"]
        _row("McNemar (two-sided)",
             f"b={mc['b']} c={mc['c']}  stat={mc['statistic']:.3f}  "
             f"p={mc['p_value']:.4f}  [{mc['test_used']}]")
    if "per_class_mcnemar" in metrics:
        pcm = metrics["per_class_mcnemar"]
        n_sig = sum(1 for r in pcm["rows"] if r["reject"])
        _row(f"Per-class McNemar ({pcm['method']})",
             f"{n_sig}/{len(pcm['rows'])} classes reject H0  alpha={pcm['alpha']}")
    if "entropy" in metrics:
        ent = metrics["entropy"]
        _row("Entropy A vs B",
             f"H_A={ent.get('mean_entropy_a', 0):.4f}  "
             f"H_B={ent.get('mean_entropy_b', 0):.4f}")
    if "segmentation" in metrics:
        seg = metrics["segmentation"]
        _row("Mean IoU",    f"{seg.get('mean_iou', 0):.4f}")
        _row("Mean Dice",   f"{seg.get('mean_dice', 0):.4f}")
        _row("Boundary IoU", f"{seg.get('mean_boundary_iou', 0):.4f}")
    for error in metrics.get("diagnostic_errors", []):
        _warn(f"diagnostic '{error['block']}': {error['error']}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dump_metrics_json(metrics: dict, path: str) -> None:
    """Write a dict as strict JSON: numpy types converted, NaN and infinities as null."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(json_dumps(metrics, indent=2))


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="SteelDefect Active Learning + A/B Testing Pipeline")
    p.add_argument("--config", default="steeldefect_active_learning/config/pipeline_config.yaml",
                   help="Path to pipeline_config.yaml")
    return p.parse_args(argv)


def main(argv=None) -> None:
    """The command line. It writes its figures to files and shows none, so it draws with
    Agg: no window, no display. ``run_pipeline`` leaves the backend to its caller."""
    import matplotlib
    matplotlib.use("Agg")
    args = _parse_args(argv)
    exit_on_failed_steps(run_pipeline(load_config(args.config)), prefix="[pipeline]")


if __name__ == "__main__":
    main()
