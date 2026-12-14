"""
Datamining & Cutting Plan -- Pipeline
======================================

Orchestrates the full datamining workflow:
    1. Generate synthetic coil data (unless data generated with the same
       parameters exists)
    2. Load defects DataFrame
    3. Hold out test coils; on the training coils, select features (Boruta),
       tune (Optuna) and train the XGBoost severity model, then score it and its
       conformal intervals on the test coils; predict each defect's severity
       with a model that never saw its coil; SHAP
    4. For each coil:
        a. Build 2D quality heatmap from predicted severities
        b. Detect change points along length and width
        c. Run 2D guillotine cutting optimisation
        d. Collect results
    5. Generate PDF report for a sample coil
    6. Save all artefacts

Usage::

    python -m datamining.pipeline.run_pipeline
    python -m datamining.pipeline.run_pipeline --n-coils 100 --penalty 2.0
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import joblib
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from datamining.config import DataminingConfig


def summarize_h3(results_df: pd.DataFrame, n_boot: int = 2000,
                 random_state: int = 42) -> dict:
    """Test hypothesis H3 from the per-coil cutting results (area-weighted).

    H3a: mean grade-A area fraction ≥ 0.25.  H3b: mean scrap area fraction ≤ 0.05.
    Returns the means, 95% bootstrap CIs (resampling coils), per-coil
    satisfaction counts, and pass/fail — so the report tests H3 instead of
    asserting it. The CI bounds are the (B + 1) p-th of the B resampled means
    (Davison & Hinkley 1997, ch. 5); with np.percentile's default and the 100
    resamples it used, each tail held 3.4% instead of 2.5%.
    """
    a = results_df.get("area_frac_A")
    s = results_df.get("area_frac_scrap")
    if a is None or s is None:
        return {"available": False}
    a = a.to_numpy(dtype=float)
    s = s.to_numpy(dtype=float)
    rng = np.random.default_rng(random_state)
    n = len(a)

    def _ci(x):
        if n < 2:
            return [float(x.mean()), float(x.mean())]
        boot = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        return [float(v) for v in np.quantile(boot, [0.025, 0.975], method="weibull")]

    mean_a, mean_s = float(a.mean()), float(s.mean())
    return {
        "available": True,
        "grade_A_frac_mean": round(mean_a, 4),
        "grade_A_frac_ci95": [round(v, 4) for v in _ci(a)],
        "scrap_frac_mean": round(mean_s, 4),
        "scrap_frac_ci95": [round(v, 4) for v in _ci(s)],
        "n_coils_grade_A_ge_25pct": int((a >= 0.25).sum()),
        "n_coils_scrap_le_5pct": int((s <= 0.05).sum()),
        "n_coils": n,
        "H3a_pass_grade_A_ge_0.25": bool(mean_a >= 0.25),
        "H3b_pass_scrap_le_0.05": bool(mean_s <= 0.05),
    }


#: Columns of ``defects.csv`` that describe a defect rather than measure its shape.
DEFECT_META_COLUMNS = frozenset({"coil_id", "defect_id", "x", "y", "defect_type",
                                 "expert_group", "severity_gt", "source_version"})


def morphology_columns(defects_df: pd.DataFrame) -> list:
    """The morphology descriptors of ``defects.csv``: the ``feat_`` columns if there are
    any, else every float column that :data:`DEFECT_META_COLUMNS` does not name, sorted.

    The generator names the descriptors as the extractor does (``area``, ``perimeter``,
    ...), so the second rule applies: a position, the target or a tag is never taken for
    a descriptor.
    """
    prefixed = [c for c in defects_df.columns if c.startswith("feat_")]
    if prefixed:
        return prefixed
    return sorted(c for c in defects_df.columns if c not in DEFECT_META_COLUMNS
                  and defects_df[c].dtype in (np.float64, np.float32))


def ensure_synthetic_data(config) -> bool:
    """Generate the synthetic coils unless data generated with the same parameters exists.

    The parameters are kept in ``generation_params.json`` next to the CSV files, with
    what else the data depends on: a fingerprint of the generating code (the coil
    generator, the P2 generator whose masks it draws, and the morphology extractor) and
    the versions of the libraries that draw the masks and measure them. Data generated
    by other code or other versions is generated again. The data used to be reused
    whenever ``defects.csv`` existed, whatever ``n_coils`` asked for. Returns True when
    the data was (re)generated.
    """
    from defect_clustering.data import generate_synthetic_data as p2_generator
    from defect_clustering.features import segmentation_features

    from datamining.data import generate_synthetic_coils as coils

    defects_csv = os.path.join(config.synthetic_output_dir, "defects.csv")
    generation = {
        "n_coils": config.n_coils,
        "coil_length_range": list(config.coil_length_range),
        "coil_width_range": list(config.coil_width_range),
        "defects_per_coil_range": list(config.defects_per_coil_range),
        "mask_size": config.mask_size,
        "random_state": config.random_state,
        "source_version": p2_generator.SOURCE_VERSION,
        "code": p2_generator.code_fingerprint(coils, p2_generator, segmentation_features),
        "versions": p2_generator.library_versions(*p2_generator.DRAWING_LIBRARIES),
    }
    manifest = os.path.join(config.synthetic_output_dir, "generation_params.json")
    if os.path.isfile(defects_csv) and os.path.isfile(manifest):
        with open(manifest) as f:
            if json.load(f) == generation:
                print("[pipeline] Synthetic data generated with these parameters exists, "
                      "reusing it.")
                return False
    if os.path.exists(manifest):
        os.remove(manifest)     # until the new files are complete, as P2 does

    print("[pipeline] Generating synthetic coil data ...")
    coils.generate_synthetic_coils(
        output_dir=config.synthetic_output_dir,
        n_coils=config.n_coils,
        coil_length_range=config.coil_length_range,
        coil_width_range=config.coil_width_range,
        defects_per_coil_range=config.defects_per_coil_range,
        mask_size=config.mask_size,
        random_state=config.random_state,
    )
    with open(manifest, "w") as f:
        json.dump(generation, f, indent=2)
    return True


def run_pipeline(
    config: Optional["DataminingConfig"] = None,
    **overrides,
) -> dict:
    """Run the complete datamining + cutting plan pipeline.

    Parameters
    ----------
    config : DataminingConfig, optional
        Configuration object.  If ``None``, default values are used.
    **overrides
        Any config field can be overridden as a keyword argument.

    Returns
    -------
    dict
        Summary metrics: mean yield, the model's R², RMSE and MAE on the held-out
        test coils, the intervals' coverage on those coils, per-grade counts, etc.
    """
    from datamining.config import DataminingConfig

    if config is None:
        config = DataminingConfig()
    for key, val in overrides.items():
        if hasattr(config, key):
            setattr(config, key, val)
    if config.grade_by not in ("mean", "upper"):
        raise ValueError(f"grade_by must be 'mean' or 'upper', got {config.grade_by!r}")
    if not 0.0 < config.test_coil_fraction < 1.0:
        raise ValueError(f"test_coil_fraction must be in (0, 1), got {config.test_coil_fraction!r}")

    # Seed top-level RNGs so sklearn internals not reached by per-estimator
    # random_state are still reproducible across runs.
    np.random.seed(config.random_state)
    import random as _random
    _random.seed(config.random_state)

    out = Path(config.output_dir)
    plots_dir = out / "plots"
    reports_dir = out / "reports"
    for d in [out, plots_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Generate synthetic data if needed
    # ------------------------------------------------------------------
    defects_csv = os.path.join(config.synthetic_output_dir, "defects.csv")
    coils_csv = os.path.join(config.synthetic_output_dir, "coils_metadata.csv")
    ensure_synthetic_data(config)

    # ------------------------------------------------------------------
    # Step 2: Load data
    # ------------------------------------------------------------------
    print("[pipeline] Loading data ...")
    defects_df = pd.read_csv(defects_csv)
    coils_df = pd.read_csv(coils_csv)
    print(f"  {len(coils_df)} coils, {len(defects_df)} defects total")

    # ------------------------------------------------------------------
    # Step 3: Feature selection, tuning, and severity model training
    # ------------------------------------------------------------------
    from datamining.features.severity_model import (
        boruta_select,
        compute_shap_explanations,
        evaluate_severity_model,
        fit_severity_model,
        optuna_tune,
        plot_optuna_history,
        predict_severity,
        save_severity_model,
    )

    # The 24 segmentation features
    feat_cols = morphology_columns(defects_df)

    # Expose expert_group as a feature.  base_sev varies 0.2..0.8 across the
    # 28 expert groups in the simulator (see generate_synthetic_coils.py),
    # which makes it the dominant determinant of severity_gt.  Without this
    # one-hot encoding, the regressor only sees morphology and R^2 is
    # structurally capped around 0.05 by the simulator's variance budget.
    from sklearn.preprocessing import OneHotEncoder

    group_enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    group_oh = group_enc.fit_transform(defects_df[["expert_group"]])
    group_feat_names = [f"group_{c}" for c in group_enc.categories_[0]]

    n_morpho  = len(feat_cols)   # the morphology columns precede the group one-hots
    features  = np.hstack([defects_df[feat_cols].values, group_oh])
    feat_cols = list(feat_cols) + group_feat_names
    targets   = defects_df["severity_gt"].values

    # Persist the encoder next to the trained model so inference on new
    # coils uses the same group → one-hot mapping.
    joblib.dump(group_enc, str(out / "group_encoder.joblib"))

    # --- Coil-disjoint split ---
    # The defects of one coil are correlated, so a model scored on defects whose coil
    # it trained on is scored too kindly. A share of the coils is held out before
    # feature selection, tuning, training and conformal calibration, and every score
    # below is measured on those coils. (Boruta and Optuna used to see every row, the
    # R² came from a random row split, and the cutting plan's predictions from a row
    # KFold.)
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit

    coil_of = defects_df["coil_id"].to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=config.test_coil_fraction,
                              random_state=config.random_state)
    train_idx, test_idx = next(outer.split(features, targets, coil_of))
    n_train_coils = len(np.unique(coil_of[train_idx]))
    n_test_coils = len(np.unique(coil_of[test_idx]))
    print(f"[pipeline] Coil-disjoint split: {n_train_coils} training coils "
          f"({len(train_idx)} defects), {n_test_coils} test coils ({len(test_idx)} defects)")

    # --- Boruta feature selection (Kursa & Rudnicki 2010), training coils only ---
    boruta_result = None
    if config.use_boruta:
        print("[pipeline] Running Boruta feature selection (morphology block only) ...")
        # Boruta is applied ONLY to the 24 morphological descriptors. The
        # expert-group one-hot is the known causal driver of severity (base_sev
        # is group-determined) and is available at inference (the inspection system emits the
        # group), so it is ALWAYS retained — feature-selecting away the dominant
        # predictor would artificially cap R². (This is the fix for the earlier
        # Boruta tell where the group encoding was being dropped.)
        boruta_result = boruta_select(
            features[train_idx][:, :n_morpho], targets[train_idx], feat_cols[:n_morpho],
            random_state=config.random_state,
        )
        selected = boruta_result["selected_mask"]
        n_sel = int(selected.sum())
        print(f"  {n_sel}/{n_morpho} morphology features selected "
              f"({len(boruta_result['confirmed'])} confirmed, "
              f"{len(boruta_result['tentative'])} tentative, "
              f"{len(boruta_result['rejected'])} rejected); "
              f"{len(feat_cols) - n_morpho} group one-hots always kept")
        keep_morpho = [i for i in range(n_morpho) if selected[i]]
        group_idx = list(range(n_morpho, features.shape[1]))
        keep_idx = keep_morpho + group_idx
        features = features[:, keep_idx]
        feat_cols = [feat_cols[i] for i in keep_idx]
        if boruta_result["boruta_fig"] is not None:
            boruta_result["boruta_fig"].savefig(
                str(plots_dir / "boruta_selection.png"), dpi=150, bbox_inches="tight",
            )

    # --- Optuna hyperparameter tuning (Akiba et al. 2019), training coils only ---
    optuna_study = None
    optuna_fig = None
    xgb_params = dict(
        n_estimators=config.xgb_n_estimators,
        max_depth=config.xgb_max_depth,
        learning_rate=config.xgb_learning_rate,
        subsample=config.xgb_subsample,
    )
    if config.use_optuna:
        print("[pipeline] Running Optuna hyperparameter tuning ...")
        best_params, optuna_study = optuna_tune(
            features[train_idx], targets[train_idx],
            n_trials=config.optuna_n_trials,
            random_state=config.random_state,
            groups=coil_of[train_idx],
        )
        if optuna_study is not None:
            xgb_params = best_params
            optuna_fig = plot_optuna_history(optuna_study)
            optuna_fig.savefig(
                str(plots_dir / "optuna_history.png"), dpi=150, bbox_inches="tight",
            )

    # --- Train on the training coils, score on the test coils ---
    print("[pipeline] Training XGBoost severity model ...")
    model, _ = fit_severity_model(
        features[train_idx], targets[train_idx],
        **xgb_params,
        random_state=config.random_state,
    )
    metrics = evaluate_severity_model(model, features[test_idx], targets[test_idx])
    print(f"  On the {n_test_coils} test coils: R² = {metrics['r2']:.4f}, "
          f"RMSE = {metrics['rmse']:.4f}")

    save_severity_model(model, str(out / "severity_model.joblib"))

    # Severity of every defect for the cutting plan, from a model that never saw its
    # coil: out-of-fold predictions, with folds that keep each coil whole. In-sample
    # predictions would leak the model's fit into the cutting optimisation and bias
    # the estimated yield upwards.
    n_coils = len(np.unique(coil_of))
    oof = np.empty(len(features), dtype=np.float32)
    for tr_idx, val_idx in GroupKFold(n_splits=max(2, min(5, n_coils))).split(
            features, targets, coil_of):
        fold_model, _ = fit_severity_model(
            features[tr_idx], targets[tr_idx],
            **xgb_params,
            random_state=config.random_state,
        )
        oof[val_idx] = predict_severity(fold_model, features[val_idx])
    defects_df["severity"] = oof

    # ------------------------------------------------------------------
    # Optional: Conformalised Quantile Regression (Romano et al. 2019)
    # Attaches severity_lo / severity_hi prediction intervals with
    # coverage 1 - cqr_alpha.  On by default; enabling does not change the
    # severity column unless grade_by = "upper".
    # ------------------------------------------------------------------
    intervals = None
    if getattr(config, "use_cqr", False):
        from datamining.features.severity_intervals import ConformalSeverity

        print(f"[pipeline] Fitting CQR (alpha={config.cqr_alpha}, "
              f"target coverage={1 - config.cqr_alpha:.2f}) ...")
        # The quantile heads are fitted on 60 % of the training coils and calibrated
        # on the other 40 %; the coverage is measured on the held-out test coils.
        # Measured on the calibration coils, as it was, the coverage is 1 - alpha by
        # construction and checks nothing.
        inner = GroupShuffleSplit(n_splits=1, test_size=0.4,
                                  random_state=config.random_state)
        fit_pos, cal_pos = next(inner.split(features[train_idx], targets[train_idx],
                                            coil_of[train_idx]))
        fit_idx, cal_idx = train_idx[fit_pos], train_idx[cal_pos]
        cqr = ConformalSeverity(
            alpha=float(config.cqr_alpha),
            random_state=config.random_state,
        ).fit(features[fit_idx], targets[fit_idx], features[cal_idx], targets[cal_idx])
        cov = cqr.empirical_coverage(features[test_idx], targets[test_idx])
        width = cqr.empirical_width(features[test_idx])
        intervals = {
            "alpha": float(config.cqr_alpha),
            "test_coverage": cov,
            "test_mean_width": width,
            "n_fit_coils": int(len(np.unique(coil_of[fit_idx]))),
            "n_calibration_coils": int(len(np.unique(coil_of[cal_idx]))),
            "n_test_coils": n_test_coils,
        }
        print(f"  CQR coverage on the {n_test_coils} test coils: {cov:.3f} "
              f"(target {1 - config.cqr_alpha:.2f}), mean width {width:.4f}")
        lo, hi = cqr.predict_interval(features)
        defects_df["severity_lo"] = lo.astype(np.float32)
        defects_df["severity_hi"] = hi.astype(np.float32)
        joblib.dump(cqr, str(out / "cqr_severity.joblib"))

        # Optional: grade by the upper bound rather than the point estimate.
        # This is risk-averse: pieces are graded as if every defect were
        # at its 95th-percentile predicted severity. The bounds of the defects of
        # the fit coils come from heads that trained on them.
        if config.grade_by == "upper":
            print("[pipeline] grade_by='upper' — using severity_hi for grading")
            defects_df["severity"] = defects_df["severity_hi"]

    # SHAP explanations + interactions + dependence
    print("[pipeline] Computing SHAP explanations ...")
    shap_values, fig_beeswarm, fig_bar, fig_dep, fig_interact = \
        compute_shap_explanations(
            model, features, feat_cols,
            n_background=min(config.shap_n_samples, len(features)),
            output_dir=str(plots_dir),
            random_state=config.random_state,
        )

    # ------------------------------------------------------------------
    # Step 4: Per-coil cutting optimisation
    # ------------------------------------------------------------------
    print("[pipeline] Running cutting optimisation per coil ...")
    from datamining.quality.quality_profile import (
        build_quality_heatmap,
    )
    from datamining.quality.change_points import detect_length_change_points
    from datamining.cutting.constraints import CuttingConstraints
    from datamining.cutting.guillotine_optimizer import compute_cutting_plan

    constraints = CuttingConstraints(
        min_piece_length=config.min_piece_length,
        min_piece_width=config.min_piece_width,
        quality_thresholds=config.quality_thresholds,
        grade_values=config.grade_values,
        grade_names=config.grade_names,
    )

    coil_results = []
    sample_plan = None
    sample_heatmap = None
    sample_coil = None

    for idx, coil_row in coils_df.iterrows():
        coil_id = coil_row["coil_id"]
        length = coil_row["length"]
        width = coil_row["width"]

        coil_defects = defects_df[defects_df["coil_id"] == coil_id]

        # Build quality heatmap
        heatmap = build_quality_heatmap(
            coil_defects, length, width,
            grid_shape=config.quality_grid_shape,
            kernel_bandwidth=config.kernel_bandwidth,
        )

        # Detect change points along length.
        # Narrow except: only swallow the specific "cannot segment" conditions
        # from ruptures (too few samples, bad penalty). Everything else — shape
        # mismatches, NaN arrays, library bugs — should surface loudly.
        length_profile = heatmap.mean(axis=1)
        try:
            cp_hints = detect_length_change_points(
                length_profile,
                penalty=config.changepoint_penalty,
                model=config.changepoint_model,
            )
            # Remove the trailing endpoint that ruptures always adds
            cp_hints = [c for c in cp_hints if c < len(length_profile)]
        except (ValueError, IndexError) as cp_err:
            # ruptures raises ValueError on too-short signal / bad penalty;
            # log so the failure is visible rather than silently "no change points".
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "Change-point detection failed for coil %s: %s",
                coil_id, cp_err,
            )
            cp_hints = []

        # Optimise cutting plan (defect-driven grading)
        plan = compute_cutting_plan(
            defects_df=coil_defects,
            constraints=constraints,
            coil_length=length,
            coil_width=width,
            quality_heatmap=heatmap,
            change_point_hints=cp_hints,
            n_length_bins=config.quality_grid_shape[0],
            n_width_bins=config.quality_grid_shape[1],
        )

        _fracs = plan.grade_area_fractions()
        coil_results.append({
            "coil_id": coil_id,
            "length": length,
            "width": width,
            "n_defects": len(coil_defects),
            "n_pieces": plan.n_pieces,
            "total_value": plan.total_value,
            "max_value": plan.max_possible_value,
            "yield_pct": plan.yield_pct,
            **{f"n_{g}": plan.grade_distribution.get(g, 0)
               for g in constraints.grade_names},
            # area-weighted grade fractions (H3 evidence)
            **{f"area_frac_{g}": float(_fracs.get(g, 0.0))
               for g in constraints.grade_names},
        })

        # Keep first coil for the sample report
        if sample_plan is None:
            sample_plan = plan
            sample_heatmap = heatmap
            sample_coil = coil_row
            sample_defects = coil_defects

        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(coils_df)} coils")

    results_df = pd.DataFrame(coil_results)
    results_df.to_csv(str(out / "cutting_results.csv"), index=False)
    print(f"  Mean yield: {results_df['yield_pct'].mean():.1f}%")

    # ------------------------------------------------------------------
    # Step 5: Generate PDF report for sample coil
    # ------------------------------------------------------------------
    print("[pipeline] Generating PDF report ...")
    from datamining.report.report import generate_datamining_report

    report_path = generate_datamining_report(
        coil_id=sample_coil["coil_id"],
        defects_df=sample_defects,
        quality_heatmap=sample_heatmap,
        cutting_plan=sample_plan,
        severity_model=model,
        shap_values=shap_values,
        feature_names=feat_cols,
        coil_length=sample_coil["length"],
        coil_width=sample_coil["width"],
        constraints=constraints,
        output_path=str(reports_dir / "cutting_report.pdf"),
        boruta_fig=boruta_result["boruta_fig"] if boruta_result else None,
        optuna_fig=optuna_fig,
        shap_dependence_fig=fig_dep,
        shap_interaction_fig=fig_interact,
    )
    print(f"  Report saved: {report_path}")

    # ------------------------------------------------------------------
    # Step 6: Save summary
    # ------------------------------------------------------------------
    summary = {
        "n_coils": len(coils_df),
        "n_defects_total": len(defects_df),
        # On the held-out test coils.
        "severity_model_r2": float(metrics["r2"]),
        "severity_model_rmse": float(metrics["rmse"]),
        "severity_model_mae": float(metrics["mae"]),
        "evaluation": {"split": "coil-disjoint", "n_train_coils": n_train_coils,
                       "n_test_coils": n_test_coils,
                       "test_coil_fraction": float(config.test_coil_fraction)},
        "severity_intervals": intervals,
        "mean_yield_pct": float(results_df["yield_pct"].mean()),
        "std_yield_pct": float(results_df["yield_pct"].std()),
        "min_yield_pct": float(results_df["yield_pct"].min()),
        "max_yield_pct": float(results_df["yield_pct"].max()),
        "mean_n_pieces": float(results_df["n_pieces"].mean()),
        "grade_totals": {
            g: int(results_df[f"n_{g}"].sum())
            for g in constraints.grade_names
        },
        "h3": summarize_h3(results_df, random_state=config.random_state),
    }

    metrics_path = str(out / "model_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Metrics saved: {metrics_path}")

    print("[pipeline] Done.")
    print(f"  Model R² on the test coils = {summary['severity_model_r2']:.4f}")
    print(f"  Mean yield = {summary['mean_yield_pct']:.1f}% "
          f"± {summary['std_yield_pct']:.1f}%")

    return summary


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    """The command line. It writes its figures to files and shows none, so it draws with
    Agg: no window, no display. ``run_pipeline`` leaves the backend to its caller."""
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(
        description="Datamining & cutting plan pipeline"
    )
    parser.add_argument("--n-coils", type=int, default=50)
    parser.add_argument("--penalty", type=float, default=1.0,
                        help="Change-point penalty (higher = fewer cuts)")
    parser.add_argument("--min-piece-length", type=float, default=5.0)
    parser.add_argument("--min-piece-width", type=float, default=0.3)
    parser.add_argument("--xgb-estimators", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="datamining/outputs")

    args = parser.parse_args(argv)
    run_pipeline(
        n_coils=args.n_coils,
        changepoint_penalty=args.penalty,
        min_piece_length=args.min_piece_length,
        min_piece_width=args.min_piece_width,
        xgb_n_estimators=args.xgb_estimators,
        random_state=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
