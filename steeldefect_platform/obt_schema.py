"""Single source of truth for the SteelDefect One Big Table (OBT) schema.

The OBT (``steeldefect.obt_segmentations``) is the shared Delta Lake substrate of the
three featured subjects of the SteelDefect ecosystem:

* Subject 1 (Active Learning + A/B) reads the unlabeled pool and writes
  selected candidates / promotion decisions;
* Subject 2 (defect re-grouping) reads the CNN + morphology features and writes
  the proposed taxonomy;
* Subject 3 (datamining + cutting) reads local defects, writes severity back,
  and produces the cutting plan.

Design decision (see report appendix ``app:obt_platform``): ONE physical table
with a ``defect_kind ∈ {'local','group'}`` discriminator, rather than two
tables.  ``local`` defects carry an exact ``(pos_x_m, pos_y_m)``; ``group`` /
background defects carry a per-cell density and leave the position null.  The
960-d CNN embedding and the 24 ``regionprops``/OpenCV morphology features are
shared columns (≈90 % of the schema), so a single table avoids duplicating the
schema and the Z-ORDER tuning, while the discriminator keeps predicate pushdown
clean.

This module imports no Spark at import time; :func:`obt_struct_type` and
:func:`create_table` import ``pyspark`` lazily so the constants and the DDL
string remain usable in a plain-Python (no-cluster) context — exactly the
local-fallback idiom used in ``flatness_clustering/databricks/``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Constants — bound to the real code, not invented
# ---------------------------------------------------------------------------

OBT_TABLE: str = "steeldefect.obt_segmentations"

#: Embedding dimension of the in-line inspection CNN (960-D, as in the report).
#: Matches ``defect_clustering.data.generate_synthetic_data`` (cnn_dim=960). The
#: public NEU-DET run uses an ImageNet EfficientNet-B0 instead (GAP + L2, 1280-D).
CNN_DIM: int = 960

#: The 24 per-region morphology descriptors, in EXACTLY the order produced by
#: ``defect_clustering.features.segmentation_features.BASE_FEATURE_NAMES``
#: (10 shape + 7 log-Hu + 6 GLCM + 1 compactness).  Kept as a literal so this
#: module never imports the heavy feature stack; cross-checked at runtime by
#: :func:`assert_morpho_names_match` when that module is importable.
MORPHO_NAMES: List[str] = [
    # shape (10)
    "area", "perimeter", "eccentricity", "solidity", "extent",
    "major_axis_length", "minor_axis_length", "orientation",
    "equivalent_diameter", "bbox_aspect_ratio",
    # log-Hu moments (7)
    "hu_moment_0", "hu_moment_1", "hu_moment_2", "hu_moment_3",
    "hu_moment_4", "hu_moment_5", "hu_moment_6",
    # GLCM Haralick (6)
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "glcm_ASM",
    # compactness (1)
    "compactness",
]
N_MORPHO: int = len(MORPHO_NAMES)  # 24

#: Number of top-level expert groups (the clustering target K). The taxonomy is
#: a two-level hierarchy: 28 expert groups over ~100 individual subtypes. There
#: is no "56" — see the report's 28/56 reconciliation.
N_EXPERT_GROUPS: int = 28

DEFECT_KINDS = ("local", "group")

#: source_version values: the honesty flag distinguishing calibrated-synthetic
#: data (which the thesis uses) from a real production feed.
SOURCE_SYNTHETIC = "synthetic-cal-v1"
SOURCE_PROD_PREFIX = "steeldefect-prod-"


def assert_morpho_names_match() -> None:
    """Best-effort check that MORPHO_NAMES == the real BASE_FEATURE_NAMES.

    Raises ``AssertionError`` on mismatch; returns without checking if the
    ``defect_clustering`` feature module is not importable (e.g. on a minimal
    Spark worker). Any other error of that import raises.
    """
    try:
        from defect_clustering.features.segmentation_features import (
            BASE_FEATURE_NAMES,
        )
    except ImportError:
        return
    assert list(BASE_FEATURE_NAMES) == MORPHO_NAMES, (
        "OBT MORPHO_NAMES drifted from segmentation_features.BASE_FEATURE_NAMES"
    )


# ---------------------------------------------------------------------------
# Spark StructType (lazy pyspark import)
# ---------------------------------------------------------------------------

def obt_struct_type():
    """Return the ``StructType`` for ``steeldefect.obt_segmentations``.

    Lazily imports ``pyspark.sql.types`` so this module is importable without
    Spark.  The column order mirrors :data:`OBT_DDL`.
    """
    from pyspark.sql.types import (
        ArrayType, BooleanType, DoubleType, FloatType, IntegerType,
        StringType, StructField, StructType, TimestampType,
    )

    fields: List[Any] = [
        # identity / lineage
        StructField("segmentation_id", StringType(), False),
        StructField("coil_id", StringType(), False),
        StructField("line_id", StringType(), False),
        StructField("defect_id", StringType(), True),
        StructField("image_id", StringType(), True),
        # time / process
        StructField("event_ts", TimestampType(), False),
        StructField("date_key", StringType(), False),  # 'YYYY-MM-DD' (partition)
        StructField("grade", StringType(), True),
        StructField("customer", StringType(), True),
        StructField("campaign_id", StringType(), True),
        # taxonomy
        StructField("defect_kind", StringType(), False),
        StructField("defect_type", StringType(), True),
        StructField("expert_group", StringType(), True),
        StructField("expert_group_id", IntegerType(), True),
        StructField("steeldefect_class_conf", FloatType(), True),
        # CNN embedding (by value)
        StructField("cnn_dim", IntegerType(), True),
        StructField("cnn_vector", ArrayType(FloatType()), True),
        StructField("cnn_model_uri", StringType(), True),
    ]
    # 24 morphology columns
    fields += [StructField(name, DoubleType(), True) for name in MORPHO_NAMES]
    fields += [
        # LOCAL-only
        StructField("pos_x_m", DoubleType(), True),
        StructField("pos_y_m", DoubleType(), True),
        StructField("bbox_row_min", IntegerType(), True),
        StructField("bbox_col_min", IntegerType(), True),
        StructField("bbox_row_max", IntegerType(), True),
        StructField("bbox_col_max", IntegerType(), True),
        StructField("severity", FloatType(), True),
        StructField("severity_lo", FloatType(), True),
        StructField("severity_hi", FloatType(), True),
        # GROUP-only
        StructField("cell_w_cm", IntegerType(), True),
        StructField("cell_l_m", IntegerType(), True),
        StructField("defect_count", IntegerType(), True),
        StructField("density_per_m2", DoubleType(), True),
        StructField("coverage_frac", DoubleType(), True),
        # geometry / refs
        StructField("coil_length_m", DoubleType(), True),
        StructField("coil_width_m", DoubleType(), True),
        StructField("crop_uri", StringType(), True),
        StructField("mask_uri", StringType(), True),
        # AL / governance
        StructField("is_labeled", BooleanType(), True),
        StructField("al_cycle", IntegerType(), True),
        StructField("ingest_ts", TimestampType(), True),
        StructField("source_version", StringType(), True),
        # provenance (data contract): the run that wrote the row, the severity model, and
        # the perception head (cnn_model_uri names its backbone)
        StructField("run_id", StringType(), True),
        StructField("severity_model_version", StringType(), True),
        StructField("classifier_model_version", StringType(), True),
    ]
    return StructType(fields)


# ---------------------------------------------------------------------------
# DDL (string) — full listing lives in report appendix app:obt_platform
# ---------------------------------------------------------------------------

OBT_DDL: str = f"""
CREATE TABLE IF NOT EXISTS {OBT_TABLE} (
  segmentation_id   STRING   NOT NULL,
  coil_id           STRING   NOT NULL,
  line_id           STRING   NOT NULL,
  defect_id         STRING,
  image_id          STRING,
  event_ts          TIMESTAMP NOT NULL,
  date_key          DATE      NOT NULL,
  grade             STRING,
  customer          STRING,
  campaign_id       STRING,
  defect_kind       STRING   NOT NULL,          -- 'local' | 'group'
  defect_type       STRING,
  expert_group      STRING,
  expert_group_id   INT,                        -- 0..27
  steeldefect_class_conf  FLOAT,
  cnn_dim           INT,                         -- = 960
  cnn_vector        ARRAY<FLOAT>,
  cnn_model_uri     STRING,
  area DOUBLE, perimeter DOUBLE, eccentricity DOUBLE, solidity DOUBLE,
  extent DOUBLE, major_axis_length DOUBLE, minor_axis_length DOUBLE,
  orientation DOUBLE, equivalent_diameter DOUBLE, bbox_aspect_ratio DOUBLE,
  hu_moment_0 DOUBLE, hu_moment_1 DOUBLE, hu_moment_2 DOUBLE, hu_moment_3 DOUBLE,
  hu_moment_4 DOUBLE, hu_moment_5 DOUBLE, hu_moment_6 DOUBLE,
  glcm_contrast DOUBLE, glcm_dissimilarity DOUBLE, glcm_homogeneity DOUBLE,
  glcm_energy DOUBLE, glcm_correlation DOUBLE, glcm_ASM DOUBLE,
  compactness DOUBLE,
  pos_x_m DOUBLE, pos_y_m DOUBLE,
  bbox_row_min INT, bbox_col_min INT, bbox_row_max INT, bbox_col_max INT,
  severity FLOAT, severity_lo FLOAT, severity_hi FLOAT,
  cell_w_cm INT, cell_l_m INT, defect_count INT,
  density_per_m2 DOUBLE, coverage_frac DOUBLE,
  coil_length_m DOUBLE, coil_width_m DOUBLE,
  crop_uri STRING, mask_uri STRING,
  is_labeled BOOLEAN, al_cycle INT, ingest_ts TIMESTAMP, source_version STRING,
  run_id STRING, severity_model_version STRING, classifier_model_version STRING
)
USING DELTA
PARTITIONED BY (date_key, line_id)
TBLPROPERTIES (
  delta.autoOptimize.optimizeWrite   = true,
  delta.autoOptimize.autoCompact     = true,
  delta.dataSkippingNumIndexedCols   = 32,
  delta.logRetentionDuration         = 'interval 30 days',
  delta.deletedFileRetentionDuration = 'interval 7 days'
)
""".strip()

#: Companion tables written back by the pipelines (small, not "big").
COMPANION_DDL: Dict[str, str] = {
    # The data contract's entities (steeldefect_platform.contract). Every row says where it
    # comes from (source_version) and which run wrote it (run_id).
    # One row per coil.
    "steeldefect.coils": (
        "CREATE TABLE IF NOT EXISTS steeldefect.coils ("
        " coil_id STRING, line_id STRING, length_m DOUBLE, width_m DOUBLE,"
        " grade STRING, customer STRING, source_version STRING, run_id STRING,"
        " created_ts TIMESTAMP) USING DELTA"
    ),
    # One row per image, placed on its coil. split is the subset of the image's coil,
    # fixed by the run's manifest. An image carries no label: labels are in
    # steeldefect.labels, which only training and the annotation oracle read.
    "steeldefect.images": (
        "CREATE TABLE IF NOT EXISTS steeldefect.images ("
        " image_id STRING, coil_id STRING, pos_x_m DOUBLE, pos_y_m DOUBLE,"
        " image_uri STRING, dataset STRING, split STRING, source_version STRING,"
        " run_id STRING, created_ts TIMESTAMP) USING DELTA"
    ),
    # The labels an annotator gave, one row per image and active-learning cycle, appended
    # and never updated.
    "steeldefect.labels": (
        "CREATE TABLE IF NOT EXISTS steeldefect.labels ("
        " image_id STRING, al_cycle INT, label INT, label_name STRING, labeler STRING,"
        " labeled_ts TIMESTAMP, source_version STRING, run_id STRING) USING DELTA"
    ),
    # One row per drift check: a cohort against its reference, in one embedding space. The
    # first thirteen columns are the row of steeldefect_monitoring.drift.DriftMonitor; the
    # drift-check job (steeldefect_monitoring/databricks/01_drift_check.py) adds the last
    # five: the coils drawn in each cohort (the units the test permutes), the number of
    # permutations, the SHA-256 of what was compared, and its details as strict JSON.
    "steeldefect.drift_checks": (
        "CREATE TABLE IF NOT EXISTS steeldefect.drift_checks ("
        " run_id STRING, cohort STRING, reference_cohort STRING,"
        " embedding_model_uri STRING, statistic STRING, value DOUBLE, p_value DOUBLE,"
        " alpha DOUBLE, drift BOOLEAN, n_reference INT, n_current INT,"
        " source_version STRING, checked_ts TIMESTAMP, n_reference_coils INT,"
        " n_current_coils INT, permutations INT, cohorts_sha256 STRING,"
        " job_json STRING) USING DELTA"
    ),
    # The coils of each campaign a drift check looked at, one row per check and coil:
    # role 'reference' or 'current', the coil's rows in the campaign with the check's
    # embedding model, whether the coil was complete (every row of the coil in the campaign,
    # with a vector of that model) and how many of its rows were drawn (0: not drawn).
    "steeldefect.drift_check_coils": (
        "CREATE TABLE IF NOT EXISTS steeldefect.drift_check_coils ("
        " run_id STRING, cohort STRING, role STRING, coil_id STRING, n_rows INT,"
        " complete BOOLEAN, n_drawn INT) USING DELTA"
    ),
    # The rows a drift check compared, one row per check and segmentation.
    "steeldefect.drift_check_rows": (
        "CREATE TABLE IF NOT EXISTS steeldefect.drift_check_rows ("
        " run_id STRING, cohort STRING, role STRING, coil_id STRING,"
        " segmentation_id STRING) USING DELTA"
    ),
    # The coil simulator's truth (steeldefect_simulator): what each simulated coil is made
    # of, each image's true severity, and each coil's flatness profile. Like the labels,
    # only the modules of contract.TRUTH_READERS read these three tables.
    # One row per simulated coil: the concentration alpha of its class mixture, the
    # mixture drawn (a JSON list, in the order of the classes), its scrap band if any.
    "steeldefect.sim_coils": (
        "CREATE TABLE IF NOT EXISTS steeldefect.sim_coils ("
        " coil_id STRING, alpha DOUBLE, disposition INT, n_images INT,"
        " class_mixture STRING, scrap_band_start_m DOUBLE, scrap_band_end_m DOUBLE,"
        " source_version STRING, run_id STRING, created_ts TIMESTAMP) USING DELTA"
    ),
    # One row per image placed on a simulated coil: its near-duplicate group (named after
    # its first image), the defect area of its annotated boxes, the draws of the severity
    # rule, and the true severity (raised in a scrap band).
    "steeldefect.sim_images": (
        "CREATE TABLE IF NOT EXISTS steeldefect.sim_images ("
        " image_id STRING, coil_id STRING, near_duplicate_group STRING,"
        " n_boxes INT, n_boxes_other_class INT,"
        " defect_area DOUBLE, severity_noise DOUBLE, severity_outlier DOUBLE,"
        " severity_rule DOUBLE, in_scrap_band BOOLEAN, severity_true DOUBLE,"
        " source_version STRING, run_id STRING, created_ts TIMESTAMP) USING DELTA"
    ),
    # One row per simulated coil: the flatness pattern and the seed its profile is generated
    # from (flatness_clustering.data.generate_flatness_data; source_version synthetic-cal-v1).
    "steeldefect.sim_flatness": (
        "CREATE TABLE IF NOT EXISTS steeldefect.sim_flatness ("
        " coil_id STRING, pattern STRING, class_id INT, profile_seed BIGINT,"
        " width_points INT, length_points INT, source_version STRING, run_id STRING,"
        " created_ts TIMESTAMP) USING DELTA"
    ),
    # What a plan of the decision step is worth under the simulator's rule
    # (steeldefect_decision.evaluation), in m² of grade A: on average over the rule's noise and
    # scrap band, and for a coil without a band, each with the plan that knows the rule's own
    # chances (the oracle: they leave out the bands, so that with one a plan can be worth a little
    # more); for the severities of the coil, with the best plan had they been known. A part of the
    # simulator's truth: only the modules of contract.TRUTH_READERS read it.
    "steeldefect.sim_plan_values": (
        "CREATE TABLE IF NOT EXISTS steeldefect.sim_plan_values ("
        " plan_id STRING, coil_id STRING, value DOUBLE, oracle_value DOUBLE,"
        " value_without_band DOUBLE, oracle_value_without_band DOUBLE,"
        " drawn_value DOUBLE, best_drawn_value DOUBLE, failing_area_m2 DOUBLE,"
        " severities_covered DOUBLE, source_version STRING, run_id STRING,"
        " created_ts TIMESTAMP) USING DELTA"
    ),
    "steeldefect.al_candidates": (
        "CREATE TABLE IF NOT EXISTS steeldefect.al_candidates ("
        " segmentation_id STRING, image_id STRING, al_cycle INT, strategy STRING,"
        " score_uncertainty DOUBLE, score_diversity DOUBLE, score_anomaly DOUBLE,"
        " score_total DOUBLE, rank INT, selected BOOLEAN, model_uri STRING,"
        " created_ts TIMESTAMP) USING DELTA PARTITIONED BY (al_cycle)"
    ),
    # One row per image of a frozen A/B evaluation slice: its true label, its coil (one
    # image per coil), the predictions of A and B and the registry versions that made them.
    "steeldefect.ab_eval_slices": (
        "CREATE TABLE IF NOT EXISTS steeldefect.ab_eval_slices ("
        " eval_dataset_id STRING, image_id STRING, coil_id STRING, sampling_frame STRING,"
        " label INT, label_name STRING,"
        " model_a_version INT, pred_a INT, confidence_a DOUBLE,"
        " model_b_version INT, pred_b INT, confidence_b DOUBLE,"
        " scored_ts TIMESTAMP) USING DELTA"
    ),
    # The images each registered model version was trained on, one row per image with its
    # coil, which the (external) training job must write, model_name spelt as the decision
    # job receives it (catalog.schema.model on Unity Catalog). The A/B decision job refuses
    # a slice that shares an image or a coil with either version's manifest.
    "steeldefect.model_training_images": (
        "CREATE TABLE IF NOT EXISTS steeldefect.model_training_images ("
        " model_name STRING, model_version INT, image_id STRING, coil_id STRING) USING DELTA"
    ),
    # The images, and their coils, of each A/B decision that counts (not on invalid input):
    # a challenger gets no second decision on a slice that shares any of them.
    "steeldefect.ab_decision_images": (
        "CREATE TABLE IF NOT EXISTS steeldefect.ab_decision_images ("
        " decision_id STRING, image_id STRING, coil_id STRING) USING DELTA"
    ),
    # The A/B decision audit trail, one row per event: the decision (event 'decision',
    # written before any registry write), then, when a promotion was attempted, its outcome
    # (event 'promotion', same decision_id). The verdict, the diagnostics and
    # the job's parameters are kept whole as strict JSON. Rows written before gate_version
    # existed keep it NULL (their diagnostics columns, welch_t to srm_p, stay in old tables).
    "steeldefect.ab_decisions": (
        "CREATE TABLE IF NOT EXISTS steeldefect.ab_decisions ("
        " decision_id STRING, event STRING, event_ts TIMESTAMP, gate_version STRING,"
        " model_name STRING, model_a_version INT, model_a_uri STRING,"
        " model_b_version INT, model_b_uri STRING,"
        " eval_dataset_id STRING, sampling_frame STRING, slice_sha256 STRING, n_images INT,"
        " decision STRING, conclusion STRING, failing_criteria STRING,"
        " estimand STRING, estimand_delta DOUBLE, estimand_lower DOUBLE,"
        " mcnemar_p DOUBLE, prob_b_better DOUBLE,"
        " both_correct INT, only_a_correct INT, only_b_correct INT, both_wrong INT,"
        " promotion_status STRING, promotion_detail STRING,"
        " champion_before INT, champion_after INT, promoted_model_uri STRING,"
        " verdict_json STRING, diagnostics_json STRING, job_json STRING) USING DELTA"
    ),
    # The moves of a model's @champion that no A/B decision makes, one row each: the first
    # champion of a model (from no champion) and a rollback, both by compare-and-set
    # (steeldefect_platform.mlflow_registry.promote_if_champion), with what was asked, what the
    # alias held before and after, and why. A row is written pending before the registry is
    # called, then given its status: applied, refused, failed or unknown. The decision job
    # records its own promotions in steeldefect.ab_decisions.
    "steeldefect.champion_moves": (
        "CREATE TABLE IF NOT EXISTS steeldefect.champion_moves ("
        " move_id STRING, model_name STRING, kind STRING, expected_champion INT,"
        " requested_version INT, status STRING, champion_before INT, champion_after INT,"
        " detail STRING, reason STRING, source_version STRING, run_id STRING,"
        " moved_ts TIMESTAMP) USING DELTA"
    ),
    # One row per segmentation and model version (defect_clustering/serving.py): the
    # training rows of a version (source 'training', with its run's H2 measures) and the
    # rows it assigned later (source 'online'). Cluster ids of two versions are unrelated,
    # so every row names its version. A row that could not be assigned keeps no cluster
    # and its error.
    "steeldefect.defect_regrouping": (
        "CREATE TABLE IF NOT EXISTS steeldefect.defect_regrouping ("
        " run_id STRING, segmentation_id STRING, expert_group STRING,"
        " cluster_id INT, proposed_group_id INT, confidence DOUBLE,"
        " is_outlier BOOLEAN, error STRING,"
        " nmi_cnn_only DOUBLE, nmi_fusion DOUBLE, ari DOUBLE,"
        " fusion_method STRING, model_name STRING, model_version INT, model_uri STRING,"
        " source STRING, created_ts TIMESTAMP)"
        " USING DELTA PARTITIONED BY (run_id)"
    ),
    # One row per plan of a coil. policy names what it takes the defects' grades to be, and
    # config_json holds, as strict JSON with its SHA-256, all that it was made with (the
    # constraints, the grid, the policy and the chance that a promised grade must have).
    # total_value is what the pieces are worth at their grades, the grades' fractions and the
    # yield follow from it, and net_value takes off the n_cuts cuts at cut_cost each.
    # expected_value is the net value that the models expect, not what the coil turns out to be
    # worth: two heads are not compared by it. The columns from policy on came with the decision
    # step (steeldefect_decision): a table written before it gets them, and what is known of its
    # rows, from datamining.cutting.plan_rows.bring_up_to_date.
    "steeldefect.cutting_plans": (
        "CREATE TABLE IF NOT EXISTS steeldefect.cutting_plans ("
        " plan_id STRING, coil_id STRING, n_pieces INT, total_value DOUBLE,"
        " grade_A_frac DOUBLE, grade_B_frac DOUBLE, grade_C_frac DOUBLE,"
        " scrap_frac DOUBLE, yield_frac DOUBLE, n_uncertain_pieces INT,"
        " cqr_coverage DOUBLE, solver STRING, model_uri STRING,"
        " created_ts TIMESTAMP, policy STRING, cut_cost DOUBLE, n_cuts INT,"
        " net_value DOUBLE, expected_value DOUBLE, classifier_model_version STRING,"
        " severity_model_version STRING, config_json STRING, config_sha256 STRING,"
        " source_version STRING, run_id STRING) USING DELTA"
    ),
    # One row per piece. grade is that of its worst predicted severity in P3's plans. In the
    # decision step's, under the policy 'expected', it is the best grade that the piece holds with
    # the chance its plan's config asks for, and under the two others that of its worst defect;
    # grade_chance is the chance, as the models see it, that the piece is at least that good.
    "steeldefect.cutting_plan_pieces": (
        "CREATE TABLE IF NOT EXISTS steeldefect.cutting_plan_pieces ("
        " plan_id STRING, coil_id STRING, piece_idx INT,"
        " x0_m DOUBLE, x1_m DOUBLE, y0_m DOUBLE, y1_m DOUBLE, area_m2 DOUBLE,"
        " grade STRING, piece_value DOUBLE, max_severity DOUBLE,"
        " sev_lo DOUBLE, sev_hi DOUBLE, grade_uncertain BOOLEAN,"
        " grade_chance DOUBLE, expected_value DOUBLE) USING DELTA"
    ),
    # What a plan of the decision step was made from, one row per defect of its coil: the piece
    # that holds it, its annotated area (a share of its image's), the head's probability of each
    # class (a JSON object), the severity and its interval at the likeliest class, and the chance
    # of each grade. With the plan's config and the defects' places in the OBT, it makes the plan
    # again; it traces a piece to its defects and their images.
    "steeldefect.cutting_plan_defects": (
        "CREATE TABLE IF NOT EXISTS steeldefect.cutting_plan_defects ("
        " plan_id STRING, segmentation_id STRING, piece_idx INT, area_frac DOUBLE,"
        " class_probabilities STRING, severity DOUBLE, severity_lo DOUBLE,"
        " severity_hi DOUBLE, p_grade_a DOUBLE, p_grade_b DOUBLE, p_grade_c DOUBLE,"
        " p_scrap DOUBLE) USING DELTA"
    ),
    "steeldefect.novelty_candidates": (
        "CREATE TABLE IF NOT EXISTS steeldefect.novelty_candidates ("
        " segmentation_id STRING, image_id STRING, encoder_uri STRING, scorer STRING,"
        " novelty_score DOUBLE, is_novel_flag BOOLEAN, proposed_family_id INT,"
        " run_id STRING, source_version STRING, created_ts TIMESTAMP)"
        " USING DELTA PARTITIONED BY (run_id)"
    ),
}


# ---------------------------------------------------------------------------
# Row validation
# ---------------------------------------------------------------------------

def validate_row(d: Dict[str, Any]) -> None:
    """Validate a single OBT row dict; raise ``ValueError`` on violation.

    Enforces the invariants the schema relies on: a 960-d CNN vector, a valid
    ``defect_kind``, ``local`` ⇒ position present, ``group`` ⇒ density present,
    and ``expert_group_id`` in ``[0, 27]`` when present.
    """
    kind = d.get("defect_kind")
    if kind not in DEFECT_KINDS:
        raise ValueError(f"defect_kind must be in {DEFECT_KINDS}, got {kind!r}")

    vec = d.get("cnn_vector")
    if vec is not None:
        if len(vec) != CNN_DIM:
            raise ValueError(f"cnn_vector length {len(vec)} != {CNN_DIM}")
        if d.get("cnn_dim") not in (None, CNN_DIM):
            raise ValueError(f"cnn_dim {d.get('cnn_dim')} != {CNN_DIM}")

    egid = d.get("expert_group_id")
    if egid is not None and not (0 <= int(egid) < N_EXPERT_GROUPS):
        raise ValueError(f"expert_group_id {egid} out of [0,{N_EXPERT_GROUPS - 1}]")

    if kind == "local":
        if d.get("pos_x_m") is None or d.get("pos_y_m") is None:
            raise ValueError("local defect requires pos_x_m and pos_y_m")
    elif kind == "group":
        if d.get("density_per_m2") is None:
            raise ValueError("group defect requires density_per_m2")


def ddl_columns(table: str) -> List[Tuple[str, str]]:
    """The ``(name, type)`` columns of a companion table, read from its DDL.

    The companion DDLs use no parametrised type (no DECIMAL(p, s)), so a comma always
    separates two columns.
    """
    ddl = COMPANION_DDL[table]
    start = end = ddl.index("(") + 1
    depth = 1
    while depth:
        depth += {"(": 1, ")": -1}.get(ddl[end], 0)
        end += 1
    return [tuple(part.split(None, 1)) for part in (p.strip() for p in ddl[start:end - 1].split(","))]


def ddl_schema(table: str) -> str:
    """A companion table's columns as a Spark DDL schema string (``"name TYPE, ..."``)."""
    return ", ".join(f"{name} {kind}" for name, kind in ddl_columns(table))


def _obt_columns() -> List[Tuple[str, str, bool]]:
    """``(name, type, not_null)`` of the OBT, read from :data:`OBT_DDL`."""
    body = OBT_DDL[OBT_DDL.index("(") + 1:OBT_DDL.index("\n)")]
    body = "\n".join(line.split("--", 1)[0] for line in body.splitlines())
    columns = []
    for part in (p.strip() for p in body.split(",")):
        if part:
            name, kind = part.split(None, 1)
            not_null = kind.upper().endswith("NOT NULL")
            columns.append((name, kind[:-len("NOT NULL")].strip() if not_null else kind.strip(),
                            not_null))
    return columns


def table_columns(table: str) -> List[Tuple[str, str]]:
    """The ``(name, type)`` columns of the OBT or of a companion table, read from its DDL."""
    if table == OBT_TABLE:
        return [(name, kind) for name, kind, _ in _obt_columns()]
    return ddl_columns(table)


def not_null_columns(table: str) -> List[str]:
    """The columns the table's DDL declares NOT NULL (the companion tables declare none)."""
    return [name for name, _, not_null in _obt_columns() if not_null] if table == OBT_TABLE else []


def ddl_frame(spark, table: str, rows: List[Dict[str, Any]]):
    """``rows`` as a Spark DataFrame with a companion table's own schema.

    Left to infer, Spark types a Python int as BIGINT and an ISO date string as STRING,
    where the DDL declares INT and TIMESTAMP, and cannot type a column that is None on
    every row. A key that ``table`` does not have is an error rather than a column
    dropped without a word; a column that a row leaves out is NULL.
    """
    names = [name for name, _ in ddl_columns(table)]
    unknown = sorted({key for row in rows for key in row} - set(names))
    if unknown:
        raise ValueError(f"{table} has no column {unknown}; its columns are {names}")
    return spark.createDataFrame([tuple(row.get(name) for name in names) for row in rows],
                                 schema=ddl_schema(table))


def create_table(spark, table: str = OBT_TABLE, with_companions: bool = True) -> None:
    """Create the OBT (and optionally the companion tables) if absent."""
    spark.sql(OBT_DDL if table == OBT_TABLE else OBT_DDL.replace(OBT_TABLE, table))
    if with_companions:
        for ddl in COMPANION_DDL.values():
            spark.sql(ddl)


#: Columns clustered by the periodic Z-ORDER maintenance pass. These are the
#: frequent point/range predicates of the three consumers (a coil at a time,
#: a given expert group, a given defect kind) — distinct from the partition
#: keys ``(date_key, line_id)``. Z-ORDER is a maintenance operation, never part
#: of the CREATE TABLE DDL.
ZORDER_COLS = ("coil_id", "expert_group_id", "defect_kind")


def optimize_obt(spark, table: str = OBT_TABLE, zorder_cols=ZORDER_COLS) -> None:
    """Run the periodic file-compaction + Z-ORDER maintenance pass on the OBT.

    Wired as a scheduled Databricks maintenance task (see ``jobs.py``): after the
    streaming ``ingest`` accumulates many small files, ``OPTIMIZE ... ZORDER BY``
    co-locates rows sharing the frequent predicate columns so that data-skipping
    prunes whole files at query time. Complements the table's
    ``delta.autoOptimize`` (optimize-write + auto-compact) which only handles
    write-time small files.
    """
    cols = ", ".join(zorder_cols)
    spark.sql(f"OPTIMIZE {table} ZORDER BY ({cols})")
