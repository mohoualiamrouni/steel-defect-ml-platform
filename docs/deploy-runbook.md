# SteelDefect platform — deploy & capture proof (runbook)

Goal: deploy `databricks.yml` on a real workspace and capture **three screenshots**
(synthetic data: this shows that the **architecture** runs, not production numbers).

> **No workspace handy?** `python -m steeldefect_platform.demo_industrialization`
> runs the *operational* guarantees locally, in 1 to 3 minutes on a laptop (no cluster, no GPU):
> the real data-quality gate (it raises loudly on a dirty batch), drift
> MMD/ADWIN power with confidence intervals, and a real MLflow alias
> promote→rollback round-trip. It prints a metrics table and writes
> `steeldefect_platform/outputs/industrialization_metrics.json`. The Delta
> `MERGE`/`OPTIMIZE` parts below still need a real workspace.

## What you'll end up with
1. **Jobs run-graph** — the `steeldefect_obt_daily` DAG (`ingest → severity_score →
   cutting_plan`, plus `optimize_obt`) showing green tasks.
2. **MLflow** — the registered model versions and their `champion` / `challenger`
   aliases (the bundle logs no A/B comparison).
3. **Delta history** — `DESCRIBE HISTORY steeldefect.obt_segmentations` showing the
   `WRITE` / `MERGE` / `OPTIMIZE` operations (time travel is real).

---

## 0. Prerequisites (local machine)
- Python 3.10+ and this repo.
- The **Databricks CLI v0.2x** (the new one, not the legacy `pip install databricks-cli`):
  - Windows: `winget install Databricks.DatabricksCLI` — then `databricks version`.

## 1. Get a free workspace

**Path A — Azure free trial (recommended: the platform targets Azure Databricks).**
Azure gives a 30-day / credit trial. Create an **Azure Databricks** resource
(Premium tier needed for Unity Catalog/MLflow Registry), open the workspace.
The bundle runs on serverless compute (no job clusters), so it deploys as-is here.

**Path B — Databricks Free Edition (zero cost, fastest).**
Sign up at the Databricks Free Edition. It is **serverless-only**, which is what the
bundle uses, so no change is needed. Jobs, Unity Catalog and MLflow work.

## 2. Authenticate the CLI
```bash
databricks auth login --host https://adb-XXXX.azuredatabricks.net
# opens a browser (OAuth). Confirm:
databricks current-user me
```

## 3. Point the bundle at your workspace
The bundle does not pin a workspace: the CLI targets the workspace of the profile
you authenticated in step 2, or the one in `DATABRICKS_HOST`. To use another
profile, pass `-p <profile>` or set `DATABRICKS_CONFIG_PROFILE`. Then validate:
```bash
databricks bundle validate -t dev
```
This parses the bundle and resolves every task — a green validate already proves
the infra-as-code is well-formed.

## 4. Seed the OBT with synthetic data (so MLflow/Delta have something to show)
The repo ships a ready-made seeder, `steeldefect_platform/seed_obt.py`. It creates the
tables and writes structured synthetic data across several Delta operations
(`WRITE → WRITE → MERGE → OPTIMIZE`), so the history screenshot is rich. With
`with_mlflow=True` it also trains two models on the training coils, logs the promotion
gate's verdict on one defect per held-out coil, and registers both models as versions
of a demo model of its own, `steeldefect_segmenter_seed_demo`. On 40 coils the gate keeps
A: 12 held-out images are far below the size it plans for. A failure before the verdict
is logged raises; a registry that refuses the two versions afterwards keeps the verdict,
and the seeder prints the refusal.

**Easiest — run the bundle's seed job** (after step 5's deploy). It runs
`databricks/notebooks/seed_notebook.py`, a self-contained version of this seeder without the MLflow step:
```bash
databricks bundle run steeldefect_seed -t dev
```

**Or in a workspace notebook** (handy if you want to watch the prints):
```python
import sys; sys.path.insert(0, "/Workspace/Repos/<you>/steel-defect-ml-platform")  # repo root
from steeldefect_platform.seed_obt import seed
summary = seed(spark, n_coils=40, with_mlflow=True)
summary   # -> {'rows': ..., 'partitions': ..., 'history_versions': ..., 'mlflow_ab': True}
```
On the serverless workspace used for this project, importing workspace files this way
failed with the 409 error described in the caveats; the bundle's seed job avoids it.
The embeddings cluster by expert group, morphology drives a latent severity (so
the regressor has signal), and `local` defects get their severity via a real
`MERGE`. The honesty flag is automatic: every seeded row carries
`source_version = "synthetic-cal-v1"`.

## 5. Deploy the bundle
```bash
databricks bundle deploy -t dev
```
`dev` mode auto-pauses schedules and prefixes everything with your username, so
nothing runs unattended. Open **Workflows** in the UI — the eleven jobs appear.

## 6. Run the daily pipeline → screenshot #1
```bash
databricks bundle run steeldefect_obt_daily -t dev
```
Open the run in **Workflows → steeldefect-obt-daily → the run** and screenshot the
**task graph** (ingest → severity_score → cutting_plan, + optimize_obt). → **figure 1**.

## 7. MLflow → screenshot #2
Run `databricks bundle run steeldefect_registry_demo -t dev`. Its `databricks/notebooks/nb_ab.py` registers
two versions of a demo model of its own (`main.steeldefect.steeldefect_segmenter_registry_demo`)
and sets their `champion` / `challenger` aliases; it logs no accuracy and runs no A/B
test. Each run points `@champion` at the oldest version, which is why it never writes the
model the A/B decision promotes. In **Models**, screenshot the registered versions and
their aliases. → **figure 2**.

### The A/B decision (the tested gate)

`steeldefect_ab_decision` runs the paired promotion gate through `run_task.py` on the
model named by the bundle variable `segmenter_model`
(`main.steeldefect.steeldefect_segmenter`, in the Unity Catalog registry):
```bash
databricks bundle run steeldefect_ab_decision -t dev \
  --params eval_dataset_id=2026-05-eval,model_a_version=6,model_b_version=7
```
It reads two tables that the external training job must write:

- `steeldefect.ab_eval_slices`: the slice, one row per image and one image per coil,
  drawn from one sampling frame, scored by the champion `model_a_version` and the
  challenger `model_b_version`;
- `steeldefect.model_training_images`: the images each version was trained on, with
  their coils, and `model_name` spelt in full as above. A version with no row there
  fails the check: write the current champion's manifest before its first decision.

The job then:

1. refuses a second decision of the same challenger on the same slice: the same id, the
   same images, or any image or coil in common with an earlier decision. A run on invalid
   input does not count; a run with `promote=false` does, and leaves the registry alone,
   so promoting B after it is a manual step;
2. with `promote` (the default), checks that `@champion` still points at
   `model_a_version` before it records anything: a wrong model name, an unreachable
   registry or a champion that moved stops the run there, and the slice stays available;
3. keeps A, with the reasons and no diagnostics, on a slice that breaks the contract or
   shares an image or a coil with either version's training manifest;
4. appends the slice's images to `steeldefect.ab_decision_images` and the decision to
   `steeldefect.ab_decisions`, then, on `promote_B`, moves `@champion` to B only if it
   still points at A, and appends the outcome as a second row: `applied`, `refused`,
   `failed` or `unknown`. A promotion left unsettled (a crash between the two rows,
   `failed`, `unknown`) is finished by the next run of the same decision (the same
   `eval_dataset_id` and images, the same versions, `promote=true`).

MLflow has no atomic compare-and-set on an alias: the job reads it, writes it, reads it
back, and the bundle allows one run at a time. That covers one deployed job only: the
`dev` and `prod` targets share the tables and the model, so run decisions from one
target. The bundle has not been deployed with this job, and no task of the bundle writes
either table: it runs no A/B decision until the training job writes both.

### Flatness clustering

`steeldefect_flatness_train` and `steeldefect_flatness_assign` run the three jobs of
`flatness_clustering/databricks/` through `run_task.py`, on the model named by the bundle
variable `flatness_model` (`main.steeldefect.steeldefect_flatness_clusterer`). Before the
first run:

- create the schema `steeldefect_flatness` and its two landing tables, `raw_profiles` and
  the append-only `incoming_profiles`, with the columns listed in
  `01_feature_extraction.py`: this repository writes neither;
- create the volume that holds the `flatness_checkpoint` path
  (`/Volumes/main/steeldefect_flatness/checkpoints`): the hourly assignment keeps its
  checkpoint there.

Then:

1. `databricks bundle run steeldefect_flatness_train -t dev` rewrites
   `steeldefect_flatness.coil_features`, registers a new version of the model and appends
   its training coils to `steeldefect_flatness.cluster_assignments`, under that version.
   When more than 1 % of the coils fail to extract, it stops after writing
   `coil_features`, whose `extraction_error` column says why.
2. Read the run in the experiment `/Shared/steeldefect_flatness_clustering`: silhouette,
   clusters found, coils left out.
3. Serve the version by hand:
   `MlflowClient().set_registered_model_alias("main.steeldefect.steeldefect_flatness_clusterer", "champion", <version>)`,
   or **Set alias** in Catalog Explorer. No job sets it: a new clustering numbers its
   clusters afresh, so the switch is a decision.
4. `steeldefect_flatness_assign` runs every hour (paused in `dev`). It assigns the rows of
   `incoming_profiles` that arrived since its last run, with the version `@champion` points
   at, and records that version in every row; rows of older versions stay, under their
   version.

The bundle has not been deployed with these two jobs. A local Spark session with Delta
Lake runs the three jobs end to end in the CI (`flatness_clustering/tests/test_databricks_spark.py`).
That test covers neither Unity Catalog nor a serverless worker's access to the repository's
files.

### Defect regrouping (P2)

`steeldefect_regroup_release` and `steeldefect_regroup_assign` run the two jobs of
`defect_clustering/databricks/` through `run_task.py`, on the model named by the bundle
variable `regroup_model` (`main.steeldefect.steeldefect_defect_clusterer`). They read the
OBT and write `steeldefect.defect_regrouping`, which `create_table` (step 4) creates. Before
the first run, create the volume that holds the `regroup_checkpoint` path
(`/Volumes/main/steeldefect/checkpoints`): the hourly assignment keeps its checkpoint there.

1. `databricks bundle run steeldefect_regroup_release -t dev` fits the fusion and the
   clustering on a sample of the OBT's defects, registers a new version of the model (the
   fitted fusion, the clusterer and the regrouping proposal) and appends its training rows
   to `defect_regrouping`, under that version, with the run's H2 measures.
2. Read the run in the experiment `/Shared/steeldefect_defect_regrouping`: silhouette,
   clusters found, rows left out, `nmi_model`, the H2 measures, and the proposal under
   `proposal/`.
3. Serve the version by hand:
   `MlflowClient().set_registered_model_alias("main.steeldefect.steeldefect_defect_clusterer", "champion", <version>)`,
   or **Set alias** in Catalog Explorer. No job sets it: a new clustering numbers its
   clusters afresh, so the switch is a decision.
4. `steeldefect_regroup_assign` runs every hour (paused in `dev`). It assigns the OBT rows
   inserted since its last run, with the version `@champion` points at, and records that
   version in every row. It skips the commits that rewrite OBT rows (the severity
   write-back, the labelling of the AL pool). A row inserted without a CNN vector is not
   assigned.

The bundle has not been deployed with these two jobs. A local Spark session with Delta Lake
runs them end to end in the CI (`defect_clustering/tests/test_databricks_spark.py`), on an
OBT created with `create_table` and seeded by `seed_obt`, a severity write-back included.
That test covers neither Unity Catalog nor a serverless worker's access to the repository's
files.

## 8. Delta history → screenshot #3
In a SQL cell or notebook:
```sql
DESCRIBE HISTORY steeldefect.obt_segmentations;
```
Screenshot the operations column (`WRITE`, `MERGE`, `OPTIMIZE`). This shows that the
severity `MERGE` and the Z-ORDER maintenance pass are real; the stand-in ingest is a
plain append, so it does not demonstrate idempotent ingestion. → **figure 3**.

## 9. Keep the screenshots
Keep the three PNGs with the deployment notes, captioned as a deployment on
calibrated-synthetic data (Jobs graph, MLflow registry, Delta history), not as
production results.

---

## Run a drift check (on demand)
```bash
databricks bundle run steeldefect_drift_check -t dev --params \
  reference_campaign=campaign-2026-Q1,current_campaign=campaign-2026-Q2,dry_run=true
```
The job checks one campaign of the OBT against a reference with the calibrated test of
`steeldefect_monitoring` (whole coils permuted), and records the check in
`steeldefect.drift_checks`. Run it with `dry_run=true` first: it reports the coils and rows it
would compare and records nothing. Then run it once, without `dry_run`, when the campaign
is complete: the job refuses a second check of the same pair, in either order. Run the checks
from one target only, since the dev and prod deployments share the tables. The seeded demo
OBT cannot be checked: every seeded coil falls in one campaign, and no row names its
embedding model, so the job refuses it.

---

## Caveats (keep it honest)
- **Data is synthetic.** The screenshots prove the platform *runs and is
  deployable*, not any production metric. Say so wherever the screenshots are shown.
- **The seed, registry demo and daily OBT jobs run stand-in notebooks.** On the
  serverless workspace used, reading workspace `.py` files failed with
  `409 BlobCustomerSpecifiedEncryptionMismatch`, so the 6 tasks of these jobs run
  simplified, self-contained notebooks (`databricks/notebooks/seed_notebook.py`, `nb_*.py`): for example a
  least-squares severity model with a fixed band instead of XGBoost + CQR, an append
  of a fixed synthetic batch instead of a `MERGE` at ingest, and a registry step with
  no A/B test. The AL, A/B decision, drift check, regroup, SSL and flatness jobs call the tested
  package through `steeldefect_platform/run_task.py`, which also imports workspace `.py`
  files, so they are exposed to the same error on that workspace.
- **`segmenter_train`** is intentionally not in the bundle (external GPU training) —
  documented in `databricks.yml`. `online_regroup` used to be left out as a continuous
  stream; it now runs hourly and stops once it has processed what arrived.
- **State files**: `.gitignore` already excludes `.databricks/` and `*.tfstate*`, the
  local deploy state the bundle writes.

---

## Operations (observe · respond · recover)

The data-quality gate, dead-letter table, dispatcher traceback and idempotent `MERGE`
below belong to the tested package (`steeldefect_platform/ingestion.py`,
`run_task.py`). The bundle's stand-in daily job has none of them: its `databricks/notebooks/nb_ingest.py`
appends a fixed synthetic batch, so re-running it duplicates rows.

### SLOs & what to monitor
| Signal | Target / SLO | Where |
|---|---|---|
| OBT freshness | rows landed within 1 h of the edge push | `DESCRIBE HISTORY steeldefect.obt_segmentations` (last `MERGE`) |
| Data quality | dead-letter rate < **2 %** per batch (ingestion gate) | `steeldefect.obt_segmentations_deadletter`; the gate raises above 2 % |
| Drift | one check per closed campaign; an alarm is `drift = true` (p <= alpha, whole coils permuted) and triggers nothing | `steeldefect.drift_checks` (and the run's output); no notification is sent on an alarm |
| Job success | scheduled jobs green; ≤ 2 auto-retries | Workflows run history (per-task `max_retries`) |
| Model serving | `@champion` alias resolves for every served model | MLflow Models page |

Every job has `email_notifications.on_failure`; the critical `ingest` / `severity_score`
tasks auto-retry (`max_retries: 2`). The ingestion **data-quality gate** fails loudly
(rejects → dead-letter table) rather than silently dropping rows.

### Incident response
| Symptom | First check | Action |
|---|---|---|
| Job task failed | run logs (the dispatcher logs a full traceback) | rely on auto-retry; if persistent, fix + re-run the single task |
| DQ gate raised (`data-quality gate failed`) | `steeldefect.obt_segmentations_deadletter` (`_dq_reason`) | fix the upstream landing schema/feed; re-ingest (MERGE is idempotent) |
| Drift alarm (`drift = true`) | the row's `job_json` (counts, each campaign's lines, grades and dates, the effect sizes), and the coils and rows compared in `steeldefect.drift_check_coils` and `steeldefect.drift_check_rows` for its `run_id` | a person decides; first ask whether the campaigns differ in products, grades or schedule, which the check counts as drift; retraining (`segmenter_train`, external, then the A/B gate) is a decision, never automatic |
| Drift check refused: `already checked by run …` | the earlier row in `steeldefect.drift_checks` | none: one check per campaign pair, in either order; check the next campaign |
| Drift check refused: coils that `were current coils, drawn or not, of a recorded check`, or `already compared these coils the other way round` | `steeldefect.drift_check_coils` of the run named | none: a campaign is checked once, whatever its name |
| Drift check refused: `an earlier attempt of run … recorded other coils or rows` | the failed attempt's rows in `steeldefect.drift_check_coils` (they join no check and count for nothing) | the data changed since that attempt: start a new run instead of repairing it |
| Drift check refused: too few complete coils, several models, provenance, or a campaign that changed while it was read | the counts in the message (coils excluded: rows outside the campaign, of another model, without a vector) | complete the campaign's embeddings, give `embedding_model_uri`, fix `source_version`, or run again; nothing was recorded |
| A/B decision raised `@champion of … is v…, but the slice was scored by v…`, or a registry error, before any row | the MLflow Models page | nothing was recorded: fix the registry or the model name, or score a slice with the current champion, and run again |
| A/B decision kept A, `conclusion = invalid_input` | the `valid_input` reason in the decision row's `verdict_json` | fix the slice or the training manifests and run again: invalid input does not count as a decision |
| A/B decision failed: `promote_B was not applied` | the decision's two rows in `steeldefect.ab_decisions` (`promotion_status`, `promotion_detail`) | `refused`: `@champion` moved during the run; compare B with the new champion on a new slice. `failed`: a registry error, and `promotion_detail` says what `@champion` reads; once the registry is back, run the same decision again: it finishes the promotion, or records `refused` |
| A/B decision failed: `promote_B may have been applied (unknown)` | `promotion_detail`, then `@champion` in the MLflow Models page | a registry error, and the alias could not be read back: B may or may not be the champion; run the same decision again: it reads the alias and finishes, or records, the promotion |
| A/B decision raised `already has a decision on this slice` | the earlier decision's rows | none: one decision per challenger per slice; a new decision of this challenger needs a new `eval_dataset_id`, and images and coils that none of its earlier decisions used |
| Streaming stalled | the checkpoint dir + stream status | restart the stream; Delta checkpoint resumes exactly-once |
| Flatness assignment raised `@champion of … is not set` | the model's versions and their runs | nothing was read or written: serve a version by hand (above), then run again |
| Flatness job raised `… coils failed to extract` / `… could not be assigned` | `extraction_error` in `coil_features` / `error` in `cluster_assignments` for the run's `assigned_at` | fix the landing feed or the served version; the rows stay, marked, and a corrupted coil never counts as data |
| Regroup assignment raised `… rows could not be assigned` | `error` in `defect_regrouping` for the run's `created_ts` (a CNN vector of the wrong length, a missing descriptor) | fix the OBT feed or the served version; the rows stay, marked |

### Rollback
- **Model**: re-point the alias to the previous version —
  `MlflowClient().set_registered_model_alias("main.steeldefect.steeldefect_segmenter", "champion", <prev>)`
  (in the package, the A/B gate's `keep_A` is the *forward* safeguard; this is the
  *backward* one). The same write rolls the flatness and regrouping models back; the
  assignments made by the abandoned version stay in `cluster_assignments` or
  `defect_regrouping`, under their version.
- **Data**: Delta time-travel — `RESTORE TABLE steeldefect.obt_segmentations TO VERSION AS OF <n>`,
  possible while that version's data files survive `VACUUM` (7 days by default; the
  log keeps 30 days).
- **Deployment**: redeploy the previous bundle revision —
  `databricks bundle deploy -t prod --var="service_principal=<application-id>"` from the
  prior commit; the jobs are declarative (serverless, no clusters), so the rollback is
  the diff.

```
