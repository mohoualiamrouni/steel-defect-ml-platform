# Status: what each part does, and its known limits

This repository holds coordinated machine learning pipelines written for one shared Azure
Databricks / Delta Lake platform (the *One Big Table*, `steeldefect.obt_segmentations`), designed
around an in-line steel surface inspection system. Building on its output (a 960-d CNN embedding
and 24 morphology features per defect), they provide an active-learning loop with an A/B
promotion gate, a data-driven defect taxonomy and an optimized cutting plan. A
self-supervised core learns from the defect image crops themselves to detect novel defect
families, and a separate pipeline groups coils into flatness families from their flatness
profiles.

| Pipeline | What it does | Code |
|---|---|---|
| **P1: Active learning and A/B** | select the most informative images to label; decide model promotion with a paired, fail-closed statistical gate (`ab_testing/promotion.py`), which the CLI pipeline runs and reports (`ab_decision.json`, and the cover of the PDF report) on labelled predictions such as the demo set (with model checkpoints its A/B step does not read the images' labels yet, so the gate keeps A); the Databricks bundle declares an A/B decision job that runs it on a frozen slice and moves `@champion` only if it still points at the model B was compared with (not deployed yet; no task of the bundle writes the slice it reads: in this repository only the inspection loop and the CI fixture write one, each in a store of its own) | `steeldefect_active_learning/` |
| **P2: Defect regrouping** | fuse CNN and morphology features, discover defect families (mini-batch k-means by default; GMM, HDBSCAN, DP-GMM and a lightweight DeepDPM re-implementation as options); a run fits on a stratified subsample, then assigns every image through the transforms fitted on it; on Databricks, a release job registers a model version from the OBT and an hourly job assigns the new rows with the version `@champion` points at | `defect_clustering/` |
| **P3: Datamining and cutting** | severity regression (XGBoost with conformalized quantile regression), then a guillotine cutting-plan optimizer | `datamining/` |
| **P4: Self-supervised core** | self-supervised contrastive encoder (SimCLR / NT-Xent; an optional SimSiam comparison is off by default), open-set detection, generalized category discovery, continual NCM | `steeldefect_ssl/` |
| **Flatness clustering** | coil flatness profiles: statistical and ROCKET / MiniRocket features, k-means clustering (GMM, HDBSCAN and others as options); three Databricks jobs extract the features, train and register a model version, and assign new coils with the version the `@champion` alias points at, which only a person moves | `flatness_clustering/` |
| **Platform** | OBT schema, jobs DAG, MLflow registry, ingestion, a drift check of one campaign against a reference | `steeldefect_platform/`, `databricks.yml` |
| **[Inspection loop](inspection-loop.md#the-loop)** | the loop's perception (a frozen DINOv2 backbone and a calibrated head), the coil simulator that places NEU-DET's images on simulated coils, and the loop itself: annotation oracle, TypiClust, training node, A/B gate, champion moves | `steeldefect_perception/`, `steeldefect_simulator/`, `steeldefect_loop/` |
| **[Cutting decision](inspection-loop.md#the-cutting-decision-and-its-regret)** | from a head's class probabilities to the cutting plan of a coil, and what that plan loses to the best one under the coil simulator (the cutting regret: a pilot on the pool, then H9 on the test) | `steeldefect_decision/` |
| **[Serving](serving.md)** | the perception model exported to ONNX and served with ONNX Runtime: an inference API, a batch mode and a container | `steeldefect_serving/` |
| **[Monitoring](monitoring.md)** | a drift test that permutes whole coils, and novelty scores for a defect class the head never saw | `steeldefect_monitoring/` |

## What was run, and where

The repository implements MLOps patterns used in production systems (idempotent MERGE
ingestion with dead-letter and data-quality gate, jobs DAG, MLflow alias-based registry,
a drift check, A/B gate, serverless Databricks bundle, CI), validated on synthetic data
and on CPU. In the Databricks bundle, the seed, registry demo and daily OBT tasks (6 of
17) run simplified stand-in notebooks rather than the tested package (the registry demo
only registers two model versions and runs no A/B test); the header of `databricks.yml`
explains why. The A/B decision job runs the tested gate; it has not been deployed, and
no task of the bundle writes the evaluation slice or the training manifests it reads (the inspection
loop writes them for its own heads and calls the same job; the CI fixture writes synthetic ones, to
run the job on the local store and on Delta).
The drift check, flatness, defect-regrouping and active-learning pool-build jobs run the
tested package too, as does P3's cutting-plan job, which the demo notebook runs (the daily
`cutting_plan` task is a stand-in that writes a severity summary to a table of its own,
`steeldefect.coil_severity_summary`). None of them has been deployed; the CI runs them on
a local Spark session with Delta Lake, against tables created from their DDL.
At-scale Spark/Delta runs, real-data and GPU training, Unity Catalog governance and live
dashboards are the next steps.

The A/B promotion gate assumes what it cannot check: the images of the evaluation slice
are independent (one image per coil, or a cluster column with one image per cluster), the
labels of the images on which A and B disagree were checked without seeing the model
outputs, the slice was fixed before the models were scored, and `class_prior` describes
the deployment stream. The shipped `class_prior` is the calibrated-synthetic prior of the
P1 image generator, not plant data. The decision job checks part of this before the gate
runs: one image per coil, one sampling frame, a slice scored by the two versions
compared, no image or coil of the slice in either version's training manifest, and one
decision per challenger per slice (a run on invalid input does not count).

## Known limitations, not fixed yet

- The bundle's jobs run on serverless environment version 2, whose base ships numpy 1.23.5
  and pandas 1.5.3 (Databricks' notes for that version), below the floors of
  `requirements.txt` (numpy 1.24, pandas 2.0); the environments do not raise them. The
  jobs have not run on these versions, and the CI does not test them.
- P1's pool-build job selects with what the OBT holds, the inspection embedding and the
  on-line classifier's confidence, so it runs only the methods that need nothing more
  (`typiclust`, `coreset`, `stratified`, `sensitivity`, `similar_submodular`); `auto` runs
  `stratified` where its phase would call for BADGE or SIMILAR. A defect without an
  on-line confidence stays out of the pool, and the job prints how many did.
- The BALD family (`bald`, `mc_entropy`, `batchbald`) samples the model with MC dropout,
  which approximates the posterior of a network trained with dropout. `model_a.dropout`
  adds the layer before the classification head of P1's ResNets and DenseNet, and the
  configuration refuses these methods without it. Nothing can check that a checkpoint
  was trained with it, and the repository ships none.
- The P1 command line does not run `ddu`, the ensembles, `cal` or `similar`: they need
  labeled images or several models, which it does not have. The configuration refuses
  them when it loads, with the function to call.
- P3's cuts are free by default (`cut_cost` in its configuration, `--cut-cost` on its command
  line): a plan makes every cut that raises its pieces' value, however little, and its value
  leaves out what these cuts would cost. The repository has no measured cost of a cut.
- The drift check cannot run on the seeded demo: its OBT puts every coil in one campaign and
  records no embedding model (`cnn_model_uri`), so the job refuses it. Only the inspection
  loop, on its simulated campaigns, writes a campaign and a model URI together.

The P1 command-line run of the pipeline active learner is one labeling cycle per run: it
keeps its state between runs, and its stage weights move only after the stages were
retrained (their checkpoints changed); P1's
[third notebook](../steeldefect_active_learning/notebooks/03_pipeline_al_demo.ipynb) runs the whole
loop, retraining included.

## Layout

```text
steeldefect_active_learning/  P1   defect_clustering/  P2   datamining/  P3
steeldefect_ssl/              P4   flatness_clustering/     coil flatness clustering
steeldefect_platform/  OBT schema, data contract and stores, jobs DAG, MLflow registry,
                       ingestion, drift, tests
steeldefect_perception/  frozen DINOv2 backbone, calibrated head, H5 and H5-G analyses; what the
                       files of two strip sets hold (strips.py), the photographs behind
                       NEU-DET's images (photographs.py), their lists (manifest/), and what
                       other sets' images teach about a defect (outside.py, for H10)
steeldefect_simulator/   near-duplicate search, frozen split and coil layouts on NEU-DET
steeldefect_loop/        the loop: oracle, TypiClust, training node, gate, champion moves
steeldefect_decision/    from class probabilities to cutting plans, the cutting regret, and the
                       case file and draft of a complaint
steeldefect_serving/     ONNX export, ONNX Runtime API and batch mode, container's checks
steeldefect_monitoring/  drift test permuting whole coils, novelty scores
Dockerfile             the serving container (runtime only, model mounted read-only)
databricks.yml         Databricks Asset Bundle (serverless jobs and schedules)
experiments/neu/       the runners of the NEU-DET runs: P1 and P2, H5 to H9 with H9's
                       pilot, the served model
results/neu/           their summaries, tracked; checks/: the calibration records
experiments/strips/    the audit of two other public sets of strip images, and H10
results/strips/        their summaries, tracked
docs/                  this page, the quickstart, the data contract, the results on NEU-DET, the
                       photographs behind its images, the two strip sets, the loop, the simulator's
                       rules, serving, its model card, monitoring, the deploy runbook
docs/protocols/        the pre-registered protocols, their files and their readings
docs/provenance/       moves.json: the move of the NEU-DET files out of the root
databricks/notebooks/  the bundle's stand-in notebooks
scripts/               the headline figures
```
