# Quickstart

The [README](../README.md#try-it) gives the commands of the inspection loop, of its cutting plans and
of the case file of a complaint; [inspection-loop.md](inspection-loop.md) says what each one does. The
runs on NEU-DET need its images: [where to get them and where to put
them](results-neu.md#the-images-where-to-get-them-and-where-to-put-them). With them,
`python experiments/neu/run_neu_p1p2.py` runs P1 and P2 again (22 minutes) and
`python experiments/neu/run_perception_neu.py` H5, each over its tracked summary (`git restore` puts
it back). H5-G's runner, `run_perception_neu_groups.py`, starts again too, from the embeddings that
H5's leaves, once H5's tracked summary is back. The runners of H6 to H10 do not start again in a
clone, which holds their results; [protocols/README.md](protocols/README.md#commands) gives their
`--check` modes (H7's and H9's need files that a clone cannot make).

## Install

On a machine without a GPU, install the CPU build of PyTorch first, as CI does:
`pip install torch torchvision --no-deps --index-url https://download.pytorch.org/whl/cpu`.
`--no-deps` leaves what PyTorch depends on to the next command, which takes it from PyPI:
the PyTorch index serves these packages too, at versions that lag behind. Then:

```bash
pip install -r requirements.txt pytest   # core ML deps (pyspark/delta come from the Databricks Runtime)
pytest -q                                # tests of every package, about 25 minutes in the CI; those marked e2e run whole pipelines (-m "not e2e" skips them)
python -m steeldefect_platform.demo_industrialization
```

`requirements.txt` sets minimum versions, so these commands install the newest release of
each package. [`requirements-lock.txt`](../requirements-lock.txt) gives exact versions, every
dependency included, that CI installs and tests together. To install those instead, hold
both commands to it:

```bash
pip install torch torchvision --no-deps --index-url https://download.pytorch.org/whl/cpu -c requirements-lock.txt
pip install -r requirements.txt pytest -c requirements-lock.txt
```

On Linux the lock goes with the CPU build of PyTorch only; the header of the file says why. On
macOS, not tried here, XGBoost also needs the OpenMP runtime: `brew install libomp`.

The last command of the first block replays the platform's operational guarantees on synthetic data:
data-quality gate and dead-letter, idempotent ingest (Delta MERGE semantics emulated
in memory), drift detection (MMD, ADWIN), MLflow promotion and rollback against a local
registry, and the jobs DAG ordering. No Databricks workspace and no GPU are needed.

## The other pipelines

Each pipeline also runs from the repository root, on synthetic data that it generates,
or that one command generates first, and writes its outputs under its package's
`outputs/` folder. The times were measured from a fresh checkout, on a 12-core ARM64
laptop CPU with Python 3.12 and no GPU; the platform demo above took 2.5 minutes. P1 to P4 are the
pipelines of [status.md](status.md); the README's P1 and P2 are what the methods of the first two
gave on NEU-DET's images (`experiments/neu/run_neu_p1p2.py`).

| Pipeline | Commands | Time |
|---|---|---|
| P1: active learning | `python -m steeldefect_active_learning.data.generate_sample_data --output_dir steeldefect_active_learning/data/sample_images`, then `python -m steeldefect_active_learning.pipeline.main_pipeline` | 1 + 3 min |
| P2: defect regrouping | `python -m defect_clustering.pipeline.train_pipeline` | 47 min |
| P3: severity and cutting | `python -m datamining.pipeline.run_pipeline` | 2 min |
| P4: self-supervised encoder | `python -m steeldefect_ssl.pipeline.run_pipeline` | 3 min |
| Flatness | `python flatness_clustering/data/generate_flatness_data.py`, then `python -m flatness_clustering.pipeline.train_pipeline` | 1 + 4 min |

- **P2** generates 19,998 images on its first run and fits on a stratified subsample of
  8,000. About 8 minutes go to the morphology descriptors of every mask, which are cached
  for the next runs. About 30 go to the group analysis and the bootstrap of H2 (the fusion against
  the embedding alone), which fits its clusterings again on each resample. With
  `--subsample-n 2000`, a run takes about 15 minutes once the descriptors are cached.
- **P4**'s default is a 5-epoch smoke run. The pipeline runs end to end, but at that length
  its open-set checks fail: AUROC 0.65 with the energy scorer, against a target of 0.85,
  and none of the 3 novel families recovered. `--full` trains properly; its configuration
  file estimates 4.6 hours on the CPU it was written for.
- **P1** reads its images from `steeldefect_active_learning/data/sample_images`. The
  generator's own default folder is relative to the current one, hence `--output_dir`.

To deploy on Databricks, see [deploy-runbook.md](deploy-runbook.md)
(`databricks bundle validate / deploy / run`).

## What the CI runs

The CI (`.github/workflows/ci.yml`) runs on
every pull request, on every push to main and every Monday. The job `test` runs a syntax
check and the test suites with the newest release of each dependency, the CPU builds of
torch and torchvision from the PyTorch index and everything else from PyPI, and prints the
versions it resolved. The job `locked` runs the same suites with the exact versions of
`requirements-lock.txt`, whose header names the run of `test` they come from, and checks
that the installed versions are the lock's and no other. When `test` fails and `locked`
passes, the cause is a new upstream release; the Monday run shows one even without a push.
The job `spark` runs the Databricks jobs of the flatness and P2 pipelines, P1's pool build,
P3's cutting plan, P4's write of novelty candidates, the data contract's Spark store
with the A/B decision job on its CI fixture, the loop with its decision step, and the drift check,
on a local Spark session with Delta Lake
(pyspark 3.5.5 and delta-spark 3.2.1, pinned because pyspark 3.5.6 and later break Delta's
table overwrite).
The job `docker` builds the serving container and checks it with a stand-in model
([serving.md](serving.md)). A fifth job executes the six notebooks, on Mondays and on demand. GitHub
disables scheduled workflows in a public repository after 60 days without activity.

## Notebooks

Six notebooks walk through the methods on synthetic data. Each is executed from start to
finish, with its outputs saved in the file, and a weekly CI job runs them again.

| Notebook | What it shows |
|---|---|
| [`flatness_clustering/notebooks/01_flatness_eda.ipynb`](../flatness_clustering/notebooks/01_flatness_eda.ipynb) | the synthetic flatness profiles and the 1,105 features extracted from them |
| [`flatness_clustering/notebooks/02_clustering_demo.ipynb`](../flatness_clustering/notebooks/02_clustering_demo.ipynb) | the training, step by step: internal metrics over k, four algorithms compared, k-means with k = 14, scores against the generator's classes, t-SNE, soft assignment of new coils |
| [`flatness_clustering/notebooks/03_databricks_demo.ipynb`](../flatness_clustering/notebooks/03_databricks_demo.ipynb) | the code of the three Databricks jobs, run with a pandas stand-in for Spark and a local MLflow registry: features, a registered version, the alias set by hand, the assignment of new coils (the CI job `spark` runs the jobs on a real Spark session with Delta Lake) |
| [`steeldefect_active_learning/notebooks/01_active_learning_demo.ipynb`](../steeldefect_active_learning/notebooks/01_active_learning_demo.ipynb) | one round of active learning: a ResNet-18 trained on a small labelled seed, uncertainty scores, clustered embeddings, the budget spread over the clusters |
| [`steeldefect_active_learning/notebooks/02_ab_testing_demo.ipynb`](../steeldefect_active_learning/notebooks/02_ab_testing_demo.ipynb) | two models on the same images, how they differ, and the paired promotion gate's decision |
| [`steeldefect_active_learning/notebooks/03_pipeline_al_demo.ipynb`](../steeldefect_active_learning/notebooks/03_pipeline_al_demo.ipynb) | active learning for a detection-then-classification pipeline (Roth & Small, AAAI 2008), with both models retrained every round |
