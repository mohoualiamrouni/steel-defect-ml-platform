# The data contract, the stores, the coil simulator and the inspection loop

The README gives the contract's five invariants and the loop's experiment, H6. This file holds the
rest.

The pipelines are being joined into one inspection loop that exchanges rows under a single
contract (`steeldefect_platform/contract.py`). The contract's entities are coils, images
placed on their coils, defects (the OBT), labels (appended, never updated) and drift
checks, beside the tables of the A/B gate. Each table has a key, and every derived row
names its source (`source_version`) and the run that wrote it (`run_id`). Five
invariants hold after a run, and `contract.violations(store)` lists any that does not:

- **keys**: no key is shared or left partly NULL, and an image points to a coil of the
  store, a defect to an image and to that image's coil, a label to an image;
- **one embedding space per read**: a read returns the vectors of one model, all of that
  model's dimension, and every stored vector belongs to a defect that names that model and
  dimension;
- **provenance**: every row fills `source_version`, and outside production none carries
  the production prefix;
- **no label leakage**: no image or coil of an evaluation slice is in a training manifest,
  nor any image of the test or of the A/B subset, and only the modules listed in
  `LABEL_READERS` name the labels table (a test reads the code);
- **determinism**: `contract.checksums` digests each table without its volatile columns
  (write times, random ids), and two runs with the same seed give the same digests.

The jobs reach the tables through one storage interface (`steeldefect_platform/storage.py`)
with two implementations: Spark and Delta on Databricks, SQLite and Parquet on a laptop and
in the CI. A job appends rows, merges them by key, or updates some of their columns by key.
The SQLite store checks each value against its column's type, as Spark checks a DataFrame
against its schema, and keeps embeddings in Parquet, one file per model. A job's
SQL is written once and runs on both, with named parameters (`:name`).
`steeldefect_platform/fixture.py` writes a small seeded run (`source_version` `ci-fixture`):
coils split into training, validation and test coils, images, defects with embeddings,
labels, two training manifests and an evaluation slice of one image per test coil. The CI
runs the A/B decision job on that run twice: on SQLite in the `test` job, and on Delta in
the `spark` job. The contract holds after both runs.

So far the A/B decision job, the drift check and the loop (below) go through the store; the
other jobs still take a SparkSession. The perception is built (`steeldefect_perception`: the frozen DINOv2
backbone with its checked weights, the calibrated head, its registered model
`steeldefect_perception`; the OBT names the head in `classifier_model_version`), and
compared on NEU-DET in the README.

The coil simulator is built (`steeldefect_simulator`). It places NEU-DET's images on
simulated coils, with three degrees of class mixing within a coil (Dirichlet concentration
α = 0.1, 1, 10). Each image gets a true severity from a declared rule: a base per class times
0.5 + 0.8 × the area of its annotated boxes, plus noise and rare outliers, raised in a scrap
band. Each coil gets a flatness profile. The near-duplicate groups that the simulator's search found (the README), not images,
are split into the pool, the A/B slice and the test (180, 60 and 60 images per class) and
placed on coils, so that no group and no coil spans two subsets. The A/B gate scores one image
per group: 188 independent images instead of 360. The split and the three layouts are frozen in
a manifest (`steeldefect_simulator/manifest/`: file names, digests and numbers, no pixel). Images
get opaque ids and content-addressed URIs, which say nothing of the class. The simulator's truth
(true severities, coil composition, flatness) goes to three contract tables that only listed
modules may read, as the labels. A test builds the manifest again from NEU-DET byte for byte,
and each layout writes the contract's tables with the checksums it records, in the CI too.

**The loop** (`steeldefect_loop`) runs these pieces together, cycle after cycle, on one store
and one MLflow registry. At cycle 0 an annotation oracle labels one pool image of each class,
drawn at random; the training node fits the perception head on their stored embeddings,
registers it as `steeldefect_perception` with its training manifest, and `@champion` is set
on it by compare-and-set. Then, at each cycle:

1. the champion, the version the run left at `@champion`, loaded from the registry, writes its
   predictions into the OBT (`defect_type`, `steeldefect_class_conf`,
   `classifier_model_version`);
2. a strategy picks a batch of pool images (`al_candidates`);
3. the oracle labels them;
4. a challenger is trained on every label the run acquired, and registered with its manifest;
5. champion and challenger, both loaded from the registry, score the A/B slice's 188 scored
   images;
6. the A/B decision job, the one the bundle runs, decides, and moves `@champion` on
   promote_B.

Two strategies are built: TypiClust, which clusters the pool's stored embeddings again at
every round as its paper does (Hacohen et al., 2022; `steeldefect_loop/selection.py` lists
where it follows the paper and where its official code; P1's version picks once), and uniform
draws, nested from one round to the next. Only the oracle and the training node read
`steeldefect.labels`; the gate reads the slice's labels, which the oracle gives. The oracle
labels pool images only, each once: no test image is labeled, scored by the gate or written
to a manifest. Every cycle's decision is taken on the same 188 images: the gate's level covers
one decision, not the several decisions of a run, and an experiment's protocol has to count
them.

A rollback moves `@champion` back, by the same compare-and-set, to a version that held it
earlier in the run, and only if the alias still points where the run left it; a cycle checks
that too. MLflow cannot make a compare-and-set atomic (it reads, then writes, then reads back).
The first champion and each rollback are recorded in a contract table of their own
(`champion_moves`) before the registry is called, then given their outcome. A run needs a store
and a registry of its own: it refuses a store that holds labels or another run's rows, and a
registry that holds its model. It has no resume: a step that fails ends the run, which is run
again elsewhere. The loop calls its steps directly; it is not a task of the jobs DAG yet.

`python -m steeldefect_loop FOLDER` runs the loop on the manifest's real split, groups and
coils, with synthetic vectors in place of DINOv2's (`steeldefect_loop/ci_embeddings.py`):
nothing to download. Its OBT rows and champion moves are marked `ci-fixture`, and its heads are
registered as `steeldefect_perception_ci`, never under the real head's name. The CI runs it on
SQLite and on Delta: a promotion, a scripted rollback, refusals, and, with the same library
versions, the same checksums for the same seed (a decision row records the gate configuration
by its path in the checkout and its SHA-256). The gate's configuration there
(`steeldefect_loop/gate_ci.yaml`) is for the CI only: planned for 122 of the 188 images, with a
per-class margin of 0.25 (0.05 in the shipped configuration), so that a class of 17 images can
pass.

The cutting regret is not built yet.
