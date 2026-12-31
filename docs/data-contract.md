# The data contract, and the data that is generated

The pipelines ([P1 to P4 and the others](status.md)) are being joined into one inspection loop that
exchanges rows under a single contract (`steeldefect_platform/contract.py`). The contract's entities
are coils, images placed on their coils, defects (the OBT, the *One Big Table*
`steeldefect.obt_segmentations`), labels (appended, never updated) and drift
checks, beside the tables of the A/B gate. Most tables have a key
(`contract.KEYS`). Where a table has the column, a row names its source (`source_version`) and
the run that wrote it (`run_id`, which the seeded OBT leaves empty). Six invariants hold after a run.
`contract.violations(store)` lists any that does not, but for determinism, which takes two runs:

- **keys**: no key is shared or left partly NULL, and an image points to a coil of the
  store, a defect to an image and to that image's coil, a label to an image;
- **one embedding space per read**: a read returns the vectors of one model, all of that
  model's dimension, and every stored vector belongs to a defect that names that model and
  dimension;
- **provenance**: every row of a table that has a `source_version` fills it, and outside
  production none carries the production prefix (the active-learning candidates, the A/B slices,
  training manifests and decisions, the regrouping, a cutting plan's pieces and defects, and a drift
  check's coils and rows have no such column);
- **no label leakage**: no image or coil of an evaluation slice is in a training manifest,
  nor any image of the test or of the A/B subset, and only the modules listed in
  `LABEL_READERS` name the labels table (a test reads the code);
- **determinism**: `contract.checksums` digests each table without its volatile columns
  (write times, random ids), and two runs with the same seed and the same library versions give the
  same digests;
- **plans**: a coil has at most one plan in a run, the pieces of a cutting plan tile its coil and
  add up to its value, every defect of a coil that the
  [decision step](inspection-loop.md#the-decision-step) planned lies in the piece that its row
  names, a piece states the worst severity of its defects, the store says which images taught that
  step's severity model, and no coil of the test has a plan.

The stores (Spark and Delta on Databricks, SQLite and Parquet on a laptop and in the CI), the CI's
fixture, the coil simulator and the inspection loop are described in
[inspection-loop.md](inspection-loop.md). The loop's experiment, H6, is with the
[results on NEU-DET](results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop).

## The data that is generated

No plant data is used in this repository. The synthetic data is **calibrated-synthetic**:
generated to mimic the inspection system, not sampled from plant data. The OBT rows follow
its schema and dimensions, but the defect names differ between generators: the OBT seeders
and P2 each use 28 groups, 19 of them shared, and the P1 and P4 images use 10 of the P2
groups plus `clean`. Some generators also follow the class imbalance documented for the
real inspection stream, and the flatness pipeline has its own generator of coil flatness
profiles. Every table that these generators write carries `source_version = "synthetic-cal-v1"`:
the OBT rows, the P4 pools, the metadata of the P1 images and of the P2 set, the three
tables of P3, the flatness metadata and the demo predictions of P1's A/B step
(`steeldefect_active_learning/data/demo_ab_predictions.csv`); a test checks that every
generator and every script that writes OBT rows uses the same value. An augmented P1
image carries the tag when every image it is made from does, and none otherwise: it never
takes a plant tag from its sources, since a blend of plant images was never in a plant.
Runs on this data validate the *architecture and methods*, not production numbers; a
production feed would carry `steeldefect-prod-*`. The coil simulator's rows carry
`neu-det-v1+sim-coil-v1`: the NEU-DET images and labels are real, the coils, positions, true
severities and scrap bands are simulated (its flatness profiles keep `synthetic-cal-v1`). The rows
of the CI's fixture carry `ci-fixture`, and so do the OBT rows and the champion moves of the loop
when it runs on synthetic vectors ([inspection-loop.md](inspection-loop.md#the-loop)).

The synthetic data that P2, P3 and P4 generate on a first run is reused by the next
runs only if it was generated with the same parameters, the same generating code, the
same Python and platform, and the same versions of the libraries that draw it, as
imported by the process that drew it. Otherwise it is generated again. NumPy promises the same
draws for a seed only on the same build, and two builds of one version on one platform
are not told apart.
