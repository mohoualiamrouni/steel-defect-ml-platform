# Serving the perception model: parity and latency protocol

Committed with its code (`steeldefect_serving/`, `run_serving_neu.py`, `run_serving_latency.py`)
and their tests, and pushed, before the served model was packaged from NEU-DET and before any
measurement on NEU-DET's images. The text above "Notes after the run" is the protocol: the
summaries record its SHA-256, and a test checks it. A change made after a result is said so in
the report.

## Why

The design document's row 28: export the perception model to ONNX, serve it through a local
inference API and a container, with the largest absolute difference between ONNX and PyTorch
below 1e-4 on the embeddings, and the CPU latency measured and published. This is engineering,
not an evaluation: no test image is read, no model is chosen on a result, and the served model's
quality is H6's, carried over only if the checks below say that the served model computes what
H6's head computed.

## Known when this was written

- H6's protocol, results and tracked summary: the run "TypiClust, seed 0" promoted version 2 at
  cycle 1 and kept it at cycles 2 to 4; H6's mean macro-F1 over 20 seeds.
- The design review of this pull request, on synthetic inputs and no NEU-DET image: an export
  of the real DINOv2 weights within 8.3e-7 of PyTorch; on this laptop, ONNX Runtime at 110 to
  150 ms for one image with spin-waiting off, 650 to 870 ms with it on.
- The CI's stand-in model and its parity (within 2.5e-7).
- During the code review, a reviewer opened H6's saved test predictions to check their shapes,
  seed order and versions (no score was computed), and read H6's registry (its champion is
  version 2, of temperature 0.860, on 17 labels).

No NEU-DET image has gone through the exported model, and no latency was measured on the
packaged model.

## The served model

- The backbone: DINOv2 ViT-S/14 (`steeldefect_perception.backbones.Dinov2Backbone`, its weights
  checked by SHA-256), exported with the L2 normalisation of the store.
- The head: the `@champion` of H6's run "TypiClust, seed 0", the head the loop's A/B gate left
  in service at the end of that run. Seed 0 is fixed here, before any export; no other run's
  head is packaged. That head is version 2 of the run's registry (17 labels; the gate kept it
  over versions 3 to 5).
- `run_serving_neu.py` does not read H6's registry to get it: it runs that loop again (strategy
  TypiClust, seed 0, H6's schedule and gate, on the DINOv2 cache H6 read, its SHA-256 checked,
  in one thread as H6 ran), in a store and registry of its own, scoring the pool and the A/B
  subset and no test image. Before, every module H6's process loaded and the gate's
  configuration must have the SHA-256 that H6's summary records (the lock aside: this pull
  request adds lines to it, and the versions the run uses are checked against it). The run must
  give, cycle by cycle, the training images and the gate's decisions that H6's summary records
  for that run, and the same champion version; otherwise it stops. When H6's local registry is
  present, a copy of its database is opened, H6's version 2 is loaded, and its scaler,
  coefficients, intercepts, classes, temperature and number of labels must equal the rebuilt
  head's exactly; the SHA-256 of H6's database must be the same before and after. The served
  head is the rebuilt one.
- Class names: `steeldefect_loop.world.NEU_CLASSES`, which must equal the oracle's (the sorted
  class folders); and the head, applied to the embeddings of its own 17 training images, must
  name each with the manifest's class: served names permuted against the training labels
  would fail. (The labels table is not read: the data contract keeps it to the oracle and the
  training node.)

## Parity (criteria)

On the 1,080 pool images of NEU-DET's manifest, each file's SHA-256 checked against the
manifest, through `ServedModel` with the session configuration of the service:

1. **Embeddings.** ONNX Runtime against PyTorch (the backbone in PyTorch, then the store's L2
   normalisation), on the same preprocessed tensors: the largest absolute difference is below
   1e-4. Reported with it: the mean absolute difference and the largest cosine distance. The
   preprocessing of the runtime must equal `Dinov2Backbone.preprocess` bit for bit on all
   1,080 images.
2. **The head.**
   - 2a, the head's graph alone: `head.onnx` and `PerceptionHead.predict_proba` on the same
     float32 embeddings (PyTorch's): the largest absolute difference is below 1e-6.
   - 2b, end to end: `head.onnx` on ONNX Runtime's embeddings against `predict_proba` on
     PyTorch's: the largest absolute difference and the number of images whose class agrees are
     reported; the criterion is that every image whose class differs has a top-two margin below
     1e-3 in PyTorch's probabilities.
3. **What the head was trained on.** The served path on the image files (the runtime's
   decoding and preprocessing, then ONNX Runtime) against the rows of the DINOv2 cache that the
   loop and H6 read, matched by the manifest's image id: the largest absolute difference is
   below 1e-4, and the served class equals the class `predict_proba` gives on the cache's row on
   every image, except where that row's top-two margin is below 1e-3.

Also reported, without a criterion: PyTorch's embeddings computed in this run against the
cache's rows (the same computation in an earlier run).

The package's four reference images (synthetic) are scored where the model is loaded; the
packaging fails if they are not reproduced (embeddings within 1e-4, probabilities within 1e-3).

All criteria pass, or the run says which failed and exits with an error. If criterion 1, 2 or
3 fails, the README claims neither the parity nor H6's quality for the served model.

## The champion, from H6's saved test predictions

No test image is read. From the test predictions H6 saved (`h6_test_predictions.npz`, its
SHA-256 checked against H6's summary), the runner reports the served head's test macro-F1, its
rank among the 20 TypiClust runs' last champions (1 plus the number of runs with a strictly
higher macro-F1, and the number of runs tied with it), and the macro-F1 of the challengers the
gate kept out (versions 3 to 5 of that run). Picking a head by these numbers would select on the
test set: none is picked; they describe the head that the rule above fixed.

## Latency

`run_serving_latency.py`, on the machine that runs it, with the model folder packaged above:

- **Environments.** The headline numbers come from a native interpreter of the machine's
  architecture (on the ARM64 laptop: CPython 3.13 for ARM64, already installed, with the lock's
  versions of ONNX Runtime, NumPy, Pillow, FastAPI, uvicorn and python-multipart; the lock's
  Python is 3.12, and no ARM64 build of 3.12 is installed). A second run in the lock's x64
  environment, emulated on ARM64, adds the comparison with PyTorch (the backbone, eager, the
  same threads); its numbers are labelled emulated.
- **Machine state.** Before every cell the runner checks the power supply and refuses to time on
  battery (`--allow-battery` times anyway and flags the file; it is not used for the published
  files), and records the CPU's current clock. It records the CPU's name, its maximum clock, the
  system's load over the second before the first cell and after the last, the number of cores.
  The served path's packages must be at the lock's versions.
- **Session configuration.** The service's: intra-op threads equal to the cores available (and
  a second configuration with one intra-op thread), one inter-op thread, sequential execution,
  no spin-waiting, all graph optimisations.
- **Cells.** Cold start (`ServedModel.load`: the SHA-256 of both files, the sessions, the
  reference images), five times, ONNX Runtime imported before; from the second load on the
  files are in the system's cache. Preprocessing per image: 200 NEU-DET pool images (JPEG,
  200 x 200) and 50 decodings of one synthetic 2-megapixel JPEG. Inference (backbone and head):
  batch 1, 10 warm-up runs then 200 timed; batch 32, 3 warm-up runs then 50 timed; in both
  thread configurations. HTTP over loopback (uvicorn in a separate process, one image per
  request, standard-library clients): 10 warm-up requests then 200 timed ones, both at the
  cell's concurrency, with 1 client and with 4, for the service's default (one request scored
  at a time, intra-op threads = cores) and for one request per core with one intra-op thread
  each. PyTorch (second environment only): batch 1 and batch 32, alternating with ONNX Runtime
  run by run (ABAB), each timed run after an untimed pause of 0.3 s (PyTorch's OpenMP threads
  keep spinning for up to 200 ms after an operation).
- **Statistics.** Per cell: the median, the 90th percentile and the minimum; the 99th
  percentile only with at least 200 runs; images per second for the batches and for HTTP.
  Every raw timing is kept in the file. The peak working set of the process that loaded the
  model and ran ONNX Runtime's batches (read before the PyTorch cells), and of each HTTP cell's
  server.
- **Files.** `outputs_serving_latency_<platform>.json` (`win-arm64`, `win-amd64`), apart from
  the parity summary, which holds no timing. Each records this protocol's SHA-256, the commit
  and whether the checkout was clean, and the model's id, which must be the one the parity
  run packaged.

No line-rate claim: the design document's non-goal stands.

## Files

Tracked: this protocol, the code and tests, `outputs_serving_neu_summary.json` (parity, the
rebuild, the champion's description, the package's digests), the latency files, and the model
card written after the run. Untracked (`steeldefect_serving/outputs/`): the model folder (its
backbone derives from the DINOv2 weights; its head is trained on NEU-DET's labels and is not
redistributed) and the rebuilt run.

## Notes after the run

- **Parity** (`run_serving_neu.py` at 361d9bd, 24 December 2026; summary
  `outputs_serving_neu_summary.json`): every criterion passed.
  - Criterion 1: largest difference 1.47e-6 (mean 1.2e-7, largest cosine distance 1.2e-7); the
    runtime's preprocessing equals `Dinov2Backbone.preprocess` on 1,080 of 1,080 images.
  - 2a: 1.0e-15. 2b: 6.5e-6, the class agrees on 1,080 of 1,080 images.
  - 3: 1.47e-6; the served class equals the class the cache's row gives on 1,080 of 1,080
    images, none of them a near tie.
  - PyTorch's embeddings computed in this run equal the cache's rows bit for bit.
- **The rebuild** reproduced H6's run: training images, decisions and versions cycle by cycle,
  champion version 2. The 45 files compared had H6's digests. H6's version 2 equals the rebuilt
  head exactly, and H6's database did not change. The head names its 17 training images as the
  manifest does. Packaged model: `43687779fa0869dc`.
- **The champion**, from H6's saved predictions: test macro-F1 0.9724, rank 13 of 20, no tie.
  The challengers the gate kept out scored higher: 0.9888 (version 3), 0.9806 (version 4),
  0.9862 (version 5).
- **Changes after the parity run**, before the published latency runs, neither in the
  protocol's text nor in the parity code:
  - 758f9f3: `test_check_versions` compared the installed versions with the lock, which fails
    in the CI job `test` (it installs the newest releases); it now passes the lock's versions to
    the runner, which is unchanged.
  - b171ed9: the first headline run read, as the server's peak working set, that of the virtual
    environment's launcher (5 MB): on Windows, a venv's python.exe starts the base interpreter
    as its child. The runner now reads the child's, and the whole headline run was made again.
    The published file is the second run's; the first stays out of the repository.
- **Latency, the two headline runs.** Their medians agreed within 3.6% in every cell but two:
  the decoding of the 2-megapixel JPEG (21.2 ms, then 22.5 ms: +6.3%), and one request per core
  with one intra-op thread each, over HTTP: 184.5 ms and 165.7 ms (1 and 4 clients) in the first
  run, 331.3 ms and 384.6 ms in the second. Over the second run, the machine's load, read for
  a second before the first cell and after the last, rose from 17% to 33%, and the 1-client
  cell's median moved within the cell (by quarter: 263, 313, 394, 351 ms). The service's default
  configuration was stable: 41.4 and 41.0 ms per image, 64.7 and 65.0 ms over HTTP. The
  one-thread-per-request configuration is the one that changed between the runs, while the
  measured load rose; the files do not isolate the cause.
- The CPU clock recorded before each cell (Win32_Processor's CurrentClockSpeed) jumps between
  1,190 and 3,417 MHz from one reading to the next: it says little about the clock during a
  cell.
- In the emulated x64 environment, the first runs of the batch-of-32 cell were slower (median of
  the first quarter 4.5 s, then 1.5 to 1.7 s): the emulator translates code the first time it
  runs it, and three warm-up runs did not cover it. The medians are reported as they are.
- **Rebuilding after PR 59 (25 December 2026).** `run_serving_neu.py` cannot be run again on a
  commit that tracks its summary: it refuses an existing summary and needs a clean, pushed
  tree. Before rerunning the loop it also checks that every module H6's process loaded is
  unchanged. PR 59 changed five of them (`steeldefect_platform`'s `__init__`, `contract`,
  `drift`, `jobs` and `obt_schema`, for the platform's drift check). The loop's behaviour does
  not depend on these changes, but the check compares files, not behaviour, so on later
  commits it stops the rebuild too.
- **The files moved (26/12/2026).** This protocol was `steeldefect_serving/PROTOCOL_SERVING.md`.
  Its runners are now `experiments/neu/run_serving_neu.py` and
  `experiments/neu/run_serving_latency.py`, their records
  `results/neu/outputs_serving_neu_summary.json` and
  `results/neu/outputs_serving_latency_<platform>.json`. The text above the notes is unchanged, so
  its SHA-256 is still the summary's; the paths it cites are the old ones
  (`docs/protocols/README.md` maps them). In the runners only paths changed:
  `docs/provenance/moves.json` lists each edited line and `tests/test_provenance.py` replays them.
  The rebuild's check against H6 now also finds that H6 recorded its runners by their old paths:
  one more reason, with those of the note above, why later commits cannot run it. The served model
  is rebuilt from the run's commit, `361d9bd` (`git checkout 361d9bd`, then `python
  run_serving_neu.py`). That rebuild writes its summary at the root, where it stays when a later
  commit is checked out: delete it there. `--check`, the inputs' checks only, still runs on the
  moved runner. The latency records are frozen: to time again, give `--output` another file.
- **Where this is reported (added on 30 December 2026).** The README became a short page. What it
  said of the served model moved, with its words and its numbers, to [serving.md](../serving.md).
