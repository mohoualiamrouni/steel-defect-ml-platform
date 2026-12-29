# Monitoring the perception: drift and novelty protocol

Committed with its code (`steeldefect_monitoring/`, `run_monitoring_neu.py`) and their tests,
and pushed, before any drift statistic or novelty score was computed on NEU-DET's images by this
code. The text above "Notes after the run" is the protocol: the summary
(`outputs_monitoring_neu_summary.json`) records its SHA-256, and a test checks it. A change made
after a result is said so in the report.

## Why

The design document's row 27, "Surveillance": a calibrated drift test in the perception's
embedding space, novelty detection per held-out class, and clustering on DINOv2; criteria: false
alarms at most 0.05 plus a binomial margin, and the lower bound of the gain in AUROC over the
maximum softmax probability (MSP) above 0. The owner chose NEU-DET alone (11 December 2026):
GC10-DET, an option of the design document, is not used. This pull request delivers the drift
test and the novelty study; clustering on DINOv2 is left to a later pull request, so row 27 is
delivered in part. Wiring the monitor into the loop and the API (how often it runs, alarms
accumulating over repeated checks, refreshing the reference, what an alarm triggers) needs its
own design: this pull request ships the monitor (`DriftMonitor`, which returns a row of
`steeldefect.drift_checks` and permutes whole coils unless told to permute images) and its
evaluation.

## Known when this was written

- H5, H5-G and H6, their protocols and summaries; the serving pull request (PR 57): the served
  ONNX model (`43687779fa0869dc`) reproduces the DINOv2 cache within 1.5e-6.
- The design review of this pull request, on the pool's and the A/B slice's embeddings and on
  synthetic data, no test image:
  - the permutation test drawn as first designed (one image per unit, units at random) held its
    level (4.4% of 1,000 streams); with whole near-duplicate units arriving together and images
    permuted, 94.4%, and with those units permuted, 7.1% (95% interval 5.6% to 8.9%); with
    windows of the simulator's pool coils, image by image, one image per unit and whole coils
    permuted, 99.6%, 68.0% and 6.0% at layout 1, 97.0%, 20.8% and 5.0% at layout 10 (500
    streams each; windows cut at a number of images, not of coils; the median bandwidth only);
  - 1 - MSP computed from probabilities is exactly 0 for 15.9% of the pool's images at the
    cross-validated temperature, which ranged from 0.18 to 0.77 over five folds;
  - indicative powers (current cohorts from 120 fixed pool units, median bandwidth): noise of
    standard deviation 2 grey levels 0.09, 4 grey levels 0.99; contrast 0.9 and 0.95 about 0;
    blur 0.5 px 0.125 at the median bandwidth and 0.93 at a twentieth of it; class prior 0.1,
    0.2, 0.3 toward patches 0.15, 0.38, 0.82;
  - under an exact null laid on the A/B slice's units, the bootstrap's lower bound was above 0
    in 1.6% to 3.6% of replicates (nominal 2.5%).
  The review computed no AUROC of a novelty score against a held-out class on the A/B slice.
- The CI tests of this code, on synthetic data.

No drift statistic or novelty score of this protocol has been computed on NEU-DET's images.

## Data

- The 1,440 non-test images of the manifest: the pool's 1,080 (589 near-duplicate units) and
  the A/B slice's 360 (188 units); 777 units. The test's 360 images are not used: the runner sets
  their rows of the DINOv2 cache to NaN before anything reads it.
- Coils: the simulator's three layouts (class mixings alpha 0.1, 1 and 10) place the pool's
  images on 44 or 45 coils each (median 20 images, about 15 units per coil); no unit is split
  across coils.
- Classes are numbered as `steeldefect_loop.world.NEU_CLASSES`. Units are the manifest's
  `group`.

## The monitor

- **Statistic.** The unbiased squared MMD between the reference cohort R (m points) and the
  current one C (n points): the sum of k_ij over the pairs i != j of R divided by m (m - 1),
  plus the same over C divided by n (n - 1), minus twice the sum over i in R and j in C divided
  by m n, with k_ij = exp(-|x_i - x_j|^2 / (c med)), med the median squared distance over the
  pairs i < j of the pooled cohorts, for each bandwidth multiplier c in {1/16, 1/8, 1/4, 1/2, 1,
  2}. Each bandwidth's statistic is standardised by the
  mean and standard deviation of its values over the observed split and the permuted ones; the
  test statistic is their maximum.
- **p-value.** B = 500 permutations: p = (1 + #{permuted statistic >= observed - 1e-12}) /
  (B + 1); a drift alarm is p <= 0.05. Permutations move single images, or, given the groups,
  whole groups (as many to the reference as it holds).
- **What an alarm means.** A change of the distribution of the embeddings between the reference
  coils and the current ones, a change of the coil population's class mixture included. The
  variation from one coil to the next (each coil has its own mixture) is not a change: on a
  monitored line, cohorts are windows of whole coils, and the monitor permutes whole coils (the
  OBT's `coil_id`); `DriftMonitor` refuses to run without them unless told to permute images,
  and its row names what was permuted. The near-duplicate units are not known on a line.
- **Embeddings.** The served model, run by ONNX Runtime with the service's session
  configuration, embeds every non-test image uncorrupted and under each corruption below. The
  uncorrupted embeddings must be within 1e-4 of the DINOv2 cache (largest absolute difference),
  or the run stops.
- **Corruptions.** NEU-DET's images decode as RGB with three equal channels; each is converted to
  grey (a conversion that would lose information is refused), corrupted in 8-bit (rounded and
  clipped), not re-encoded, then preprocessed as the service does: contrast c (x' = mean +
  c (x - mean), the mean of the image) in {0.9, 0.8, 0.7, 0.6, 0.5}; Pillow's Gaussian blur of
  standard deviation in {0.5, 1, 1.5, 2, 3} pixels; additive Gaussian noise of standard deviation
  in {1, 2, 3, 4, 6} grey levels, seeded per image and amplitude.

## D1, the test's level: an implementation check (criterion)

D1 has two parts, one per way of permuting; **D1 passes** if both do.
- **Images permuted.** Cohorts of random units, one image per unit (uniformly within the unit):
  a reference of 200 units and a current cohort of 100 other units, drawn at random from the
  777; 1,000 streams, uncorrupted embeddings. The false-alarm rate must be in [0.0322, 0.0678]
  (0.05 +/- 2.576 binomial standard errors: 33 to 67 alarms).
- **Coils permuted.** The coil-permuted monitor's alarms in D3, pooled over its three layouts
  (1,500 streams), must be in [0.0355, 0.0645] (54 to 96 alarms).
Such cohorts are exchangeable (units, or coils, drawn at random), and an exact test alarms with
probability 25/501 = 0.0499 per stream whatever the data. D1 therefore checks the cohorts' draw,
the permutations and the p-value, not the line and not the statistic's formula: a permutation
test is exact for any statistic computed alike on every split, and the formula is checked by the
unit tests against a direct computation. A test that alarms too often, or never, fails. A correct
implementation fails each part with probability about 1.1% (`outputs_monitoring_check.json`);
with 1,000 streams D1 catches only gross miscalibration (a true level of 0.065 still passes with
probability about 0.63). If D1 fails, the drift results are reported as those of an uncalibrated
test and the cause is looked for; nothing else changes.

## D2, power on exchangeable cohorts (published, no criterion)

The same cohorts (200 and 100 units). 200 streams per cell; each stream's cohorts are drawn once
and scored in every corruption cell (common random numbers). A cell's power is its share of
alarms (Monte Carlo standard error at most 0.036), conditional on these 777 units.
- Corruptions: every image of the current cohort corrupted, against the uncorrupted reference;
  each kind at each amplitude.
- Class prior: the current cohort's round(100 lambda) first units are drawn among the remaining
  units that hold an image of class c (and that image), the others among the remaining units as
  usual (class c among them), for c in {patches, crazing, rolled-in_scale, inclusion} (the
  classes of at least 130 units) and lambda in {0.1, 0.2, 0.3, 0.4, 0.5}, each class reported
  apart. The reference's mixture is that of the units (patches 26%, scratches 6%).
- Exploratory: a quarter of the current cohort corrupted, at each kind's strongest amplitude.

## D3, false alarms when whole coils arrive (descriptive, readings fixed now)

Windows of whole coils: 20 reference coils and 10 current coils, drawn at random from the pool's
coils of a layout, every non-test image of each; no corruption; 500 streams per layout, for the
three layouts. Three monitors on each stream: image by image on every image; image by image on
one image per near-duplicate unit; whole coils permuted (the monitor as a line runs it). Each
layout's band is [0.0249, 0.0751] (13 to 37 alarms of 500; an exact monitor misses it with
probability about 1% per layout, 3% for at least one of three). The readings fixed now: the
coil-permuted monitor, exact when coils are drawn at random, is expected in the band at each
layout; the two image-by-image monitors are expected above the band's upper end at each layout
(the design review measured 99.6% and 68.0% at layout 1, 97.0% and 20.8% at layout 10). A
coil-permuted rate outside the band at one layout is reported as such; D1's second part, pooled
over the layouts, is the criterion. These numbers show which test a line can use.

## D4, power when whole coils arrive (published, no criterion)

The coil-permuted monitor on windows of layout 1 (the loop's), every image of the current coils
corrupted, each kind at each amplitude; 200 streams per cell, each stream's windows drawn once.

## H7, novelty per held-out class (hypothesis)

- **Folds.** Six, each holding one class out. A fold trains on the pool's images of the five
  other classes, from the pool units that hold no image of the held-out class (one pool unit,
  `neu-0023`, holds 88 pitted_surface and 19 inclusion crops). The head is a `PerceptionHead`
  (C = 1, temperature by 5-fold cross-validation). Evaluation: the A/B slice's 360 images; novel
  = the held-out class's images, known = the others' (the A/B slice shares no unit with the
  pool).
- **Scores** (higher = more novel). Baseline: MSP at temperature 1 (Hendrycks and Gimpel's), as
  log sum_{j != k} exp(z_j - z_k) from the logits z (k the top class), which ranks images as
  1 - MSP does without rounding to ties. kNN: the distance from the image's L2-normalised
  embedding to its k-th nearest neighbour among the fold's training embeddings (Sun et al., 2022).
- **k**, chosen on the pool alone, by a rule fixed now: per fold, ten splits of the fold's
  training units, 80% to fit (the head and the kNN reference), 20% as known images, the held-out
  class's pool images as novel; k in {1, 2, 5, 10, 20, 50}; k = the largest kNN AUROC averaged
  over folds and splits, the smallest k on a tie. The pilot's MSP AUROC and the implied gain are
  reported, with the gain at every k: the one at the selected k comes from the data that selected
  it, and is optimistic.
- **Statistic.** The mean over the six folds of AUROC(kNN) - AUROC(MSP), on the A/B slice. Its
  95% interval: a bootstrap over the A/B slice's 188 units (every image of a drawn unit, unit
  numbering by sorted unit id), 2,000 resamples, seed 2704, one resample for every fold and both
  scores (a resample without novel or known images in some fold is drawn again, and counted);
  percentile interval, quantile method "weibull" ((B + 1) p). The interval is conditional on the
  pool and on the fitted heads.
- **Readings**, fixed now, as H6's: **H7 holds** if the lower bound is above 0; "MSP better" if
  the upper bound is below 0; otherwise "not shown", with the estimate and its interval and no
  conclusion that the scores are equal or that MSP is at least as good. Reported with it: each
  fold's AUROC of both scores, its gain with its interval, the number of folds with a positive
  gain, the gain of kNN at the largest k of the grid (50) next to the selected k's, the AUROC
  weighted by unit (each pair weighted by the inverses of its two images' unit sizes), the share
  of known images flagged at 95% of novel ones flagged (descriptive: it rests on few novel
  units), the tied scores.
- **Exploratory.** MSP at the fold's cross-validated temperature; kNN at every k of the grid;
  kNN on one image per training unit; the Mahalanobis distance to the nearest class mean (shared
  Ledoit-Wolf covariance, on the L2-normalised embeddings); heads and references of 17 and 50
  labeled pool images (one image per unit, every known class present; 10 draws per fold), as
  the loop's heads are.
- **What H7 does not say.** H7's heads are fitted on every usable pool image, where the head has
  the most training data; the loop's heads see 17 to 50 labels, which only the exploratory
  budgets look at. The A/B slice was cut from the pool by the near-duplicate rule, and pairs of
  images just below its threshold remain (H5-G's protocol found 1,653 such pairs between the pool
  and the test): a known A/B image keeps its same-class relatives in the kNN reference, a novel
  one's leave with its class, so part of a gain could come from such near-duplicates, which new
  coils would not provide; a small k is the most exposed to them, hence the gain at k = 50
  reported next to the selected k's. A gain does not make kNN a usable detector: no level of
  usability was fixed, and none is claimed.

## Checked before the run

`python -m steeldefect_monitoring.check` (`outputs_monitoring_check.json`, committed with this
protocol, with the SHA-256 of the code it ran; a test refuses it if that code changed):
- an exact test fails D1's first part with probability 1.09%, its second part with 1.07%, and
  one layout's band of D3 with 1.01%;
- under an exact null laid on the A/B slice's units and classes (two scores of the same
  distribution given the class, each with its own unit and image effects; 400 replicates of
  1,000 resamples each), the bootstrap's lower bound was above 0 in 3.0% of replicates (95%
  Clopper-Pearson interval 1.6% to 5.2%) with a class shift of 1 and effects drawn per fold
  (AUROC about 0.69), and in 2.25% (1.0% to 4.2%) with a shift of 4 and effects shared by the
  six folds (AUROC about 0.98, the regime the run is likely in); nominal 2.5%. H7's one-sided
  error is therefore taken to be between about 1% and 5%.

## The run

`python run_monitoring_neu.py`, in an environment built from requirements-lock.txt: the
libraries the run uses must be the lock's; the protocol, the code and the tests committed and
pushed, no tracked file changed, no file under steeldefect_monitoring/ untracked; the DINOv2
cache the one H6 read (SHA-256 checked); the model folder the one the serving run packaged. The
embeddings of each condition are saved as they are done (untracked) and reused by a rerun only
if their record (the model, the images, the corruptions' and the preprocessing's code) matches.
ONNX Runtime embeds with the service's configuration (as many intra-op threads as cores); H7
runs NumPy, SciPy and scikit-learn on one thread.

## Files

Tracked: this protocol, the code and the tests, `outputs_monitoring_check.json`,
`outputs_monitoring_neu_summary.json` (every p-value of D1 to D4, the pilot, H7 and the
exploratory analyses). Untracked: the embeddings of the corrupted images
(`steeldefect_monitoring/outputs/`).

## Notes after the run

(Added after the run, below this line; the text above does not change.)

Added on 25 December 2026, after the run of commit `b238244`, which `origin/feat/monitoring`
held before the run. Nothing above was edited: the summary records the SHA-256 of the text
above this heading (`b74ac1cc…`), and a test compares it.

- **The runs.** Two, of the same commit, with no tracked file changed and the lock's libraries.
  The first embedded the 1,440 images under the 16 conditions (73 to 91 s each, saved as they
  were done), then stopped in D4: NumPy could not allocate 4.7 MiB, the machine's memory being
  exhausted by other programs (the second run, whose memory was logged, used at most about
  450 MB of the 16 GB). Besides its 16 embedding times, it had printed the names of its phases
  (D1 to D4) and no statistic; it wrote no summary and did not reach H7. The second reused the
  saved embeddings (their records matched) and completed in 1,890 s, the embeddings' loading
  and D1 to H7. The served model reproduced the DINOv2 cache within 1.5e-6 (the bound: 1e-4),
  and no digest changed during the run.
- **D1 passes.** Images permuted: 49 alarms in 1,000 streams (0.049; band 0.0322 to 0.0678).
  Coils permuted, pooled over D3's three layouts: 72 in 1,500 (0.048; band 0.0355 to 0.0645).
- **D2, power on exchangeable cohorts** (200 streams a cell):
  - contrast 0.9, 0.8, 0.7, 0.6 and 0.5: 0.085, 0.23, 0.665, 1.0 and 1.0;
  - blur 0.5 px: 0.85, and 1.0 from 1 px on (the design review, with the median bandwidth alone
    and other cohorts, had found 0.125 at 0.5 px);
  - noise 1, 2, 3, 4 and 6 grey levels: 0.07, 0.11, 0.38, 0.79 and 1.0;
  - class prior, lambda 0.1, 0.2, 0.3, 0.4 and 0.5: patches 0.11, 0.34, 0.765, 0.995 and 1.0;
    crazing 0.095, 0.46, 0.875, 1.0 and 1.0; rolled-in_scale 0.11, 0.395, 0.885, 1.0 and 1.0;
    inclusion 0.125, 0.425, 0.9, 1.0 and 1.0;
  - a quarter of the current cohort corrupted at each kind's strongest amplitude (exploratory):
    contrast 0.5, 0.135; blur 3 px, 1.0; noise 6, 0.085.
- **D3: the readings fixed beforehand hold.** At layouts 0.1, 1 and 10 (windows of 478 to 492
  reference images and 241 to 243 current ones, on average), the image-by-image monitor alarmed
  on 1.0, 1.0 and 1.0 of the 500 streams, the monitor on one image per near-duplicate unit on
  0.914, 0.642 and 0.186, and the coil-permuted monitor on 0.036, 0.044 and 0.064, each in its
  band (0.0249 to 0.0751). On windows of whole coils, a test that permutes images alarmed on
  every window, and keeping one image per unit did not restore its level; permuting whole coils
  did.
- **D4, power when whole coils arrive** (coils permuted, layout 1, 200 streams a cell):
  contrast 0.9, 0.8, 0.7, 0.6 and 0.5: 0.05, 0.095, 0.22, 0.645 and 0.985; blur 0.5, 1, 1.5, 2
  and 3 px: 0.28, 0.815, 0.99, 1.0 and 1.0; noise 1, 2, 3, 4 and 6 grey levels: 0.045, 0.05,
  0.10, 0.155 and 0.44. Contrast 0.9 and noise of 1 or 2 grey levels stay at the test's level.
  D4's rate is at most D2's in each of the 15 cells, for example contrast 0.7, 0.22 against
  0.665; noise 4, 0.155 against 0.79; blur 0.5 px, 0.28 against 0.85. The cohorts differ: D2's
  are 300 images of distinct units, permuted image by image; D4's windows hold 30 coils of about
  737 images on average (near-duplicates included), permuted coil by coil.
- **H7 is not shown.** The mean over the six folds of AUROC(kNN, k = 1) - AUROC(MSP) is
  -0.0241, with a 95% interval by unit from -0.0569 to +0.0108 (2,000 resamples, none drawn
  again): neither a gain of kNN (the lower bound is below 0) nor an advantage of MSP (the upper
  bound is above 0) is shown. The design document's criterion for novelty, a lower bound above
  0, is not met. Per fold, the AUROC of kNN and of MSP, the gain and its 95% interval (the
  intervals are not adjusted for six comparisons):

  | Held out | kNN | MSP | Gain | 95% interval |
  |---|---|---|---|---|
  | crazing | 0.8996 | 0.9908 | -0.0912 | -0.1476 to -0.0379 |
  | inclusion | 0.9001 | 0.9804 | -0.0804 | -0.1373 to -0.0279 |
  | patches | 0.9434 | 0.9809 | -0.0375 | -0.0719 to -0.0052 |
  | pitted_surface | 0.9540 | 0.9649 | -0.0109 | -0.0426 to +0.0211 |
  | rolled-in_scale | 0.9451 | 0.9728 | -0.0278 | -0.0661 to +0.0035 |
  | scratches | 0.9909 | 0.8876 | +0.1033 | +0.0609 to +0.1640 |

  One fold of six has a positive gain: scratches, where MSP scores its lowest AUROC. At k = 50
  the mean gain is -0.1158. Weighted by unit, the AUROCs average 0.9635 for kNN and 0.9615 for
  MSP, a difference of the other sign (no interval computed). The share of known images flagged
  when 95% of novel ones are averages 0.151 for kNN (0.037 to 0.237 per fold) and 0.111 for MSP
  (0.017 to 0.360). Every score has one tie: two A/B images, `patches_101.jpg` and
  `patches_105.jpg` (one unit), are the same file byte for byte.
- **Beside the pilot** (descriptive). The pilot selected k = 1: on the pool, kNN's mean AUROC
  0.9558 against MSP's 0.9485, a gain of +0.0073 at the selected k, optimistic by construction;
  +0.0018 at k = 2, and negative from k = 5 on (-0.0970 at k = 50). Its gains per fold at k = 1,
  -0.0878 (crazing), -0.0406 (inclusion), -0.0205 (patches), +0.0242 (pitted_surface), -0.0250
  (rolled-in_scale) and +0.1937 (scratches), have the A/B slice's signs in five folds of six,
  and its positive mean rested on scratches. On the A/B slice, kNN's AUROC is lower than the
  pilot's in five folds (mean 0.9388 against 0.9558) and MSP's mean is higher (0.9629 against
  0.9485; scratches 0.8876 against 0.7930). The pilot's heads saw 80% of the training units and
  its known images were pool images; how much of the difference the near-duplicates below the
  threshold explain, the protocol's caveat, was not measured.
- **Exploratory.** MSP at the fold's cross-validated temperature: mean AUROC 0.9596
  (temperatures 0.553, 0.050, 0.558, 0.435, 0.559 and 0.061; in the inclusion and scratches
  folds the out-of-fold predictions made no error, the likelihood kept rising as the
  temperature fell, and the fit stopped near its lower bound of 0.05, where the likelihood no
  longer changes in floating point). kNN's mean gain over MSP at k = 1, 2, 5, 10, 20 and 50:
  -0.0241, -0.0382, -0.0540, -0.0705, -0.0892 and -0.1158. kNN on one image per training unit:
  mean AUROC 0.9120. The Mahalanobis distance: 0.9149 (0.9955 on scratches). Heads and
  references of 17 labeled images: kNN 0.808, MSP 0.779; of 50: kNN 0.845, MSP 0.891 (means over
  six folds and ten draws; no interval).
- **Looks beyond the protocol.** Before the results were committed, an independent review
  recomputed H7 with code of its own (the training rows, the kNN distances, MSP's log-odds, the
  AUROCs, the bootstrap and its quantiles; the heads fitted as the run fits them): every
  per-fold AUROC, gain and interval, the estimate and its interval, and every quantity of the
  pilot came out equal (the unit-weighted AUROCs within 7.8e-16, from the order of a sum). It
  also drew the bootstrap with the seeds 1, 2 and 3 (lower bounds from -0.0584 to -0.0569, upper
  bounds from +0.0096 to +0.0121: the reading does not depend on the seed) and, with splits of
  its own, saw the pilot choose k = 1 again. A second review checked every number of these
  notes, of the README and of the pull request against the summary: no value was wrong, and
  several wordings were corrected (the first run's output, the size of D4's windows, the
  temperatures above, the description of the class prior). To explain the ties, the A/B slice's
  embeddings were searched for duplicates (one pair, the two files above); the sizes of D4's
  windows were computed from the seeds and the layouts, without images. These looks decide
  nothing.
- **Tests changed after the run.** `test_the_recorded_check_is_the_protocols` compared the
  probabilities of `outputs_monitoring_check.json` with exact equality; SciPy's binomial
  distribution differs in the last digits between the CI's Linux build and the Windows one the
  check ran on, and the test failed in the CI of the commit that ran. It now compares them to
  1e-12. A test added after the run checks that the runner and the monitoring modules equal the
  summary's digests, and that the summary's counts, the verdicts of D1 and D3 and H7's reading
  follow from its p-values and AUROCs. No code that ran changed.
- **Later changes (PR 59, 25 December 2026), after these results.** The platform's drift job
  now runs `DriftMonitor` (`steeldefect_monitoring/databricks/01_drift_check.py`), and the
  table `steeldefect.drift_checks` gained five columns after the monitor's thirteen. One
  assertion of `tests/test_drift.py` compared the table's columns with the monitor's row; it
  now checks that the table starts with the row and ends with the five. The docstring of
  `drift.py` still says that `steeldefect_platform.drift.mmd_drift` is left for the OBT's CNN
  cohorts: that is no longer so, but `drift.py` is frozen with these results (its digest is
  in the summary) and keeps its text. No code that ran changed.
- **The files moved (26/12/2026).** This protocol was
  `steeldefect_monitoring/PROTOCOL_MONITORING.md`. Its runner is now
  `experiments/neu/run_monitoring_neu.py`, its summary
  `results/neu/outputs_monitoring_neu_summary.json` and the check's record
  `results/neu/checks/outputs_monitoring_check.json`. The text above the notes is unchanged, so its
  SHA-256 is still the summary's; the paths it cites are the old ones (`docs/protocols/README.md`
  maps them). In the runner only paths changed: `docs/provenance/moves.json` lists each edited line
  and `tests/test_provenance.py` replays them. `check.py` did not change, since its record holds
  its digest. It imports the H5-G runner by name, so it now runs as `PYTHONPATH=experiments/neu
  python -m steeldefect_monitoring.check`. It still writes its record at the root: compare that
  file with the tracked record, then delete it, since the provenance test reports the old path of a
  moved file.
- **The units are not places (added on 30 December 2026).** The search that made the near-duplicate
  groups had missed 2,529 of 3,680 pairs. The A/B slice's 188 units are 140 places, and at least 130
  of its 360 images show steel that an image of the pool shows. H7's heads learned from 812 to 900
  images of that pool, which show the places of 149 to 183 of the 300 images whose class each head
  knows: the scores may be higher than on new steel. H7's interval is likely too narrow, and it
  holds 0 as it is. The level checks (D1) do not depend on this: their cohorts are drawn at random,
  so the test is exact whatever the units are. No reading above changes, and none is tested again:
  [neu-photographs.md](../neu-photographs.md) says what was found.
