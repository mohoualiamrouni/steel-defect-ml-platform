# SteelDefect: ML and MLOps platform for steel surface defect analytics

[![CI](https://github.com/mohoualiamrouni/steel-defect-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mohoualiamrouni/steel-defect-ml-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Coordinated machine learning pipelines on one shared Azure Databricks / Delta Lake
platform (the *One Big Table*, `steeldefect.obt_segmentations`), designed around an
in-line steel surface inspection system. Building on its output (a 960-d CNN embedding
and 24 morphology features per defect), they provide an active-learning loop with an A/B
promotion gate, a data-driven defect taxonomy and an optimized cutting plan. A
self-supervised core learns from the defect image crops themselves to detect novel defect
families, and a separate pipeline groups coils into flatness families from their flatness
profiles.

| Pipeline | What it does | Code |
|---|---|---|
| **P1: Active learning and A/B** | select the most informative images to label; decide model promotion with a paired, fail-closed statistical gate (`ab_testing/promotion.py`), which the CLI pipeline runs and reports (`ab_decision.json`, and the cover of the PDF report) on labelled predictions such as the demo set (with model checkpoints its A/B step does not read the images' labels yet, so the gate keeps A); the Databricks bundle declares an A/B decision job that runs it on a frozen slice and moves `@champion` only if it still points at the model B was compared with (not deployed yet; nothing in this repository writes the slice it reads) | `steeldefect_active_learning/` |
| **P2: Defect regrouping** | fuse CNN and morphology features, discover defect families (mini-batch k-means by default; GMM, HDBSCAN, DP-GMM and a lightweight DeepDPM re-implementation as options); a run fits on a stratified subsample, then assigns every image through the transforms fitted on it; on Databricks, a release job registers a model version from the OBT and an hourly job assigns the new rows with the version `@champion` points at | `defect_clustering/` |
| **P3: Datamining and cutting** | severity regression (XGBoost with conformalized quantile regression), then a guillotine cutting-plan optimizer | `datamining/` |
| **P4: Self-supervised core** | self-supervised contrastive encoder (SimCLR / NT-Xent; an optional SimSiam comparison is off by default), open-set detection, generalized category discovery, continual NCM | `steeldefect_ssl/` |
| **Flatness clustering** | coil flatness profiles: statistical and ROCKET / MiniRocket features, k-means clustering (GMM, HDBSCAN and others as options); three Databricks jobs extract the features, train and register a model version, and assign new coils with the version the `@champion` alias points at, which only a person moves | `flatness_clustering/` |
| **Platform** | OBT schema, jobs DAG, MLflow registry, ingestion, a drift check of one campaign against a reference | `steeldefect_platform/`, `databricks.yml` |

## Data honesty

No plant data is used in this repository. The synthetic data is **calibrated-synthetic**:
generated to mimic the inspection system, not sampled from plant data. The OBT rows follow
its schema and dimensions, but the defect names differ between generators: the OBT seeders
and P2 each use 28 groups, 19 of them shared, and the P1 and P4 images use 10 of the P2
groups plus `clean`. Some generators also follow the class imbalance documented for the
real inspection stream, and the flatness pipeline has its own generator of coil flatness
profiles. Every table of generated data carries `source_version = "synthetic-cal-v1"`:
the OBT rows, the P4 pools, the metadata of the P1 images and of the P2 set, the three
tables of P3, the flatness metadata and the demo predictions of P1's A/B step
(`steeldefect_active_learning/data/demo_ab_predictions.csv`); a test checks that every
generator and every script that writes OBT rows uses the same value. An augmented P1
image carries the tag when every image it is made from does, and none otherwise: it never
takes a plant tag from its sources, since a blend of plant images was never in a plant.
Runs on this data validate the *architecture and methods*, not production numbers; a
production feed would carry `steeldefect-prod-*`. The coil simulator's rows carry
`neu-det-v1+sim-coil-v1`: the NEU-DET images and labels are real, the coils, positions, true
severities and scrap bands are simulated (its flatness profiles keep `synthetic-cal-v1`).

The synthetic data that P2, P3 and P4 generate on a first run is reused by the next
runs only if it was generated with the same parameters, the same generating code, the
same Python and platform, and the same versions of the libraries that draw it, as
imported by the process that drew it. Otherwise it is generated again. NumPy promises the same
draws for a seed only on the same build, and two builds of one version on one platform
are not told apart.

## Results on public real data (NEU-DET)

P1 and P2 were also evaluated on NEU-DET, a public dataset of 1,800 hot-rolled steel
strip images in six defect classes (`experiments/neu/run_neu_p1p2.py`, summary in
`results/neu/outputs_neu_p1p2_summary.json`). Both use a frozen ImageNet EfficientNet-B0 embedding
(global average pooling, 1,280-d, L2-normalized) as a stand-in for the inspection CNN.
P2 also uses morphology features of an Otsu mask: 24 region descriptors (shape, Hu
moments, GLCM texture) for each 8-connected component of the mask, averaged and maxed
over the components (48 columns). These masks are noisy: an image holds a median of 185
components, and 87.5% of all components are smaller than 10 pixels, so the averages are
dominated by thresholding specks, and so are several maxima: the largest eccentricity,
solidity and extent over an image's components equal 1, the value of tiny specks, in
more than 97% of the images. Neither hypothesis is confirmed on this dataset, and both
results are reported as measured:

- **P2, feature fusion**: averaged over 20 k-means seeds, fusing morphology features
  with the CNN embedding gives an NMI of 0.8805, against 0.8757 for the CNN embedding
  alone: a gain of +0.0048, with a 95% bootstrap interval from -0.0167 to +0.0144
  (1,000 resamples of the images, both clusterings fitted again on each). H2 requires
  the gain to reach 0.03 and the interval to lie above 0, so H2 is not met. Setting to
  zero the Hu invariants that are zero up to floating-point round-off moved the gain
  from +0.0064 (interval -0.0143 to +0.0186) to +0.0048: the signed logarithm turned
  their residues into features of about 22 in absolute value, with a sign set by
  round-off, and the largest seventh invariant over an image's components was such a
  residue in 90% of the images. The numbers given before (0.8836 against 0.8765) came
  from a single seed, the second best of the 20 for the CNN embedding, and their
  interval kept the clustering fixed, which leaves out most of the variation of the
  gain. Correcting the Hu moments, which repeated each region's size, had moved the
  gain from +0.0078 to +0.0065, both on 12 threads. Before a masking bug was fixed, each
  mask counted as a single region and the fusion reached 0.8776 (+0.0011, one seed).
- **P1, active learning**: with 100 labels, random sampling reaches a mean macro-F1 of
  0.9396 against 0.9071 for TypiClust (5 seeds), so active learning saves no labels at
  that budget (savings ratio 1.0). Over the whole curve, TypiClust's mean is above
  random's at 20 and 50 labels (0.5513 against 0.3851, 0.8319 against 0.8257), below from
  100 to 400 labels, and slightly above at 800 (0.9941 against 0.9896), where all five
  strategies average between 0.9896 and 0.9944. At low budgets these mean gaps are smaller
  than the spread between seeds: TypiClust's standard deviation over the 5 seeds is
  0.2495 at 20 labels, for a lead of 0.1662, and 0.1024 at 50 labels, for a lead of
  0.0062. Entropy and coreset sampling stay well below random up to 400 labels. The full
  curve, with standard deviations, is under `P1_curve` in the summary.

The inspection loop's perception (`steeldefect_perception`) was compared on the same
images under a protocol committed before any result (`docs/protocols/h5-perception.md`;
`experiments/neu/run_perception_neu.py`, summary in `results/neu/outputs_perception_neu_summary.json`). The split is
by image, 1,080 pool / 360 validation / 360 test images, with seed 2026.

- **Perception, H5**: a multinomial logistic head was trained on 50 labeled images. With
  a frozen DINOv2 ViT-S/14 embedding, it reaches a mean macro-F1 of 0.9729 on the 360 test
  images; with the frozen EfficientNet-B0 embedding above, 0.9424. The gain is +0.0305,
  with a 95% interval from +0.0143 to +0.0469. The interval comes from a paired bootstrap
  that resamples the 20 labeled sets and the test images together, with 2,000
  replicates. It lies above 0, so H5 holds on this split by image; resampling the 274 units
  its 360 test images form (39 groups of crops and 235 lone images) gives +0.0129 to +0.0494
  (exploratory, in no protocol, and reported after it was seen:
  `experiments/neu/run_perception_neu_h5_by_group.py`, from the predictions the audit below computed again;
  summary in `results/neu/outputs_perception_neu_h5_by_group_summary.json`). That interval allows for crops
  of one region among the test images, not for the pixels they share with the pool. On a split
  by near-duplicate group the gain is not shown (H5-G, below).
  - In 2 of the 20 sets, EfficientNet-B0 does better, by at most 0.0084. In 11 sets, an
    exact McNemar test favours DINOv2 at p < 0.05; in none does it favour
    EfficientNet-B0 (the test counts the 360 test images as independent pairs; 125 of them
    sit in 39 groups of crops).
  - A temperature fitted by cross-validation within the 50 labels brings the DINOv2
    head's ECE from 0.0469 to 0.0208 (basic bootstrap interval 0.0105 to 0.0237; target
    0.05) and its Brier score from 0.0472 to 0.0424. All 20 temperatures are below 1:
    the regularised head is underconfident. In 5 sets the temperature sits at the
    search's lower bound of 0.05, where the likelihood of the out-of-fold predictions was
    still rising.
  - For EfficientNet-B0 the temperature does not help: ECE from 0.0365 to 0.0374, Brier
    from 0.0826 to 0.0889.
  - Embedding the 1,800 images with DINOv2 took 103 and 175 seconds in two runs on the
    12 threads of the development machine; the budget was 10 minutes. One thread and
    twelve give the same embeddings.
  - A second run, which computed both embeddings again from the images, gave the same
    results, set by set; the summary is that run's. Both ran with the versions of
    `requirements-lock.txt`, timm included.
  - The weights are checked against their SHA-256 before they are loaded. The embedding
    equals that of the reference implementation (Hugging Face transformers) when both
    resample the position embedding as DINOv2's own code does; the protocol's amendment
    says why that resampling was fixed before any result.

**NEU-DET is made mostly of overlapping crops**, found when the coil simulator searched for
near-duplicates (`experiments/neu/run_simulator_neu.py`; rules in `docs/simulator.md`, summary
in `results/neu/outputs_simulator_neu_summary.json`). Every pair of the 1,800 images was correlated at every
shift that leaves at least 100 × 100 pixels in common, as they are and, within a class, turned
or mirrored. The thresholds come from a target-decoy method: NEU-DET holds turned copies but no
mirrored one, so mirrored images measure chance between two real textures of one class. At an
estimated false discovery rate of 3%, the search found:

- 1,034 pairs of overlapping crops (peak correlation at least 0.97) and 214 pairs of turned
  copies (at least 0.98; 171 of them turned by 90°), 37 of the 1,248 pairs across two classes,
  and two identical files (`patches_101`, `patches_105`);
- 1,091 of the 1,800 images (61%) in 276 groups, the largest of 107 images. A class holds
  between 65 (scratches) and 259 (patches) independent units, a group or a lone image, out of
  300 images;
- a calibration on true overlaps (two overlapping crops of each image, JPEG-encoded again with
  the image's own tables) puts at least 99.3% of them at or above the threshold, in every
  class.

A split by image therefore puts crops of one region on both sides, and the splits above are by
image. Of H5's 360 test images, 168 share pixels, as they are or turned, with an image of its
pool, and each of its 20 labeled sets shares pixels with 10 to 22 of them (13.5 on average). The
rules of the search were declared before it ran and amended twice, each amendment written before
the step it governs: the first null held turned copies, and the second, of phase-randomised
images, let in chance (40% at its threshold of 0.92, by the same decoys). `docs/simulator.md` keeps
the three rules and what each gave.

**H5 again, on a split that no near-duplicate group crosses (H5-G)**, pre-registered in
`docs/protocols/h5g-perception-by-group.md` and pushed before any head was fitted on that split
(`experiments/neu/run_perception_neu_groups.py`, summary in `results/neu/outputs_perception_neu_groups_summary.json`). The
split is the coil simulator's: 1,080 pool images and 360 test images, which form 208 independent
units, 62 groups of 2 to 13 crops and 146 lone images. The embeddings, the head and the size of
the 20 labeled sets are H5's. The interval resamples the labeled sets and the test groups, not
the test images: crops of one region are not independent. Before fitting anything on that split,
the run computed H5 again from the same caches and got its published numbers exactly. The first
result below is the primary analysis and alone decides H5-G; the three that follow are the
protocol's secondary analyses, reported and deciding nothing; the audit is exploratory.

- **H5-G does not hold.** DINOv2 reaches a mean macro-F1 of 0.9699 and EfficientNet-B0 0.9534: a
  gain of +0.0164, with a 95% interval from -0.0013 to +0.0383. The interval holds 0, so the
  gain is not shown on 208 groups; nor does this show that the embeddings are equal. In 2 of the
  20 sets EfficientNet-B0 does better, by at most 0.0107. Resampling the same predictions by
  image, as H5 did, gives an interval from +0.0014 to +0.0322. It would pass the criterion by
  about as little as the interval by group misses it, and only by counting the crops of one
  region as independent: this interval decides nothing. The bound by group is close to 0: run
  again after the result with other seeds, or with ten times the replicates, the same bootstrap
  puts it between -0.0021 and +0.0003 (in no protocol; the notes at the end of
  `docs/protocols/h5g-perception-by-group.md` give these looks, which decide nothing).
- With one image per group (208 images) DINOv2 reaches 0.9576 and EfficientNet-B0 0.9504: a gain
  of +0.0072, with an interval from -0.0192 to +0.0357, and EfficientNet-B0 does better in 9 of
  the 20 sets. An exact McNemar test on those images favours DINOv2 at p < 0.05 in 1 of the 20
  sets and EfficientNet-B0 in none.
- Calibration: the temperature brings the DINOv2 head's ECE from 0.0413 to 0.0219 (basic
  interval by group 0.0069 to 0.0254; target 0.05) and its Brier score from 0.0490 to 0.0456.
  All 20 of its temperatures are below 1, and none sits on the search's lower bound. For
  EfficientNet-B0: ECE from 0.0331 to 0.0301 (basic interval by group 0.0083 to 0.0356), Brier
  from 0.0735 to 0.0739; 18 of its 20 temperatures are below 1 and one sits on the lower bound.
- Below the near-duplicate thresholds, 2,758 pairs of a pool and a test image still correlate at
  0.90 or more, as they are or turned (2,775 when a pair is counted once per symmetry, as the
  protocol counts them); the simulator's decoys put most of the same-class ones down to chance.
  Leaving out of each set's test images those paired with one of its labeled images (29 to 73
  images, 54 on average) gives +0.0239 against +0.0164. As registered, this has no interval and
  decides nothing: the images left out are almost all pitted_surface, inclusion and scratches,
  so the change mixes a residual leak with the class mix and the choice of images, and it does
  not measure what these pairs are worth to either embedding.
- An audit of H5's own runs (exploratory: it reads H5's test images a second time, which H5's
  protocol had ruled out; it tests nothing and decides nothing) sorts each set's test images
  into those paired with one of its 50 labeled images (270 cases over the 20 sets), those in the
  group of one without being paired (701) and the others (6,229). On the paired images both
  heads are almost always right (DINOv2 266 of 270, EfficientNet-B0 267 of 270), so these cases
  add nothing to the gain. That does not show an equal help: at the accuracy each head has on
  the unlinked images of the same classes, DINOv2 would be right on about 259 of them and
  EfficientNet-B0 on about 247, so the pairs, if they helped, helped EfficientNet-B0 more. On
  the 701 cases in the group of a labeled image, DINOv2 is right on 666 and EfficientNet-B0 on
  622; the same reckoning gives about 665 and 637, so EfficientNet-B0 falls about 15 short of
  it there: the reckoning is rough. Without the paired images the gain is +0.0321, and on the
  unlinked images alone +0.0291, against +0.0305 on all: the audit gives no sign that H5's gain
  came from its leaks. On the unlinked cases the accuracies are 0.9750 and 0.9477, against
  0.9729 and 0.9433 on all of H5's test cases, and DINOv2's advantage on the unlinked cases is
  mostly on scratches and inclusion (accuracy 0.9265 against 0.8296, and 0.9631 against
  0.9043); the new test has 15 and 22 independent groups in these two classes. This describes
  H5's runs: no analysis by class of the new test is registered or reported, and it does not
  explain H5-G's result.

So the evidence that DINOv2 beats EfficientNet-B0 at 50 labels is weaker than H5 reported: on
the split by group the estimate is +0.0164, against +0.0305 in H5, its interval by group holds
0, and with one image per group it is +0.0072. H5 and H5-G differ by the split, the test images
and the labeled images, so the two estimates are not a before and an after of one leak, and the
comparison describes without testing: each estimate lies inside the other's interval, DINOv2's
mean hardly moves (0.9729, then 0.9699) and EfficientNet-B0's rises (0.9424, then 0.9534). The
loop keeps the DINOv2 backbone: `docs/protocols/h5g-perception-by-group.md`, pushed before this run, says that it stays
whatever H5-G gives, as the loop's design had fixed it before H5 was run (that document is not
in this repository), and why the test images do not reopen the choice. Keeping it does not rest
on a shown gain. P1's curves above still come from splits by image.

**P2 in DINOv2's space (H8)**, pre-registered in `docs/protocols/h8-clustering-dinov2.md`, pushed with its
code and its calibration before any DINOv2 partition was scored against the classes (runner
`experiments/neu/run_clustering_dinov2_neu.py`, summary `results/neu/outputs_clustering_dinov2_neu_summary.json`). On the 1,440
non-test images, k-means (k = 6, 20 seeds) is scored with an NMI that counts every near-duplicate
unit once, and the interval comes from a bootstrap that draws whole units (2,000 resamples); a
synthetic calibration chose the percentile interval before the run. DINOv2 alone, at 95% of its
variance, reaches 0.8990; fused with the 48 morphology descriptors, 0.9798: a gain of +0.0807, with
a 95% interval from -0.0743 to +0.0917. **H8 is inconclusive**: the interval holds 0 and 0.03.
On all the images, DINOv2 alone splits patches and puts inclusion with scratches at every seed,
and the fusion separates them at 19 of 20 seeds; in the resamples, each with one seed, it did so in
41.5% of them, and the resampled gains have a median of +0.003. The basic interval, which also
passed the calibration, would have excluded 0 (+0.0698 to +0.2358), as would the bias-corrected
one, which failed it: these are reported as exploratory, and the pre-registered reading stands.
Without the unit weights (H2's statistic and bootstrap), DINOv2 alone already reaches 0.9517 and
the fusion adds nothing (-0.0011, interval -0.0168 to +0.0218). None of the secondary comparisons
shows a difference after Holm's correction, among them DINOv2 against EfficientNet-B0, both at 95%
of their variance (+0.0320, interval -0.0075 to +0.1247). H8 read none of the 360 test images; the
run first recomputed H2 from its caches (all 1,800 images, as H2 did) and got its published
numbers.

Reads of the 360 test images of the simulator's split, each with its protocol: H5-G scored all
of them, once (`docs/protocols/h5g-perception-by-group.md`); 72 of them were also among H5's test images, scored by H5
(`docs/protocols/h5-perception.md`) and a second time by the audit above (`docs/protocols/h5g-perception-by-group.md`, exploratory); 119
were in at least one of H5's labeled sets. After the run nothing was scored again, but the
stored predictions were read in no protocol: by the resampling of H5 by group given with H5
above (the 72 once more), and by the reviews of the results, which recomputed the reported
numbers and looked at the predictions in other ways (the notes at the end of
`docs/protocols/h5g-perception-by-group.md` list them, with what the looks at the primary bound gave). H6 scored all
360 once more, with the 200 registered heads of its 40 loop runs
(`docs/protocols/h6-inspection-loop.md`), and a review of its results recomputed the reported numbers
from the stored predictions (its other looks are listed at the end of that protocol); its pilot
read none of them. No result per image is published.

The P1 and P2 numbers come from runs of `experiments/neu/run_neu_p1p2.py` from the images, with NumPy,
SciPy, scikit-learn and torch on one thread (the morphology features are still extracted by
one process per core) and the package versions of `requirements-lock.txt`: P1's from a run on
14 December, P2's from a run on 15 December (`--only p2`), after the Hu round-off fix. The
summary records, under `environment`, the versions of Python and of the nine packages the
numbers depend on, with the thread pools, a SHA-256 fingerprint of the 1,800 files and
the origin of the features. How far the numbers reproduce was measured on that machine:

- After the run of 14 December, a second run from the images gave the same summary,
  features, per-seed values and P2 table, byte for byte. For P2's numbers of 15
  December, a run that read the CNN embedding from the cache of 14 December and one that
  computed it again from the images gave the same features, embedding and P2 table,
  byte for byte.
- Moving NumPy from 2.5.4 to 2.5.5, as the lock did on 14 December, changed none of the
  numbers: a run from the images gave the same features, per-seed values and P2 table,
  byte for byte.
- The number of threads counts. On the machine's 12 threads, one of the 20 k-means runs
  on the CNN embedding ends in another partition (an NMI of 0.8761, where one thread
  gives 0.8782), and P2's gain, before the Hu round-off fix, was +0.0065, from -0.0141
  to +0.0188. The embedding
  changes too: 45 of its 1,800 rows differ between one thread and twelve, by at most
  2.3e-7. The script therefore runs its numerical libraries on one thread.
- The versions count more, for P1. With scikit-learn 1.8.0, NumPy 2.2.3 and SciPy 1.15.2
  in place of 1.10.0, 2.5.4 and 1.18.1, on the same embeddings, 9 of the 150 per-seed
  macro-F1 values differ, the largest by 0.154 (TypiClust at 50 labels, one seed; its
  mean over the 5 seeds, 0.8627 in the summary published before, is 0.8319 above). A
  difference of 2.3e-7 in the embedding changes one value by 0.098 (BADGE at 100 labels,
  one seed). Every value that moved belongs to TypiClust, BADGE or entropy sampling, which
  fit a model before they select (k-means, or a logistic regression on 12 labels);
  random and coreset sampling, which fit none, kept all theirs. In these runs no
  comparison of the P1 paragraph changes direction, but its figures do: with the older
  versions, TypiClust's lead at 50 labels is 0.037, not 0.006. Five seeds do not average
  these differences out. Before the Hu round-off fix, on 12 threads, P2 gave the same
  four decimals with the older versions on the earlier feature caches as with the locked
  versions on features computed again from the images.
- Another operating system or processor was not tried. The record names the ones used:
  Windows, an x64 Python on an ARM64 processor.

To reproduce: download the official NEU-DET archive, which is flat (`IMAGES/`,
`ANNOTATIONS/`), and sort the 1,800 images into one folder per class under
`steeldefect_ssl/data/neu_det/raw/`, named after the file-name prefix (`crazing`,
`inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`); the fingerprint
covers these folder names and the archive's file names and contents. Install the locked
versions (see the Quickstart), then run `python experiments/neu/run_neu_p1p2.py`: 22 minutes on the
laptop described there. The script caches the embeddings and the morphology features
under `defect_clustering/outputs_neu`, each with a record of the versions and of the
fingerprint it was computed from. A later run reads a cache only with its record and for
the same images, and says so in the summary; a cache without a record, as the script
wrote them before, is refused, and `--recompute-features` computes both again. P1 and P2
use all 1,800 images; P4 splits them into its open-set pools from the seed and the sizes
of its configuration, and writes the split in `steeldefect_ssl/data/neu_det/raw/`, next
to the class folders. NEU-DET has no published license: cite the three
works its authors list, K. Song and Y. Yan (Applied Surface Science, 2013), Y. He et al.
(IEEE Transactions on Instrumentation and Measurement, 2020) and Y. Bao et al. (IEEE
Transactions on Instrumentation and Measurement, 2021), and do not redistribute the
images.

To build the coil simulator's manifest again, copy the archive's `ANNOTATIONS/` folder to
`steeldefect_ssl/data/neu_det/annotations/` (ignored by git), or point
`STEELDEFECT_NEU_ANNOTATIONS` at a folder of NEU-DET's annotation files, and run
`python experiments/neu/run_simulator_neu.py`. The pixel search took about 50 minutes on the laptop
described there; it is cached under `steeldefect_simulator/outputs`, keyed on the search's
code, and the rest takes a minute. With the same images, the build writes the committed
manifest byte for byte (a test checks it where the images and the cache are).

## Notebooks

Six notebooks walk through the methods on synthetic data. Each is executed from start to
finish, with its outputs saved in the file, and a weekly CI job runs them again.

| Notebook | What it shows |
|---|---|
| [`flatness_clustering/notebooks/01_flatness_eda.ipynb`](flatness_clustering/notebooks/01_flatness_eda.ipynb) | the synthetic flatness profiles and the 1,105 features extracted from them |
| [`flatness_clustering/notebooks/02_clustering_demo.ipynb`](flatness_clustering/notebooks/02_clustering_demo.ipynb) | the training, step by step: internal metrics over k, four algorithms compared, k-means with k = 14, scores against the generator's classes, t-SNE, soft assignment of new coils |
| [`flatness_clustering/notebooks/03_databricks_demo.ipynb`](flatness_clustering/notebooks/03_databricks_demo.ipynb) | the code of the three Databricks jobs, run with a pandas stand-in for Spark and a local MLflow registry: features, a registered version, the alias set by hand, the assignment of new coils (the CI job `spark` runs the jobs on a real Spark session with Delta Lake) |
| [`steeldefect_active_learning/notebooks/01_active_learning_demo.ipynb`](steeldefect_active_learning/notebooks/01_active_learning_demo.ipynb) | one round of active learning: a ResNet-18 trained on a small labelled seed, uncertainty scores, clustered embeddings, the budget spread over the clusters |
| [`steeldefect_active_learning/notebooks/02_ab_testing_demo.ipynb`](steeldefect_active_learning/notebooks/02_ab_testing_demo.ipynb) | two models on the same images, how they differ, and the paired promotion gate's decision |
| [`steeldefect_active_learning/notebooks/03_pipeline_al_demo.ipynb`](steeldefect_active_learning/notebooks/03_pipeline_al_demo.ipynb) | active learning for a detection-then-classification pipeline (Roth & Small, AAAI 2008), with both models retrained every round |

## Quickstart

On a machine without a GPU, install the CPU build of PyTorch first, as CI does:
`pip install torch torchvision --no-deps --index-url https://download.pytorch.org/whl/cpu`.
`--no-deps` leaves what PyTorch depends on to the next command, which takes it from PyPI:
the PyTorch index serves these packages too, at versions that lag behind. Then:

```bash
pip install -r requirements.txt pytest   # core ML deps (pyspark/delta come from the Databricks Runtime)
pytest -q                                # tests of every package; those marked e2e run whole pipelines (-m "not e2e" skips them)
python -m steeldefect_platform.demo_industrialization
```

`requirements.txt` sets minimum versions, so these commands install the newest release of
each package. [`requirements-lock.txt`](requirements-lock.txt) gives exact versions, every
dependency included, that CI installs and tests together. To install those instead, hold
both commands to it:

```bash
pip install torch torchvision --no-deps --index-url https://download.pytorch.org/whl/cpu -c requirements-lock.txt
pip install -r requirements.txt pytest -c requirements-lock.txt
```

On Linux the lock goes with the CPU build of PyTorch only; the header of the file says why.

The last command of the first block replays the platform's operational guarantees on synthetic data:
data-quality gate and dead-letter, idempotent ingest (Delta MERGE semantics emulated
in memory), drift detection (MMD, ADWIN), MLflow promotion and rollback against a local
registry, and the jobs DAG ordering. No Databricks workspace and no GPU are needed.

Each pipeline also runs from the repository root, on synthetic data that it generates,
or that one command generates first, and writes its outputs under its package's
`outputs/` folder. The times were measured from a fresh checkout, on a 12-core ARM64
laptop CPU with Python 3.12 and no GPU; the platform demo above took 2.5 minutes.

| Pipeline | Commands | Time |
|---|---|---|
| P1 | `python -m steeldefect_active_learning.data.generate_sample_data --output_dir steeldefect_active_learning/data/sample_images`, then `python -m steeldefect_active_learning.pipeline.main_pipeline` | 1 + 3 min |
| P2 | `python -m defect_clustering.pipeline.train_pipeline` | 47 min |
| P3 | `python -m datamining.pipeline.run_pipeline` | 7 min |
| P4 | `python -m steeldefect_ssl.pipeline.run_pipeline` | 3 min |
| Flatness | `python flatness_clustering/data/generate_flatness_data.py`, then `python -m flatness_clustering.pipeline.train_pipeline` | 1 + 4 min |

- **P2** generates 19,998 images on its first run and fits on a stratified subsample of
  8,000. About 8 minutes go to the morphology descriptors of every mask, which are cached
  for the next runs. About 30 go to the group analysis and the H2 ablation's bootstrap,
  which fits its clusterings again on each resample. With `--subsample-n 2000`, a run
  takes about 15 minutes once the descriptors are cached.
- **P4**'s default is a 5-epoch smoke run. The pipeline runs end to end, but at that length
  its open-set checks fail: AUROC 0.65 with the energy scorer, against a target of 0.85,
  and none of the 3 novel families recovered. `--full` trains properly; its configuration
  file estimates 4.6 hours on the CPU it was written for.
- **P1** reads its images from `steeldefect_active_learning/data/sample_images`. The
  generator's own default folder is relative to the current one, hence `--output_dir`.

To deploy on Databricks, see [`docs/deploy-runbook.md`](docs/deploy-runbook.md)
(`databricks bundle validate / deploy / run`). CI (`.github/workflows/ci.yml`) runs on
every pull request, on every push to main and every Monday. The job `test` runs a syntax
check and the test suites with the newest release of each dependency, the CPU builds of
torch and torchvision from the PyTorch index and everything else from PyPI, and prints the
versions it resolved. The job `locked` runs the same suites with the exact versions of
`requirements-lock.txt`, whose header names the run of `test` they come from, and checks
that the installed versions are the lock's and no other. When `test` fails and `locked`
passes, the cause is a new upstream release; the Monday run shows one even without a push.
The job `spark` runs the Databricks jobs of the flatness and P2 pipelines, P1's pool build,
P3's cutting plan, P4's write of novelty candidates, the data contract's Spark store
with the A/B decision job on its CI fixture, and the drift check, on a local Spark session
with Delta Lake
(pyspark 3.5.5 and delta-spark 3.2.1, pinned because pyspark 3.5.6 and later break Delta's
table overwrite).
A fourth job executes the six notebooks, on Mondays and on demand. GitHub disables
scheduled workflows in a public repository after 60 days without activity.

## Data contract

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
compared on NEU-DET above.

The coil simulator is built (`steeldefect_simulator`). It places NEU-DET's images on
simulated coils, with three degrees of class mixing within a coil (Dirichlet concentration
α = 0.1, 1, 10). Each image gets a true severity from a declared rule: a base per class times
0.5 + 0.8 × the area of its annotated boxes, plus noise and rare outliers, raised in a scrap
band. Each coil gets a flatness profile. The near-duplicate groups found above, not images,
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

The loop's experiment, TypiClust against uniform draws (H6), ran on NEU-DET's DINOv2 embeddings
after a pilot on the pool alone (`docs/protocols/h6-pilot.md`, which recommended 17 labels) and
a protocol pushed before the run (`docs/protocols/h6-inspection-loop.md`; `experiments/neu/run_loop_h6_neu.py`,
summary in `results/neu/outputs_loop_h6_neu_summary.json`). Each of its 40 runs, 2 strategies × 20 seeds,
went through the loop's machinery in a store and a registry of its own: the oracle, the training
node, the gate (`steeldefect_loop/gate_neu.yaml`) and the promotions. The test was read once,
afterwards, by the runs' 200 registered heads.

- **H6 holds.** At 17 labels (one image per class, then one cycle of 11 picks), TypiClust's
  heads reach a mean test macro-F1 of 0.9679 and uniform draws' 0.8729: a gain of +0.0950, with
  a 95% interval from +0.0664 to +0.1319 when the seeds and the test's 208 units (near-duplicate
  groups and lone images) are resampled together. All 20 seeds favour TypiClust.
- The gain shrinks as labels accumulate: +0.0445 at 28 labels, +0.0246 at 39 and +0.0165 at 50,
  each holding after Holm's adjustment (tested because H6 holds). At 50 labels uniform draws
  reach 0.9704, H5-G's level.
- The gate decided nothing in H6. It promoted TypiClust's first challenger in 14 runs of 20 and
  uniform draws' in 5, and the runs' last champions score below their last challengers on
  average (0.9700 against 0.9869 for TypiClust): on 188 images and with these criteria, the gate
  keeps a champion longer than the test would.
- Before the run, synthetic predictions put the criterion's false-positive rate at 1.9% to 2.8%
  (nominal 2.5%), a little above it when each seed's own effect dominates the seeds' spread, as
  the protocol states.

The cutting regret is not built yet. The monitoring has its own section below.

## Serving

`steeldefect_serving` exports the loop's perception model to ONNX and serves it with ONNX
Runtime, without torch: a local inference API (FastAPI), a batch mode and a container. The
served model is DINOv2 ViT-S/14 with the head that H6's run "TypiClust, seed 0" left at
`@champion` (version 2, 17 labels). `experiments/neu/run_serving_neu.py` does not copy that head: it runs the
loop again without reading the test, and checks that the run is H6's (training images,
decisions, and the 45 files of H6's code and gate configuration) and that its head equals
H6's registered one exactly. The parity
criteria and the latency protocol were committed and pushed before the runs
(`docs/protocols/serving.md`); the model card is
`docs/model-card.md`. The model folder comes from the full rebuild at the serving run's commit,
`361d9bd` (`python run_serving_neu.py` there, 7 minutes with the DINOv2 cache); the paragraph after
the commands says why later commits cannot run it.

```bash
python experiments/neu/run_serving_neu.py --check   # its inputs' checks only
python -m steeldefect_serving serve --model steeldefect_serving/outputs/neu/model
curl -F "files=@image.jpg" http://127.0.0.1:8000/predict
python -m steeldefect_serving predict --model steeldefect_serving/outputs/neu/model \
    --input IMAGES --output predictions.csv
docker build -t steeldefect-serving .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
    -v "$PWD/steeldefect_serving/outputs/neu/model:/model:ro" -p 127.0.0.1:8000:8000 \
    steeldefect-serving
```

The rebuild cannot be run again on a commit that tracks its summary: it refuses an existing
summary and needs a clean, pushed tree. Before rerunning the loop, it also checks that every
module H6's process loaded is unchanged. The drift check's pull request changed five of them in
`steeldefect_platform`, so on later commits that check stops it as well; and since the NEU-DET
files moved out of the root, H6's record names its runners where they no longer are.

`/predict` takes up to 32 BMP, PNG or JPEG files of 1 MiB each. The body is limited while it
streams. Decoding refuses more than 2048 x 2048 pixels (read from the header), several frames,
and 16-bit or float images, which the training path would have clipped. Each answer carries the
model's content-addressed id and which classes the head's labels showed. One request is scored at
a time, a queue waits behind it, and a 503 comes beyond the queue; `/health` is never refused.
Each request logs one JSON line, without file names. The model folder is checked when it loads:
the files' digests, the backbone the head reads, the class names, and four reference images
scored with PyTorch at packaging, which must be reproduced where the model runs.

**Parity** on the 1,080 pool images (no test image read): every criterion passed.

| Check | Criterion | Measured |
|---|---|---|
| Embeddings, ONNX Runtime against PyTorch | largest difference < 1e-4 | 1.5e-6 (mean 1.2e-7) |
| The head's graph against `predict_proba` | largest difference < 1e-6 | 1.0e-15 |
| Classes end to end | differ only at near ties | agree on 1,080 of 1,080 |
| The served path against the DINOv2 cache the head was trained on | largest difference < 1e-4, same class | 1.5e-6, 1,080 of 1,080 |

PyTorch's embeddings computed in this run equal the cache's rows bit for bit.

**The head served.** In H6's single test read it scores a macro-F1 of 0.9724, 13th of the 20
TypiClust runs' last champions. The three challengers its gate kept out scored higher on the same
test (0.9806 to 0.9888), as H6 found of the gate. None was served instead: choosing by these
numbers would select on the test set.

**Latency**, on the laptop (Snapdragon X1E80100, 12 cores, on mains power), with a native ARM64
Python, ONNX Runtime 1.32, 12 intra-op threads and no spin-waiting
(`results/neu/outputs_serving_latency_win-arm64.json`):

| Cell | Median | 90th percentile |
|---|---|---|
| One image, backbone and head | 41 ms | 49 ms |
| 32 images | 1.25 s (25.6 images/s) | 1.34 s |
| Decoding and preprocessing, NEU-DET JPEG (200 x 200) | 1.0 ms | 1.5 ms |
| HTTP over loopback, 1 client, one image per request | 65 ms (15.1 images/s) | 89 ms |
| HTTP over loopback, 4 clients | 178 ms (22.3 images/s) | 195 ms |
| Cold start (digests, sessions, reference images) | 0.61 s | |

The server's peak working set was 357 MB. With ONNX Runtime's default spin-waiting, the design
review had measured one image 5 to 6 times slower on this laptop.

In the lock's x64 environment, emulated on this processor, ONNX Runtime and PyTorch were timed
in alternation (`results/neu/outputs_serving_latency_win-amd64.json`). For one image, ONNX Runtime took 109 ms
and PyTorch 113 ms; for 32 images, 1.80 s and 1.60 s. These are emulated numbers.

Serving one request per core, with one thread each, was not stable: its HTTP median was 185 ms in
a first run and 331 ms in a second, while the machine's measured load rose (the files do not
isolate the cause). The default kept 41 ms and 65 ms in both runs. The protocol's notes give both
runs.

**The container** is built and checked by the CI job `docker`. The image is 307 MB without the
model, and its 21 packages are all at the lock's versions. It runs as uid 10001, read-only and
without capabilities. Under `--cpus 2` it uses two threads. With the CI's stand-in model, it
reproduces that model's packaged reference probabilities within 7.3e-7. It is never pushed to a
registry.

The model has no out-of-distribution detection: a non-steel image still gets a class. It was
validated on NEU-DET only, and it is not meant for inspection at line rate.

## Monitoring

`steeldefect_monitoring` watches the perception in its embedding space. It has two parts: a drift
test between a reference window of coils and a current one, and a study of novelty scores for a
defect class the head never saw. The protocol was committed and pushed with its code and tests
before any of its drift statistics or novelty scores was computed on NEU-DET's images
(`docs/protocols/h7-monitoring.md`). A design review before it had computed some
on the pool's and the A/B slice's embeddings, and the protocol lists what it found. The runner
is `experiments/neu/run_monitoring_neu.py`, and the summary is in `results/neu/outputs_monitoring_neu_summary.json`. The
test's 360 images were not used: the runs read the pool's 1,080 images and the A/B slice's 360.

**The drift test** compares the two windows' DINOv2 embeddings, as the served ONNX model computes
them. Its statistic is the unbiased MMD², aggregated over six kernel bandwidths, and its p-value
comes from 500 permutations. On a line, images arrive in whole coils, each with its own mixture
of defects, so a test that permutes single images counts that coil-to-coil variation as drift.
`DriftMonitor` permutes whole coils, and refuses to run without them unless told to permute
images. The false alarms of three tests on windows of whole coils, 20 reference coils against
10 current ones drawn from the simulator's layouts (500 windows a layout, no change applied):

| Test | Class mixing 0.1 | 1 | 10 |
|---|---|---|---|
| Images permuted | 1.000 | 1.000 | 1.000 |
| One image per near-duplicate unit, images permuted | 0.914 | 0.642 | 0.186 |
| Whole coils permuted (`DriftMonitor`) | 0.036 | 0.044 | 0.064 |

The nominal level is 0.05, and each coil-permuted rate lies in its band fixed beforehand (0.025
to 0.075). On cohorts of units drawn at random, which are exchangeable, the test permuting images
alarmed on 49 of 1,000 null streams. Both level checks passed.

Power, the share of streams that alarm when every current image is changed:

| Change | Whole coils permuted, layout 1 | Exchangeable cohorts (200 and 100 units) |
|---|---|---|
| Contrast 0.8 / 0.7 / 0.6 / 0.5 | 0.095 / 0.22 / 0.645 / 0.985 | 0.23 / 0.665 / 1.0 / 1.0 |
| Gaussian blur 0.5 / 1 / 1.5 px | 0.28 / 0.815 / 0.99 | 0.85 / 1.0 / 1.0 |
| Gaussian noise 2 / 4 / 6 grey levels | 0.05 / 0.155 / 0.44 | 0.11 / 0.79 / 1.0 |

The calibrated test on whole coils alarmed at most as often as the test on exchangeable cohorts,
in each of the 15 cells measured (five amplitudes of each change; the table shows ten of them).
The two designs differ in more than the permutation: a pair of windows holds 30 coils of about
737 images on average, near-duplicates included, while an exchangeable pair holds 300 images of
distinct units. The test on whole coils exchanges only 30 coils. On exchangeable cohorts, a
shift of the class mixture was also measured, for four classes (patches, crazing,
rolled-in_scale, inclusion). Part of the current cohort was drawn from units of the class, on
top of the class's usual share among the others. A tenth of the cohort drawn this way was
detected in 0.095 to 0.125 of streams, a fifth in 0.34 to 0.46, three tenths in 0.765 to 0.90,
and two fifths or more in at least 0.995. On whole coils such a shift was not measured.

**Novelty (H7) is not shown.** Six folds each held one defect class out of the head's training.
On the A/B slice, the distance to the nearest training embedding (kNN with k = 1, the k the pilot
chose on the pool) was compared with the maximum softmax probability (MSP) as a score of novelty.
The mean gain in AUROC of kNN over MSP is -0.0241, with a 95% interval by unit from -0.0569 to
+0.0108: neither score is shown to be better. The design document's criterion for novelty, a
lower bound above 0, is not met. Per fold, with 95% intervals not adjusted for six comparisons,
the gain lies below 0 for crazing, inclusion and patches (patches' upper bound is -0.0052). It
lies above 0 for scratches (+0.1033, from +0.0609 to +0.1640), where MSP scores its lowest AUROC
(0.8876). The pilot had expected a small gain (+0.0073 at the k it chose, optimistic by
construction). Larger k did worse (-0.1158 at k = 50). An independent review recomputed H7 with
code of its own and found the same numbers. The protocol's notes give the exploratory scores,
among them the Mahalanobis distance and heads of 17 or 50 labels.

**The platform's drift check** runs this test on two campaigns of the OBT
(`steeldefect_monitoring/databricks/01_drift_check.py`; the `drift_monitor` task, run on demand
by the bundle's `steeldefect_drift_check` job). It keeps the coils of each campaign that are
complete: every row of the coil is in the campaign and has a vector of the check's embedding
model. It counts the coils it excludes. It draws at most 200 coils per campaign and at most 5
rows per coil, by one rule for both campaigns, and permutes whole coils, 1,999 times. It
refuses too few coils: the smallest exact p-value must be at most alpha / 20, and the most
extreme data must alarm with probability 0.99. That takes about six coils on each side. With
as many coils on each side, a split ties with its complement, so 3 coils against 3 can never
reach p <= 0.05. The margin covers the monitor's tie tolerance, which is absolute. It also
refuses a campaign checked before: a pair already checked, in either order, current coils
(drawn or not) of a recorded check, or the same coils compared the other way round under other
names. It records the check in `steeldefect.drift_checks`, with the number of coils it drew,
the SHA-256 of what it compared and its context. Every coil goes to
`steeldefect.drift_check_coils` and the rows compared to `steeldefect.drift_check_rows`. A test runs its draws and its test on 300 synthetic pairs of
campaigns of 30 coils, with strong coil effects and no drift, at most 10 coils of 3 rows per
campaign and 99 permutations. They alarmed on 4.0% of the pairs, and permuting the same rows
one by one alarmed on 99.7%.

The check's null hypothesis is that the coils of the two campaigns are independent draws from
one population. On a line, consecutive coils are not independent, which raises the
false-alarm rate above alpha, and campaigns differ in products, grades and schedules. An alarm
then says that the two sets of coils differ, not that
the camera or the model degraded, and the false-alarm rate on a real line is not known.
Before acting on alarms, check pairs of past campaigns believed unchanged. A check that does
not alarm did not detect a drift, which is not the same as there being none. An alarm does
not fail the task and triggers nothing: a person reads the row. Monitoring with repeated
looks at a controlled error rate needs a design of its own. The monitor is not wired into
the loop or the API, and the served model still has no novelty detection.

## Status

The repository implements MLOps patterns used in production systems (idempotent MERGE
ingestion with dead-letter and data-quality gate, jobs DAG, MLflow alias-based registry,
a drift check, A/B gate, serverless Databricks bundle, CI), validated on synthetic data
and on CPU. In the Databricks bundle, the seed, registry demo and daily OBT tasks (6 of
17) run simplified stand-in notebooks rather than the tested package (the registry demo
only registers two model versions and runs no A/B test); the header of `databricks.yml`
explains why. The A/B decision job runs the tested gate; it has not been deployed, and
no model of this repository writes the evaluation slice or the training manifests it reads
(the CI fixture writes synthetic ones, to run the job on the local store and on Delta).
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

Known limitations, not fixed yet:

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
- The drift check has not run on the deployed demo: the seeded OBT puts every coil in one
  campaign and records no embedding model (`cnn_model_uri`), so the job refuses it. No
  writer of this repository fills a campaign and a model URI together yet.

The P1 command-line run of the pipeline active learner is one labeling cycle per run: it
keeps its state between runs, and its stage weights move only after the stages were
retrained (their checkpoints changed); notebook 3 runs the whole loop, retraining
included.

## Layout

```text
steeldefect_active_learning/  P1   defect_clustering/  P2   datamining/  P3
steeldefect_ssl/              P4   flatness_clustering/     coil flatness clustering
steeldefect_platform/  OBT schema, data contract and stores, jobs DAG, MLflow registry,
                       ingestion, drift, tests
steeldefect_perception/  frozen DINOv2 backbone, calibrated head, H5 and H5-G analyses
steeldefect_simulator/   near-duplicate search, frozen split and coil layouts on NEU-DET
steeldefect_loop/        the loop: oracle, TypiClust, training node, gate, champion moves
steeldefect_serving/     ONNX export, ONNX Runtime API and batch mode, container's checks
steeldefect_monitoring/  drift test permuting whole coils, novelty scores
Dockerfile             the serving container (runtime only, model mounted read-only)
databricks.yml         Databricks Asset Bundle (serverless jobs and schedules)
experiments/neu/       the runners of the NEU-DET runs: P1 and P2, H5 to H8, the served model
results/neu/           their summaries, tracked; checks/: the calibration records
docs/                  deploy runbook, model card, the simulator's rules
docs/protocols/        the pre-registered protocols, and where their files are
docs/provenance/       moves.json: the move of the NEU-DET files out of the root
databricks/notebooks/  the bundle's stand-in notebooks
scripts/               the headline figures
```

## License

The code is released under the [MIT License](LICENSE). The license covers the code in this
repository, not datasets: the NEU-DET images are not redistributed here, and the NEU-DET
section above says how to obtain and cite them.
