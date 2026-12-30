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
| **P1: Active learning and A/B** | select the most informative images to label; decide model promotion with a paired, fail-closed statistical gate (`ab_testing/promotion.py`), which the CLI pipeline runs and reports (`ab_decision.json`, and the cover of the PDF report) on labelled predictions such as the demo set (with model checkpoints its A/B step does not read the images' labels yet, so the gate keeps A); the Databricks bundle declares an A/B decision job that runs it on a frozen slice and moves `@champion` only if it still points at the model B was compared with (not deployed yet; no task of the bundle writes the slice it reads: in this repository only the inspection loop and the CI fixture write one, each in a store of its own) | `steeldefect_active_learning/` |
| **P2: Defect regrouping** | fuse CNN and morphology features, discover defect families (mini-batch k-means by default; GMM, HDBSCAN, DP-GMM and a lightweight DeepDPM re-implementation as options); a run fits on a stratified subsample, then assigns every image through the transforms fitted on it; on Databricks, a release job registers a model version from the OBT and an hourly job assigns the new rows with the version `@champion` points at | `defect_clustering/` |
| **P3: Datamining and cutting** | severity regression (XGBoost with conformalized quantile regression), then a guillotine cutting-plan optimizer | `datamining/` |
| **P4: Self-supervised core** | self-supervised contrastive encoder (SimCLR / NT-Xent; an optional SimSiam comparison is off by default), open-set detection, generalized category discovery, continual NCM | `steeldefect_ssl/` |
| **Flatness clustering** | coil flatness profiles: statistical and ROCKET / MiniRocket features, k-means clustering (GMM, HDBSCAN and others as options); three Databricks jobs extract the features, train and register a model version, and assign new coils with the version the `@champion` alias points at, which only a person moves | `flatness_clustering/` |
| **Platform** | OBT schema, jobs DAG, MLflow registry, ingestion, a drift check of one campaign against a reference | `steeldefect_platform/`, `databricks.yml` |
| **Inspection loop** | the loop's perception (a frozen DINOv2 backbone and a calibrated head), the coil simulator that places NEU-DET's images on simulated coils, and the loop itself: annotation oracle, TypiClust, training node, A/B gate, champion moves | `steeldefect_perception/`, `steeldefect_simulator/`, `steeldefect_loop/` |
| **Cutting decision** | from a head's class probabilities to the cutting plan of a coil, and what that plan loses to the best one under the coil simulator (the cutting regret: a pilot on the pool, then H9 on the test) | `steeldefect_decision/` |
| **Serving** | the perception model exported to ONNX and served with ONNX Runtime: an inference API, a batch mode and a container | `steeldefect_serving/` |
| **Monitoring** | a drift test that permutes whole coils, and novelty scores for a defect class the head never saw | `steeldefect_monitoring/` |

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

NEU-DET is a public dataset of 1,800 hot-rolled steel strip images in six defect classes. Each
result below is reported further down, with its caveats; its run's tracked summary holds every
registered result.

| Result | Images scored | Mean scores | Gain, 95% interval | Reading | Protocol |
|---|---|---|---|---|---|
| P2 (H2): morphology fused with the EfficientNet-B0 embedding, against that embedding alone; NMI of k-means, 20 seeds | all 1,800 images | 0.8805 against 0.8757 | +0.0048, -0.0167 to +0.0144 | not met: H2 requires a gain of 0.03 and an interval above 0 | none |
| P1: TypiClust against random sampling at 100 labels; macro-F1, 5 seeds | the test sets of five splits by image | 0.9071 against 0.9396 | no interval | TypiClust's mean is 0.0325 lower: active learning saves no labels at that budget | none |
| H5: DINOv2 against EfficientNet-B0, a head on 50 labels; macro-F1, 20 labeled sets | H5's 360 test images, split by image | 0.9729 against 0.9424 | +0.0305, +0.0143 to +0.0469 | holds on this split by image; by unit, exploratory: +0.0129 to +0.0494 | [H5](docs/protocols/h5-perception.md) |
| H5-G: the same, on a split that no near-duplicate group crosses | the simulator's 360 test images, in 208 units | 0.9699 against 0.9534 | +0.0164, -0.0013 to +0.0383 | does not hold: the gain is not shown on 208 groups; by place, exploratory: -0.0012 to +0.0436 | [H5-G](docs/protocols/h5g-perception-by-group.md) |
| H8: morphology fused with DINOv2, against DINOv2 alone; unit-weighted NMI of k-means, k = 6, 20 seeds | 1,440 non-test images, in 777 units | 0.9798 against 0.8990 | +0.0807, -0.0743 to +0.0917 | inconclusive: the interval holds 0 and 0.03 | [H8](docs/protocols/h8-clustering-dinov2.md) |
| H6: TypiClust against uniform draws in the loop, at 17 labels; macro-F1, 20 seeds | the simulator's 360 test images, in 208 units | 0.9679 against 0.8729 | +0.0950, +0.0664 to +0.1319 | holds; by place, exploratory: +0.0672 to +0.1334 | [H6](docs/protocols/h6-inspection-loop.md) |
| H9: the cutting plans made with the loop's last champion, against those made with its first, under the coil simulator; worth of a coil in m² of grade A, 20 seeds | the simulator's 360 test images, in 208 units, laid on 3,513 coils | 1,279.19 against 1,277.44 | +1.76, +1.23 to +2.28 | holds: 0.14% of a coil's worth, with a sign that was expected | [H9](docs/protocols/h9-cutting-regret.md) |
| H7: kNN distance (k = 1) against the maximum softmax probability as a novelty score; AUROC, six held-out classes | the A/B slice's 360 images, in 188 units | 0.9388 against 0.9629 | -0.0241, -0.0569 to +0.0108 | not shown: neither score is shown to be better | [H7](docs/protocols/h7-monitoring.md) |

The readings of H5 to H9 were fixed in their protocols before each run; P1 and P2 had no protocol.
H10, which reads two other sets, is [further down](#two-more-public-sets-audited).
An interval that holds 0 shows neither a gain nor an equality. P1's splits are by image, as H5's:
NEU-DET is made mostly of overlapping crops (1,586 of the 1,800 images show a place that another one
shows), so a split by image puts crops of one region on both sides. P2 clusters all 1,800 images,
and its NMI and its bootstrap count images, not near-duplicate units. H5-G's interval by image
(+0.0014 to +0.0322) decides nothing. The runners, summaries and checks of each protocol:
[docs/protocols/README.md](docs/protocols/README.md).

**The units of this table are not places of steel.** They are the groups of crops that the
simulator's search found, and a second search, made after these runs, says that it had missed most
of the pairs ([docs/neu-photographs.md](docs/neu-photographs.md)). The 1,800 images come from 491
photographs at most, which show 460 places at most. Of the 360 test images of the simulator's split,
at least 185 show steel that an image of its pool shows, and 255 are of a place of the pool; the
test's 208 units are 147 places. The heads of H5-G, H6 and H9 learned from 6 to 50 labeled images of
that pool, which show the places of fewer test images: of 95 on average for H5-G's sets of 50, and
for H6's sets of 17, of 50 with uniform draws and 55 with TypiClust. At least 17, 6 and 5 of these,
on average, share steel with a labeled image. H7's heads learned from 812 to 900 images of the pool,
which show the places of 149 to 183 of the 300 images of the A/B slice whose class each head knows.
The readings of H5 to H9 stay as they were registered. But the scores may be higher than on steel
that a model has never seen, and the intervals count more units than there are places. For H5-G and
H6 they were computed again by place ([docs/protocols/by-place.md](docs/protocols/by-place.md),
exploratory): H5-G's is 1.13 times as wide as the registered one, and H6's 1.01, 1.16, 1.23 and 1.21
times at 17, 28, 39 and 50 labels. The bullets below give them, with the gains on the test images
whose place no labeled image shows. Those images are fewer, and their classes are mixed otherwise: a
gain that moves there is not shown to come from the places seen. H5, H7, H8 and H9 were not read
again by place: their intervals are likely too narrow, by an amount that has not been computed.

P1 and P2 were evaluated on NEU-DET (`experiments/neu/run_neu_p1p2.py`, summary in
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
  the gain to reach 0.03 and the interval to lie above 0, so H2 is not met.
  Earlier numbers, and the fixes that changed them:
  [docs/results-neu.md](docs/results-neu.md#p2-earlier-numbers-and-the-fixes-that-changed-them).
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
  These figures depend on the library versions: with older ones, TypiClust's lead at 50 labels is
  0.037, not 0.006 ([docs/results-neu.md](docs/results-neu.md#reproducing-the-numbers)).

The inspection loop's perception (`steeldefect_perception`) was compared on the same
images under a protocol committed before any result (`docs/protocols/h5-perception.md`;
`experiments/neu/run_perception_neu.py`, summary in `results/neu/outputs_perception_neu_summary.json`). The split is
by image, 1,080 pool / 360 validation / 360 test images, with seed 2026.

- **Perception, H5**: a multinomial logistic head was trained on 50 labeled images. With
  a frozen DINOv2 ViT-S/14 embedding, it reaches a mean macro-F1 of 0.9729 on the 360 test
  images; with the frozen EfficientNet-B0 embedding above, 0.9424. The gain is +0.0305,
  with a 95% interval from +0.0143 to +0.0469. The interval comes from a paired bootstrap
  that resamples the 20 labeled sets and the test images together, with 2,000
  replicates. It lies above 0, so H5 holds on this split by image; resampling the 274 units that
  the simulator's search makes of its 360 test images (39 groups of crops and 235 lone images)
  gives +0.0129 to +0.0494 (exploratory, in no protocol, and reported after it was seen:
  `experiments/neu/run_perception_neu_h5_by_group.py`, from the predictions the audit below computed again;
  summary in `results/neu/outputs_perception_neu_h5_by_group_summary.json`). That interval allows for
  the crops of one region that this search found among the test images, not for the others (these
  274 units are 188 places), nor for the pixels they share with the pool. On a split
  by near-duplicate group the gain is not shown (H5-G, below).
  - In 2 of the 20 sets, EfficientNet-B0 does better, by at most 0.0084. In 11 sets, an
    exact McNemar test favours DINOv2 at p < 0.05; in none does it favour
    EfficientNet-B0 (the test counts the 360 test images as independent pairs; 241 of them
    show a place that another of them shows).
  - A temperature fitted by cross-validation within the 50 labels brings the DINOv2
    head's ECE from 0.0469 to 0.0208 (basic bootstrap interval 0.0105 to 0.0237; target
    0.05) and its Brier score from 0.0472 to 0.0424. All 20 temperatures are below 1:
    the regularised head is underconfident. In 5 sets the temperature sits at the
    search's lower bound of 0.05, where the likelihood of the out-of-fold predictions was
    still rising.
  - For EfficientNet-B0 the temperature does not help: ECE from 0.0365 to 0.0374 (basic
    bootstrap interval 0.0193 to 0.0433), Brier from 0.0826 to 0.0889.
  - Embedding the 1,800 images with DINOv2 took 103 and 175 seconds in two runs on the
    12 threads of the development machine; the budget was 10 minutes. One thread and
    twelve give the same embeddings.
  - A second run, which computed both embeddings again from the images, gave the same
    results, set by set; the summary is that run's. Both ran with the versions of
    `requirements-lock.txt`, timm included.
  - DINOv2's weights are checked against their SHA-256, and the embedding equals the reference
    implementation's when both resample the position embedding as DINOv2's own code does:
    [docs/results-neu.md](docs/results-neu.md#h5-the-weights-and-the-reference-implementation).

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
  between 65 (scratches) and 259 (patches) units, a group or a lone image, out of 300 images;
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

This search missed most of the pairs, so it counts too few pairs, too few images that share pixels
and too many units. A second one, on the grain of the steel, links 3,680 pairs, of which the first
had 1,151, and none of the 37 across two classes
([docs/neu-photographs.md](docs/neu-photographs.md)). 1,586 images show a place that another one
shows; a class holds 23 (scratches) to 126 (rolled-in_scale) places at most; and in a random split
of the images, four fifths of them for training, 84% of the test images share steel with a training
image. On H5's split, 275 of the 360 test images share steel with an image of the pool, and 25 to 48
with an image of each labeled set (36.4 on average). To split NEU-DET, use the groups of that page's
list, not the images nor the groups of this first search.

**H5 again, on a split that no near-duplicate group crosses (H5-G)**, pre-registered in
`docs/protocols/h5g-perception-by-group.md` and pushed before any head was fitted on that split
(`experiments/neu/run_perception_neu_groups.py`, summary in `results/neu/outputs_perception_neu_groups_summary.json`). The
split is the coil simulator's: 1,080 pool images and 360 test images, which form 208 units, 62
groups of 2 to 13 crops and 146 lone images. The embeddings, the head and the size of
the 20 labeled sets are H5's. The interval resamples the labeled sets and the test groups, not
the test images: crops of one region are not independent. Before fitting anything on that split,
the run computed H5 again from the same caches and got its published numbers exactly. The first
result below is the primary analysis and alone decides H5-G. The protocol's six secondary analyses
are reported and decide nothing: H5's interval by image, in the same bullet; one image per group,
with its McNemar tests; the calibration; the analysis below the thresholds; and H5 beside H5-G,
after the audit. The audit is exploratory.

- **H5-G does not hold.** DINOv2 reaches a mean macro-F1 of 0.9699 and EfficientNet-B0 0.9534: a
  gain of +0.0164, with a 95% interval from -0.0013 to +0.0383. The interval holds 0, so the
  gain is not shown on 208 groups; nor does this show that the embeddings are equal. In 2 of the
  20 sets EfficientNet-B0 does better, by at most 0.0107. Resampling the same predictions by
  image, as H5 did, gives an interval from +0.0014 to +0.0322. It would pass the criterion by
  about as little as the interval by group misses it, and only by counting the crops of one
  region as independent: this interval decides nothing. The bound by group is close to 0: run
  again after the result with other seeds, or with ten times the replicates, the same bootstrap
  puts it between -0.0021 and +0.0003 (in no protocol; the notes at the end of
  `docs/protocols/h5g-perception-by-group.md` give these looks, which decide nothing). Read again by
  place of steel, with the test's 147 places as units, the interval runs from -0.0012 to +0.0436. On
  the test images whose place no labeled image shows, at least 241 for each labeled set, the gain is
  +0.0174 (-0.0085 to +0.0461). Both intervals hold 0. These two readings are exploratory, their
  plan committed first ([docs/protocols/by-place.md](docs/protocols/by-place.md)), and change
  nothing of what H5-G says.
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
- An audit of H5's own runs (exploratory: it reads H5's test images again, which H5's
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
  unlinked images alone +0.0291, against +0.0305 on all: by these pairs, the audit gave no sign that
  H5's gain came from its leaks. But they are the first search's pairs. By the list of
  [docs/neu-photographs.md](docs/neu-photographs.md), 1,435 of the 6,229 unlinked cases are of a
  place that a labeled image shows, 778 of them in inclusion and scratches, and 269 share steel with
  one: the question stays open. On the unlinked cases the accuracies are 0.9750 and 0.9477, against
  0.9729 and 0.9433 on all of H5's test cases, and DINOv2's advantage on the unlinked cases is
  mostly on scratches and inclusion (accuracy 0.9265 against 0.8296, and 0.9631 against 0.9043); the
  new test has 15 and 22 groups in these two classes, which are 10 and 14 places. This describes
  H5's runs: no analysis by class of the new test is registered or reported, and it does not explain
  H5-G's result.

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
synthetic calibration chose the percentile interval before the run. H8 read none of the 360 test
images; the run first recomputed H2 from its caches (all 1,800 images, as H2 did) and got its
published numbers.

- DINOv2 alone, at 95% of its variance, reaches 0.8990; fused with the 48 morphology descriptors,
  0.9798: a gain of +0.0807, with a 95% interval from -0.0743 to +0.0917. **H8 is inconclusive**:
  the interval holds 0 and 0.03. With ten other generators for the bootstrap's draws, the lower
  bound ranged from -0.0753 to -0.0634 and the upper from +0.0888 to +0.0920, all inconclusive.
- None of the secondary comparisons shows a difference after Holm's correction, and none has an
  interval wholly below 0: H2's pair with DINOv2 in place of EfficientNet-B0 (the fusion against
  DINOv2 reduced to 50 components), +0.0808 (-0.0702 to +0.0910); EfficientNet-B0's matched pair,
  +0.0079 (-0.0237 to +0.0387); H2's own pair with H8's statistic, +0.0109 (-0.0166 to +0.0375); DINOv2
  against EfficientNet-B0, both at 95% of their variance, +0.0320 (-0.0075 to +0.1247; an adjusted
  p-value of 0.50, the others 1.0); one image per unit, +0.0821 (-0.0722 to +0.0907).
- With the unit weights, on the 1,440 images, DINOv2 alone splits patches and puts inclusion with
  scratches at every seed; the fusion keeps patches whole and separates inclusion from scratches at
  19 of 20 seeds. From seed to seed, DINOv2 alone then gives nearly the same partition (an ARI of
  0.9972 on average, 0.9913 at least), and the fusion a less stable one (0.9758 on average, 0.7647
  at least, at seed 50).
- Without the unit weights (H2's statistic, bootstrap and basic interval), DINOv2 alone already
  reaches 0.9517 and the fusion shows no gain (-0.0011, interval -0.0168 to +0.0218). There, DINOv2
  alone does not take the partition above: the primary's gain comes with the weighting that counts
  every unit once.
- Exploratory: in the resamples, each fitted with one seed, the fusion reached an NMI of 0.97 or more
  in 41.5% of them and DINOv2 alone in 20.8%, and the resampled gains have a median of +0.0026. The basic
  interval, which also passed the calibration, would have excluded 0 (+0.0698 to +0.2358), as would
  the bias-corrected one, which failed it: these are reported as exploratory, and the
  pre-registered reading stands.

The inspection loop ([docs/inspection-loop.md](docs/inspection-loop.md#the-loop)) runs the
perception, the simulator's split and the A/B gate together; its gate scores one image per near-duplicate group of
the A/B slice, 188 images.

The loop's experiment, TypiClust against uniform draws (H6), ran on NEU-DET's DINOv2 embeddings
after a pilot on the pool alone (`docs/protocols/h6-pilot.md`, which recommended 17 labels) and
a protocol pushed before the run (`docs/protocols/h6-inspection-loop.md`; `experiments/neu/run_loop_h6_neu.py`,
summary in `results/neu/outputs_loop_h6_neu_summary.json`). Each of its 40 runs, 2 strategies × 20 seeds,
went through the loop's machinery in a store and a registry of its own: the oracle, the training
node, the gate (`steeldefect_loop/gate_neu.yaml`) and the promotions. The test was read once,
afterwards, by the runs' 200 registered heads. Two outcomes from the test's images prompted the pilot,
and with it the move from the design document's 50 labels to 17: H5-G's 0.9699 and P1's curve
(`docs/protocols/h6-inspection-loop.md`, The test images).

- **H6 holds.** At 17 labels (one image per class, then one cycle of 11 picks), TypiClust's
  heads reach a mean test macro-F1 of 0.9679 and uniform draws' 0.8729: a gain of +0.0950, with
  a 95% interval from +0.0664 to +0.1319 when the seeds and the test's 208 units (near-duplicate
  groups and lone images) are resampled together. All 20 seeds favour TypiClust. Read again by place
  of steel, with the test's 147 places as units (exploratory, its plan committed first:
  [docs/protocols/by-place.md](docs/protocols/by-place.md)), the interval runs from +0.0672 to
  +0.1334. On the test images whose place neither strategy's labels show, at least 259 for each
  seed, the gain is +0.0938 (+0.0617 to +0.1362).
- The gain shrinks as labels accumulate: +0.0445 (+0.0258 to +0.0679) at 28 labels, +0.0246
  (+0.0106 to +0.0412) at 39 and +0.0165 (+0.0052 to +0.0312) at 50, with Holm's adjusted p-values
  all at 0.0015: each holds (tested because H6 holds). At 6 labels, where both strategies hold the
  same initial set, their heads predicted alike. The learning curves, at 6, 17, 28, 39 and 50
  labels: TypiClust 0.8142, 0.9679, 0.9789, 0.9849 and 0.9869; uniform draws 0.8142, 0.8729,
  0.9344, 0.9604 and 0.9704 (at 17 labels the SD over the seeds is 0.0134 for TypiClust and 0.0630
  for uniform draws). At 50 labels uniform draws reach 0.9704, H5-G's level. Read again by place
  (exploratory, as above: each budget holds as it was registered), each taken by itself, the three
  intervals run from +0.0236 to +0.0725 at 28 labels, +0.0111 to +0.0488 at 39 and +0.0055 to
  +0.0370 at 50; on the images left, at least 243, 233 and 221 for each seed, the gains are +0.0440
  (+0.0085 to +0.0780), +0.0251 (+0.0006 to +0.0527) and +0.0194 (-0.0002 to +0.0468). So at 50
  labels the gain is not shown on the images left. There, the bounds at 39 and 50 labels, +0.0006
  and -0.0002, are nearer to 0 than the noise of the 2,000 draws, about 0.0008 by the width of these
  intervals: with another generator, either could fall on the other side.
- One image per group: +0.0894 (+0.0607 to +0.1228) on the 208 images; by image, +0.0950 (+0.0682
  to +0.1291), a little narrower than by group. Calibration at 17 labels, means over the 20 seeds:
  an ECE of 0.0352 and a Brier score of 0.0524 for TypiClust's heads, 0.0863 and 0.1905 for uniform
  draws'. TypiClust's 17 labels are nearer equal shares (a total-variation distance of 0.1054 against
  0.1657), more often share a group with another label (21% against 12%), and cover fewer units
  (14.9 against 15.95).
- The gate decided nothing in H6. It promoted TypiClust's first challenger in 14 runs of 20 and
  uniform draws' in 5, and the runs' last champions score below their last challengers on
  average (0.9700 against 0.9869 for TypiClust): on 188 images and with these criteria, the gate
  keeps a champion longer than the test would. At the second, third and fourth cycles it promoted
  5, 3 and 2 of TypiClust's challengers and 11, 5 and 2 of uniform draws'; uniform draws' last
  champions score 0.9382, against 0.9704 for their last challengers. The runs' last champions hold
  6 to 50 labels. The decisions, their conclusions and the criteria that failed, cycle by cycle, are
  in the summary (`results.gate`).
- Before the run, synthetic predictions put the criterion's false-positive rate at 1.9% to 2.8%
  (nominal 2.5%), a little above it when each seed's own effect dominates the seeds' spread, as
  the protocol states.

H9 asks what the loop's labels are worth to a cutting plan, under the coil simulator. It followed a
pilot on the pool alone ([plan and results](docs/protocols/h9-pilot.md)) and a protocol pushed
before the run (`docs/protocols/h9-cutting-regret.md`; `experiments/neu/run_regret_neu.py`, summary
in `results/neu/outputs_regret_neu_summary.json`). The simulator lays the 360 test images on coils,
200 times over: 3,513 coils. Each coil is cut into pieces, and a piece has the grade of its worst
defect. A severity model, taught by measured defects, gives the chance of each grade from a defect's
class and area; a head gives the class probabilities; the plan is the one of highest expected worth
under the two ([how a plan is made and
valued](docs/inspection-loop.md#the-cutting-decision-and-its-regret)). In each of H6's 20 TypiClust
runs, the plans of the last champion, the head that the gate left in place (17 to 50 labels), are
compared with those of the first (6 labels); in one run they are the same head. Worth is in m² of
grade A, the best one: a square metre of B counts for 0.7, of C for 0.4, of scrap for 0.05, and a
cut costs 10.

- **H9 holds.** The last champions' plans are worth more than the first's: the gain is +1.76 m² of
  grade A a coil, with a 95% interval from +1.23 to +2.28, or 0.14% of what a coil is worth with the
  first champions' plans. The labels take away 89% (80% to 99%) of the loss due to the class, that
  is, of what the first champions' plans lose to those made with the true classes. Both values fall
  inside the intervals that the pilot had announced, 1.06 to 2.32 m² and 68% to 92%. The interval
  counts the 20 runs, the test's 208 near-duplicate units and their placements on the coils; it
  takes the severity model as given, and covers neither another pool nor another slice for the gate.
  The estimate has the other sign on coils with a scrap band, a stretch where the simulator raises
  every defect to scrap and which no plan foresees. Had every coil one (15% do), the gain would be
  -0.49 (-0.82 to -0.15), after -0.80 on the pool. Its interval also lies below 0 with a cut at 20
  m², -1.71 (-2.62 to -0.81), and at 40, -4.98 (-6.26 to -3.69), and, with a cut at 10, for the two
  other ways of mixing the classes: -1.33 (-1.74 to -0.93) with about two of the six classes on a
  coil (α = 0.1) and -0.33 (-0.66 to -0.003) with about four (α = 10), against about three and a
  half at the declared α = 1. These gains on coils with a band are described, not tested, and their
  intervals, not adjusted for their number, are rough: the noise of the coils that was taken off
  them is larger than the part that comes from the images. With this noise left in, the first and
  the last would hold 0 (-1.05 to +0.07, and -0.87 to +0.21).
  - This is a simulator, and no plant is described. Its rule links a defect's severity to its class
    by hand, and the price of a cut, the grade values and the smallest piece are assumptions.
  - The sign was close to a foregone conclusion: the simulator makes a defect's severity depend on
    its class, the severity model has learned that rule, and the plans use the class probabilities.
    On the pool the gain was above 0 on each of the three folds. The way a plan is made was also
    chosen after explorations on the pool, with a cut at 20 m²: it gave a gain in 60 cases of 60,
    and the plan first designed, which trusts the likeliest severity, in 37. What the test adds is
    the size on these images.
  - Two things are given to the plans for free: a severity model taught by 1,067 measured defects
    with their true classes, and the annotated area of every defect, each being found, at its true
    place. H9 does not say that a few labels are enough for cutting: on the pool, to have 120
    measured defects only, or no area, cost the plans more than the labels brought them.
  - The size rests on the order of the six base severities, one a class, set by hand: on the pool,
    with the same severities dealt to the classes in 50 other orders, the gain goes from 0.3 to 2.1
    m² (median 1.2), against 2.0 in the simulator's order. It rests on a severity model that is
    right: with the model of the simulator's order left in place, the gain is below 0 in 47 of the
    50. It rests on the first champion's lack of confidence, since a temperature cannot be fitted on
    6 labels: over surer first champions, the gain on the test is +1.13 (+0.73 to +1.54; described,
    not tested). And it rests on coils closed at 20 images, about 12 near-duplicate units, and on a
    test that holds as many images of each class.
  - H9 compares two heads of the same runs, the second taught by more labels. It does not say that
    the labels TypiClust chose are worth more to the plans than as many drawn at random.
  - It is the third pre-registered hypothesis read on these images as a test, after H5-G and H6, and
    the second on H6's heads.
- At the other prices of a cut, tested because H9 holds, the gain is +1.05 (+0.77 to +1.34) at 5 m²,
  +3.17 (+2.27 to +4.07) at 20 and +5.23 (+3.84 to +6.62) at 40, with Holm's adjusted p-values all
  below 0.000001: a gain is shown at each.
- The other gains are described, not tested, each interval taken by itself. From 6 labels to 17 the
  plans gain +1.65 (+1.19 to +2.10), from 17 to 28 +0.26 (+0.06 to +0.46), from 28 to 39 +0.04
  (-0.02 to +0.09) and from 39 to 50 +0.01 (-0.01 to +0.03). With the plan first designed, on the
  likeliest severity, the gain is +1.68 with an interval that holds 0 (-1.07 to +4.43): with it, H9
  would not have held.
- The severity model's 90% intervals pass the design's criterion, to hold between 87% and 93% of the
  severities that the simulator drew for the 360 images: they hold 91.1% with the true classes and
  91.0% with those that the last champions name.
- The other readings are in the notes at the end of the
  [protocol](docs/protocols/h9-cutting-regret.md). The gains at the two other values of α, had no
  coil a band, with the severities drawn once and with a cautious plan have intervals above 0. The
  better the classes, the more area is expected to fall short of the grade that its piece was
  promised: 8.9 m² a coil with the last champions' plans, against 5.8 with the first's.

Reads of the 360 test images of the simulator's split, in time order, each with its protocol when it
had one:

- P4 ran on NEU-DET on 22 June 2026, in no protocol, on the pools tracked in
  `steeldefect_ssl/data/neu_det/raw/`: it scored 97 of them against their classes, fitted on the
  labels of 33 others, and trained its encoder on 162 more without their labels. Its category
  discovery scored the 33 as well, and its continual step took the classes of 30 of the 97 to add the
  two classes it had held out. Its results on NEU-DET are not in this repository.
- P1's curve, by image, held about 30% of them in each of its five test sets, and the others in its
  pools of 1,260 images, from which up to 800 were labeled. P2 (H2) clustered all 1,800 images, these
  360 included, and scored its partitions against their classes. Neither had a protocol. Both were
  first run on 22 June 2026 and run again since: P2 at each of its corrections, and both to record
  P1's whole curve, to take the locked library versions and to measure how far the numbers reproduce
  ([docs/results-neu.md](docs/results-neu.md#reproducing-the-numbers)); P1 had no correction. The
  numbers above come from runs of 14 December (P1) and 15 December (P2).
- 72 of them were among H5's test images, scored by H5 in its two runs, which gave the same results
  (`docs/protocols/h5-perception.md`); 119 were in at least one of H5's labeled sets.
- The simulator (its near-duplicate search on 16 and 17 December; `docs/simulator.md`) read the
  pixels, the classes and the annotated boxes of all 1,800 images, these 360 included, and drew the
  split from its groups, with 60 test images per class. The synthetic checks made before H5-G, and
  later before H6's pilot and H6, used the test's classes and units, and H9's pilot the sizes of its
  units, class by class. None of this scored a model on them.
- H5-G scored all of them, once (`docs/protocols/h5g-perception-by-group.md`). Its run first computed
  H5 again, H5's 72 included, to check that H5's numbers came back; its audit (exploratory) read those
  predictions. After the run no head of H5-G scored them again, but the stored predictions were read
  in no protocol: by the resampling of H5 by group given with H5 above (the
  72 once more), and by the reviews of the results, which recomputed the reported numbers and
  looked at the predictions in other ways (the notes at the end of
  `docs/protocols/h5g-perception-by-group.md` list them, with what the looks at the primary bound
  gave).
- H6 scored all 360 once more, with the 200 registered heads of its 40 loop runs
  (`docs/protocols/h6-inspection-loop.md`), and a review of its results recomputed the reported
  numbers from the stored predictions (its other looks are listed at the end of that protocol); its
  pilot read none of them.
- The serving run scored none of them: from the test predictions H6 saved, it computed the served
  head's test macro-F1, its rank among the 20 TypiClust runs' last champions, and the test macro-F1
  of the three later challengers of its run that the gate kept out; during the code review, a reviewer opened those predictions to check their shapes, seed order and versions, and
  computed no score (`docs/protocols/serving.md`).
- H8 computed H2 again as P2 did, clustering all 1,800 images and scoring the partitions against
  their classes, in its design review, in its runner's check and in its run: H2's published numbers
  came back each time. The runner read nothing else of these images
  (`docs/protocols/h8-clustering-dinov2.md`). The check modes of H5-G's and H8's runners compute
  H5's and H2's published numbers again from the caches, whenever they are run, and give nothing new.
- H9 read the class probabilities that H6's TypiClust heads had given to these images, from the
  predictions that H6 saved: no head scored them again. It planned the coils on which the simulator
  lays these images from these probabilities, and valued the plans from the true classes and the
  annotated areas, on average over the simulator's noise and scrap bands; one secondary reading and
  the severity criterion used the severities that it drew. The reference plans were made with the
  true classes, with the class unknown, or with the rule's own chances
  (`docs/protocols/h9-cutting-regret.md`). Before it was registered, its tests and a review had laid
  these images on coils with invented probabilities, and had planned with the true classes too: the
  review's trial printed a first figure of the severity criterion with the true classes and of the
  reference plans, and no setting or rule was changed because of them. The review of its results
  recomputed the reported numbers from the saved predictions (its looks are listed at the end of
  that protocol).
- The search for the photographs behind NEU-DET (28 to 30 December;
  [docs/neu-photographs.md](docs/neu-photographs.md)) read the pixels and the names of all 1,800
  images, these 360 included. It scored no model.
- The reading of H5-G and H6 by place (30 December;
  [docs/protocols/by-place.md](docs/protocols/by-place.md)) read once more the predictions that
  their runs had saved for these images. No head scored them again.

No result per image is published.

How far the P1 and P2 numbers reproduce, and how to place NEU-DET's images and build the
simulator's manifest again: [docs/results-neu.md](docs/results-neu.md#reproducing-the-numbers).

## Two more public sets, audited

Two other public sets of strip images, X-SDD (hot-rolled, 1,360 images) and CR7-DET (cold-rolled,
4,140 images), were first read to the pixel, without a model
([docs/strip-sets.md](docs/strip-sets.md)). Both sets repeat themselves. Draw one file in five at
random for a test: 61% of CR7-DET's test files then share pixels with a file that is left to learn
from, and 33% of X-SDD's show a mark that such a file shows. What their images are worth to a line
is H10, below.

- CR7-DET's files are windows cut from larger photographs, and the windows overlap: 2,970 files
  (72%) share pixels with another one, and the 4,140 files show 2,330 pieces of strip. 3,801 files
  are 128 real rows out of 400, and the other rows are their mirror copy. The 11,020 boxes are 3,732
  defects once the copies and the overlaps count once.
- In X-SDD, nine files are copies of another one, 160 pairs of photographs follow each other and
  overlap, 33 other pairs show one place or one texture again, and one name shows the print of a
  roll, which comes back from file to file.

The pixels that two files of CR7-DET share were annotated twice: in 84% of the cases, a box has a
counterpart in the other annotation at an intersection over union of 0.5. The tracked lists
(`steeldefect_perception/manifest/`) give the group of each file, by which the two sets can be
split: 1,970 groups in CR7-DET and 960 in X-SDD.

### H10: would their images have named a defect that a line never labeled?

A line has labels of its usual defects, and one that it has never labeled appears on a coil. Would
the images that other public sets hold under this defect's name have named it? **For the scratches
of X-SDD, yes. For its scale, yes too, but two other names do as well. For inclusions and pits, no.
For the linear defects of CR7-DET, it is not shown.**

In each of six cases, X-SDD or CR7-DET plays the line, and one of its defects is the new one. The
other sets, NEU-DET among them, hold images under its name (matched by hand before the run:
CR7-DET's notice describes its *linear* defects as scratches). A head on the loop's frozen backbone
learns the name from these images, against the other defects of their sets and the usual defects of
one half of the line, and is tested on the other half. Then each of those other defects teaches the
name in its turn, in the place of the right one. A search found no photograph that two of the sets
hold. The plan, the code and a pilot on invented vectors were pushed before any image of X-SDD or
CR7-DET was embedded ([docs/protocols/h10-outside-names.md](docs/protocols/h10-outside-names.md)).

*S* is the share of the new defect's images that the head names when it also gives the name, by
mistake, to one image in ten of the usual defects, on average over these defects. The images *would
have named* the defect if the interval of *S* lies above 0.50, and would not if it lies below; if it
holds 0.50, this is *not shown*. The last column is the AUROC of the head, the new defect against a
usual one, less that of a *novelty score* that needs no image of the new defect: H7's two
([Monitoring](#monitoring)), put together.

| Case | The line | The new defect | Its name elsewhere | S, its interval | Reading | AUROC, less that of the novelty score |
|---|---|---|---|---|---|---|
| 1 | X-SDD | oxide scale of temperature system | NEU-DET's rolled-in_scale | 0.71, 0.51 to 0.92 | would have named it | -0.006, -0.065 to +0.052 |
| 2 | X-SDD | surface scratch | NEU-DET's scratches and CR7-DET's linear | 0.99, 0.98 to 1.00 | would have named it | +0.085, +0.034 to +0.136 |
| 3 | X-SDD | slag inclusion | NEU-DET's inclusion and CR7-DET's inclusions | 0.04, 0.00 to 0.10 | would not have named it | -0.612, -0.706 to -0.517 |
| 4 | CR7-DET | linear | NEU-DET's scratches and X-SDD's surface scratch | 0.65, 0.48 to 0.81 | not shown | +0.011, -0.038 to +0.060 |
| 5 | CR7-DET | inclusions | NEU-DET's inclusion and X-SDD's slag inclusion | 0.02, 0.00 to 0.06 | would not have named it | -0.579, -0.643 to -0.515 |
| 6 | CR7-DET | pits | NEU-DET's pitted_surface | 0.07, 0.00 to 0.13 | would not have named it | -0.443, -0.517 to -0.369 |

- **By the plan's rule, a line would load the outside images, before a first coil shows the defect,
  in one case of six**: the scratches of X-SDD (case 2). They are named, none of the nine other
  names of these sets does as well, and the images tell them better than the novelty score does.
  Even so, this head also calls 32% of the slag inclusions scratches. The case rests on 121 images
  in eight blocks, each of which may be one coil.
- In case 1, the interval of *S* barely lies above 0.50: it starts at 0.507. NEU-DET's crazing and
  its pitted surface name this scale at least as often as its rolled-in scale does, so nothing shows
  that the right name matters.
- The inclusions of the other sets name neither X-SDD's nor CR7-DET's (cases 3 and 5), and NEU-DET's
  pitted surface does not name CR7-DET's pits (case 6): *S* is 0.04, 0.02 and 0.07. In these three
  cases the novelty score does better. In case 4, *S* is not shown to lie above 0.50, though no
  other name does as well.
- Ten labels of the line's own tell the new defect better than the outside images in each case,
  three do in cases 1, 2, 3, 5 and 6, and a single one in cases 1, 3, 5 and 6. At CR7-DET such
  labels come from as many groups, not from one coil, which favors them.

All this is told after the fact, from labels of the new defect that a line does not have before that
coil. *S* does not say how many of the names given are right: in case 2, 62% if the new defect is
one image in seven, and 9% if it is one in a hundred. The bar of one in ten was set on the tested
images themselves. The six intervals of *S* share an error of 5% where *S* lies between 0.10 and
0.90; nearer to 0 or 1, in cases 2, 3, 5 and 6, an interval tells the side of 0.50 more surely than
the value. The other intervals are at 95%, each taken by itself.

Two sets play the line, for four names and one backbone, and cases that turn the same two sets
around are not separate evidence. No set says which images come from one coil. The images were cut
around a defect that a person had found, so nothing here says that a detector would have found it,
nor what the head would name on a clean strip.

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
| P3 | `python -m datamining.pipeline.run_pipeline` | 2 min |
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
with the A/B decision job on its CI fixture, the loop with its decision step, and the drift check,
on a local Spark session with Delta Lake
(pyspark 3.5.5 and delta-spark 3.2.1, pinned because pyspark 3.5.6 and later break Delta's
table overwrite).
A fourth job executes the six notebooks, on Mondays and on demand. GitHub disables
scheduled workflows in a public repository after 60 days without activity.

## Data contract

The pipelines are being joined into one inspection loop that exchanges rows under a single
contract (`steeldefect_platform/contract.py`). The contract's entities are coils, images
placed on their coils, defects (the OBT), labels (appended, never updated) and drift
checks, beside the tables of the A/B gate. Most tables have a key
(`contract.KEYS`). Where a table has the column, a row names its source (`source_version`) and
the run that wrote it (`run_id`, which the seeded OBT leaves empty). Six invariants hold after a run, and `contract.violations(store)` lists any that does not:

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
  (write times, random ids), and two runs with the same seed give the same digests;
- **plans**: a coil has at most one plan in a run, the pieces of a cutting plan tile its coil and
  add up to its value, every defect of a coil that the decision step planned lies in the piece that
  its row names, a piece states the worst severity of its defects, the store says which images
  taught that step's severity model, and no coil of the test has a plan.

The stores (Spark and Delta on Databricks, SQLite and Parquet on a laptop and in the CI), the CI's
fixture, the coil simulator and the inspection loop are described in
[docs/inspection-loop.md](docs/inspection-loop.md). The loop's experiment, H6, is reported with the
results above.

The cutting regret, what the plan made from a head's predictions loses to the best plan had the
severities been known, can be computed under the coil simulator (`steeldefect_decision`,
[docs/inspection-loop.md](docs/inspection-loop.md#the-cutting-decision-and-its-regret)). A head that
makes no error has one too: only the difference between two heads says what perception is worth, and
H9, reported with the results above, measures it for the loop's first and last champions. The loop
does not call the optimiser: `python -m steeldefect_decision` plans the coils of a finished run
([the decision step](docs/inspection-loop.md#the-decision-step)). For a complaint about a place on a
coil, `python -m steeldefect_decision.case` writes what the store holds for an 8D report ([the case
file](docs/inspection-loop.md#the-case-file-of-a-complaint)): facts that can be checked against its
rows, and no cause. `python -m steeldefect_decision.draft` writes a shorter text from it for the
quality team, with lines left to people for what the store does not hold.

A list of the sold pieces whose defects look most like the complaint's was written, measured on
NEU-DET and left out. Asked about one of two crops that share at least half of their pixels, it had
the other among its first five lines 78.8% of the time, averaged over 93 places (36.3% under two
lights, over seven places). Its rule, set before the run, asked for 80% ([plan and
result](docs/protocols/look-alikes.md)). The monitoring has its own section below.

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

**The container** is built and checked by the CI job `docker`. The image is 307 MB without the
model, and its 21 packages are all at the lock's versions. It runs as uid 10001, read-only and
without capabilities. Under `--cpus 2` it uses two threads. With the CI's stand-in model, it
reproduces that model's packaged reference probabilities within 7.3e-7. It is never pushed to a
registry.

The model has no out-of-distribution detection: a non-steel image still gets a class. It was
validated on NEU-DET only, and it is not meant for inspection at line rate.

The API's limits, the timings in the emulated x64 environment and the stability of other thread
settings: [docs/serving.md](docs/serving.md).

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
10 current ones drawn from the simulator's layouts (500 streams a layout, each one draw of
both windows, no change applied):

| Test | Class mixing 0.1 | 1 | 10 |
|---|---|---|---|
| Images permuted | 1.000 | 1.000 | 1.000 |
| One image per near-duplicate unit, images permuted | 0.914 | 0.642 | 0.186 |
| Whole coils permuted (`DriftMonitor`) | 0.036 | 0.044 | 0.064 |

The nominal level is 0.05, and each coil-permuted rate lies in its band fixed beforehand (0.025
to 0.075). The protocol's two level checks passed. On cohorts of units drawn at random, which are
exchangeable, the test permuting images alarmed on 49 of 1,000 null streams (band 0.0322 to 0.0678).
On the windows of whole coils above, the three layouts pooled, the test permuting coils alarmed on 72
of 1,500 (band 0.0355 to 0.0645).

**Novelty (H7) is not shown.** Six folds each held one defect class out of the head's training.
On the A/B slice, the distance to the nearest training embedding (kNN with k = 1, the k that H7's own
pilot chose on the pool) was compared with the maximum softmax probability (MSP) as a score of novelty.
The mean gain in AUROC of kNN over MSP is -0.0241, with a 95% interval by unit from -0.0569 to
+0.0108: neither score is shown to be better. The design document's criterion for novelty, a
lower bound above 0, is not met. Per fold, with 95% intervals not adjusted for six comparisons,
the gain lies below 0 for crazing (-0.0912, from -0.1476 to -0.0379), inclusion (-0.0804, from
-0.1373 to -0.0279) and patches (-0.0375, from -0.0719 to -0.0052). It lies above 0 for scratches
(+0.1033, from +0.0609 to +0.1640), where MSP scores its lowest AUROC (0.8876). For pitted_surface
(-0.0109, from -0.0426 to +0.0211) and rolled-in_scale (-0.0278, from -0.0661 to +0.0035) the
interval holds 0. Weighted by unit, the AUROCs average 0.9635 for kNN and 0.9615 for MSP, a
difference of the other sign (no interval computed). The protocol's notes give the share of known
images flagged at 95% of novel ones and the scores' one tie. H7's pilot had expected a small gain
(+0.0073 at the k it chose, optimistic by construction). On the A/B slice, larger k did worse
(-0.1158 at k = 50). An independent review recomputed H7 with
code of its own and found the same numbers. The protocol's notes give the exploratory scores,
among them the Mahalanobis distance and heads of 17 or 50 labels.

The test's power under changes of contrast, blur and noise, a shift of the class mixture, the
platform's drift check, which runs this test on two campaigns of the OBT, and how often that check
alarms when a class of defect appears (it misses most of the cases where the class makes a tenth of
the images): [docs/monitoring.md](docs/monitoring.md).

The check's null hypothesis is that the coils of the two campaigns are independent draws from
one population. On a line, consecutive coils are not independent, which raises the
false-alarm rate above alpha, and campaigns differ in products, grades and schedules. An alarm
then says that the two sets of coils differ, not that
the camera or the model degraded, and the false-alarm rate on a real line is not known.
Before acting on alarms, check pairs of past campaigns believed unchanged. A check that does
not alarm did not detect a drift, which is not the same as there being none. An alarm does
not fail the task and triggers nothing: a person reads the row. Monitoring with repeated
looks at a controlled error rate needs a design of its own. The inspection loop can run the same
check, once, on two simulated production campaigns, where an alarm sends the next batch of labels to
the new one ([docs/inspection-loop.md](docs/inspection-loop.md#two-production-campaigns)): on
NEU-DET's pool, where a new class made at least a twentieth of the new campaign's images, such an
alarm would seldom have brought the first label of the class sooner. TypiClust's own picks mostly
held an image of it already and, where they did not, the check seldom alarmed. What an alarm is
worth to the next head was not measured. The monitor is not wired into the API, and the served model
still has no novelty detection.

## Status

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
- P3's cuts are free by default (`cut_cost` in its configuration, `--cut-cost` on its command
  line): a plan makes every cut that raises its pieces' value, however little, and its value
  leaves out what these cuts would cost. The repository has no measured cost of a cut.
- The drift check has not run on the deployed demo: the seeded OBT puts every coil in one
  campaign and records no embedding model (`cnn_model_uri`), so the job refuses it. Only the
  inspection loop, on its simulated campaigns, writes a campaign and a model URI together.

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
docs/                  deploy runbook, model card, the simulator's rules, the strip sets, the
                       photographs behind NEU-DET's images, and the details of the NEU-DET runs,
                       the loop, serving and monitoring
docs/protocols/        the pre-registered protocols, their files and their readings
docs/provenance/       moves.json: the move of the NEU-DET files out of the root
databricks/notebooks/  the bundle's stand-in notebooks
scripts/               the headline figures
```

## License

The code is released under the [MIT License](LICENSE). The license covers the code in this
repository, not datasets: the NEU-DET images are not redistributed here. One figure,
[docs/strip-sets.jpg](docs/strip-sets.jpg), is made of photographs of CR7-DET (Jiang, Wang and Chen,
2024) and is under their license, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[docs/results-neu.md](docs/results-neu.md#reproducing-the-numbers) says which archive to download and
where to put its images.

NEU-DET has no published license: cite the three
works its authors list, K. Song and Y. Yan (Applied Surface Science, 2013), Y. He et al.
(IEEE Transactions on Instrumentation and Measurement, 2020) and Y. Bao et al. (IEEE
Transactions on Instrumentation and Measurement, 2021), and do not redistribute the
images.
