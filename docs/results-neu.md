# Results on NEU-DET

The [README](../README.md) sums these results up in a table. This page gives them with their caveats,
every read of the test images, and how far the numbers reproduce.

NEU-DET is a public dataset of 1,800 hot-rolled steel strip images in six defect classes. Each
result below is reported further down, with its caveats (H7 with the
[monitoring](monitoring.md#h7-two-novelty-scores)); its run's tracked summary holds every
registered result.

| Result | Images scored | Mean scores | Gain, 95% interval | Reading | Protocol |
|---|---|---|---|---|---|
| P2 (H2): morphology fused with the EfficientNet-B0 embedding, against that embedding alone; NMI of k-means, 20 seeds | all 1,800 images | 0.8805 against 0.8757 | +0.0048, -0.0167 to +0.0144 | not met: H2 requires a gain of 0.03 and an interval above 0 | none |
| P1: TypiClust against random sampling at 100 labels; macro-F1, 5 seeds | the test sets of five splits by image | 0.9071 against 0.9396 | no interval | TypiClust's mean is 0.0325 lower: active learning saves no labels at that budget | none |
| H5: DINOv2 against EfficientNet-B0, a head on 50 labels; macro-F1, 20 labeled sets | H5's 360 test images, split by image | 0.9729 against 0.9424 | +0.0305, +0.0143 to +0.0469 | holds on this split by image; by unit, exploratory: +0.0129 to +0.0494 | [H5](protocols/h5-perception.md) |
| H5-G: the same, on a split that no near-duplicate group crosses | the simulator's 360 test images, in 208 units | 0.9699 against 0.9534 | +0.0164, -0.0013 to +0.0383 | does not hold: the gain is not shown on 208 groups; by place, exploratory: -0.0012 to +0.0436 | [H5-G](protocols/h5g-perception-by-group.md) |
| H8: morphology fused with DINOv2, against DINOv2 alone; unit-weighted NMI of k-means, k = 6, 20 seeds | 1,440 non-test images, in 777 units | 0.9798 against 0.8990 | +0.0807, -0.0743 to +0.0917 | inconclusive: the interval holds 0 and 0.03 | [H8](protocols/h8-clustering-dinov2.md) |
| H6: TypiClust against uniform draws in the loop, at 17 labels; macro-F1, 20 seeds | the simulator's 360 test images, in 208 units | 0.9679 against 0.8729 | +0.0950, +0.0664 to +0.1319 | holds; by place, exploratory: +0.0672 to +0.1334 | [H6](protocols/h6-inspection-loop.md) |
| H9: the cutting plans made with the loop's last champion, against those made with its first, under the coil simulator; worth of a coil in m² of grade A, 20 seeds | the simulator's 360 test images, in 208 units, laid on 3,513 coils | 1,279.19 against 1,277.44 | +1.76, +1.23 to +2.28 | holds: 0.14% of a coil's worth, with a sign that was expected | [H9](protocols/h9-cutting-regret.md) |
| H7: kNN distance (k = 1) against the maximum softmax probability as a novelty score; AUROC, six held-out classes | the A/B slice's 360 images (set apart for the gate, neither pool nor test), in 188 units | 0.9388 against 0.9629 | -0.0241, -0.0569 to +0.0108 | not shown: neither score is shown to be better | [H7](protocols/h7-monitoring.md) |

The readings of H5 to H9 were fixed in their protocols before each run; P1 and P2 had no protocol.
H10, which reads two other sets, is [with them](strip-sets.md#h10-would-their-images-have-named-a-defect-that-a-line-never-labelled).
An interval that holds 0 shows neither a gain nor an equality. P1's splits are by image, as H5's:
NEU-DET is made mostly of overlapping crops (1,586 of the 1,800 images show a place that another one
shows), so a split by image puts crops of one region on both sides. P2 clusters all 1,800 images,
and its NMI and its bootstrap count images, not near-duplicate units. H5-G's interval by image
(+0.0014 to +0.0322) decides nothing. The runners, summaries and checks of each protocol:
[protocols/README.md](protocols/README.md).

## What the intervals count

**The units of the table above are not places of steel.** They are the groups of crops that the
simulator's search found, and a second search, made after these runs, says that it had missed most
of the pairs ([neu-photographs.md](neu-photographs.md)). The 1,800 images come from 491
photographs at most, which show 460 places at most. Of the 360 test images of the simulator's split,
at least 185 show steel that an image of its pool shows, and 255 are of a place of the pool; the
test's 208 units are 147 places. The heads of H5-G, H6 and H9 learned from 6 to 50 labeled images of
that pool, which show the places of fewer test images: of 95 on average for H5-G's sets of 50, and
for H6's sets of 17, of 50 with uniform draws and 55 with TypiClust. At least 17, 6 and 5 of these,
on average, share steel with a labeled image. H7's heads learned from 812 to 900 images of the pool,
which show the places of 149 to 183 of the 300 images of the A/B slice whose class each head knows.
The readings of H5 to H9 stay as they were registered. But the scores may be higher than on steel
that a model has never seen, and the intervals count more units than there are places. For H5-G and
H6 they were computed again by place ([protocols/by-place.md](protocols/by-place.md),
exploratory): H5-G's is 1.13 times as wide as the registered one, and H6's 1.01, 1.16, 1.23 and 1.21
times at 17, 28, 39 and 50 labels. The bullets below give them, with the gains on the test images
whose place no labeled image shows. Those images are fewer, and their classes are mixed otherwise: a
gain that moves there is not shown to come from the places seen. H5, H7, H8 and H9 were not read
again by place: their intervals are likely too narrow, by an amount that has not been computed.

## P1 and P2: active learning and feature fusion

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
  [below](#p2-earlier-numbers-and-the-fixes-that-changed-them).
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
  0.037, not 0.006 ([below](#reproducing-the-numbers)).

## H5: DINOv2 against EfficientNet-B0, on a split by image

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
    [below](#h5-the-weights-and-the-reference-implementation).

## The overlapping crops that the first search found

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
([neu-photographs.md](neu-photographs.md)). 1,586 images show a place that another one
shows; a class holds 23 (scratches) to 126 (rolled-in_scale) places at most; and in a random split
of the images, four fifths of them for training, 84% of the test images share steel with a training
image. On H5's split, 275 of the 360 test images share steel with an image of the pool, and 25 to 48
with an image of each labeled set (36.4 on average). To split NEU-DET, use the groups of that page's
list, not the images nor the groups of this first search.

## H5-G: the same, on a split by near-duplicate group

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
  plan committed first ([protocols/by-place.md](protocols/by-place.md)), and change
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
  [neu-photographs.md](neu-photographs.md), 1,435 of the 6,229 unlinked cases are of a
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

## H8: morphology fused with DINOv2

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

## H6: TypiClust against uniform draws, in the loop

The inspection loop ([inspection-loop.md](inspection-loop.md#the-loop)) runs the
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
  [protocols/by-place.md](protocols/by-place.md)), the interval runs from +0.0672 to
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

## H9: what the loop's labels are worth to a cutting plan

H9 asks what the loop's labels are worth to a cutting plan, under the coil simulator. It followed a
pilot on the pool alone ([plan and results](protocols/h9-pilot.md)) and a protocol pushed
before the run (`docs/protocols/h9-cutting-regret.md`; `experiments/neu/run_regret_neu.py`, summary
in `results/neu/outputs_regret_neu_summary.json`). The simulator lays the 360 test images on coils,
200 times over: 3,513 coils. Each coil is cut into pieces, and a piece has the grade of its worst
defect. A severity model, taught by measured defects, gives the chance of each grade from a defect's
class and area; a head gives the class probabilities; the plan is the one of highest expected worth
under the two ([how a plan is made and
valued](inspection-loop.md#the-cutting-decision-and-its-regret)). In each of H6's 20 TypiClust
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
  [protocol](protocols/h9-cutting-regret.md). The gains at the two other values of α, had no
  coil a band, with the severities drawn once and with a cautious plan have intervals above 0. The
  better the classes, the more area is expected to fall short of the grade that its piece was
  promised: 8.9 m² a coil with the last champions' plans, against 5.8 with the first's. With the true
  classes, it is 9.5.

## Reads of the test images

Reads of the 360 test images of the simulator's split, in time order, each with its protocol when it
had one:

- P4, the [self-supervised pipeline](status.md), ran on NEU-DET on 22 June 2026, in no protocol, on
  the pools tracked in
  `steeldefect_ssl/data/neu_det/raw/`: it scored 97 of them against their classes, fitted on the
  labels of 33 others, and trained its encoder on 162 more without their labels. Its category
  discovery scored the 33 as well, and its continual step took the classes of 30 of the 97 to add the
  two classes it had held out. Its results on NEU-DET are not in this repository.
- P1's curve, by image, held about 30% of them in each of its five test sets, and the others in its
  pools of 1,260 images, from which up to 800 were labeled. P2 (H2) clustered all 1,800 images, these
  360 included, and scored its partitions against their classes. Neither had a protocol. Both were
  first run on 22 June 2026 and run again since: P2 at each of its corrections, and both to record
  P1's whole curve, to take the locked library versions and to measure how far the numbers reproduce
  ([below](#reproducing-the-numbers)); P1 had no correction. The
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
  [neu-photographs.md](neu-photographs.md)) read the pixels and the names of all 1,800
  images, these 360 included. It scored no model.
- The reading of H5-G and H6 by place (30 December;
  [protocols/by-place.md](protocols/by-place.md)) read once more the predictions that
  their runs had saved for these images. No head scored them again.

No result per image is published.

## The dataset

NEU-DET has no published license: cite the three
works its authors list, K. Song and Y. Yan (Applied Surface Science, 2013), Y. He et al.
(IEEE Transactions on Instrumentation and Measurement, 2020) and Y. Bao et al. (IEEE
Transactions on Instrumentation and Measurement, 2021), and do not redistribute the
images. They are not redistributed here: the [end of the next section](#the-images-where-to-get-them-and-where-to-put-them) says
which archive to download and where to put its images.

## Reproducing the numbers

The P1 and P2 numbers come from runs of `experiments/neu/run_neu_p1p2.py` from the images, with NumPy,
SciPy, scikit-learn and torch on one thread (the morphology features are still extracted by
one process per core) and the package versions of `requirements-lock.txt`: P1's from a run on
14 December, P2's from a run on 15 December (`--only p2`), after the Hu round-off fix. The
summary records, under `environment`, the versions of Python and of the nine packages the
numbers depend on, with the thread pools, a SHA-256 fingerprint of the 1,800 files and
the origin of the features. How far the numbers reproduce was measured on the development machine, the laptop that the
[quickstart](quickstart.md) describes:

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
  comparison of P1's paragraph above changes direction, but its figures do: with the older
  versions, TypiClust's lead at 50 labels is 0.037, not 0.006. Five seeds do not average
  these differences out. Before the Hu round-off fix, on 12 threads, P2 gave the same
  four decimals with the older versions on the earlier feature caches as with the locked
  versions on features computed again from the images.
- Another operating system or processor was not tried. The record names the ones used:
  Windows, an x64 Python on an ARM64 processor.

### The images: where to get them, and where to put them

To reproduce: download NEU-DET from [its authors' page](https://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm),
which links the archive on Google Drive and on Baidu. The one on Google Drive, read on 30 December
2026, holds the images used here: they give the fingerprint that the summary records. The archive is
flat (`IMAGES/`, `ANNOTATIONS/`): sort the 1,800 images into one folder per class under
`steeldefect_ssl/data/neu_det/raw/`, named after the file-name prefix (`crazing`,
`inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`); the fingerprint
covers these folder names and the archive's file names and contents. Install the locked
versions (see the [quickstart](quickstart.md)), then run `python experiments/neu/run_neu_p1p2.py`: 22 minutes on the
laptop that the quickstart describes. The script caches the embeddings and the morphology features
under `defect_clustering/outputs_neu`, each with a record of the versions and of the
fingerprint it was computed from. A later run reads a cache only with its record and for
the same images, and says so in the summary; a cache without a record, as the script
wrote them before, is refused, and `--recompute-features` computes both again. P1 and P2
use all 1,800 images; P4 splits them into its open-set pools from the seed and the sizes
of its configuration, and writes the split in `steeldefect_ssl/data/neu_det/raw/`, next
to the class folders.

To build the coil simulator's manifest again, copy the archive's `ANNOTATIONS/` folder to
`steeldefect_ssl/data/neu_det/annotations/` (ignored by git), or point
`STEELDEFECT_NEU_ANNOTATIONS` at a folder of NEU-DET's annotation files, and run
`python experiments/neu/run_simulator_neu.py`. The pixel search took about 50 minutes on the laptop
that the quickstart describes; it is cached under `steeldefect_simulator/outputs`, keyed on the search's
code, and the rest takes a minute. With the same images, the build writes the committed
manifest byte for byte (a test checks it where the images and the cache are).

## P2: earlier numbers and the fixes that changed them

P2's gain on NEU-DET is +0.0048, with a 95% interval from -0.0167 to +0.0144.
Earlier numbers differed:

Setting to zero the Hu invariants that are zero up to floating-point round-off moved the gain from
+0.0064 (interval -0.0143 to +0.0186) to +0.0048: the signed logarithm turned their residues into
features of about 22 in absolute value, with a sign set by round-off, and the largest seventh
invariant over an image's components was such a residue in 90% of the images. The numbers given
before (0.8836 against 0.8765) came from a single seed, the second best of the 20 for the CNN
embedding, and their interval kept the clustering fixed, which leaves out most of the variation of
the gain. Correcting the Hu moments, which repeated each region's size, had moved the gain from
+0.0078 to +0.0065, both on 12 threads. Before a masking bug was fixed, each mask counted as a
single region and the fusion reached 0.8776 (+0.0011, one seed).

## H5: the weights and the reference implementation

DINOv2's weights are checked against their SHA-256 before they are loaded. The embedding
equals that of the reference implementation (Hugging Face transformers) when both
resample the position embedding as DINOv2's own code does; [the protocol's amendment](protocols/h5-perception.md#amendment-before-any-result)
says why that resampling was fixed before any result.
