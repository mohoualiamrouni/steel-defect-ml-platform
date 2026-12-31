# Clustering on DINOv2 on NEU-DET: pre-registered protocol (H8)

Committed with its code (`defect_clustering/analysis/h8.py`, `run_clustering_dinov2_neu.py`), its
pre-run calibration (`defect_clustering/analysis/h8_check.py`, `outputs_clustering_h8_check.json`)
and their tests, and pushed, before any k-means partition of DINOv2's embeddings, alone or fused
with the morphology, was scored against NEU-DET's classes. The text above "Notes after the run" is
the protocol: the summary (`outputs_clustering_dinov2_neu_summary.json`) records its SHA-256, and a
test checks it. A change made after a result is marked exploratory in the report, and the
pre-registered analysis is reported as well.

## Why

The design document's row 27, "Surveillance", lists clustering on DINOv2. Its protocol row
"Regroupement" gives the hypothesis ("la fusion avec la géométrie ajoute de l'information à
l'embedding"), the statistic (the gain in NMI of the fusion over the embedding alone, k-means with
20 seeds, the same resamples for both) and the criterion (the lower bound of the 95% interval above
0 and a gain of at least 0.03, H2's threshold). H2 tested it in EfficientNet-B0's space: a gain of
+0.0048, interval −0.0167 to +0.0144, not met. Its bootstrap drew images, before the simulator
found that 61% of NEU-DET's images are overlapping crops in 276 near-duplicate groups.

The next pull request rebuilds P2's production regrouping on one embedding space, DINOv2's,
through the data contract, and has to decide whether that regrouping fuses the morphology. H8 is
evidence for that choice, not the choice itself: it measures k-means with k = 6 at 95% of the
variance, Euclidean, each near-duplicate unit weighted once, while the production regrouping runs
mini-batch k-means with k = 28 on cosine distances after a PCA to 50 components
(`defect_clustering/config.py`). That pull request must state this gap. The design document lets no
choice rest on the test (choices are made on the pool): H8 uses the 1,440 non-test images, the pool
and the A/B slice, as H7 did, and reads no test image.

## Known when this was written

- H2's published numbers (`outputs_neu_p1p2_summary.json`), on the 1,800 images with their classes,
  and its full table, kept untracked (`defect_clustering/outputs_neu/ablation_results.csv`): in
  EfficientNet-B0's space, a k-means NMI of 0.8757 at 50 components and of 0.8805 fused (364
  components); the morphology alone, 0.5497. The runner recomputes that table and stores it.
- H5, H5-G, H6 and H7, their protocols and summaries: in DINOv2's space a linear head trained on 50
  labelled pool images reaches a test macro-F1 of about 0.97 (0.9699 on the split by group). A
  head's accuracy says that the classes are separable, not that k-means finds them: EfficientNet-B0's
  head reached 0.94 to 0.95 where its k-means NMI was 0.8757.
- The design review of this pull request (two critics and the author), on the caches and without the
  classes unless said:
  - the number of components that keep 95% of the variance, the leading components' shares (the
    first holds 16% of DINOv2's variance and 31% of the morphology's), and every fact fixed under
    *Representations*;
  - k-means' stability on the 1,440 non-test images with the unit weights, without the classes: the
    partitions of two seeds agree with an adjusted Rand index (ARI) of 0.993 or more for DINOv2
    alone and 0.998 or more fused (8 seeds); the two arms' partitions agree with an ARI of 0.763 at
    the same seed, and of 0.744 to 0.995 in six unit resamples;
  - H2 computed again from the EfficientNet and morphology caches, with the classes of the 1,800
    images, as H2 computed it: every published number came back;
  - in EfficientNet-B0's space, without the classes: the 107-image unit fills 30%, 46% and 55% of its
    k-means cluster when drawn 1, 2 and 3 times, and at 3 copies one fused seed reorganised the
    partition of the other images;
  - a critic's synthetic pilots of H2's bootstrap on the manifest's units, on that critic's own
    generator: replicates 5 to 6 times as spread as the estimate, skewed, one arm breaking when large
    units were duplicated; with the unit weights, about as spread as the estimate (the calibration
    below, on another generator, found 2.3 to 6.9 times);
  - the NMI ceilings of the partitions that keep every unit whole, from the classes and the units
    alone (*Expectation*);
  - the morphology block's columns on the 1,440 images (*Representations*).
- The calibration's design and its tuning, on synthetic data only, with the classes and the units of
  the 1,440 non-test images and no embedding (*The interval*). A first version of the calibration had
  only regime A below; the review found that its two arms gave nearly the same partitions (an ARI of
  0.995 to 1.000, against 0.763 on the real arms), so that every interval would pass and the order of
  the rule would choose. That run was stopped before it wrote anything, and no result of it was
  seen; regime B and the present rule were added before the calibration below ran. The tuning
  looked at synthetic estimates, resampled gains and partitions, and a trial of the check (2
  datasets per setting, 60 resamples) at its regimes' facts; neither computed an interval's share of
  misses that anyone read.

No k-means partition of DINOv2's embeddings, alone or fused, had been scored against NEU-DET's
classes, by this code or in its review.

## Hypothesis

**H8.** In the frozen DINOv2 ViT-S/14 space, fusing the 48 morphology descriptors raises the
unit-weighted NMI of k-means (k = 6) against NEU-DET's six classes: the lower bound of the 95%
interval of the gain is above 0, and the estimated gain is 0.03 or more.

## Data

- **Images.** The manifest's 1,440 non-test images (`steeldefect_simulator/manifest/`, checked
  against its record when it is read): the pool's 1,080 and the A/B slice's 360, 240 per class. The
  360 test images are not used by H8. The runner sets their rows of the DINOv2 cache to NaN when it
  loads it; after recomputing H2, which reads all 1,800 images (*The test images*), it drops the test
  rows of every cache, before any of H8's representations is fitted.
- **Units.** The manifest's near-duplicate groups: 777 units on these images, 563 lone images and
  214 units of 2 to 107 images that hold 877; no unit holds test and non-test images. The largest
  unit (107 images: 88 pitted_surface and 19 inclusion crops) is the only one with two classes.
  Pairs of images below the near-duplicate thresholds still link some units
  (`steeldefect_perception/PROTOCOL_GROUPS.md`): the units are not wholly independent.
- **Order.** NEU-DET's reading order (`run_neu_p1p2.list_data`: class folders, then file names,
  sorted as strings). The rows are matched to the manifest by file, one to one, the folder's class
  being the manifest's, as H5-G and H6 matched them; the units are numbered by their first image in
  that order (`groups.group_members`). The summary records the SHA-256 of the files' names in that
  order, joined by line feeds.
- **Caches**, read and never computed, each with the SHA-256 fixed here and a record of the
  folder's images (fingerprint `c63a3607…`): DINOv2 ViT-S/14
  (`steeldefect_perception/outputs/neu_dinov2_vits14.npy`, 384 columns,
  `414dae7b791a491a800373a31c3c09a4dabc14cfcb30c44ff40ef2474b78460c`, the cache H5-G, H6 and H7
  read); EfficientNet-B0 (`defect_clustering/outputs_neu/neu_cnn.npy`, 1,280 columns,
  `dc890eb1a6edf19d4754159171048cb4a8d7eecbab11f7763343237b52b19d8f`); the morphology, version 4
  (`defect_clustering/outputs_neu/neu_morph_v4.npy`, 48 columns,
  `7d4c41ff4398ab29f71c63a2fa873a9083315dca5eb4066ec3936393fc9cf8c1`). H2's records hold no digest
  of the last two: the runner computes H2 again from them before H8 (*The run*).
- **Classes.** The six class folders, numbered in sorted order (crazing, inclusion, patches,
  pitted_surface, rolled-in_scale, scratches). The manifest's box columns (`n_boxes`,
  `n_boxes_other_class`, `defect_area`) and simulated severities (`severity_*`, a base per class
  times the boxes' area) are not used: they carry the class.

## Representations

Built by `h8.build_representations`, each fitted once on the 1,440 images:

- **dinov2_95**, the baseline: `fuse_features(dinov2, None, method="cnn_only",
  pca_components=None, pca_variance=0.95)`: each column standardised, then the principal
  components that keep 95% of the variance, by a full SVD, the rows projected on them.
- **fusion_95**, the compared arm: `fuse_features(dinov2, morph, method="concat_scale",
  pca_components=None, pca_variance=0.95)`, the blocks weighted 1 and 1: each block's columns
  standardised, the 384 and 48 columns concatenated, then the same rule. The two arms differ by the
  48 descriptors, and by the precision of the standardisation, which `fuse_features` computes in
  float64 for the embedding alone and in float32 for the fusion (a difference of the order of 1e-7
  per value, which the calibration's class-free block carries too). The morphology holds 48 of the 432 standardised columns, 11.1% of the variance
  before the PCA (3.6% in H2's fusion with EfficientNet's 1,280 columns). Five of its columns take a
  single value in 90% of the images or more, and its standardised values reach 18.6 in absolute
  value.
- **The secondary arms.** dinov2_pca50_h2, H2's construction of its baseline with DINOv2:
  standardised, then `PCA(n_components=50, random_state=42).fit_transform`, which scikit-learn
  computes with a randomized SVD whose output (U·S) differs from a projection; kept so to match H2.
  effnet_95, effnet_pca50_h2 and effnet_fusion_95: the same three constructions with EfficientNet-B0.
- **Facts, fixed now**: the run stops if it finds others (the share of the variance to within 1e-6).

  | Representation | Components | Variance kept | SVD |
  |---|---|---|---|
  | dinov2_95 | 118 | 0.950665 | full |
  | fusion_95 | 133 | 0.950408 | full |
  | dinov2_pca50_h2 | 50 | 0.857571 | randomized |
  | effnet_95 | 327 | 0.950259 | full |
  | effnet_pca50_h2 | 50 | 0.712881 | randomized |
  | effnet_fusion_95 | 335 | 0.950228 | full |

- **The transforms are kept.** The scalers, the PCAs and their numbers of components are fitted
  once on the 1,440 images, without the classes, and kept in every resample: the interval is
  conditional on them.
- The two backbone caches' rows already have a norm of 1 (each backbone normalises its
  embeddings); the morphology's rows are raw descriptors (norms from about 250 to 20,000), which
  the standardisation puts on the embedding's scale. No other step is applied.

## Statistic

- **k-means**: scikit-learn's `KMeans(n_clusters=6, n_init=10, random_state=seed)` on float32 rows,
  each image weighing 1 / the size of its unit (`sample_weight`): every unit weighs 1 in the fit.
- **The unit-weighted NMI**: the NMI (arithmetic normalisation, scikit-learn's default) of the
  table of classes by clusters whose cells sum those weights (`h8.weighted_nmi`; with weights of 1
  it is scikit-learn's NMI). Every unit counts once, whatever its number of crops; in a resample, a
  unit drawn twice counts twice. Without the weights, the 107-image unit would hold 7.4% of the
  images, and in the bootstrap it would shape the partitions of the resamples that draw it two or
  three times.
- **A departure from the design document, declared.** The design document's statistic is the NMI
  of the images, as in H2, and its threshold of 0.03 was set on that scale. H8's primary weights
  every unit once and keeps the threshold on this other scale, whose ceilings differ
  (*Expectation*). S2 reports the design document's statistic.
- **Estimate.** Δ, the mean over the 20 seeds 42 to 61 of NMI(fusion_95) minus the mean of
  NMI(dinov2_95), each seed used by both arms.

## The interval

- **The unit bootstrap** (`h8.unit_bootstrap`): B = 2,000 resamples, from one generator,
  `numpy.random.default_rng(numpy.random.SeedSequence(42).spawn(2)[1])`. Each resample draws 777
  unit indices with replacement (`integers(0, 777, 777)`), then one k-means seed
  (`integers(0, 2**31 - 1)`) shared by every representation. Its rows are the drawn units' images,
  unit after unit in the order drawn, each unit's images in ascending order, each image weighing
  1 / its unit's size; every representation's k-means is fitted again on them with that seed and
  scored by the weighted NMI. A resampled gain is the difference of the two arms' NMIs in the same
  resample. These are the draws of H2's `compare_representations`, with units in place of images:
  when every unit is one image, a test checks that both give the same basic bounds at seven levels,
  which pins 14 of 15 sorted gains.
- **One seed per resample**, where the estimate averages 20: the replicates vary more than the
  estimate does, as H2's did.
- **Three candidate intervals**, from the quantiles of the 2,000 resampled gains at (B + 1)p (NumPy's
  "weibull" method): the percentile interval (the quantiles at 0.025 and 0.975); the basic interval
  (2Δ minus them, the upper quantile giving the lower bound); the bias-corrected interval of Efron
  and Tibshirani (1993, ch. 14), the quantiles at Φ(2z0 ∓ 1.96), z0 = Φ⁻¹ of the share of resampled
  gains below Δ, ties counted half (`h8.bc_levels`). The bias correction compares one-seed replicates
  with a 20-seed estimate.
- **No acceleration.** The design document asks for a BCa interval when the metric is biased, as the
  NMI is. Its acceleration needs a jackknife over the 777 units, each leaving out one unit and fitting
  both arms' k-means again: 1,554 fits, each with one seed, whose seed noise would swamp the
  acceleration unless the fits were warm-started. The bias correction needs no jackknife, and is
  among the candidates; the acceleration is left out. This departs from the design document, and is
  declared here.
- **Which interval, decided before the run** by the calibration
  (`python -m defect_clustering.analysis.h8_check`; `outputs_clustering_h8_check.json`, committed
  with this protocol with the SHA-256 of the code it ran, taken before and after its datasets ran: a
  test refuses it if that code changed). It runs H8's procedure on synthetic datasets that have the
  1,440 non-test images' classes and units: an embedding E of 384 columns (class centres, a unit
  effect and image noise under a decaying spectrum) and a morphology block M of 48 columns (class
  centres, a unit effect and heavy-tailed noise under a steeper spectrum), the fixed part drawn once
  (seed 2708), the rest drawn again for each dataset. Three settings, 200 datasets each, each
  interval built from 500 resamples (the run uses 2,000; the (B + 1)p quantiles aim at the same level
  at any B, and the extra Monte Carlo noise of 500 resamples raises the measured shares slightly):
  1. **exact null** (regime A, six separated classes): fuse(E, M1) against fuse(E, M2), M1 and M2
     two independent draws of the same block; the two procedures are exchangeable, and the truth is
     0;
  2. **class-free block** (regime A): fuse(E) against fuse(E, M0), M0 without class signal; the truth
     is the mean estimate over the datasets;
  3. **switch** (regime B): classes 0 and 1 lie close in E and class 5 has two sub-modes, so k-means
     with k = 6 merges one of the two; on E alone it merges the pair, and a morphology that
     separates the pair makes it merge elsewhere. fuse(E) against fuse(E, M); the truth is the mean
     estimate. Here the two arms' partitions differ, as the real arms' do (*Known when this was
     written*); in regime A the two arms give nearly the same partitions.

  In every setting each unit keeps its class and its size from one dataset to the next; only the
  unit effects, the noise and the blocks are drawn again. The shares below therefore measure the
  interval under that fixed design, while the unit bootstrap also resamples which units, of which
  classes and sizes, a sample holds. Regime B is noisier than the real arms in one respect, found by
  a review after the check had run: its fused arm is stable from seed to seed (an ARI of 0.997 or
  more over 20 seeds in the first six datasets), but its embedding arm is not in every dataset (in
  four of those six, two of its seeds' partitions agree with an ARI as low as 0.72 to 0.86, and its
  NMI ranges over up to 0.09), where the real arms' seeds agree at 0.993 or more. The check's own
  docstring, frozen with its record, says that both arms are stable; they are not.

  The rule, fixed with the check's code before it ran: an interval passes if, in each setting, its
  lower bound lay above the truth in at most 2.5% + 2 SE of the datasets and its upper bound below
  the truth likewise (SE the binomial standard error at 2.5%: a share of 4.7% at most, 9 datasets
  of 200); of the intervals that pass, H8 uses the one whose largest such share is the smallest,
  ties going to the basic interval (H2's), then to the percentile; if none passes, H8 does not run.
  The rule is coarse: with 200 datasets it lets an interval whose one-sided error is 5% pass a
  setting about one time in two. The percentile and basic intervals have the same width and differ
  by where they sit; the bias-corrected interval moves both levels.

  The check ran on 25 December 2026, in about 1 h 50 on nine processes; the code's SHA-256 were the
  same before and after. The shares of datasets in which the lower bound lay above the truth, then
  the upper bound below it (nominal 2.5% each; 0 of 200 has a 95% Clopper-Pearson interval of 0 to
  1.8%, 1 of 200 of 0 to 2.8%):

  | Setting | Percentile | Basic | Bias-corrected |
  |---|---|---|---|
  | exact null (A) | 0.0% / 0.0% | 0.5% / 0.5% | 3.0% / 3.5% |
  | class-free block (A) | 0.0% / 0.0% | 0.0% / 0.5% | 12.5% / 1.5% |
  | switch (B) | 0.0% / 0.0% | 0.5% / 0.5% | 0.0% / 0.0% |

  The bias-corrected interval fails (12.5% in the class-free block); the percentile and basic
  intervals pass, and the rule chooses the **percentile interval** (largest share 0.0%, against
  0.5%). Both are conservative in every setting: the resampled gains are spread 2.3, 6.9 and 3.0
  times as much as the estimate across datasets (mean replicate SD 0.0186, 0.0189 and 0.0484,
  against an SD of the estimate of 0.0080, 0.0028 and 0.0161). Part of this comes from the fixed
  design above, whose SD of the estimate leaves out the units' make-up that the bootstrap
  resamples, and part from the one k-means seed per resample; on NEU-DET the interval may sit
  closer to its nominal level. The regimes against the real arms: the arms keep 119 and 119
  components (exact null), 102 and 120 (class-free block), 84 and 99 (switch), against 118 and 133;
  they agree at the first seed with an ARI of 0.993 on average (0.507 to 1.000), 0.998 (0.987 to
  1.000) and 0.741 (0.632 to 1.000), against 0.763; the unit-weighted NMI of arm a (fuse(E, M1) in
  the exact null, E alone otherwise) is 0.973, 0.968 and 0.881. These figures describe the
  synthetic regimes, not NEU-DET.

## Readings

On the unrounded estimate and bounds of the chosen interval, one of which the summary carries:

- **H8 holds**: the lower bound is above 0 and the estimated gain is 0.03 or more;
- **a gain below the threshold**: the lower bound is above 0 and the estimated gain is below 0.03;
- **the fusion lowers the NMI**: the upper bound is below 0;
- **a gain of 0.03 is excluded**: the interval holds 0 and its upper bound is below 0.03;
- **inconclusive**: the interval holds 0 and 0.03;
- **void**: the estimate or a bound is not finite, or the run is void (*The run*); the summary then
  carries "void" as the reading.

With an interval that holds 0, the README gives the estimate and the interval without concluding
that the two arms are equal. If the estimate lies outside the chosen interval, the reading stands,
and the summary (`estimate_inside_interval`) and the README say so.

## Expectation

- **Ceilings.** A partition that keeps every unit whole reaches at most a unit-weighted NMI of
  0.999016 on these images, the 19 inclusion crops of the 107-image unit going with its 88
  pitted_surface crops, and an image-level NMI of 0.973960: computed from the classes and the units,
  without any embedding. A partition that splits the 107-image unit along its classes can reach 1.
  If dinov2_95 exceeds 0.969016, a gain of 0.03 needs a fused partition that splits that unit; above
  0.97 it is out of reach, and a reading other than "holds" says nothing about the morphology beyond
  the ceiling.
- **Width and power, from the calibration.** In regime B, where the arms' partitions differ as the
  real ones do, the percentile interval was 0.178 wide on average, and a true gain of +0.071 put
  its lower bound above 0 in 11.0% of the datasets (H8 would have held in the same 11.0%); in
  regime A it was 0.068 to 0.075 wide. Regime B is noisier than the real arms (its embedding arm
  changes partition from seed to seed in most datasets) and fixes the units' make-up, so these
  figures bound the width from above rather than forecast it. With an interval as wide on NEU-DET,
  H8 would hold only for a gain of roughly 0.09 or more, and a gain of 0.03 would be excluded only
  for an estimate of roughly −0.06 or less; "inconclusive" is then the likely reading. In these
  regimes the procedure traded power for a one-sided error well below 2.5%.
- **Direction.** No pilot scored DINOv2's partitions: no reading is expected from one. Two facts
  weigh against H8: in EfficientNet-B0's space the fusion gained +0.0048 (H2), and the morphology
  alone reached an NMI of 0.5497, far below the embeddings'. Two others make a larger effect than
  H2's possible, in either direction: the morphology holds three times H2's share of the variance
  (11.1% against 3.6%), and the real arms' partitions differ (an ARI of 0.763). The expectation
  decides nothing.

## Secondary analyses

They are reported and do not decide H8. Every bootstrap of 1 to 4 has B = 2,000 and the primary's
generator (random state 42), and gives the three intervals. S1, S3 and S4 are read on the interval
the calibration chose, S2 on the basic interval, H2's. Each has a two-sided p-value: the smallest
alpha at which its (1 − alpha) interval, by the method it is read on, excludes 0 (found by bisection;
2 / (B + 1) when even the widest interval excludes 0). If one is used to conclude, it is corrected
with Holm's method over S1, S3a, S3b, S3c and S4, at a family-wise level of 0.05, and said to show a
difference only if its adjusted p-value is below 0.05; the difference's direction is the side of 0
on which its 95% interval, by the method it is read on, lies (`interval_side`; an adjusted p-value
below 0.05 implies that this interval excludes 0). The summary carries the adjusted values, the
side, and whether each interval holds its estimate. S2 stays descriptive: its bootstrap ignores the
units.

1. **S1, H2's pair in DINOv2's space**: fusion_95 against dinov2_pca50_h2, from the primary's
   resamples, H2's comparison with DINOv2 in place of EfficientNet-B0. Its arms differ by the
   descriptors and by the PCA (133 components that keep 95% of the fused variance, against 50 that
   keep 85.8% of DINOv2's): S1 cannot tell the two apart, the primary can.
2. **S2, H2's statistic and bootstrap on H8's pair**: the image-level NMI of k-means fitted without
   weights, the 20 seeds, and the bootstrap of the images (each image a unit: 1,440 images drawn with
   replacement, one shared seed per resample): `compare_representations`' procedure, computed by
   `h8`'s functions, which reproduce its draws. It shows what the unit weighting and the unit
   bootstrap change.
3. **S3, EfficientNet-B0 with H8's statistic**, from the primary's resamples: (a) effnet_fusion_95
   against effnet_95, the matched pair in H2's space; (b) effnet_fusion_95 against effnet_pca50_h2,
   H2's own pair on these images; (c) dinov2_95 against effnet_95, the two backbones alone, each at
   95% of its variance.
4. **S4, one image per unit**: the 777 images that have the smallest image_id of their unit, with the
   primary pair's rows as they are (the transforms fitted on the 1,440 images), k-means without
   weights, and the bootstrap of these images.
5. **S5, descriptive**: for every representation, the NMI's range over the seeds, the image-level NMI
   and the ARI against the classes (means), the agreement of the 20 seeds' partitions (pairwise ARI,
   without the classes), and the silhouette of the partition of the seed of lowest inertia
   (Euclidean, images unweighted; comparable within a representation only, not across spaces of
   different dimensions); for the primary pair, that partition against the classes, in images and
   in units, and the two arms' agreement seed by seed. The inertia is k-means' own criterion and
   uses no class: the seed of highest NMI would be chosen on the outcome.
6. **The Monte Carlo spread**: the primary bounds computed again with the bootstrap's generator
   seeded by 43 to 52 instead of 42, 2,000 resamples each, and the readings they would give. The
   registered draws decide, whatever other generators give.

## Exploratory

Anything computed after the results, marked as such.

## Reporting

The results go to `outputs_clustering_dinov2_neu_summary.json` and to the README, whatever they are,
with the digests above and the environment. The summary holds every seed's scores and every
resample's NMI of the primary bootstrap, of S2 and of S4, from which a test computes their
estimates, bounds, p-values and readings again; it keeps the spread's bounds as computed. The README
gives four decimals, and more for a bound that would round to 0.0000. A secondary analysis points the
other way when its 95% interval, on the method it is read on, excludes 0 on the side opposite the
primary's estimate, before any Holm adjustment; it is then reported in the same paragraph as the
primary. This is a rule for reporting, not a conclusion, which needs the adjusted p-value.

## The test images

H8 reads none of the 360 test images, neither their embeddings nor their classes. The runner's
recomputation of H2 reads the EfficientNet and morphology caches and the classes of all 1,800
images, as H2 did: it must give H2's published numbers, and a run that gives them learns nothing new
about the test. The next pull request's choice of representation for P2's regrouping can rest on H8,
and so on the 1,440 non-test images alone.

## Checked before the run

- The code's tests, among them a whole run of the runner on synthetic vectors laid on the
  manifest's 1,800 images and units, with git simulated and a reduced design, whose summary is
  checked by the function that checks the tracked summary; its fused arm's partitions differ from
  the embedding's, so that a summary built with the wrong interval, seed or arm fails the check. 91
  faults injected into the runner (59), `h8.py` and `h8_check.py` (32) were all detected, one of
  them only once the calibration's record was in place (by the test of the listed files).
- The calibration (*The interval*).
- `python run_clustering_dinov2_neu.py --check` on 25 December 2026, with the lock's versions: H2's
  five published numbers came back exactly (in 241 s), and so did its table (the morphology alone
  0.5497, the fusion 364 components); the units and the representations' facts are the ones above;
  nothing of H8 was computed and nothing was written.

## The run

`python run_clustering_dinov2_neu.py`, once, with the versions of `requirements-lock.txt` (numpy,
scipy, scikit-learn, pandas and threadpoolctl are checked), NumPy, SciPy and scikit-learn on one
thread: with several, k-means adds its sums in another order and a seed can end in another partition
(`run_neu_p1p2.one_thread`). It stops unless the calibration's record is the code's and chose the
interval the runner's `INTERVAL` names, this protocol, the code and the files committed with them
are tracked, no file under `defect_clustering/` is untracked, no tracked file differs from the
commit, a remote branch holds the commit, the three caches are the ones named above, the units are
the ones above, nothing of an earlier run exists, H2's published numbers come back, and the
representations' facts are the ones above. It takes the digests of the protocol, the code, H2's
summary and the manifest's files before the first computation and before the summary is written.
The run is void if they differ, or if the partitions that S5 fits again do not give the inertias the
seeds' scores recorded (k-means on one thread is deterministic); the summary then says why. About two
hours on this machine.

**Failures.** If the run stops before its summary is written, no number of H8 has been printed or
saved: the runner prints only its progress. The cause is recorded as an amendment under *Notes after
the run*, committed and pushed, and the run starts again from the beginning with the same design; its
numbers do not depend on the stop. If the run is void, the runner writes its summary, marked void,
then stops, printing the cause and no number: that summary is moved out of the checkout without
being opened, the cause is recorded under *Notes after the run*, committed and pushed, and the run
is repeated with the same design. A number that is not finite is written as null; the reading of a
non-finite estimate or bound is "void".

## Files

Tracked: this protocol, `defect_clustering/analysis/h8.py`, `defect_clustering/analysis/h8_check.py`,
`outputs_clustering_h8_check.json`, `run_clustering_dinov2_neu.py`, the tests
(`defect_clustering/tests/test_h8.py`, `defect_clustering/tests/test_run_h8.py`), and after the run
`outputs_clustering_dinov2_neu_summary.json`. The run writes nothing else.

## Notes after the run

(Added after the run, below this line; the text above does not change.)

Added on 26 December 2026, after the run of commit `2a90605`, which `origin/feat/clustering-dinov2`
held before the run. Nothing above was edited: the summary records the SHA-256 of the text above
this heading (`f808c874…`), and a test compares it.

- **The run.** One run, from 00:32 to 01:33 on 26 December (3,757 s), with the lock's versions on
  one thread. Every check passed; H2's five numbers came back; the digests did not change and the
  partitions fitted again gave the recorded inertias: the run is not void.
- **H8.** dinov2_95 reaches a unit-weighted NMI of 0.8990 (the mean of the 20 seeds; 0.8978 to
  0.8993), fusion_95 0.9798 (0.9000 to 0.9854): Δ = +0.0807, percentile interval −0.0743 to
  +0.0917. **Reading: inconclusive, the interval holds 0 and 0.03.** The estimate lies inside its
  interval. Under the ten other generators the lower bound ranged from −0.0753 to −0.0634 and the
  upper from +0.0888 to +0.0920, all inconclusive. dinov2_95 is below 0.969: a gain of 0.03 was
  within reach.
- **Why the interval is wide around a large estimate.** On the 1,440 images, unit-weighted k-means
  on DINOv2 alone splits patches into two clusters (122 and 118 images) and puts inclusion and
  scratches together (238 and 238), at every seed (seed-to-seed ARI 0.991 or more). With the
  morphology, 19 of the 20 seeds keep patches whole and separate inclusion from scratches (NMI 0.981
  to 0.985), and seed 50 falls back to DINOv2's partition (0.900). In the resamples, each fitted with
  one seed, the fused arm reached an NMI of 0.97 or more in 41.5% of them, and DINOv2 alone in
  20.8%: the switch comes and goes with the sample, as in the calibration's regime B. The resampled
  gains have a median of +0.003, 32% of them are negative, and their 97.5th percentile (+0.092)
  lies just above the estimate.
- **The intervals not chosen (exploratory).** The summary stores the three intervals. The basic
  interval, which passed the calibration with a largest share of misses of 0.5% against the
  percentile's 0.0%, is +0.0698 to +0.2358; the bias-corrected interval, which failed it, +0.0211 to
  +0.1093. On either, H8 would hold. The rule fixed before the run chose the percentile interval,
  and the reading stands. The intervals disagree because the resampled gains sit well below the
  estimate, and the three constructions treat that offset differently: the percentile interval
  keeps it, the basic interval reflects it, the bias-corrected one moves its levels. What the data
  show is that, on these 1,440 images, the morphology moved DINOv2's k-means partition toward the
  classes at 19 of 20 seeds; how often that happens on a new sample of units, the bootstrap does not
  pin down.
- **Secondary analyses** (estimate, 95% interval, Holm-adjusted p-value). S1, H2's pair:
  +0.0808 [−0.0702; +0.0910], 1.0. S3a, EfficientNet-B0's matched pair: +0.0079 [−0.0237; +0.0387],
  1.0. S3b, H2's own pair with H8's statistic: +0.0109 [−0.0166; +0.0375], 1.0. S3c, DINOv2 against
  EfficientNet-B0, both at 95%: +0.0320 [−0.0075; +0.1247], 0.50. S4, one image per unit: +0.0821
  [−0.0722; +0.0907], 1.0. None shows a difference, and none points the other way. S2, H2's
  statistic (image-level NMI, k-means without weights, the bootstrap of images, basic interval):
  −0.0011 [−0.0168; +0.0218]; there DINOv2 alone already reaches 0.9517 and the fusion 0.9506.
  Without the unit weights, k-means on DINOv2 alone does not take the partition described above:
  the primary's gain comes with the weighting that counts every unit once.
- **S5.** Seed-to-seed ARI of the 20 partitions: dinov2_95 0.997 on average (0.991 at least),
  fusion_95 0.976 (0.765 at least, seed 50); the two arms agree with an ARI of 0.762 to 0.992 (0.775
  on average). EfficientNet-B0's arms reach 0.864 to 0.875 (unit-weighted). The silhouettes are in
  the summary; they compare nothing across spaces.
- **For the next pull request.** The estimate favours fusing the morphology in DINOv2's space with
  k = 6 and units weighted, and the pre-registered interval does not exclude 0: H8 does not
  establish it, and S2 shows that without the unit weights the fusion adds nothing. If P2's
  production regrouping fuses the morphology, it does so on this evidence, said as such, and with
  its own configuration (k = 28, cosine distances) evaluated on the pool.
- **Checks of the results.** The test of the tracked summary computed every estimate, bound,
  p-value and reading again from the stored scores and resamples, and checked the protocol's
  SHA-256, the frozen code, H2's numbers, the caches' digests, the single thread and the versions.
  The author recomputed the 20 seeds of both primary arms from the caches, on one thread: the same
  NMIs and inertias, bit for bit. After the run, the summary's numbers were read to write these
  notes and the README; no other look was taken.
- **The files moved (26/12/2026).** This protocol was `defect_clustering/PROTOCOL_H8.md`. Its
  runner is now `experiments/neu/run_clustering_dinov2_neu.py`, its summary
  `results/neu/outputs_clustering_dinov2_neu_summary.json` and the calibration's record
  `results/neu/checks/outputs_clustering_h8_check.json`. The text above the notes is unchanged, so
  its SHA-256 is still the summary's; the paths it cites are the old ones
  (`docs/protocols/README.md` maps them). In the runner only paths changed:
  `docs/provenance/moves.json` lists each edited line and `tests/test_provenance.py` replays them.
  `h8_check.py` neither moved nor changed, since its record and the runner compare its digest. That
  record is frozen: to check it, run `python -m defect_clustering.analysis.h8_check` with
  `--output` naming another file and compare; without `--output` it writes at the root.
- **The units are not places (added on 30 December 2026).** The search that made the near-duplicate
  groups had missed 2,529 of 3,680 pairs. The 777 units that H8's NMI counts once each, and that its
  bootstrap draws, are 409 places: with the places as units, both the estimates and the intervals
  would differ. No reading above changes, and none is tested again:
  [neu-photographs.md](../neu-photographs.md) says what was found.
- **Where this is reported (added on 30 December 2026).** The README became a short page, which
  keeps the estimate and the interval, rounded, and the reading. What this protocol asks of the
  README moved, with its words and its numbers, to
  [results-neu.md](../results-neu.md#h8-morphology-fused-with-dinov2).
