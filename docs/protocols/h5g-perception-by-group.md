# Perception on NEU-DET, split by near-duplicate group: pre-registered protocol (H5-G)

Committed on 20 December 2026 with its analysis code (`steeldefect_perception/groups.py`,
`run_perception_neu_groups.py`) and their tests, and pushed, before any head was fitted or
scored on the split by group. `protocol.py`, the code that ran H5, is not edited (its SHA-256
is `953f341c…6a4f59`, checked by the run): the bootstraps by group are in `groups.py`, and
with one image per group they are H5's, draw for draw. The summary records the commit the run
started from. A change made after a result is marked exploratory in the report, and the
pre-registered analysis is reported as well.

A draft of this protocol was reviewed before it was fixed, by two independent reviewers (its
integrity as a pre-registration; the implementation it implies). A third review, of its
statistics, was cut short; its open question, whether to draw the groups within classes, was
settled by the synthetic check at the end. Nothing below was changed after a result, there
being none.

## Why

H5 (`PROTOCOL.md`) split NEU-DET by image. The coil simulator's pixel search then showed that
61% of NEU-DET's images share pixels with another (1,091 of 1,800; rules in
`steeldefect_simulator/SIMULATOR.md`, counts in `outputs_simulator_neu_summary.json`): of H5's
360 test images, 168 share pixels, as they are or turned, with an image of its pool, and each
of its 20 labeled sets shares pixels with 10 to 22 test images. Both embeddings saw the same
leaks, but what they were worth was not measured. H5-G repeats H5 on a split that no
near-duplicate group crosses, and an audit describes the leaks on H5's own runs.

Known when this was written: H5's results as `outputs_perception_neu_summary.json` holds them
(macro-F1 0.9729 against 0.9424, gain +0.0305 with a 95% interval from +0.0143 to +0.0469; the
20 values per set, the McNemar counts, the temperatures and the calibration), and no result
per image; the groups and the counts of `outputs_simulator_neu_summary.json`, the manifest
having been frozen after H5's result by rules that no score entered; the DINOv2 cosines of
overlapping crops (`SIMULATOR.md`, *Before the rules were fixed*); the pairs below the
thresholds and the make-up of the labeled sets given below. Every choice H5 made is kept as
it was, the temperature's search bounds included, although five of H5's temperatures sat on
the lower one. No head had been fitted or scored on the split by group.

## Hypothesis

**H5-G.** On a split of NEU-DET that no near-duplicate group crosses, a frozen DINOv2 ViT-S/14
embedding, with a multinomial logistic head trained on 50 labeled images, gives a higher
macro-F1 than the frozen ImageNet EfficientNet-B0 embedding with the same head.

## Data

- **Split.** The simulator's frozen manifest: `steeldefect_simulator/manifest/neu_images.csv`
  (SHA-256 `14209554…bed509`) and `neu_near_duplicates.csv` (`b2ca2591…4fec29`); the run stops
  if either differs. 1,080 pool images and 360 test images, 180 and 60 per class; the 360
  images of the A/B slice are not used. A near-duplicate group lies in one subset: no pair the
  search kept (a peak correlation of at least 0.97 as they are, 0.98 turned; `SIMULATOR.md`,
  Amendment 2) joins a test image and a pool image. The 360 test images form 208 independent
  units, 62 groups of 2 to 13 images and 146 lone images (the manifest's `group` column, where
  a lone image is its own group): from 15 units (scratches) to 54 (patches) per class. Below,
  a group is such a unit; each test group is of one class.
- **Below the thresholds.** The search still finds 1,653 pool-test pairs with a peak in
  [0.90, 0.97) as they are, 678 of them within a class, on 87 of the 360 test images, and
  1,122 same-class pairs at 0.90 or more turned: 91 test images in all. On the same 64,800
  same-class pool-test pairs, the four mirror decoys of Amendment 2 give 245 to 682 such
  pairs, 436 on average: by that amendment's estimate about 240 of the 678 are not chance,
  and by the largest decoy none is. Overlaps of less than 100 pixels on a side, and turned
  copies across two classes, were not searched. These 2,775 pairs are in `steeldefect_perception/neu_pairs_below_threshold.csv` (SHA-256
  `edd90179…756da0`), written from the search's arrays and committed with this protocol; the
  secondary analysis 5 uses them.
- **Embeddings.** The two embeddings of `PROTOCOL.md`, read from the same caches and never
  computed again. Their rows are matched to the manifest by its `file` column (the path under
  the NEU-DET folder, written with "/"), one to one for the 1,800 images, or the run stops;
  the folder's class must be the manifest's; the images' fingerprint must be the one of the
  manifest's record, of the caches' records and of H5's summary.
- **Labeled sets.** 20 simple random samples of 50 images from the pool, with seeds 0 to 19:
  `protocol.labeled_draws` on the pool's row numbers in ascending order, the rows being the
  1,800 images as `run_neu_p1p2.list_data` returns them (class folders, then file names, both
  sorted as strings). The draw picks positions, and both pools hold 180 images per class in
  that order: set d has the class counts of H5's set d, and shares at most 5 images with it.
  Both embeddings get the same 20 sets; their SHA-256 (each set's files in that order joined
  by ",", the sets joined by a line feed) is `9265be74…309c3f`, checked by the run, and the
  summary lists them as image_ids. The samples are of images, as in H5 and as a labeler would
  meet them: a set holds 37 to 47 groups, and 6 to 18 of its 50 images share a group with
  another of the set.

## Head

As in `PROTOCOL.md`: `StandardScaler` fitted on the labeled images, then
`LogisticRegression(C=1.0, max_iter=5000)`. Nothing is tuned; `protocol.fit_head` is used as
it is.

## Run

One run of `run_perception_neu_groups.py` computes everything below, with the package versions
of `requirements-lock.txt`, as H5, and the numerical libraries on one thread
(`run_neu_p1p2.one_thread`). It starts with H5's own split and labeled sets, through
`protocol.evaluate`: the 40 macro-F1 values of its heads must equal `per_embedding.*.macro_f1`
of `outputs_perception_neu_summary.json` (SHA-256 `ccc736b7…d6e2b3`), its estimate and bounds
`primary.estimate`, `ci_low` and `ci_high`, and its McNemar counts (11 and 0), all exactly; the
calibration numbers within 1e-9. H5 recorded no digest of its embeddings: this check is what
shows that the caches and the environment are H5's. If it fails, the run stops there: no head
is fitted on the split by group, nothing is written, and the cause is recorded here as an
amendment before the next run. The summary is written once, at the end, with the SHA-256 of
both cache files.

## Primary analysis

- **Metric**: macro-F1 over the 6 classes on the 360 test images.
- **Estimate**: Δ̄, the mean over the 20 sets of macro-F1(DINOv2) − macro-F1(EfficientNet-B0).
- **Interval**: a two-way bootstrap with B = 2,000. The images of one group are crops of one
  region and are not independent; the groups are the independent units the search could find.
  The test images are taken in the order `run_neu_p1p2.list_data` reads them, and the groups
  are numbered by their first image in that order. Each replicate draws, from one generator
  `numpy.random.default_rng(2026)`, the 20 set indices (`integers(0, 20, 20)`), then 208 group
  indices (`integers(0, 208, 208)`), over all classes together; its images are those of the
  groups drawn, in the order drawn, a group drawn twice counted twice. With one image per
  group these are the draws of `PROTOCOL.md`. The bounds are the (B + 1)p-th of the B
  replicates for p = 0.025 and 0.975.
- **Criterion**: H5-G holds if the lower bound of the 95% interval of Δ̄ is above 0, on the
  unrounded value.

The groups are drawn over all classes together, not within each class, although the split
fixes 60 test images per class: it is H5's bootstrap when every group is one image, and on
synthetic predictions with the manifest's groups it keeps its level (see *Checked before the
run*).

## Secondary analyses

They are reported and do not decide H5-G. If one were used to conclude, it would be corrected
with Holm's method, over the analyses 1 to 3. Every bootstrap below has B = 2,000 and its own
generator `numpy.random.default_rng(2026)`, as H5's two had.

1. **One image per group.** The same estimate on the 208 test images that have the smallest
   `image_id` of their group, in the same order, with H5's two-way bootstrap (the images
   resampled): every region counts once, whatever the number of its crops.
2. **McNemar**, per labeled set, exact, on those 208 images (the test assumes independent
   pairs): how many of the 20 sets favour each embedding at p < 0.05.
3. **Calibration** of each head on the 360 test images: ECE over 15 bins and the Brier score,
   before and after the temperature of `PROTOCOL.md`, as means over the 20 sets; for the
   scaled ECE, the basic interval of the two-way bootstrap by group. The temperature's 5 folds
   are by image, as in H5, although labeled images share groups. Target for DINOv2, as in H5:
   a mean scaled ECE below 0.05. Reported too: how many temperatures sit on the search's lower
   bound.
4. **H5 beside H5-G.** The means and Δ̄ of both, side by side. They differ by the split, the
   test images and the images of the labeled sets, not by the sets' class counts; the table
   describes, it does not test.
5. **Below the thresholds.** Δ̄ computed again after leaving out, for each labeled set, the
   test images that `neu_pairs_below_threshold.csv` pairs with one of its 50 labeled images:
   29 to 73 of the 360 test images per set, 54 on average, counted before any result. No
   interval is given: the images left out are mostly pitted_surface, inclusion and scratches,
   so the change mixes a residual leak with the class mix. It describes and decides nothing.
6. **H5's interval.** The interval of H5's bootstrap on the same predictions, the 360 test
   images resampled as if independent, beside the primary one: it shows what the dependence
   between crops costs, and decides nothing.

## Audit of H5's leaks (exploratory)

On H5's own split and labeled sets, with the predictions of the run's first step. For each
labeled set, H5's test images fall in three parts: (a) those that `neu_near_duplicates.csv`
pairs, in either direction, with one of its 50 labeled images (10 to 22 per set, 270 cases over
the 20 sets, the count the README gives); (b) those without such a pair but in the
near-duplicate group of a labeled image (28 to 50 per set, 701 cases); (c) the others (297 to
322 per set, 6,229 cases). Reported for each embedding: the right answers and the images of
each part, summed over the 20 sets (accuracy = sum of right answers / sum of images), in total
and per class, since the parts do not have the test's class mix (part (a) holds 80 scratches,
59 inclusion, 55 pitted_surface, 46 rolled-in_scale, 24 crazing and 6 patches cases); and Δ̄
computed on (c) alone, and on (b) and (c) together, beside H5's Δ̄.

This reads H5's test images a second time, against its protocol's "used once": it is
exploratory, tests nothing and decides nothing. It publishes the pooled numbers listed above
and no number per image.

## Reporting

The results go to `outputs_perception_neu_groups_summary.json` and to the README, whatever they
are, with the digests above, the images' fingerprint, the embeddings' records and the
environment. Three readings of the primary interval are fixed now, and the summary carries one
of them:

- lower bound above 0: H5-G holds;
- interval holding 0: the gain is not shown on 208 groups; the README gives the estimate and
  the interval and does not conclude that the embeddings are equal;
- upper bound below 0: EfficientNet-B0 does better.

A secondary analysis that points the other way is reported in the same paragraph. The README
gives four decimals, and more for a bound that would round to 0.0000. The run saves the
predictions and the scaled probabilities beside the caches, untracked, and the summary records
their SHA-256: a later audit reads that file and does not score the test images again.

**The test images.** The split's 360 test images are scored once for H5-G, by this run. 72 of
them were among H5's 360 test images, and 119 were in at least one of H5's labeled sets; H5
published no result per image. The audit scores H5's test images again: 225 of them are in the
new pool, 63 in the A/B slice and 72 in the new test. They stay the final test of the
inspection loop, by the rule of its design: the final test only reports, once per
pre-registered hypothesis, and no choice relies on it. The README lists each read of these
images with its protocol.

**The backbone** is not chosen on them. It stays the frozen DINOv2 ViT-S/14 fixed in the
design before H5 was run, whatever H5-G gives: if H5-G does not hold, the README says so, and
the loop is built on DINOv2 all the same. A later change of backbone would need its own
protocol: the choice would be made by cross-validation on the pool with folds by
near-duplicate group, and a test of the new choice on these images would be reported as a
second look at them for this question.

## Checked before the run

On synthetic predictions only (no NEU-DET embedding, no head), with the manifest's 208 test
groups, their sizes and classes, 20 sets, errors partly shared inside a group, 300 datasets per
setting and B = 200:

- with equal embeddings, the lower bound by group was above 0 in 2.0% of the datasets when 30%
  of the latent variance was shared inside a group, and in 1.3% when 60% was (nominal 2.5%);
  the bound of H5's bootstrap by image, in 3.0% and 3.7%;
- the interval by group was 1.11 and 1.29 times as wide as the interval by image;
- drawing the groups within each class gave 2.0% and 2.0%, and an interval 2 to 3% narrower
  than drawing them over all classes: no reason to leave H5's draws;
- with accuracies of 0.97 against 0.94, the lower bound by group was above 0 in 83% and 76% of
  the datasets (by image 88% and 88%): the split by group has less power, as it should.

These figures describe the synthetic model, not NEU-DET.

## Notes after the run

Added on 20 and 21 December 2026, after the run of commit `b6c6180`. Nothing above was edited:
the summary records the SHA-256 of this file as it was when the run started, and a test compares
the text above this heading with it.

- **The run.** One run, in the locked environment, on one thread, from commit `b6c6180` with the
  tracked files unchanged. H5 was reproduced exactly (largest calibration difference 0.0); then
  the heads were fitted on the split by group. The primary interval holds 0: the second of the
  three readings.
- **A count.** "These 2,775 pairs" counts a pair once per symmetry under which it reaches 0.90:
  the file holds 2,758 distinct pairs of a test and a pool image. The analysis uses each test
  image's set of partners and does not depend on that count.
- **A digest.** The summary names `neu_pairs_below_threshold.csv` without its SHA-256; the run
  checks the file against the digest written in *Data* before any head is fitted.
- **One analysis more, exploratory.** The README also gives H5's interval when its own 360 test
  images are resampled by the 274 units they form, 39 near-duplicate groups of several crops
  (125 images) and 235 lone images: +0.0129 to +0.0494, from the predictions the audit computed
  again. It was not registered and decides nothing; a review of the results computed it first,
  and the choice to report it was made after it was seen. It allows for crops of one region
  among H5's test images, not for the pixels they share with H5's pool. A script written after
  the run computes it, `run_perception_neu_h5_by_group.py`, with the bootstrap of this protocol,
  its seed and its 2,000 replicates; it fits no head, and stops unless the stored predictions,
  resampled by image, give H5's published interval exactly. Its summary is
  `outputs_perception_neu_h5_by_group_summary.json`.
- **Looks at the stored predictions.** Before the results were committed, two independent
  reviews recomputed every reported number from the stored predictions with code of their own,
  and found them equal. They also looked at the predictions in ways that are in no protocol.
  These looks decide nothing, and no choice rests on them but the one of the note above.
  - *How close the primary bound is to 0.* Run again with seeds 0 to 29, the registered
    bootstrap gives a lower bound between -0.0021 and +0.0003, above 0 for 2 of the 30; with
    seed 2026 and 20,000 replicates it gives -0.0009 (both computed again with
    `groups.two_way_bootstrap_by_group`). With the groups drawn within classes, the alternative
    that *Primary analysis* set aside, the code of one review gives +0.0004 with seed 2026 and
    2,000 replicates, a bound above 0 for 11 of 40 other seeds, and -0.0004 with 40,000
    replicates. The registered draw, seed and number of replicates decide: the gain is not
    shown. The bound lies within the bootstrap's own noise of 0, and below 0 with more
    replicates under either way of drawing.
  - *The other looks, which are not reported.* On the new test: the predictions by class;
    without the few groups that carry most of the difference, and on the lone images alone; one
    image per group drawn at random; random images left out in place of the partners below the
    thresholds, and the same test images in the sets where a partner is labeled and in those
    where none is; the spread of the registered replicates; the interval by image with other
    seeds, with more replicates and within classes. On H5's runs: the same test images in the
    sets where they are paired and in those where they are not; bootstraps of the audit's
    differences; one image per group; the interval by group of the note above with more
    replicates.
  - A last review, of the texts and of the script written after the run, recomputed reported
    numbers only and checked that each stored prediction is the class of highest stored
    probability; one of its scripts also printed the mean of the 2,000 replicates of H5's
    interval by image, which no summary reports.
- **The code of the run.** `groups.py`, `protocol.py` and `run_perception_neu_groups.py` are
  unchanged since the run: a test compares them with the digests the summary recorded. They stay
  as they are: the summary is not written again, and a later change goes to a new module.
- **The files moved (26/12/2026).** This protocol was `steeldefect_perception/PROTOCOL_GROUPS.md`.
  Its runner is now `experiments/neu/run_perception_neu_groups.py` and its summary
  `results/neu/outputs_perception_neu_groups_summary.json`; the exploratory script and its summary
  moved beside them. The text above the notes is unchanged, so its SHA-256 is still the summary's;
  the paths it cites are the old ones (`docs/protocols/README.md` maps them). In the runner only
  paths changed, and one declared line: its check of the frozen files opens H5's summary where it
  now is, because `groups.FROZEN` still names the old path and `groups.py` stays as it was (H8's
  calibration records its digest). `docs/provenance/moves.json` lists each edited line and
  `tests/test_provenance.py` replays them.
- **The split puts images of one place on both sides (added on 30 December 2026).** The groups that
  it keeps whole are not the places of steel: the search that made them had missed 2,529 of 3,680
  pairs. At least 185 of the 360 images of the test show steel that an image of the pool shows, and
  the labeled sets show the places of 55 to 119 of them, and share steel with at least 7 to 36. The
  208 groups that the interval counts are 147 places: the interval is likely too narrow, and it
  holds 0 as it is. The audit of H5's leaks rests on the same search: of the 6,229 cases that it
  took for unlinked, 1,435 are of a place that the labeled set shows, 269 of them linked to one of
  its images. No reading above changes, and none is tested again:
  [neu-photographs.md](../neu-photographs.md) says what was found, and an analysis of its own, its
  plan first, will give this difference with the places as units.
- **The difference by place (added on 30 December 2026).** [by-place.md](by-place.md), exploratory,
  its plan committed first, read the saved predictions once more. With the test's 147 places as
  units, the interval of the primary difference runs from −0.0012 to +0.0436. On the test images
  whose place no labeled image shows, at least 241 for each labeled set, the difference is +0.0174
  (−0.0085 to +0.0461). No reading above changes.
- **Where this is reported (added on 30 December 2026).** The README became a short page, which
  keeps the estimate and the interval, rounded, and the reading. What this protocol asks of the
  README moved, with its words and its numbers, to
  [results-neu.md](../results-neu.md#h5-g-the-same-on-a-split-by-near-duplicate-group): the
  estimate, its interval, the analyses in the same paragraph, and the [list of the reads of these
  images](../results-neu.md#reads-of-the-test-images).
