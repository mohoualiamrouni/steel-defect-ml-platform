# The pilot of H9: what the loop's labels are worth to a cutting plan, on the pool alone

Written, committed and pushed before the pilot runs. The text above "Results" is the plan: the
pilot's summary (`results/neu/outputs_regret_pilot_neu_summary.json`) records its SHA-256, and a
test compares the two as soon as the summary exists. The code is `steeldefect_decision/pilot.py`,
`steeldefect_decision/study.py`, which H9 will use as it is, and
`experiments/neu/run_regret_pilot_neu.py`.

## Why

H6 showed that a few labels make the loop's heads better at naming the defects. H9 will ask what
that is worth to the decision that follows: under the coil simulator, by how much do the cutting
plans made with the loop's last champion beat those made with its first, in m² of grade A a coil?

The sign is close to a foregone conclusion, and this plan says so: the simulator makes a defect's
severity depend on its class, the plans use the class probabilities, and the second amendment below
makes the outcome more certain still. What is not known is the size of the gain, whether its
announced error is right, and what it rests on. The pilot measures these three on the pool, before
H9 reads the test.

## Settings, and what they change in the integration design

The integration design planned on one predicted severity a defect and on the coil's flatness class,
with free cuts, valued the plans on one draw of the severities, and took its interval from a
bootstrap that rebuilds the coils. It fixed two criteria. The first decides H9: the lower bound of
the 95% interval of the gain, paired by coil and by layout, above 0. The second is on the severity
model: its 90% intervals hold 87 to 93% of the test's severities, with the true classes, then with
the predicted ones. Both stay. The second does not decide H9: it is reported as passed or failed,
with the true classes, then with those that the last champions name (the mean of the 20 runs'
shares), beside its chance of failing (item 8). Five amendments, made on the pool and declared here
before H9 reads the test:

1. **A cut costs 10 m² of grade A.** With free cuts the plan cuts out nearly every group of
   near-duplicate defects, whatever its class: a plan made without knowing any class then loses
   0.015 m² a coil, on coils worth about 1,500. Perception cannot matter there. The price is set by
   hand, not by its power: at the coils' mean width of 1.5 m, it is 6.7 m of strip. Costs of 5, 20
   and 40 are reported beside it.
2. **The plan maximises the expected value** under the chance of each grade, instead of trusting
   the likeliest severity. The design's plan and its cautious variant, on the upper end of the
   severity's interval, are reported beside it. This amendment weighs on the outcome. In the
   explorations at a cost of 20, the design's plan gave as large a gain (4.1 m², against 3.75), but
   one that changed far more from run to run: above 0 in 37 of 60 cases of a fold and a seed,
   against 60 of 60. The design's own test would have been uncertain; this one is nearly certain.
   The expected-value plan was chosen because it is better whatever the head: with the true classes
   it loses 0.1 to 0.6 m² to the plan made from the rule's own chances, the design's 22 to 44.
3. **The flatness class is left out.** The simulator draws it apart from the defects.
4. **The simulator's noise and scrap bands are integrated**, in closed form, instead of drawn
   once. The expectation is the same; the variance is smaller. The noise is drawn once for each
   image and is the same on every layout, so more layouts would not average it out. The version
   drawn once is reported beside it.
5. **The error is read from the coils already planned** (`steeldefect_decision/inference.py`), with
   a Student interval on the runs' degrees of freedom. Rebuilding the coils from resampled images, a
   layout or two at a time, gives the error of a mean over a layout or two, not over 200. The
   independent unit is the group of near-duplicate images, within each class, at every α; the design
   took the image, or the coil when α is small.

The rest of the chain is `steeldefect_decision` as it is (`docs/inspection-loop.md`): a severity
model that averages eleven splits, taught by images outside the scrap bands; the defect's area as
annotated; P3's grade values (1, 0.7, 0.4 and 0.05 for A, B, C and scrap), thresholds (0.2, 0.4 and
0.6) and smallest piece (5 m × 0.3 m), which are assumptions; plans on a grid of 100 × 20, coarser
than the design's 200 × 40 (item 11 says what that changes); and 200 layouts of the same images.

## Known when this was written

- **H6's results on the test**, published: with TypiClust, a mean macro-F1 of 0.814 for the first
  champion and 0.970 for the last. H6's gate left its 20 last champions at 17 labels in 9 runs, 28
  in 5, 39 in 3 and 50 in 2; one run never promoted a challenger and kept its first champion.
- **H6's pilot**, published: on the pseudo-tests of this pilot, its heads have a mean macro-F1 of
  0.789, 0.946, 0.974, 0.979 and 0.981 at 6, 17, 28, 39 and 50 labels.
- **Explorations on the pool**, on 27 December 2026, with the heads of H6's pilot, in no protocol.
  They chose the amendments, and they tell most of what this pilot will find:
  - *With drafts of this package*: at a cost of 5, 10, 20 and 40, going from 6 to 17 labels was
    worth 1.0, 1.8, 3.3 and 5.5 m² a coil, about 0.1 to 0.6% of the coil's value, and took away 78
    to 82% of the loss due to the class. The power of rule 3 was about 1.00 at the four costs.
  - *With the same drafts, at a cost of 20*: a gain above 0 in 59 of 60 cases of a fold and a seed
    (60 of 60 in the other runs that amendment 2 quotes); 0.36 m² more from 17 to 50 labels (0.30 at
    a cost of 10); at most 0.05 m² where the class says nothing, seen before the bound of rule 4 was
    set; the largest gain for the declared order of the classes' base severities among 16 orders,
    and a negative one, for most orders, when the severity model was left wrong; 0.7, 2.0, 2.9 and
    3.3 m² with 60, 120, 240 and 720 measured defects; with the area unknown, a loss of 6.0 and 6.5
    m² on two folds even with the true classes, where the gain is 4.5 and 3.7 (3.6 and 3.1 with
    areas read with an error of 40%); 2.9 m² a coil short of its promise with the first champions
    and 5.2 with the heads on 17 labels; 4.3 m² against 3.2 with sheets of the whole width; 0.12
    (0.11) less on a grid of 200 × 40, on one fold.
  - *With this package*, at the declared setting and for H6's mix of last champions: on 320 layouts
    that the pilot does not use, a gain of 2.37 m² (standard error 0.35) on fold 0 and of 1.87
    (0.26) on fold 1. The images, the runs and the severity models are the pilot's own, so it will
    find nearly the same two numbers.
  - *On the first 20 of the pilot's own layouts of fold 0*, with a draft: a gain of 3.0 on the coils
    without a band and a loss of 1.3 on those with one; a gain of 1.6 over first champions put at a
    temperature of 0.6 (item 5 takes 0.51 on this fold); of 3.3 with the design's plan and 1.0 with
    its cautious variant; severity intervals that hold 92.5% of the severities when the classes are
    known, so that the design's criterion on them would fail about four times in ten.
  - *The error formula*: 24 synthetic datasets at a cost of 20 found a draft of it a little too
    large. In emulated studies whose true error is known, and whose gains follow the formula's own
    model, the present one announces 1.06 times the true variance on average.
  - *The review of this plan*, on layouts that the pilot does not use (dispositions 90,000 to
    99,999), fold by fold. On 12 layouts: a gain of 2.00, 1.88 and 1.62 m², and of 1.28, 1.30 and
    1.07 over first champions at the temperature of item 5. On 20 layouts: 0.03, 0.01 and −0.02
    where the class says nothing. On 130 synthetic datasets of one layout: 2.35, 2.00 and 1.58
    (standard errors of 0.05) with units of the fold's own sizes, 2.02, 1.69 and 1.37 (0.04) with
    the sizes that item 1 gives them (0.78, 0.81 and 0.83 of the loss, against 0.80, 0.82 and
    0.82). The former put 13.9 units on a coil where the test has 11.9. The test's sizes dealt at
    random gave 1.84 on fold 0: a unit of one image could then be repeated 13 times, which is why
    item 1 deals them by rank. Two other ways, tried before it, gave more: 2.09, 1.83 and 1.49 when
    each unit of the test is replaced by one of the fold of the nearest size, 2.23, 1.77 and 1.44
    when the fold's larger units are drawn more often, so that a class has 60 images on average.
    The prediction of rule 2 hangs on this choice by about 0.1 m². The severity models of 14
    resampled campaigns moved the gain on fold 0 by 0.11 m² (standard deviation).
- No plan has been made for an image of the test, and this work has read no prediction on it.

## What it reads

- The 1,080 pool images of the simulator's manifest: their classes, annotated areas and
  near-duplicate groups, the noise and the outlier that the simulator drew for each, and which of
  them a scrap band covers on the stored layout of α = 1 (13).
- The folds, seeds and labeled sets of H6's pilot
  (`steeldefect_loop/outputs/neu_pilot_predictions.npz`, untracked, SHA-256 `ba75560a…` in its
  summary), and the DINOv2 ViT-S/14 embeddings of its cache (`414dae7b…`), of which the rows of the
  A/B subset and of the test are dropped at once. The heads are fitted again on the stored labeled
  sets. The classes that they give must be the stored ones, image by image, or the run stops.
- H6's summary, for the labels of its last champions only: a decision of the gate, on the A/B
  subset.
- How many images each near-duplicate unit of the test holds, class by class, from the manifest: 43
  units of crazing, 22 of inclusion, 54 of patches, 34 of pitted_surface, 40 of rolled-in_scale and
  15 of scratches, of 1 to 13 images, 60 images a class. This is a structure, without a pixel, a
  prediction or a score.
- For the checks of integrity only, as H6's pilot does: the names of the files in NEU-DET's folder,
  the fingerprint of its 1,800 images and the whole manifest. No image of the A/B subset or of the
  test is planned for or scored.

## The design

- **Folds**: the three of H6's pilot. Each pseudo-test holds 278 images in 194 units, which the
  simulator places on about 14 coils. The severity model of a fold is taught by the pool's images
  that are neither in the fold nor in a scrap band: 796, 789 and 795 images. The 7 units of more
  than 13 images, the size of the test's largest, are in no pseudo-test: 246 images, of which 116 of
  scratches and 111 of pitted_surface. They are in the three pseudo-pools, where they teach the
  severity model and give the heads a part of their labels (7 of 17 on average).
- **Runs**: the 20 seeds of H6's pilot (1000 to 1019), with TypiClust. A run's first champion is
  its head on 6 labels. Its last champion is its head on 17, 28, 39, 50 or 6 labels, in the shares
  that H6's gate left (9, 5, 3, 2 and 1 in 20): the gain of a run is the average of the gains of
  these heads, with these weights. At 6 labels the gain is 0 by definition.
- **Layouts**: drawn by the simulator (`coils.layout`, the pool's streams). Each fold has its own
  200, and each synthetic dataset too. None is disposition 0, the layout that the manifest stores.
- **W(m)**, the worth of a coil: the value of the plan made from the probabilities of head *m*, less
  the price of its cuts, averaged over the simulator's noise and scrap bands
  (`regret.Worth.expected`), in m² of grade A.
- **The gain** Δ = W(last champion) − W(first champion), averaged over the runs, the coils and the
  layouts. The value of the best plan cancels: Δ is the difference of the two regrets.
- **The loss due to the class** L(m) = W(plan made with the true classes) − W(m), with the same
  severity model, and **the share of it that the labels take away** ρ = 1 − L(last) / L(first), from
  the means.
- **References**: the plan made from the rule's own chances (no belief can beat it on a coil
  without a band); the plan with the true classes; the plan with the class unknown, its chances
  being the shares of the classes among the 50 teaching images of the nearest areas.

## What it estimates

At a cost of 10 and α = 1 unless said otherwise.

1. **The error formula, at the test's size.** 60 synthetic datasets, 20 a fold, each laid out 200
   times. A dataset draws 20 runs with replacement among the fold's, and gives them the labels of
   H6's 20 last champions in a random order. For each class, it makes as many units as the test
   has. A number between 0 and 1 is drawn for each: its unit is the one at this share of the fold's
   units of the class, sorted from the smallest to the largest (units of one size are drawn alike),
   and it is given the size at the same share of the test's, sorted alike. Its images are left out
   at random, or taken again, to reach this size. Units of the fold's own sizes, which are smaller,
   would put more of them on a coil and make the gain too large. The truth is the mean of the
   fold's 20 estimates. z is an estimate minus the truth, over its announced standard error. The SD
   of z (57 degrees of freedom: known to about 9%) is reported for Δ and for ρ. The same with the
   first 10 datasets of each fold (30 in all), laid out at α = 0.1 and at α = 10.
2. **The gain and ρ**, fold by fold, with the three parts of their error; Δ as a share of W(first
   champion); the gain had no coil a band, and had every coil one (the same coils, valued both
   ways); Δ on the severities drawn once.
3. **The gain by labels**: W at 6, 17, 28, 39 and 50 labels and for the references, and the gain
   from each number of labels to the next.
4. **The costs** 5, 20 and 40, and **α** = 0.1 and 10: the same as 2 and 3.
5. **The confidence of the first champion.** On 6 labels a head's temperature cannot be
   cross-validated and stays at 1. The gain is computed again with first champions whose
   temperature is the median of the fold's twenty heads on 17 labels, to separate their confidence
   from their errors; it stays 0 for the share of the runs that never promoted. H9 will take the
   median of the sixty heads on 17 labels.
6. **The other policies**: the design's plan and its cautious variant, each with its own gain and
   interval.
7. **The promises.** Each piece is promised the best grade that its plan believes at 90% or more:
   the area expected to fall short of its promise, for the first and the last champions.
8. **The severity intervals**: the share of the fold's severities that they cover, out of the bands,
   with the true classes, with the first and with the last champion's: of the severities that were
   drawn, and with the noise integrated. With it, how often the design's criterion on them (a
   coverage from 0.87 to 0.93 on the test's 360 images) would fail by chance, run by run, then
   averaged.
9. **Three controls.**
   - *A world where the class says nothing*: all the bases equal, at their mean, the severity model
     taught again. The gain should be 0.
   - *Other orders of the bases*: the six base severities dealt to the classes in 50 random orders,
     the severity model taught again by each rule. The distribution of Δ and of ρ (minimum,
     quartiles and maximum), and how many orders are below the declared one on the same layouts.
   - *A severity model left wrong*: the same 50 orders, with the severity model of the declared
     rule. It shows what a better head is worth when what follows it is wrong.
10. **What the severity model is given.**
    - *Fewer measured defects*: 60, 120 or 240 teaching images, each of another unit, 8 draws of
      each number; and 8 resamples of all the units that teach, whose spread is the severity model's
      own part of the uncertainty, absent from 1.
    - *The area*: unknown (the same for every defect), or read with a relative error of 40%.
11. **The shape of the plans**: sheets of the coil's whole width only, as a line that never slits
    would cut; and a grid of 200 × 40.

Items 9 to 11 are means, fold by fold, without an interval: they have too few layouts for one, 20 a
fold (10 for the fine grid, 5 for each order of the bases). At the declared setting, the layouts
alone move such a mean over the three folds by about 0.06 m² (0.09 with 10 layouts, 0.13 with 5),
and a difference on the same coils by less; the runs and the images add to it. These means give
orders of magnitude, not tests. For each run they take, as item 8 does, the head at the labels of
one of H6's last champions, in the order of the seeds, instead of the average over the five numbers
of labels. They are compared with the declared setting, computed in the same way on the same coils.

## The rules

1. **The interval of H9.** Its form is fixed: Δ̂ ± t(0.975; 19) × k × SE, with
   k = max(1, the SD of z for Δ). The same for ρ, at every cost, with its own k. Every other reading
   takes the k of Δ: the gain from a number of labels to the next, without a band, with one, on the
   severities drawn once, over more confident first champions, as a share of W, at another cost or
   with another policy, and the loss when the class is unknown. At α = 0.1 and 10, the two k are
   those of that α's datasets, for every reading (27 degrees of freedom: known to about 14%). A
   secondary reading used to conclude is corrected by Holm, as the design asks. The pilot's own
   intervals (items 2 to 6) are the formula's, without k, which is given beside them. If the SD of
   z for Δ or for ρ is above 1.5 at the declared setting, the formula is wrong here: H9 is not
   registered before the reason is found and the check run again.
2. **What H9 is expected to give.** The prediction for the test is the mean of the 60 datasets'
   estimates, fold by fold then over the folds. Its variance adds four parts: the variance of a
   dataset's estimate within its fold, that of the pilot's own mean over the three folds (from 2),
   and twice that of the severity model (from 10: the variance over the 8 resamples within a fold,
   averaged over the folds), once for the pilot and once for the test. The same pool teaches both
   models, so this is more than their difference: the interval is a little too wide. H9's protocol
   gives the 95% interval of this prediction, its mean ± 1.96 standard deviations, for Δ and for ρ,
   and will say whether the test falls inside.
3. **Whether H9's test is expected to hold.** It is if the power is at least 0.5 when the true gain
   is the prediction minus the pilot's standard error. The power is the chance that the lower bound
   of rule 1 is above 0, for an estimate that spreads as the 60 datasets' do within their folds, and
   a standard error that is the root mean square of those that they announce. If it is lower, H9's
   protocol says so before the test is read. The criterion does not change either way.
4. **The first control stops everything if it fails**: if the gain in the world where the class says
   nothing, averaged over the three folds, is above 0.2 m² in absolute value, the chain creates a
   gain by itself, and H9 is not registered before the reason is found and the control run again.
   The three folds' gains are reported too: two opposite ones would cancel in the mean.
5. **No setting is chosen from these results.** The cost, α, the policy, the grid, the severity
   model and the 200 layouts of H9 (dispositions 1 to 200 of the simulator's test streams) are those
   declared here. A change would be an amendment, written in H9's protocol with its reason.
6. **A run that stops half-way** is started again from the beginning, with the same seeds, and the
   notes say so. Until its end it shows how many tasks are done, and no result. If the code must be
   corrected first, the correction is committed and pushed before the new run, and the notes give
   the error and the change; no setting, seed or rule of this plan changes with it. If the plan, the
   code or an input changes during a run, the run is void and is made again.
7. **An error found once the summary is written** does not remove it: that summary stays in the
   repository under another name, the correction is committed and pushed before the new run, which
   keeps every setting, seed and rule, and the notes give the error, the change and both results.
   The same holds for a check that rule 1 or rule 4 makes run again: the result that failed is
   reported beside the new one.

## Limits, said before the results

- Everything holds under the simulator's rule and its coils (closed at 20 images of defects, with
  NEU-DET's six classes in equal numbers), this price of a cut and P3's grade values. The gain a
  coil grows with the number of near-duplicate units on it, hardly with that of images. It is no
  fact about a plant.
- **The test is not new.** H5-G and H6 have scored its 360 images (the README lists every read), H6
  with the heads that H9 will use, and the amendments above were made after H6's results were known.
  They rest on the pool alone. H9 will be the third pre-registered hypothesis read on these images.
- **What the chain is given for free weighs more than the labels it studies**: the severity of
  several hundred defects, their true classes among them, and the annotated area of each defect. A
  result about "17 labels" is conditional on these. Item 10 measures it.
- The pseudo-tests are poor in two classes: 9 or 10 units of scratches where the test has 15, and 17
  or 18 of pitted_surface for 34. The synthetic datasets have the test's numbers of units and their
  sizes, but draw what these hold among the fold's: one image in five repeats another of its unit.
- The three folds share their seeds, and each fold's severity model and pseudo-pool hold the other
  folds' pseudo-tests. The pilot's standard error treats them as independent.
- The heads of the pilot were trained in pseudo-pools of 802 images, those of H6 in the whole pool,
  and H9's severity model is taught by 1,067 images instead of about 790.
- The truth of a synthetic dataset is the mean of its fold's 20 estimates, not a quantity known
  apart. z is centred by construction: the check sees an error whose size is wrong, not a bias.
- The error counts the interaction of the runs with the units twice, which makes it a little too
  large. The interval is conditional on the severity model.

## Results

(Written after the run, below this line; the text above does not change.)

The pilot ran once and without a stop, from 20:29 on 27 December 2026 to 00:09 on the 28th, from
commit `a65e327`, which `origin/feat/cutting-regret-pilot` held before the run: 402 tasks in 13,225
s, on three processes of one thread each, with the lock's libraries. The heads fitted again gave the
stored classes, image by image. The summary, `outputs_regret_pilot_neu_summary.json`, records the
plan's SHA-256 (`886a21be…`), the digests of the code, of the manifest and of the other inputs, the
same before the first task and after the last, and the environment.

The numbers follow the items of the plan. Values are in m² of grade A a coil unless said otherwise,
square brackets are 95% intervals, and an error after ± is a standard error. "The three folds" is
their mean, and three numbers in parentheses after a mean are the folds'. What was *looked at after
the run* is exploratory and in no rule. It takes other layouts than the pilot's unless said
otherwise, and one last champion a run, as items 8 to 11 do (but in item 6, whose look averages each
run over its five heads as that item does). Its code is
`experiments/neu/run_regret_pilot_after_neu.py`, and its numbers are in
`outputs_regret_pilot_after_neu_summary.json`.

**Both checks passed: H9 can be registered.** The announced error does not look too small (the SD of
z is 0.89 for Δ and 0.85 for ρ, so k = 1 for both), and a world where the class says nothing gives
no gain (−0.01).

**1. The error formula.**

| α |  | Datasets | SD of z | k | Intervals that hold the mean | SD of the estimates | Announced error | Its parts: runs / images / layouts | Mean by fold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Δ | 60 | 0.89 | 1.00 | 100% | 0.23 | 0.26 | 0.17 / 0.19 / 0.03 | 2.01, 1.71, 1.35 |
| 1 | ρ | 60 | 0.85 | 1.00 | 98% | 0.053 | 0.071 | 0.059 / 0.038 / 0.004 | 0.79, 0.81, 0.80 |
| 0.1 | Δ | 30 | 0.88 | 1.00 | 100% | 0.17 | 0.21 | 0.14 / 0.15 / 0.03 | 1.70, 1.32, 1.09 |
| 0.1 | ρ | 30 | 0.76 | 1.00 | 100% | 0.055 | 0.073 | 0.058 / 0.043 / 0.005 | 0.78, 0.82, 0.81 |
| 10 | Δ | 30 | 0.89 | 1.00 | 100% | 0.24 | 0.28 | 0.19 / 0.21 / 0.03 | 2.18, 1.82, 1.48 |
| 10 | ρ | 30 | 0.74 | 1.00 | 100% | 0.053 | 0.070 | 0.057 / 0.040 / 0.004 | 0.77, 0.82, 0.81 |

At α = 1, the announced variance is 1.3 times that of the datasets' estimates for Δ, and 1.8 times
for ρ. With 57 degrees of freedom, the 95% intervals of these ratios go from 0.9 to 1.8 and from 1.2
to 2.5: the formula announces too much for ρ, and for Δ it may be right. One dataset of the 60 is
far from its fold's mean for ρ, by 3.8 announced errors: its estimate, 0.93 for a mean of 0.80, has
the smallest announced error of all (0.035). ρ can hardly exceed 1, and this case says that its
interval may be too short near that end.

**2. The gain and ρ.**

|  | Fold 0 | Fold 1 | Fold 2 | The three folds |
|---|---|---|---|---|
| Δ, m² a coil | 2.25 [1.60, 2.89] | 1.84 [1.30, 2.38] | 1.50 [1.05, 1.96] | 1.86 [1.55, 2.18] |
| ρ | 0.80 [0.69, 0.90] | 0.82 [0.76, 0.89] | 0.81 [0.72, 0.90] | 0.81 [0.76, 0.86] |
| Δ, % of W(first) | 0.18 [0.13, 0.23] | 0.15 [0.10, 0.19] | 0.12 [0.08, 0.16] | 0.15 [0.12, 0.17] |
| Δ, no coil a band | 2.76 [2.04, 3.49] | 2.26 [1.66, 2.86] | 1.97 [1.48, 2.47] | 2.33 [1.98, 2.69] |
| Δ, every coil a band | −0.69 [−1.07, −0.30] | −0.55 [−0.96, −0.14] | −1.15 [−1.51, −0.80] | −0.80 [−1.02, −0.58] |
| Δ, severities drawn once | 2.74 [1.57, 3.91] | 2.44 [1.08, 3.80] | 1.79 [0.48, 3.10] | 2.32 [1.58, 3.06] |
| Error of Δ: runs / images / layouts | 0.18 / 0.25 / 0.04 | 0.13 / 0.22 / 0.04 | 0.13 / 0.17 / 0.03 | 0.09 / 0.12 / 0.02 |
| Error of ρ: runs / images / layouts | 0.015 / 0.047 / 0.005 | 0.012 / 0.029 / 0.004 | 0.033 / 0.028 / 0.004 | 0.013 / 0.021 / 0.003 |

A coil has 1,507 m² on average and is worth 1,262 m² of grade A with the first champions' plans. The
explorations gave a gain of 2.37 on fold 0 and of 1.87 on fold 1, on other layouts of the same
images: the pilot finds 2.25 and 1.84. On the severities drawn once the gain is 0.46 larger, 1.4
times the error that this draw adds.

The gain of a run, averaged over its five heads in the shares of H6's last champions, goes from 0.6
to 4.6 m² over the 60 runs (3 folds × 20 seeds). This average hides the runs that gain nothing.
Looked at after the run, on 40 layouts a fold, with one last champion a run as H9 will have: 56 runs
gain, 3 are at 0 (on each fold, the one that keeps its first champion) and one loses 0.4 m².

**On a coil with a scrap band, the better champion loses.** No plan knows of the band. Looked at
after the run, on 20 layouts a fold: the last champions' plans make half a cut less a coil (14.7
against 15.2) and leave 20 to 29 m² of strip more in the pieces that hold a defect, so a band spoils
more of the coil when it covers one of these: 40 to 41 m² of strip against 35 to 36, a loss of 21.1
to 21.2 m² of grade A against 17.5 to 18.3. The gain counts such coils for the 15% that they are.
The interval of this loss is rough: the part of its error that comes from the images (0.08, 0.13 and
0.08 by fold) is smaller than the noise of the coils that was taken off it (0.27, 0.26 and 0.30).
With this noise left in, it would be [−1.20, −0.40].

**3. The gain by labels.**

| Plans made with | W − W(6 labels), m² a coil | By fold |
|---|---|---|
| the class unknown | −4.18 | −3.95, −4.35, −4.26 |
| 17 labels | +1.75 | +2.15, +1.72, +1.37 |
| 28 labels | +2.10 | +2.47, +2.09, +1.74 |
| 39 labels | +2.20 | +2.62, +2.16, +1.81 |
| 50 labels | +2.24 | +2.68, +2.20, +1.84 |
| H6's mix of last champions | +1.86 | +2.25, +1.84, +1.50 |
| the true classes | +2.30 | +2.82, +2.23, +1.86 |
| the rule's own chances | +2.84 | +3.34, +2.92, +2.24 |

From one number of labels to the next: 1.75 [1.43, 2.06] from 6 to 17, 0.35 [0.21, 0.50] from 17 to
28, 0.10 [0.04, 0.16] from 28 to 39 and 0.04 [0.00, 0.08] from 39 to 50. With 17 labels the plans
gain 76% of what the true classes would bring, with 50 labels 97%.

The first champion had done most of the work: the plan made without knowing any class loses 6.49
[5.75, 7.22] to the plan made with the true classes. Six labels, one a class, take away 64% of that
loss, and the loop's labels another 29%.

**4. The costs and α.**

| Cost | α | Δ | ρ | No band | A band | Drawn once | Over a surer first | Steps: 6–17, 17–28, 28–39, 39–50 | True classes − first |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 | 1.86 [1.55, 2.18] | 0.81 ± 0.02 | 2.33 ± 0.17 | −0.80 ± 0.11 | 2.32 ± 0.35 | 1.22 ± 0.13 | 1.75, 0.35, 0.10, 0.04 | 2.30 |
| 5 | 1 | 1.11 [0.92, 1.29] | 0.81 ± 0.02 | 1.34 ± 0.10 | −0.22 ± 0.07 | 1.25 ± 0.18 | 0.75 ± 0.08 | 1.03, 0.21, 0.06, 0.03 | 1.37 |
| 20 | 1 | 3.34 [2.78, 3.90] | 0.81 ± 0.03 | 4.31 ± 0.29 | −2.19 ± 0.26 | 3.88 ± 0.61 | 2.18 ± 0.24 | 3.13, 0.62, 0.17, 0.07 | 4.11 |
| 40 | 1 | 5.32 [4.45, 6.18] | 0.82 ± 0.02 | 7.32 ± 0.46 | −6.06 ± 0.43 | 5.62 ± 1.01 | 3.52 ± 0.38 | 5.01, 0.96, 0.27, 0.10 | 6.50 |
| 10 | 0.1 | 1.55 [1.29, 1.82] | 0.82 ± 0.03 | 2.09 ± 0.14 | −1.50 ± 0.14 | 1.84 ± 0.32 | 1.05 ± 0.12 | 1.46, 0.27, 0.09, 0.03 | 1.90 |
| 10 | 10 | 1.99 [1.64, 2.34] | 0.81 ± 0.02 | 2.44 ± 0.18 | −0.56 ± 0.13 | 2.32 ± 0.36 | 1.29 ± 0.14 | 1.86, 0.39, 0.10, 0.05 | 2.47 |

"Drawn once" is the gain on the severities drawn once, "Over a surer first" that of item 5. As a
share of W(first), the gain is 0.08%, 0.29% and 0.56% at a cost of 5, 20 and 40, and 0.12% and 0.16%
at α = 0.1 and 10. The rest of items 2 and 3 at these settings (fold by fold, with the parts of the
errors and the worth of the references) is in the summary, under `studies`.

ρ does not move with the price of a cut nor with α: 0.81 or 0.82 everywhere. The gain grows with the
price, less than in proportion, and a little with α, on each fold.

**5. The confidence of the first champion.** The heads on 17 labels have a median temperature of
0.511, 0.732 and 0.618 on the three folds, and of 0.618 over the sixty, which H9 will take. Over
first champions put at their fold's temperature, the gain is 1.22 [0.95, 1.49]: about a third of the
gain comes from their lack of confidence, not from their errors.

**6. The other policies.** The design's plan gains 2.67 [0.29, 5.04]: 1.11, 1.93 and 4.97 by fold,
each with an interval that holds 0. Its cautious variant gains 0.66 [0.46, 0.85]. The declared
plan's gain is not the largest: it is the one with the smallest error for its size (8% of it,
against 43% and 14%). A fold is a little smaller than the test (194 units against 208): with the
design's plan, H9's criterion would have failed on each of the three; with the declared plan it
holds on each, and with the cautious variant too. What rule 3 expects of H9 is thus owed to
amendment 2, which set the design's plan aside. On the first 20 layouts of fold 0, where the
explorations' draft gave 3.3 and 1.0 for these two policies, the package gives 1.0 and 0.8 (looked
at after the run): the gap comes from the draft.

**7. The promises.** The area expected to be of a worse grade than its piece was promised, in m² a
coil:

| Cost | α | First | Last | True classes |
|---|---|---|---|---|
| 10 | 1 | 7.0 | 10.2 | 10.7 |
| 5 | 1 | 4.5 | 6.4 | 6.7 |
| 20 | 1 | 11.4 | 17.0 | 18.0 |
| 40 | 1 | 19.1 | 29.7 | 31.4 |
| 10 | 0.1 | 7.1 | 10.6 | 11.4 |
| 10 | 10 | 7.0 | 10.1 | 10.6 |

The better the classes, the more area falls short: 0.5% of the coil with the first champions, 0.7%
with the last. A surer head promises more. Looked at after the run, on 20 layouts a fold: of the
pieces that hold a defect, 91 m² a coil are promised grade B with the last champions against 43 with
the first, and 28 m² are promised as scrap against 46. Of the area of these pieces that is promised
better than scrap, 4.8% falls short with the last champions and 4.0% with the first, where a belief
of 90% allows 10%.

The scrap bands make half of the shortfall or more (looked at after the run): without them it would
be 3.1 and 5.1 m² on these 20 layouts a fold, and 4.4 and 7.5 at a cost of 20 with the heads on 6
and 17 labels. The 2.9 and 5.2 of the explorations came from an early draft, at that cost and for
these heads; the rest of the gap was not traced.

**8. The severity intervals.** The share of the fold's severities that they hold, out of the bands:

| Classes from | Severities drawn | Noise integrated | The criterion would fail | Drawn, by fold |
|---|---|---|---|---|
| the first champions | 86.1% | 86.1% | 44% | 86.9%, 86.5%, 84.9% |
| the last champions | 89.5% | 89.5% | 12% | 90.7%, 89.5%, 88.1% |
| the truth | 90.0% | 90.3% | 10% | 91.7%, 89.9%, 88.5% |

The failures are counted on 60 images of each class, as on the test. The shares are over the fold's
images, of which few are of pitted_surface and of scratches. Looked at after the run, with the noise
integrated: the intervals hold the severities of these two classes more often than the average
(93.6% and 92.1% against 89.5%, with the classes of the last champions). When each class weighs
the same, they hold 87.1% of the severities with the classes of the first champions, 90.2% with
those of the last and 90.8% with the true ones.

With the classes of the last champions, the design's criterion (87 to 93%) would fail by chance in
about one test in nine. With those of the first it would fail in 44% of the tests, and not by chance
alone: the share to expect is at the criterion's lower end. On fold 0 with the true classes, the
intervals hold 91.0% with the noise integrated, where the explorations' draft held 92.5%: the
criterion would fail there in 15% of the tests, not in four out of ten.

**9. The controls.**

- *The class says nothing*: a gain of −0.01 (0.00, −0.01 and −0.01 by fold), against 1.88 at the
  declared setting on the same coils.
- *Other orders of the bases*:

| 50 other orders | Smallest, quartiles, largest | Below the declared order's |
|---|---|---|
| Δ, the severity model taught again | 0.34, 0.81, 1.21, 1.45, 2.11 | 49 of 50 (declared: 2.02 (2.65, 1.74, 1.66)) |
| ρ, the severity model taught again | 0.41, 0.64, 0.76, 0.81, 0.90 | 40 of 50 (declared: 0.82) |
| Δ, the severity model left wrong | −10.56, −7.61, −4.77, −2.27, 1.04 | 50 of 50; 47 are under 0 |

**The declared order is among the most favourable ones.** One order of the 50 gives more (2.11),
three give the same to within 0.01, and the median gives 1.21 against 2.02. These are means over 5
layouts a fold, without an interval: the layouts alone move one by about 0.13. None gives a loss as
long as the severity model is taught again.

**When the severity model is left wrong, to know the class better does harm.** In 47 orders of the
50 the last champions' plans are worth less than the first's, and in the same 47 so are the plans
made with the true classes. Against the first champions, the medians over the 50 orders are −4.77 m²
a coil for the last champions and −6.06 for the true classes. (ρ is then defined in two orders only,
those where the true classes gain on each fold.)

**10. What the severity model is given.**

| Measured defects | Δ: mean of the 8 draws (smallest to largest) | ρ | Loss due to the class, first champions |
|---|---|---|---|
| 60 | 0.83 (0.62 to 1.00) | 0.82 | 1.02 |
| 120 | 1.43 (1.26 to 1.71) | 0.80 | 1.79 |
| 240 | 1.82 (1.72 to 1.93) | 0.82 | 2.24 |
| all of them, resampled | 1.74 (1.63 to 1.86) | 0.82 | 2.12 |
| all of them (declared) | 1.88 (by fold: 2.26, 1.81, 1.56) | 0.83 | 2.28 |

The loop's labels are worth less than half as much with 60 measured defects. With the area unknown
the gain is 1.76 (2.04, 1.70, 1.53), and 1.84 (2.22, 1.73, 1.59) when it is read with an error of
40%, against 1.88 on the same coils.

**What the chain is given can weigh more than the labels.** The numbers above compare heads that
share a severity model. They do not say what the chain itself loses when it is given less, which the
plan's limits expected of this item, and the pilot's summary does not hold it. Looked at after the
run, on 20 layouts a fold: the last champions' plans lose 5.3 m² a coil with 60 measured defects
instead of all, 2.8 with 120 and 0.7 with 240 (means of the pilot's 8 draws), 2.8 without the areas
and 1.2 when these are misread. The loop's labels bring 1.9 m² on these coils: to lack the areas, or
to have 120 measured defects only, costs more than they bring. (The explorations had 6.0 and 6.5 m²
without the areas on two folds, for the plans made with the true classes, at a cost of 20.)

**11. The shape of the plans.** With sheets of the whole width only, the gain is 2.40 (2.81, 2.38,
2.02) against 1.88. On the grid of 200 × 40, it is 1.75 (2.11, 1.62, 1.51) against 1.90 on the same
coils.

**What the rules give.**

- *Rule 1*: k = 1 for Δ and for ρ, at α = 1, at 0.1 and at 10.
- *Rule 2*: on the test, H9 is expected to find Δ = 1.69 (SD 0.32), with a 95% interval from 1.06 to
  2.32, and ρ = 0.80 (SD 0.06), from 0.68 to 0.92. Δ is less than the pilot's 1.86 because the
  test's units are larger than the folds': a coil holds fewer of them (11.9 against 13.9). The
  severity model's part is an SD of 0.12 for Δ and of 0.014 for ρ.
- *Rule 3*: the power is 1.00, and 1.00 again when the true gain is one standard error under the
  prediction. H9's test is expected to hold.
- *Rule 4*: the gain where the class says nothing is −0.01, under the bound of 0.2, in the mean and
  in each fold.
- *Rule 5*: no setting changes.

Read within the plan's limits: under this simulator and on this pool, what the loop's labels add to
the first champion is worth about 1.9 m² of grade A a coil, 0.15% of its value. That is four fifths
of what the first champion's plans lose to those made with the true classes, and about a third of it
comes from the first champion's lack of confidence, not from its errors. The size rests on an order
of the bases that favours it (the median order gives 60% of it), on the price of a cut, on how the
plan is made (amendment 2), and on what the chain is given: the area of each defect, and a
severity model taught by about 790 defects whose class and severity are known. The better champion
loses on a coil with a scrap band, and in most orders when the severity model is wrong. No plan was
made for an image of the test, and no prediction on it was read.

**The units are not places (added on 30 December 2026).** The search that made the near-duplicate
groups had missed 2,529 of 3,680 pairs. The pool's 589 units are 344 places, and at least 118 to 125
of the 278 images of each pseudo-test show steel that an image of its pseudo-pool shows. No reading
above changes: [neu-photographs.md](../neu-photographs.md) says what was found.

**Where the README's text is (added on 30 December 2026).** The README became a short page. The list
of the reads of the test images is in [results-neu.md](../results-neu.md#reads-of-the-test-images),
and what this pilot announced for the test is there too, [with
H9](../results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan).
