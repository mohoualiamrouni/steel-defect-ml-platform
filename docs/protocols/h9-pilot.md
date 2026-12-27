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
