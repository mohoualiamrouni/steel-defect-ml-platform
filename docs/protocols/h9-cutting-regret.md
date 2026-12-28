# What the loop's labels are worth to a cutting plan: pre-registered protocol (H9)

Committed with its code (`steeldefect_decision/h9.py`, `steeldefect_decision/study.py`,
`experiments/neu/run_regret_neu.py`) and their tests, and pushed, before any cutting plan was made
from a head's prediction for an image of the test. The text above "Notes after the run" is the
protocol: the summary (`results/neu/outputs_regret_neu_summary.json`) records its SHA-256, and a
test checks it.

## Why

H6 showed that a few labels, chosen by TypiClust, make the loop's heads better at naming the
defects. A name is not the end: a coil is then cut around its defects. H9 asks what the labels are
worth to that decision, under the coil simulator: by how much, in m² of grade A a coil, do the plans
made with the loop's last champion beat those made with its first?

The integration design, which is not in this repository, set the question and the criterion: the
lower bound of the 95% interval of the gain, paired by coil and by layout, above 0. The pilot's plan
(`h9-pilot.md`) keeps these words and declares five amendments to what they are read on: a cut costs
10 m² of grade A instead of nothing, the plan maximises the expected value instead of trusting the
likeliest severity, the flatness class is left out, the simulator's draws are averaged out, and the
error is read from the coils already planned. They rest on the pool alone. They were made after H6's
results on the test were known, and before H9 reads it. None has been added since.

## Known when this was written

- **H6 read these images with these heads**, and its results are published: a mean macro-F1 of
  0.8142 for TypiClust's first champion and of 0.9700 for its last. That the last names the defects
  better is not in question.
- **The sign of H9 is close to a foregone conclusion.** The simulator makes a defect's severity
  depend on its class, the severity model learned that rule, and the plans use the class
  probabilities. On the pool the gain was above 0 in each of the three folds, in 60 of the 60
  synthetic datasets, and in 60 of the 60 runs. A choice made it more certain still: in the
  explorations at a cost of 20, the design's plan, on the likeliest severity, gave a gain above 0 in
  37 of 60 cases of a fold and a seed, and the plan of highest expected value in 60 of 60. The
  second was taken after both had been seen (the pilot's second amendment gives the reason), and the
  first is reported beside it (secondary reading 5). What is not known is the size on these images,
  and that is what H9 registers beside the sign.
- **The explorations on the pool** that chose the amendments, in no protocol: the pilot's plan lists
  them. From the test, the pilot took the number and the sizes of its units, class by class.
- **The pilot's results**, on the pool alone: a gain of 1.86 m² a coil (standard error 0.15; 2.25,
  1.84 and 1.50 fold by fold), 0.15% of what a coil is worth with the first champion's plans; 81% of
  the loss due to the class taken away; an SD of z of 0.89 for Δ and of 0.85 for ρ, where its first
  rule wants 1.5 at most; and a gain of −0.007 m² where the class says nothing (0.000, −0.011 and
  −0.010), where its fourth rule wants 0.2 at most.
- **The looks at the pilot after its run**, exploratory, in no protocol and on the pool alone (its
  Results mark each use of them). With one last champion a run, as here, 56 of the 60 runs gain, 3
  are at 0 because they never promoted a challenger, and one loses 0.4 m²: the 60 runs above are
  each an average over the five numbers of labels. The last champions' plans lose 2.8 m² a coil when
  120 measured defects teach the severity model instead of about 790, and 2.8 when no area is known,
  more than the 1.9 that the labels bring on the same coils. No setting and no rule of H9 was taken
  from these looks.
- **What the pilot expects of the test**: by its second rule, a gain of 1.69 m² a coil and 80% of
  the loss, with the intervals given in *Analysis*.
- No plan has been made from a head's prediction for an image of the test, and none of these
  predictions has been read for this work. The code has been tried on coils of these images with
  invented class probabilities: its tests do so on four units a class, and a review did on all of
  them. Such trials also plan with the true classes, with the class unknown and with the rule's own
  chances, which need no prediction. The review's trial, on 40 layouts, a grid of 20 × 5 and a
  severity model of one split, printed a first figure of two secondary readings: the severity
  intervals with the true classes (9) and the references (10). No setting and no rule was changed
  because of them.

## Hypothesis

**H9.** Under the coil simulator, where a cut costs 10 m² of grade A, the plans made with the loop's
last champion are worth more than those made with its first, on the 360 test images.

## Data

- **Images.** The 360 test images of NEU-DET, a public dataset, as the simulator's frozen manifest
  holds them (60 a class, 208 near-duplicate units: 43 of crazing, 22 of inclusion, 54 of patches,
  34 of pitted_surface, 40 of rolled-in_scale and 15 of scratches): their classes, their annotated
  areas, and the noise and the outlier that the simulator drew for each. No pixel is read.
- **Heads.** The class probabilities that H6's 20 TypiClust runs gave to these images, at 6, 17, 28,
  39 and 50 labels, as its run stored them (`steeldefect_loop/outputs/h6_test_predictions.npz`,
  untracked, SHA-256 `ddd0500e…` in H6's summary). No head is fitted or loaded. The first champion
  of a run is its head on 6 labels; its last is the one that H6's gate left at `@champion`: 17
  labels in 9 runs, 28 in 5, 39 in 3 and 50 in 2. One run never promoted a challenger: its last
  champion is its first, and its gain is 0.
- **The severity model**, the same for every head: taught by the 1,067 images of the pool that no
  scrap band covers on the manifest's layout α = 1, with their true classes, their annotated areas
  and the severities that the simulator drew.
- **Coils.** 200 layouts drawn by the simulator on its streams for the test, at α = 1 (dispositions
  1 to 200; 0 is the layout that the manifest stores): 3,513 coils, 17 or 18 a layout. A coil is
  closed once it holds 20 images, and the last one takes what is left: 20.5 images and about 12
  units a coil on average.

## Analysis

- **W(m)**, the worth of a coil: the value of the plan made from the beliefs of head *m*, less the
  price of its cuts, averaged over the simulator's noise and scrap bands, in m² of grade A. The plan
  is the one of highest expected worth under these beliefs, on the pilot's grid (100 × 20), with
  P3's grade values (1, 0.7, 0.4 and 0.05 for A, B, C and scrap), thresholds (0.2, 0.4 and 0.6) and
  smallest piece (5 m × 0.3 m).
- **The gain** Δ = W(last champion) − W(first champion), averaged over the 20 runs and over all the
  coils of the 200 layouts, each counting once.
- **Its interval.** Δ̂ ± t(0.975; 19) × k × SE, with the standard error of
  `steeldefect_decision/inference.py` (runs, images by near-duplicate unit, layouts) and k = 1.00,
  by the pilot's first rule.
- **Criterion.** H9 holds if the lower bound is above 0. An interval that holds 0: the gain is not
  shown. An upper bound below 0: the last champion's plans are worse. The unrounded values decide:
  this text rounds what it takes from the pilot, and `h9.py` holds these numbers as the pilot's
  summary gives them.
- **The size**, registered with it and reported whatever it is:
  - ρ = 1 − L(last) / L(first), the share of the loss due to the class that the labels take away,
    where L(m) = W(plan made with the true classes) − W(m), each L a mean over the runs and the
    coils, with its interval (k = 1.00);
  - whether Δ̂ and ρ̂ fall inside the pilot's 95% prediction intervals, 1.06 to 2.32 m² and 68 to
    92%, bounds included. The report says it beside the reading, which stands either way. If the
    pool foretold the test rightly, each would still fall outside up to one time in twenty: one
    outside is a sign that what was learned on the pool does not carry over, not a proof, and the
    report says on which side it lies;
  - Δ as a share of W(first), in the same sentence as Δ.
- **Expected to hold**: yes, by the pilot's third rule. The power is 1.00 if the true gain is the
  prediction, and 1.00 if it is the prediction less the pilot's standard error.

## Secondary readings

Reported whatever they are. None changes H9's reading. Only the costs (1) are tested, and only the
severity criterion (9) is reported as passed or failed. The others are described: each interval is a
95% one by itself, without an adjustment for their number, and the report never says from one of
them that a gain or a loss is shown.

1. **The other costs**, 5, 20 and 40 m² a cut. Each has a two-sided p-value from the Student
   statistic of its interval, k included, adjusted by Holm over the three. If H9 holds, an adjusted
   p-value of 0.05 or less shows a gain, or a loss if Δ̂ is below 0. Above 0.05 nothing is shown at
   that cost, even where its 95% interval, which is not adjusted, leaves out 0. If H9 does not hold,
   the summary still gives the p-values, and nothing is said to be shown.
2. **The other values of α**, 0.1 and 10, each with its own two k, for every reading (1.00 and 1.00
   at α = 0.1, 1.00 and 1.00 at α = 10). At α = 1, ρ takes its own k at every cost, and every other
   reading the k of Δ.
3. **By labels**: W at 6, 17, 28, 39 and 50 labels, and the gain from each to the next.
4. **The gain had no coil a band, and had every coil one**: the same coils, valued both ways (Δ is
   0.85 of the first plus 0.15 of the second). On the pool the second was −0.80 m² (standard error
   0.11). No plan can foresee where a band falls, and these do not allow for the chance of one.
5. **The other policies**, at the declared setting only: the design's plan on the likeliest
   severity, and its cautious variant on the upper end of the severity's interval, each with its own
   interval.
6. **The confidence of the first champion**: the gain over first champions at the temperature 0.62,
   the median of the pilot's sixty heads on 17 labels. It is 0 for the run that never promoted.
7. **The severities as they were drawn**, once for each image, instead of averaged over the rule.
8. **The promises**: the area expected to fall short of the grade that its piece was promised.
9. **The severity intervals.** The design's criterion, reported as passed or failed, with the true
   classes, then with those that the last champions name (the mean of the 20 runs' shares): the
   model's 90% intervals hold between 87% and 93% of the severities that the simulator drew for the
   360 images, out of any scrap band. The share with the noise integrated is given beside it and is
   not judged. On the pool, this criterion failed by chance in 10% of the draws with the true
   classes, and in 12% with the last champions' (the pilot's item 8).
10. **References**: the plan with the class unknown, with the true classes, and with the rule's own
    chances.

## The run

- One run of `experiments/neu/run_regret_neu.py`, with the versions of `requirements-lock.txt`. It
  stops unless this protocol, the code and the pilot's summary are tracked, no tracked file differs
  from the commit, a remote branch holds the commit, the manifest is the one that H6 read and the
  predictions are those that it wrote, by their SHA-256, and no summary of an earlier run exists. It
  prints no result before the summary is written.
- **The code of the study is the pilot's, byte for byte**: the run compares the SHA-256 of every
  module that makes a plan, values it or gives it an error with the one that the pilot's summary
  records, and stops if one differs. Only the choice of the inputs and of the readings is new
  (`steeldefect_decision/h9.py` and the runner).
- **A run that stops half-way** is started again from the beginning: it has written and shown
  nothing, and the layouts and the predictions are the same, so nothing is chosen. If the code must
  be corrected first, the correction is committed and pushed before the new run, and no setting or
  rule changes with it. If this protocol, the code or an input changes during a run, the run is
  void: it writes nothing, and is made again. The notes say in each case what happened and what was
  changed.
- **An error found once the summary is written**, that is, a place where the code does not do what
  this protocol or the pilot's plan says, does not remove it: that summary stays in the repository
  under another name, the correction is committed and pushed before the new run, which keeps every
  setting and rule, and the notes give the error, the change and both results. H9's reading is then
  the corrected run's, and the report gives the first beside it. Any other change made after the
  results is exploratory, and marked as such.
- **If a correction, before or after the results, touches a module that the pilot ran**, the pilot
  is corrected and run again first, by its own sixth and seventh rules, since k, the expected
  intervals and the temperature come from it, and the runner refuses a study that is not the
  pilot's. H9 takes the new values by the same rules, and the notes give them beside those written
  above.

## Reporting

The results go to `results/neu/outputs_regret_neu_summary.json` and to the README, whatever they
are. One paragraph of the README gives the reading in the words of *Analysis*, Δ̂ with its interval
and its share of W(first), ρ̂ with its interval, whether each falls inside its expected interval,
and what the next section lists. If the interval of Δ holds 0, it does not conclude that the two
champions' plans are worth the same. A secondary gain whose interval lies wholly on the other side
of 0 from Δ̂ is given in the same paragraph: this is a rule of reporting, not a conclusion. The
README adds this read to its list of the reads of these images. The notes list any look at the
stored predictions beyond the readings above.

## What will be said, whatever the reading

- That this is a simulator: its rule links severity to class by hand, and the price of a cut, the
  grade values and the smallest piece are assumptions. No plant is described.
- That the sign was close to a foregone conclusion, and why (*Known when this was written*).
- **What the plans are given for free**: a severity model taught by 1,067 measured defects with
  their true classes, and the annotated area of every defect, each being found, at its true place on
  the coil. The claim is never that a few labels are enough for cutting: on the pool, to have 120
  measured defects only, or no area, cost the plans more than the labels brought them.
- **What the size rests on**: the order of the six base severities, set by hand (with these
  severities dealt to the classes in 50 other orders, the pool's gain went from 0.3 to 2.1 m²,
  around a median of 1.2, against 2.0 in the declared order); a severity model that is right (with
  the declared rule's model left in place under these orders, the gain was below 0 in 47 of the 50);
  the confidence of the first champion, whose temperature cannot be fitted on 6 labels (reading 6 is
  given beside Δ̂); and coils closed at 20 images, about 12 near-duplicate units, with the six
  classes in equal numbers.
- That H9 compares two heads of the same runs, the second taught by more labels. It does not say
  that the labels TypiClust chose are worth more to the plans than as many drawn at random: H6's
  uniform runs are stored with the others and are not used here.
- That H9 is the third pre-registered hypothesis read on these images as a test, after H5-G and H6,
  and the second on H6's heads.
- The gain had every coil a band, with its interval, whatever its sign.

## Limits

- The interval is conditional on the severity model. The pilot measured what another campaign of
  measurements would change (a standard deviation of 0.12 m²); it is in the prediction interval, not
  in H9's.
- The 20 runs draw their labels from one pool and pass one gate, on one slice of 188 images. Another
  gate would leave other last champions, and the interval covers neither another pool nor another
  slice.
- The layouts place the same 360 images again and again: more layouts would not bring other defects.

## Notes after the run

(Added after the run, below this line; the text above does not change.)
