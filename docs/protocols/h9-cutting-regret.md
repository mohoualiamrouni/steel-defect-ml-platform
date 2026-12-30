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

Added on 28 December 2026, after the run of commit `48578b6`, which `origin/feat/cutting-regret-h9`
held before the run. Nothing above was edited: the summary records the SHA-256 of the text above
this heading (`cf39e38b…`), and a test compares it.

Values are in m² of grade A a coil unless said otherwise, square brackets are 95% intervals,
differences are taken before rounding, and the numbers in front of the items are those of *Secondary
readings*.

- **The run.** One run, from 04:12 to 04:35 on 28 December (1,330 s), on three processes of one
  thread each, with the lock's versions and without a stop. The stored predictions had the SHA-256
  that H6's summary records (`ddd0500e…`), the modules of the study those that the pilot's records,
  and no digest changed during the run. No result was printed before the summary was written.
- **The primary: H9 holds.** Δ̂ = 1.76 [1.23, 2.28], which is 0.14% [0.10%, 0.18%] of W(first): a
  coil is worth 1,277.44 with the first champions' plans and 1,279.19 with the last ones', over
  3,513 coils of 1,496 m² on average. The standard error is 0.25: 0.14 from the runs, 0.21 from the
  images and 0.03 from the layouts.
- **The size.** ρ̂ = 0.89 [0.80, 0.99]. Both estimates fall inside the pilot's intervals, 1.06 to
  2.32 m² and 68 to 92%: Δ̂ is 0.06 above the value that the pilot expected (1.69), and ρ̂ 0.09
  above (0.80). The pilot had seen that the interval of ρ may be too short near 1, where this one
  ends.
- **Run by run**, 19 runs gain, from 1.11 to 2.94; the one that never promoted a challenger is at 0.

| | The test | The pilot, on the pool (mean of its three folds) |
|---|---|---|
| Δ | 1.76 [1.23, 2.28] | 1.86 [1.55, 2.18] |
| ρ | 0.89 [0.80, 0.99] | 0.81 [0.76, 0.86] |
| Δ, % of W(first) | 0.14 [0.10, 0.18] | 0.15 [0.12, 0.17] |
| Δ, no coil a band | 2.15 [1.56, 2.74] | 2.33 [1.98, 2.69] |
| Δ, every coil a band | −0.49 [−0.82, −0.15] | −0.80 [−1.02, −0.58] |
| Δ, severities drawn once | 2.04 [0.86, 3.23] | 2.32 [1.58, 3.06] |
| Δ over a surer first champion | 1.13 [0.73, 1.54] | 1.22 [0.95, 1.49] |

- **1 and 2. The other costs and the other values of α.** The three costs are tested, since H9
  holds: the p-values are 3.1, 5.8 and 2.2 × 10⁻⁷ at 5, 20 and 40 m², 6.5 × 10⁻⁷ for each with
  Holm's adjustment, and a gain is shown at each cost. As on the pool, the gain grows with the
  price, less than in proportion, and a little with α, and ρ hardly moves. On these layouts a coil
  holds 3.6 of the six classes on average, 2.0 at α = 0.1 and 4.2 at α = 10 (counted after the run,
  from the manifest alone): the classes are "in equal numbers", as *What will be said* has it, in
  the test, with 60 images each, and not on a coil.

| Cost | α | Δ | ρ | % of W(first) | 4. No coil a band | 4. Every coil a band | 7. Severities drawn once | 6. Over a surer first champion |
|---|---|---|---|---|---|---|---|---|
| 10 | 1 | 1.76 [1.23, 2.28] | 0.89 [0.80, 0.99] | 0.14 | 2.15 [1.56, 2.74] | −0.49 [−0.82, −0.15] | 2.04 [0.86, 3.23] | 1.13 [0.73, 1.54] |
| 5 | 1 | 1.05 [0.77, 1.34] | 0.90 [0.81, 0.99] | 0.08 | 1.25 [0.94, 1.57] | −0.09 [−0.26, 0.09] | 1.13 [0.46, 1.79] | 0.70 [0.47, 0.93] |
| 20 | 1 | 3.17 [2.27, 4.07] | 0.90 [0.81, 0.99] | 0.27 | 4.03 [3.00, 5.06] | −1.71 [−2.62, −0.81] | 3.35 [1.22, 5.48] | 2.05 [1.35, 2.76] |
| 40 | 1 | 5.23 [3.84, 6.62] | 0.91 [0.83, 1.00] | 0.53 | 7.03 [5.39, 8.67] | −4.98 [−6.26, −3.69] | 5.88 [2.77, 8.99] | 3.40 [2.31, 4.49] |
| 10 | 0.1 | 1.37 [0.97, 1.77] | 0.90 [0.81, 0.99] | 0.11 | 1.84 [1.37, 2.32] | −1.33 [−1.74, −0.93] | 1.81 [0.90, 2.71] | 0.88 [0.58, 1.19] |
| 10 | 10 | 1.89 [1.35, 2.44] | 0.89 [0.80, 0.98] | 0.15 | 2.29 [1.67, 2.90] | −0.33 [−0.66, −0.003] | 1.95 [0.71, 3.19] | 1.21 [0.81, 1.61] |

- **3 and 10. By labels, and the references.** The table gives what the plans are worth more than
  those made with the first champion (6 labels). The heads on 17 to 50 labels are those of every
  run, whether the gate promoted them or not. At the declared setting the plans gain 1.65 [1.19,
  2.10] from 6 labels to 17, 0.26 [0.06, 0.46] from 17 to 28, 0.04 [−0.02, 0.09] from 28 to 39 and
  0.01 [−0.01, 0.03] from 39 to 50. With 17 labels they have 84% of what the true classes would
  bring, with 50 labels 99%. The plan made without knowing any class loses 5.19 [4.12, 6.26] to the
  plan made with the true classes: the first six labels, one a class, take away 62% of that loss,
  and the loop's labels another 34%.

| Cost | α | The class unknown | 17 labels | 28 labels | 39 labels | 50 labels | The last champion | The true classes | The rule's own chances |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 | −3.22 | 1.65 | 1.90 | 1.94 | 1.95 | 1.76 | 1.97 | 2.43 |
| 5 | 1 | −2.28 | 0.99 | 1.14 | 1.15 | 1.16 | 1.05 | 1.17 | 1.42 |
| 20 | 1 | −6.06 | 2.99 | 3.41 | 3.47 | 3.49 | 3.17 | 3.53 | 4.42 |
| 40 | 1 | −11.07 | 4.99 | 5.57 | 5.67 | 5.71 | 5.23 | 5.72 | 7.10 |
| 10 | 0.1 | −2.65 | 1.29 | 1.47 | 1.49 | 1.50 | 1.37 | 1.52 | 1.96 |
| 10 | 10 | −3.65 | 1.78 | 2.05 | 2.08 | 2.10 | 1.89 | 2.12 | 2.60 |

- **4. The scrap bands.** Had every coil a band, the gain would be −0.49 [−0.82, −0.15] at the
  declared setting, and its interval lies below 0 at four of the five other settings too; at 5 m² a
  cut it holds 0. The estimate has the other sign on such coils, as on the pool. This interval is
  rough at every setting: the noise of the coils that was taken off it is larger than the part that
  comes from the images (0.21 against 0.12 at the declared setting, 1.14 against 0.15 at 40 m² a
  cut). With this noise left in, it would hold 0 at the declared setting, [−1.05, 0.07], and at α =
  10, [−0.87, 0.21], as at 5 m² a cut, and lie below 0 at 20 and 40 m² and at α = 0.1.
- **5. The other policies.** The design's plan, on the likeliest severity, gains 1.68 [−1.07, 4.43]:
  an estimate near the declared plan's, with an error of 1.31 instead of 0.25. With it, H9's
  criterion would not have been met, as on each of the pilot's three folds: the reading is owed to
  the pilot's second amendment, which set that plan aside after explorations on the pool. The
  cautious variant gains 0.69 [0.41, 0.97].
- **6. The confidence of the first champion.** Over first champions at the temperature 0.62, the
  gain is 1.13 [0.73, 1.54]: about a third of Δ̂ comes from their lack of confidence, as on the
  pool.
- **7. The severities as they were drawn**, once for each image: 2.04 [0.86, 3.23]. The one draw
  adds to the error, 0.57 instead of 0.25.
- **8. The promises.** The area expected to fall short of the grade that its piece was promised, in
  m² a coil. As on the pool (7.0, 10.2 and 10.7 at the declared setting), the better the classes,
  the more area falls short.

| Cost | α | The first champion | The last champion | The true classes |
|---|---|---|---|---|
| 10 | 1 | 5.8 | 8.9 | 9.5 |
| 5 | 1 | 3.7 | 5.5 | 5.9 |
| 20 | 1 | 9.6 | 15.0 | 16.1 |
| 40 | 1 | 16.4 | 26.8 | 28.7 |
| 10 | 0.1 | 5.8 | 9.3 | 10.1 |
| 10 | 10 | 5.8 | 8.8 | 9.2 |

- **9. The severity intervals: the criterion is passed**, with the true classes (91.1% of the
  severities drawn) and with those that the last champions name (91.0%, the mean of the 20 runs'
  shares). With the noise integrated, which is not judged: 90.2% and 90.0%.
- **Looks at the stored predictions.** After the run, the review of these results read them once
  more and computed the reported numbers again with other code, the choice of the plans included:
  they came back at every setting. It also saw two things that the summary does not hold. With
  another choice among plans that are exactly equal for the policy, the design's plan gains 1.68
  [−1.07, 4.43] and the cautious variant 0.69 [0.41, 0.97], the same to the hundredth. And 19 of the
  72,000 placed defects lie on an edge of the optimiser's grid, where rounding puts them in the cell
  before: placed exactly, they make Δ̂ 1.7552 instead of 1.7555 and move no other gain of the
  declared setting by 0.01. To check how plans are valued, it valued those of three runs on 50 coils
  by simulation. No setting or rule was changed because of these looks.
- **The split puts images of one place on both sides (added on 30 December 2026).** The groups that
  it keeps whole are not the places of steel: the search that made them had missed 2,529 of 3,680
  pairs. At least 185 of the 360 images of the test show steel that an image of the pool shows, and
  the 208 units that the interval counts are 147 places: the interval is likely too narrow. The
  simulator lays a unit on one coil, so two images of one place can lie on two. No reading above
  changes, and none is tested again: [neu-photographs.md](../neu-photographs.md) says what was
  found.
- **One more read of H6's predictions (added on 30 December 2026).** [by-place.md](by-place.md) read
  them once more, to give H6's differences by place. It read the names that the heads gave, not
  their probabilities, laid no image on a coil and made no plan.
- **Where this is reported (added on 30 December 2026).** The README became a short page, which
  keeps the estimate and the interval, rounded, and the reading. The paragraph that this protocol
  asks of the README moved, with its words and its numbers, to
  [results-neu.md](../results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan), and so
  did the [list of the reads of these images](../results-neu.md#reads-of-the-test-images).
