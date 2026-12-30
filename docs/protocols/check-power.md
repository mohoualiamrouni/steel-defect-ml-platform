# The drift check when a class of defect appears: a measure, declared before its run

Written, committed and pushed before the run. The text above "Results" is the plan: the summary
(`results/neu/outputs_check_power_neu_summary.json`) records its SHA-256, and a test compares the
two as soon as the summary exists. The code is `steeldefect_loop/appearance.py` and
`experiments/neu/run_check_power_neu.py`. There is no hypothesis and no criterion: this plan fixes
what is computed and reported, so that nothing is chosen once the numbers are known.

## Why

H7's protocol measured the drift test on whole coils when every image of a campaign is changed: its
contrast, a blur, a noise. A line has another kind of change, a defect that it did not make. Two
numbers are missing. How often does the platform's drift check alarm when a class of defect appears
with a new campaign? And would the inspection loop's next batch of labels have held an image of this
class anyway, without the check?

## What is known when this is written

All of it was found on the pool on 27 December 2026, before NEU-DET's photographs were found again:
a unit was then a near-duplicate group of the simulator's manifest, and the pool has 589 of them
where it has 344 places of steel, this plan's units. The draws were others than those of this plan,
with 199 permutations (99 in the second line of the table) instead of 1,999. Nothing has been
measured with the places.

**The check**, by the share that the new class makes of the new campaign's images. The first line
comes from drafts and the second from a draft that built the coils by a shortcut; the others come
from this plan's code with the groups for units, run by its reviews with other seeds.

| Coils a side | The new class | Cases that alarm |
|---|---|---|
| 22 | spread: 0, 6, 11, 21 and 30% | 5, 6, 7, 29 and 58%, on 180 to 300 cases each |
| 100 | spread: 10% | 52% |
| 20 | none | 14 of 360, then 658 of 12,600 |
| 20 | spread: 18 and 25% | 388 of 1,200 and 433 of 720 |
| 20 | in a run: 18 and 25% | 103 of 1,200 and 52 of 360 |
| 50 | spread: 13% | 97 of 240 |
| a pool placed once, cut in two | none | 138 of 2,760 |

The classes differ much. At 25%, 110, 61, 100, 22, 103 and 37 cases of 120 alarm for crazing,
inclusion, patches, pitted_surface, rolled-in_scale and scratches. The check also alarms when the
class that grows is one that the reference has: 253 of 1,200 at 18% and 147 of 360 at 25%. Other
ways to build the coils changed little. At 18%, coils that are more alike gave 442 of 1,200 (α = 10)
and 409 (α = 100), and the images of the class placed one by one 442, against 388. At 25%, coils at
α = 10 gave 240 of 360, against 226, and a third and a fifth of the units 214 and 218, against 207;
without the class, these two gave 14 and 16 of 360. At 13% with 50 coils a side, a fifth of the
units gave 93 of 240, against 97.

H7 had measured a change in the mixture of classes that the reference already had, on images drawn
apart, not on whole coils: 0.095 to 0.125 of the streams alarmed when a tenth of the cohort was
drawn from one class, 0.34 to 0.46 at a fifth and 0.765 to 0.90 at three tenths.

**The next eleven labels**, once 16 are held, on 60 cases a share, with a K-means written for these
drafts in place of scikit-learn's: the cases whose batch holds an image of the new class and, in
brackets, the mean number of its images in a batch. In these drafts TypiClust was told of the 16
labels in both columns.

| Share | TypiClust, all the images | TypiClust, the new campaign's | Uniform draws, all the images |
|---|---|---|---|
| 20% | 60 (2.6) | 60 (4.3) | 39 (1.2) |
| 10% | 60 (1.6) | 60 (2.6) | 25 (0.6) |
| 5% | 50 (0.9) | 59 (1.4) | 16 (0.3) |

With a nearest-neighbour rule in place of the loop's head, the batch that TypiClust picked among the
new campaign's images gained 0.001, 0.008 and 0.029 of macro-F1 over the loop's at 20, 10 and 5%,
and the best of three such ways 0.006, 0.014 and 0.040. Multiplied by the chance of an alarm, that
is about 0.002 at most.

More images of the new class do not make a better batch. On the CI's synthetic vectors, with one
label for each known class and scratches as the class that appears, TypiClust told of these labels
takes more scratches from the new campaign than when it is not, and the next head is right on 23% of
the A/B slice against 45% (means over 60 seeds; 46% when it picks among all the images). The loop
therefore does not tell it, and neither does this measure.

The campaigns of every case declared below were built on the places, without a p-value or a label:
none fails, and none misses its share of the new class by more than 0.12 point.

## What it reads

- The 1,080 pool images of the simulator's manifest: their classes, the place of steel that each one
  shows (`steeldefect_perception/manifest/neu_det.csv`,
  [../neu-photographs.md](../neu-photographs.md)), and their DINOv2 ViT-S/14 embeddings (the loop's
  cache, SHA-256 `414dae7b…`), of which the rows of the A/B subset and of the test are dropped at
  once. No head, no severity, no plan of a coil.
- A unit is a place, with all the pool's images that show it. Two places hold images of two classes:
  `inclusion_259` (1 of inclusion and 2 of scratches, counted under scratches) and `inclusion_272`
  (2 of inclusion and 2 of scratches, counted under inclusion). Such a place counts under its most
  frequent class, the first by name when two are equal, and its images of the other class are on no
  coil here, so that the images of a new class are all of it. 1,077 images remain: 179 of inclusion,
  178 of scratches and 180 of each other class. They show 73 places of crazing, 45 of inclusion, 90
  of patches, 21 of pitted_surface, 99 of rolled-in_scale and 16 of scratches.
- For the checks of integrity only, as H6's pilot does: the names of the files in NEU-DET's folder,
  the fingerprint of its 1,800 images and the whole manifest.

## The cases

In a case, one of the six classes is new, and the check compares two campaigns.

- **The known coils.** The coils of both campaigns are filled by the simulator's rule at α = 1, with
  the five other classes: a mixture of the classes is drawn for each coil, which takes whole places
  until it holds at least 20 images (30 on average, 78 at most).
- **The new class.** Units of it, drawn at random, are added to the coils of the second campaign
  until they make up a share s of its images; a unit that would go past s is left out. But for these
  images, the two campaigns follow one law; their known coils are different draws.
  - *Spread*: each unit goes on a coil drawn among all those of the campaign.
  - *In a run*: each goes on a coil drawn among a quarter of them, as when one cause marks the coils
    of a few hours.
- **The check** is the platform's: its draw of at most 5 rows a coil, its statistic over six
  bandwidths, 1,999 permutations of whole coils, an alarm at p ≤ 0.05 (`DEFAULTS` of
  `01_drift_check.py`). A test compares it with the job, on the same rows.

The two placements do not differ by the grouping alone. The check reads at most five rows of a coil,
whatever it holds, and the marked coils of a run are fuller: 83 images on average at s = 30%,
against 30 for the others. At s = 5, 10, 20 and 30%, the class makes about 5, 9, 18 and 27% of the
rows read when it is spread, and 4, 7, 12 and 15% in a run.

## What is measured

**1. The alarms.** The share of the cases where the check alarms, for s = 0, 5, 10, 20 and 30%, for
20, 50 and 100 coils a side, spread and in a run: 300 cases a cell, 50 for each new class. The pool,
placed once, fills only 39 to 45 coils, so each coil is drawn apart from the others: a unit may be
on several coils, never twice on one. The units of the new class are drawn with replacement. The
known coils of a case are the same at every share, and the units of the new class come in the same
order.

**2. The next labels**, near the loop's own regime: its strategy, its first labels and its batches
of 11 labels. The simulator lays out the pool's images of the five known classes, each placed once.
Its 31 to 39 coils are split at random in two halves; when their number is odd, the second has one
more. The loop holds one label of each known class of the first campaign, as before its first cycle,
or 11 more, picked there by TypiClust. The second campaign arrives, and the next 11 are picked in
four ways: by TypiClust or by uniform draws, among all the images that have arrived or among the new
campaign's alone.

- TypiClust among all the images, told of those already labeled, is the loop's cycle when no check
  informs it.
- TypiClust among the new campaign's, told of no label, is what the loop does after an alarm
  ([../inspection-loop.md](../inspection-loop.md#two-production-campaigns)).
- The uniform draws tell what TypiClust brings, and what looking in the new campaign brings by
  itself.

The shares are s = 5, 10 and 20%, because the pool has too few images of a class for 30%, with 300
cases each. A unit serves once here, and the order of the units is drawn again until those that fit
hold exactly the images wanted. Three classes have a place that many images show: 50 of inclusion,
59 of pitted_surface and 43 of scratches. At 20%, it is in 30, 34 and 34 of the 50 cases, on one
coil, with 45, 51 and 37% of the class's images on average.

Each of the four batches is picked in every case, whether the check alarms or not. The notes give
the share of the batches that hold an image of the new class, and the mean number of its images over
the 300 batches, those without one included.

**3. What an alarm could bring.** The check is run on the campaigns of 2, spread and in a run; both
hold the same images, so the batches are the same. The notes give its share of alarms and then,
among the 300 cases:

- the share of those where the loop's cycle misses the class and the check alarms;
- the share of those where, besides, TypiClust finds the class among the new campaign's images.
  There an alarm could bring the first label of the class at least one batch sooner. Where the
  loop's batch already holds the class, it can only bring more labels of it; where both batches miss
  it, none.

Beside each, the notes give what a check that sees nothing would give: 5% of the cases where the
loop's cycle misses the class, and 5% of those where, besides, TypiClust finds it among the new
campaign's images.

**How it is reported.** Each share comes with its Clopper-Pearson interval, which covers at least
95% over the draws: at most ± 6 points on 300 cases. The intervals are not adjusted for their
number, the cells of a size share their coils, and no difference between two cells is tested. They
say nothing of other images: six classes are no sample of the defects of a line. The counts by class
are given without an interval. The summary keeps every p-value and every count of a batch, case by
case, and the notes give every cell. Elsewhere, a share is quoted with the smallest and the largest
of its six counts by class, and the alarms at 10 and 20% are quoted together, for the three sizes
and the two placements.

## The control

At s = 0 the two campaigns follow one law, and the test is exact: ties apart, it alarms with
probability 0.05. If a size gives fewer than 5 or more than 28 alarms on 300 (probability 0.0013 for
a right check, 0.004 for one of the three sizes), the whole run is void, its second part included.
Its summary stays under another name, and the reason is looked for. If it is an error, rule 2
applies. If none is found, the notes say so, the numbers are given as those of a void run, and no
other run is made. This control sees gross errors only: a check whose true level is 0.08 passes the
three sizes with probability 0.58. The second part has no control of its own.

## Rules

1. No setting is chosen from these results. The parameters of the check stay the platform's.
2. Every draw comes from the seed 2026, stream 13 (`SEED` and `STREAM` of `appearance.py`). A run
   that stops half-way is started again from the beginning. If the plan or the code changes during a
   run, the run is void and is made again. An error found once the summary is written does not
   remove it: it stays under another name, the correction is committed and pushed before the new
   run, and the notes give the error, the change and both results. In all these cases the new run
   keeps every setting, seed and rule of this plan. The inputs are read once, at the start, and
   checked against their recorded digests.

## Limits, said before the results

- **Nothing but the new class changes here, and the coils are independent draws.** On a line neither
  holds: the shares of the known classes, the grades and the season change too, and neighbouring
  coils look alike. The check alarms for all of this. Its false alarms are not 5% there, and an
  alarm does not say that a class is new.
- The smallest share is 5% of the images, on 10 coils of 20 on average when it is spread. A class
  that begins on a coil or two is not measured. One campaign is checked once; a class that stays
  would be checked again with each campaign.
- The six classes are easy to tell apart in this embedding: a head on 50 labels picked by TypiClust
  has a macro-F1 of 0.98 on the pool's pseudo-tests. A real new defect may look like the known ones,
  and be harder to see, for the check and for TypiClust alike.
- A class is that of an image: 86 of the 1,080 images also hold a box of another class (3 of
  crazing, 19 of patches, 29 of pitted_surface and 35 of scratches). The reference may already hold
  some defects of the class called new.
- In the first part the units serve several times. Of those of a campaign, 24, 46 and 68% are on
  several of its coils with 20, 50 and 100 coils a side, and 40, 66 and 84% are in the other
  campaign too: 344 places stand for all the defects of a line.
- The coils are the simulator's: twenty images or a few more, and mixtures that vary much from one
  to the next.
- A batch that holds an image of the class does not show that the head then names it well, and one
  that holds more of them is not a better batch. Nor does this measure say what an alarm is worth.

## Results

(Written after the run, below this line; the text above does not change.)
