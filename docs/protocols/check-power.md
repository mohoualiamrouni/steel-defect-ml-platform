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

Run on 30 December 2026, at commit `c8923da`, in 38 minutes with 3 processes. Every number below is
in `results/neu/outputs_check_power_neu_summary.json`, with every case, or follows from it. The
digests that it records are those of the files at that commit; since then, one sentence of the job's
docstring was brought up to date, and no code that ran changed. One test changed: it computes these
results again from the cases, and now lets the bounds of the intervals differ by 1e-12, for their
last digits follow SciPy's version.

**The control is met.** Of 300 cases where nothing changes, 17, 18 and 9 alarm with 20, 50 and 100
coils a side; between 5 and 28 were allowed.

**The alarms.** When the new class makes a tenth of the second campaign's images, the check alarms
in 9, 17 and 33% of the cases with 20, 50 and 100 coils a side if the class is spread over the
coils, and in 6, 9 and 13% if it lies in a run of them. When it makes a fifth, the check alarms in
32, 64 and 80%, and in 12, 27 and 61%. The classes differ: with 100 coils a side and a fifth of the
images, spread, all 50 cases of crazing, patches and rolled-in_scale alarm, and 18 of
pitted_surface.

**The next labels.** Without any alarm, with one label held for each known class, the loop's batch
(TypiClust among all the images) holds an image of the new class in 263, 300 and 299 of 300 cases at
5, 10 and 20% of the images; with eleven labels more, in 249, 299 and 300. Uniform draws among the
same images hold one in 93, 157 and 210, then in 78, 131 and 218.

**What an alarm could bring** is the first label of the class at least one batch sooner: the loop's
batch misses the class, the check alarms, and TypiClust finds the class among the new campaign's
images. At 5% of the images, with one label held for each known class, that is 1 case of 300 when
the class is spread and 3 when it lies in a run; with eleven labels more, 2 and 2. A check that sees
nothing would give 1.45 cases with one label held for each known class and 2.15 with eleven more,
whether the class is spread or not. At 10 and 20% there is no such case. Had the check alarmed every
time, there would be 29 and 43 at 5%, and one at most at 10 and 20%.

**What an alarm could cost.** The plan says that where the loop's batch already holds the class, an
alarm can only bring more labels of it. The run says otherwise, because the batch picked in the new
campaign takes the place of the loop's. At 5% of the images, the loop's batch holds the class and
the other does not in 5 cases of 300, with one label held for each known class as with eleven more:
there, an alarm would put the first label off. The check alarms in 2 of these 5 when the class is
spread, and in 1 when it lies in a run. At 10 and 20% there is no such case. With eleven labels
more, the batch picked in the new campaign also holds fewer images of the class on average: 1.24
against 1.50 at 10%, and 2.18 against 2.86 at 20%. The plan did not ask for these counts of cases:
they were made after the run, from its cases.

In the tables, each share of 300 cases comes with its 95% interval in square brackets, in per cent,
and with the smallest and the largest of its six counts by class in round ones, of 50 each.

### 1. The alarms

| coils a side | the new class | 0% | 5% | 10% | 20% | 30% |
|---|---|---|---|---|---|---|
| 20 | spread | 6% [3, 9] (0–9) | 9% [6, 12] (1–9) | 9% [6, 13] (2–11) | 32% [27, 38] (5–34) | 63% [58, 69] (11–47) |
| 20 | in a run |  | 6% [4, 10] (2–4) | 6% [4, 9] (0–8) | 12% [9, 16] (2–11) | 12% [8, 16] (2–11) |
| 50 | spread | 6% [4, 9] (1–7) | 6% [4, 9] (2–5) | 17% [13, 21] (3–16) | 64% [58, 69] (8–50) | 89% [85, 93] (34–50) |
| 50 | in a run |  | 9% [6, 13] (3–7) | 9% [6, 13] (1–8) | 27% [22, 32] (5–20) | 45% [39, 51] (5–37) |
| 100 | spread | 3% [1, 6] (0–3) | 6% [3, 9] (1–6) | 33% [28, 39] (2–34) | 80% [75, 84] (18–50) | 99.7% [98, 100] (49–50) |
| 100 | in a run |  | 4% [2, 7] (0–5) | 13% [9, 17] (1–17) | 61% [55, 67] (9–50) | 82% [77, 86] (19–50) |

The counts by class, of 50. At 0%, the class named is the one that neither campaign holds.

| coils a side | the new class | share | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|---|---|
| 20 | none | 0% | 2 | 3 | 9 | 0 | 1 | 2 |
| 20 | spread | 5% | 3 | 6 | 9 | 4 | 3 | 1 |
| 20 | spread | 10% | 6 | 2 | 11 | 2 | 5 | 2 |
| 20 | spread | 20% | 34 | 7 | 25 | 7 | 18 | 5 |
| 20 | spread | 30% | 47 | 27 | 47 | 13 | 45 | 11 |
| 20 | in a run | 5% | 4 | 4 | 4 | 2 | 3 | 2 |
| 20 | in a run | 10% | 4 | 2 | 8 | 0 | 3 | 1 |
| 20 | in a run | 20% | 7 | 7 | 11 | 5 | 4 | 2 |
| 20 | in a run | 30% | 9 | 6 | 11 | 3 | 2 | 4 |
| 50 | none | 0% | 2 | 5 | 2 | 1 | 1 | 7 |
| 50 | spread | 5% | 2 | 3 | 5 | 3 | 2 | 3 |
| 50 | spread | 10% | 9 | 8 | 16 | 4 | 10 | 3 |
| 50 | spread | 20% | 50 | 26 | 49 | 8 | 48 | 11 |
| 50 | spread | 30% | 50 | 44 | 50 | 34 | 50 | 40 |
| 50 | in a run | 5% | 4 | 5 | 3 | 3 | 7 | 5 |
| 50 | in a run | 10% | 5 | 7 | 4 | 1 | 8 | 2 |
| 50 | in a run | 20% | 20 | 12 | 16 | 5 | 16 | 11 |
| 50 | in a run | 30% | 37 | 13 | 28 | 5 | 37 | 15 |
| 100 | none | 0% | 2 | 0 | 2 | 3 | 2 | 0 |
| 100 | spread | 5% | 6 | 2 | 2 | 1 | 5 | 1 |
| 100 | spread | 10% | 34 | 2 | 23 | 3 | 33 | 5 |
| 100 | spread | 20% | 50 | 47 | 50 | 18 | 50 | 25 |
| 100 | spread | 30% | 50 | 50 | 50 | 49 | 50 | 50 |
| 100 | in a run | 5% | 2 | 0 | 5 | 1 | 2 | 3 |
| 100 | in a run | 10% | 17 | 1 | 4 | 4 | 12 | 1 |
| 100 | in a run | 20% | 50 | 20 | 43 | 9 | 45 | 16 |
| 100 | in a run | 30% | 50 | 41 | 50 | 19 | 50 | 36 |

### 2. The next labels

The cases whose batch of eleven holds an image of the new class, then the mean number of its images
in a batch. TypiClust among the new campaign's images is told of no label, so that its batches are
the same whatever is held.

**One label held for each known class**:

| share | TypiClust, all the images | uniform draws, all the images | TypiClust, the new campaign's | uniform draws, the new campaign's |
|---|---|---|---|---|
| 5% | 88% [83, 91] (30–50), 0.88 | 31% [26, 37] (14–17), 0.35 | 96% [93, 98] (44–50), 0.96 | 49% [44, 55] (23–26), 0.61 |
| 10% | 100% [99, 100] (50), 1.15 | 52% [47, 58] (20–35), 0.71 | 100% [99, 100] (50), 1.24 | 67% [61, 72] (28–36), 0.98 |
| 20% | 99.7% [98, 100] (49–50), 1.98 | 70% [64, 75] (29–39), 1.24 | 100% [99, 100] (50), 2.18 | 92% [89, 95] (43–47), 2.24 |

The counts by class, of 50:

| share | batch | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|---|
| 5% | TypiClust, all the images | 50 | 30 | 49 | 37 | 49 | 48 |
| 5% | uniform draws, all the images | 14 | 15 | 15 | 16 | 17 | 16 |
| 5% | TypiClust, the new campaign's | 50 | 44 | 50 | 44 | 50 | 49 |
| 5% | uniform draws, the new campaign's | 23 | 23 | 26 | 26 | 26 | 24 |
| 10% | TypiClust, all the images | 50 | 50 | 50 | 50 | 50 | 50 |
| 10% | uniform draws, all the images | 26 | 27 | 21 | 20 | 35 | 28 |
| 10% | TypiClust, the new campaign's | 50 | 50 | 50 | 50 | 50 | 50 |
| 10% | uniform draws, the new campaign's | 36 | 30 | 34 | 28 | 36 | 36 |
| 20% | TypiClust, all the images | 50 | 49 | 50 | 50 | 50 | 50 |
| 20% | uniform draws, all the images | 39 | 33 | 35 | 35 | 29 | 39 |
| 20% | TypiClust, the new campaign's | 50 | 50 | 50 | 50 | 50 | 50 |
| 20% | uniform draws, the new campaign's | 46 | 47 | 47 | 47 | 47 | 43 |

**Eleven labels more**:

| share | TypiClust, all the images | uniform draws, all the images | TypiClust, the new campaign's | uniform draws, the new campaign's |
|---|---|---|---|---|
| 5% | 83% [78, 87] (32–48), 0.86 | 26% [21, 31] (8–16), 0.29 | 96% [93, 98] (44–50), 0.96 | 45% [39, 51] (17–28), 0.57 |
| 10% | 99.7% [98, 100] (49–50), 1.50 | 44% [38, 49] (14–28), 0.56 | 100% [99, 100] (50), 1.24 | 68% [63, 74] (31–39), 1.02 |
| 20% | 100% [99, 100] (50), 2.86 | 73% [67, 78] (33–39), 1.19 | 100% [99, 100] (50), 2.18 | 93% [89, 96] (43–49), 2.22 |

The counts by class, of 50:

| share | batch | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|---|
| 5% | TypiClust, all the images | 47 | 37 | 45 | 40 | 48 | 32 |
| 5% | uniform draws, all the images | 16 | 11 | 12 | 15 | 16 | 8 |
| 5% | TypiClust, the new campaign's | 50 | 44 | 50 | 44 | 50 | 49 |
| 5% | uniform draws, the new campaign's | 25 | 22 | 17 | 21 | 22 | 28 |
| 10% | TypiClust, all the images | 50 | 50 | 50 | 49 | 50 | 50 |
| 10% | uniform draws, all the images | 27 | 20 | 17 | 25 | 14 | 28 |
| 10% | TypiClust, the new campaign's | 50 | 50 | 50 | 50 | 50 | 50 |
| 10% | uniform draws, the new campaign's | 33 | 32 | 31 | 39 | 37 | 33 |
| 20% | TypiClust, all the images | 50 | 50 | 50 | 50 | 50 | 50 |
| 20% | uniform draws, all the images | 33 | 35 | 39 | 38 | 38 | 35 |
| 20% | TypiClust, the new campaign's | 50 | 50 | 50 | 50 | 50 | 50 |
| 20% | uniform draws, the new campaign's | 49 | 43 | 44 | 49 | 46 | 48 |

### 3. What an alarm could bring

The check's alarms on the campaigns of these cases:

| the new class | 5% | 10% | 20% |
|---|---|---|---|
| spread | 5% [3, 9] (2–4) | 7% [4, 10] (1–5) | 21% [17, 26] (5–18) |
| in a run | 4% [2, 7] (0–5) | 5% [3, 8] (0–5) | 7% [4, 10] (2–6) |

The counts by class, of 50:

| the new class | share | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|---|
| spread | 5% | 2 | 2 | 2 | 3 | 3 | 4 |
| spread | 10% | 4 | 1 | 3 | 5 | 2 | 5 |
| spread | 20% | 18 | 5 | 12 | 5 | 17 | 7 |
| in a run | 5% | 0 | 2 | 5 | 2 | 2 | 1 |
| in a run | 10% | 0 | 1 | 5 | 3 | 2 | 4 |
| in a run | 20% | 3 | 4 | 6 | 2 | 2 | 3 |

Then, of the 300 cases of a line: the *misses*, where the loop's batch does not hold the class, and
the *misses found*, those among them where TypiClust finds it among the new campaign's images. After
each: in how many of them the check alarms, and 5% of them, which is what a check that sees nothing
would give.

| labels held | share | the new class | misses | the check alarms | 5% of them | misses found | the check alarms | 5% of them |
|---|---|---|---|---|---|---|---|---|
| one label held for each known class | 5% | spread | 37 | 1: 0.3% [0.0, 1.8] (0–1) | 1.85 | 29 | 1: 0.3% [0.0, 1.8] (0–1) | 1.45 |
| one label held for each known class | 5% | in a run | 37 | 3: 1.0% [0.2, 2.9] (0–1) | 1.85 | 29 | 3: 1.0% [0.2, 2.9] (0–1) | 1.45 |
| one label held for each known class | 10% | spread | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 |
| one label held for each known class | 10% | in a run | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 |
| one label held for each known class | 20% | spread | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 |
| one label held for each known class | 20% | in a run | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 |
| eleven labels more | 5% | spread | 51 | 2: 0.7% [0.1, 2.4] (0–2) | 2.55 | 43 | 2: 0.7% [0.1, 2.4] (0–2) | 2.15 |
| eleven labels more | 5% | in a run | 51 | 2: 0.7% [0.1, 2.4] (0–1) | 2.55 | 43 | 2: 0.7% [0.1, 2.4] (0–1) | 2.15 |
| eleven labels more | 10% | spread | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 |
| eleven labels more | 10% | in a run | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 | 1 | 0: 0.0% [0.0, 1.2] (0) | 0.05 |
| eleven labels more | 20% | spread | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 |
| eleven labels more | 20% | in a run | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 | 0 | 0: 0.0% [0.0, 1.2] (0) | 0 |

The counts by class, of 50, at 5%:

| labels held | cases | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|---|
| one label held for each known class | misses | 0 | 20 | 1 | 13 | 1 | 2 |
| one label held for each known class | misses found | 0 | 16 | 1 | 10 | 1 | 1 |
| one label held for each known class | misses found, the check alarms, spread | 0 | 0 | 1 | 0 | 0 | 0 |
| one label held for each known class | misses found, the check alarms, in a run | 0 | 1 | 1 | 1 | 0 | 0 |
| eleven labels more | misses | 3 | 13 | 5 | 10 | 2 | 18 |
| eleven labels more | misses found | 3 | 10 | 5 | 6 | 2 | 17 |
| eleven labels more | misses found, the check alarms, spread | 0 | 0 | 0 | 0 | 0 | 2 |
| eleven labels more | misses found, the check alarms, in a run | 0 | 0 | 1 | 0 | 0 | 1 |

At 10 and 20% there are two misses in all, both found and both without an alarm: one of inclusion at
20% with one label held for each known class, and one of pitted_surface at 10% with eleven more.
