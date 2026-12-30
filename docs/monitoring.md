# Monitoring: the drift test, two novelty scores, and the platform's check

`steeldefect_monitoring` watches the perception in its embedding space. It has two parts: a drift
test between a reference window of coils and a current one, and a study of novelty scores for a
defect class the head never saw. The protocol was committed and pushed with its code and tests
before any of its drift statistics or novelty scores was computed on NEU-DET's images
(`docs/protocols/h7-monitoring.md`). A design review before it had computed some on the embeddings
of the pool and of the A/B slice ([the simulator's split](inspection-loop.md#the-coil-simulator)),
and the protocol lists what it found. The runner is `experiments/neu/run_monitoring_neu.py`, and the
summary is in `results/neu/outputs_monitoring_neu_summary.json`. The test's 360 images were not
used: the runs read the pool's 1,080 images and the A/B slice's 360.

## The drift test and its false alarms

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

## The drift test's power

The power under a contrast, a blur, a noise and a shift of the class mixture comes from the run of
the pre-registered protocol ([D2 and D4](protocols/h7-monitoring.md), published without a criterion;
summary in `results/neu/outputs_monitoring_neu_summary.json`), on the served model's embeddings of
NEU-DET's images, no test image among them. A unit is a near-duplicate group or a lone image, by the
simulator's search; the 777 units are 409 places ([neu-photographs.md](neu-photographs.md)). A
stream is one draw of a reference and of a current window of whole simulated coils (20 and 10
coils), or of two cohorts of units (200 and 100 units, one image of each). Each of these powers,
those of the class-mixture shifts included, is over 200 streams, with a Monte Carlo standard error
of at most 0.036.

Power, the share of streams that alarm when every current image is changed:

| Change | Whole coils permuted, layout 1 (class mixing 1, the loop's) | Exchangeable cohorts (200 and 100 units) |
|---|---|---|
| Contrast 0.8 / 0.7 / 0.6 / 0.5 | 0.095 / 0.22 / 0.645 / 0.985 | 0.23 / 0.665 / 1.0 / 1.0 |
| Gaussian blur 0.5 / 1 / 1.5 px | 0.28 / 0.815 / 0.99 | 0.85 / 1.0 / 1.0 |
| Gaussian noise 2 / 4 / 6 grey levels | 0.05 / 0.155 / 0.44 | 0.11 / 0.79 / 1.0 |

The calibrated test on whole coils alarmed at most as often as the test on exchangeable cohorts,
in each of the 15 cells measured (five amplitudes of each change; the table shows ten of them).
The two designs differ in more than the permutation: a pair of windows holds 30 coils of about
737 images on average, near-duplicates included, while an exchangeable pair holds 300 images of
distinct units. The test on whole coils exchanges only 30 coils. On exchangeable cohorts, a
shift of the class mixture was also measured, for four classes (patches, crazing,
rolled-in_scale, inclusion). Part of the current cohort was drawn from units of the class, on
top of the class's usual share among the others. A tenth of the cohort drawn this way was
detected in 0.095 to 0.125 of streams, a fifth in 0.34 to 0.46, three tenths in 0.765 to 0.90,
and two fifths or more in at least 0.995. On whole coils such a shift was only tried in drafts. With
20 coils a side, images of a class that the reference has were added to the new campaign: the check
below alarmed in 253 of 1,200 cases when they made 18% of its images, and in 147 of 360 at 25%
([what was known before the measure](protocols/check-power.md#what-is-known-when-this-is-written)).
A class that appears was measured, below.

## The platform's drift check

**The platform's drift check** runs this test on two campaigns of the OBT (the One Big Table,
`steeldefect.obt_segmentations`; `steeldefect_monitoring/databricks/01_drift_check.py`; the `drift_monitor` task, run on demand
by the bundle's `steeldefect_drift_check` job). It keeps the coils of each campaign that are
complete: every row of the coil is in the campaign and has a vector of the check's embedding
model. It counts the coils it excludes. It draws at most 200 coils per campaign and at most 5
rows per coil, by one rule for both campaigns, and permutes whole coils, 1,999 times. It
refuses too few coils: the smallest exact p-value must be at most alpha / 20, and the most
extreme data must alarm with probability 0.99. That takes about six coils on each side. With
as many coils on each side, a split ties with its complement, so 3 coils against 3 can never
reach p <= 0.05. The margin covers the monitor's tie tolerance, which is absolute. It also
refuses a campaign checked before: a pair already checked, in either order, current coils
(drawn or not) of a recorded check, or the same coils compared the other way round under other
names. It records the check in `steeldefect.drift_checks`, with the number of coils it drew,
the SHA-256 of what it compared and its context. Every coil goes to
`steeldefect.drift_check_coils` and the rows compared to `steeldefect.drift_check_rows`. A test runs its draws and its test on 300 synthetic pairs of
campaigns of 30 coils, with strong coil effects and no drift, at most 10 coils of 3 rows per
campaign and 99 permutations. They alarmed on 4.0% of the pairs, and permuting the same rows
one by one alarmed on 99.7%.

**When a class appears.** The platform's check was run on pairs of campaigns laid on simulated
coils, with 1,077 of the 1,080 images of NEU-DET that the simulator keeps for its pool, in DINOv2's
embedding: the second campaign holds a class that the first does not have ([the plan and every
cell](protocols/check-power.md)). Here a unit is a place of steel. The class makes a tenth or a
fifth of the second campaign's images. Its own lie on coils drawn among all those of the campaign
(*spread*), or among a quarter of them (*in a run*), as when one cause marks the coils of a few
hours. Each cell gives the share of 300 cases in which the check alarmed and, in brackets, the
smallest and the largest of its six counts by class, of 50 each: 33% (2 to 34) is 100 cases of 300,
from 2 of 50 for inclusion to 34 for crazing.

| Coils a side | Spread, a tenth of the images | Spread, a fifth | In a run, a tenth | In a run, a fifth |
|---|---|---|---|---|
| 20 | 9% (2 to 11) | 32% (5 to 34) | 6% (0 to 8) | 12% (2 to 11) |
| 50 | 17% (3 to 16) | 64% (8 to 50) | 9% (1 to 8) | 27% (5 to 20) |
| 100 | 33% (2 to 34) | 80% (18 to 50) | 13% (1 to 17) | 61% (9 to 50) |

It misses most of the cases where the class makes a tenth of the images. When nothing changed, it
alarmed in 6, 6 and 3% of the cases with 20, 50 and 100 coils a side (17, 18 and 9 of 300; by the
class that neither campaign holds, 0 to 9, 1 to 7 and 0 to 3 of 50). Only
the class changes in these campaigns, and their coils are independent draws. On a line neither
holds: there, an alarm does not say that a class is new. And these six classes are easy to tell
apart in this embedding: a real new defect may be harder for the check to see. The shares are those
of this embedding alone.

## What an alarm says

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
the new one ([inspection-loop.md](inspection-loop.md#two-production-campaigns)): on
NEU-DET's pool, where a new class made at least a twentieth of the new campaign's images, such an
alarm would seldom have brought the first label of the class sooner. TypiClust's own picks mostly
held an image of it already and, where they did not, the check seldom alarmed. What an alarm is
worth to the next head was not measured. The monitor is not wired into the API, and the served model
still has no novelty detection.

## H7: two novelty scores

**Novelty (H7) is not shown.** Six folds each held one defect class out of the head's training.
On the A/B slice, the distance to the nearest training embedding (kNN with k = 1, the k that H7's own
pilot chose on the pool) was compared with the maximum softmax probability (MSP) as a score of novelty.
The mean gain in AUROC of kNN over MSP is -0.0241, with a 95% interval by unit from -0.0569 to
+0.0108 (0.9388 for kNN against 0.9629 for MSP, on average over the folds): neither score is shown to
be better. The design document's criterion for novelty, a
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
