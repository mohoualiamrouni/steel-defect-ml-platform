# The pilot of the loop's experiment, on the pool alone

Written, committed and pushed before the pilot runs. The text above "Results" is the plan: the
pilot's summary (`outputs_loop_pilot_neu_summary.json`) records its SHA-256, and a test checks
it. The code is `steeldefect_loop/pilot.py` and `run_loop_pilot_neu.py`.

## Why

The loop's experiment, H6, will compare TypiClust with uniform draws: the macro-F1 on the test
of the head trained on the labels each strategy acquired, at one label budget. The design
document fixed that budget at 50 labels, with 10 seeds. Two facts known when this plan was
written make that choice uncertain:

- on the same test images, the frozen DINOv2 ViT-S/14 head trained on 50 labels drawn at random
  reached a mean macro-F1 of 0.9699 (H5-G): at 50 labels little is left to gain;
- P1's curve (another embedding, a split by image) put TypiClust ahead of uniform draws at 20
  labels and not at 50.

The pilot measures, on the pool alone, the difference between the two strategies and its spread
at each budget of the loop's schedule, so that H6's budget is chosen on numbers that do not come
from the test. The budget is the owner's decision: the pilot gives a recommendation, by a rule
fixed below, and the protocol of H6 will record the pilot, the recommendation and the decision.
H6 will run 20 seeds per strategy, not the design document's 10: the rule ranks the budgets by
the power for 20.

## What it reads

- The 1,080 pool images of the simulator's manifest (180 per class), their classes and their
  near-duplicate groups: 589 independent units, 152 groups of several crops (643 images, the
  largest of 107) and 437 lone images.
- Their DINOv2 ViT-S/14 embeddings, from the cache that H5-G read; its SHA-256 is checked
  against the one H5-G's summary records (`414dae7b…`).
- NEU-DET's folder listing, to match the cache's rows to the manifest's ids, as H5-G did. The
  rows of the A/B subset and of the test are dropped right after. Beyond the checks of integrity
  (the images' fingerprint, the folder's classes against the manifest, the cache's SHA-256 and
  its loading), no image of them is labeled, scored or counted.
- The sizes of the test's 208 units, from the manifest's group column: a structure, without a
  label, a pixel or a score, used to scale the test's part of the uncertainty. The run stops
  unless the largest holds 13 images, the ceiling the folds are built for.

## The design

- **Folds, built like the test.** A unit larger than the test's largest, 13 images (H5-G's
  summary), never enters a pseudo-test: the 7 such groups (107, 43, 23, 23, 22, 14 and 14
  images; 246 in all, of which 111 of pitted_surface, 116 of scratches and 19 of inclusion)
  stay in every pseudo-pool. The 107-image group is the only one spanning two classes. The
  other units are dealt into 3 folds that no group crosses: largest first, ties in an order
  drawn from seed 2026, each to the fold with the fewest images of the group's class, then the
  fewest images; a fold counts each image under its own class. Each fold in turn is the
  pseudo-test (278 images, 194 units, 121.1 to 124.7 effective units, the largest of 10 or 11
  images; 60 images of crazing, of patches and of rolled-in_scale, 53 or 54 of inclusion, 23
  of pitted_surface and 21 or 22 of scratches); the other folds and the 7 groups are the
  pseudo-pool (802 images).
- **Three folds, not five.** With five, the pseudo-tests held 116 or 117 units and 12 to 14
  images of pitted_surface and of scratches; in the synthetic check described under Limits, the
  pilot's SE for 20 seeds was then 1.18 to 1.26 times the registered interval's, and with three
  folds 1.07 to 1.15. The cost is pseudo-pools of 802 images instead of 913 or 914. That check
  reads no NEU-DET outcome; the review of this plan ran a first version of it, which made this
  choice before the pilot ran.
- **Schedule, the loop's.** An initial set of one pseudo-pool image per class, drawn as the
  oracle draws it; then 8 cycles of 11 images: budgets 6, 17, 28, 39, 50, 61, 72, 83 and 94.
  After each cycle, the loop's head (`PerceptionHead`: standardised features, a multinomial
  logistic regression with C = 1, a temperature by cross-validation) is fitted on every label so
  far and predicts the pseudo-test. No gate decides here: the heads compared are the ones the
  loop trains at each cycle, its challengers.
- **Strategies.** TypiClust as the loop runs it (`selection.typiclust`, clustering again at
  every cycle) and uniform draws (`selection.uniform`), from the same initial set for a fold
  and a seed.
- **Seeds.** 1000 to 1019. The registered run will use other seeds (0 to 19).
- **Metric.** The macro-F1 over the six classes on the pseudo-test. Δ = TypiClust minus
  uniform draws, paired by fold and seed.
- **Environment.** The versions of `requirements-lock.txt`, on one thread: the run stops if
  numpy, scipy, scikit-learn, pandas or threadpoolctl differ from the lock, and unless this
  plan and the code are committed, unchanged and pushed. The digests of the plan, the code and
  the manifest are taken before the first fit and again before the summary is written.

## What it estimates

For each budget:

1. Δ̄, the mean of Δ over the folds and the seeds, and σ_s, the SD of Δ over the seeds within a
   fold, pooled over the folds.
2. The test's part of the uncertainty. Within each fold, the fold's units are drawn again
   with replacement, the seeds kept (1,000 draws, seed 2026), and each seed's Δ is recomputed:
   v, the mean variance of one seed's Δ, and c, the mean covariance of two seeds'. For the mean
   of S seeds that part is c + (v − c) / S. It is scaled to the test by the ratio of the
   effective numbers of units, (Σm)² / Σm² over the units' sizes m: the fold's over the test's
   (108.5 for its 208 units). The parts are averaged over the folds, as variances: σ_g(S)².
   Scaling by the count of units instead (the fold's over 208) is reported beside it.
3. The power of H6's test with S seeds, S = 10 and 20: the chance that the lower bound of the
   95% interval lies above 0, Φ(Δ̄ / SE − 1.96) with SE = √(σ_s² / S + σ_g(S)²); and the true
   difference that S seeds would detect with a power of 0.8, (1.96 + 0.84) SE. Also the power
   as S grows without limit, with SE² the folds' mean of c scaled to the test (0 when that mean
   is negative): the ceiling that the test's units set, whatever the seeds. Each fold's σ_s,
   v, c, units and effective units are reported too.

At the budgets 17, 28, 39 and 50:

4. The pilot's own uncertainty. A fold's mean Δ varies over seeds and units as
   σ_s,f² / 20 + c_f: σ_s,f² holds the seeds' part and the seed × unit interaction once, c_f
   the units' part. SE_p, the SE of Δ̄, is the square root of the folds' sum of those
   variances, over the number of folds. Reported for each of these budgets: SE_p, the power
   for 20 seeds at Δ̄ − SE_p, and whether it reaches 0.5.
5. The paired replicates. Within each fold, the seeds and then the units are drawn again with
   replacement, as the registered analysis draws them (`groups.two_way_bootstrap_by_group`),
   and each draw serves the four budgets (2,000 replicates; fold f's generator seeded
   2026 + f, so that the folds are drawn independently). Over the replicates of Δ̄, the mean
   over the folds: their SD, which counts the interaction three times and is therefore wider
   than SE_p; their correlation between budgets; and the share of replicates in which each
   budget has the highest power for 20 seeds, each budget's SE held at its estimate.
6. Descriptive, without a criterion or an action: each fold's 95% interval from those
   replicates (the registered analysis of the fold's 20 seeds and units) and the ratio of its
   half-width to 1.96 √(σ_s,f² / 20 + c_f + (v_f − c_f) / 20). It checks the approximation at
   the fold's own size, not its scaling to the test.

Also, without any role in the rule:

- for the gate's plan, between the heads of two successive cycles, the share of pseudo-test
  images on which exactly one is right, and their gain of accuracy (medians over the folds and
  seeds);
- of the labels each strategy acquires, the class balance (the total-variation distance from
  equal shares), the units covered, and the share of labels that share a group with another
  label (means over the folds and seeds).

## The rule of the recommendation

Among the budgets 17, 28, 39 and 50, the recommendation is the one with the highest estimated
power for 20 seeds, the smaller on a tie. The pilot reads the pool alone: the choice can change
H6's power, not its rate of false positives, so no budget is imposed when every power is low.
The recommendation comes with its power, its power at Δ̄ − SE_p, its share of the replicates
and its power as the seeds grow without limit.

The expectation is read at the budget H6 will run: the recommendation, or the candidate the
owner chooses instead. If that budget's power for 20 seeds at Δ̄ − SE_p is below 0.5, that is,
if Δ̄ − SE_p falls short of 1.96 times its SE for 20 seeds, as it does whenever its Δ̄ ≤ 0, the
protocol of H6 will say, before the test is read, that its test is not expected to hold. A
budget outside 17 to 50 has no SE_p: if the owner chooses one, the protocol will say that the
pilot gives no expectation for it. H6's criterion does not change, and its estimate and
interval are reported either way.

## Limits, said before the results

- The pseudo-pools hold 802 images against the pool's 1,080: the pilot measures TypiClust in a
  smaller pool than the registered run's.
- The pseudo-tests hold 194 units against the test's 208, but fewer images of pitted_surface
  (23, in 17 or 18 units) and of scratches (21 or 22, in 9 or 10 units) than the test (60 of
  each, in 34 and 15 units). Macro-F1 gives each class the weight 1/6 whatever its count: the
  F1 of those two classes rests on fewer images and units, so it is noisier, and their
  precision is more sensitive to the other classes' errors. σ_s is measured on these
  pseudo-tests and is inflated by them. Inclusion runs the other way: 53 or 54 images in 32 or
  33 units (14.9 to 20.5 effective units), against 60 in 22 units (9.3) in the test.
- The power is an approximation. It treats Δ̄ as normal. It adds the seeds' part and the
  test's part, while σ_s already holds the seed × unit interaction at the pseudo-test's size:
  the interaction is counted twice. It scales the test's part by the effective number of units
  over all the classes, whereas macro-F1's variance is a sum over the classes.
- The registered interval, a two-way bootstrap of seeds and units, counts the seed × unit
  interaction three times where the estimate's variance counts it once (Owen, 2007, "The
  pigeonhole bootstrap", to first order, as for a mean): it is wider than the estimate's SD.
- A synthetic check, made before this plan was frozen, measured these effects
  (`steeldefect_loop/pilot_check.py`; its numbers, `outputs_loop_pilot_check.json`). Its model
  draws both strategies' predictions on the pool's real units and on the test's 208 real units
  and classes: a latent threshold per image, with a difficulty shared by both strategies, a unit
  effect of TypiClust alone, a seed effect per strategy, and seed × unit and seed × image terms.
  Three settings: the interaction dominant, at two degrees of likeness within a unit (ρ = 0.6
  and 0.9), and the units' own effect dominant. Its truth is the registered procedure
  simulated on the test's design, with its bootstrap (400 replicates per dataset instead of the
  registered analysis's 2,000; the power from 200 datasets, within 0.01 to 0.03); its pilots go
  through `pilot.analyse` with three folds (60 per setting) and with five (40). With three
  folds, the settings in that order:
  - the pilot's SE for 20 seeds was 1.07 to 1.15 times the registered interval's, which was
    itself 1.03 to 1.15 times the estimate's SD; σ_s was 7 to 10% too large;
  - at the true Δ, the pilot's power for 20 seeds was 0.88, 0.83 and 0.21 where the registered
    procedure's was 0.985, 0.97 and 0.26: the approximation was conservative;
  - from one pilot to another, the estimated power for 20 seeds at Δ̄ varied with an SD of
    0.06 to 0.15;
  - over 400 pilots, Δ̄ lay 4 to 12% above the test design's Δ (the pseudo-tests' classes and
    units differ from the test's);
  - SE_p was 0.95 to 1.01 times the SD of Δ̄ over those 400 pilots, and the replicates' SD 1.04
    to 1.18 times;
  - the test was declared not expected to hold in 100% of the pilots of the setting where the
    registered procedure's power was 0.26, and in 0% and 2% of the pilots of the two others.

  These magnitudes come from the model, not from TypiClust's behaviour on NEU-DET.
- Δ̄ is noisy, and the budget with the highest estimated power tends to be one where the
  pilot overestimates Δ: the chosen budget's power tends to be lower than estimated. SE_p, the
  power at Δ̄ − SE_p and the shares of replicates are reported for that reason. The shares come
  from the replicates, wider than the pilot's noise: they understate how clearly a budget
  leads. Neither SE_p nor the replicates include the pseudo-pools' composition, which the
  folds fix, and both treat the three folds as independent, though they share the seeds 1000
  to 1019 and each pseudo-pool holds the other folds' pseudo-tests.
- Two outcomes prompted the pilot: H5-G's mean macro-F1 of 0.9699 at 50 labels, on H6's test
  images, and P1's curve, whose random splits by image (30% of NEU-DET's images as test, five
  seeds) held about 30% of H6's test images in each test set. They are the only outcomes from
  those images on which H6's design depends. The test's structure (its units' sizes and largest
  unit, and in the synthetic check its classes) also shaped the folds, the scaling and the
  choice of three folds. The protocol of H6 will say so.

## Results

(Written after the run, below this line; the text above does not change.)

The pilot ran on 23 December 2026 from commit `48ecf06`, which `origin/feat/loop-experiment`
held before the run, with the lock's libraries on one thread, in 670 s (584 s for the
schedules). Its summary, `outputs_loop_pilot_neu_summary.json`, records the plan's SHA-256
(`9ff837b4…`), the digests of the code and of the manifest's files, the same before the first
fit and before the summary was written, and the environment. The run read the pool's 1,080
images and the sizes of the test's 208 units (the largest of 13). The pseudo-tests' predictions
and the labeled sets are kept untracked (`steeldefect_loop/outputs/neu_pilot_predictions.npz`,
whose SHA-256 the summary records).

| Labels | Macro-F1, TypiClust | Uniform draws | Δ̄ | σ_s | Seeds ahead / behind | Power, 10 seeds | 20 seeds | Unlimited | SE_p | Power at Δ̄ − SE_p | First in |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.789 | 0.789 | 0 | 0 | 0 / 0 | — | — | — |  |  |  |
| 17 | 0.946 | 0.859 | +0.0870 | 0.082 | 51 / 9 | 0.85 | 0.98 | 1.00 | 0.0116 | 0.94 | 94% |
| 28 | 0.974 | 0.928 | +0.0465 | 0.050 | 55 / 5 | 0.67 | 0.88 | 1.00 | 0.0077 | 0.74 | 5% |
| 39 | 0.979 | 0.953 | +0.0262 | 0.028 | 51 / 9 | 0.52 | 0.72 | 0.98 | 0.0051 | 0.54 | 1% |
| 50 | 0.981 | 0.967 | +0.0146 | 0.019 | 48 / 12 | 0.32 | 0.46 | 0.82 | 0.0037 | 0.28 | 0.1% |
| 61 | 0.982 | 0.973 | +0.0090 | 0.019 | 42 / 17 | 0.17 | 0.27 | 0.72 |  |  |  |
| 72 | 0.984 | 0.977 | +0.0069 | 0.015 | 42 / 17 | 0.15 | 0.23 | 0.76 |  |  |  |
| 83 | 0.985 | 0.981 | +0.0039 | 0.013 | 39 / 17 | 0.08 | 0.11 | 0.26 |  |  |  |
| 94 | 0.986 | 0.983 | +0.0031 | 0.011 | 37 / 22 | 0.06 | 0.07 | 0.09 |  |  |  |

At 6 labels both strategies hold the same initial set, hence the same head. "Seeds ahead /
behind" counts the 60 runs (3 folds × 20 seeds) in which TypiClust's head scores above or below
uniform draws'.

**The recommendation: 17 labels.** Its power for 20 seeds is 0.98; at Δ̄ − SE_p, 0.94; it comes
first in 94% of the replicates; as the seeds grow without limit, 1.00. The true difference that
20 seeds would detect there with a power of 0.8 is 0.060. Its power at Δ̄ − SE_p reaches 0.5: if
H6 runs at 17 labels, its protocol will say that its test is expected to hold. At the other
candidates, the power at Δ̄ − SE_p is 0.74 at 28 labels and 0.54 at 39, which reach 0.5, and
0.28 at 50, the design document's budget, which does not: at 50 labels the protocol would say
that H6's test is not expected to hold.

At 17 labels, Δ is 0.112, 0.090 and 0.059 in the three folds, and σ_s 0.108, 0.060 and 0.070.
Each fold's interval from the replicates (the registered analysis of the fold) is [0.061;
0.164], [0.061; 0.141] and [0.026; 0.098]; at 50 labels, [−0.002; 0.027], [0.003; 0.033] and
[0.001; 0.039]. Over the 12 folds and candidate budgets, those intervals' half-widths are 0.99 to
1.15 times the approximation's at the fold's own size. The replicates' correlation between
budgets is 0.55 (17 and 28 labels), 0.37 (17 and 39), 0.25 (17 and 50), 0.63 (28 and 39), 0.43
(28 and 50) and 0.70 (39 and 50).

Descriptive, without a role in the rule:

- TypiClust's labels share a group with another label more often than uniform draws' (28%
  against 17% at 17 labels, 40% against 31% at 50) and cover fewer units (14.0 against 15.2 at
  17 labels, 34.6 against 38.8 at 50), as typicality favours the dense regions that overlapping
  crops form. The class balance is close: a total-variation distance from equal shares of 0.16
  against 0.17 at 17 labels, 0.14 against 0.12 at 50.
- For the gate's plan: from 6 to 17 labels, the heads of two successive cycles disagree on 14%
  of the pseudo-test images (medians: 14.4% for TypiClust, 13.7% for uniform draws), with a
  median gain of 11.5 points of accuracy for TypiClust and 4.3 for uniform draws; from 28 labels
  on, on at most 6.5%.

Read within the plan's limits: in this pool, TypiClust's lead over uniform draws is largest at
the loop's first cycle and shrinks as labels accumulate, and at the design document's 50 labels
the pilot does not expect H6's test to hold. These numbers come from the pool: H6's test images
have not been read. H6's budget is the owner's decision.

**The files moved (26/12/2026).** This plan was `steeldefect_loop/PILOT.md`. Its runner is now
`experiments/neu/run_loop_pilot_neu.py`, its summary
`results/neu/outputs_loop_pilot_neu_summary.json` and the synthetic check's record
`results/neu/checks/outputs_loop_pilot_check.json`. The plan above its results is unchanged, so its
SHA-256 is still the summary's; the paths it cites are the old ones (`docs/protocols/README.md`
maps them). In the runner only paths changed: `docs/provenance/moves.json` lists each edited line
and `tests/test_provenance.py` replays them. `pilot_check.py`, which no record hashes, now imports
`run_neu_p1p2` from `experiments/neu/` and writes by default to `results/neu/checks/`, where its
record is frozen: to check it, give `--out` another file.

**The units are not places (added on 30 December 2026).** The search that made the near-duplicate
groups had missed 2,529 of 3,680 pairs. The pool's 589 units are 344 places, and at least 118 to 125
of the 278 images of each pseudo-test show steel that an image of its pseudo-pool shows. No reading
above changes: [neu-photographs.md](../neu-photographs.md) says what was found.
