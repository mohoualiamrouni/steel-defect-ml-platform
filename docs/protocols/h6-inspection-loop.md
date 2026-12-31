# The inspection loop's experiment on NEU-DET: pre-registered protocol (H6)

Committed with its code (`steeldefect_loop/h6.py`, `run_loop_h6_neu.py`,
`steeldefect_loop/gate_neu.yaml`) and their tests, and pushed, before any loop ran on NEU-DET's
embeddings with the registered seeds and before any head of the loop predicted a test image.
The text above "Notes after the run" is the protocol: the summary
(`outputs_loop_h6_neu_summary.json`) records its SHA-256, and a test checks it. A change made
after a result is marked exploratory in the report, and the pre-registered analysis is reported
as well.

## Why

The design document fixed the inspection loop's experiment: TypiClust against uniform draws in
the DINOv2 space, with the lower bound of the 95% interval of the difference in macro-F1 above
0, at 50 labels, on 10 seeds. Its pilot, on the pool alone (`steeldefect_loop/PILOT.md`,
planned and pushed before it ran), put TypiClust's lead at +0.087 at 17 labels and +0.015 at
50, and recommended 17 labels by the rule it had fixed beforehand. On 23 December 2026 the
owner chose 17 labels. H6 runs 20 seeds per strategy, the number the pilot's rule ranked by.
It also runs the loop's machinery on NEU-DET for the first time: the oracle, the training
node, the registry, the A/B gate and the promotions.

## Known when this was written

- H5, on a split by image (72 of its 360 test images are H6's), and H5-G, on H6's test images:
  at 50 labels drawn at random, the frozen DINOv2 head reached a mean macro-F1 of 0.9699 on the
  split by group (H5-G), against 0.9534 for EfficientNet-B0; their protocols and summaries.
- P1's budget curve (EfficientNet-B0, a split by image, five seeds), whose test sets held about
  30% of H6's test images each.
- The pilot's results on the pool, its synthetic check (`outputs_loop_pilot_check.json`), and
  the owner's decision.
- The loop's runs in the CI, on synthetic vectors, and their gate's decisions.
- This protocol's synthetic check (`outputs_loop_h6_check.json`, under *Checked before the
  run*).

No loop had run on NEU-DET's embeddings with the seeds 0 to 19, and no head of the loop had
predicted a test image.

## Hypothesis

**H6.** With the inspection loop's machinery, in the frozen DINOv2 ViT-S/14 space and with the
loop's head, the heads trained on the labels TypiClust acquires give a higher test macro-F1 than
the heads trained on uniform draws, at 17 labels: one image per class drawn by the oracle, then
one cycle of 11 picks.

## Data

- **Split.** The simulator's frozen manifest (`steeldefect_simulator/manifest/`): its files are
  checked against its record when it is read, and their SHA-256 are taken from the disk before
  the first run, before the test is read and before the summary is written. 1,080 pool images
  (180 per class); 360 images in the A/B subset, of which 188 are scored by the gate, one per
  near-duplicate group, each on a coil of its own; 360 test images (60 per class) in 208
  independent units, 62 near-duplicate groups of 2 to 13 images and 146 lone images. No group
  crosses two subsets. The loop works on the manifest's coil layout α = 1.
- **Embeddings.** The DINOv2 ViT-S/14 embeddings of the 1,800 images that H5 and H5-G read, from
  their cache, never computed again: its SHA-256 (`414dae7b…`) is checked, and its rows are
  matched to the manifest by file, as H5-G matched them. The runs' stores hold them as float32,
  under the backbone's model URI.
- **The test's order.** The 360 test images in the order in which `run_neu_p1p2.list_data` reads
  them (class folders, then file names, sorted as strings), as H5-G took them, their units
  numbered by their first image in that order: H6's bootstrap draws the same indices as H5-G's.

## The runs

- **Strategies and seeds.** TypiClust as the loop runs it (`selection.typiclust`, the pool
  clustered again at every cycle; Hacohen, Dekel and Weinshall, 2022) and uniform draws
  (`selection.uniform`, nested from one cycle to the next), each with the seeds 0 to 19. For a
  seed, both strategies start from the same initial set: one pool image per class, drawn by the
  oracle from the seed's stream.
- **The schedule.** 4 cycles of 11 images after the initial set: a run's heads hold 6, 17, 28,
  39 and 50 labels, the pilot's candidate budgets among them. At each cycle the champion scores
  the pool and the A/B subset; the strategy picks 11 unlabeled pool images; the oracle labels
  them; the training node fits a challenger on every label acquired so far
  (`PerceptionHead`: standardised features, a multinomial logistic regression with C = 1, a
  temperature by cross-validation over folds of images, seeded by the run's seed), registers it
  and writes its manifest; champion and challenger score the gate's 188 images; the A/B
  decision job decides and, on promote_B, moves `@champion`.
- **The gate.** `steeldefect_loop/gate_neu.yaml`, declared here: one-sided α of 0.05; a planned
  size of 91 of the 188 images, for a gain of 0.10 at a discordance of 0.15, from the pilot's
  first cycle; a per-class margin of 0.25. With the shipped margin of 0.05, a class without
  discordant images passes only from 87 images, more than any class of the slice holds (17 to
  54): a promotion would need the challenger to win 2 to 4 images of every class and lose none.
  A run's 4 decisions are taken on the same 188 images, so the gate's level holds for each
  decision, not for a run. Its decisions are reported and decide nothing: the picks and the
  challengers never read the champion, so the gate's choices do not change what H6 compares.
- **Isolation.** Each run has a store (SQLite and Parquet) and an MLflow registry of its own,
  under `steeldefect_loop/outputs/h6/`, where its heads are registered as
  `steeldefect_perception`. The loop scores the pool and the A/B subset; the test images' rows
  hold their embeddings and no prediction.
- **Environment.** One run of `run_loop_h6_neu.py`, with the versions of `requirements-lock.txt`
  (numpy, scipy, scikit-learn, pandas, threadpoolctl and mlflow are checked), on one thread. It
  stops unless this protocol, the code and the files committed with them are tracked, no tracked
  file differs from the commit, a remote branch holds the commit, the DINOv2 cache is H5-G's,
  nothing of an earlier run exists, and 1 GB of disk is free. When the 40 runs have finished,
  their records are checked (each run whole, with its strategy, seed, cycles and labels) and
  saved (`steeldefect_loop/outputs/h6_runs.json`, untracked, its SHA-256 in the summary), and
  the digests and the checkout are checked again, before the test is read.
- **Failures.** If the run stops before the test's predictions are saved, nothing has been
  computed from the test: the cause is recorded as an amendment under *Notes after the run*,
  committed and pushed, and the 40 runs start again in empty folders, with the same seeds,
  budgets and analysis. If it stops after (the analysis, the summary), the test is not read
  again: the registered analysis is computed from the saved predictions and the runs' records,
  checked against the digests the run wrote (`run_loop_h6_neu.py --analyse-only`), and the
  notes record the cause and any change made to the code after the read. If the digests
  differ when the summary is written, the summary marks the run void, and the notes say why.

## The test's read

Once, after the 40 runs have finished, in the same process: each run's five registered heads
(cycles 0 to 4) are loaded from its registry and predict the 360 test images from the float32
vectors the runs stored. The predictions and probabilities are saved before any number is
computed from them (`steeldefect_loop/outputs/h6_test_predictions.npz`, untracked, its SHA-256
in the summary); every analysis below reads them back from that file, and the test images are
not scored again.

## Primary analysis

- **Metric.** Macro-F1 over the 6 classes on the 360 test images.
- **Estimate.** Δ̄, the mean over the 20 seeds of macro-F1(TypiClust's challenger at 17 labels)
  − macro-F1(uniform draws' challenger at 17 labels), the seeds paired.
- **Interval.** `groups.two_way_bootstrap_by_group`, as in H5-G: B = 2,000 and one generator,
  `numpy.random.default_rng(2026)`; each replicate draws the 20 seed indices, then 208 unit
  indices over all classes together; the bounds are the (B + 1)p-th of the replicates for
  p = 0.025 and 0.975. The interval covers the seeds and the test's units; the pool is fixed.
- **Criterion.** H6 holds if the lower bound of the 95% interval is above 0, on the unrounded
  value. The registered draws decide (`default_rng(2026)`, 2,000 replicates), whatever other
  generators or more replicates would give; the summary reports the bounds' range under the
  generators 2027 to 2036, which decides nothing.
- **Readings**, one of which the summary carries: a lower bound above 0, H6 holds; an interval
  holding 0, the gain is not shown on the test's 208 units, and the README gives the estimate
  and the interval without concluding that the strategies are equal; an upper bound below 0,
  uniform draws do better.
- **Expectation, by the pilot's rule.** At 17 labels the pilot's power for 20 seeds is 0.98 at
  its Δ̄ (+0.087) and 0.94 at Δ̄ minus its own SE (0.0116): by the rule of `PILOT.md`, H6's test
  is expected to hold. In the pilot's synthetic check the approximation was conservative (a
  power of 0.88, 0.83 and 0.21 where the registered procedure's was 0.985, 0.97 and 0.26), but
  Δ̄ lay 4 to 12% above the test design's Δ, and the budget the rule picks tends to be one whose
  Δ the pilot overestimates. The pilot measured TypiClust with its own code, in pseudo-pools of
  802 images, on pseudo-tests with fewer images of pitted_surface and scratches than the test
  holds. The expectation decides nothing.

## Secondary analyses

They are reported and do not decide H6. Every bootstrap has B = 2,000 and its own generator,
`numpy.random.default_rng(2026)`.

1. **The other budgets.** Δ̄ and its interval at 28, 39 and 50 labels (the pilot's other
   candidates; 50 is the design document's budget), with the one-sided p-value of the
   replicates, (1 + the replicates at or below 0) / (B + 1), and Holm's adjustment over the
   three. They are tested only after H6: if H6 holds, a budget is said to hold if its adjusted
   p-value is below 0.025, which keeps the chance of any false claim, H6's included, at 0.025;
   if H6 does not hold, they are reported with their p-values and none is said to hold. At 6
   labels both strategies hold the same initial set, so their heads should predict alike:
   whether they do is reported.
2. **The learning curves.** Each strategy's mean macro-F1, and its SD over the seeds, at 6, 17,
   28, 39 and 50 labels.
3. **One image per group.** At 17 labels, the estimate on the 208 test images that have the
   smallest image_id of their group, with H5's two-way bootstrap (the images resampled).
4. **The interval by image.** At 17 labels, H5's bootstrap on the 360 images taken as
   independent, beside the primary interval: what the dependence between crops costs.
5. **Calibration.** At 17 labels, each strategy's mean ECE (15 bins) and Brier score over the
   seeds, of the heads' probabilities (with the head's own temperature).
6. **The gate.** For each cycle and strategy: the challengers promoted, the decisions and
   conclusions written, and the criteria that failed.
7. **The last champions.** The head each run left at `@champion`, its budget, and its test
   macro-F1 (the mean per strategy): what the gate would ship.
8. **The labels acquired.** For each budget and strategy: the class balance (the total-variation
   distance from equal shares), the units covered, and the share of labels that share a group
   with another label.

## Exploratory

Anything computed after the results, marked as such.

## Reporting

The results go to `outputs_loop_h6_neu_summary.json` and to the README, whatever they are, with
the digests above and the environment. The README gives four decimals, and more for a bound
that would round to 0.0000. A secondary analysis that points the other way is reported in the
same paragraph. The README adds this read to its list of the reads of these images, with this
protocol.

## The test images

They were read before. H5, on its split by image, scored 72 of them as test images and trained
on 119 of them; H5-G's run scored all 360 once (20 December 2026) and, in its audit, H5's 72
again; its reviews looked at the stored predictions in the ways
`steeldefect_perception/PROTOCOL_GROUPS.md` lists; P1's curve, by image, held about 30% of them
in each of its five test sets. H5-G's DINOv2 heads are the loop's head trained on 50 pool images
drawn at random: close to H6's uniform draws at 50 labels, whose test macro-F1 was thus known in
substance. Two outcomes from these images prompted the pilot, and with it the move from the
design document's 50 labels to 17: H5-G's 0.9699 and P1's curve (`PILOT.md`, Limits). Their
structure (the units' sizes, the largest unit, the classes) shaped the pilot's folds, its
synthetic check and this protocol's. The pilot did not read them. H6 is the second
pre-registered hypothesis read on these 360 images as a test set, after H5-G (H5 read 72 of
them): they stay the loop's final test, read once per pre-registered hypothesis, and no choice
of H6 rests on them but the prompt of its pilot.

## Checked before the run

- The code's tests, among them a run of the runner's `run` with its inputs replaced by the CI's
  world (synthetic vectors, in the folder's order) and git simulated, the 40 runs reduced to 2
  seeds and one cycle, through the test's read and the analysis, then its analysis-only path;
  and 53 faults injected into the analysis and the runner, all detected.
- The criterion's level (`steeldefect_loop/h6_check.py`, `outputs_loop_h6_check.json`). With the
  pilot check's latent model on the test's 208 units and classes, 20 seeds paired by index (the
  model has no shared initial set), and the two strategies exchangeable (neither has a unit
  effect), the lower bound of the interval lay above 0 in 2.0%, 1.9%, 2.4% and 2.8% of 1,000
  datasets in the pilot check's three settings and in a fourth where each seed's own effect
  dominates (nominal 2.5%; 400 replicates per dataset; a Monte Carlo SE of about 0.5%), and the
  upper bound below 0 in 1.3%, 1.3%, 2.2% and 3.5%. In those settings each seed's own effect
  held 78%, 70%, 87% and 95% of the seeds' spread of Δ (means over 100 draws of
  1 − (v − c) / σ_s²); in the pilot's pool at 17 labels it held 76 to 92%. The level rises
  with that share: when the seeds alone carry the interval, the percentile bootstrap of 20
  normal values puts its lower bound above 0 in 3.6% of datasets, P(t₁₉ > 1.96 √(19/20)). H6's
  criterion may exceed 2.5% somewhat; it is not changed. These figures describe the synthetic
  model, not NEU-DET.

## Notes after the run

(Added after the run, below this line; the text above does not change.)

Added on 23 December 2026, after the run of commit `ae5a758`, which `origin/feat/h6-protocol`
held before the run. Nothing above was edited: the summary records the SHA-256 of the text
above this heading (`42dca30e…`), and a test compares it.

- **The run.** One run, from commit `ae5a758` with no tracked file changed, with the lock's
  numpy, scipy, scikit-learn, pandas, threadpoolctl and mlflow, on one thread: the 40 runs in
  1,329 s, then the test's read (200 heads), the predictions saved (SHA-256 `ddd0500e…`) after
  the runs' records (`aab1cc73…`), and the analysis; 1,376 s in all. No run failed, and the
  digests did not change. At 6 labels the two strategies' heads predicted alike.
- **The primary: H6 holds.** At 17 labels TypiClust's heads reach a mean test macro-F1 of
  0.9679 and uniform draws' 0.8729: Δ̄ = +0.0950, with a 95% interval by group from +0.0664 to
  +0.1319 (a one-sided p-value of 0.0005, the smallest 2,000 replicates allow). All 20 seeds
  favour TypiClust, by +0.020 to +0.266. Under the generators 2027 to 2036 the lower bound lies
  between +0.0635 and +0.0672.
- **The other budgets**, tested since H6 holds: +0.0445 (+0.0258 to +0.0679) at 28 labels,
  +0.0246 (+0.0106 to +0.0412) at 39, +0.0165 (+0.0052 to +0.0312) at 50, with Holm's adjusted
  p-values all at 0.0015: each holds. At 50 labels, the design document's budget, the pilot had
  not expected the test to hold there (a power of 0.28, at Δ̄ minus its own SE, for a lower
  bound above 0); it held, after Holm's adjustment.
- **The learning curves**, at 6, 17, 28, 39 and 50 labels: TypiClust 0.8142, 0.9679, 0.9789,
  0.9849 and 0.9869; uniform draws 0.8142, 0.8729, 0.9344, 0.9604 and 0.9704. At 17 labels the
  SD over the seeds is 0.013 for TypiClust and 0.063 for uniform draws. Uniform draws' 0.9704 at
  50 labels is H5-G's level (0.9699 with 50 images drawn at random).
- **One image per group**: +0.0894 (+0.0607 to +0.1228) on the 208 images. **By image**: +0.0950
  (+0.0682 to +0.1291), a little narrower than by group.
- **Calibration** at 17 labels, means over the 20 seeds: an ECE of 0.0352 and a Brier score of
  0.0524 for TypiClust's heads, 0.0863 and 0.1905 for uniform draws'.
- **The gate.** At the first cycle it promoted TypiClust's challenger in 14 runs of 20 and
  uniform draws' in 5; then 5 and 11, 3 and 5, 2 and 2. The runs' last champions hold 6 to 50
  labels; their mean test macro-F1 is 0.9700 for TypiClust and 0.9382 for uniform draws, below
  the last challengers' (0.9869 and 0.9704): on 188 images and these criteria, the gate keeps a
  champion longer than the test would. It decided nothing in H6.
- **The labels acquired.** At 17 labels TypiClust's are nearer equal shares (a total-variation
  distance of 0.105 against 0.166) and more often share a group with another label (21% against
  12%), as in the pilot.
- **Beside the pilot** (descriptive): the pilot's differences on the pool were +0.0870,
  +0.0465, +0.0262 and +0.0146 at 17, 28, 39 and 50 labels; the test's lie +0.0081, -0.0020,
  -0.0017 and +0.0019 from them (differences of the unrounded values).
- **Looks at the stored predictions.** Before the results were committed, an independent review
  recomputed every reported number from the stored predictions and the runs' records with code
  of its own, and found them equal (the 109 values of the summary's results). Beyond the
  reported numbers it looked at, and these looks decide nothing: each run's last champion
  against its last challenger on the test (below it in 16 runs of 20 for TypiClust and 15 for
  uniform draws, equal in 2 and 2, above in 2 and 3), which worded the gate's sentence of the
  README; the smallest bootstrap replicate per budget (+0.0503, +0.0107, +0.0038 and -0.0001
  at 17, 28, 39 and 50 labels); and the stored probabilities' sums and ties (none at the top).
- **A test changed after the run.** One test of `steeldefect_loop/tests/test_h6.py` now points
  MLflow at a store in its temporary folder: before the run, a first version of it had let
  MLflow open its default store in the working folder. No code that ran changed: `h6.py`,
  `run_loop_h6_neu.py` and `gate_neu.yaml` equal the summary's digests, which a test checks.
- **The files moved (26/12/2026).** This protocol was `steeldefect_loop/PROTOCOL_H6.md`. Its runner
  is now `experiments/neu/run_loop_h6_neu.py`, its summary
  `results/neu/outputs_loop_h6_neu_summary.json` and the synthetic check's record
  `results/neu/checks/outputs_loop_h6_check.json`. The text above the notes is unchanged, so its
  SHA-256 is still the summary's; the paths it cites are the old ones (`docs/protocols/README.md`
  maps them). In the runner only paths changed: `docs/provenance/moves.json` lists each edited line
  and `tests/test_provenance.py` replays them. `h6.py` and `gate_neu.yaml` did not change.
  `h6_check.py`, which no record hashes, now imports `run_neu_p1p2` from `experiments/neu/` and
  writes by default to `results/neu/checks/`, where its record is frozen: to check it, give `--out`
  another file.
- **Earlier reads that this protocol's list leaves out (added on 27 December 2026).** *The test
  images* names H5, H5-G, its reviews and P1's curve. For the curve it gives the test sets, not the
  pools: pools of 1,260 images that held the others of these images, and of which up to 800 were
  labeled. Two more reads came before, both first on 22 June 2026 and in no protocol. P2 (H2)
  clustered all 1,800 images, these 360 included, and scored its partitions against their classes.
  P4's run on NEU-DET scored 97 of these images against their classes, fitted on the labels of 33
  others, which its category discovery scored too, and trained its encoder on 162 more without their
  labels; its results are not in the repository. The simulator's search and split (16 and 17
  December) read the pixels, the classes and the annotated boxes of all 1,800 images, and scored no
  model. No number of H6 changes. The README's list of the reads of these images holds them all.
- **The split puts images of one place on both sides (added on 30 December 2026).** The groups that
  it keeps whole are not the places of steel: the search that made them had missed 2,529 of 3,680
  pairs. At least 185 of the 360 images of the test show steel that an image of the pool shows. The
  sets of 17 labels show the places of 50 of them on average with uniform draws, and of 55 with
  TypiClust; they share steel with at least 6 and 5. The 208 units that the intervals count are 147
  places: the intervals are likely too narrow. Both strategies pick in one pool and are scored on
  the same images; which of them gains more from the places that the pool and the test share is not
  known. No reading above changes, and none is tested again:
  [neu-photographs.md](../neu-photographs.md) says what was found, and an analysis of its own, its
  plan first, will give this difference with the places as units.
- **The differences by place (added on 30 December 2026).** [by-place.md](by-place.md), exploratory,
  its plan committed first, read the saved predictions once more. With the test's 147 places as
  units, the interval of the primary difference runs from +0.0672 to +0.1334. On the test images
  whose place neither strategy's labels show, at least 259 for each seed, the difference is +0.0938
  (+0.0617 to +0.1362). That page gives the three other budgets. No reading above changes.
- **Where this is reported (added on 30 December 2026).** The README became a short page, which
  keeps the estimate and the interval, rounded, and the reading. What this protocol asks of the
  README moved, with its words and its numbers, to
  [results-neu.md](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop): the estimate,
  its interval, the secondary analyses, and the [list of the reads of these
  images](../results-neu.md#reads-of-the-test-images).
