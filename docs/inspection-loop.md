# The stores, the coil simulator and the inspection loop

The data contract's six invariants are in [data-contract.md](data-contract.md); the loop's experiment,
H6, is with the [results on NEU-DET](results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop).
This file holds the rest: the stores and the CI's fixture, the coil simulator, the loop, and the
cutting decision with its regret.

## The stores and the CI's fixture

One storage interface (`steeldefect_platform/storage.py`) gives a job the data contract's tables, the
OBT (the One Big Table, `steeldefect.obt_segmentations`) among them, with two implementations: Spark
and Delta on Databricks, SQLite and Parquet on a laptop and in the CI. A job appends rows, merges them by key, or updates some of their columns by key.
The SQLite store checks each value against its column's type, as Spark checks a DataFrame
against its schema, and keeps embeddings in Parquet, one file per model. Replacing the rows of a
whole, such as the pieces of a plan, is one transaction on both. A job's
SQL is written once and runs on both, with named parameters (`:name`).
`steeldefect_platform/fixture.py` writes a small seeded run (`source_version` `ci-fixture`):
coils split into training, validation and test coils, images, defects with embeddings,
labels, two training manifests and an evaluation slice of one image per test coil. The CI
runs the A/B decision job on that run twice: on SQLite in the `test` job, and on Delta in
the `spark` job. The contract holds after both runs.

So far the A/B decision job, the drift check, P3's cutting-plan job, the loop and its decision step
(below) go through the store; the other jobs still take a SparkSession. The perception is built (`steeldefect_perception`: the frozen DINOv2
backbone with its checked weights, the calibrated head, its registered model
`steeldefect_perception`; the OBT names the head in `classifier_model_version`), and
compared on NEU-DET in [results-neu.md](results-neu.md).


## The coil simulator

The coil simulator is built (`steeldefect_simulator`). It places NEU-DET's images on
simulated coils, with three degrees of class mixing within a coil (Dirichlet concentration
α = 0.1, 1, 10). Each image gets a true severity from a declared rule: a base per class times
0.5 + 0.8 × the area of its annotated boxes, plus noise and rare outliers, raised in a scrap
band. Each coil gets a flatness profile. The near-duplicate groups that the simulator's search found
([results-neu.md](results-neu.md#the-overlapping-crops-that-the-first-search-found)), not images,
are split into the pool, the A/B slice and the test (180, 60 and 60 images per class) and
placed on coils, so that no group and no coil spans two subsets. The A/B gate scores one image
per group: 188 images instead of 360. (That search missed pairs: these 188 groups are 140 places,
and images of one place lie on both sides of the split, [neu-photographs.md](neu-photographs.md).)
The split and the three layouts are frozen in a manifest (`steeldefect_simulator/manifest/`: file
names, digests and numbers, no pixel). Images get opaque ids and content-addressed URIs, which say
nothing of the class. The simulator's truth (true severities, coil composition, flatness) goes to
three contract tables that only listed modules may read, as the labels; the same list holds for the
severities in the manifest. A test builds the manifest again from NEU-DET byte for byte, and each
layout writes the contract's tables with the checksums it records, in the CI too.


## The loop

**The loop** (`steeldefect_loop`) runs the perception, the simulator's split, an annotation oracle
and the A/B gate together, cycle after cycle, on one store and one MLflow registry. At cycle 0 an annotation oracle labels one pool image of each class,
drawn at random; the training node fits the perception head on their stored embeddings,
registers it as `steeldefect_perception` with its training manifest, and `@champion` is set
on it by compare-and-set. Then, at each cycle:

1. the champion, the version the run left at `@champion`, loaded from the registry, writes its
   predictions into the OBT (`defect_type`, `steeldefect_class_conf`,
   `classifier_model_version`);
2. a strategy picks a batch of pool images (`al_candidates`);
3. the oracle labels them;
4. a challenger is trained on every label the run acquired, and registered with its manifest;
5. champion and challenger, both loaded from the registry, score the A/B slice's 188 scored
   images;
6. the A/B decision job, the one the bundle runs, decides, and moves `@champion` on
   promote_B.

Two strategies are built: TypiClust, which clusters the pool's stored embeddings again at
every round as its paper does (Hacohen et al., 2022; `steeldefect_loop/selection.py` lists
where it follows the paper and where its official code; P1's version picks once), and uniform
draws, nested from one round to the next. Only the oracle and the training node read
`steeldefect.labels`; the gate reads the slice's labels, which the oracle gives. The oracle
labels pool images only, each once: no test image is labeled, scored by the gate or written
to a manifest. Every cycle's decision is taken on the same 188 images: the gate's level covers
one decision, not the several decisions of a run, and an experiment's protocol has to count
them.

A rollback moves `@champion` back, by the same compare-and-set, to a version that held it
earlier in the run, and only if the alias still points where the run left it; a cycle checks
that too. MLflow cannot make a compare-and-set atomic (it reads, then writes, then reads back).
The first champion and each rollback are recorded in a contract table of their own
(`champion_moves`) before the registry is called, then given their outcome. A run needs a store
and a registry of its own: it refuses a store that holds labels or another run's rows, and a
registry that holds its model. It has no resume: a step that fails ends the run, which is run
again elsewhere. The loop calls its steps directly; it is not a task of the jobs DAG yet.

`python -m steeldefect_loop FOLDER` runs the loop on the manifest's split, near-duplicate
groups and simulated coils, with synthetic vectors in place of DINOv2's (`steeldefect_loop/ci_embeddings.py`):
nothing to download. Its OBT rows and champion moves are marked `ci-fixture`, and its heads are
registered as `steeldefect_perception_ci`, never under the real head's name. The CI runs it on
SQLite (a promotion, a scripted rollback, refusals, and, with the same library versions, the same
checksums for the same seed; a decision row records the gate configuration by its path in the
checkout and its SHA-256) and, for one cycle with its promotion, on Delta. The gate's configuration there
(`steeldefect_loop/gate_ci.yaml`) is for the CI only: planned for 122 of the 188 images, with a
per-class margin of 0.25 (0.05 in the shipped configuration), so that a class of 17 images can
pass.

### Two production campaigns

By default the whole pool is there from the start. With `--campaigns`, its 44 coils come in two
simulated production campaigns:

- Of the pool, cycle 0 sees the first alone. Its images have their rows and their embeddings, and
  the initial set holds one image of each class that it shows. A class that it lacks has no label
  yet.
- Cycle 1 opens with the second. The rows and the embeddings of its images are written, then the
  platform's drift check, the one the bundle runs, compares the two campaigns, once
  ([docs/monitoring.md](monitoring.md)). No test image is inspected.
- If the check alarms, the cycle's batch is picked in the new campaign alone, by the same strategy,
  as in a pool where nothing is labeled yet. The strategy is not told of the first campaign's
  labels: with one label for each class, TypiClust would take every known class for covered,
  although what those labels cover is what the alarm puts in doubt. `al_candidates` then names the
  strategy `typiclust+alarm`. If the check does not alarm, the batch is picked in the whole pool.

The cycle labels as many images either way: a silent check says "not detected", not "unchanged". An
alarm decides where one batch of labels goes and nothing else. It names neither a class nor a cause,
and it starts no training and no promotion of its own: the cycle trains one challenger either way,
on every label of the run, and the gate decides. A check that the job refuses ends the run, because
not checked is not "no alarm".

Keep the batch under a fifth of the new campaign. TypiClust makes as many clusters as it has images
to pick, and leaves out those of five images or fewer: beyond that, its picks come mostly from the
larger groups of near-duplicates.

The A/B subset belongs to no campaign: it is inspected from the start. Its slice holds labeled
images of every class, the one that appears included (17 of scratches among the 188), which a plant
would not have when a class first shows.

On the CI's synthetic vectors, at level 0.05, with 22 coils against 22 and five images of each coil,
the check alarms when scratches appear with the second campaign (p = 0.0025, `--campaigns
scratches`), and does not when the coils are split at random (p = 0.287, `--campaigns alike`). The
first case is built to alarm: these two runs show that the parts work together, not how often a real
change would be seen. Coils split at random set the check off one time in twenty, by construction.
On a line a campaign is a run of consecutive coils, not a random draw:
[monitoring.md](monitoring.md#what-an-alarm-says) says what that does to the false alarms.

Nor do the two runs show what the alarm is worth: that takes real images, and the same runs without
it. In the first, the gate promotes no challenger in the four cycles (with the versions of
`requirements-lock.txt`). The last one is right on 174 of the slice's 188 images, against 84 for the
first head, of five labels, but on pitted_surface on 10 images of 22, against 14: the gate cannot
rule out a loss of 25 points on that class.

What an alarm could bring was measured apart, on NEU-DET's images laid on simulated coils: two
campaigns of 15 to 20 coils, and a class that makes 5, 10 or 20% of the images of the second, about
half as much of all those that the loop picks from ([plan and results](protocols/check-power.md)).
The loop holds 5 labels, one for each known class, or 16, after one more batch, and picks the next
eleven. In a run, the class is on a quarter of the coils. In brackets, the smallest and the largest
count by class, of 50:

| Cases of 300, with 5 labels held / with 16 | 5% of the new campaign's images | 10% | 20% |
|---|---|---|---|
| The batch picked without an alarm holds the class | 263 (30 to 50) / 249 (32 to 48) | 300 (50) / 299 (49 to 50) | 299 (49 to 50) / 300 (50) |
| It does not, and the batch picked in the new campaign does | 29 (0 to 16) / 43 (2 to 17) | 0 / 1 (0 to 1) | 1 (0 to 1) / 0 |
| The same, and the check alarms: the class is spread over the coils | 1 (0 to 1) / 2 (0 to 2) | 0 / 0 | 0 / 0 |
| The same, and the check alarms: it lies in a run of them | 3 (0 to 1) / 2 (0 to 1) | 0 / 0 | 0 / 0 |

An alarm could bring the first label of the class a batch sooner in the cases of the last two lines,
and in no others. It could also put it off, for its batch takes the place of the loop's: at 5%, the
batch picked without an alarm holds the class and the other does not in 5 cases of 300, with 5
labels held as with 16 (0 to 3 by class). The check alarms in 2 of them when the class is spread,
and in 1 when it lies in a run. TypiClust mostly takes an image of the class without an alarm. Where
it misses the class most often, at 5%, the check alarmed in 16 of the 300 cases when the class is
spread and in 12 when it lies in a run (2 to 4 and 0 to 5 by class), where chance alone gives 15.
The six classes are easy to tell apart in this embedding; a real new defect may not be. What an
alarm is worth to the next head was not measured. With 16 labels held, its batch even holds fewer
images of the class than the loop's own: 2.18 on average against 2.86 at 20%.

`--campaigns alike` draws the first campaign at random, half of the 44 coils. With a class named,
the first campaign is drawn among the coils that hold no image of it, or is all of them when they
are fewer than 22. The draw has a seed of its own: `--seed` changes neither the campaigns nor the
check. The coils are never cut in their order, because they are not alike from the first to the
last: the simulator fills them one after the other, and the last ones hold what is left. Two halves
cut in that order set off the check too, but a class goes with the order: all 180 images of
scratches are in the first half, with 177 of the 180 of pitted_surface.

## The cutting decision and its regret

`steeldefect_decision` takes the class probabilities that a head gives to the defects of a coil,
makes a cutting plan of them, and values that plan under the coil simulator. The five parts below
only compute. The [decision step](#the-decision-step) applies the first three to the loop's store,
where a plan's regret is `best_drawn_value` minus `drawn_value` in `sim_plan_values`, without its
error. The pilot of its experiment ran on the pool alone ([plan and results](protocols/h9-pilot.md)),
then H9 on the test, for the loop's first and last champions ([protocol and
notes](protocols/h9-cutting-regret.md); the result is in
[results-neu.md](results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan)).

1. **From the class to the grade** (`severity.py`). A defect's severity depends on its class and
   on its area. Only the class is predicted: each defect is taken as found, at its true place, with
   its annotated area. P3's conformal quantile regression is fitted on defects whose severity is
   known, and the chance of each grade given the class comes from its errors on near-duplicate
   groups kept out of the fit (a split conformal predictive distribution). The head's probabilities
   then weigh the classes. Eleven splits of the groups are averaged, so that a plan does not hang
   on one of them: the severity's interval goes from the median of their 90% intervals' lower ends
   to that of the upper ends.
2. **From the grades to the plan** (`planning.py`). P3's optimiser gives, on its grid, the plan of
   highest expected value for what the severity model believes. That model knows nothing of the
   scrap bands, and the grades of the defects are taken as independent, though near-duplicate
   images share their class. Two other policies are there to be compared with it: they take as
   certain the grade of the median severity, or that of the upper end of its interval. A piece is
   promised the best grade that it holds with a believed chance of at least 90%.
3. **What the plan is worth** (`regret.py`, `truth.py`), in m² of grade A. The simulator places the
   same images on coils again and again. Each layout draws the coils, the positions and the scrap
   bands; the severity of an image was drawn once and stays the same. A plan is valued for these
   severities, raised in the layout's bands, and on average over the simulator's noise and bands,
   integrated in closed form.
4. **The regret** of a head on a coil is the value of the best plan, had the severities been
   known, minus the value of the plan made from the head's predictions. Most of it is no head's
   fault: no plan can foresee the noise and the bands, and a head that knows every class has a
   regret too. What a head's errors and its lack of confidence cost is the loss against the plan
   made with the true classes (on one coil it can be negative), and two heads are compared by the
   difference of their regrets. In both the best plan cancels, and the averages of step 3 serve: the
   one draw of the severities adds an error that more layouts would not average out. It made the
   error of the pilot's gain 2.3 times larger.
5. **Its error** (`inference.py`). The runs of the loop, the images and the layouts are three
   samples. The variance that each gives to a mean over coils is read from the coils already
   planned, by an infinitesimal jackknife for the images. That part takes many layouts: a study
   with fewer than three coils for each group of near-duplicate images is refused. So is a study
   where one group is enough to fill a coil: one on the pool leaves out its five largest groups, of
   22 to 107 images. The severity model is taken as given: what another campaign would have taught
   it is not in this error.

The severity model learns from the pool's images only, without those that a scrap band covers on
the stored layout: 1,067 of 1,080 at α = 1. It knows the class and the severity of each, when a
head knows a few labels: it stands for a severity model that an earlier campaign has taught, and
it is the same for every head. In a study of the regret, no group of images both teaches it and is
planned, since it has learned their severities: a study on the pool teaches it on other groups than
those it plans. The decision step below does plan the pool's coils with it.

The caller sets the price of a cut (`cut_cost`, in m² of grade A; 0 by default). With free cuts the
plan of highest expected value cuts out nearly every group of near-duplicate defects, whatever its
class, and to know the class is worth almost nothing. Whatever is measured holds under the
simulator's rule, P3's grade values and this price; it is no fact about a plant. The base severity
of each class was set by hand, and it largely decides what the class is worth. The pilot dealt the
six bases to the classes in 50 other orders, the analysis that
[the simulator's declaration](simulator.md) announces. With a severity model taught again by each
order, the gain of the last champions over the first went from 0.3 to 2.1 m² a coil (median 1.2);
the declared order, one of the most favourable, gives 2.0 on the same coils. With the severity model
of the declared order left in place, the last champions made worse plans than the first in 47 orders
of the 50. On average over the coils, a better head helps when the severity model that follows it is
right; on a coil with a scrap band, which no plan foresees, it loses even then.

### The decision step

The loop does not call the optimiser. `python -m steeldefect_decision FOLDER --cut-cost C --grid L W`
plans the coils of a finished run of the CI's loop. The cost of a cut and the grid of cut positions
have no default: with free cuts the class is worth almost nothing, so whoever plans has to name the
price. It goes in three steps.

1. **The severity model** (`campaign.py`) is taught by the severities that the simulator drew for the
   pool's images, which stand for the measurements of an earlier campaign, and registered in MLflow.
   The images that taught it go to `steeldefect.model_training_images`, as a head's do: the contract
   reports a severity model that has learned from an image of the test or of the A/B subset, and the
   step refuses one whose images are not on record.
2. **The plans** (`step.py`). A registered head, the version at `@champion` unless another is named,
   gives the class probabilities of the defects from their stored embeddings. Each coil with a defect
   gets a plan (`cutting_plans`), its pieces (`cutting_plan_pieces`) and one row for each defect
   (`cutting_plan_defects`): its class probabilities, its severity with its interval, the chance of
   each grade, and the piece that holds it. A plan names the two registered models, the policy, the
   whole configuration with its SHA-256, and the source of its coil beside that of its images: a
   simulated coil is named as one. It can be made again from its rows, and a piece traced to its
   images.
3. **What the plans are worth** (`evaluation.py`), under the simulator's rule, beside the plan that
   knows the rule's chances (`sim_plan_values`, a table of the simulator's truth). It makes each plan
   again from its rows first, and refuses one whose pieces are not those that are stored. That other
   plan knows the chance of each grade without a band, not where a band may fall: with the band, a
   plan can be worth a little more than it.

What makes a plan reads no label and no true severity: the severity model was taught before, and the
caller gives the area of each defect. In this command that is the area of its annotated boxes, which
a plant would have to measure, and the severity depends on it as on the class. With this model a
severity's interval is wider than a grade, so every piece that holds a defect is marked
`grade_uncertain`: what tells the pieces apart is `grade_chance`.

The severities go to the OBT too, but only in the rows that name the head that planned, so that no
row holds the class of one head and the severity of another; when the loop scores an image again, its
severity is emptied, and P3's severity job writes the name of its own model beside its severities. A
run plans with one head, one severity model and one configuration: its name is refused to any other.
A run that stopped on its way is completed by the same call. Until then the contract reports the
plans that lack their pieces or their defects, and those whose pieces do not state the worst
severities of their defects (left by an earlier call, with other areas), but not a run stopped before
its last write, which leaves the OBT without the severities. Plans made again are to be valued
again: the contract reports values that are older than their plan.

No coil of the test is planned in a store: only a registered evaluation reads the test. The plans of
the pool's coils are made for the images that taught the models, and those of the A/B subset for the
images on which the champion was chosen: `sim_plan_values` describes a run, and is no estimate of
what a head is worth on new coils. In the CI the vectors are synthetic too.

### The case file of a complaint

A customer complains about a place on a coil. Steelmakers answer with an 8D report, in eight parts
from the team (D1) to the closure (D8). `python -m steeldefect_decision.case FOLDER --run RUN --coil
COIL --x X --y Y` writes what the store holds for three of them and leaves the others to people
(`case_facts.py` gathers the facts, `case.py` writes them). X and Y are metres, from the head of the
coil and across it. The place is known to within `--tolerance` (1 m by default), `--words` keeps
what the customer wrote, and `--output FILE` writes the file there, in UTF-8. The command opens the
store to read it, and changes nothing there.

- **The problem (D2)**: the coil, the pieces that the tolerance reaches, what the plan made of them,
  and the defects recorded there and elsewhere on these pieces, as the plan knew them: their
  likeliest class, their severity with its interval, and whether their image taught either model or
  served the A/B gate to judge the promotion of the classifier. Where nothing is recorded, the file
  says so and names the nearest defect that is.
- **What else was sold (D3)**: the coil's other sold pieces one by one; then, by quality, those of
  all the customer's coils in the run and those of the whole run, with how many of them the models
  expected to be worse than they were sold for. If the contract of the tables finds that the rows of
  another plan of the run do not agree, the plan is named before these totals, with what is found
  and whether its coil is this customer's. No other customer is named.
- **Why the inspection promised this quality (D4)**: the policy, the chance that it asked for, the
  chances that the models gave the piece, the versions of the two models, what the store had last
  recorded of `@champion` when the plan was made, its moves in the platform's own words, the other
  plans of the coil, and the drift checks of its campaigns.

For instance, run the loop with its defaults, then `python -m steeldefect_decision FOLDER --cut-cost
10 --grid 40 10 --run-id champion`. A complaint 2 cm from a cut of that plan, `--run champion --coil
sim-pool-0007 --x 1000.06 --y 1.05`, finds (with the versions of `requirements-lock.txt`):

```
| piece | in the plan | recorded defects | chance of A | of B or better | of C or better |
| --- | --- | --- | --- | --- | --- |
| 17 | B | 2 | 0.065 | 0.953 | 0.999 |
| 18 | scrap | 1 | 0.000 | 0.000 | 0.706 |
```

The plan asks for a chance of 0.9: piece 17 is sold as B because A had 0.065, and piece 18 was
scrapped because even C had 0.706. A piece without a recorded defect is sold as A. The plan writes a
chance of 1 for it, but no model was asked, and the file says so.

The file starts from the run that made the plan, since a later classifier may have scored the images
again. It refuses a plan that does not say which defects it was made from (P3's), or whose rows do
not agree, as when its run stopped on its way: it would find no defect where one is recorded, or
give chances that are not the plan's. Each row that it quotes carries its table and its key, and it
names the tables behind what it computes. `--json` gives the same facts and the same warnings to a
program, so each figure that is written from the file can be checked against the store. A rollback
made by hand in the registry leaves no row there: the file says what the store had last recorded of
`@champion`, not what it was. From a Spark session whose zone has summer time, a time of the hour
that its end repeats is taken as the earlier of the two, and two events of that hour may be told in
the wrong order.

No model is loaded, and no label nor table of the simulator's truth is read. One thing shows
through: on a coil of the pool, an image that did not teach the severity model lies under a scrap
band. **The file names no cause**: the store says what the inspection knew when it promised a
quality, not why a defect was made. Nor does it say what was delivered; every piece that is not
scrap is taken as sold. The coils, the customers, the severities and the complaints are simulated,
and the file says so at its head.

**Nor does it say which other pieces may bear the same mark.** A worn roll marks more than one coil.
An option that listed the sold pieces whose recorded defects look most like the complaint's, by the
cosine between the vectors that the store holds, was written, then measured on NEU-DET, which holds
places seen twice ([the plan and its result](protocols/look-alikes.md)). Of two crops that share at
least half of their pixels, had one lain on another coil, the list would have shown it among its
first five lines 78.8% of the time, averaged over 93 places, against 3.5% when the images of a class
are exchanged at random. The 72 pairs taken under two lights are the nearest to the case of two
coils: their share, averaged over seven places, is 36.3%. The rule, set before the run, asked for
80%: the option was left out. `alike.py`, which made the list, is kept as the run read it: the
measure takes from it how common a likeness is, and no command calls it.

### A draft of D2 to D4

The case file is long: it quotes every row with its key, and every limit with its reason.
`python -m steeldefect_decision.draft`, with the same arguments except `--json`, writes a shorter
text from the same facts, for the quality team (`draft.py`, about 1,000 words): the pieces at the
place, what the plan made of them and what was recorded there; what to settle first, with the
customer or in the plant; the sold pieces of the coil besides these, by quality; the rule of the
plan and the chances that it saw. For what the store does not hold, it has a line for people to
complete: the answers, what was blocked or recalled, what made the defect. It is no answer to the
customer, and says so. From D2 of the complaint above:

```
| piece | in the plan | the place is | recorded within 1 m of the place, by likeliest class | recorded elsewhere on it |
| --- | --- | --- | --- | --- |
| 17 | sold as B | on it | none | 2 |
| 18 | scrapped | 0.02 m from it | 1 crazing | 0 |

The nearest recorded defect is 0.03 m from the place, on piece 18 (scrapped). Its likeliest class is crazing, with a probability of 1.00, and its image is `neu-0061`. The plan takes a defect as a point: one that it has on a piece may reach the piece beside.

To settle first, with the customer or in the plant:

- From which end and which edge did they count, of the coil or of the piece that they hold? The place is taken at 1000.06 m from the end of the coil that the inspection saw first (141.51 m from the other), and at 1.05 m from the edge where it counts 0, which the store does not name (0.73 m from the other). If they counted otherwise, the complaint may be about another place or other pieces: write this draft again with the place counted from this end and this edge. The case file gives where each piece begins and ends, except those scrapped elsewhere on the coil.
- Which piece do they hold: 17 (28.54 m by 1.07 m) or 18 (28.54 m by 0.71 m)? No other piece is within 1 m of the place: another size may mean a place farther off, or another end, coil or plan.
```

The defect there is recorded on the piece that was scrapped, less than 2 cm from the one that was
sold, which it may reach. Which of the two the customer holds changes the complaint, and so does the
way they counted: a coil may be unwound from the end that the inspection saw last, and a person who
holds a piece measures on it.

`--check FILE` compares a text that came back with the draft, written again from the store with the
same arguments. It gives the lines of the draft that are changed, moved or gone, with an exit code
of 1, and the other lines of the text: the lines that people completed, in their place, and what
they added. It does not judge these: "The rest of the coil is sound", written by hand, is shown as a
line that nobody checked. A list of forbidden words would not do better, for the same words serve
true and false sentences. Nor can the check tell whether the place is right, or why a line differs:
a person changed it, the store has changed, or a mail program has marked or wrapped the lines. The
command replaces no file that is there: it may hold what people wrote.

**No language model writes the draft.** All that it says of a coil follows from the store, so a
program writes it and invents nothing. The one free text of a complaint is the customer's: the draft
quotes it on one line, and nothing here reads it. No quality engineer has read such a draft yet.
