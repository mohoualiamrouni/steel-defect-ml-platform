# Pre-registered protocols

Each protocol here was committed before the run it governs. Notes written after a run go below the
document's notes mark (`## Notes after the run`, or `## Results` in the plans of the two pilots, of
the look-alike list, of the reading by place, of the measure of the drift check and of H10). The
text above the mark does not change: where a summary records a protocol's SHA-256, it is that
text's.

The files moved on 26/12/2026, out of the repository root and out of the packages. The
protocols' own text cites the old paths: this table gives where each file is now.

| Protocol | Was | Runner (`experiments/neu/`) | Summary (`results/neu/`) | Calibration record (`results/neu/checks/`) |
|---|---|---|---|---|
| [h5-perception.md](h5-perception.md) (H5) | `steeldefect_perception/PROTOCOL.md` | `run_perception_neu.py` | `outputs_perception_neu_summary.json` | |
| [h5g-perception-by-group.md](h5g-perception-by-group.md) (H5-G) | `steeldefect_perception/PROTOCOL_GROUPS.md` | `run_perception_neu_groups.py`; exploratory: `run_perception_neu_h5_by_group.py` | `outputs_perception_neu_groups_summary.json`; exploratory: `outputs_perception_neu_h5_by_group_summary.json` | |
| [h6-pilot.md](h6-pilot.md) (the pilot) | `steeldefect_loop/PILOT.md` | `run_loop_pilot_neu.py` | `outputs_loop_pilot_neu_summary.json` | `outputs_loop_pilot_check.json` |
| [h6-inspection-loop.md](h6-inspection-loop.md) (H6) | `steeldefect_loop/PROTOCOL_H6.md` | `run_loop_h6_neu.py` | `outputs_loop_h6_neu_summary.json` | `outputs_loop_h6_check.json` |
| [serving.md](serving.md) (the served model) | `steeldefect_serving/PROTOCOL_SERVING.md` | `run_serving_neu.py`, `run_serving_latency.py` | `outputs_serving_neu_summary.json`, `outputs_serving_latency_<platform>.json` | |
| [h7-monitoring.md](h7-monitoring.md) (H7) | `steeldefect_monitoring/PROTOCOL_MONITORING.md` | `run_monitoring_neu.py` | `outputs_monitoring_neu_summary.json` | `outputs_monitoring_check.json` |
| [h8-clustering-dinov2.md](h8-clustering-dinov2.md) (H8) | `defect_clustering/PROTOCOL_H8.md` | `run_clustering_dinov2_neu.py` | `outputs_clustering_dinov2_neu_summary.json` | `outputs_clustering_h8_check.json` |
| [h9-pilot.md](h9-pilot.md) (the pilot of H9) | written here | `run_regret_pilot_neu.py`; exploratory: `run_regret_pilot_after_neu.py` | `outputs_regret_pilot_neu_summary.json`; exploratory: `outputs_regret_pilot_after_neu_summary.json` | |
| [h9-cutting-regret.md](h9-cutting-regret.md) (H9) | written here | `run_regret_neu.py` | `outputs_regret_neu_summary.json` | |
| [look-alikes.md](look-alikes.md) (the look-alike list of a case file; exploratory) | written here | `run_look_alikes_neu.py` | `outputs_look_alikes_neu_summary.json` | |
| [by-place.md](by-place.md) (H5-G and H6 read again by place; exploratory) | written here | `run_by_place_neu.py` | `outputs_by_place_neu_summary.json` | |
| [check-power.md](check-power.md) (the drift check when a class of defect appears; exploratory) | written here | `run_check_power_neu.py` | `outputs_check_power_neu_summary.json` | |
| [h10-outside-names.md](h10-outside-names.md) (H10, on two sets of strip images and NEU-DET) | written here | in `experiments/strips/`: `run_outside_names.py` | in `results/strips/`: `outputs_outside_names_summary.json`; made before the run: `outputs_outside_names_shared_summary.json`, `outputs_outside_names_pilot_summary.json` | |
| [../simulator.md](../simulator.md) (the simulator's rules) | `steeldefect_simulator/SIMULATOR.md` | `run_simulator_neu.py` | `outputs_simulator_neu_summary.json` | |

P1 and P2 on NEU-DET have no protocol: their runner is `experiments/neu/run_neu_p1p2.py`, their
summary `results/neu/outputs_neu_p1p2_summary.json`.

## Readings

What each run gave, in the words of its protocol or of the page that reports it, which the last
column names. These pages report each hypothesis's reading with its estimate, interval and caveats,
the served model's criteria with their measures, the simulator's counts, the recommendation alone of
H6's pilot (its numbers are in its plan's Results), of H9's pilot, what it announced for the test
and what the size of the gain rests on, of the look-alike list, the number that its rule reads and
the same under two lights, and, of the reading by place, its first two readings. The runs' tracked
summaries, with the latency files for the served model, hold every registered result; this table
gives no estimate or interval, so that it cannot drift from them.

**What the protocols call "the README".** Several of them say that their results go to the README,
whatever they are, and some also ask it for four decimals, for a secondary analysis that points the
other way in the primary's paragraph (the fourth column says how that rule applied), and for a list
of the reads of the test images. Until 30 December 2026 the README did all this. On that day its
paragraphs moved, with their words and their numbers, to the pages of the last column (that of the
look-alike list was dropped: its page already gave both numbers), and the list
of the reads to [results-neu.md](../results-neu.md#reads-of-the-test-images). So where a protocol, a
note or a program written before says "the README", read these pages. The README keeps one table: the
reading of each hypothesis, with its estimates, rounded, and most of their intervals.

The units and the groups of these readings are those that the simulator's search found, but for the
look-alike list, the reading by place and the drift check's measure, which count places of steel,
and for H10, which takes at most one image of each group of the lists of its three sets.
The later search, behind these four, found that the simulator's units are not whole places, and that
images of one place lie on both sides of its split: [../neu-photographs.md](../neu-photographs.md)
says what this changes. The readings below stay as they were registered.

| Protocol | Question | Reading | A secondary that points the other way | Reported in |
|---|---|---|---|---|
| [H5](h5-perception.md) | a head on 50 labels: frozen DINOv2 against frozen EfficientNet-B0, on a split by image | holds on this split by image | no such rule | [Results on NEU-DET](../results-neu.md#h5-dinov2-against-efficientnet-b0-on-a-split-by-image) |
| [H5-G](h5g-perception-by-group.md) | the same, on a split that no near-duplicate group crosses | does not hold: the gain is not shown on 208 groups | not defined by the protocol; the interval by image, which would pass where the primary does not, is in the primary's bullet | [Results on NEU-DET](../results-neu.md#h5-g-the-same-on-a-split-by-near-duplicate-group) |
| [The pilot](h6-pilot.md) | the labels budget of H6, on the pool alone | recommended 17 labels | no such rule | [Results on NEU-DET](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop), with H6 |
| [H6](h6-inspection-loop.md) | TypiClust against uniform draws in the inspection loop, at 17 labels | holds; the other budgets hold after Holm's adjustment | none: every interval lies above 0 | [Results on NEU-DET](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop) |
| [The served model](serving.md) | the ONNX model's parity with PyTorch | every criterion passed | no such rule | [Serving](../serving.md) |
| [H7](h7-monitoring.md) | the distance to the nearest training embedding against the maximum softmax probability as a novelty score; the drift test's level | H7 not shown; both level checks passed | no such rule; its paragraph gives the six folds' gains with their intervals, and the unit-weighted AUROCs, whose difference has the other sign; the notes give every item reported with H7 | [Monitoring](../monitoring.md#h7-two-novelty-scores) |
| [H8](h8-clustering-dinov2.md) | morphology fused with DINOv2, unit-weighted NMI of k-means | inconclusive: the interval holds 0 and 0.03 | none, by the protocol's rule: no interval excludes 0 on the side opposite the estimate | [Results on NEU-DET](../results-neu.md#h8-morphology-fused-with-dinov2) |
| [The pilot of H9](h9-pilot.md) | what the loop's labels are worth to a cutting plan, on the pool alone | both of its checks passed: H9 can be registered | no such rule; two readings have the other sign, the gain on a coil with a scrap band and the gain when the severity model is left wrong: H9's bullet gives both | [Results on NEU-DET](../results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan), with H9 |
| [H9](h9-cutting-regret.md) | what the loop's labels are worth to a cutting plan, on the test, under the coil simulator | holds; both sizes fall inside the pilot's intervals; a gain is shown at each of the three other costs after Holm's adjustment; the severity intervals pass the design's criterion | the gain had every coil a scrap band, at the declared setting and at four others: in the primary's bullet, with the intervals | [Results on NEU-DET](../results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan) |
| [The look-alike list](look-alikes.md) | whether a list of the sold pieces that look most like a complaint's, written for the case file, finds a place again, seen in two crops that share at least half of their pixels, had one of them lain on another coil (exploratory) | the plan's rule is not met: the list is left out of the case file | no such rule; the share under two lights is given beside the first number, as the plan asks | [The case file](../inspection-loop.md#the-case-file-of-a-complaint) |
| [H5-G and H6 by place](by-place.md) | the differences of H5-G and H6 with the places of steel as units, and on the test images whose place no label shows (exploratory) | no reading changes; by place, H6's interval lies above 0 at 17, 28, 39 and 50 labels and H5-G's holds 0; on the places that no label shows, H6's lies above 0 at 17, 28 and 39 labels and holds 0 at 50, where the gain is not shown, and H5-G's holds 0 | no such rule | [Results on NEU-DET](../results-neu.md#h5-g-the-same-on-a-split-by-near-duplicate-group) and [H6](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop) |
| [The drift check when a class appears](check-power.md) | how often the platform's check alarms when a class of defect appears with a new campaign, and whether the loop's next labels would have held it anyway, on the pool, laid on simulated coils (exploratory) | a measure: no hypothesis, no reading; its control is met | no such rule | [Monitoring](../monitoring.md#the-platforms-drift-check), and [the loop](../inspection-loop.md#two-production-campaigns) for its next labels |
| [H10](h10-outside-names.md) | would the images that other public sets hold under a defect's name have named it, for a line that never labelled it; six cases | would have named it in cases 1 and 2; would not have named it in cases 3, 5 and 6; not shown in case 4; a line would load the images in case 2 | no such rule; in case 1, two other names do as well as the right one; in cases 1 and 2, three labels of the line's own tell the defect better; its section says both | [Two more public sets](../strip-sets.md#h10-would-their-images-have-named-a-defect-that-a-line-never-labelled) |
| [The simulator's rules](../simulator.md) | the near-duplicates among NEU-DET's images | most images are crops of a region that other images share; the search missed most of the pairs ([../neu-photographs.md](../neu-photographs.md)) | no such rule | [Results on NEU-DET](../results-neu.md#the-overlapping-crops-that-the-first-search-found) |

## How the move is checked

`docs/provenance/moves.json` lists every moved file: its old and new path, its kind and its
SHA-256 before the move, and, for each runner, every line the move changed.

- **Runners.** Only paths changed. `HERE` points at the repository root, so every path the
  runner joins to it keeps its meaning, and one rule (`steeldefect_platform/provenance.py`)
  turned each old path into its new one. Two lines are declared: the H5-G runner's check of the
  frozen files opens H5's summary where it now is, because `groups.FROZEN` still names its old
  path; the simulator runner keeps the old path in the manifest's `declared_in`, a recorded
  value. `tests/test_provenance.py` undoes the edits on each runner, compares the result with the
  digest before the move, and replays the rule on it.
- **Records and protocols.** They moved with their bytes. A protocol may gain notes below its
  mark, never above.
- **Files that did not move.** A file that a record hashes stays as it was, even where its text
  cites an old path (`moves.json`, `stale_references`). One of them,
  `steeldefect_platform/drift.py`, already differed from its recorded digest before the move
  (PR #59).
- **Two files cite the README for what other pages hold**, and neither can change: the runner
  `run_simulator_neu.py`, whose text the provenance test compares with its digest, for the laptop,
  which [../quickstart.md](../quickstart.md#the-other-pipelines) describes (the pixel search took
  about 50 minutes on it, not the 30 announced there); and `steeldefect_perception/invented.py`,
  which H10's records hash, for the spectrum of DINOv2's vectors, which the README never gave and
  which is in [H8's protocol](h8-clustering-dinov2.md#representations), the loop's learning curve
  ([H6](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop)) and the AUROC of a defect
  that the head never saw ([H7](../monitoring.md#h7-two-novelty-scores)).
- **Records written before the move** name files by their old paths and hold the digests the
  files had then; the tests translate them through `moves.json`.
- **The move's own commit** is checked from the git history: it deleted the old paths, added the
  new ones, and changed nothing but the files `moves.json` lists: `.gitignore`, the two synthetic
  checks below, the tests and `conftest.py` that follow the new paths, and the provenance module
  with its test, so that the suite passes at that commit. The check finds the commit that added
  `moves.json` and needs its parent to be the base, so the move's pull request is merged with a
  merge commit, as every pull request here; a squash, or a rebase after `main` has moved, would
  make it fail for good.

In `moves.json`, `regenerable` marks the one record that may be written again (the exploratory
H5-by-group summary), and a document's `bytes_before` and `mark_before` give its length at the
move and whether it had its notes mark.

## Commands

```bash
python experiments/neu/run_loop_h6_neu.py --check   # the inputs' checks only
```

Twelve of these runners have a `--check` mode: those of H5-G, the two pilots, H6, H7, H8, H9, the
served model, the look-alike list, the reading by place, the measure of the drift check and H10.
Nine stop after the inputs' checks. The one of H9's pilot also fits the heads of H6's pilot again,
on the pool. H5-G's also computes H5 again, which scores H5's test images (72 of them are in the
simulator's test), and H8's computes H2 again on all 1,800 images: both are among the [reads of the
test images](../results-neu.md#reads-of-the-test-images).

The calibration and latency records under `results/neu/` are frozen: `tests/test_provenance.py`
fails if their bytes change. To check one again, write the new record elsewhere and compare:

```bash
python -m steeldefect_loop.h6_check --out OTHER/outputs_loop_h6_check.json
python -m steeldefect_loop.pilot_check --out OTHER/outputs_loop_pilot_check.json
python -m defect_clustering.analysis.h8_check --output OTHER/outputs_clustering_h8_check.json
python experiments/neu/run_serving_latency.py --model MODEL --output OTHER/latency.json
PYTHONPATH=experiments/neu python -m steeldefect_monitoring.check   # writes at the root
```

`h8_check.py` and the monitoring `check.py` did not change: their records hold their own
digests. Without `--output`, `h8_check` writes its record at the root. The monitoring check always
does, and it needs the runners' folder on `PYTHONPATH` to import the H5-G runner. A record left at
the root has the old path of a moved file, which the provenance test reports: delete it once it is
compared.

The served model's full rebuild (`run_serving_neu.py` without `--check`) runs from the serving
run's commit, `361d9bd`. On a commit that tracks its summary it stops before it rebuilds anything:
the summary exists, and with the summary moved away the checkout is no longer clean, which it also
refuses. From PR #59 on, its check against H6 would stop it as well: five platform modules changed,
and since the move H6's record names its runners where they no longer are. The rebuild at `361d9bd`
writes its summary at the root, where it stays when a later commit is checked out: delete it there
too.
