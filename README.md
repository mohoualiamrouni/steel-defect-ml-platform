# SteelDefect: from a defect image to a decision on the coil

[![CI](https://github.com/mohoualiamrouni/steel-defect-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mohoualiamrouni/steel-defect-ml-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Steel strip is photographed as it leaves the mill, and each defect found can change what the coil is
worth. This repository builds the machine learning around such an inspection line. In a loop, a few
images are chosen and labeled, the classifier is trained again, and a gate decides whether the new
one replaces the one in use. A plan then cuts the coil, a check watches for change, and a file
gathers the facts behind a customer's complaint.

It runs on a laptop and in the CI. The platform's jobs are written for Databricks; the loop is not
one of them yet. The results come from public images of real steel, on simulated coils where needed.
With 17 labels, a classifier reaches a macro-F1 of 0.968 when the loop chooses 11 of them, 0.873
when chance does. Seven of the nine comparisons below had their criterion pushed before the run; the
failures are here too.

```mermaid
flowchart LR
  images["Images of<br>defects"] --> vectors["Frozen DINOv2:<br>one vector<br>per image"]
  vectors --> pick["TypiClust picks<br>typical images<br>to label"]
  vectors --> model["Classifier in use:<br>a calibrated head"]
  vectors --> drift["Drift check<br>on whole coils"]
  pick --> train["A new head<br>is trained"]
  train --> gate["Paired<br>A/B gate"]
  model <-- "replaced if the<br>new one is<br>shown better" --> gate
  model --> plan["Severity and<br>cutting plan"]
  model -.-> serve["ONNX API<br>(one exported)"]
  plan --> case["Case file of<br>a complaint"]
```

[Results](docs/results-neu.md) · [Protocols](docs/protocols/README.md) ·
[Quickstart](docs/quickstart.md) · [The loop](docs/inspection-loop.md#the-loop) ·
[Data contract](docs/data-contract.md) · [Monitoring](docs/monitoring.md) ·
[Serving](docs/serving.md) · [Model card](docs/model-card.md) · [Status and limits](docs/status.md)

## What was measured

On NEU-DET, 1,800 images of hot-rolled strip in six defect classes; in the last question, X-SDD or
CR7-DET, also public, stands for the line. Macro-F1 scores a classification, NMI a grouping and
AUROC a detection, each 1 at best. Intervals are at 95%, at 99.2% for the last question. *Holds*:
the criterion set before the run is met. *Not shown*: the interval covers the value to beat, which
shows neither a gain nor an equality. *Inconclusive*: it also covers the 0.03 that H8 asks for.

| Question | Answer | Verdict |
|---|---|---|
| Does it pay to choose the images to label? | In the loop, on DINOv2, at 17 labels, one of each class and 11 chosen: macro-F1 0.968 when TypiClust chooses, 0.873 when chance does, +0.095 [+0.066, +0.132]; at 50 labels, +0.017 [+0.005, +0.031]. In an earlier trial, on EfficientNet-B0, at 100 labels: 0.907 against 0.940, no interval | holds in the loop ([H6](docs/results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop)), no gain at 100 labels ([P1](docs/results-neu.md#p1-and-p2-active-learning-and-feature-fusion)) |
| What do the loop's labels bring to the cutting plan? | The worth of a simulated coil, in m² of quality A, the best, with each run's last classifier in use against its first, taught by 6 labels: +1.76 [+1.23, +2.28], or 0.14%. Had every coil an unforeseen stretch where any defect means scrap: -0.49 [-0.82, -0.15], described, not tested. More area is expected to miss its promised quality: 8.9 m² against 5.8, and 9.5 with the true classes | holds ([H9](docs/results-neu.md#h9-what-the-loops-labels-are-worth-to-a-cutting-plan)), as the simulator made likely |
| Does DINOv2 beat EfficientNet-B0 at 50 labels? | In macro-F1, with split and interval by image: +0.030 [+0.014, +0.047]; with both by group of near-duplicates, as known then: +0.016 [-0.001, +0.038] | holds ([H5](docs/results-neu.md#h5-dinov2-against-efficientnet-b0-on-a-split-by-image)), then not shown ([H5-G](docs/results-neu.md#h5-g-the-same-on-a-split-by-near-duplicate-group)) |
| Do shape and texture measures, added to the network's, group the images better by defect? | In NMI, each image counted: +0.005 [-0.017, +0.014] with EfficientNet-B0, -0.001 [-0.017, +0.022] with DINOv2. Each group of near-duplicates counted once, with DINOv2: +0.081 [-0.074, +0.092] | not met ([P2](docs/results-neu.md#p1-and-p2-active-learning-and-feature-fusion)), then inconclusive ([H8](docs/results-neu.md#h8-morphology-fused-with-dinov2)) |
| Does the distance to known images tell an unknown defect better than the classifier's confidence? | AUROC 0.939 against 0.963: -0.024 [-0.057, +0.011] | not shown ([H7](docs/monitoring.md#h7-two-novelty-scores)) |
| Can other public sets' images of a defect name it on a line that never labeled it? | X-SDD's scratches: 99% are named, while one usual defect in ten, on average, takes the name by mistake (slag inclusions: 32%). Its oxide scale, 71%, but NEU-DET's images of two other defects name it as well. CR7-DET's scratches, 65% [48%, 81%]: not shown to pass half, the bar. Its pits and both sets' inclusions, 2 to 7%. In five cases, three labels of the line's own do better | worth using in one case of six, before a first coil shows the defect ([H10](docs/strip-sets.md#h10-would-their-images-have-named-a-defect-that-a-line-never-labelled)) |

Three findings:

- **NEU-DET is 1,800 crops of 491 photographs at most.** Draw one image in five at random for a
  test, and 84% of those drawn show steel that a training image shows too. This was found after the
  runs on NEU-DET: their scores may be too high, their intervals likely too narrow. H6 and H5-G,
  read again [by place of steel](docs/protocols/by-place.md) (exploratory), keep their verdicts, but
  at 50 labels H6's gain is not shown on steel that no label shows. The
  [group of each image](docs/neu-photographs.md) is here, to split by.
- **A drift test must shuffle whole coils, not images.** On simulated coils where nothing had
  changed, shuffling images raised an alarm every time, and shuffling coils 4 to 6% of the time, for
  5% intended. But that test misses most of the cases where a new class of defect makes a tenth of
  the images ([monitoring](docs/monitoring.md)).
- **The gate is slower than the learning.** On its own 188 labeled images, it often keeps a
  classifier that the 360 test images would have replaced
  ([the loop's experiment](docs/results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop)).

## What is real, and what is not

| Real | Simulated or generated |
|---|---|
| the images and labels of NEU-DET, X-SDD and CR7-DET; the boxes of the first and the last | the coils, the place of each image on them, the severities, prices, customers and complaints |
| the overlaps between crops; the serving times | the annotator, who gives NEU-DET's own labels; the vectors of the demo below; the data of the other pipelines |

No plant data is used, and nothing ran in a plant. Of the 17 tasks of the Databricks bundle, 6 are
stand-in notebooks; the CI runs 8 others on a local Spark, none deployed, and not the 3 of the
self-supervised encoder.

## Try it

From the root of a clone, in a virtual environment of Python 3.12:

```bash
pip install torch torchvision --no-deps --index-url https://download.pytorch.org/whl/cpu -c requirements-lock.txt
pip install -r requirements.txt -c requirements-lock.txt
python -m steeldefect_loop outputs/demo
python -m steeldefect_decision outputs/demo --cut-cost 10 --grid 40 10 --run-id champion
python -m steeldefect_decision.case outputs/demo --run champion --coil sim-pool-0007 --x 1000.06 --y 1.05
```

The folder `outputs/demo` must be new or empty. On a laptop, the loop takes a minute and a half, on
synthetic vectors in place of DINOv2's, and the cutting plans 50 seconds. The loop's `FAIL` lines
are criteria of its gate, not errors. The last command takes a complaint about a place on a coil, in
meters along and across it. It prints, in the order of an
[8D report](docs/inspection-loop.md#the-case-file-of-a-complaint), which piece that was, what the
inspection recorded there, what else was sold, and why the plan promised that quality. Here, piece
17 was sold as B: its chance of A was 0.065, of B or better 0.953, and the plan asks for 0.9. It
gives facts, each with its source, and no cause.

Real images, the other pipelines, the tests, the notebooks:
[docs/quickstart.md](docs/quickstart.md).

## How it is built

| Part | What it does | Code |
|---|---|---|
| Inspection loop | annotation, [TypiClust](docs/inspection-loop.md#the-loop) (Hacohen et al., 2022), training, gate, promotions, on SQLite or Delta | `steeldefect_loop/` |
| Perception | frozen DINOv2 ViT-S/14 (PyTorch), logistic head (scikit-learn), temperature | `steeldefect_perception/` |
| Promotion gate | paired test of two models on a fixed set of images; without proof, the old one stays | `steeldefect_active_learning/ab_testing/` |
| Cutting decision | from class probabilities to severities (XGBoost) to a plan of cross and lengthwise cuts; the case file of a complaint, and a draft for the quality team | `steeldefect_decision/`, `datamining/` |
| Monitoring | drift test (MMD) that shuffles coils, novelty scores | `steeldefect_monitoring/` |
| Serving | ONNX Runtime, FastAPI, batch mode, Docker; on a laptop CPU, 41 ms an image, 65 ms through the API | `steeldefect_serving/` |
| Platform | data contract, schemas, stores, MLflow registry, Databricks bundle | `steeldefect_platform/`, `databricks.yml` |
| Simulator | near-duplicate search, frozen split, coils | `steeldefect_simulator/` |
| Stand-alone pipelines | active learning, defect regrouping, self-supervised encoder, coil flatness | `steeldefect_active_learning/`, `defect_clustering/`, `steeldefect_ssl/`, `flatness_clustering/` |
| Experiments | the runs behind the results, and their summaries | `experiments/`, `results/` |

The loop, the gate, the drift check and the cutting plans exchange rows under one
[data contract](docs/data-contract.md), and `contract.violations(store)` lists what breaks it, such
as an image that both trains and judges a model.

## How the results are checked

- A [protocol](docs/protocols/README.md) is pushed before the run it governs, with its criterion; P1
  and P2 had none. From H6 on, the runner of each hypothesis checks that, and refuses to start if an
  earlier run left its results.
- [Every read of the test images](docs/results-neu.md#reads-of-the-test-images) is listed, with or
  without a protocol.
- A test compares the results on this page with the runs' tracked summaries.
- The CI runs more than 3,000 tests, the Spark jobs and the container.

## Limits

- The images were cut around a defect that a person had found: what a detector would miss on a whole
  strip is not counted here. All the scores but the last question's come from one dataset.
- What a label or a plan is worth depends on a simulator whose severities and prices were set by
  hand.
- The served model, which is not distributed, gives a class to any image, steel or not.

## License

The code is under the [MIT License](LICENSE). NEU-DET has no published license: none of its images
is here, and its authors' [three papers](docs/results-neu.md#the-dataset) are to be cited. One
figure of [docs/strip-sets.md](docs/strip-sets.md) shows photographs of CR7-DET, under CC BY 4.0.
