# Model card: the served perception model (NEU-DET)

What `steeldefect_serving` serves when `experiments/neu/run_serving_neu.py` packages it from NEU-DET, under the
protocol `docs/protocols/serving.md`. The numbers come from
`results/neu/outputs_serving_neu_summary.json`, `results/neu/outputs_serving_latency_win-arm64.json`,
`results/neu/outputs_serving_latency_win-amd64.json` (emulated x64), H6's `results/neu/outputs_loop_h6_neu_summary.json`
(calibration) and the CI job `docker` (the container). The model folder itself is not
distributed: its backbone derives from the DINOv2 weights, and its head is
fitted on NEU-DET's labels.

## Model

- **Backbone.** DINOv2 ViT-S/14: timm's `vit_small_patch14_dinov2.lvd142m` at a pinned revision,
  its weights checked by SHA-256. It is frozen and reads 224 x 224 inputs; its output is the
  class token after the final norm, L2-normalised, 384 values. ONNX, opset 18, one file of
  86.6 MB.
- **Head.** A StandardScaler, then a multinomial logistic regression (C = 1) on the embedding.
  The probabilities are softmax(logits / T), with T = 0.860 fitted by 5-fold cross-validation
  within the head's own labels.
- **Provenance.** Version 2 of H6's run "TypiClust, seed 0": the champion the loop's A/B gate
  left in service. It was trained on 17 labeled NEU-DET pool images (one per class, then 11
  picked by TypiClust), so all six classes are seen.
- **Model id.** `43687779fa0869dc`, content-addressed: both files' digests, the preprocessing
  and the class names.

## Intended use

Classify grey steel-surface images like NEU-DET's (200 x 200, 8-bit; BMP, PNG or JPEG) into
crazing, inclusion, patches, pitted_surface, rolled-in_scale and scratches, through the local
API or the batch mode, on a CPU. It is not for inspection at line rate (the design document's
non-goal), and it was not validated on any plant's images.

## Evaluation

No new test read. In H6's single read of its 360 test images (208 near-duplicate groups and
lone images), this head's macro-F1 is 0.9724. That ranks it 13th of the 20 TypiClust runs' last
champions, which range from 0.8299 to 0.9917 (mean 0.9700).

The gate kept this head over the run's three later challengers, all of which scored higher on
the same test: 0.9888 (version 3, 28 labels), 0.9806 (version 4) and 0.9862 (version 5). This is
H6's finding about the gate: on its 188 images, it keeps a champion longer than the test would.
Picking a head by these numbers would select on the test set. None was picked: the rule (seed
0's champion) was fixed before the export.

The calibration of this head was not measured. For reference, H6 measured the TypiClust heads at
17 labels on average: ECE 0.035, Brier score 0.052.

## Parity

On the 1,080 pool images (no test image), every criterion fixed in advance passed:

| Check | Criterion | Measured |
|---|---|---|
| Embeddings, ONNX Runtime against PyTorch | largest difference < 1e-4 | 1.5e-6 (mean 1.2e-7) |
| The head's graph against `predict_proba` | largest difference < 1e-6 | 1.0e-15 |
| Classes end to end | differ only at near ties | agree on 1,080 of 1,080 |
| The served path against the DINOv2 cache the head was trained on | largest difference < 1e-4, same class | 1.5e-6, 1,080 of 1,080 |

PyTorch's embeddings computed in that run equal the cache's rows bit for bit, and the runtime's
preprocessing equals the training path's bit for bit on all 1,080 images. Where the model is
loaded, its four reference images must reproduce the packaged values; in the CI's container
(Linux x64), the stand-in model's reproduced them within 7.3e-7.

## Latency

Measured on the laptop the repository is developed on: a Snapdragon X1E80100 with 12 cores,
on mains power. The interpreter is a native ARM64 CPython 3.13, with the lock's versions of ONNX
Runtime (1.32), Pillow and FastAPI. ONNX Runtime ran with 12 intra-op threads and no
spin-waiting.

| Cell | Median | 90th percentile |
|---|---|---|
| One image, backbone and head | 41 ms | 49 ms |
| 32 images | 1.25 s (25.6 images/s) | 1.34 s |
| One image, one intra-op thread | 176 ms | 192 ms |
| Decoding and preprocessing, NEU-DET JPEG (200 x 200) | 1.0 ms | 1.5 ms |
| Decoding and preprocessing, 2-megapixel JPEG | 22.5 ms | 25.4 ms |
| HTTP over loopback, 1 client, one image per request | 65 ms (15.1 images/s) | 89 ms |
| HTTP over loopback, 4 clients | 178 ms (22.3 images/s) | 195 ms |
| Cold start (digests, sessions, reference images) | 0.61 s | |

The server's peak working set was 357 MB. A process that ran batches of 32 reached 1.29 GB.

In the lock's x64 environment, emulated on this ARM64 processor, ONNX Runtime and PyTorch were
timed in alternation, with the same 12 threads. For one image, ONNX Runtime took 109 ms and
PyTorch 113 ms. For 32 images, ONNX Runtime took 1.80 s and PyTorch 1.60 s. These are emulated
numbers, not the served path's. Nothing here is a line-rate claim.

## Limitations

- **No out-of-distribution detection.** Any image gets one of the six classes. The monitoring study
  compared two novelty scores, the distance to the nearest training embedding and the maximum softmax
  probability, on heads of its own, each fitted without one of NEU-DET's classes, and did not show
  either to be better (H7, [protocols/h7-monitoring.md](protocols/h7-monitoring.md)). The service
  computes no distance. The `confidence` it returns is this head's maximum softmax probability, after
  the temperature; no threshold on it was validated.
- **Few labels, one dataset.** The head saw 17 labels. NEU-DET is mostly overlapping crops: 1,586 of
  its 1,800 images show a place that another one shows ([neu-photographs.md](neu-photographs.md)).
  H6's test shares with the pool none of the near-duplicate groups that the simulator's search had
  found. Still, 30 of its 360 images are of a place that one of these 17 shows, and 3 of them show
  part of the same steel: the scores above may be higher than on new steel.
- **Preprocessing as in training.** Images go through Pillow's `convert("RGB")`: an alpha channel
  is dropped and EXIF orientation is not applied. 16-bit, 32-bit and float images are refused.

## Licences

- **Backbone.** The DINOv2 weights are under the Apache License 2.0. `backbone.onnx` is a
  modified form of them: the position embedding resampled, the classifier left out, an L2
  normalisation appended, and the whole converted to ONNX. The model folder carries the licence
  and a notice of these changes.
- **Head.** It is fitted on NEU-DET's labels, which have no published licence, and it is not
  redistributed (see [results-neu.md](results-neu.md#the-dataset)).
- **Code.** MIT.
