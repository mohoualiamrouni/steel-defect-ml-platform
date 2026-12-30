# Perception on NEU-DET: pre-registered protocol

Committed on 16 December 2026, with the analysis code (`protocol.py`) and its tests, before
any DINOv2 embedding of NEU-DET was computed. A change made after a result is marked
exploratory in the report, and the pre-registered analysis is reported as well.

## Hypothesis

**H5.** A frozen DINOv2 ViT-S/14 embedding, with a multinomial logistic head trained on 50
labeled images, gives a higher macro-F1 on NEU-DET than the frozen ImageNet EfficientNet-B0
embedding with the same head.

## Data

NEU-DET: 1,800 grey images of 200 × 200 pixels, 6 classes of 300, in the class folders and
the file order that `run_neu_p1p2.py` reads (its SHA-256 fingerprint of the files is recorded
with the results).

Split, per class, with seed 2026: 180 images to the pool, 60 to validation, 60 to test, so
1,080 / 360 / 360 (`protocol.neu_split`). The split is by image: NEU-DET has no coils, and the
coil simulator comes in a later PR. This protocol does not use the validation images; they
are kept for the choices of later PRs.

## Embeddings

- **DINOv2 ViT-S/14**: timm's `vit_small_patch14_dinov2.lvd142m`, Hugging Face revision
  `4610ca143709d58a633b6397a74412c2c3842454`, whose `model.safetensors` has SHA-256
  `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`; the file is checked
  against that digest before it is loaded. An image is converted to RGB (the grey channel
  repeated), resized to 224 × 224 (bicubic), normalised with the ImageNet mean and standard
  deviation; the embedding is the class token after the final norm (384 values), divided by
  its L2 norm.
- **EfficientNet-B0**: torchvision's `IMAGENET1K_V1` weights with their own transforms (resize
  to 256, centre crop of 224), global average pooling (1,280 values), divided by the L2 norm:
  the embedding `run_neu_p1p2.py` already uses.

Both are computed once, with the numerical libraries on one thread, and cached with a record
of the images, the weights and the environment.

## Head

`StandardScaler` fitted on the labeled images, then `LogisticRegression(C=1.0,
max_iter=5000)` (lbfgs, multinomial), the same for both embeddings. These settings are fixed
here, before any result; no choice uses the test images.

## Primary analysis

- **Labeled sets**: 20 simple random samples of 50 images from the pool, with seeds 0 to 19
  (`protocol.labeled_draws`). Both embeddings get the same 20 sets.
- **Metric**: macro-F1 over the 6 classes on the 360 test images (a class never predicted
  counts with an F1 of 0).
- **Estimate**: Δ̄, the mean over the 20 sets of macro-F1(DINOv2) − macro-F1(EfficientNet-B0).
- **Interval**: a two-way paired bootstrap with B = 2,000 and seed 2026. Each replicate
  resamples the 20 labeled sets and the 360 test images with replacement, and recomputes Δ̄
  from the stored predictions. The interval's bounds are the (B + 1)p-th of the B replicates
  for p = 0.025 and 0.975 (Davison and Hinkley 1997, ch. 5), as in the repository's other
  intervals. Both sources of variation enter it: which 50 images were labeled, and which
  images were tested. The design document asked for BCa where a metric is biased; BCa needs a
  jackknife over both sources at once, so the percentile interval of the two-way bootstrap,
  which tends to be wider, is used instead.
- **Criterion**: H5 holds if the lower bound of the 95 % interval of Δ̄ is above 0.

## Secondary analyses

They are reported and do not decide H5. If one were used to conclude, it would be corrected
with Holm's method.

1. **McNemar**: for each labeled set, an exact McNemar test on the test images (the images that
   one embedding classifies right and the other wrong). Reported: how many of the 20 sets favour
   each embedding at p < 0.05.
2. **Calibration of the DINOv2 head**: ECE over 15 equal-width bins of the top probability, and
   the multiclass Brier score, on the test images, before and after temperature scaling. The
   temperature is fitted inside the 50 labels: 5-fold cross-validation gives out-of-fold logits,
   and the temperature minimises their negative log-likelihood (images whose class is absent
   from their training fold are left out; with fewer than 10 usable images the temperature is 1).
   The head refitted on the 50 labels is then scaled by that temperature. Target: an ECE below
   0.05 after scaling, as the mean over the 20 sets, with a two-way bootstrap interval.
   The same numbers are reported for EfficientNet-B0. The ECE of a finite sample is biased
   upward, and its resampled values more so; its interval is therefore the basic one,
   2 × estimate − q (q the (B + 1)p-th replicates), as for the NMI gain of P2.
3. **Extraction time** of the 1,800 images with DINOv2 on the development machine (CPU, its
   default number of threads). Budget: under 10 minutes. Above it, a lower resolution is used,
   and the report says so.

## Reporting

The results go to `outputs_perception_neu_summary.json`, with the images' fingerprint, the
weights' digests and the environment, and to the README, whatever they are. The test images
are used once, for this report.

## Amendment, before any result

The analysis had computed nothing yet when the position embedding's resampling was fixed.
A check on 20 NEU-DET images, with no label and no head, had compared the DINOv2 embedding
with Hugging Face transformers' `Dinov2Model` (`facebook/dinov2-small`, revision
`ed25f3a31f01632728cabb09d1542f84ab7b0056`), the reference implementation, on the same
224 × 224 input. timm's loader resamples DINOv2's 37 × 37 position embedding to 16 × 16
with antialiasing: the class token differed from the reference's by a cosine of 0.974 to
0.990. The backbone now resamples it as the code of facebookresearch/dinov2 does (bicubic,
no antialiasing, a scale factor of (16 + 0.1) / 37). With that same interpolation in the
reference, the two embeddings are equal: the largest difference is 0. transformers 4.57.2
as installed resamples to the size 16 × 16 without the 0.1, which leaves a cosine of at
least 0.9963 with this embedding. Nothing else in the protocol changes.

## Notes after the run

- **The files moved (26/12/2026).** This protocol was `steeldefect_perception/PROTOCOL.md`. Its
  runner is now `experiments/neu/run_perception_neu.py` and its summary
  `results/neu/outputs_perception_neu_summary.json`. The text above is unchanged; the paths it
  cites are the old ones (`docs/protocols/README.md` maps them). In the runner only paths changed:
  `docs/provenance/moves.json` lists each edited line and `tests/test_provenance.py` replays them.
  The protocol had no notes before this one.
- **When it was pushed (added on 30 December 2026).** GitHub's activity log of the branch
  `feat/perception` gives the push of this protocol (commit `2d28345`) on 16 December 2026 at 11:52
  UTC, that of the run's code (`0e111fc`) at 12:56 and that of the results (`76acf9d`) at 13:52.
- **Where this is reported (added on 30 December 2026).** The README became a short page, which
  keeps the estimate and the interval, rounded, and the reading. What it said of these results
  moved, with its words and its numbers, to
  [results-neu.md](../results-neu.md#h5-dinov2-against-efficientnet-b0-on-a-split-by-image).
