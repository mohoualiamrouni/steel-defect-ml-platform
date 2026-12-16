# Coil simulator: declared parameters

Written on 16 December 2026, with the code (`neardup.py`, `split.py`, `coils.py`,
`manifest.py`) and its tests, before the manifest was first built from NEU-DET. What was
looked at before, and why the near-duplicate rule is not the one the design document
proposed, is in *Before the rules were fixed* below. A change made after the manifest is
built is recorded here as an amendment, with its reason.

The images and their labels are real (NEU-DET); the coils, the positions on them, the true
severity, the scrap bands and the flatness are simulated. Every row the simulator writes says
so: `neu-det-v1+sim-coil-v1`, and `synthetic-cal-v1` for the flatness profiles. Conclusions
drawn from these coils hold under this simulator; they are not facts about a plant.

## What the simulator must do

The two criteria of the design document, fixed before any result:

1. **Same outputs at equal seed.** Two builds with the same seed write the same manifest,
   byte for byte, and the same contract rows (same checksums).
2. **No coil in two subsets.** Every coil's images belong to one subset: pool, A/B slice or
   test.

## Near-duplicates

Two images are near-duplicates when, at some shift that leaves an overlap of at least 10,000
pixels (a quarter of an image, each side at least 50 pixels), the Pearson correlation of
their overlapping grey levels reaches the threshold τ. Every pair of the 1,800 images is
searched at every allowed shift (`neardup.peak_correlations`).

τ is set by a null, before the pairs are looked at: the same search between every two images
of one class, one of them turned by 180° (which keeps the texture and its orientation, and
shares no region with the other). τ is the smallest hundredth above the largest of these
269,100 null peaks (`neardup.threshold_from_null`).

Near-duplicate groups are the connected components of the pairs at or above τ.

## Split

Per class: 180 images in the pool, 60 in the A/B slice, 60 in the test (1,080 / 360 / 360).

1. Start from the perception's split (`steeldefect_perception.protocol.neu_split`, seed
   2026), so that the numbers of H5 keep their meaning; its 360 validation images, which H5
   did not use, become the A/B slice.
2. Every image that has a near-duplicate goes to the pool. The A/B gate and the final test
   treat their images as independent units; an image with a near-duplicate is not
   independent of it, wherever the other one is.
3. Each image so moved takes the place of a pool image of its class that has no
   near-duplicate, drawn at random (seed 2026) among those no swap has moved yet. Counts per
   class and subset do not change. If a class had more images with a near-duplicate than
   its 180 pool places, the build stops: the rule cannot hold.

## Coils

- **Subsets into coils.** The pool and the test are cut into coils of 20 images (54 and 18
  coils); the A/B slice into 360 coils of one image (the A/B gate counts coils as its
  independent units). A coil never holds images of two subsets: each subset is cut on its own.
- **Each coil** draws its length, uniform in [500, 1,500] m, and width, uniform in [1, 2] m
  (the ranges of `datamining/data/generate_synthetic_coils.py`); a steel grade and a customer
  from the flatness generator's lists; a flatness pattern, uniform over the generator's 14
  classes, and the seed of its profile (150 × 2,000 points, generated again on demand by
  `coils.flatness_profile`); whether it has a scrap band (probability 0.15) and the band's
  length, uniform in [8, 25] m. These draws do not depend on α: the coils of the three
  layouts are the same coils, with other images.
- **Class mixture.** In the pool and the test, each coil draws `p ~ Dirichlet(α, …, α)` over
  the six classes, then takes its 20 images one at a time: a class drawn with probabilities
  `p` among the classes the subset still has images of, then one of that class's images,
  without replacement. **α ∈ {0.1, 1, 10}**, one layout each. A large α gives coils close to
  the subset's mix; a small one, coils of one or two classes. The last coils take what is
  left; the realised concentration is reported. The A/B slice puts its images in a random
  order, one per coil, the same for every α.
- **Positions.** On its coil, each class is placed by the pattern of
  `generate_synthetic_coils.py`: inclusion and pitted_surface in Gaussian clusters (as its
  inclusion and pit), the other four uniformly (as its scale and scratch, and its default).
- **Scrap band.** A coil with a band centres it on one of its images, drawn at random. Every
  image inside has a true severity of `max(rule, U(0.65, 0.85))`. The generator of
  `generate_synthetic_coils.py` promotes the two defects nearest a band that holds fewer
  than two; on coils of 20 images over 500 to 1,500 m, those can lie tens of metres away,
  which no band would cover, so the band is centred on an image instead.

## True severity

`severity = clip(base(class) × (0.5 + 0.8 × area) + noise + outlier, 0, 1)`, the rule of
`generate_synthetic_coils.py`, drawn once per image whatever the layout:

- `area` is the union of the image's annotated boxes over its 200 × 200 pixels (boxes
  overlap; boxes that name another class count too, being drawn defects);
- `noise ~ N(0, 0.04)`; `outlier ~ U(0.10, 0.25)` with probability 0.05, else 0;
- bases, fixed by hand: inclusion 0.35, pitted_surface 0.30, rolled-in_scale 0.45 and
  scratches 0.40 take the bases of the same defects in `generate_synthetic_coils.py`
  (inclusion, pit, scale, scratch); crazing 0.60, a network of surface cracks, sits above
  scale and below an edge crack (0.80); patches 0.25, a defect of appearance, sits with a
  stain (0.20) and orange peel (0.25).

What a severity model learns from these coils is this rule. The analysis that permutes the
bases belongs to the regret PR; `coils.severity_rule` takes other bases for it.

## Seeds and identifiers

- One seed, 2026; separate streams of random numbers for the severity, the coils, and each
  subset's layout, so that one never shifts another's draws.
- `image_id` is `neu-` and the rank of the image's SHA-256 (ties by file name), and the
  store's `image_uri` is `sha256:<digest>`: neither tells the class. The class sits in the
  manifest, which only the oracle and the evaluation read.
- The three layouts are stored in the manifest, not drawn again: a later run reads the same
  coils whatever its NumPy version.

## Before the rules were fixed

Looked at on 16 December 2026, without any result of the loop (there is none yet):

- The repository's 1,800 images are byte for byte those of a public copy of NEU-DET that has
  an annotation file per image; no box lies outside its image; 188 boxes, in 123 images,
  name another class than the image's folder.
- Two files are identical: `patches/patches_101.jpg` and `patches/patches_105.jpg`.
- The design document proposed near-duplicates by cosine similarity of the embeddings. On
  NEU-DET this does not separate copies from textures. The DINOv2 cosine between an image
  and its JPEG re-encoding (quality 75) is 0.966 at the median and 0.83 at the lowest;
  between an image and its crop shifted by 8 pixels, 0.967 and 0.79. Between two different
  images of one class it reaches 0.943 at the 99.9th percentile, and an image's nearest
  neighbour is at 0.923 at the median. A cosine threshold either misses copies or groups
  whole classes.
- Among the 141 pairs above a cosine of 0.95, the peak pixel correlation over the shifts
  that leave at least 100 × 100 pixels was 0.89 at the median for cosines in [0.95, 0.96),
  and at least 0.975 for each of the 20 pairs above 0.97; sixty random pairs of one class,
  below a cosine of 0.9, peaked at 0.39 at the median and 0.955 at most. Pairs such as
  `pitted_surface_202` and `pitted_surface_204` correlate at 1.000 at some shift: NEU-DET
  holds overlapping crops of the same strip images.

Hence the rule above: pixels, all pairs, a threshold from a null.
