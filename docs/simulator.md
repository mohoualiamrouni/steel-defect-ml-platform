# Coil simulator: declared parameters

Written on 16 December 2026, with the code (`neardup.py`, `split.py`, `coils.py`,
`manifest.py`) and its tests, before the manifest was first built from NEU-DET. What was
looked at before, and why the near-duplicate rule is not the one the design document
proposed, is in *Before the rules were fixed* below. A change made after the manifest is
built is recorded here as an amendment, with its reason.

**The rules of the sections *Near-duplicates* and *Split*, and the filling of the coils,
failed on NEU-DET and are replaced by Amendment 1, at the end.** They are kept as they were
committed.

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

## Amendment 1: the declared near-duplicate rule failed

Written on 16 December 2026, after the declared search had run on NEU-DET and before the
amended search ran; no manifest had been built.

**What the declared rule gave.** The 180° null reached a peak of 0.9954, so the threshold
was 1.00, and 23 pairs met it: crops whose shared region is identical to the last bit of
single precision. The rule was meant to find every overlapping crop; it found almost none.

**Why it failed.** Its null assumed that no image of NEU-DET is another turned by 180°. That
is false: the highest null peaks all come from `inclusion_1` to `inclusion_10`, which match
each other turned by 180° over regions of up to 164 × 198 pixels (`inclusion_1` against
`inclusion_10` turned: 0.9945). The dataset holds turned copies, so a null built by turning
images contains copies. Two more facts came out of the same search:

- NEU-DET is made mostly of overlapping crops. At a peak of 0.98, 1,519 pairs link 1,280 of
  the 1,800 images into 301 groups, the largest of 113 images; 235 of the 300 crazing
  images, 277 of the 300 pitted_surface images. Every class is concerned. The rule of the
  *Split* section, every image with a near-duplicate in the pool, cannot hold: a class has
  180 pool places.
- Most peaks between 0.90 and 0.97 were found at shifts that leave a strip less than 100
  pixels wide (for inclusion, 1,153 of the 1,262 peaks in [0.90, 0.93)), in the smooth
  classes (inclusion, pitted_surface): a 50-pixel strip of a smooth texture correlates by
  chance. One pair of two classes is identical over 96 × 152 pixels (`inclusion_272` and
  `scratches_69`).

A calibration of true overlaps was also run: two overlapping crops (160 × 160 pixels,
sharing 140 × 130) of each of 600 images, each encoded again in JPEG with the image's own
quantisation tables, as two crops of one strip image compressed apart. Their correlation was
0.969 at the lowest (scratches), and its 1st percentile 0.974 at the lowest (rolled-in_scale).

**The amended rule**, fixed before its results were seen:

- *Overlap.* At least 100 × 100 pixels (each side at least 100): no thin strip.
- *Symmetries.* The second image of a pair is also taken under each of the seven other
  symmetries of the square (turned by 90°, 180°, 270°, mirrored about either axis or either
  diagonal). Every pair is searched as it is; the pairs of one class under the seven
  symmetries. Turned or mirrored copies across two classes are not searched.
- *Null.* The second image of every pair of one class is replaced by a phase-randomised
  surrogate (Theiler et al. 1992): the same Fourier amplitudes, hence the same smoothness,
  and random phases, hence no region in common with any image. Unlike a turned image, a
  surrogate cannot be a copy. `τ_null` is the smallest hundredth above the largest of these
  269,100 null peaks.
- *Power.* Every image gives a true overlap as above (`neardup.overlap_calibration`);
  `τ_power` is the largest hundredth at or below the smallest per-class 1st percentile of
  their correlations (the (n + 1)p-th smallest, as the repository's other quantiles).
- *Threshold.* `τ = min(τ_null, τ_power)`. Missing a true overlap leaks a test image into
  the training images; grouping two distinct images only makes the split more cautious.
  Both values are reported.
- *Groups.* The connected components of the pairs at or above τ, under any symmetry.

**The amended split.** A group never spans two subsets: groups, not images, are assigned.
The groups are taken from the largest down (ties in a random order, seed 2026). Each goes to
a subset where none of its classes exceeds its target (180 / 60 / 60 images per class),
drawn with a probability proportional to the room the subset has left for the group's
images; a group that fits nowhere goes where it exceeds the targets least (ties: pool, A/B
slice, test). The counts per class and subset are recorded; with large groups they can
differ from 180 / 60 / 60. The perception's split, which is by image, is not reused: it puts
overlapping crops on both sides.

**The amended coils.** The images of one group are crops of one region of a strip: they sit
on one coil, within 0.1 m of the group's position in each direction (the physical size of a
NEU-DET crop is not published; 0.1 m is declared). A coil is filled with whole groups: in the
pool and the test, after drawing its mixture `p ~ Dirichlet(α, …, α)`, it takes groups one at
a time (a class drawn from `p` among the classes that still have groups, a group counted
under its most frequent class, then one of that class's groups at random) until it holds at
least 20 images; the subset's last coil takes the groups left. The A/B slice has one coil
per group, and the slice scored by the A/B gate holds one image per coil, drawn at random
(seed 2026): two crops of one region are not independent units. The other images of an A/B
group stay on its coil, in no training set and no slice.

## Amendment 2: the surrogate null let chance in; links by target and decoy

Written on 17 December 2026, after the amended search had run and its threshold had been
seen, and before any manifest was built or any model was scored on a split: the choice below
could not favour a result.

**What Amendment 1 gave.** The surrogate null peaked at 0.9193, so `τ_null` = 0.92; the true
overlaps gave `τ_power` = 0.97 (1st percentiles from 0.974, rolled-in_scale, to 0.993,
patches). So τ = 0.92: 8,882 links, 1,889 of them between two classes, and one group of 628
images. That group fits no subset, so the split fell short in three classes (pitted_surface:
31 A/B and 33 test images instead of 60).

**Why.** A phase-randomised surrogate keeps the smoothness of an image, not its structure:
two real textures of one class correlate by chance more than an image and a surrogate. The
search measured it. Mirrored images make a null of real textures: NEU-DET holds no mirrored
copy (no mirror pair reaches 0.99, where the rotations give 188 pairs, 154 of them turned by
90°). With the four mirror symmetries as decoys, the estimated share of chance links among
the same-class links found as they are is 0.40 at 0.92, 0.20 at 0.95, 0.11 at 0.96, 0.033 at
0.97, 0.003 at 0.98 (the cross-class pairs, another decoy of lower texture similarity, give
0.135, 0.045, 0.019, 0.007, 0.001). The rule of Amendment 1 assumed the surrogate null was a
fair null; it is not.

**The rule now** (the target-decoy method of Elias and Gygi, Nature Methods 2007):

- *Targets and decoys.* Links come from the identity (crops that overlap) and from the three
  rotations (turned copies). The four mirror symmetries are decoys only.
- *Threshold per family.* For the identity, and for the rotations together, τ is the
  smallest hundredth from 0.90 up at which the estimated false discovery rate is at most
  0.05: the mean number of same-class decoy pairs at or above τ, times the number of
  symmetries of the family, over the number of the family's same-class links at or above τ.
- *Power.* The share of true overlaps (the JPEG calibration) at or above the identity's τ
  is reported per class.
- The outcomes of the declared rule and of Amendment 1 are kept in the manifest's record.

## Notes after the run

- **The file moved (26/12/2026).** This declaration was `steeldefect_simulator/SIMULATOR.md`. Its
  runner is now `experiments/neu/run_simulator_neu.py` and its summary
  `results/neu/outputs_simulator_neu_summary.json`; the manifest stays in
  `steeldefect_simulator/manifest/`. The text above is unchanged. `neu_manifest.json` keeps the old
  path in `declared_in`: H6, H8 and the pilot record that file's SHA-256, and the runner still
  writes the same value, so a rebuild gives the same bytes. In the runner only paths changed:
  `docs/provenance/moves.json` lists each edited line and `tests/test_provenance.py` replays them.
- **The analysis that permutes the bases (27/12/2026).** It comes with the pilot of the cutting
  regret, after the pull request that adds the regret's computation (`docs/inspection-loop.md`).
- **Its result (28/12/2026).** The declared order of the bases is among those that make the class
  worth the most to a cutting plan: one of 50 other orders gives a larger gain, and their median
  gives 60% of the declared one's. It is in the pilot's plan, item 9 of the Results
  ([h9-pilot.md](protocols/h9-pilot.md#results)).
- **The search missed most of the pairs of crops that overlap (added on 30 December 2026).** A
  second search, on the grain of the steel and down to overlaps of about 1,000 pixels, links 3,680
  pairs of images. This one had linked 1,151 of them. It had not tried the shift of 2,048 others,
  crops of one photograph that share a band less than 100 pixels wide; 474 show one place under two
  lights; and 7 share 100 × 100 pixels or more and fell just under its threshold of 0.97, all seven
  across the split. It had linked 97 pairs more: 91 of these join two places, all in its largest
  group, and 6 are of one place, but not at the shift that it gave. A group of the manifest is thus
  not a place of steel. The pool's 589 groups are 344 places, the A/B slice's 188 are 140, the
  test's 208 are 147; 255 of the 360 images of the test are of a place that the pool shows; and the
  layouts put linked images on two coils (538 pairs of the pool at α = 1). The manifest stays as it
  is, since the published runs read it and record its digest. The places, and the groups that a
  split should keep whole, are in a list of their own: [neu-photographs.md](neu-photographs.md).
