# The photographs behind NEU-DET's images

NEU-DET is 1,800 images of 200 × 200 pixels, 300 for each of six names of defects. They are crops of
larger photographs, and the set does not say which crops go together. This page says it, from the
pixels alone. There is no model here and no score.

It matters because every score on real images in this repository, but those of
[H10](protocols/h10-outside-names.md), comes from NEU-DET, and because the first search for its
overlapping crops, on which the split of the coil simulator rests, had missed most of the pairs.

## What was found

**The 1,800 images come from 491 photographs at most, which show 460 places of steel at most.**

| Name | Images | Photographs | Places | Groups | Images of the largest group |
|---|---|---|---|---|---|
| crazing | 300 | 106 | 106 | 106 | 12 |
| inclusion | 300 | 78 | 58 | 54 | 117 |
| patches | 300 | 123 | 123 | 123 | 9 |
| pitted_surface | 300 | 32 | 26 | 19 | 130 |
| rolled-in_scale | 300 | 126 | 126 | 126 | 10 |
| scratches | 300 | 28 | 23 | 23 | 47 |

- A *photograph* is made of the crops that share pixels, directly or through others.
- A *place* is made of the crops that show the same steel, directly or through others: in one
  photograph, or in several that were taken under different lights.
- A *group* is what must stay on one side of a split: a place, or several that have marks in common,
  on steel that may not be the same ([below](#how-sure-it-is)). There are 449 at most.

`inclusion` 259 and 268 with `scratches` 66 and 67 are one place, and so are `inclusion` 272, 273
and 275 with `scratches` 69 and 70: two places have two names, so the photographs, the places and
the groups of the table add up to two more than their totals.

**Draw one image in five at random for a test: 84% of the test images then show steel that an image
left to learn from shows too**, and 86% are of a place that the others show.

So **split NEU-DET by group, not by image**. The group of each image is in
`steeldefect_perception/manifest/neu_det.csv`, with its place, its photograph, the row and the
column where it was cut and the quarter turns that put it back. The 3,680 pairs that show one steel
are in `neu_det_links.csv`, beside it. Only file names, digests and numbers are tracked, no pixel.

```python
import csv

with open("steeldefect_perception/manifest/neu_det.csv", encoding="utf-8", newline="") as fh:
    group = {r["file"]: r["group"] for r in csv.DictReader(fh)}
# scikit-learn: StratifiedGroupKFold(5).split(files, names, groups=[group[f] for f in files])
```

The folds are not equal: the largest groups hold 130 images and 117.

## How sure it is

Every pair of images was tried, the second one as it is and after one, two and three quarter turns:
1,619,100 pairs, four times. Two images of one name are compared at every shift, along the rows and
the columns, that leaves about 1,000 pixels in common or more, and two of different names at every
second one. What is compared is the grain of the steel, its finest marks, and not the grey levels,
which the light changes. Two images are linked when two conditions hold.

**1. One shift explains them much better than any other.** The evidence for the best shift ([how it
is measured](strip-sets.md#how-the-pairs-were-found-and-how-sure-they-are)) must lead by 200 that
for every shift more than 8 pixels away, along the rows or the columns. Mirrored copies say what
chance gives, since no photograph here is a mirror image of another:

| Lead, from | Pairs, as they are or turned | Pairs with a mirrored copy, four ways |
|---|---|---|
| 100 | 3,836 | 18 |
| 150 | 3,757 | 1 |
| 200 | 3,713 | 0 |
| 250 | 3,684 | 0 |
| 300 | 3,665 | 0 |

The level of 200 is the first multiple of 50 that no mirrored pair reaches; the strongest one leads
by 164.

**2. The grains are one.** At that shift they must correlate at 0.5 or more, as for the strip sets.
Of the 3,713 pairs that meet the first condition, 3,680 do. The level matters little: any other from
0.4 to 0.7 would give 458 to 464 places.

The 33 pairs left are not chance either, but their grains are not alike:

- **In 7 pairs, the light has changed the grain, or burnt it white.** Other links put the two crops
  of each at one place, at the very shift that the pair gives, to the pixel.
- **In the 26 others, some marks agree, pits most often, or a faint pattern, and the rest does
  not.** They are between photographs of `pitted_surface` or of `inclusion` that no link joins, 13
  pairs of photographs. If these showed one steel, 107 pairs of their crops would share a quarter of
  their pixels or more; 23 of them have the lead of a link. Between two photographs that links join,
  all such pairs have it, 315 of 315. And in one case the marks put a crop, `pitted_surface` 226, at
  two places of one photograph, 182 rows apart. So marks in common do not prove one steel. What made
  them is not known from the pixels: a roll, for one, prints its marks again at each turn.

No count of this page takes these 26 pairs for one steel. But a model could know such marks again,
so the two images of each pair are in one group.

**One photograph, or two?** Two linked images come from one photograph if their light is one too:
what a blur of 15 pixels leaves of the difference of their grey levels stays under 0.5 everywhere.
The two cases are far apart. It is 0.20 at most for the 3,194 pairs of one light, whose files were
only coded apart, and 1.07 at least for the 486 others.

Three things that nothing in the search forces say that the links are right:

- **They fit together.** Put side by side by their links, the crops of a photograph rebuild it, and
  every link that has others to agree with, 2,874 of the 3,194 of one photograph, puts its crop
  where they do, to the pixel. The photographs so rebuilt say that 3,500 pairs of crops share
  pixels, linked or not. In every one the two crops do show the same pixels there: their grey levels
  differ by 3.0 on average at most.
- **They agree between two photographs of one place.** 486 links join 34 pairs of photographs, of
  which 26 have several links. In each of these, all the links say that one photograph is moved from
  the other by the same rows and columns, within one pixel.
- **The defects agree too.** Pits and scratches are coarser than the grain, which is what the search
  compares. At the shift of each of the 486 links between two lights, what is coarser than the grain
  correlates at 0.93 at the median, and at less than 0.69 in one link of twenty. With a copy of the
  second image there that is upside down, turned left to right or both, the best of three, it
  correlates at 0.18 at the median, and at 0.85 or more in one link of twenty, since a scratch that
  runs down the image is its own copy upside down. It never does as well as the link.

What is missed can be known in part: a photograph that is rebuilt says which of its crops overlap.

| Pixels in common | Pairs of crops of one photograph | Linked directly |
|---|---|---|
| 0% to 5% | 435 | 151 |
| 5% to 10% | 368 | 350 |
| 10% to 25% | 830 | 826 |
| 25% to 50% | 1,178 | 1,178 |
| 50% to 100% | 689 | 689 |

A pair that shares a quarter of its pixels is always found, and one that shares less than a
twentieth is found one time in three. So two photographs of this list may be one, and two places
too: hence "at most".

## What the first search had missed

The coil simulator looked for near-duplicates before it split the images into a pool, an A/B slice
and a test, so that no group of them would cross the split ([its rules](simulator.md)). It compared
the grey levels, at the shifts that leave at least 100 × 100 pixels in common.

- It did not have 2,529 of the 3,680 pairs: 2,048 of one photograph that share a band less than 100
  pixels wide, 474 under two lights, and 7 that share 100 × 100 pixels or more and fell just under
  its threshold of 0.97. All seven cross the split: `rolled-in_scale` 190, in the test, shares 80%
  of its pixels with 191, in the pool.
- Of its own 1,248 pairs, 1,128 are linked here at the same shift and 23 at another one. 97 are not
  linked. 91 of these join two places, all in its largest group, `neu-0023`, whose 107 images show
  20 places: two smooth surfaces under one shading. The 6 others are of one place, but not at the
  shift that it gave.

![Where the images of six photographs were cut: many of the test's overlap images of the
pool](neu-photographs.svg)

*For each name, the photograph with the most images of those that have some in the pool and some in
the test. Each square is an image, where it was cut. The first search kept on one side the images of
these photographs that share 100 × 100 pixels, and let the narrower bands through.*

So the split lets through what it was made to stop:

| Name | Images of the test | Places that they show | Linked to an image of the pool | Of a place of the pool | Pixels that linked images of the pool show, on average |
|---|---|---|---|---|---|
| crazing | 60 | 35 | 27 | 39 | 12% |
| inclusion | 60 | 14 | 40 | 54 | 30% |
| patches | 60 | 42 | 31 | 41 | 12% |
| pitted_surface | 60 | 10 | 45 | 57 | 27% |
| rolled-in_scale | 60 | 36 | 25 | 33 | 13% |
| scratches | 60 | 10 | 17 | 31 | 8% |
| all | 360 | 147 | 185 | 255 | 17% |

**At least 185 of the 360 images of the test show steel that an image of the pool shows**, over 30%
of their pixels at the median; 108 of them over a quarter or more, 31 over half or more. 10 more
overlap an image of the pool without a link to one: their photograph says it. In the A/B slice, at
least 130 of 360 do.

Nor are the units that the intervals count independent. The test's 208 groups are 147 places, the
A/B slice's 188 are 140, and the 777 of the images outside the test are 409. And three names have
few places in the test: 10 for pitted_surface, 10 for scratches and 14 for inclusion, of which one
holds 36 of the 60 images. A score by class rests on little steel there.

## What it changes in this repository

H5-G, H6, H7, H8 and H9 rest on this split or on these units, and so do the pilots of H6 and H9, the
look at H5 by unit, the audit of its leaks and the coils of the simulator.

- **What was registered was run as registered, and its readings stay as they were given.** None of
  these hypotheses is tested again on NEU-DET, whatever a corrected split would say.
- **What they no longer say is that the test was new steel.** The images that a model learns from
  show part of the places that it is tested on. On the test these are the labeled images, not the
  whole pool: H5-G's sets of 50 show the places of 95 of the 360 images on average (55 to 119), and
  H6's sets of 17 those of 50 with uniform draws and 55 with TypiClust. At least 17, 6 and 5 of
  these, on average, share steel with a labeled image. H7's heads, scored on the A/B slice, learned
  from 812 to 900 images of the pool, which show the places of 149 to 183 of the 300 images whose
  class each head knows. The scores may be higher than on steel that a model has never seen. In each
  comparison both sides are scored on the same images; which of them gains more from this is not
  known.
- **Their intervals count more units than there are places.** With the places as units, H5-G's is
  1.13 times as wide as the registered one, and H6's 1.01, 1.16, 1.23 and 1.21 times at 17, 28, 39
  and 50 labels ([by-place.md](protocols/by-place.md)). For H5, H7, H8 and H9 it has not been
  computed. H8 counts each unit once, so its estimates rest on them too.
- **On the simulated coils, two images of one place can lie on two coils.** The simulator keeps a
  published group on one coil; in its layout α = 1, 538 linked pairs of the pool lie on two.

An analysis of its own, exploratory, has read the differences of H5-G and H6 again: with the places
as units, and on the test images whose place no labeled image shows
([by-place.md](protocols/by-place.md)). Its plan was written after the results of H5-G and H6 were
known, and committed before any of its three readings was computed. It changes no reading.

## What it does not say

- Whether two photographs that share no pixel come from one strip, one coil or one day. NEU-DET says
  nothing of it, and the marks in common above say that some may. Groups are the units that the
  pixels allow, and they may still be alike.
- Anything about images that are not in the set.

## Run it again

```
python experiments/neu/run_neu_photographs.py --check      # eight minutes on a laptop with 12 cores
python experiments/neu/draw_neu_photographs.py             # the figure, from the lists
```

The images are not in this repository;
[results-neu.md](results-neu.md#the-images-where-to-get-them-and-where-to-put-them) says
which archive to download and where to put its images. The lists were made with the versions of
`requirements-lock.txt`. The rules are in `steeldefect_perception/photographs.py`, the search in
`steeldefect_perception/strips.py`, the counts in
`results/neu/outputs_neu_photographs_summary.json`.
