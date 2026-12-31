# The differences of H5-G and H6, read again by place of steel

**Exploratory.** This plan was written after the results of [H5-G](h5g-perception-by-group.md) and
[H6](h6-inspection-loop.md) were known, and after the places that NEU-DET's images show were found
([the photographs behind them](../neu-photographs.md)). It is committed and pushed before any of its
three readings is computed; the counts of the table come from the lists alone. It tests nothing: the
readings of H5-G and H6 stay as they were registered, whatever it gives.

Two near looks at H5-G's predictions came before. Without the test images that the first search
paired, below its thresholds, with a labeled one, its gain was +0.0239 (its secondary analysis 5).
Its review compared the same images in the sets where such a partner is labeled and in those where
none is, and reported no number.

## Why

H5-G and H6 compare two kinds of heads on the 360 images of the test, and their intervals take 208
units for independent: 62 groups of near-duplicate images and 146 lone images. The search behind
these groups had missed two thirds of the pairs of overlapping images. The 360 images show 147
places of steel, and 255 of them are of a place that images of the pool show too. So two things are
not known: how wide the intervals are when places are drawn and not these units, and how much of the
scores comes from places that the labels had shown.

## What is read

The predictions that the two runs saved, and nothing else: no head is fitted, and no other
embedding, strategy or budget is tried. The places are those of
`steeldefect_perception/manifest/neu_det.csv`. A labeled set *shows* a test image's place when one
of its images is of that place.

| Comparison, 20 labeled sets on each side | Labels | Test images whose place the labels show, on average | Images left when neither side's labels show the place, at least |
|---|---|---|---|
| H5-G: frozen DINOv2 less frozen EfficientNet-B0, on the same labeled sets | 50 | 26% | 241 |
| H6: TypiClust less uniform draws | 17 | 15% and 14% | 259 |
| H6, another budget | 28 | 23% and 21% | 243 |
| H6, another budget | 39 | 27% and 25% | 233 |
| H6, another budget | 50 | 28% and 28% | 221 |

Three readings are made of each comparison.

1. **By place.** The published difference of macro-F1 over the 360 images, and the interval of the
   registered analysis (2,000 draws of the labeled sets and of the units, generator 2026) with the
   places in the place of the units. The estimate cannot move; the interval can.
2. **On places that no label shows.** The same difference, each labeled set being scored on the test
   images whose place its own labels, and those of the other side, do not show; and the same
   interval by place.
3. **What a seen place is worth.** For each side, each test image is compared with itself, from the
   labeled sets that show its place to those that do not. A set that shows it also has more labels
   of its class, which help without the place. So the worth is the coefficient of *the labels show
   the place* in the least squares of *the name is right* on it, on a constant for each image and on
   a constant for each labeled set and class: whatever a set brings to a whole class is taken off,
   its number of labels included. It is in share of right names. Its interval draws the places
   alone, as the registered analysis draws its units, and keeps the 20 sets as they are. For H5-G,
   whose two sides learn from the same sets, the worth to the first side less the worth to the
   second is read too; in H6 the two sides' sets show other images, and that difference would
   compare the images.

## What will be said

Every number goes to `results/neu/outputs_by_place_neu_summary.json` and to this page, whatever it
is. In the README, the registered intervals of H5-G and of H6 at its four budgets get beside them
the interval by place, and the difference on the places that no label shows, with its interval and
the number of images left. Where one of these intervals holds 0 for H6, the README says that at that
budget the gain is not shown by place, or not shown on the images left. Fewer images make an
interval wider, so it does not say that the gain came from the seen places; nor does it call a
difference that grows or shrinks from the first reading to the second an effect of them. H5-G's gain
was not shown: an interval above 0 here would not change that. Each interval is taken by itself. The
README's list of the reads of these images gets this one.

## What stops the run

The run stops before any number if this plan or the code is not committed and pushed, if numpy,
scipy, scikit-learn or pandas is not the version of `requirements-lock.txt`, if the summary of an
earlier run is there, or if a file of predictions is not the one whose SHA-256 the summary of its
run holds. It stops too if these predictions, with the published units, do not give back the five
published differences and their bounds to the last digit. If the plan or the code changes while it
runs, it is void.

## What it cannot say

- Three classes have few places in the test: pitted_surface 10, scratches 10, and inclusion 14, of
  which one holds 36 of its 60 images. They are half of macro-F1. An interval drawn over so few
  places is itself rough.
- The images left by the second reading are not like the others: a place that the labels show is
  most often one that many images show, and the classes no longer count 60 images each (at 17
  labels, 24 of inclusion and 59 of crazing, on the median). From the first reading to the second
  the difference can move for that reason, or by chance.
- More than half of the images left are of a place that the pool shows, and TypiClust chose its
  labels by looking at the whole pool: a place that no label shows is not always steel that the loop
  had never seen.
- The third reading compares an image with itself, but only where the sets differ: it says nothing
  of an image whose place all 20 sets show, or none. For TypiClust at 39 and 50 labels the first
  case is 67 images, of the 166 and 171 whose place a set shows. So the worth says what a seen place
  brings where the sets differ, not what the seen places gave to a score.
- Where nearly every name is right, little is left for a seen place to give: an interval of the
  third reading that holds 0 does not show that a seen place is worth nothing.
- Two places that share no mark may still come from one strip, or lie side by side on it. Nothing
  here corrects for it.
- H7, H8 and H9 rest on the same units, and are not read again.

## Results

Run on 30 December 2026, at commit `fd8aa1a`, in 13 seconds. The predictions that the two runs
saved, with the published units, gave back the five published differences and their bounds to the
last digit. The numbers below are in `results/neu/outputs_by_place_neu_summary.json`, but for two
columns of the first table: the published intervals are in the summaries of the two runs,
`outputs_perception_neu_groups_summary.json` and `outputs_loop_h6_neu_summary.json`, and *times as
wide* is the width of the interval by place over that of the published one. The intervals are at
95%, and each is taken by itself.

**1. By place, and 2. on the places that no label shows.**

| Comparison | Labels | Difference | Its interval, published: 208 units | By place: 147 places | Times as wide | On the images left | Its interval by place |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H5-G | 50 | +0.0164 | −0.0013 to +0.0383 | −0.0012 to +0.0436 | 1.13 | +0.0174 | −0.0085 to +0.0461 |
| H6 | 17 | +0.0950 | +0.0664 to +0.1319 | +0.0672 to +0.1334 | 1.01 | +0.0938 | +0.0617 to +0.1362 |
| H6 | 28 | +0.0445 | +0.0258 to +0.0679 | +0.0236 to +0.0725 | 1.16 | +0.0440 | +0.0085 to +0.0780 |
| H6 | 39 | +0.0246 | +0.0106 to +0.0412 | +0.0111 to +0.0488 | 1.23 | +0.0251 | +0.0006 to +0.0527 |
| H6 | 50 | +0.0165 | +0.0052 to +0.0312 | +0.0055 to +0.0370 | 1.21 | +0.0194 | −0.0002 to +0.0468 |

By place, H6's interval lies above 0 at 17, 28, 39 and 50 labels. H5-G's holds 0, as the registered
one does.

On the images left, H6's interval lies above 0 at 17, 28 and 39 labels and holds 0 at 50, where the
gain is not shown. The bounds at 39 and 50 labels, +0.0006 and −0.0002, are nearer to 0 than the
noise of the 2,000 draws, about 0.0008 by the width of these intervals: with another generator,
either could fall on the other side. H5-G's interval holds 0, as the registered one does. These
images are fewer, and the classes no longer count 60 of them each: a difference that moves from one
reading to the other is not shown to come from the places seen.

The scores behind these differences, averaged over the 20 labeled sets:

| Comparison | Labels | Side | Test images whose place its labels show | Images left: least, mean | Macro-F1 on the 360 | Macro-F1 on the images left |
| --- | --- | --- | --- | --- | --- | --- |
| H5-G | 50 | DINOv2 | 26.4% | 241, 264.9 | 0.9699 | 0.9591 |
| H5-G | 50 | EfficientNet-B0 | 26.4% | 241, 264.9 | 0.9534 | 0.9417 |
| H6 | 17 | TypiClust | 15.2% | 259, 286.9 | 0.9679 | 0.9619 |
| H6 | 17 | uniform draws | 13.8% | 259, 286.9 | 0.8729 | 0.8682 |
| H6 | 28 | TypiClust | 22.5% | 243, 260.1 | 0.9789 | 0.9698 |
| H6 | 28 | uniform draws | 20.8% | 243, 260.1 | 0.9344 | 0.9258 |
| H6 | 39 | TypiClust | 26.8% | 233, 245.8 | 0.9849 | 0.9755 |
| H6 | 39 | uniform draws | 25.0% | 233, 245.8 | 0.9604 | 0.9504 |
| H6 | 50 | TypiClust | 28.2% | 221, 238.5 | 0.9869 | 0.9790 |
| H6 | 50 | uniform draws | 27.8% | 221, 238.5 | 0.9704 | 0.9596 |

The places of the test that no label shows: for each class, the fewest that one of the 20 labeled
sets leaves (for H6, the two sets of a seed together). They come from different sets: none leaves as
few in every class.

| Class | Places in the test | H5-G, 50 labels | H6, 17 labels | H6, 28 labels | H6, 39 labels | H6, 50 labels |
| --- | --- | --- | --- | --- | --- | --- |
| crazing | 35 | 31 | 31 | 28 | 26 | 25 |
| inclusion | 14 | 10 | 11 | 10 | 10 | 10 |
| patches | 42 | 36 | 39 | 37 | 36 | 34 |
| pitted_surface | 10 | 6 | 7 | 4 | 4 | 4 |
| rolled-in_scale | 36 | 32 | 33 | 31 | 31 | 30 |
| scratches | 10 | 5 | 6 | 5 | 5 | 5 |

**3. What a seen place is worth**, in share of right names (0.01 is one name in a hundred).

| Comparison | Labels | Side | What a seen place is worth | Its interval |
| --- | --- | --- | --- | --- |
| H5-G | 50 | DINOv2 | +0.0250 | +0.0033 to +0.0522 |
| H5-G | 50 | EfficientNet-B0 | +0.0072 | −0.0153 to +0.0287 |
| H5-G | 50 | DINOv2 less EfficientNet-B0 | +0.0177 | −0.0087 to +0.0552 |
| H6 | 17 | TypiClust | +0.0197 | −0.0126 to +0.0711 |
| H6 | 17 | uniform draws | +0.0440 | −0.0064 to +0.0864 |
| H6 | 28 | TypiClust | +0.0031 | −0.0102 to +0.0180 |
| H6 | 28 | uniform draws | +0.0541 | +0.0114 to +0.0887 |
| H6 | 39 | TypiClust | −0.0037 | −0.0131 to +0.0046 |
| H6 | 39 | uniform draws | +0.0167 | −0.0147 to +0.0400 |
| H6 | 50 | TypiClust | +0.000014 | −0.0054 to +0.0081 |
| H6 | 50 | uniform draws | +0.0180 | −0.0016 to +0.0416 |

The interval lies above 0 for DINOv2's heads in H5-G and for those of the uniform draws at 28
labels. It holds 0 for the heads of the eight other sides, which does not show that a seen place is
worth nothing to them. In H5-G, it is not shown that a seen place is worth more to one of the two
embeddings.

No reading of H5-G or of H6 changes.

**Where this is reported (added on 30 December 2026).** The README became a short page. What this
plan asks of it moved, with its words and its numbers, to [results-neu.md](../results-neu.md): the
intervals by place beside the registered ones, with
[H5-G](../results-neu.md#h5-g-the-same-on-a-split-by-near-duplicate-group) and
[H6](../results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop), and the [list of the reads
of these images](../results-neu.md#reads-of-the-test-images).
