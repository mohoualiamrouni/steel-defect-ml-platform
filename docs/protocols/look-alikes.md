# Does the look-alike list of a case file find a place again?

Exploratory: a plan and one run, no hypothesis. Written, committed and pushed before the run; the
text above "Results" does not change after it. The code is `experiments/neu/run_look_alikes_neu.py`;
the summary, `results/neu/outputs_look_alikes_neu_summary.json`, is written whatever it says.

## The question

For a complaint, `python -m steeldefect_decision.case … --alike 5` lists the sold pieces whose
recorded defects look most like the one complained of, by the cosine between the vectors that the
store holds. The list is a place to start looking, and it is worth printing only if a search by
these vectors finds a place that it has seen before.

NEU-DET holds places seen twice. Its images are crops of larger photographs, and many show steel
that another one shows: two crops of one photograph, or of two photographs of one place. These pairs
were found by their pixels and not by the vectors ([../neu-photographs.md](../neu-photographs.md)).
Hence the question: had the second crop been on another coil, under the same light, would the list
have shown it?

## The data

The DINOv2 ViT-S/14 vectors of the pool's 1,080 images, from the file that H6's pilot read (the
script checks its SHA-256). The rows of the A/B subset and of the test are dropped as soon as the
file is loaded. Their pixels count in one thing: the lists below were made from all 1,800 images,
and 39 of the 344 places are joined only through images outside the pool.

What each image shows comes from two tracked lists, `steeldefect_perception/manifest/neu_det.csv`
and `steeldefect_perception/manifest/neu_det_links.csv`, and from the summary of the search that
made them, `results/neu/outputs_neu_photographs_summary.json` (the script checks their SHA-256 too).
Two images are linked when the second list pairs them. A place is all the images that links join,
directly or through others: two images of one place may share no pixel. The pool shows 344 places,
171 of them in one image and the others in up to 59.

**The pairs asked for are the linked pairs with at least half of their pixels in common, neither
crop being turned against the other**, since a strip does not turn under a camera: 397 pairs, of 478
images in 93 places. 56 of these places hold two such images, 33 from 3 to 23, and four from 25 to
45. Crazing is in 32 of them, patches in 17, rolled-in_scale in 17, inclusion in 11, pitted_surface
in 8, scratches in 8. In 72 of the pairs, in seven places, the two crops come from two photographs,
under two lights. The 108 turned pairs with as much in common, 90 of scratches and 18 of inclusion,
are left out.

Three other kinds of pairs are read apart, again with neither crop turned against the other:

- two crops of one photograph that share no pixel;
- linked pairs with less than half of their pixels in common;
- pairs that have marks in common on two steels, the nearest that NEU-DET has to a mark that comes
  back. The search found them because some marks agree at one shift, but [the grain between them
  does not](../neu-photographs.md#how-sure-it-is), so they are not linked. The summary lists them.
  In the pool they are 10, of 15 images of inclusion and pitted_surface. What made these marks is
  not known. The two images of such a pair are of two places and of one *group*, the unit by which
  the first list says to split the set.

The lists miss some pairs, most of all those that share less than a tenth of their pixels. A crop of
the place asked for is then taken for another place, and can take a line from the crop asked for:
that can only lower what an image finds. A missed link can also cut one place in two: the averages
over the places then move a little, up or down. And a pair that the lists miss is not asked for.

Known before the run, and published with the simulator's rules ([../simulator.md](../simulator.md)),
on NEU-DET as a whole:

- For the search: an image and its own crop moved by 8 pixels are at a cosine of 0.967 at the median
  (0.79 at the lowest), when an image and its nearest neighbour are at 0.923 at the median.
- Against it: two different images of one class reach 0.943 at the 99.9th percentile. Between 0.95
  and 0.96, the pixels of a pair correlate at 0.89 at the median, where two crops made from one
  image are at 0.97 or more.

These numbers were taken before the places were known: the nearest neighbour, and the 269 pairs of
one class above 0.943, may be crops of one place, since the lists hold 834 pairs of one class with
at least half in common.

Where the other images of a place come in the list of one of them was not looked at.

## What is measured

1. **Found again.** Each of the 478 images asks for each crop that has at least half of its pixels
   in common with it, one at a time, as if that crop alone lay on another coil: the rest of the
   place is left out. The list has a line for each other place, by its image most alike to the one
   that asks. The crop is found when it is among the first five lines, and a tie counts against it;
   cosines are rounded to six decimals, as in the file. The share found is taken over the crops that
   an image asks for, then over the images of a place, then averaged over the 93 places. Its 95%
   interval goes from the 2.5th to the 97.5th percentile of this average over 2,000 draws of the 93
   places, with replacement. The share is also given by class, with the number of places behind it.
2. **By chance.** The same share when the images of each class are exchanged at random between the
   places, whose sizes and pairs stay: 200 exchanges, their mean and their 95th percentile. It is
   what the class alone gives.
3. **The place, or its photograph?** Two crops of one photograph have one light and one steel, which
   two coils do not share. The same share is taken for the crops of one photograph that share no
   pixel: 2,223 pairs, of 624 images in 82 places. Found as often as the others, they would leave
   the question open: the list may know the photograph alone, both kinds may be at the top of the
   scale, or one defect may run through both crops. So the rule reads their order, within one
   photograph: for each of the 327 images that ask for both kinds there, how often the crop with at
   least half in common is more alike than the one with nothing, a tie counting against it. This is
   averaged over the images of a place, then over the 51 places, with its 95% interval by 2,000
   draws of these 51 places, with replacement. At one half, the photograph alone counts.
4. **Two lights, less in common, and marks on two steels.** The same share for the 72 pairs that
   come from two photographs of a place, which are the closest to two coils; seven places prove
   little, whatever they say. For the 1,316 linked pairs with less than half in common, of 781
   images in 138 places. And for the 10 pairs with marks in common on two steels: there the rest of
   the group is left out, a line is a group, and the average is over five groups, which prove less
   still.
5. **How common the file would call it.** Beside each line the file prints `c of M`: M defects of
   the other coils have the likeliest class of the complaint's, and c of them have a defect at least
   this alike on a coil other than their own. This gives c / M for the likeness between an image and
   each crop that it asks for, found or not, with each place on a coil of its own and the dataset's
   classes in place of a head's; the crop, if it is of the image's class, counts in c and in M, as
   if it lay on another coil. The value of a place is a mean over its crops and its images, as in 1.
   Given are the median over the 93 places, and how often c / M is at 5% or less, which is what the
   file calls rare: this share is taken over the crops, the images and the places, as in 1. The same
   two numbers are given for the first line that the same images get from the other places: it is
   what the file prints when nothing has come back. For an image taken at random, the count of that
   line has a median of one half by construction, and is at 5% or less one time in twenty. Both are
   given by class too.

## The rule

The option (`--alike` and `--sheet`) is merged if both of these hold:

- the first number is 80% or more;
- over the 51 places of the order, the crop with at least half in common comes first more often than
  not: the interval of that share is above one half. This asks that the place counts for something,
  however little.

If not, this page, its script with its tests, the module that the script imports
(`steeldefect_decision/alike.py`) and the result are merged without the option. The rule reads
nothing else: neither the interval of the first number, nor the shares by class, nor the other
readings, which are given whatever they say. So it can be met with two classes at zero
(pitted_surface and scratches are 16 of the 93 places), and, if each place were found or not on its
own, a list that finds three places in four would pass about one time in eight. The level is a
choice, made before the run: a list that misses more than one place in five, when the two images
have at least half of their pixels in common, is not worth printing.

There is one run, and its draws come from the seed 2026. A run that stops before its summary shows
no number, and is not counted. An error is a place where the code does not do what this page says.
If one is found once the summary is written, that summary is kept under another name, the correction
is committed and pushed before the next run, both are given here, and the rule reads the corrected
run. The two lists and the summary of the search stay those of the commit that holds this plan. Any
other change makes another measure, with a plan of its own and on other images, and so does a second
try of a refused option.

## What it will not say

- Whether the list finds a crop under another light or on other steel. In 86 of the 93 places every
  pair is in one light: a list that found all of these and none of the 72 pairs under two lights
  would have a first number of 95%, and could meet both conditions. On the simulated coils, the
  crops of the pool with half in common that lie on two coils are all under two lights. Wherever the
  first number is quoted, the share of these 72 goes beside it.
- Whether the list finds a mark that comes back. Two prints of a mark share no pixel and are not at
  one place, and nothing here says how they compare with the first number: the 10 pairs with marks
  on two steels are too few, and their marks may not be prints. X-SDD holds a nearer test, 1,625
  pairs of files that show the print of one roll, most often on other steel
  ([../strip-sets.md](../strip-sets.md)). It is not made here: no vector of these images was
  computed.
- What a low count proves. About one first line in twenty is at 5% or less by construction, whether
  or not a mark came back: where marks seldom do, most of the low counts are chance.
- Whether two defects have one cause.
- How it would do in a longer run. The list has five lines whatever the run, and here the 343 other
  places compete for them. The more sold pieces with a defect a run holds, the fewer places are
  found, and a mill's holds many more. A run of this repository already compares 1,440 defects,
  against 1,080 images here, and 764 of them show steel that a crop on another coil shows too:
  expect a smaller share there, and higher counts than in 5.
- How it would do on another mill, or on whole strip images: these are 200 × 200 crops from one
  source, and the 93 places are not spread evenly over the six classes.
- How the list of a real run reads: there, a line is a sold piece, which may hold the defects of
  several places, and the crops of one place may lie on several pieces.

## Results

Run on 30 December 2026, at commit `f3d1691`, in 12 seconds. Every number below is in
`results/neu/outputs_look_alikes_neu_summary.json`, with the reading of each place. The intervals
that the plan does not describe are drawn as the first one, over the places or the groups of their
reading: over seven places or five groups, they are rough.

1. **Found again: 78.8%** [71.1%, 85.5%], averaged over the 93 places; 36.3% for the pairs under
   two lights (4).
2. **By chance: 3.5%** on average over the 200 exchanges, 5.9% at their 95th percentile.
3. **The photograph alone: 22.0%** [15.8%, 28.4%] for two crops of one photograph that share no
   pixel, averaged over 82 places. **The order: 92.9%** [86.7%, 97.8%]: how often the crop with at
   least half in common is more alike than the one with nothing, in one photograph, averaged over 51
   places.
4. **Two lights: 36.3%** [11.7%, 60.4%] for the 72 pairs of two photographs, averaged over 7 places.
   **Less in common: 44.8%** [37.8%, 51.4%], averaged over 138 places. **Marks on two steels: 6.7%**
   [0.0%, 20.0%] for 10 pairs, averaged over 5 groups.
5. **How common the file would call it.** Beside the other crop, c / M is 37.1% at the median, and
   at 5% or less 29.0% of the time. Beside the first line without it, 47.7% at the median, and at 5%
   or less 5.9% of the time.

| class | places | found again | c / M beside the other crop, median | at 5% or less | beside the first line without it, median | at 5% or less |
| --- | --- | --- | --- | --- | --- | --- |
| all | 93 | 78.8% | 37.1% | 29.0% | 47.7% | 5.9% |
| crazing | 32 | 74.7% | 47.6% | 30.9% | 45.3% | 8.9% |
| inclusion | 11 | 73.1% | 36.1% | 15.5% | 49.7% | 11.8% |
| patches | 17 | 76.5% | 11.2% | 35.3% | 47.4% | 2.0% |
| pitted_surface | 8 | 70.8% | 46.5% | 21.8% | 58.6% | 5.7% |
| rolled-in_scale | 17 | 88.0% | 39.0% | 29.7% | 53.7% | 2.9% |
| scratches | 8 | 96.3% | 20.6% | 32.4% | 50.3% | 1.2% |

**The rule.** 78.8% is below 80%, and the interval of the order is above one half. Both were asked
for: the option is not merged. The interval of the first number holds 80%, and that changes nothing:
the rule reads the number alone. The option and its tests stay in the history, at commit `4950330`;
`steeldefect_decision/alike.py` is kept as the run read it.
