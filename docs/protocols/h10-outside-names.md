# Would images of other public sets have named a defect that a line never labelled? Pre-registered protocol (H10)

Committed with its code (`steeldefect_perception/outside.py`,
`experiments/strips/run_outside_names.py`), their tests, the list of its units
(`steeldefect_perception/manifest/outside_units.csv`), the search for shared photographs and the
pilot on invented vectors, and pushed, before any image of X-SDD or CR7-DET was embedded. The text
above "Results" is the protocol: the summary (`results/strips/outputs_outside_names_summary.json`)
records its SHA-256, and a test checks it. It is run once, and what it gives is published whatever
it says.

## Why

A line has labels of its usual defects, and one that it has never labelled appears on a coil. The
loop can see that the new images are like none of its defects, hold the coil and ask for labels.
Other public sets hold images under the name of this defect. Would a head taught with them, before
the first coil, have named it without giving its name to the usual defects? And what are these
images worth beside what the line has without them: scores that need no label of the defect, or a
few labels of its own?

## Known when this was written

- **The sets were looked at.** The audit of X-SDD and CR7-DET ([two more public
  sets](../strip-sets.md)) searched their files for shared pixels and for marks that come back, and
  sheets of their images were looked at. No image of these two sets has been embedded in this
  project, and no score was computed on a name across two sets.
- **NEU-DET's images were embedded often** (H5 to H8), always among themselves. There, with no label
  of the defect, H7's softmax score told rolled-in scale from the other defects with an AUROC of
  0.973, and scratches with 0.888; the distance to the nearest labelled image did with 0.945 and
  0.991. A score that needs no label is hard to beat.
- **One word is not one look.** On the sheets, NEU-DET's scratches are lighter than the strip, and
  those of the two strip sets darker. NEU-DET's inclusions are dark streaks, closer to X-SDD's
  scratches than its own scratches are. Its pitted surface and the pits of CR7-DET do not look
  alike.
- **Shared photographs.** The units of the three sets were searched for a photograph that two sets
  hold, by their pixels and without their names: 2,108,641 pairs, at every second shift along the
  rows and the columns and under the eight symmetries of the square. The two units of a pair that
  leads by 150 or more, the level at which the audit joins two files, leave their sets: two pairs
  did, which took out four units. Looked at side by side, none of the 15 pairs that lead by 100 or
  more is one photograph: the edges of two dark areas lie along each other. The four units leave all
  the same, for the rule came before the search. Reduced to one size, the two whole images of
  NEU-DET and of X-SDD that are the most alike have a correlation of 0.69: a dark blot at about the
  same place, on two different surfaces.

## The six cases

One of the two strip sets plays the line. *The new defect* is the one of its names that it never
labelled; its other names are *the usual defects*. *The outside sets* are the other sets that hold
images under the new defect's name. Every name that a strip set has in common with another set makes
a case.

| Case | The line | The new defect | Its name in the outside sets | The usual defects of the line |
|---|---|---|---|---|
| 1 | X-SDD | oxide scale of temperature system | NEU-DET's rolled-in_scale | iron sheet ash, red iron, slag inclusion and surface scratch |
| 2 | X-SDD | surface scratch | NEU-DET's scratches and CR7-DET's linear | iron sheet ash, oxide scale of temperature system, red iron and slag inclusion |
| 3 | X-SDD | slag inclusion | NEU-DET's inclusion and CR7-DET's inclusions | iron sheet ash, oxide scale of temperature system, red iron and surface scratch |
| 4 | CR7-DET | linear | NEU-DET's scratches and X-SDD's surface scratch | inclusions, macular, oil spots and pits |
| 5 | CR7-DET | inclusions | NEU-DET's inclusion and X-SDD's slag inclusion | linear, macular, oil spots and pits |
| 6 | CR7-DET | pits | NEU-DET's pitted_surface | inclusions, linear, macular and oil spots |

Four names are used nowhere, neither as usual defects nor from outside: finishing roll printing
(X-SDD) and dents (CR7-DET), the print of a roll and that of a tool, which the audit keeps as one
group each; punching (CR7-DET), which is a hole and not a defect; and oxide scale of plate system
(X-SDD), which bears the word scale and which its authors describe as damage by the roller tables.

## The images

A *unit* is one image of what was photographed: one file of each group of the lists of the
[audit](../strip-sets.md) and of [NEU-DET's photographs](../neu-photographs.md). A group holds the
files that show one steel, or marks in common. One that bears two names is left out.

- **NEU-DET**: the whole image, the first of its group that is not among the 360 that the coil
  simulator keeps for its test. Two groups have two names.
- **X-SDD**: the whole image, the first of its group.
- **CR7-DET**: the first file of the group that has 128 real rows, boxes of its own name alone on
  them, and a strip at least 248 columns wide. The backbone reads these rows, and 248 columns around
  the largest box, inside the strip, as if a detector had been right. It is a square of steel if the
  punched holes of the set are round. Some groups give no unit: 104 have no file of 128 real rows,
  12 have two names, 132 show a strip narrower than the window and seven hold a box of another name,
  or none of their own.

The units that may come from one coil are a *block*: they are cut, and drawn again, together. At
X-SDD, whose files are numbered along the strip, a block is ten numbers of a name that follow each
other, joined to other tens when a group has files in both: up to eight tens make one block. At
CR7-DET, whose numbers say nothing of the kind, it is the group itself.

| Set | Name | Units | Blocks | Units of the largest block |
|---|---|---|---|---|
| NEU-DET | crazing | 93 | - | - |
| NEU-DET | inclusion | 47 | - | - |
| NEU-DET | patches | 107 | - | - |
| NEU-DET | pitted_surface | 18 | - | - |
| NEU-DET | rolled-in_scale | 112 | - | - |
| NEU-DET | scratches | 19 | - | - |
| X-SDD | iron sheet ash | 101 | 6 | 63 |
| X-SDD | oxide scale of temperature system | 178 | 16 | 17 |
| X-SDD | red iron | 322 | 24 | 31 |
| X-SDD | slag inclusion | 175 | 12 | 52 |
| X-SDD | surface scratch | 121 | 8 | 59 |
| CR7-DET | inclusions | 258 | - | - |
| CR7-DET | linear | 230 | - | - |
| CR7-DET | macular | 313 | - | - |
| CR7-DET | oil spots | 314 | - | - |
| CR7-DET | pits | 236 | - | - |

## What is taught

Every image is read by the loop's backbone, frozen DINOv2 ViT-S/14 (class token, 384 numbers). Each
set is then seen from its usual defects: their mean goes to zero, and their variance to one a
coordinate on average, each defect weighing the same. For the line, both come from the half that
teaches. No image of the new defect enters them.

A *head* is a logistic regression that answers "the new defect" or "not". It minimises |w|²/2 + Σ s
× loss, where the weights s sum to 1: half for each answer, shared alike by the sets, then by the
defects, then by the units.

- **Outside**: "the new defect" is every outside unit under its name. "Not" is the usual units of
  the teaching half, and the other defects of the outside sets.
- **Own, n labels**, for n = 1, 3 and 10: "the new defect" is n units that follow each other in the
  list of the teaching half, and "not" its usual units. At most five draws a half, no unit in two of
  them, and the mean of their figures. At X-SDD they come from one block or two, seldom three. At
  CR7-DET they are the units of n groups, and not of one coil: this favours the line's own labels
  there.
- **No label**: no head. H7's two scores are taught by the usual units alone, as the backbone gives
  them: the softmax of the loop's head and the distance to the nearest image. Each becomes the share
  of the tested usual units that score lower, each usual defect weighing the same, and the two
  shares are averaged.

The blocks of the line are cut in two at random, defect by defect, ten times. Each half teaches
while the other is tested: a figure is the mean of 20. A cut that leaves fewer than ten units of a
defect on a side is made again.

## What is read

**Would they have named it?** *S* is the share of the new defect's units, in the tested half, that
the outside head names, when its bar is the lowest that names at most one in ten of the usual units
of this half, each usual defect weighing the same. In each case:

- the interval of S lies above 0.50: the outside images would have named the defect;
- it lies below 0.50: they would not;
- it holds 0.50: not shown.

**What are they worth?** The AUROC of the new defect against a usual one, averaged over the usual
defects: that of the outside head, less that of "no label", then less that of each number of own
labels. An interval above 0 says that the outside images tell the defect better, below 0 that they
tell it worse, and one that holds 0 that nothing is shown. The page never calls two of them equal,
nor says that the images are worth n labels.

**Is it the name?** Each other defect of the outside sets teaches "the new defect" in its turn, in
the place of the right one, whose images are then left out. The right name is taken at its best:
taught by all its sets, or by one of them. If another name gives as high an S, nothing shows that
the right name matters, and the page says so. If none does, the page says out of how many.

**What a line would do.** *Load the outside images before the first coil*, if the interval of S lies
above 0.50, if no other name does as well, and if the images are not shown worse than "no label". In
every other case: hold the coils, label, and fit again, as the loop does. The page counts the cases
that end with "load", and draws nothing else from the six together.

## Intervals

An estimate more or less *k* SDs. The SD is that of 1,000 repetitions: the blocks of the line are
drawn again within each defect, the copies of a block stay on one side, the line is cut anew, once,
and the heads that have an interval are taught again. A line that cannot be cut is drawn again.

The pilot finds *k* on invented lines, whose truth is known: for each line and each figure, as many
SDs as it takes for the interval to hold the truth in 99.17% of the worlds for S, so that the six
cases share an error of 5%, and in 95% for each of the others, taken by itself. For S, this is for a
truth between 0.10 and 0.90. Nearer to 0 or 1, every repetition may give the same share: the
interval may have no width, and says on which side of 0.50 S lies more surely than where.

If the errors followed a normal law with this SD, *k* would be 2.64 and 1.96. In the pilot those of
S, and those beside "no label", are larger on both lines, and a few are far larger. A line holds, or
does not, the few images of a defect that bear another name; images that follow each other share a
part, which no block of CR7-DET tells; and X-SDD has few blocks.

The outside images are taken as they are: nothing here says what other outside images would give.

## Printed without a reading

S and the AUROC of every head, of "no label" and of each of its two scores; the share of each usual
defect that each of them names; the outside head taught by each outside set alone, where there are
two; the outside images together with three labels of the line's own; and the 20 pairs of a unit of
the new defect and of an outside one under its name whose vectors are the nearest.

## The pilot, on invented vectors

`run_outside_names.py --pilot` runs this procedure on vectors that are drawn at will
(`steeldefect_perception/invented.py`), with the units and the blocks of the run, and 60 repetitions
in the place of 1,000. No image is read. The defects lie as far apart as on NEU-DET, or closer. The
name carries nothing, half or all of the mean of the defect from one set to another, or its kinds
too. For each of these eight settings and each case, 20 worlds are drawn, and the truth is what the
procedure gives on average on 20 new lines of the same world.

To find *k*, each error is counted in its SD. Those of a line, its three cases together, are divided
by their root mean square, or by 1 if this is less. The two lines are then put together, and *k* is
the error whose rank among the *n* is that share of *n* + 1, rounded up, or the largest, times the
root mean square of the line. The run uses the *k* of all the worlds. To see what they are worth,
each half of the worlds is read here with the *k* of the other half. Over the six cases together,
the intervals then hold the truth as often as they say whatever an estimate and its SD are worth,
for *k* is found so. The table shows how evenly they do, and how large the errors of each case are,
as their root mean square in SDs.

| Case | S: its errors, in SDs | *k* | Its intervals that hold the truth | The same, nearer to 0 or 1 | S at 0.30 or more from 0.50, said on its side | All the S: said on their side | On the other | Not shown |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.01 | 3.09 | 66 of 66 | 86 of 94 | 116 of 116 | 136 | 0 | 24 |
| 2 | 0.96 | 3.09 | 55 of 55 | 87 of 105 | 121 of 121 | 133 | 0 | 27 |
| 3 | 1.27 | 3.09 | 54 of 54 | 97 of 106 | 125 of 125 | 137 | 0 | 23 |
| 4 | 1.34 | 3.89 | 55 of 55 | 98 of 105 | 128 of 128 | 145 | 0 | 15 |
| 5 | 1.28 | 3.89 | 58 of 58 | 95 of 102 | 120 of 120 | 144 | 0 | 16 |
| 6 | 1.45 | 3.89 | 75 of 76 | 79 of 84 | 110 of 110 | 130 | 0 | 30 |

| Case | Beside "no label": the errors, in SDs | *k* | Intervals that hold the truth | Beside own labels: largest *k* | Intervals that hold the truth | Frame |
|---|---|---|---|---|---|---|
| 1 | 1.02 | 2.13 | 152 of 160 | 2.18 | 462 of 480 | 0.51 and 0.51 |
| 2 | 1.06 | 2.13 | 152 of 160 | 2.18 | 446 of 480 | 0.50 and 0.50 |
| 3 | 1.20 | 2.13 | 150 of 160 | 2.18 | 465 of 480 | 0.49 and 0.49 |
| 4 | 1.29 | 3.07 | 156 of 160 | 2.46 | 463 of 480 | 0.48 and 0.52 |
| 5 | 1.45 | 3.07 | 153 of 160 | 2.46 | 463 of 480 | 0.51 and 0.49 |
| 6 | 1.92 | 3.07 | 149 of 160 | 2.46 | 442 of 480 | 0.51 and 0.48 |

How many worlds end with "load the outside images":

| Case | The name carries nothing | Half of the mean | All of it | Its kinds too |
|---|---|---|---|---|
| 1 | 1 of 40 | 8 of 40 | 36 of 40 | 40 of 40 |
| 2 | 1 of 40 | 15 of 40 | 36 of 40 | 40 of 40 |
| 3 | 0 of 40 | 20 of 40 | 39 of 40 | 40 of 40 |
| 4 | 0 of 40 | 10 of 40 | 33 of 40 | 40 of 40 |
| 5 | 0 of 40 | 14 of 40 | 33 of 40 | 40 of 40 |
| 6 | 0 of 40 | 4 of 40 | 17 of 40 | 39 of 40 |

*The frame* is the AUROC when the name carries nothing and every outside image teaches "the new
defect", on average over 400 other worlds, for defects as far apart as on NEU-DET and for closer
ones. It is near 0.50 if each set is seen in a frame of its own. Seen from all its images, the new
defect among them, a set would give a head that calls new whatever is outside, with an AUROC near 1.

The code held what the pilot had to show before it ran. In each case, the errors of S, and those
beside "no label", are at most 2.5 of their SDs, as their root mean square; an S that lies 0.30 or
more from 0.50 is said on its side in at least 90% of the worlds; at least 85% of the intervals of
each figure hold the truth; and the frame is between 0.45 and 0.55 at both distances. Over the six
together, at most 5% of the worlds where the name carries nothing end with "load". The run does not
start if one of these is not met, nor if its code, its design, its units or its search are not those
of the pilot.

These worlds are where the size of an effect is known. They do not foretell what the real images
give.

A draft of this page had three of the six cases, intervals of 2.39 and 1.96 SDs, a frame read on 20
worlds, and asked for five blocks in a half. A review tried it on invented vectors: the intervals
held the truth too seldom, chance alone refused the frame five times in six, and the scratches of
X-SDD leave four blocks. The SD was then multiplied by a factor of 1 or more, 2.64 and 1.96 being
kept. On 360 more worlds, each half read with the other, 129 of 134 intervals of S held the truth,
where one asked for 131. The present *k* was chosen among five ways on these same worlds: with the
same halves it holds 133. Over 1,000 halvings drawn at random the two hold 130.9 and 131.6 on
average, so these worlds hardly tell them apart.

A second review showed that a rule on this count fails by chance alone, whatever S is worth. The
first three rules above took its place. Tried on pilots drawn from the 360 worlds, they refuse a
right code at most two or three times in a hundred. They always refuse one whose SDs are half of
what they should be, or whose S is 0.50, turned over or taken from another world. An S 0.05 too high
passes one time in three. Every change was made before any image was embedded, and the worlds of
this pilot are new.

## What stops the run, and what makes it void

The run stops before any number if this plan, its code or its lists are not committed and pushed, if
a file is not the one whose SHA-256 its list gives, if a half would hold fewer than four blocks of
the new defect (it holds 8, 4, 6, 115, 129 and 118), if one of numpy, scipy, scikit-learn, pandas,
pillow, torch and timm is not at the version of `requirements-lock.txt`, or if the summary of an
earlier run is there. If the plan or the code changes while it runs, it is void. After a crash it is
run again with the same code and seeds, and this page says so.

An AUROC of 0.995 or more, for a head that images under the right name have taught, is given with
what the nearest pairs of its case show, once they have been looked at. This look comes after the
numbers, so it changes no reading and no count.

## Expected

Scratch at X-SDD does best, through the dark lines of CR7-DET, and NEU-DET alone fails there. Pits
fail. Scale and inclusion are open. "No label" is hard to beat.

## What it cannot say

- Anything about a customer's line, a coil or a cause. Two sets play the line, for four names and
  one backbone.
- Six separate things. Cases 2 and 4 use the same images, each set being the line in its turn, and
  so do cases 3 and 5.
- What a clean strip gives: the three sets show none. At the bar of this page, a head that names 80%
  of a defect is right 57% of the time when the defect is one image in seven, and 7% when it is one
  in a hundred.
- What the bar would be on a line. It is set here on the tested half itself, whose usual units bear
  their names; and it is a mean, so one usual defect may be named more often than one time in ten if
  the others are not.
- That the defect would be found on a strip. The images of NEU-DET and of X-SDD were cut around
  their defect, and at CR7-DET the window is placed with the annotator's box.
- That a word means one defect. Red iron is an oxide too: called scale, it counts as an error here,
  and it may not be one for the steel.
- That a block is a coil. No set gives a coil number. In case 2, one block of 59 units makes a third
  of S. At CR7-DET, a defect that runs along the strip through several photographs was joined only
  where the audit could tell it.
- That DINOv2 had never seen these photographs. Its training images were gathered from the web, and
  no list of them was searched.

## Results

Run on 30 December 2026, at commit `26a1871`, in 122 minutes. The computer slept for 98 of them, its
lid closed; the same processes then went on to the end, and no task was run again. Every number
below is in `results/strips/outputs_outside_names_summary.json`, with the share of each usual defect
that each head names and the 20 nearest pairs of each case. The names of the sets were matched by
hand before the run. CR7-DET's notice describes its *linear* defects as scratches, made "by rollers
or other structures".

These numbers were then computed a second time, by other code written from this plan and from a
second embedding of the images. Each S is the same but one, which no reading uses and which differs
by 0.0006 (case 1, no label, the two together). Each AUROC agrees to 0.00001, each SD to 0.02% of
itself, and every reading is the same.

**1. Would they have named it?**

| Case | The line | The new defect | S | Its interval | Reading |
|---|---|---|---|---|---|
| 1 | X-SDD | oxide scale of temperature system | 0.71 | 0.51 to 0.92 | would have named it |
| 2 | X-SDD | surface scratch | 0.99 | 0.98 to 1.00 | would have named it |
| 3 | X-SDD | slag inclusion | 0.04 | 0.00 to 0.10 | would not have named it |
| 4 | CR7-DET | linear | 0.65 | 0.48 to 0.81 | not shown |
| 5 | CR7-DET | inclusions | 0.02 | 0.00 to 0.06 | would not have named it |
| 6 | CR7-DET | pits | 0.07 | 0.00 to 0.13 | would not have named it |

The interval lies above 0.50 in cases 1 and 2: the outside images would have named the defect; it
lies below 0.50 in cases 3, 5 and 6: they would not; it holds 0.50 in case 4, where nothing is
shown. The six intervals of S share an error of 5% where S lies between 0.10 and 0.90. Nearer to 0
or 1, in cases 2, 3, 5 and 6, an interval says the side of 0.50 more surely than the value, and an
end that would lie below 0 or above 1 is written 0 or 1.

In case 1 the lower end, 0.5065, is close to the bar. The SD of 1,000 repetitions is known to about
2%, and this alone moves the end by 0.005. *k* is known less well: it rests on the third largest of
the pilot's 364 errors, and 3.2% more would bring the end to 0.50.

**2. What are they worth?** Differences of AUROC, each interval at 95% and taken by itself.

| Case | AUROC of the outside head | less no label | less 1 label of its own | less 3 labels of its own | less 10 labels of its own |
|---|---|---|---|---|---|
| 1 | 0.915 | −0.006 (−0.065 to +0.052) | −0.080 (−0.105 to −0.054) | −0.082 (−0.108 to −0.056) | −0.084 (−0.113 to −0.056) |
| 2 | 0.987 | +0.085 (+0.034 to +0.136) | −0.006 (−0.015 to +0.003) | −0.012 (−0.019 to −0.005) | −0.013 (−0.020 to −0.006) |
| 3 | 0.370 | −0.612 (−0.706 to −0.517) | −0.586 (−0.688 to −0.485) | −0.612 (−0.705 to −0.519) | −0.623 (−0.714 to −0.533) |
| 4 | 0.897 | +0.011 (−0.038 to +0.060) | +0.034 (−0.012 to +0.079) | −0.032 (−0.076 to +0.011) | −0.077 (−0.106 to −0.049) |
| 5 | 0.347 | −0.579 (−0.643 to −0.515) | −0.439 (−0.495 to −0.382) | −0.536 (−0.605 to −0.467) | −0.598 (−0.654 to −0.541) |
| 6 | 0.451 | −0.443 (−0.517 to −0.369) | −0.375 (−0.433 to −0.316) | −0.456 (−0.521 to −0.391) | −0.508 (−0.562 to −0.454) |

Beside "no label", the outside head tells the new defect better in case 2; worse in cases 3, 5 and
6; nothing is shown in cases 1 and 4. Beside one label of the line's own, the outside head tells the
new defect worse in cases 1, 3, 5 and 6; nothing is shown in cases 2 and 4. Beside three labels of
the line's own, the outside head tells the new defect worse in cases 1, 2, 3, 5 and 6; nothing is
shown in case 4. Beside 10 labels of the line's own, the outside head tells the new defect worse in
cases 1, 2, 3, 4, 5 and 6.

**3. Is it the name?** The S of each.

| Case | The right name, at its best | The best of the other names | That do as well |
|---|---|---|---|
| 1 | 0.71 (all its sets) | 0.85 (NEU-DET's pitted_surface) | 2 of 5 |
| 2 | 0.99 (all its sets) | 0.34 (CR7-DET's pits) | none of 9 |
| 3 | 0.12 (NEU-DET alone) | 0.64 (NEU-DET's scratches) | 3 of 9 |
| 4 | 0.74 (X-SDD alone) | 0.42 (NEU-DET's crazing) | none of 9 |
| 5 | 0.03 (X-SDD alone) | 0.49 (X-SDD's iron sheet ash) | 6 of 9 |
| 6 | 0.07 (all its sets) | 0.44 (NEU-DET's rolled-in_scale) | 3 of 5 |

In cases 2 and 4, no other name does as well as the right one, out of 9 and 9. In cases 1, 3, 5 and
6, another name does: nothing shows there that the right one matters.

**4. What a line would do.**

A line would load the outside images before the first coil in case 2. In cases 1, 3, 4, 5 and 6:
hold the coils, label, and fit again. The plan adds "as the loop does", which is not exact: the loop
labels and fits again, but it holds no coil. And the rule is read after the fact, from labels of the
new defect that a line does not have before the first coil.

**Without a reading: S, then the AUROC, of every head but those taught by another name, which the
summary gives.**

| Taught by | Case 1 | Case 2 | Case 3 | Case 4 | Case 5 | Case 6 |
|---|---|---|---|---|---|---|
| Outside, all its sets | 0.71 / 0.915 | 0.99 / 0.987 | 0.04 / 0.370 | 0.65 / 0.897 | 0.02 / 0.347 | 0.07 / 0.451 |
| Outside, NEU-DET alone | - | 0.88 / 0.954 | 0.12 / 0.492 | 0.28 / 0.736 | 0.02 / 0.359 | - |
| Outside, X-SDD alone | - | - | - | 0.74 / 0.931 | 0.03 / 0.350 | - |
| Outside, CR7-DET alone | - | 0.96 / 0.977 | 0.01 / 0.238 | - | - | - |
| Outside, with 3 labels of its own | 0.99 / 0.995 | 1.00 / 0.995 | 0.64 / 0.893 | 0.85 / 0.954 | 0.40 / 0.724 | 0.59 / 0.833 |
| 1 label of its own | 0.99 / 0.994 | 0.99 / 0.993 | 0.87 / 0.957 | 0.63 / 0.863 | 0.45 / 0.786 | 0.55 / 0.826 |
| 3 labels of its own | 0.99 / 0.997 | 1.00 / 0.999 | 0.95 / 0.982 | 0.79 / 0.929 | 0.68 / 0.883 | 0.73 / 0.907 |
| 10 labels of its own | 1.00 / 0.999 | 1.00 / 1.000 | 0.98 / 0.994 | 0.92 / 0.974 | 0.84 / 0.945 | 0.87 / 0.959 |
| No label: the softmax | 0.80 / 0.934 | 0.75 / 0.933 | 0.87 / 0.953 | 0.73 / 0.926 | 0.76 / 0.926 | 0.47 / 0.827 |
| No label: the nearest image | 0.15 / 0.762 | 0.13 / 0.721 | 0.88 / 0.964 | 0.32 / 0.720 | 0.34 / 0.791 | 0.50 / 0.835 |
| No label: the two together | 0.73 / 0.921 | 0.58 / 0.902 | 0.96 / 0.982 | 0.60 / 0.886 | 0.76 / 0.926 | 0.63 / 0.894 |

**The mistakes of the outside head, and the nearest pair of each case.**

| Case | The usual defect that the outside head names most | Its share | The nearest of the pairs, cosine | Its files |
|---|---|---|---|---|
| 1 | iron sheet ash | 0.37 | 0.781 | `x_sdd: oxide scale of temperature system/7019.jpg` and `neu_det: rolled-in_scale/rolled-in_scale_244.jpg` |
| 2 | slag inclusion | 0.32 | 0.925 | `x_sdd: surface scratch/4018.jpg` and `cr7_det: image/linear170.jpg` |
| 3 | iron sheet ash | 0.36 | 0.832 | `x_sdd: slag inclusion/1193.jpg` and `cr7_det: image/inclusions38.jpg` |
| 4 | pits | 0.17 | 0.925 | `cr7_det: image/linear170.jpg` and `x_sdd: surface scratch/4018.jpg` |
| 5 | oil spots | 0.20 | 0.836 | `cr7_det: image/inclusions34.jpg` and `neu_det: inclusion/inclusion_227.jpg` |
| 6 | macular | 0.32 | 0.761 | `cr7_det: image/pits165.jpg` and `neu_det: pitted_surface/pitted_surface_157.jpg` |

An AUROC of 0.995 or more was reached in cases 1 and 2, by the outside images together with three
labels of the line's own; these three labels alone reach 0.997 and 0.999. The twenty nearest pairs
of each of these two cases were looked at, side by side: none is one photograph. Two surfaces that
differ show small dark marks in most pairs of case 1, and a thin dark line or two in case 2.

**Beside what was expected.**

Scratch at X-SDD does best, as expected: S is 0.99. CR7-DET alone gives 0.96 there. NEU-DET alone
was expected to fail there, for its scratches are lighter than the strip and those of X-SDD darker.
It does not: it gives 0.88, for which no interval was planned. Pits were expected to fail, and they
do: S is 0.07, and its interval lies below 0.50. Scale and inclusion were open. Scale is named, S
being 0.71, but two other names of NEU-DET do as well. Inclusion is not, on either line: S is 0.04
and 0.02, and the AUROC 0.370 and 0.347. A head taught by the inclusions of the other sets ranks a
usual image above one of the line's inclusions more often than below. "No label" was expected to be
hard to beat: the outside head is shown better than it in case 2 only.
