# Two more public sets of strip images: what their files hold

The first results on real images in this repository all come from one set, NEU-DET. Two other public
sets hold photographs of steel strip, with the names that their authors gave to the defects. Before
anything was learned from them, their files were read to the pixel. This page gives the counts, with
no model and no score. Then comes H10: [what their images are worth to a line that meets a defect it
has never labelled](#h10-would-their-images-have-named-a-defect-that-a-line-never-labelled).

| Set | Product | Files | Names | Licence | Source |
|---|---|---|---|---|---|
| X-SDD | hot-rolled strip | 1,360 images of 128 × 128 | 7, one folder each | Apache-2.0 | [GitHub](https://github.com/Fighter20092392/X-SDD-A-New-benchmark), commit `adf8808`; Feng, Gao and Luo, *Symmetry* 13(4), 706, 2021 |
| CR7-DET | cold-rolled strip | 4,140 images of 400 × 400, 11,020 boxes | 7, in the file names | CC BY 4.0 | [Zenodo 14263276](https://doi.org/10.5281/zenodo.14263276), Jiang, Wang and Chen, 2024 |

The images are not in this repository, but for the three files of CR7-DET that the figure below
shows under their licence. What is tracked is a list of the files with their SHA-256
(`steeldefect_perception/manifest/`) and the counts
(`results/strips/outputs_strip_sets_summary.json`). `experiments/strips/run_strip_audit.py` writes
both. The rules are there and in `steeldefect_perception/strips.py`.

## Both sets repeat themselves

Many files show steel that another file of the set shows too: the same pixels, the same place in
another photograph, or the print of the same roll. Draw one file in five at random for a test. **61%
of CR7-DET's test files then share pixels with a file that is left to learn from, and 33% of X-SDD's
show a mark that such a file shows.** Part of the score is read on steel that the model has already
seen.

So each list gives the *group* of a file, in its column `group`: files that show one mark, directly
or through others, are together. **Split these sets by group, not by file.**

| Set | Files | Groups | Files in a group of several |
|---|---|---|---|
| CR7-DET | 4,140 | 1,970 | 3,070 |
| X-SDD | 1,360 | 960 | 549 |

Two names are one group each, whatever their files were found to share: `dents` in CR7-DET, the
print of one tool, and `finishing roll printing` in X-SDD, the print of a roll (both below). Such a
name cannot be learned on one side of a split and tested on the other. And 203 files of `linear` are
one group, by four scratches that come back.

## CR7-DET

![Three files of CR7-DET as published, then the real rows of each at their place on the
strip](strip-sets.jpg)

*Three files that show one piece of strip. Above, as published, with their mirrored rows lightened
here. Below, the real rows of each at their place, with the boxes drawn in it: the marks at columns
290 and 370 have a box in `linear384.jpg` and none in `linear600.jpg`, and the mark at column 530
has one in `linear18.jpg` alone. The columns are counted from the first of these three files; the
piece has five. Photographs: CR7-DET, Jiang, Wang and Chen, 2024, under [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/), cropped and annotated here; the figure is drawn
by `experiments/strips/draw_strip_cut.py`.*

### Two rows in three are a mirror copy

In 3,801 of the 4,140 files, only rows 136 to 263 are a photograph. The 272 others are copies of
them: 256 rows as in a mirror, and the first eight and the last eight the right way up. In four
files of pits, the photograph is rows 78 to 321. The 335 files that are left are real from end to
end.

No row was assumed. Each one from 32 to 368 was tried as the axis of a mirror: about the best one,
the grain of the steel, without its lines, correlates with its copy at 0.77 or more in the mirrored
files, and at 0.45 at most in the others.

### The files are windows that overlap

The files were cut from larger photographs by a window of 400 × 400 pixels, moved by less than its
width. Two files show the same pixels in 2,215 pairs:

- In 62 of them, the two files are one image. In the others the window moved by 200 columns (1,437
  pairs), 100 (328), 300 (166) or some other multiple of 4; in the files that are not mirrored, by
  100, 200 or 300 rows and columns.
- **2,970 of the 4,140 files (72%) share pixels with another one.** Files that share pixels,
  directly or through others, show one *piece* of strip. There are 2,330 pieces, with up to 11
  files; the list gives the piece of each file and its place in it.
- The real rows are 38% of the pixels in the files. When a pixel that several files show counts
  once, 78% of these are left.
- The numbers in the file names do not tell which windows go together, and 12 pieces are filed under
  two names: `inclusions404.jpg` and `linear346.jpg` share 200 columns. A classifier that gives one
  name to an image should leave these pieces out.
- Two windows that touch and share no pixel are two pieces, and no rule links them. A hole or an
  inclusion on their border is then in two halves, one in each file: `punching434.jpg` and
  `punching8.jpg` hold the two halves of one hole, `inclusions309.jpg` and `inclusions13.jpg` those
  of two inclusions. Eight such pairs were looked at, and there are more.

### One mark on two pieces

569 pairs of files, windows of 257 pairs of pieces, show one mark on two pieces. Such files are of
one group.

- **Photographs that follow each other.** The photographs of 128 rows were taken every 111 to 120
  rows of strip, 114 most often: the last 8 to 17 rows of one are the first of the next. 153 pairs
  of files show it: 91 of dents, 26 of punching, 21 of macular, 13 of pits, 2 of linear.
- **Dents**, 348 pairs in all. Looked at one by one, 220 of the 221 pieces show the print of one
  tool, two columns of small teeth, whole or in part; `dents370.jpg` shows another mark. The print
  comes back at other places of the strip, so all the files of this name are one group.
- **Punching**, 147 pairs in all. Sixteen files show one hole, which moves by about twelve rows from
  one photograph to the next (numbers 63, 81, 87, 104, 116, 129, 140, 148, 160, 174, 188, 200, 216,
  368, 500 and 577). They are eleven pieces, and the hole counts eleven times among the defects
  below. And twelve files numbered from 317 to 336 show the places of twelve others, numbered from
  372 to 425 in the same order, about 270 columns aside: another camera, or another pass. So does
  486 with 537. In 33 pairs the holes are alike, and nothing says that the steel is the same: one
  tool punched them, and as many as 34 pairs of holes agree so when one of the two is turned
  (below). These pairs join files that may share no place, which does a split no harm.
- **A texture or a stain that comes back**, 28 pairs of files, windows of 19 pairs of pieces, looked
  at one by one. In 15 of macular and seven of inclusions the two files agree weakly, but all over
  the large area that they share, and their defects are not the same ones: a faint texture that
  comes back, as the print of a roll would. `macular201.jpg` and `macular552.jpg` are such a pair.
  Where no defect lies on the part that both files show, as in `inclusions314.jpg` with 384 and 481,
  a second photograph of one place is not excluded. In the two others of macular, `macular197.jpg`
  with 516 and 584, the last 43 columns of one photograph are the first 43 of 197, dark mark
  included: one place in two photographs. In three of oil spots the stain comes back almost the
  same: `oil spots445.jpg` and `oil spots568.jpg`. The last pair, `oil spots160.jpg` with `oil
  spots496.jpg`, is chance: one shows the left edge of the strip and the other the right one, and
  what agrees is the outline of two stains.
- **Four long scratches** run along the strip on many photographs of `linear`. They are at 0, 140,
  524 and 705 columns from the first one, and each has its slant. The search finds ten pairs of
  files that show them, windows of three pairs of pieces, and misses the others, since a line agrees
  with itself all along. So these pieces were looked for by the scratches themselves: two dark lines
  as far apart as two of the four, within 3 columns, and each as slanted, within 2 columns over the
  128 rows, in one file or in two. 49 pieces show two such lines, four of them in two files only.
  Chance would give about one: with each distance changed by 15 to 60 columns, the same rule finds
  0.9 piece on average. Two more show the last two scratches by eye, in `linear366.jpg` and
  `linear369.jpg`, where one is a bundle of strands. All their files are one group: 51 pieces with
  203 files, which the marks alone left in 46 groups, and 267 of the 700 defects that bear this name
  below. A piece that shows one of the four alone is not told.

### 11,020 boxes, 3,732 defects

| Name | Files | Pieces | Boxes | On real rows | Defects |
|---|---|---|---|---|---|
| dents | 600 | 221 | 1,242 | 603 | 226 |
| inclusions | 600 | 359 | 1,864 | 831 | 613 |
| linear | 600 | 297 | 1,531 | 1,045 | 700 |
| macular | 600 | 337 | 1,426 | 781 | 505 |
| oil spots | 600 | 456 | 1,753 | 969 | 796 |
| pits | 540 | 252 | 1,919 | 702 | 472 |
| punching | 600 | 420 | 1,285 | 600 | 420 |
| all | 4,140 | 2,330 | 11,020 | 5,531 | 3,732 |

Files and pieces are counted under the name of the file, boxes and defects under that of the box:
273 boxes, in 69 files, bear another name than their file.

The boxes were drawn on the mirrored files, so a defect has a box on the real rows and one on each
copy. What is left of a box on the real rows, from three rows on, counts once for a piece of strip:
two boxes of files that share pixels are one defect if they bear one name and overlap there with an
intersection over union of 0.5 or more. If any overlap were enough there would be 3,525 defects, and
at 0.7, 4,191. A defect that was photographed twice counts twice, and so does one that the border of
two windows cuts.

**Three boxes in four are cut.** 4,104 of the 5,531 boxes on the real rows reach an edge of what the
file shows: 3,582 the first or the last real row, 1,397 the left or the right edge. The photograph
ends there, not always the defect, so these boxes say little of its size.

### The same pixels, annotated twice

The pixels that two files share were annotated in each: no two of these files have the same boxes,
even when they are the same image. That gives a measure that few sets offer, how far two annotations
of the same pixels agree. 3,590 boxes lie on such pixels, and each is compared once for each pair of
files that shows it, 5,073 times in all.

- In 95% of these cases the other file has a box that touches it, and in 84% one with an
  intersection over union of 0.5 or more. By name, for the latter: punching 100%, dents 99%, macular
  92%, oil spots 86%, linear 78%, inclusions 77%, pits 66%.
- The two boxes bear one name 2,136 times in 2,138. This says little: a box nearly always bears the
  name of its file, and two files that overlap are nearly always filed under one name.
  `inclusions236.jpg` and `macular522.jpg` are one image under two names, and one mark there bears
  both.

A detection score at 0.5 on this set is to be read beside these figures: for linear, inclusions and
pits, one box in four, or one in three, is not found again by the set's own second annotation.

### What goes with a name besides the defect

The 335 files that are not mirrored are all coded in grey mode and bear three names only: 185 of the
600 files of punching, 136 of inclusions and 14 of oil spots. And 492 files reach beyond the strip,
where the window passed its edge or the end of the photograph: 308 of oil spots, 92 of pits, 28 of
inclusions, 23 of dents, 22 of macular, 19 of linear and none of punching. (In one of them,
`inclusions581.jpg`, the dark columns are a blotch that the window cuts.) A model could learn a name
from these signs without looking at the defect.

## X-SDD

Its files are images of 128 × 128 pixels, and none is mirrored. They repeat each other all the same:

| Name | Files | Groups by their marks | Files in the largest | Copies | Windows of one photograph | Pairs that follow each other |
|---|---|---|---|---|---|---|
| finishing roll printing | 203 | 43 | 75 | - | 3 | not counted |
| iron sheet ash | 122 | 101 | 4 | - | - | 14 |
| oxide scale of plate system | 63 | 61 | 2 | - | - | 2 |
| oxide scale of temperature system | 203 | 178 | 7 | - | - | 25 |
| red iron | 397 | 323 | 3 | 9 | 2 | 60 |
| slag inclusion | 238 | 175 | 6 | - | 3 | 55 |
| surface scratch | 134 | 121 | 4 | - | 2 | 4 |

- **Copies.** Nine files of red iron are another one, pixel for pixel (2082 to 2085 repeat 2078 to
  2081, and 2210 to 2214 repeat 2205 to 2209).
- **Windows of one photograph.** In ten pairs the two files share pixels as those of CR7-DET do: the
  window moved along the columns alone. Files 2044 and 2045 of red iron are 120 columns apart.
- **Photographs that follow each other.** The files are numbered along the strip. In 160 pairs, the
  last rows of one file, 19 to 35 of them, are the first rows of one that comes one to nine numbers
  later. The light often differs between the two, and the second is moved sideways, by 2 columns or
  more in half of the pairs and by 80 at most. Finishing roll printing is left out of this count,
  since its print comes back at any row: ten of its pairs look like such photographs, files 6043 and
  6046 for one.
- **One place, or one texture, again.** 23 pairs more show one mark, and their numbers say nothing
  of it. In 13 the grain correlates at 0.5 or more over all that both files show: one place
  photographed twice, as files 1106 and 1234 of slag inclusion are. In the 10 others it does at
  less. In three of them the dark marks differ, as in files 4094 and 4118 of surface scratch: a
  texture that comes back, as the print of a roll would. In five, a mark of one file is in the other
  too, as in files 3010 and 3045 of iron sheet ash, and two show no dark mark: one place
  photographed twice is not excluded there.
- **The print of a roll that comes back.** In finishing roll printing, 1,625 pairs of files show one
  mark, most often at another place of the image and on other steel. By their marks the 203 files
  make 43 groups, and this is too many: the prints are faint, and the rule misses some that the eye
  finds. Files 6025 to 6029 show one jagged print and are in several of these groups. So the list
  makes one group of this name.

No group has two names. Two signs go with a name. The 142 PNG files are all in finishing roll
printing, and every other file is a JPEG. Two files are not 128 × 128: `iron sheet ash/3048.jpg`
(122 columns) and `red iron/2041.jpg` (130).

## How the pairs were found, and how sure they are

One search reads both sets. Two files of one name are compared at every shift that leaves about
1,000 pixels of strip in common, along the rows and the columns, and two files of different names at
every second one. On the 128 rows of CR7-DET's photographs this is eight or nine columns: windows
that share fewer are not linked. What is compared is the grain of the steel: a blur of one pixel
less a blur of three, cut so that a strong line weighs no more than the rest, and without the lines
that run along the strip or across it. What two files have in common may be small, and there a high
correlation proves little. So the correlation *r* is weighed by the area of strip that both show:
the *evidence* for a shift is −area × log(1 − *r*²), and 0 when *r* is negative, the area being
counted in blocks of 2 × 2 pixels.

Strong evidence is not enough. Two slanted lines agree all along each other, which says that both
files show a line, and not that they show one place. So what counts is the *lead* of the best shift:
its evidence, less that of the best other one, more than 8 pixels away along the rows or the
columns. **Two files show one mark from a lead of 150 on.** The rule behind this level is given with
the table below. Strong slanted lines can still pass, by the part of their length that a shift along
them loses.

For two photographs that follow each other, which are expected to overlap, 100 is enough.

- In X-SDD, finishing roll printing apart, the second file comes one to nine numbers after the first
  and starts 90 rows or more further down. 160 pairs do, 3 of them with a lead under 150, and none
  is the other way round, with the second file before the first. The turned copies described below
  give one such pair in all.
- In CR7-DET, the two are photographs of 128 rows, 111 to 120 rows apart: 121 pairs are. The numbers
  of the files, which this rule does not read, confirm it: in 46 of these pairs the file that is
  further along the strip comes one to twelve numbers after the other, and in 2 as much before.
- So a lead of 50 is enough in CR7-DET when the numbers say so too. This gives 32 pairs more, where
  2 are numbered the other way round. The turned copies give one such pair in all by these two
  rules.

Those that show the same pixels are told from the others at full resolution: the grain correlates at
0.5 or more and the grey levels differ by less than 4 on average. A file that holds every row of its
photograph must also show the same rows as the other, since its window moved along the columns
alone; this tells apart a few faithful second photographs of dents, that these two levels let
through. In CR7-DET all the pairs kept are at 0.60 or more and 3.7 or less. And in every one the
window moved by a multiple of 4 pixels, of which the search knows nothing: three false pairs in four
would miss it.

**What chance gives.** Each image was also compared with copies of the others, turned left to right,
upside down, or both ways: two photographs of different places share no mark that way. The table
counts, from each lead on, the pairs of files that share no pixel.

| Lead from | X-SDD | left to right | upside down | both ways | CR7-DET | left to right | upside down | both ways |
|---|---|---|---|---|---|---|---|---|
| 100 | 196 | 11 | 6 | 5 | 139 | 23 | 21 | 21 |
| 150 | **180** | **0** | **0** | **0** | **44** | **1** | **2** | **0** |
| 200 | 167 | 0 | 0 | 0 | 12 | 0 | 0 | 0 |
| 250 | 159 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| 300 | 154 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| the strongest | | 130 | 136 | 127 | | 153 | 170 | 134 |

The table leaves out the pairs within a name that shows the work of a tool or of a roll. Two punched
holes are alike wherever they are, and a hole is nearly its own copy when it is turned: from 150 on,
punching has 130 pairs, and 34 at most in a turned copy, dents 297 and 24. Finishing roll printing
has 1,622, and no turned one.

The lead of a mark was chosen on this table, in bold: the first multiple of 50 from which no turned
copy, in either set, gives more than one pair where the images give twenty. A false link costs a
split little, and a missed one lets it test on steel that it has learned: a few false pairs are let
in. At 150 the copies of CR7-DET give 1, 2 and 0 pairs, for the 44 of the images. Two of these false
pairs are of linear, where a copy lays one slanted line on another, and one is of oil spots, by the
outlines of two stains.

Real pairs are left under this level. From 100 to 150, CR7-DET has 95 pairs more, where chance gives
22 at most, and 568 of dents and punching. X-SDD has 16 more, where chance gives 11 at most. Of
CR7-DET's, 15 are of macular and 7 of inclusions and do not follow each other, two names of which
the turned copies give 3 at most from 100 on. So some files that show one place, or the print of one
roll, are still in two groups, and the groups are too many.

The table says nothing of a pattern that the camera leaves in all its photographs: that is no
chance, and the search would find it, at the same rows of two photographs. Prints of tools and files
that share pixels apart, no pair with one mark is there in X-SDD, and four are in CR7-DET, all of
macular, from two pairs of photographs. In one (197 with 516 and 584) the two show one dark mark of
the steel. In the other (243 with 250, 22 with 32), that the camera left what they share is not
excluded.

**What is missed.** Two controls make pairs whose answer is known.

- From each file of CR7-DET, two windows were cut again, 100 columns apart, and coded in JPEG as the
  file was. The search finds the pair in 4,034 of the 4,042 files that show strip there. The others
  are `inclusions221.jpg`, `inclusions600.jpg`, `oil spots286.jpg`, `oil spots384.jpg`, `oil
  spots466.jpg`, `pits216.jpg`, `pits269.jpg`, `pits53.jpg`.
- After each image of X-SDD, a next one was made: its last 24 rows, then the rows of another image,
  coded as the set's JPEG files are. The search finds 1,352 of these 1,358 pairs when the second
  image is not moved sideways, 1,295 when it is moved by 48 columns and 984 by 80. With the numbers
  of the files, from 100 on, it finds 1,355, 1,324 and 1,138.

These pairs are easier than real ones: one photograph makes both files, under one light. Two
photographs of CR7-DET that follow each other have 8 to 17 rows in common, which give little
evidence. And between two files of different names the search sees less of a mark whose shift is
odd. No window of one photograph moved so, and the pieces lose nothing by it.

## What the files do not say

Neither set names its mill, a coil, a date, or the size of a pixel. X-SDD's article does not either,
and its `config.py` names folders `train`, `valid` and `test` that the archive does not hold.
CR7-DET's notice and its record on Zenodo say nothing of the mirrored rows, of the overlaps, of a
split, or of where the 335 other files come from. The notice has one hint, in Chinese, beside the
link to another copy of the set: the images "are to be merged by the user". The article that goes
with the set ([doi:10.1016/j.engappai.2024.109325](https://doi.org/10.1016/j.engappai.2024.109325))
was not read. Photographs of one strip that share no mark are not linked by these rules. This audit
looked for no overlap between the two sets, or with NEU-DET. [H10](protocols/h10-outside-names.md)
looked for one, on the 2,648 images that it takes from the three sets, and found no photograph
that two of them hold.

## The same counts again

```bash
export STEELDEFECT_X_SDD=/path/to/X-SDD/datas        # one folder for each name
export STEELDEFECT_CR7_DET=/path/to/lengzha          # holds image/ and label/
python experiments/strips/run_strip_audit.py --check
```

The command reads the images again and compares what they give with the tracked lists and counts. It
takes about two hours and a quarter on a laptop with 12 cores. The tracked counts were made with
numpy 2.5.5, scipy 1.18.1, pillow 13.0.0, libjpeg 3.2.0; when something differs, the command says
whether these do.

## H10: would their images have named a defect that a line never labelled?

A line has labels of its usual defects, and one that it has never labelled appears on a coil. Would
the images that other public sets hold under this defect's name have named it? **For the scratches
of X-SDD, yes. For its scale, yes too, but two other names do as well. For inclusions and pits, no.
For the linear defects of CR7-DET, it is not shown.**

In each of six cases, X-SDD or CR7-DET plays the line, and one of its defects is the new one. The
other sets, NEU-DET among them, hold images under its name (matched by hand before the run:
CR7-DET's notice describes its *linear* defects as scratches). A head on the loop's frozen backbone
learns the name from these images, against the other defects of their sets and the usual defects of
one half of the line, and is tested on the other half. Then each of those other defects teaches the
name in its turn, in the place of the right one. A search found no photograph that two of the sets
hold. The plan, the code and a pilot on invented vectors were pushed before any image of X-SDD or
CR7-DET was embedded ([protocols/h10-outside-names.md](protocols/h10-outside-names.md)).

*S* is the share of the new defect's images that the head names when it also gives the name, by
mistake, to one image in ten of the usual defects, on average over these defects. The images *would
have named* the defect if the interval of *S* lies above 0.50, and would not if it lies below; if it
holds 0.50, this is *not shown*. The last column is the AUROC of the head, the new defect against a
usual one, less that of a *novelty score* that needs no image of the new defect: H7's two
([the monitoring's page](monitoring.md#h7-two-novelty-scores)), put together.

| Case | The line | The new defect | Its name elsewhere | S, its interval | Reading | AUROC, less that of the novelty score |
|---|---|---|---|---|---|---|
| 1 | X-SDD | oxide scale of temperature system | NEU-DET's rolled-in_scale | 0.71, 0.51 to 0.92 | would have named it | -0.006, -0.065 to +0.052 |
| 2 | X-SDD | surface scratch | NEU-DET's scratches and CR7-DET's linear | 0.99, 0.98 to 1.00 | would have named it | +0.085, +0.034 to +0.136 |
| 3 | X-SDD | slag inclusion | NEU-DET's inclusion and CR7-DET's inclusions | 0.04, 0.00 to 0.10 | would not have named it | -0.612, -0.706 to -0.517 |
| 4 | CR7-DET | linear | NEU-DET's scratches and X-SDD's surface scratch | 0.65, 0.48 to 0.81 | not shown | +0.011, -0.038 to +0.060 |
| 5 | CR7-DET | inclusions | NEU-DET's inclusion and X-SDD's slag inclusion | 0.02, 0.00 to 0.06 | would not have named it | -0.579, -0.643 to -0.515 |
| 6 | CR7-DET | pits | NEU-DET's pitted_surface | 0.07, 0.00 to 0.13 | would not have named it | -0.443, -0.517 to -0.369 |

- **By the plan's rule, a line would load the outside images, before a first coil shows the defect,
  in one case of six**: the scratches of X-SDD (case 2). They are named, none of the nine other
  names of these sets does as well, and the images tell them better than the novelty score does.
  Even so, this head also calls 32% of the slag inclusions scratches. The case rests on 121 images
  in eight blocks, each of which may be one coil.
- In case 1, the interval of *S* barely lies above 0.50: it starts at 0.507. NEU-DET's crazing and
  its pitted surface name this scale at least as often as its rolled-in scale does, so nothing shows
  that the right name matters.
- The inclusions of the other sets name neither X-SDD's nor CR7-DET's (cases 3 and 5), and NEU-DET's
  pitted surface does not name CR7-DET's pits (case 6): *S* is 0.04, 0.02 and 0.07. In these three
  cases the novelty score does better. In case 4, *S* is not shown to lie above 0.50, though no
  other name does as well.
- Ten labels of the line's own tell the new defect better than the outside images in each case,
  three do in cases 1, 2, 3, 5 and 6, and a single one in cases 1, 3, 5 and 6. At CR7-DET such
  labels come from as many groups, not from one coil, which favours them.

All this is told after the fact, from labels of the new defect that a line does not have before that
coil. *S* does not say how many of the names given are right: in case 2, 62% if the new defect is
one image in seven, and 9% if it is one in a hundred. The bar of one in ten was set on the tested
images themselves. The six intervals of *S* share an error of 5% where *S* lies between 0.10 and
0.90; nearer to 0 or 1, in cases 2, 3, 5 and 6, an interval tells the side of 0.50 more surely than
the value. The other intervals are at 95%, each taken by itself.

Two sets play the line, for four names and one backbone, and cases that turn the same two sets
around are not separate evidence. No set says which images come from one coil. The images were cut
around a defect that a person had found, so nothing here says that a detector would have found it,
nor what the head would name on a clean strip.
