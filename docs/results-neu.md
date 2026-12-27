# NEU-DET runs: details and reproduction

The [README](../README.md#results-on-public-real-data-neu-det) gives the results on NEU-DET and the
caveats that go with them. This file holds P2's earlier numbers, H5's weight checks, how far the P1
and P2 numbers reproduce, and how to place NEU-DET's images and build the simulator's manifest
again.

## P2: earlier numbers and the fixes that changed them

The README gives P2's gain on NEU-DET as +0.0048, with a 95% interval from -0.0167 to +0.0144.
Earlier numbers differed:

Setting to zero the Hu invariants that are zero up to floating-point round-off moved the gain from
+0.0064 (interval -0.0143 to +0.0186) to +0.0048: the signed logarithm turned their residues into
features of about 22 in absolute value, with a sign set by round-off, and the largest seventh
invariant over an image's components was such a residue in 90% of the images. The numbers given
before (0.8836 against 0.8765) came from a single seed, the second best of the 20 for the CNN
embedding, and their interval kept the clustering fixed, which leaves out most of the variation of
the gain. Correcting the Hu moments, which repeated each region's size, had moved the gain from
+0.0078 to +0.0065, both on 12 threads. Before a masking bug was fixed, each mask counted as a
single region and the fusion reached 0.8776 (+0.0011, one seed).

## H5: the weights and the reference implementation

DINOv2's weights are checked against their SHA-256 before they are loaded. The embedding
equals that of the reference implementation (Hugging Face transformers) when both
resample the position embedding as DINOv2's own code does; [the protocol's amendment](protocols/h5-perception.md#amendment-before-any-result)
says why that resampling was fixed before any result.

## Reproducing the numbers

The P1 and P2 numbers come from runs of `experiments/neu/run_neu_p1p2.py` from the images, with NumPy,
SciPy, scikit-learn and torch on one thread (the morphology features are still extracted by
one process per core) and the package versions of `requirements-lock.txt`: P1's from a run on
14 December, P2's from a run on 15 December (`--only p2`), after the Hu round-off fix. The
summary records, under `environment`, the versions of Python and of the nine packages the
numbers depend on, with the thread pools, a SHA-256 fingerprint of the 1,800 files and
the origin of the features. How far the numbers reproduce was measured on the development machine, the laptop the README's
Quickstart describes:

- After the run of 14 December, a second run from the images gave the same summary,
  features, per-seed values and P2 table, byte for byte. For P2's numbers of 15
  December, a run that read the CNN embedding from the cache of 14 December and one that
  computed it again from the images gave the same features, embedding and P2 table,
  byte for byte.
- Moving NumPy from 2.5.4 to 2.5.5, as the lock did on 14 December, changed none of the
  numbers: a run from the images gave the same features, per-seed values and P2 table,
  byte for byte.
- The number of threads counts. On the machine's 12 threads, one of the 20 k-means runs
  on the CNN embedding ends in another partition (an NMI of 0.8761, where one thread
  gives 0.8782), and P2's gain, before the Hu round-off fix, was +0.0065, from -0.0141
  to +0.0188. The embedding
  changes too: 45 of its 1,800 rows differ between one thread and twelve, by at most
  2.3e-7. The script therefore runs its numerical libraries on one thread.
- The versions count more, for P1. With scikit-learn 1.8.0, NumPy 2.2.3 and SciPy 1.15.2
  in place of 1.10.0, 2.5.4 and 1.18.1, on the same embeddings, 9 of the 150 per-seed
  macro-F1 values differ, the largest by 0.154 (TypiClust at 50 labels, one seed; its
  mean over the 5 seeds, 0.8627 in the summary published before, is 0.8319 in the README). A
  difference of 2.3e-7 in the embedding changes one value by 0.098 (BADGE at 100 labels,
  one seed). Every value that moved belongs to TypiClust, BADGE or entropy sampling, which
  fit a model before they select (k-means, or a logistic regression on 12 labels);
  random and coreset sampling, which fit none, kept all theirs. In these runs no
  comparison of the README's P1 paragraph changes direction, but its figures do: with the older
  versions, TypiClust's lead at 50 labels is 0.037, not 0.006. Five seeds do not average
  these differences out. Before the Hu round-off fix, on 12 threads, P2 gave the same
  four decimals with the older versions on the earlier feature caches as with the locked
  versions on features computed again from the images.
- Another operating system or processor was not tried. The record names the ones used:
  Windows, an x64 Python on an ARM64 processor.

To reproduce: download the official NEU-DET archive, which is flat (`IMAGES/`,
`ANNOTATIONS/`), and sort the 1,800 images into one folder per class under
`steeldefect_ssl/data/neu_det/raw/`, named after the file-name prefix (`crazing`,
`inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`); the fingerprint
covers these folder names and the archive's file names and contents. Install the locked
versions (see the README's [Quickstart](../README.md#quickstart)), then run `python experiments/neu/run_neu_p1p2.py`: 22 minutes on the
laptop the README's Quickstart describes. The script caches the embeddings and the morphology features
under `defect_clustering/outputs_neu`, each with a record of the versions and of the
fingerprint it was computed from. A later run reads a cache only with its record and for
the same images, and says so in the summary; a cache without a record, as the script
wrote them before, is refused, and `--recompute-features` computes both again. P1 and P2
use all 1,800 images; P4 splits them into its open-set pools from the seed and the sizes
of its configuration, and writes the split in `steeldefect_ssl/data/neu_det/raw/`, next
to the class folders.

To build the coil simulator's manifest again, copy the archive's `ANNOTATIONS/` folder to
`steeldefect_ssl/data/neu_det/annotations/` (ignored by git), or point
`STEELDEFECT_NEU_ANNOTATIONS` at a folder of NEU-DET's annotation files, and run
`python experiments/neu/run_simulator_neu.py`. The pixel search took about 50 minutes on the laptop
the README's Quickstart describes; it is cached under `steeldefect_simulator/outputs`, keyed on the search's
code, and the rest takes a minute. With the same images, the build writes the committed
manifest byte for byte (a test checks it where the images and the cache are).
