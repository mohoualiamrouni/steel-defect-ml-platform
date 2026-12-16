"""Near-duplicate images: pairs that share a region of pixels.

NEU-DET's images are crops of larger strip images, and some crops overlap: a pool image and a
test image cut from the same place would let the test score what the pool already showed.
Two images are near-duplicates when, for some shift that leaves an overlap of at least
:data:`MIN_OVERLAP_AREA` pixels (each side at least :data:`MIN_OVERLAP_SIDE` pixels), the
Pearson correlation of their overlapping pixels reaches a threshold. The threshold comes
from a null: the same search between images of one class, one of them turned by 180°,
which keeps the texture and destroys any shared region (:func:`null_peak_correlations`).

Every pair is searched at every allowed shift. The cross-correlations come from FFTs of
side :data:`FFT_SIDE`, large enough that no allowed shift meets its alias; the sums over
each overlap come from integral images, in double precision. The products of the search
are in single precision: the peaks are within 1e-4 of the double-precision correlation
(the tests check it). Groups are the connected components of the near-duplicate pairs
(:func:`groups`).
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

SIDE = 200
MIN_OVERLAP_SIDE = 50
MIN_OVERLAP_AREA = 10_000
MAX_SHIFT = SIDE - MIN_OVERLAP_SIDE
#: 200 + 150: a shift of at most 150 never meets its alias, 350 away.
FFT_SIDE = SIDE + MAX_SHIFT
#: The circular index of each shift from -MAX_SHIFT to MAX_SHIFT.
_ORDER = np.r_[FFT_SIDE - MAX_SHIFT:FFT_SIDE, 0:MAX_SHIFT + 1]


def load_grey(paths: Sequence) -> np.ndarray:
    """The images as grey levels, ``(n, 200, 200)`` float64, each minus its own mean (the
    correlation does not depend on it; the sums keep their precision)."""
    from PIL import Image

    out = np.empty((len(paths), SIDE, SIDE), dtype=np.float64)
    for k, p in enumerate(paths):
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"), dtype=np.float64)
        if a.shape != (SIDE, SIDE):
            raise ValueError(f"{p}: {a.shape[1]} x {a.shape[0]} pixels, not {SIDE} x {SIDE}")
        out[k] = a - a.mean()
    return out


def _shifts() -> np.ndarray:
    return np.arange(-MAX_SHIFT, MAX_SHIFT + 1)


def _overlap_counts() -> Tuple[np.ndarray, np.ndarray]:
    """For each shift (dy, dx): the number of overlapping pixels, and whether it is allowed."""
    side = SIDE - np.abs(_shifts())
    n = np.outer(side, side).astype(np.float64)
    return n, n >= MIN_OVERLAP_AREA


def _window_sums(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each image a and shift k = (dy, dx): the sums of a and of a² over the rows
    ``[max(0, dy), SIDE + min(0, dy))`` and the columns likewise, the part of a that meets
    b when ``a[y + dy, x + dx]`` faces ``b[y, x]``."""
    k = _shifts()
    lo = np.maximum(0, k)
    hi = SIDE + np.minimum(0, k)
    out = []
    for values in (images, images * images):
        S = np.zeros((len(images), SIDE + 1, SIDE + 1))
        S[:, 1:, 1:] = values.cumsum(axis=1).cumsum(axis=2)
        out.append(S[:, hi[:, None], hi[None, :]] - S[:, lo[:, None], hi[None, :]]
                   - S[:, hi[:, None], lo[None, :]] + S[:, lo[:, None], lo[None, :]])
    return out[0], out[1]


def _circular(maps: np.ndarray) -> np.ndarray:
    """Maps indexed by shift (-MAX_SHIFT..MAX_SHIFT) laid out as the circular
    cross-correlation is, float32; the indices no allowed shift reaches hold 0."""
    out = np.zeros((len(maps), FFT_SIDE, FFT_SIDE), dtype=np.float32)
    out[:, _ORDER[:, None], _ORDER[None, :]] = maps
    return out


def _role_maps(images: np.ndarray):
    """What the correlation needs of each image besides the cross-correlation.

    As first image a: ``ia = 1 / ||a_k - mean||`` and ``ma = mean(a_k) * ia`` over its
    overlap a_k at each shift k; as second image b, whose overlap at k is its window at -k:
    ``ib`` likewise and ``sb = sum(b_k) * ib``. Then the correlation at k is
    ``cross * ia * ib - ma * sb``. A shift that is not allowed, or an overlap with no
    variance, gets 0 everywhere, hence a correlation of 0.
    """
    S, S2 = _window_sums(images)
    n, allowed = _overlap_counts()
    ss = S2 - S * S / n                       # sum of squared deviations over the overlap
    ok = allowed[None] & (ss > 1e-6 * n)
    inv = np.where(ok, 1.0 / np.sqrt(np.where(ok, ss, 1.0)), 0.0)
    first = (_circular(inv), _circular(S / n * inv))
    second = (_circular(inv[:, ::-1, ::-1]), _circular((S * inv)[:, ::-1, ::-1]))
    return first, second


def _spectra(images: np.ndarray) -> np.ndarray:
    import scipy.fft

    return scipy.fft.rfft2(np.asarray(images, dtype=np.float32), s=(FFT_SIDE, FFT_SIDE),
                           workers=-1)


def _decode(at: np.ndarray) -> np.ndarray:
    """Flat circular indices -> shifts (dy, dx)."""
    rows, cols = np.divmod(at, FFT_SIDE)
    to_shift = np.where(np.arange(FFT_SIDE) <= MAX_SHIFT, np.arange(FFT_SIDE),
                        np.arange(FFT_SIDE) - FFT_SIDE)
    return np.column_stack([to_shift[rows], to_shift[cols]])


def _one_against_block(fa, ia, ma, FB, ib, sb):
    """The peak correlation of one first image against a block of second images (one
    thread: each transform is computed alone, so that the result does not depend on how
    the work is shared)."""
    import scipy.fft

    cross = scipy.fft.irfft2(fa[None] * FB, s=(FFT_SIDE, FFT_SIDE), workers=1)
    cross *= ia[None]
    cross *= ib
    cross -= ma[None] * sb
    flat = cross.reshape(len(FB), -1)
    at = flat.argmax(axis=1)
    return np.maximum(flat[np.arange(len(FB)), at], 0.0), at


def peak_correlations(images: np.ndarray, pairs: Optional[Iterable[Tuple[int, int]]] = None,
                      turn_second: bool = False, block: int = 32,
                      threads: Optional[int] = None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The peak correlation of each pair ``(i, j)`` over the allowed shifts.

    With ``pairs=None``, every pair ``i < j``. With ``turn_second``, image j is turned by
    180° first (the null). Returns ``(pairs (m, 2), peak (m,), shift (m, 2))`` sorted by
    pair, the shift ``(dy, dx)`` being the one at which ``a[y + dy, x + dx]`` faces
    ``b[y, x]``; a peak below 0 is reported as 0. The images are taken by blocks of
    ``block``, so that each spectrum is computed once per block of first images, and the
    first images of a block are shared among ``threads`` threads (default: up to 8). Each
    pair is computed the same way whatever the number of threads.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    threads = threads or min(8, os.cpu_count() or 1)
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 3 or images.shape[1:] != (SIDE, SIDE):
        raise ValueError(f"images must be (n, {SIDE}, {SIDE})")
    m = len(images)
    if pairs is None:
        want = np.triu(np.ones((m, m), dtype=bool), 1)
    else:
        want = np.zeros((m, m), dtype=bool)
        for i, j in pairs:
            if i == j:
                raise ValueError(f"pair ({i}, {j}) pairs an image with itself")
            want[int(i), int(j)] = True
    second = images[:, ::-1, ::-1] if turn_second else images
    out_pairs, out_peak, out_shift = [], [], []
    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, m, block):
            rows = np.arange(start, min(m, start + block))
            cols = np.flatnonzero(want[rows].any(axis=0))
            if len(cols) == 0:
                continue
            FA = _spectra(images[rows])
            (ia, ma), _ = _role_maps(images[rows])
            for cstart in range(0, len(cols), block):
                cb = cols[cstart:cstart + block]
                b_images = np.ascontiguousarray(second[cb])
                FB = np.conj(_spectra(b_images))
                _, (ib, sb) = _role_maps(b_images)
                tasks = []
                for a, i in enumerate(rows):
                    sel = np.flatnonzero(want[i, cb])
                    if len(sel) == 0:
                        continue
                    every = len(sel) == len(cb)
                    tasks.append((i, sel, pool.submit(
                        _one_against_block, FA[a], ia[a], ma[a],
                        FB if every else FB[sel], ib if every else ib[sel],
                        sb if every else sb[sel])))
                for i, sel, task in tasks:
                    peak, at = task.result()
                    out_pairs.append(np.column_stack([np.full(len(sel), i), cb[sel]]))
                    out_peak.append(peak)
                    out_shift.append(_decode(at))
    if not out_pairs:
        return np.zeros((0, 2), int), np.zeros(0), np.zeros((0, 2), int)
    P = np.concatenate(out_pairs)
    order = np.lexsort((P[:, 1], P[:, 0]))
    return (P[order], np.concatenate(out_peak).astype(np.float64)[order],
            np.concatenate(out_shift).astype(int)[order])


def correlation_at(a: np.ndarray, b: np.ndarray, dy: int, dx: int) -> float:
    """The Pearson correlation of the pixels where ``a[y + dy, x + dx]`` faces ``b[y, x]``,
    in double precision: the check of a peak."""
    ya = slice(max(0, dy), SIDE + min(0, dy))
    xa = slice(max(0, dx), SIDE + min(0, dx))
    yb = slice(max(0, -dy), SIDE + min(0, -dy))
    xb = slice(max(0, -dx), SIDE + min(0, -dx))
    return float(np.corrcoef(a[ya, xa].ravel(), b[yb, xb].ravel())[0, 1])


def null_peak_correlations(images: np.ndarray, classes: Sequence[int], block: int = 64
                           ) -> np.ndarray:
    """The peak correlation of every same-class pair, the second image turned by 180°: what
    the search finds between two images of one texture that share no pixel."""
    classes = np.asarray(classes)
    pairs = [(i, int(j)) for i in range(len(classes))
             for j in np.flatnonzero(classes == classes[i]) if j > i]
    return peak_correlations(images, pairs, turn_second=True, block=block)[1]


def threshold_from_null(null_peaks: np.ndarray) -> float:
    """The smallest hundredth above the largest null peak: no null pair reaches it."""
    top = float(np.max(null_peaks))
    k = int(np.floor(top * 100.0)) + 1
    while k / 100.0 <= top:
        k += 1
    return k / 100.0


def groups(n: int, pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    """The connected components of ``pairs`` over ``n`` items: each item's label is the
    smallest index of its component (an item in no pair is its own component)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.asarray([find(x) for x in range(n)])


def group_members(labels: np.ndarray) -> List[np.ndarray]:
    """The components with more than one member, each sorted, ordered by smallest member."""
    out = []
    for root in np.unique(labels):
        members = np.flatnonzero(labels == root)
        if len(members) > 1:
            out.append(members)
    return out
