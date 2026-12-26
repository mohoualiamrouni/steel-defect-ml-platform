"""Near-duplicate images: pairs that share a region of pixels, as they are or turned.

NEU-DET's images are crops of larger strip images, and most of them overlap another: a pool
image and a test image cut from the same place would let the test score what the pool
already showed. Two images are near-duplicates when, for some shift that leaves an overlap
of at least :data:`MIN_OVERLAP_SIDE` pixels on each side, the Pearson correlation of their
overlapping grey levels reaches the threshold, the second image taken as it is or under one
of the :data:`SYMMETRIES` of the square (the dataset holds turned copies).

Which peaks make near-duplicates is decided in :mod:`linking`, by target and decoy
(``docs/simulator.md``, Amendment 2). This module also keeps the tools of the earlier rules,
whose outcomes the manifest records: a null of phase-randomised surrogates
(:func:`surrogates`, :func:`surrogate_null`), which keep an image's smoothness and share no
region with it, and the threshold of Amendment 1 (:func:`threshold`); and the calibration of
true overlaps, two overlapping crops of an image, each JPEG-encoded again with its
quantisation tables (:func:`overlap_calibration`), which gives the power of a threshold.

Every pair asked is searched at every allowed shift. The cross-correlations come from FFTs
of side :data:`FFT_SIDE`, large enough that no allowed shift meets its alias; the sums over
each overlap come from integral images, in double precision. The products of the search are
in single precision: the peaks are within 1e-4 of the double-precision correlation (the
tests check it). Groups are the connected components of the near-duplicate pairs
(:func:`groups`).
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

SIDE = 200
MIN_OVERLAP_SIDE = 100
MIN_OVERLAP_AREA = MIN_OVERLAP_SIDE * MIN_OVERLAP_SIDE
MAX_SHIFT = SIDE - MIN_OVERLAP_SIDE
#: 200 + 100: a shift of at most 100 never meets its alias, 300 away.
FFT_SIDE = SIDE + MAX_SHIFT
#: The eight symmetries of the square, applied to the second image of a pair: a copy turned
#: or mirrored is a near-duplicate too.
SYMMETRIES = {
    "identity": lambda x: x,
    "rot90": lambda x: np.rot90(x, 1, axes=(-2, -1)),
    "rot180": lambda x: np.rot90(x, 2, axes=(-2, -1)),
    "rot270": lambda x: np.rot90(x, 3, axes=(-2, -1)),
    "flip_rows": lambda x: x[..., ::-1, :],
    "flip_columns": lambda x: x[..., :, ::-1],
    "transpose": lambda x: np.swapaxes(x, -2, -1),
    "antitranspose": lambda x: np.rot90(np.swapaxes(x, -2, -1), 2, axes=(-2, -1)),
}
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
                      symmetry: str = "identity", second: Optional[np.ndarray] = None,
                      block: int = 32, threads: Optional[int] = None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The peak correlation of each pair ``(i, j)`` over the allowed shifts.

    Image i of ``images`` is the first of the pair; image j of ``second`` (default:
    ``images``), under ``symmetry`` (a key of :data:`SYMMETRIES`), the second. With
    ``pairs=None``, every pair ``i < j``. Returns ``(pairs (m, 2), peak (m,), shift (m, 2))``
    sorted by pair, the shift ``(dy, dx)`` being the one at which ``a[y + dy, x + dx]`` faces
    ``b[y, x]`` (b as transformed); a peak below 0 is reported as 0. The images are taken by
    blocks of ``block``, so that each spectrum is computed once per block of first images,
    and the first images of a block are shared among ``threads`` threads (default: up to
    8). Each pair is computed the same way whatever the number of threads.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    threads = threads or min(8, os.cpu_count() or 1)
    images = np.asarray(images, dtype=np.float64)
    second = images if second is None else np.asarray(second, dtype=np.float64)
    for name, arr in (("images", images), ("second", second)):
        if arr.ndim != 3 or arr.shape[1:] != (SIDE, SIDE):
            raise ValueError(f"{name} must be (n, {SIDE}, {SIDE})")
    if symmetry not in SYMMETRIES:
        raise ValueError(f"unknown symmetry {symmetry!r}; one of {sorted(SYMMETRIES)}")
    m, m2 = len(images), len(second)
    if pairs is None:
        if second is not images:
            raise ValueError("pairs must be given when the second images are other images")
        want = np.triu(np.ones((m, m), dtype=bool), 1)
    else:
        want = np.zeros((m, m2), dtype=bool)
        for i, j in pairs:
            if i == j and second is images and symmetry == "identity":
                raise ValueError(f"pair ({i}, {j}) pairs an image with itself")
            want[int(i), int(j)] = True
    second = SYMMETRIES[symmetry](second)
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


def same_class_pairs(classes: Sequence[int]) -> List[Tuple[int, int]]:
    """Every pair ``(i, j)``, ``i < j``, of images of one class."""
    classes = np.asarray(classes)
    return [(i, int(j)) for i in range(len(classes))
            for j in np.flatnonzero(classes == classes[i]) if j > i]


def surrogates(images: np.ndarray, seed: int, index: Sequence[int] = None) -> np.ndarray:
    """A phase-randomised surrogate of each image (Theiler et al. 1992): the same Fourier
    amplitudes, hence the same autocorrelation and smoothness, with phases drawn at random,
    hence no region in common with any image. Each is centred and scaled to its image's
    standard deviation; image k draws its phases from ``(seed, index[k])``."""
    images = np.asarray(images, dtype=np.float64)
    index = range(len(images)) if index is None else index
    out = np.empty_like(images)
    for k, (a, key) in enumerate(zip(images, index)):
        F = np.fft.rfft2(a)
        phases = np.random.default_rng([seed, int(key)]).uniform(0.0, 2 * np.pi, F.shape)
        s = np.fft.irfft2(np.abs(F) * np.exp(1j * phases), s=a.shape)
        s -= s.mean()
        sd = s.std()
        out[k] = s * (a.std() / sd) if sd > 0 else s
    return out


def surrogate_null(images: np.ndarray, classes: Sequence[int], seed: int, block: int = 32
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """The peak correlation of every same-class pair ``(i, j)``, ``i < j``, image j replaced
    by its surrogate: what the search finds between two images of one texture that share no
    pixel. Returns ``(pairs (m, 2), peak (m,))``. The classes are taken one at a time, to
    keep the memory small."""
    classes = np.asarray(classes)
    out_pairs, out_peaks = [], []
    for c in np.unique(classes):
        idx = np.flatnonzero(classes == c)
        sub = np.asarray(images)[idx]
        pairs = [(a, b) for a in range(len(idx)) for b in range(a + 1, len(idx))]
        sur = surrogates(sub, seed, index=idx)
        P, peak, _ = peak_correlations(sub, pairs, second=sur, block=block)
        out_pairs.append(idx[P])
        out_peaks.append(peak)
    if not out_pairs:
        return np.zeros((0, 2), int), np.zeros(0)
    return np.concatenate(out_pairs), np.concatenate(out_peaks)


def overlap_calibration(paths: Sequence, crop: int = 160, offset: Tuple[int, int] = (20, 30)
                        ) -> np.ndarray:
    """The correlation of two overlapping crops of each image, each JPEG-encoded again with
    the image's own quantisation tables: what a true overlap between two crops of one strip
    image, compressed apart, gives. The crops are ``crop`` pixels square, the second shifted
    by ``offset``, so that they share ``(crop - dy) x (crop - dx)`` pixels."""
    import io

    from PIL import Image

    dy, dx = offset
    out = np.empty(len(paths))
    for k, p in enumerate(paths):
        with Image.open(p) as im:
            tables = getattr(im, "quantization", None)
            grey = im.convert("L")
        if grey.size != (SIDE, SIDE):
            raise ValueError(f"{p}: {grey.size}, not {SIDE} x {SIDE}")

        def encoded(box):
            buf = io.BytesIO()
            kwargs = {"qtables": tables} if tables else {"quality": 95}
            grey.crop(box).save(buf, "JPEG", **kwargs)
            buf.seek(0)
            with Image.open(buf) as again:
                return np.asarray(again.convert("L"), dtype=np.float64)

        a = encoded((0, 0, crop, crop))
        b = encoded((dx, dy, dx + crop, dy + crop))
        out[k] = np.corrcoef(a[dy:, dx:].ravel(), b[:crop - dy, :crop - dx].ravel())[0, 1]
    return out


def threshold_from_null(null_peaks: np.ndarray) -> float:
    """The smallest hundredth above the largest null peak: no null pair reaches it."""
    top = float(np.max(null_peaks))
    k = int(np.floor(top * 100.0)) + 1
    while k / 100.0 <= top:
        k += 1
    return k / 100.0


def power_quantile(values: np.ndarray, p: float = 0.01) -> float:
    """The p-quantile of ``values``: the (n + 1)p-th smallest, as the repository's other
    quantiles (``method="weibull"``)."""
    return float(np.quantile(np.asarray(values, dtype=float), p, method="weibull"))


def threshold_from_power(calibration: np.ndarray, classes: Sequence[int],
                         p: float = 0.01) -> float:
    """The largest hundredth at or below the smallest per-class p-quantile of the true
    overlaps' correlations: in every class, at least 1 - p of them reach it."""
    calibration, classes = np.asarray(calibration, dtype=float), np.asarray(classes)
    low = min(power_quantile(calibration[classes == c], p) for c in np.unique(classes))
    k = int(np.floor(low * 100.0 + 1e-9))
    while k / 100.0 > low:
        k -= 1
    return k / 100.0


def threshold(null_peaks: np.ndarray, calibration: np.ndarray, classes: Sequence[int]
              ) -> Tuple[float, float, float]:
    """``(tau, tau_null, tau_power)``, tau the lower of the two: missing a true overlap leaks
    a test image into training, grouping two distinct images only makes a split cautious."""
    tau_null = threshold_from_null(null_peaks)
    tau_power = threshold_from_power(calibration, classes)
    return min(tau_null, tau_power), tau_null, tau_power


def code_digest() -> str:
    """The SHA-256 of this module's code without its docstrings and comments (of its syntax
    tree): what a cache of the search is keyed on, so that rewording a docstring does not
    call for a search again, while any change of code does."""
    import ast
    import hashlib

    with open(__file__, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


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
