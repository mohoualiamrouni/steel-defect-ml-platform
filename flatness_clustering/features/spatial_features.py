"""
Spatial Feature Extraction (for Visualization Only)
====================================================

Downsamples each flatness profile to a fixed-size grid, then applies PCA
to produce a compact embedding (50 dims) used for t-SNE / UMAP plots.

This module is NOT used for clustering — the statistical features from
statistical_features.py are used for that.  The spatial embedding preserves
more visual structure and produces nicer cluster plots.

Downsampling method (controlled by `transform_method`):
    "paa"  (default) — Piecewise Aggregate Approximation (Keogh et al. 2001)
                       Divides the profile into (target_h × target_w) non-overlapping
                       blocks and computes the block mean: it averages the noise of
                       each block and aliases less than interpolation, but lowers the
                       amplitude of patterns narrower than a block.
    "zoom"           — scipy.ndimage.zoom bilinear interpolation (legacy), which
                       samples the profile without averaging it.

Reference:
    Keogh, Chakrabarti, Pazzani & Mehrotra (2001), "Dimensionality Reduction for
    Fast Similarity Search in Large Time Series Databases", Knowledge and Information
    Systems 3(3): PAA on one axis; here on both axes of a profile.

Usage
-----
    from flatness_clustering.features.spatial_features import SpatialFeatureExtractor

    extractor = SpatialFeatureExtractor(target_shape=(32, 64), n_components=50)
    embeddings = extractor.fit_transform(profiles)   # (N, 50) — uses PAA by default
    extractor.save("flatness_clustering/outputs/spatial_pca.joblib")

    # Legacy zoom mode:
    extractor = SpatialFeatureExtractor(target_shape=(32, 64), transform_method="zoom")

    # For new data:
    extractor2 = SpatialFeatureExtractor.load("flatness_clustering/outputs/spatial_pca.joblib")
    new_emb = extractor2.transform(new_profiles)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Tuple

import joblib
import numpy as np
from scipy.ndimage import zoom
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


TransformMethod = Literal["paa", "zoom"]


class SpatialFeatureExtractor:
    """Downsampled-heatmap + PCA embedding for flatness profiles.

    Args:
        target_shape:     (rows, cols) to downsample each profile to.
                          Default (32, 64) produces 2048-dim flattened vectors.
        n_components:     Number of PCA components to keep.
        transform_method: "paa" (default) uses block-mean (PAA) downsampling.
                          "zoom" uses bilinear scipy interpolation (legacy
                          behavior).
    """

    def __init__(
        self,
        target_shape: Tuple[int, int] = (32, 64),
        n_components: int = 50,
        transform_method: TransformMethod = "paa",
        random_state: int = 42,
    ) -> None:
        self.target_shape = target_shape
        self.n_components = n_components
        self.transform_method = transform_method
        self.random_state = random_state
        self._scaler: StandardScaler = StandardScaler()
        self._pca: PCA = PCA(n_components=n_components, random_state=random_state)
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Downsampling
    # ------------------------------------------------------------------

    def _downsample(self, profile: np.ndarray) -> np.ndarray:
        """Resample profile from (W, L) to target_shape."""
        if self.transform_method == "paa":
            return _paa_downsample(profile.astype(np.float32), *self.target_shape)
        else:
            h, w = profile.shape
            zoom_h = self.target_shape[0] / h
            zoom_w = self.target_shape[1] / w
            return zoom(profile.astype(np.float32), (zoom_h, zoom_w), order=1)

    def _downsample_batch(self, profiles: np.ndarray) -> np.ndarray:
        """Downsample (N, W, L) -> (N, target_h * target_w)."""
        flat_dim = self.target_shape[0] * self.target_shape[1]
        result = np.zeros((len(profiles), flat_dim), dtype=np.float32)
        for i, p in enumerate(profiles):
            result[i] = self._downsample(p).ravel()
        return result

    # ------------------------------------------------------------------
    # Fit / transform
    # ------------------------------------------------------------------

    def fit(self, profiles: np.ndarray) -> "SpatialFeatureExtractor":
        """Fit scaler and PCA on a batch of profiles.

        Args:
            profiles: float32 array shape (N, W, L).
        """
        X = self._downsample_batch(profiles)
        X_scaled = self._scaler.fit_transform(X)
        self._pca.fit(X_scaled)
        self._fitted = True
        explained = float(self._pca.explained_variance_ratio_.sum())
        print(f"SpatialFeatureExtractor: PCA variance explained = {explained:.1%}")
        return self

    def transform(self, profiles: np.ndarray) -> np.ndarray:
        """Transform profiles to PCA space.

        Args:
            profiles: float32 array shape (N, W, L).

        Returns:
            Embeddings of shape (N, n_components) float32.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() or load() before transform().")
        X = self._downsample_batch(profiles)
        X_scaled = self._scaler.transform(X)
        return self._pca.transform(X_scaled).astype(np.float32)

    def fit_transform(self, profiles: np.ndarray) -> np.ndarray:
        """Fit then transform."""
        return self.fit(profiles).transform(profiles)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialise to disk with joblib."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "SpatialFeatureExtractor":
        """Load a previously saved extractor."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SpatialFeatureExtractor, got {type(obj)}")
        return obj

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"SpatialFeatureExtractor("
            f"target_shape={self.target_shape}, "
            f"n_components={self.n_components}, "
            f"transform_method={self.transform_method!r}, "
            f"status={status})"
        )


# ---------------------------------------------------------------------------
# PAA downsampling  (Keogh et al. 2001)
# ---------------------------------------------------------------------------

def _paa_downsample(
    profile: np.ndarray,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """Piecewise Aggregate Approximation (PAA) downsampling for 2-D profiles.

    Divides the (H, W) profile into a (target_h × target_w) grid of
    non-overlapping blocks and computes the block mean.

    Compared with scipy.ndimage.zoom at order 1, which samples the profile without
    averaging it:
    - Each output value is the mean of its block: the noise inside a block averages
      out and fine detail aliases less (a block mean is a crude low-pass filter), but
      a pattern narrower than a block loses amplitude.
    - Every input value counts, with the same weight: a narrow peak always adds its
      area to its block, where interpolation may catch it at full height or miss it,
      depending on where the samples fall.

    Args:
        profile:  float32 array of shape (H, W).
        target_h: Number of row blocks (height of output grid).
        target_w: Number of column blocks (width of output grid).

    Returns:
        float32 array of shape (target_h, target_w).

    Raises:
        ValueError: the profile is smaller than the grid; some blocks would be empty and
            their mean NaN.
    """
    H, W = profile.shape
    if H < target_h or W < target_w:
        raise ValueError(f"a profile of shape {profile.shape} is smaller than the "
                         f"{target_h} x {target_w} PAA grid")
    # The blocks of np.array_split: the first (H mod target_h) rows of blocks are one
    # row taller. Block sums by reduceat on each axis, in float64, then the means.
    row_sizes = _split_sizes(H, target_h)
    col_sizes = _split_sizes(W, target_w)
    sums = np.add.reduceat(profile.astype(np.float64), np.cumsum(row_sizes) - row_sizes, axis=0)
    sums = np.add.reduceat(sums, np.cumsum(col_sizes) - col_sizes, axis=1)
    return (sums / np.outer(row_sizes, col_sizes)).astype(np.float32)


def _split_sizes(n: int, parts: int) -> np.ndarray:
    """Sizes of the parts of np.array_split(range(n), parts)."""
    return np.array([n // parts + (1 if i < n % parts else 0) for i in range(parts)])
