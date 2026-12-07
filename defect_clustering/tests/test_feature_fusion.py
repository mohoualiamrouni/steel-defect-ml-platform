"""fuse_features gives its training rows the coordinates that transform_features gives
any row, whatever solver scikit-learn's PCA picks."""
import numpy as np
import pytest
from sklearn.decomposition import PCA

from defect_clustering.features.feature_fusion import fuse_features, transform_features


@pytest.fixture(scope="module")
def blocks():
    # 700 rows and 600 columns with a low-rank structure, as CNN embeddings have: on a
    # matrix this size scikit-learn's PCA chooses its randomized solver.
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(700, 20))
    cnn = latent @ rng.normal(size=(20, 552)) + 0.5 * rng.normal(size=(700, 552))
    seg = latent[:, :8] @ rng.normal(size=(8, 48)) + 0.5 * rng.normal(size=(700, 48))
    return cnn.astype(np.float32), seg.astype(np.float32)


def test_fit_transform_and_transform_disagree_on_this_matrix(blocks):
    # The case the fusion has to handle: here U·S from the decomposition is not X·V.
    z = np.hstack(blocks)
    pca = PCA(n_components=50, random_state=0)
    gap = np.abs(pca.fit_transform(z) - pca.transform(z)).max()
    assert gap > 1e-3


@pytest.mark.parametrize("method", ["concat_scale", "cnn_only"])
def test_training_rows_get_the_coordinates_of_any_row(blocks, method):
    cnn, seg = blocks
    fused, info = fuse_features(cnn, seg, method=method, pca_components=50, random_state=0)
    assert info["pca"] is not None
    np.testing.assert_allclose(transform_features(cnn, seg, info), fused, rtol=0, atol=1e-6)
