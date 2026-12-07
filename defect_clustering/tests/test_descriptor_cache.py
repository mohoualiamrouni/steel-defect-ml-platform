"""The cached segmentation descriptors are reused only for the inputs that made them."""
import shutil

import numpy as np

from defect_clustering.data import defect_dataset
from defect_clustering.data.defect_dataset import DefectDataset
from defect_clustering.tests.synthetic_set import small_config


def test_the_descriptor_cache_follows_its_inputs(small_synthetic_set, tmp_path, monkeypatch):
    syn = tmp_path / "copy"
    shutil.copytree(small_synthetic_set, syn, ignore=shutil.ignore_patterns("out*"))
    config = small_config(syn)
    first = DefectDataset(config).load()["seg_features"]

    calls = []
    original = defect_dataset._extract_seg_features_from_mask
    monkeypatch.setattr(defect_dataset, "_extract_seg_features_from_mask",
                        lambda m, **k: calls.append(1) or original(m, **k))
    np.testing.assert_array_equal(DefectDataset(config).load()["seg_features"], first)
    assert calls == []                                        # served from the cache

    # One mask changes, with the same image ids and count: the old cache, keyed on its
    # shape, was reused.
    mask_file = sorted((syn / "masks").glob("*.npy"))[0]
    np.save(mask_file, np.zeros_like(np.load(mask_file)))
    DefectDataset(config).load()
    assert len(calls) == len(first)                           # all recomputed

    calls.clear()
    config.seg_aggregation = "mean" if config.seg_aggregation != "mean" else "mean_max"
    DefectDataset(config).load()
    assert len(calls) == len(first)
