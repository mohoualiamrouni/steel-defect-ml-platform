"""The pools are drawn again whenever what they depend on changes, and only then."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from steeldefect_ssl.config import DataConfig
from steeldefect_ssl.data import pool_builder
from steeldefect_ssl.data.pool_builder import PARAMS_FILE, build_pools, load_real_pools


def _small(image_dir, **overrides) -> DataConfig:
    # 48 px: the P1 generators need images of 42 px at least (MIN_IMAGE_SIZE).
    kwargs = dict(image_dir=str(image_dir), image_size=48, n_total_unlabeled=40,
                  n_labeled_per_class=5, n_eval_per_class=2, stream_n=20,
                  novel_frac_in_stream=0.25, seed=0)
    kwargs.update(overrides)
    return DataConfig(**kwargs)


def test_a_size_the_generators_cannot_draw_is_refused_before_anything_is_written(tmp_path):
    # At 32 px the pool builder crashed partway, on a seed-dependent roll mark.
    with pytest.raises(ValueError, match="below 42 px"):
        build_pools(_small(tmp_path / "pools", image_size=32))
    assert not (tmp_path / "pools").exists()


def test_the_config_refuses_it_for_synthetic_data_only():
    from steeldefect_ssl.config import _validate, from_dict

    with pytest.raises(ValueError, match=">= 42 with synthetic data"):
        _validate(from_dict({"data": {"image_size": 32}}))
    _validate(from_dict({"data": {"image_size": 32, "source": "real"}}))   # no generator


@pytest.fixture
def drawn(monkeypatch):
    """The paths of the crops drawn and saved."""
    calls = []
    original = pool_builder._save_gray
    monkeypatch.setattr(pool_builder, "_save_gray",
                        lambda arr, path: calls.append(path) or original(arr, path))
    return calls


def test_the_same_parameters_reuse_the_pools(tmp_path, drawn):
    first = build_pools(_small(tmp_path))
    assert drawn
    assert json.loads((tmp_path / PARAMS_FILE).read_text())["n_total_unlabeled"] == 40
    drawn.clear()
    again = build_pools(_small(tmp_path))
    assert drawn == []
    assert {p: len(df) for p, df in again.items()} == {p: len(df) for p, df in first.items()}


@pytest.mark.parametrize("change", [
    {"seed": 1}, {"image_size": 56}, {"stream_n": 32}, {"n_eval_per_class": 3},
    {"novel_classes": ["scale", "edge_crack"]}, {"regenerate": True},
])
def test_other_parameters_draw_the_pools_again(tmp_path, drawn, change):
    build_pools(_small(tmp_path))
    drawn.clear()
    build_pools(_small(tmp_path, **change))
    assert drawn


def test_a_larger_pool_is_not_served_the_smaller_one(tmp_path):
    # A run asking for more unlabeled crops after a smaller run used to get the smaller
    # pool back: 1,506 crops instead of 4,500 for a --full run after a default one.
    small = build_pools(_small(tmp_path))
    large = build_pools(_small(tmp_path, n_total_unlabeled=160))
    assert len(large["unlabeled"]) >= 160 > len(small["unlabeled"])


def test_other_drawing_code_draws_the_pools_again(tmp_path, drawn, monkeypatch):
    build_pools(_small(tmp_path))
    drawn.clear()
    monkeypatch.setattr(pool_builder, "_code_fingerprint", lambda: "other code")
    build_pools(_small(tmp_path))
    assert drawn


def test_the_record_names_the_tag_and_the_drawing_environment(tmp_path):
    build_pools(_small(tmp_path))
    record = json.loads((tmp_path / PARAMS_FILE).read_text())
    assert record["source_version"] == "synthetic-cal-v1"
    assert set(record["environment"]) == {"python", "platform", *pool_builder.DRAWING_MODULES}


def test_other_library_versions_draw_the_pools_again(tmp_path, drawn, monkeypatch):
    # NumPy promises the same draws for a seed only on the same build.
    build_pools(_small(tmp_path))
    drawn.clear()
    monkeypatch.setattr(pool_builder, "_drawing_environment", lambda: {"numpy": "other"})
    build_pools(_small(tmp_path))
    assert drawn


def test_missing_images_draw_the_pools_again(tmp_path, drawn):
    pools = build_pools(_small(tmp_path))
    Path(pools["eval"]["path"].iloc[0]).unlink()
    drawn.clear()
    build_pools(_small(tmp_path))
    assert drawn


@pytest.fixture
def real_folder(tmp_path):
    """A class-folder dataset: 5 known classes and 1 novel, 12 tiny images each."""
    rng = np.random.default_rng(0)
    root = tmp_path / "real"
    for c in ("a", "b", "c", "d", "e", "novel"):
        (root / c).mkdir(parents=True)
        for i in range(12):
            Image.fromarray(rng.integers(0, 255, (8, 8), dtype=np.uint8)).save(root / c / f"{i:02d}.png")
    return root


def test_the_real_split_follows_the_configuration_and_the_files(real_folder):
    cfg = _small(real_folder, source="real", novel_classes=["novel"],
                 n_eval_per_class=2, n_labeled_per_class=3, novel_frac_in_stream=0.5)
    pools = load_real_pools(cfg)
    assert pools["eval"].groupby("class_name").size().eq(2).all()

    # Another split size: the CSVs of the first call used to come back unchanged.
    cfg.n_eval_per_class = 4
    pools = load_real_pools(cfg)
    assert pools["eval"].groupby("class_name").size().eq(4).all()

    # A new image takes part in the split.
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(real_folder / "a" / "new.png")
    pools = load_real_pools(cfg)
    in_a = sum(int((pools[p]["class_name"] == "a").sum()) for p in ("eval", "labeled", "unlabeled"))
    assert in_a == 13
