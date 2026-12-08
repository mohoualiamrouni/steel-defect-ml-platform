"""The P1 class generators have a smallest image size, checked before anything is drawn.

Below 42 px, the roll marks' spots draw a height in an empty range: the generator crashed
partway through a dataset, on an image that depended on the seed (38 to 41 px)."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from steeldefect_active_learning.data import generate_sample_data as gen


def test_every_class_generator_draws_the_smallest_size():
    for name, draw in gen.GENERATORS.items():
        for seed in range(25):
            image = draw(np.random.default_rng(seed), gen.MIN_IMAGE_SIZE)
            assert image.shape[:2] == (gen.MIN_IMAGE_SIZE, gen.MIN_IMAGE_SIZE), name


def test_one_pixel_less_fails_for_a_roll_mark():
    # The bound is the measured one, not a margin: at 41 px a roll mark fails for some seed.
    def fails(seed):
        try:
            gen.GENERATORS["roll_mark"](np.random.default_rng(seed), gen.MIN_IMAGE_SIZE - 1)
        except ValueError:
            return True
        return False

    assert any(fails(seed) for seed in range(50))


def test_a_smaller_dataset_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(ValueError, match="below 42 px"):
        gen.generate_dataset(output_dir=str(tmp_path / "images"), n_per_class=1,
                             image_size=gen.MIN_IMAGE_SIZE - 1)
    assert not (tmp_path / "images").exists()


def test_the_command_line_refuses_a_smaller_size(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate_sample_data", "--size", "32"])
    with pytest.raises(SystemExit) as exit_:
        gen._parse()
    assert exit_.value.code == 2 and "at least 42 px" in capsys.readouterr().err
