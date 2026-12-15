"""The herringbone generator draws a chevron: the wave across the width drifts sideways along
the length, one way for half a period and back for the next.

Its phase used to jump between +π and −π, two values that give the same wave
(sin(θ + π) = sin(θ − π)): every length position had one and the same sinusoid across the
width, whatever the docstring said.
"""
import numpy as np
import pytest

from flatness_clustering.data.generate_flatness_data import _make_herringbone_wave

WIDTH, LENGTH = 150, 2000
SEEDS = range(8)


def _draws(seed):
    """The generator's four parameters, drawn in its order: amplitude, wavelength across
    the width, chevron period along the length, noise."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(8.0, 25.0), rng.uniform(0.6, 1.2), rng.uniform(0.08, 0.20),
            rng.uniform(0.8, 2.0))


def _rise_fall(period):
    length = np.linspace(0.0, 1.0, LENGTH)
    return 1.0 - np.abs(2.0 * np.mod(length / period, 1.0) - 1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_profile_is_the_chevron_and_noise(seed):
    profile = _make_herringbone_wave(np.random.default_rng(seed), WIDTH, LENGTH)
    amplitude, wavelength, period, noise = _draws(seed)
    width = np.linspace(-1.0, 1.0, WIDTH)
    chevron = amplitude * np.sin(2 * np.pi * width[:, None] / wavelength
                                 + np.pi * _rise_fall(period)[None, :])
    assert profile.shape == (WIDTH, LENGTH) and profile.dtype == np.float32
    assert np.std(profile - chevron) == pytest.approx(noise, rel=0.05)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_crests_drift_one_way_then_back(seed):
    # The phase fitted on each length position, by least squares on sin and cos at the
    # known wavelength, climbs from 0 to π over half a period and falls back over the next.
    profile = _make_herringbone_wave(np.random.default_rng(seed), WIDTH, LENGTH)
    _, wavelength, period, _ = _draws(seed)
    width = np.linspace(-1.0, 1.0, WIDTH)
    basis = np.column_stack([np.sin(2 * np.pi * width / wavelength),
                             np.cos(2 * np.pi * width / wavelength)])
    (cos_part, sin_part), *_ = np.linalg.lstsq(basis, profile.astype(np.float64), rcond=None)
    phase = np.arctan2(sin_part, cos_part)
    expected = np.pi * _rise_fall(period)
    assert np.abs(np.angle(np.exp(1j * (phase - expected)))).max() < 0.2
    # Over the length, the phase takes the whole range from 0 to π.
    assert np.ptp(np.unwrap(phase)) > 0.9 * np.pi
