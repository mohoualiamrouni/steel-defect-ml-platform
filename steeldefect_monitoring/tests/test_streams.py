"""Cohorts drawn one image per near-duplicate unit, and why: with several crops of a unit in the
cohorts, the permutation test raises false alarms."""
import numpy as np
import pytest

from steeldefect_monitoring import drift, streams


def _population(rng, units=60, largest=8):
    sizes = rng.integers(1, largest + 1, size=units)
    unit_of = np.repeat(np.arange(units), sizes)
    class_of = np.repeat(rng.integers(0, 3, size=units), sizes)
    return streams.Population(unit_of, class_of)


def test_draw_takes_distinct_units_one_image_each():
    rng = np.random.default_rng(0)
    population = _population(rng)
    reference, current = streams.draw(population, 20, 15, rng)
    units_r, units_c = population.unit_of[reference], population.unit_of[current]
    assert len(reference) == 20 and len(current) == 15
    assert len(set(units_r)) == 20 and len(set(units_c)) == 15
    assert not set(units_r) & set(units_c)
    again = streams.draw(population, 20, 15, np.random.default_rng(0))
    assert np.array_equal(streams.draw(population, 20, 15, np.random.default_rng(0))[0], again[0])


def test_every_image_of_a_unit_can_be_drawn():
    population = streams.Population([0, 0, 0, 1, 2, 3])
    seen = set()
    rng = np.random.default_rng(1)
    for _ in range(200):
        reference, _ = streams.draw(population, 2, 2, rng)
        seen |= set(reference.tolist())
    assert {0, 1, 2} <= seen


def test_a_class_prior_drift():
    rng = np.random.default_rng(2)
    population = _population(rng, units=120)
    reference, current = streams.draw(population, 30, 40, rng, prior=(1, 0.5))
    classes = population.class_of[current]
    assert (classes == 1).sum() >= 20
    assert not set(population.unit_of[reference]) & set(population.unit_of[current])
    assert len(set(population.unit_of[current])) == 40


def test_refusals():
    rng = np.random.default_rng(3)
    population = _population(rng, units=10)
    with pytest.raises(ValueError, match="units from"):
        streams.draw(population, 8, 5, rng)
    with pytest.raises(ValueError, match="classes"):
        streams.draw(streams.Population(population.unit_of), 3, 3, rng, prior=(0, 0.5))
    with pytest.raises(ValueError, match="left for"):
        streams.draw(population, 2, 8, rng, prior=(9, 0.5))
    with pytest.raises(ValueError):
        streams.Population([0, 1], [0])


def test_draw_images_ignores_units():
    rng = np.random.default_rng(4)
    population = _population(rng)
    reference, current = streams.draw_images(population, 30, 20, rng)
    assert not set(reference) & set(current) and len(reference) == 30 and len(current) == 20


def test_whole_units_raise_false_alarms_one_image_per_unit_does_not():
    """A unit effect much larger than the noise between a unit's crops. Images drawn at random
    are exchangeable and the test holds its level; cohorts of whole units are not, and the test
    fires far above its level; one image per unit, it holds again."""
    rng = np.random.default_rng(5)
    units, per_unit = 150, 6
    centres = rng.normal(size=(units, 8))
    embeddings = np.repeat(centres, per_unit, axis=0) + 0.05 * rng.normal(size=(units * per_unit,
                                                                               8))
    population = streams.Population(np.repeat(np.arange(units), per_unit))
    p = {"one per unit": [], "images": [], "whole units": [], "whole units, grouped": []}
    unit_of = population.unit_of
    for _ in range(120):
        r, c = streams.draw(population, 40, 20, rng)
        p["one per unit"].append(drift.mmd_test(embeddings[r], embeddings[c], 99, rng).p_value)
        r, c = streams.draw_images(population, 40, 20, rng)
        p["images"].append(drift.mmd_test(embeddings[r], embeddings[c], 99, rng).p_value)
        r, c = streams.draw_whole_units(population, 8, 4, rng)
        p["whole units"].append(drift.mmd_test(embeddings[r], embeddings[c], 99, rng).p_value)
        p["whole units, grouped"].append(drift.mmd_test(
            embeddings[r], embeddings[c], 99, rng, unit_of[r], unit_of[c]).p_value)
    rate = {k: np.mean(np.asarray(v) <= 0.05) for k, v in p.items()}
    margin = 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 120)
    assert rate["one per unit"] <= margin and rate["images"] <= margin
    assert rate["whole units"] > 0.5
    assert rate["whole units, grouped"] <= margin


def test_draw_whole_units():
    rng = np.random.default_rng(6)
    population = _population(rng, units=30)
    reference, current = streams.draw_whole_units(population, 5, 3, rng)
    units_r, units_c = set(population.unit_of[reference]), set(population.unit_of[current])
    assert len(units_r) == 5 and len(units_c) == 3 and not units_r & units_c
    assert len(reference) == sum(len(population.members(np.searchsorted(population.units, u)))
                                 for u in units_r)
    with pytest.raises(ValueError):
        streams.draw_whole_units(population, 20, 20, rng)


def test_draw_coils_and_one_per_unit():
    rng = np.random.default_rng(7)
    coil_of = np.repeat(np.arange(12), 5)
    unit_of = np.repeat(np.arange(30), 2)                 # two images per unit, units in coils
    rows = np.arange(60)
    reference, current, ref_coils, cur_coils = streams.draw_coils(coil_of, rows, 6, 4, rng)
    assert len(set(ref_coils)) == 6 and len(set(cur_coils)) == 4
    assert not set(ref_coils) & set(cur_coils)
    assert len(reference) == 30 and len(current) == 20
    assert np.array_equal(coil_of[reference], ref_coils)
    kept = streams.one_per_unit(reference, unit_of, rng)
    assert len(kept) == len(set(unit_of[reference])) and set(kept) <= set(reference)
    with pytest.raises(ValueError):
        streams.draw_coils(coil_of, rows, 8, 8, rng)
    subset = rows[coil_of < 6]
    r, c, _, _ = streams.draw_coils(coil_of, subset, 3, 3, rng)
    assert set(r) | set(c) <= set(subset)


def test_coil_windows_raise_false_alarms_unless_coils_are_permuted():
    """Coils with their own class mixture: windows of whole coils are not exchangeable image by
    image, even with one image per unit; permuting whole coils restores the level."""
    rng = np.random.default_rng(8)
    n_coils, per_coil = 60, 12
    centres = rng.normal(size=(3, 8)) * 2
    rows_coil, emb = [], []
    for coil in range(n_coils):
        mixture = rng.dirichlet([0.5] * 3)
        classes = rng.choice(3, size=per_coil, p=mixture)
        emb.append(centres[classes] + rng.normal(size=(per_coil, 8)))
        rows_coil += [coil] * per_coil
    embeddings, coil_of = np.vstack(emb), np.asarray(rows_coil)
    unit_of = np.arange(len(coil_of))                    # every image its own unit
    rows = np.arange(len(coil_of))
    rates = {"images": [], "one per unit": [], "coils permuted": []}
    for _ in range(100):
        r, c, rc, cc = streams.draw_coils(coil_of, rows, 20, 10, rng)
        rates["images"].append(drift.mmd_test(embeddings[r], embeddings[c], 99, rng).p_value)
        r1, c1 = streams.one_per_unit(r, unit_of, rng), streams.one_per_unit(c, unit_of, rng)
        rates["one per unit"].append(drift.mmd_test(embeddings[r1], embeddings[c1], 99,
                                                    rng).p_value)
        rates["coils permuted"].append(drift.mmd_test(embeddings[r], embeddings[c], 99, rng, rc,
                                                      cc).p_value)
    rate = {k: np.mean(np.asarray(v) <= 0.05) for k, v in rates.items()}
    assert rate["images"] > 0.3 and rate["one per unit"] > 0.3
    assert rate["coils permuted"] <= 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 100)


def test_one_per_unit_picks_uniformly_within_the_unit():
    unit_of = np.array([0, 0, 0, 0, 1])
    rng = np.random.default_rng(9)
    picks = [int(streams.one_per_unit(np.arange(5), unit_of, rng)[0]) for _ in range(800)]
    counts = np.bincount(picks, minlength=4)[:4]
    assert counts.min() > 150 and counts.max() < 250            # about 200 each


def test_a_class_prior_draw_takes_the_class_image_of_a_mixed_unit():
    """Unit 0 holds nine crops of class a and one of class b (as neu-0023 holds two classes);
    a current cohort of one unit, all of class b, must take that b crop (row 9)."""
    unit_of = np.r_[np.zeros(10, int), np.arange(1, 41)]
    class_of = np.array(["a"] * 9 + ["b"] + ["a"] * 40)
    population = streams.Population(unit_of, class_of)
    drawn = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        try:
            reference, current = streams.draw(population, 5, 1, rng, prior=("b", 1.0))
        except ValueError:                       # unit 0 went to the reference: no b left
            continue
        assert current.tolist() == [9] and 0 not in set(unit_of[reference])
        drawn += 1
    assert drawn > 20
