"""The invented sets (steeldefect_perception/invented.py): what is said to be shared is, and nothing
else."""
import numpy as np
import pytest

from steeldefect_perception import invented, outside
from steeldefect_perception.invented import World
from steeldefect_perception.outside import D

SIZES = {"mill": {D: 400, "rust": 300, "ash": 300}, "other": {D: 200, "pits": 100, "holes": 100}}


def world(seed=0, **how):
    how = {"carried": 0.0, **how}
    return World(SIZES, np.random.default_rng(seed), **how)


def test_a_world_is_set_on_the_figures_that_the_module_gives():
    """The spectrum of the vectors, how far apart the defects lie, and the names that err."""
    held = np.cumsum(world()._spread ** 2)
    assert held[[49, 117, -1]] == pytest.approx([0.86, 0.95, 1.0], abs=0.005)
    assert (invented.APART, invented.ODD) == ({"as on NEU-DET": 0.5, "harder": 0.2}, 0.015)


def _apart(a, b):
    """The squared distance of two means, less what the draw of a few thousand units adds."""
    return ((a.mean(axis=0) - b.mean(axis=0)) ** 2).sum()


def test_a_defect_varies_by_one_and_the_defects_lie_apart_by_the_amount_asked():
    """Over worlds: the variance within a defect is 1, that of the means of the defects is APART."""
    for apart in invented.APART.values():
        within, between = [], []
        for seed in range(30):
            w = world(seed, apart=apart)
            a, b = w.draw("mill", "rust", 1800), w.draw("mill", "ash", 1800)
            within.append(((a - a.mean(axis=0)) ** 2).sum(axis=1).mean())
            between.append(_apart(a, b) / 2)
        # the three kinds shift the mean of a defect by a third of their share, whatever the units
        kinds = invented.KINDS / 3
        assert np.mean(within) == pytest.approx(1 - kinds, abs=0.05)
        assert np.mean(between) == pytest.approx(apart + kinds, rel=0.15)


def test_the_units_of_a_run_share_a_part_and_no_others_do():
    w, n = world(), 200 * invented.RUN
    x = w.draw("mill", "rust", n)
    x = (x - x.mean(axis=0)).reshape(200, invented.RUN, -1)
    same = np.einsum("rik,rjk->rij", x, x)
    inside = same[:, *np.triu_indices(invented.RUN, 1)].mean()
    beside = np.mean([(x[r] @ x[r + 1].T).mean() for r in range(199)])
    assert inside == pytest.approx((1 - invented.KINDS) * invented.SHARED, abs=0.04)
    assert abs(beside) < 0.02


@pytest.mark.parametrize("carried, same_kinds, least, most", [
    (0.0, False, 0.7, 2.0), (1.0, False, 0.05, 0.6), (1.0, True, 0.0, 0.02)])
def test_what_the_name_carries_from_a_set_to_another(carried, same_kinds, least, most):
    """The mean of the unseen defect in two sets, once each is brought back to where it lies: as far
    as two defects when nothing is carried, a few kinds apart when the mean is, and at one place
    when the kinds are the same too."""
    far = []
    for seed in range(20):
        w = world(seed, carried=carried, same_kinds=same_kinds)
        a, b = (w.draw(of, D, 3000) - w._at[of] @ w._turn for of in SIZES)
        far.append(_apart(a, b))
    assert least <= np.mean(far) <= most


def test_the_sets_do_not_lie_at_one_place():
    w = world(carried=1.0, same_kinds=True)
    assert _apart(*(w.draw(of, D, 2000) for of in SIZES)) > 1


def test_some_units_are_under_the_name_of_another_defect(monkeypatch):
    monkeypatch.setattr(invented, "KINDS", 0.0)
    monkeypatch.setattr(invented, "ODD", 0.3)
    w = world(3)
    x, (rust, ash, unseen) = w.draw("mill", "rust", 6000), (
        (w._at["mill"] + w._means["mill", name]) @ w._turn for name in ("rust", "ash", D))
    nearest = np.argmin([((x - m) ** 2).sum(axis=1) for m in (rust, ash, unseen)], axis=0)
    share = np.bincount(nearest, minlength=3) / len(x)
    # three units in ten are drawn among the three defects, the named one included
    assert share == pytest.approx([0.8, 0.1, 0.1], abs=0.05)


def test_a_line_and_the_outside_sets_have_the_sizes_and_the_blocks_asked():
    w = world(carried=0.5)
    line = w.line("mill", {D: [0, 0, 1], "rust": [5, 6]})
    assert {name: (units.blocks.tolist(), units.vectors.shape) for name, units in line.items()} == {
        D: ([0, 0, 1], (3, invented.SIZE)), "rust": ([5, 6], (2, invented.SIZE))}
    sets = w.outside(["other"])
    assert {name: len(v) for name, v in sets["other"].items()} == SIZES["other"]
    usual = [v for name, v in sets["other"].items() if name != D]
    assert np.allclose(np.mean([v.mean(axis=0) for v in usual], axis=0), 0)       # seen from them
    see = outside.seen_from(usual)
    assert np.allclose(see(sets["other"][D]), sets["other"][D])


def test_a_world_is_that_of_its_seed():
    a, b, c = (world(seed).draw("mill", D, 5) for seed in (1, 1, 2))
    assert np.array_equal(a, b) and not np.allclose(a, c)
