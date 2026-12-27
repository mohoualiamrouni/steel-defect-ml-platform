"""The error of a mean over simulated coils, on emulated gains whose true error is known."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from steeldefect_decision import inference

UNITS = np.array([43, 22, 54, 34, 40, 15])               # the test's units, class by class
RUNS, POPULATION, ENOUGH = 20, 40, 20                    # a coil is closed at 20 images
SIZES, SHARES = [1, 2, 3, 4, 7, 13], [0.62, 0.17, 0.07, 0.07, 0.06, 0.01]      # like the test's


def _fill(size, order):
    """The coil of each unit, filled as the simulator does: units are taken in this order, and a
    coil is closed as soon as it holds enough images."""
    coil, held, at = np.empty(len(size), dtype=int), 0, 0
    for u in order.tolist():
        coil[u] = at
        held += size[u]
        if held >= ENOUGH:
            at, held = at + 1, 0
    return coil


def _layouts(size, n_layouts, rng):
    """The layout of each coil, and the units it holds (coils, units)."""
    layout, holds = [], []
    for at in range(n_layouts):
        coil = _fill(size, rng.permutation(len(size)))
        holds.append(np.eye(coil.max() + 1)[coil].T)
        layout += [at] * len(holds[-1])
    return np.array(layout), np.concatenate(holds)


class _World:
    """Populations of runs and of units; a unit's effect depends on the run too."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        k = len(UNITS)
        self.effect = self.rng.normal(0, 1, (k, POPULATION)) + 0.6 * np.arange(k)[:, None]
        self.size = self.rng.choice(SIZES, (k, POPULATION), p=SHARES)
        self.run = self.rng.normal(0, 1, 200)
        self.both = self.rng.normal(0, 1.2, (k, POPULATION, 200))

    def study(self, n_layouts):
        """The gains (coils, runs) of one study, and its design: its runs and units are drawn
        from the populations, and its units laid out on coils again and again."""
        rng = self.rng
        k = np.repeat(np.arange(len(UNITS)), UNITS)
        unit = np.concatenate([rng.integers(0, POPULATION, n) for n in UNITS])
        run = rng.integers(0, 200, RUNS)
        effect, size = self.effect[k, unit], self.size[k, unit]
        layout, holds = _layouts(size, n_layouts, rng)
        area = rng.uniform(800, 2400, len(layout))
        gains = (3 + 0.01 * (area - 1600)[:, None] + self.run[run]
                 + holds @ (effect[:, None] + self.both[k, unit][:, run])
                 + rng.normal(0, 8, (len(layout), 1)))
        return gains, inference.Design(layout, area, holds, size, k)


def _check(found):
    """The announced error is that of the means of many studies, and few intervals miss. Over
    twenty seeds of the world, with 150 studies each, the ratio of the variances is 1.06 on
    average and goes from 0.78 to 1.40; the intervals miss 1% to 11% of the time."""
    means = np.array([f.mean for f in found])
    assert 0.6 < np.mean([f.se ** 2 for f in found]) / means.var(ddof=1) < 1.6
    missed = np.mean([not low <= means.mean() <= high
                      for low, high in (f.interval() for f in found)])
    assert missed <= 0.13
    return means


def test_the_error_is_how_far_the_mean_moves_with_other_runs_and_images():
    world = _World()
    studies = [world.study(40) for _ in range(150)]
    found = [inference.error_of_mean(*study) for study in studies]
    means = _check(found)
    # each part counts: without the images', the announced variance is a fraction of the true one
    assert np.mean([f.runs + f.layouts for f in found]) < 0.5 * means.var(ddof=1)
    # and the same for a ratio, whose two terms share their runs, their images and their coils
    _check([inference.error_of_ratio(
        gains, 40 + 2 * gains + world.rng.normal(0, 8, (len(gains), 1)), design)
        for gains, design in studies])


def test_a_large_unit_adds_less_than_its_share_of_a_coil():
    """The coils that one more copy of a unit adds, counted over many orders: a unit of 13 images
    adds 0.46 of a coil, when 13 images are 0.62 of what a coil holds."""
    size = np.repeat(SIZES, [130, 35, 15, 14, 12, 2])
    rng = np.random.default_rng(0)

    def coils(sizes):
        return np.mean([_fill(sizes, rng.permutation(len(sizes))).max() + 1 for _ in range(6000)])

    layout, holds = _layouts(size, 40, rng)
    design = inference.Design(layout, np.ones(len(layout)), holds, size, np.zeros(len(size)))
    added, before = inference.coils_added(design), coils(size)
    for s in (1, 4, 7, 13):
        assert added[size == s][0] == pytest.approx(coils(np.append(size, s)) - before, abs=0.05)
    assert added[size == 13][0] < 0.8 * 13 / design.images_per_coil


def test_only_the_layouts_part_shrinks_when_layouts_are_added():
    gains, design = _World(1).study(160)
    first = design.layout < 40
    few = inference.error_of_mean(gains[first], replace(
        design, layout=design.layout[first], area=design.area[first], holds=design.holds[first]))
    all_ = inference.error_of_mean(gains, design)
    assert all_.layouts < 0.5 * few.layouts and all_.noise < 0.5 * few.noise
    assert all_.runs == pytest.approx(few.runs, rel=0.5)
    assert all_.images == pytest.approx(few.images, rel=0.5)


def test_a_gain_that_every_coil_shares_moves_the_mean_only():
    gains, design = _World(2).study(40)
    a, b = inference.error_of_mean(gains, design), inference.error_of_mean(gains + 100.0, design)
    assert b.mean == pytest.approx(a.mean + 100.0)
    assert (b.runs, b.images, b.layouts) == pytest.approx((a.runs, a.images, a.layouts))


def test_each_part_is_what_its_name_says():
    """Gains that depend on the run alone, on the unit alone or on the layout alone."""
    gains, design = _World(5).study(40)
    n, k = gains.shape
    rng = np.random.default_rng(0)
    run = rng.normal(0, 1, k)
    of_runs = inference.error_of_mean(np.tile(run, (n, 1)), design)
    assert of_runs.runs == pytest.approx(run.var(ddof=1) / k)
    assert (of_runs.images, of_runs.layouts) == pytest.approx((0, 0), abs=1e-12)
    # a unit of one image each, effects of known variance: the variance of a stratified mean
    alone = replace(design, size=np.ones_like(design.size))
    effect = rng.normal(0, 1, len(design.size))
    coils = n / 40
    of_units = inference.error_of_mean(np.tile((alone.holds @ effect)[:, None], (1, k)), alone)
    by_class = [effect[alone.stratum == s] for s in range(len(UNITS))]
    assert of_units.runs == pytest.approx(0, abs=1e-12)
    assert of_units.images == pytest.approx(
        sum(len(e) * e.var(ddof=1) for e in by_class) / coils ** 2, rel=1e-6)
    # what the coils' areas explain says nothing of the units
    moved, noise = inference.unit_influences(5 + 0.01 * design.area, design)
    assert (np.abs(moved).max(), noise.max()) == pytest.approx((0, 0), abs=1e-9)
    shift = rng.normal(0, 1, 40)
    of_layouts = inference.error_of_mean(np.tile(shift[design.layout][:, None], (1, k)), design)
    assert of_layouts.layouts == pytest.approx(shift.var(ddof=1) / 40)


def test_the_interval_is_student_s_with_the_fewest_degrees_of_freedom():
    found = inference.error_of_mean(*_World(3).study(40))
    assert found.dof == RUNS - 1
    low, high = found.interval()
    assert (high - low) / 2 == pytest.approx(stats.t.ppf(0.975, RUNS - 1) * found.se)
    assert (high + low) / 2 == pytest.approx(found.mean)
    wide = found.interval(inflation=1.5)
    assert wide[1] - wide[0] == pytest.approx(1.5 * (high - low))
    narrow = found.interval(level=0.9)
    assert (narrow[1] - narrow[0]) / 2 == pytest.approx(stats.t.ppf(0.95, RUNS - 1) * found.se)
    alone = replace(found, runs=0.04, images=0.09, layouts=0.03, noise=5.0)
    assert alone.se == pytest.approx(0.4)
    # with more runs than layouts, it is the layouts' part that has the fewest
    gains, design = _World(3).study(40)
    assert inference.error_of_mean(np.tile(gains, (1, 3)), design).dof == 39


def test_the_error_of_a_ratio_by_hand():
    """With a bottom of ``5 + 2 x top``, the ratio moves by ``5 / (mean of the bottom)^2`` for
    each unit that the mean of the top moves."""
    gains, design = _World(6).study(40)
    top = inference.error_of_mean(gains, design)
    ratio = inference.error_of_ratio(gains, 5 + 2 * gains, design)
    bottom = 5 + 2 * top.mean
    assert ratio.mean == pytest.approx(top.mean / bottom)
    assert ratio.dof == top.dof
    for part in ("runs", "images", "layouts", "noise"):
        assert getattr(ratio, part) == pytest.approx(getattr(top, part) * (5 / bottom ** 2) ** 2)
    sure = inference.error_of_ratio(0.3 * gains, gains, design)
    assert sure.mean == pytest.approx(0.3) and sure.se == pytest.approx(0, abs=1e-9)


def test_the_noise_of_an_influence_is_that_of_the_coils_that_hold_the_unit():
    """Gains that are noise alone, the louder the more units a coil holds, as real ones are: what
    is taken off the influences is what the noise gives them. The same noise for every coil would
    take a fifth too little."""
    rng, (_, design) = np.random.default_rng(0), _World(7).study(80)
    loud = design.holds.sum(axis=1) ** 2 / 100
    seen, taken_off = 0.0, 0.0
    for _ in range(40):
        moved, noise = inference.unit_influences(loud * rng.normal(0, 1, len(loud)), design)
        seen, taken_off = seen + (moved ** 2).sum(), taken_off + noise.sum()
    assert seen / taken_off == pytest.approx(1.0, abs=0.08)


def test_the_noise_taken_off_the_images_part_is_told():
    gains, design = _World(8).study(40)
    found = inference.error_of_mean(gains, design)
    moved, noise = inference.unit_influences(gains.mean(axis=1), design)
    of_class = UNITS[design.stratum]
    weight = of_class / (of_class - 1) / (len(gains) / 40) ** 2
    assert found.noise == pytest.approx((weight * noise).sum())
    assert found.images + found.noise == pytest.approx((weight * moved ** 2).sum())
    assert min(found.images, found.noise) > 0
    # gains that are noise alone: the images' part is 0 when less is seen than the noise gives
    rng = np.random.default_rng(0)
    alone = [inference.error_of_mean(np.tile(rng.normal(0, 1, (len(gains), 1)), (1, 2)), design)
             for _ in range(8)]
    assert min(of.images for of in alone) == 0.0 < max(of.images for of in alone)


def test_a_study_of_too_few_coils_is_refused(monkeypatch):
    """With hardly more coils than units, the fit follows the noise."""
    gains, design = _World(4).study(30)                     # 2.8 coils a unit
    with pytest.raises(ValueError, match="so more layouts"):
        inference.error_of_mean(gains, design)
    monkeypatch.setattr(inference, "LEAST_COILS_PER_UNIT", len(gains) / len(design.size))
    assert inference.error_of_mean(gains, design).se > 0


def test_layouts_that_do_not_tell_the_units_apart_are_refused():
    """The fit would split the effect of units that go together between them, and the images' part
    would come out too small, without a word."""
    gains, design = _World(4).study(40)
    for different in (1, 2):                                # one or two layouts, again and again
        rows = np.concatenate([np.flatnonzero(design.layout == k % different) for k in range(40)])
        of = np.repeat(np.arange(40), [(design.layout == k % different).sum() for k in range(40)])
        again = inference.Design(of, design.area[rows], design.holds[rows], design.size,
                                 design.stratum)
        with pytest.raises(ValueError, match="do not tell the units apart"):
            inference.error_of_mean(gains[rows], again)
    # one pair of units that go together is enough
    pair = design.holds.copy()
    pair[:, 1] = pair[:, 0]
    with pytest.raises(ValueError, match="do not tell the units apart"):
        inference.error_of_mean(gains, replace(design, holds=pair))
    # units of one size, as many on each coil: their sum is the intercept, and nothing is lost
    order = np.concatenate([np.random.default_rng(k).permutation(60) for k in range(20)])
    holds = np.eye(60)[order].reshape(200, 6, 60).sum(axis=1)
    effect = np.random.default_rng(0).normal(0, 1, 60)
    even = inference.Design(np.repeat(np.arange(20), 10), np.ones(200), holds, np.full(60, 3),
                            np.repeat(np.arange(6), 10))
    moved, _ = inference.unit_influences(holds @ effect, even)
    centred = effect.reshape(6, 10) - effect.reshape(6, 10).mean(axis=1, keepdims=True)
    assert moved == pytest.approx(centred.ravel())


def test_a_design_that_breaks_its_rules_is_refused():
    _, design = _World(4).study(3)
    holds = design.holds.copy()
    holds[0] = 0
    with pytest.raises(ValueError, match="places every unit on one coil"):
        replace(design, holds=holds)
    stratum = design.stratum.copy()
    stratum[0] = 6
    with pytest.raises(ValueError, match="a stratum of one unit"):
        replace(design, stratum=stratum)
    size = design.size.copy()
    size[0] = 60
    with pytest.raises(ValueError, match="a unit of 60 images fills a coil alone"):
        replace(design, size=size)
