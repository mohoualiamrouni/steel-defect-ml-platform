"""The layouts the regret is averaged over, and what a coil is worth under a plan."""
from dataclasses import dataclass, replace
from typing import Mapping, Optional

import numpy as np
import pytest

pytest.importorskip("xgboost")

from datamining.cutting.constraints import CuttingConstraints, severity_grades  # noqa: E402
from datamining.cutting.guillotine_optimizer import n_cuts  # noqa: E402
from steeldefect_decision import inference, planning, regret, severity, truth  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

CLASSES = truth.CLASSES
CONSTRAINTS = CuttingConstraints(cut_cost=10.0)
THRESHOLDS = CONSTRAINTS.quality_thresholds
RATES = CONSTRAINTS.grade_values
GRID = (40, 10)


@pytest.fixture(scope="module")
def images():
    """Sixty units of two images each."""
    rng = np.random.default_rng(3)
    names = np.array(CLASSES)[np.repeat(rng.integers(0, 6, 60), 2)]
    draws = sim.severity_draws(120, seed=3)
    return truth.Images(np.arange(120), names, rng.uniform(0.05, 0.9, 120),
                        np.repeat(np.arange(60), 2), draws["noise"], draws["outlier"])


@pytest.fixture(scope="module")
def pool():
    return truth.images_of(manifest.read(), "pool")


@dataclass(frozen=True)
class _Rule(severity.SeverityModel):
    """The rule itself in the place of a severity model: with the true classes, what it believes
    is the truth."""
    class_names: tuple = CLASSES
    splits: tuple = ()
    base: Optional[Mapping[str, float]] = None

    def grades_given_class(self, area, thresholds):
        return np.stack([truth.grade_chances([c] * len(area), area, thresholds, self.base)
                         for c in self.class_names], axis=1)


def _coil(x, y, length=100.0, width=1.0, chances=None, in_band=None):
    """A coil placed by hand, whose defects are the rows 0, 1, ... of the caller's arrays."""
    n = len(x)
    return regret.Placed("by-hand", length, width, np.arange(n), np.array(x, dtype=float),
                         np.array(y, dtype=float), np.arange(n),
                         np.zeros(n, dtype=bool) if in_band is None else np.array(in_band),
                         np.zeros(n))


# -- layouts -----------------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_a_layout_places_each_image_once_as_the_simulator_does(images, alpha):
    coils = regret.layout(images, "test", alpha, disposition=7)
    assert sorted(np.concatenate([c.defects for c in coils])) == list(range(120))
    placed = sim.layout(list(range(120)), images.class_name, images.group, "test", alpha,
                        images.severity(), disposition=7, classes=list(CLASSES))
    assert len(coils) == len(placed["coils"])
    for coil, theirs in zip(coils, placed["coils"]):
        assert (coil.coil_id, coil.length_m, coil.width_m) == (
            theirs["coil_id"], theirs["length_m"], theirs["width_m"])
        assert coil.defects.tolist() == theirs["image_ids"]
        assert coil.unit.tolist() == images.group[coil.defects].tolist()
        rows = [placed["images"][i] for i in coil.defects]
        for name, mine in (("pos_x_m", coil.x), ("pos_y_m", coil.y),
                           ("in_scrap_band", coil.in_band), ("severity_true", coil.severity)):
            assert [row[name] for row in rows] == mine.tolist()
    other = regret.layout(images, "test", alpha, disposition=8)
    assert [c.defects.tolist() for c in other] != [c.defects.tolist() for c in coils]


def test_the_pool_s_layouts_are_the_pool_s(pool):
    # disposition 0 of the pool is the layout that the manifest stores
    stored = manifest.read()["layouts"]
    stored = stored[stored["layout_alpha"] == 1.0].set_index("image_id")
    for coil in regret.layout(pool, "pool", 1.0, 0):
        rows = stored.loc[pool.image_id[coil.defects]]
        assert set(rows["coil_id"]) == {coil.coil_id}
        assert rows["pos_x_m"].tolist() == coil.x.tolist()
        assert rows["pos_y_m"].tolist() == coil.y.tolist()
        assert rows["severity_true"].tolist() == coil.severity.tolist()
        assert rows["in_scrap_band"].tolist() == coil.in_band.tolist()


def test_a_layout_with_other_bases_draws_the_severities_of_that_rule(images):
    flat = dict.fromkeys(CLASSES, 0.3)
    ours = regret.layout(images, "test", 1.0, 7)
    other = regret.layout(images, "test", 1.0, 7, base=flat)
    for a, b in zip(ours, other):                 # the same coils, bands and positions
        assert (a.defects.tolist(), a.x.tolist(), a.in_band.tolist()) == (
            b.defects.tolist(), b.x.tolist(), b.in_band.tolist())
        out = ~b.in_band
        assert b.severity[out].tolist() == images.severity(flat)[b.defects][out].tolist()
        assert (a.severity[out] != b.severity[out]).any()


def test_a_unit_drawn_twice_is_two_units_placed_apart(images):
    units = np.array([0, 0, 5] + list(range(10, 50)))
    coils = regret.layout(images, "test", 1.0, disposition=9, units=units)
    drawn = np.concatenate([c.defects for c in coils])
    assert np.bincount(drawn, minlength=120)[[0, 1, 2, 10, 11]].tolist() == [2, 2, 0, 1, 1]
    # each copy is a unit of its own, whole on one coil
    for copy in (0, 1):
        (coil,) = [c for c in coils if copy in c.unit]
        assert sorted(coil.defects[coil.unit == copy]) == [0, 1]
        assert np.ptp(coil.x[coil.unit == copy]) <= 2 * sim.GROUP_SPREAD_M + 1e-9
    # and the copies are placed apart: they do not share a coil in every layout
    on = [sum(0 in c.defects for c in regret.layout(images, "test", 1.0, d, units))
          for d in range(12)]
    assert set(on) == {1, 2}


def test_the_design_says_what_each_coil_holds(images):
    units = np.array([0, 0, 5] + list(range(10, 50)))
    layouts = [regret.layout(images, "test", 1.0, disposition=d, units=units) for d in range(3)]
    design = regret.design(images, layouts)
    coils = [c for of_layout in layouts for c in of_layout]
    assert design.layout.tolist() == [k for k, of_layout in enumerate(layouts) for _ in of_layout]
    assert design.area.tolist() == [c.length_m * c.width_m for c in coils]
    for held, coil in zip(design.holds, coils):
        assert np.flatnonzero(held).tolist() == sorted(set(coil.unit))
    assert design.size.tolist() == [2] * len(units)
    assert [CLASSES[s] for s in design.stratum] == [images.class_name[2 * u] for u in units]
    # units drawn again for each layout: the same number would name two groups
    others = regret.layout(images, "test", 1.0, disposition=3, units=units[::-1])
    with pytest.raises(ValueError, match="do not place the same units"):
        regret.design(images, [*layouts, others])


def test_a_unit_s_stratum_is_its_most_frequent_class(images):
    names = images.class_name.copy()
    names[:3] = ["patches", "crazing", "crazing"]
    mixed = truth.Images(images.image_id, names, images.area,
                         np.concatenate([[0, 0, 0], np.repeat(np.arange(1, 40), 3)]),
                         images.noise, images.outlier)
    design = regret.design(mixed, [regret.layout(mixed, "test", 1.0, 0)])
    assert CLASSES[design.stratum[0]] == "crazing" and design.size.tolist() == [3] * 40
    # the first of its classes on a tie
    assert regret.class_of_units(np.array([0, 0, 1, 1, 1]), np.array([5, 2, 4, 4, 1])).tolist() == [
        2, 4]


# -- what a coil is worth ----------------------------------------------------------------------

def test_no_belief_makes_a_better_plan_than_the_truth(pool):
    chances = pool.grade_chances(THRESHOLDS)
    rng = np.random.default_rng(0)
    beliefs = np.stack([chances, chances[rng.permutation(len(pool))],
                        np.broadcast_to(chances.mean(axis=0), chances.shape),
                        rng.dirichlet(np.ones(4), len(pool))])
    certain = np.stack([severity_grades(pool.severity(), THRESHOLDS), chances.argmax(axis=1)])
    coils = regret.layout(pool, "pool", 1.0, 7)
    likely = regret.values(coils, beliefs, chances, CONSTRAINTS, GRID).without_band
    sure = regret.values(coils, certain, chances, CONSTRAINTS, GRID).without_band
    best, others = likely[:, 0], np.column_stack([likely[:, 1:], sure])
    assert (others <= best[:, None] + 1e-9).all()
    assert ((best[:, None] - others).mean(axis=0) > 0.5).all()       # and each of them loses


@pytest.mark.parametrize("base, the_class_counts", [
    (dict.fromkeys(CLASSES, 0.4), False), (None, True)])
def test_two_heads_are_worth_the_same_when_the_class_says_nothing(images, base, the_class_counts):
    heads = np.random.default_rng(1).dirichlet(np.full(6, 0.3), (2, len(images)))
    believed = planning.believed_grades(planning.EXPECTED, _Rule(base=base), heads, images.area,
                                        THRESHOLDS)
    worth = regret.values(regret.layout(images, "test", 1.0, 7, base=base), believed,
                          images.grade_chances(THRESHOLDS, base), CONSTRAINTS, GRID)
    gain = np.abs(worth.expected[:, 1] - worth.expected[:, 0])
    assert (gain.max() > 1.0) if the_class_counts else (gain.max() < 1e-9)


def test_a_head_that_knows_the_classes_loses_nothing(images):
    sure = np.eye(6)[images.classes][None]
    chances = images.grade_chances(THRESHOLDS)
    believed = planning.believed_grades(planning.EXPECTED, _Rule(), sure, images.area, THRESHOLDS)
    coils = regret.layout(images, "test", 1.0, 7)
    worth = regret.values(coils, np.stack([chances, believed[0]]), chances, CONSTRAINTS, GRID)
    assert worth.expected[:, 1] == pytest.approx(worth.expected[:, 0], abs=1e-9)


def test_a_band_hits_a_piece_when_half_its_length_reaches_a_defect(images):
    coil = max(regret.layout(images, "test", 1.0, 7), key=lambda c: len(c.defects))
    planner = coil.planner(CuttingConstraints(cut_cost=1.0), GRID)
    (plan,) = planning.plans(planner, images.grade_chances(THRESHOLDS)[None, coil.defects])
    assert len(plan) > 8
    # every centre, with 20,000 lengths spread evenly over the simulator's range
    low, high = sim.SCRAP_BAND_LENGTH_M
    half = (low + (np.arange(20_000) + 0.5) / 20_000 * (high - low)) / 2
    covered = np.abs(coil.x[:, None] - coil.x[None, :])[:, :, None] <= half
    seen = [covered[held].any(axis=0).mean() for held in planner.inside(plan)]
    assert regret.band_hits(planner, plan, coil.x) == pytest.approx(seen, abs=1e-4)
    assert 0 in seen and 0 < max(seen) < 1


def test_a_coil_is_worth_the_average_over_the_simulator_s_draws(images):
    """Every number of ``Worth`` against 6,000 coils whose severities, and band, are drawn again
    as the simulator draws them: for the true chances, and for a belief that hopes too much."""
    chances = images.grade_chances(THRESHOLDS)
    coil = regret.layout(images, "test", 1.0, disposition=7)[1]
    believed = np.stack([chances, (chances + [1.0, 0.0, 0.0, 0.0]) / 2])
    worth = regret.values([coil], believed, chances, CONSTRAINTS, GRID)
    planner = coil.planner(CONSTRAINTS, GRID)
    rng, n, d = np.random.default_rng(0), 6000, len(coil.defects)
    names, area = images.class_name[coil.defects], images.area[coil.defects]
    for r, plan in enumerate(planning.plans(planner, believed[:, coil.defects])):
        promised = planning.promised_grades(planner, plan, believed[r, coil.defects])
        without, banded, failing = np.empty(n), np.empty(n), np.empty(n)
        for k in range(n):
            true = sim.severity_rule(names, area, rng.normal(0, sim.SEVERITY_NOISE_SD, d),
                                     (rng.random(d) < sim.OUTLIER_P)
                                     * rng.uniform(*sim.OUTLIER_SHIFT, d))
            half = rng.uniform(*sim.SCRAP_BAND_LENGTH_M) / 2
            covered = np.abs(coil.x - coil.x[rng.integers(d)]) <= half
            raised = np.where(covered, np.maximum(true, rng.uniform(*sim.SCRAP_BAND_SEVERITY, d)),
                              true)
            grades, in_band = (severity_grades(s, THRESHOLDS) for s in (true, raised))
            without[k], banded[k] = planner.value(plan, grades), planner.value(plan, in_band)
            seen = in_band if rng.random() < sim.SCRAP_BAND_P else grades
            failing[k] = planner.areas(plan)[planner.piece_grades(plan, seen) > promised].sum()
        for drawn, exact in ((without, worth.without_band), (banded, worth.with_band),
                             (failing, worth.failing)):
            assert drawn.std() > 0
            assert drawn.mean() == pytest.approx(exact[0, r], abs=4 * drawn.std() / np.sqrt(n))
    assert worth.expected == pytest.approx(0.85 * worth.without_band + 0.15 * worth.with_band)


def test_the_value_of_the_layout_s_own_draw(images):
    chances = images.grade_chances(THRESHOLDS)
    coils = [c for d in range(6) for c in regret.layout(images, "test", 1.0, d)]
    worth = regret.values(coils, chances[None], chances, CONSTRAINTS, GRID)
    assert any(c.in_band.any() for c in coils)
    for coil, drawn in zip(coils, worth.drawn[:, 0]):
        (plan,) = planning.plans(coil.planner(CONSTRAINTS, GRID), chances[None, coil.defects])
        by_hand = -CONSTRAINTS.cut_cost * n_cuts(plan)
        for a, b, y0, y1 in plan:
            inside = [s for s, x, y in zip(coil.severity, coil.x * GRID[0] / coil.length_m,
                                           coil.y * GRID[1] / coil.width_m)
                      if a <= min(int(x), GRID[0] - 1) < b and y0 <= min(int(y), GRID[1] - 1) < y1]
            grade = sum(max(inside, default=0.0) >= t for t in THRESHOLDS)
            by_hand += (b - a) * (y1 - y0) / (GRID[0] * GRID[1]) * (
                coil.length_m * coil.width_m) * RATES[grade]
        assert drawn == pytest.approx(by_hand)


def test_the_regret_is_what_a_plan_loses_to_the_best_one_for_the_draw(images):
    coils = regret.layout(images, "test", 1.0, disposition=1)
    known = np.empty(len(images), dtype=int)
    for coil in coils:
        known[coil.defects] = severity_grades(coil.severity, THRESHOLDS)
    without_band = severity_grades(images.severity(), THRESHOLDS)
    chances = images.grade_chances(THRESHOLDS)
    sure = regret.values(coils, np.stack([known, without_band]), chances, CONSTRAINTS, GRID)
    assert np.array_equal(sure.regret, sure.best[:, None] - sure.drawn)
    assert np.abs(sure.regret[:, 0]).max() < 1e-9
    # to know everything but the bands costs something where there is one, and there only
    banded = np.array([coil.in_band.any() for coil in coils])
    assert np.abs(sure.regret[~banded, 1]).max() < 1e-9 < 1.0 < sure.regret[banded, 1].max()
    # and to know the classes, not the draw, costs something nearly everywhere
    likely = regret.values(coils, chances[None], chances, CONSTRAINTS, GRID)
    assert np.array_equal(likely.best, sure.best)
    assert (likely.regret > -1e-9).all() and np.median(likely.regret) > 1.0


def test_a_coil_with_a_band_by_hand():
    """Two defects 50 m apart, on a coil that no price allows to cut: the band is centred on one
    of them and always hits the only piece."""
    whole = CuttingConstraints(cut_cost=1e6)
    chances = np.array([[0.9, 0.1, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    worth = regret.values([_coil([20, 70], [0.5, 0.5])], chances[None], chances, whole, GRID)
    a, b, _, scrap = RATES
    assert worth.without_band[0, 0] == pytest.approx(100 * (0.9 * a + 0.1 * b))
    assert worth.with_band[0, 0] == pytest.approx(100 * scrap)


def test_two_coils_with_the_same_plan_are_worth_what_each_of_them_holds():
    """A plan names bins of the grid, not a coil: two coils that no price allows to cut share it."""
    whole = CuttingConstraints(cut_cost=1e6)
    chances = np.array([[0.9, 0.1, 0.0, 0.0], [0.2, 0.0, 0.8, 0.0]])
    coils = [_coil([20], [0.5]), replace(_coil([30], [0.5], length=60.0), defects=np.array([1]))]
    worth = regret.values(coils, chances[None], chances, whole, GRID)
    assert worth.without_band[:, 0] == pytest.approx([100 * chances[0] @ RATES,
                                                      60 * chances[1] @ RATES])


def test_the_area_that_fails_its_promise_by_hand():
    """One piece again, promised by the chances believed: grade A at 0.9 x 1, and it holds it with
    a chance of 0.6, when the coil has no band."""
    whole = CuttingConstraints(cut_cost=1e6)
    coil = _coil([20, 70], [0.5, 0.5])
    true = np.array([[0.6, 0.2, 0.1, 0.1], [1.0, 0.0, 0.0, 0.0]])

    def failing(believed):
        return regret.values([coil], np.array([believed]), true, whole, GRID).failing[0, 0]

    sure = [1.0, 0.0, 0.0, 0.0]
    no_band = 1 - sim.SCRAP_BAND_P
    assert failing([[0.9, 0.1, 0, 0], sure]) == pytest.approx(100 * (1 - 0.6 * no_band))      # A
    assert failing([[0.8, 0.1, 0.1, 0], sure]) == pytest.approx(100 * (1 - 0.8 * no_band))    # B
    assert failing([[0.8, 0.1, 0.0, 0.1], sure]) == pytest.approx(100 * (1 - 0.8 * no_band))  # B
    assert failing([[0.0, 0.0, 0.5, 0.5], sure]) == 0.0         # sold as scrap: nothing to fail
    assert regret.values([coil], np.array([[0, 1]]), true, whole, GRID).failing[0, 0] == (
        pytest.approx(100 * (1 - 0.8 * no_band)))               # a certain grade B


def test_a_band_that_may_not_be_scrap_is_refused(images):
    chances = images.grade_chances((0.2, 0.4, 0.7))
    with pytest.raises(ValueError, match="not scrap for certain"):
        regret.values(regret.layout(images, "test", 1.0, 7), chances[None], chances,
                      CuttingConstraints(quality_thresholds=(0.2, 0.4, 0.7)), GRID)


# -- a rule and what it teaches ----------------------------------------------------------------

def test_a_world_is_taught_by_eleven_splits_of_what_its_rule_drew(images):
    taught, planned = images.take(slice(80)), images.take(slice(80, None))
    model = regret.world(taught, planned, THRESHOLDS).model
    assert len(model.splits) == 11
    last = severity.fit(taught.classes, taught.area, taught.severity(), taught.group, CLASSES,
                        severity.SPLIT_SEEDS[-1:])
    assert replace(model, splits=model.splits[-1:]).sha256 == last.sha256


def test_images_that_taught_the_severity_model_are_not_planned(images):
    # the cut falls inside a group of two: one of its images would teach what the other drew
    with pytest.raises(ValueError, match="1 near-duplicate group.* teach the severity model"):
        regret.world(images.take(slice(81)), images.take(slice(81, None)), THRESHOLDS, seeds=[0])


def test_another_rule_comes_with_the_model_it_teaches(pool):
    """With the bases of the classes exchanged, the severity model is taught again: it believes
    what the new rule draws, where the simulator's own would not."""
    order = [sim.BASE_SEVERITY[c] for c in CLASSES]
    bases = dict(zip(CLASSES, order[3:] + order[:3]))
    held = np.isin(pool.group, list(severity.calibration_groups(pool.group, 0, 1 / 3)))
    taught, planned = pool.take(~held), pool.take(held)
    ours = regret.world(taught, planned, THRESHOLDS, seeds=[0])
    other = regret.world(taught, planned, THRESHOLDS, bases, seeds=[0])
    assert other.model.sha256 == severity.fit(taught.classes, taught.area, taught.severity(bases),
                                              taught.group, CLASSES, [0]).sha256
    assert np.array_equal(ours.chances, planned.grade_chances(THRESHOLDS))
    assert np.array_equal(other.chances, planned.grade_chances(THRESHOLDS, bases))
    known = np.eye(6)[planned.classes]

    def wrong(model, chances):
        return np.abs(model.grade_chances(known, planned.area, THRESHOLDS) - chances).sum(1).mean()

    assert wrong(ours.model, ours.chances) < 0.25 and wrong(other.model, other.chances) < 0.25
    assert wrong(ours.model, other.chances) > 0.6


def test_a_study_from_its_layouts_to_the_error_of_its_mean(images):
    """The whole chain, as a study on a resample of the units uses it: four heads that know the
    classes better and better, or worse, against one that knows nothing of them."""
    rng = np.random.default_rng(4)
    of_unit = regret.class_of_units(regret.units_of(images), images.classes)
    units = np.concatenate([rng.choice(np.flatnonzero(of_unit == k), (of_unit == k).sum())
                            for k in range(6)])
    layouts = [regret.layout(images, "test", 1.0, d, units) for d in range(30)]
    design = regret.design(images, layouts)
    assert np.array_equal(design.stratum, of_unit[units])
    known, chances = np.eye(6)[images.classes], images.grade_chances(THRESHOLDS)
    heads = np.stack([share * known + (1 - share) / 6 for share in (0.0, 0.7, 0.8, 0.9, 1.0)])
    believed = planning.believed_grades(planning.EXPECTED, _Rule(), heads, images.area, THRESHOLDS)
    worth = regret.values([coil for of_layout in layouts for coil in of_layout], believed, chances,
                          CONSTRAINTS, GRID).expected
    gains = worth[:, 1:] - worth[:, :1]
    found = inference.error_of_mean(gains, design)
    assert found.mean == pytest.approx(gains.mean()) and found.interval()[0] > 0
    nothing = inference.error_of_mean(worth[:, 1:] - worth[:, 1:], design)
    assert (nothing.mean, nothing.se) == (0, 0)


def test_the_values_of_one_layout_are_those_that_were_stored(pool):
    """One layout of the pool, cut for the true chances and for those of a defect of unknown
    class. No fitted model is in these numbers: only a change of the layouts, of the plans or of
    the valuation moves them."""
    chances = pool.grade_chances(THRESHOLDS)
    unknown = _Rule().grade_chances(np.full((len(pool), 6), 1 / 6), pool.area, THRESHOLDS)
    coils = regret.layout(pool, "pool", 1.0, 1)
    worth = regret.values(coils, np.stack([chances, unknown]), chances, CONSTRAINTS, (100, 20))
    assert len(coils) == 45
    for name, true_and_unknown in {"without_band": [57120.9818, 56790.0691],
                                   "with_band": [56220.0293, 56132.5851],
                                   "expected": [56985.8389, 56691.4465],
                                   "drawn": [57102.6855, 56744.0312],
                                   "failing": [448.3900, 424.7469]}.items():
        assert getattr(worth, name).sum(axis=0) == pytest.approx(true_and_unknown, abs=1e-3), name
