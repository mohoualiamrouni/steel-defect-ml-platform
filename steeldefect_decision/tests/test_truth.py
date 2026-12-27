"""The exact chances of the grades, against the simulator's own draws and a numerical integral, and
the images of the manifest as the rule sees them."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from datamining.cutting.constraints import CuttingConstraints, severity_grades
from steeldefect_decision import truth
from steeldefect_simulator import coils as sim
from steeldefect_simulator import manifest

THRESHOLDS = CuttingConstraints().quality_thresholds


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.mark.parametrize("name, area", [("crazing", 0.3), ("patches", 0.05), ("scratches", 0.0),
                                        ("rolled-in_scale", 0.9)])
def test_the_chances_are_the_frequencies_of_the_simulator_s_draws(name, area):
    n = 200_000
    draws = sim.severity_draws(n, seed=77)
    severity = sim.severity_rule([name] * n, np.full(n, area), draws["noise"], draws["outlier"])
    seen = np.bincount(severity_grades(severity, THRESHOLDS), minlength=4) / n
    chance = truth.grade_chances([name], [area], THRESHOLDS)[0]
    assert np.abs(seen - chance).max() < 5 * np.sqrt(0.25 / n)
    rare = chance < 0.01                                      # a rare grade, on its own scale
    assert (np.abs(seen - chance)[rare] <= 5 * np.sqrt(chance[rare] / n) + 1e-9).all()


@pytest.mark.parametrize("mean", [0.05, 0.31, 0.4, 0.62])
@pytest.mark.parametrize("threshold", [0.2, 0.4, 0.6])
def test_the_outliers_are_integrated_exactly(mean, threshold):
    low, high = sim.OUTLIER_SHIFT
    shifted = quad(lambda u: norm.cdf((threshold - mean - u) / sim.SEVERITY_NOISE_SD),
                   low, high, epsabs=1e-12)[0] / (high - low)
    by_hand = ((1 - sim.OUTLIER_P) * norm.cdf((threshold - mean) / sim.SEVERITY_NOISE_SD)
               + sim.OUTLIER_P * shifted)
    assert truth.severity_below(threshold, np.array([mean]))[0] == pytest.approx(by_hand, abs=1e-10)


def test_a_grade_out_of_reach_has_no_chance_not_a_negative_one():
    """Between two thresholds far above the severity, the chance is the difference of two numbers
    next to one, which a rounding can put in the wrong order: the planner would refuse it."""
    for base in np.arange(0.0, 0.05, 0.001):
        far = base + 0.556
        chances = truth.grade_chances(["any"], [0.625], (0.2, far, far + 0.001), {"any": base})
        assert (chances >= 0).all() and chances.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("thresholds", [(0.0, 0.4, 0.6), (0.2, 0.4, 1.0)])
def test_a_threshold_where_the_severity_is_clipped_is_refused(thresholds):
    with pytest.raises(ValueError, match="clipped"):
        truth.grade_chances(["patches"], [0.05], thresholds)


@pytest.mark.parametrize("subset, n", [("pool", 1080), ("ab_slice", 360), ("test", 360)])
def test_the_images_are_the_manifest_s(frames, subset, n):
    images = truth.images_of(frames, subset)
    rows = frames["images"].set_index("image_id").loc[images.image_id]
    assert len(images) == n and set(rows["subset"]) == {subset}
    assert images.image_id.tolist() == sorted(images.image_id)
    assert images.severity().tolist() == rows["severity_rule"].tolist()
    assert [truth.CLASSES[k] for k in images.classes] == rows["class_name"].tolist()
    assert images.group.tolist() == rows["group"].tolist()
    assert images.noise.tolist() == rows["severity_noise"].tolist()
    assert images.outlier.tolist() == rows["severity_outlier"].tolist()
    with pytest.raises(ValueError, match="no image in the subset"):
        truth.images_of(frames, "train")


def test_some_of_the_images_can_be_taken(frames):
    images = truth.images_of(frames, "test")
    some = images.take(np.array([5, 0, 5]))
    assert some.image_id.tolist() == [images.image_id[k] for k in (5, 0, 5)]
    assert some.severity().tolist() == images.severity()[[5, 0, 5]].tolist()
    assert np.array_equal(some.grade_chances(THRESHOLDS),
                          images.grade_chances(THRESHOLDS)[[5, 0, 5]])


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_an_image_in_a_band_is_one_whose_severity_the_layout_raised(frames, alpha):
    images = truth.images_of(frames, "pool")
    covered = truth.in_scrap_band(frames, images, alpha)
    layout = frames["layouts"]
    layout = layout[layout["layout_alpha"] == alpha].set_index("image_id").loc[images.image_id]
    assert 0 < covered.sum() < 40
    assert (layout["severity_true"].to_numpy()[~covered] == images.severity()[~covered]).all()
    assert (layout["severity_true"].to_numpy()[covered] >= sim.SCRAP_BAND_SEVERITY[0]).all()
    with pytest.raises(ValueError, match="no layout of alpha 2.0"):
        truth.in_scrap_band(frames, images, 2.0)


@pytest.mark.parametrize("alpha, n", [(0.1, 1058), (1.0, 1067), (10.0, 1064)])
def test_the_images_that_teach_are_the_pool_s_out_of_the_scrap_bands(frames, alpha, n):
    taught = truth.taught_images(frames, alpha)
    of = frames["images"].set_index("image_id").loc[taught.image_id]
    layout = frames["layouts"]
    layout = layout[layout["layout_alpha"] == alpha].set_index("image_id").loc[taught.image_id]
    assert set(of["subset"]) == {"pool"} and not layout["in_scrap_band"].any()
    assert len(taught) == n                                   # of the pool's 1,080 images
    assert taught.severity().tolist() == layout["severity_true"].tolist()


def test_with_other_bases_the_severities_and_the_chances_change_together(frames):
    images = truth.images_of(frames, "test")
    bases = dict(zip(truth.CLASSES, np.roll([sim.BASE_SEVERITY[c] for c in truth.CLASSES], 1)))
    names = dict(zip(truth.CLASSES, np.roll(truth.CLASSES, 1)))       # whose base each class has
    renamed = np.array([names[c] for c in images.class_name])
    assert np.array_equal(images.grade_chances(THRESHOLDS, bases),
                          truth.grade_chances(renamed, images.area, THRESHOLDS))
    assert not np.allclose(images.grade_chances(THRESHOLDS, bases),
                           images.grade_chances(THRESHOLDS))
    # the same noise and outliers, on another base: the severities move with the bases
    moved = images.severity(bases) - images.severity()
    by_hand = (0.5 + 0.8 * images.area) * np.array(
        [bases[c] - sim.BASE_SEVERITY[c] for c in images.class_name])
    inside = (images.severity() > 0) & (images.severity(bases) > 0)
    assert moved[inside] == pytest.approx(by_hand[inside], abs=2e-6)
