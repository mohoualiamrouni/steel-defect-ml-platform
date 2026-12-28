"""What ties the pilot's pieces together: the coils, the alpha and the random stream that each task
asks for, and what each reading is set beside."""
import numpy as np
import pytest

from steeldefect_decision import inference, pilot, regret, study
from steeldefect_simulator import coils as sim
from steeldefect_simulator import manifest

pytestmark = pytest.mark.usefixtures("few_splits")


@pytest.fixture
def asked(monkeypatch):
    """The subset, the cost, the alpha and the dispositions that the tasks ask for: no coil is made
    nor cut, and one split teaches a severity model."""
    calls = []
    monkeypatch.setattr(study, "SPLITS", (0,))
    monkeypatch.setattr(study, "layouts", lambda images, subset, setting, dispositions: (
        calls.append((subset, setting.cost, setting.alpha, dispositions)) or [[]]))
    for module, name in ((pilot, "gains"), (study, "worths"), (study, "read_main"),
                         (regret, "design"), (inference, "error_of_mean"),
                         (inference, "error_of_ratio")):
        monkeypatch.setattr(module, name, lambda *_: (None, None))
    return calls


def test_each_task_lays_the_images_out_as_the_plan_says(folds, asked):
    def of(task, *arguments):
        asked.clear()
        task(folds[1], *arguments)
        return list(asked)

    assert of(pilot.main_task, 5.0, 1.0) == [("pool", 5.0, 1.0, range(1001, 1201))]
    assert of(pilot.main_task, 10.0, 0.1) == [("pool", 10.0, 0.1, range(1001, 1201))]
    assert of(pilot.dataset_task, 10.0, 3) == [("pool", 10.0, 10.0, range(203_000, 203_200))]
    for task, arguments in ((pilot.declared_task, ()), (pilot.equal_task, ()),
                            (pilot.measured_task, (60, 0)), (pilot.resampled_task, (0,)),
                            (pilot.area_task, ("unknown",)), (pilot.area_task, ("misread",)),
                            (pilot.shape_task, ("whole width",))):
        assert of(task, *arguments) == [("pool", 10.0, 1.0, range(1001, 1021))]
    assert of(pilot.shape_task, "fine grid") == [("pool", 10.0, 1.0, range(1001, 1011))]
    assert of(pilot.order_task, 0) == [("pool", 10.0, 1.0, range(1001, 1006))] * 2


def test_the_pilot_s_random_streams_are_its_own(folds, asked, monkeypatch):
    """At the fold and the draws numbered 0: NumPy reads a short seed as if zeros followed it."""
    seeds, stream = [], np.random.default_rng
    monkeypatch.setattr(np.random, "default_rng", lambda seed: seeds.append(seed) or stream(seed))
    pilot.dataset_task(folds[0], 1.0, 0)
    pilot.orders_of_bases()
    pilot.criterion_fails(np.full(6, 0.9), np.arange(6))
    pilot.measured_task(folds[0], 60, 0)
    pilot.resampled_task(folds[0], 0)
    pilot.area_task(folds[0], "misread")
    mine = [tuple(np.trim_zeros(seed, "b")) for seed in seeds if isinstance(seed, list)]
    assert len(mine) == len(set(mine)) == 6
    simulator = {sim._SEVERITY, sim._COILS, sim._LAYOUT, manifest._SLICE_STREAM}
    assert {seed[1] for seed in mine} == {pilot.STREAM} and pilot.STREAM not in simulator


def test_each_draw_is_another(folds, asked, monkeypatch):
    models, streams = [], []
    monkeypatch.setattr(pilot, "gains", lambda coils, known, model, *_: (
        models.append(model.sha256) or (None, None)))
    for draw in range(3):
        pilot.measured_task(folds[0], 60, draw)
        pilot.resampled_task(folds[0], draw)
    assert len(set(models)) == 6
    monkeypatch.setattr(pilot, "synthetic", lambda fold, rng: streams.append(rng.random()) or fold)
    for fold in folds[:2]:
        for number in range(2):
            pilot.dataset_task(fold, 1.0, number)
    assert len(set(streams)) == 4


def test_misread_areas_do_not_change_the_severities_that_teach(folds, asked, monkeypatch):
    seen = []
    monkeypatch.setattr(pilot.severity, "fit",
                        lambda classes, area, severity, *_: seen.append(severity))
    for how in pilot.AREAS:
        pilot.area_task(folds[0], how)
    assert len(seen) == 2 and all(np.array_equal(s, folds[0].taught.severity()) for s in seen)


def test_the_declared_order_is_placed_among_the_others():
    none = float("nan")
    assert pilot.standing([5.0, 1.0, none, 2.0, 3.0, 4.0], 3.0) == {
        "values": 5, "min_quartiles_max": [1.0, 2.0, 3.0, 4.0, 5.0], "below_the_declared": 2}
    assert pilot.standing([none], 3.0) == {
        "values": 0, "min_quartiles_max": [], "below_the_declared": 0}


def test_what_is_changed_is_read_beside_the_declared_setting_on_the_same_coils(monkeypatch):
    """Invented gains that say which task, and which coil, they come from."""
    monkeypatch.setattr(pilot, "intervals", lambda fold: {"true": 0.9})
    monkeypatch.setattr(pilot, "warm_temperature", len)

    def error(mean):
        return inference.ErrorOfMean(mean, 0.01, 0.0, 0.0, 0.0, 19)

    def result(task):
        name, f, *arguments = task
        if name == "main":
            return {"gain": error(1.0), "share": error(0.5)}
        if name == "dataset":
            return {"gain": error(float(arguments[1])), "share": error(float(arguments[1]))}

        def of(value, coils):
            value = value * np.ones(coils)
            return value[:, None] * np.ones((1, 4)), np.full((coils, 4), 2.0)

        if name == "order":
            return {"taught": of(1000.0 + arguments[0], 70), "stale": of(-arguments[0], 70)}
        if name == "declared":
            return of(1000.0 * f + np.arange(280), 280)
        if name == "measured":
            return of(sum(arguments), 280)
        return of(0.0, 140 if arguments == ["fine grid"] else 280)

    read = pilot.read({task: result(task) for task in pilot.tasks()}, [0, 1, 2])

    def declared(of):
        return of["declared"]["gain"]["folds"]

    assert declared(read["equal_bases"]) == [139.5, 1139.5, 2139.5]
    assert declared(read["shape"]["fine grid"]) == [69.5, 1069.5, 2069.5]
    assert {n: [d["gain"]["mean"] for d in of] for n, of in read["measured"].items()} == {
        str(n): [float(n + d) for d in range(pilot.DRAWS)] for n in pilot.MEASURED}
    # the orders' five layouts hold 70 coils: 1034.5 on average for the declared one
    orders = read["orders"]
    assert declared(orders) == [34.5, 1034.5, 2034.5] and len(orders["each"]) == 50
    assert [o["bases"] for o in orders["each"]] == pilot.orders_of_bases()
    assert [o["taught"]["gain"]["mean"] for o in orders["each"]] == [1000.0 + j for j in range(50)]
    assert orders["taught"]["gain"] == {"values": 50, "below_the_declared": 35,
                                        "min_quartiles_max": [1000, 1012.25, 1024.5, 1036.75, 1049]}
    assert orders["stale"]["share"]["min_quartiles_max"][0] == -49 / 2
    assert orders["stale"]["share"]["below_the_declared"] == 50
