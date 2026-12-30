"""The defects that look like a complaint's, on a small run written by hand: a vector is an angle,
so that each cosine and each count can be checked on paper."""
import datetime as dt
import json

import numpy as np
import pytest

import run_look_alikes_neu as runner
from datamining.cutting.constraints import CuttingConstraints
from datamining.cutting.plan_rows import config_of
from steeldefect_decision import alike, planning
from steeldefect_decision.tests.listed import by_hand
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE
from steeldefect_platform.storage import SQLiteStore

START = dt.datetime(2026, 1, 1, 6, tzinfo=dt.timezone.utc)
MODEL, SOURCE = "backbone", "made-up"
WORTH = {"A": 1.0, "B": 0.7, "C": 0.4, "scrap": 0.0}
#: The coils, 1 m wide: their pieces, from, to (m) and quality.
CUTS = {"Q": ((0, 40, "A"), (40, 60, "C"), (60, 90, "B"), (90, 100, "scrap"), (100, 120, "B")),
        "B": ((0, 30, "C"), (30, 50, "scrap")),
        "D": ((0, 50, "B"),), "E": ((0, 50, "C"), (50, 60, "scrap")), "P": ((0, 50, "C"),)}
#: The defects: their coil, their place along it (m), the angle (degrees) and the length of their
#: vector. ``q`` is the complaint's. No run plans the coil T; only the run ``other`` plans P.
DEFECTS = {"q": ("Q", 45.0, 0, 1), "a": ("Q", 45.2, 0, 1), "o": ("Q", 80.0, 20, 1),
           "o2": ("Q", 110.0, 10, 1), "s": ("Q", 95.0, -25, 1), "b1": ("B", 10.0, 4, 1),
           "b2": ("B", 11.0, 6, 1), "b3": ("B", 40.0, 3, 1), "d": ("D", 10.0, 30, 10),
           "e1": ("E", 10.0, 90, 50), "e2": ("E", 55.0, -30, 1), "p": ("P", 10.0, 28, 1),
           "t1": ("T", 10.0, 0, 1), "t2": ("T", 20.0, 45, 1)}
#: The defects whose likeliest class is not that of the others.
OTHER_CLASS = {"e2"}
#: Two groups of defects and their coils: one that no run plans, and one that they all plan.
GROUPS = {"g": "G", "g2": "D"}


def _vector(angle, length):
    return length * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])


def _plan(run, coil, cut):
    """A plan of a coil that is 1 m wide, and its pieces."""
    pieces = [{"plan_id": f"{run}-{coil}", "coil_id": coil, "piece_idx": k, "x0_m": float(x0),
               "x1_m": float(x1), "y0_m": 0.0, "y1_m": 1.0, "area_m2": float(x1 - x0),
               "grade": grade, "piece_value": (x1 - x0) * WORTH[grade], "grade_chance": 0.95}
              for k, (x0, x1, grade) in enumerate(cut)]
    total, cuts = sum(p["piece_value"] for p in pieces), len(pieces) - 1
    share = {g: sum(p["area_m2"] for p in pieces if p["grade"] == g) / cut[-1][1] for g in WORTH}
    return {"plan_id": f"{run}-{coil}", "coil_id": coil, "run_id": run, "n_pieces": len(pieces),
            "total_value": total, "n_cuts": cuts, "net_value": total - cuts,
            "expected_value": total, "grade_A_frac": share["A"], "grade_B_frac": share["B"],
            "grade_C_frac": share["C"], "scrap_frac": share["scrap"],
            "classifier_model_version": "models:/head/1",
            "severity_model_version": "models:/severity/1", "source_version": SOURCE,
            "created_ts": START, **config_of(CuttingConstraints(cut_cost=1.0), (100, 20),
                                             planning.EXPECTED, planning.PROMISE)}, pieces


def _known(plan, pieces, defects, other):
    """What a plan was made from: every defect of its coil, in the piece that holds it."""
    return [{"plan_id": plan["plan_id"], "segmentation_id": name, "area_frac": 0.1,
             "piece_idx": next(p["piece_idx"] for p in pieces if p["x0_m"] <= x <= p["x1_m"]),
             "class_probabilities": json.dumps({"crazing": 0.8, "scratches": 0.2} if name in other
                                               else {"crazing": 0.1, "scratches": 0.9}),
             "severity": 0.5, "severity_lo": 0.4, "severity_hi": 0.6, "p_grade_a": 0.0,
             "p_grade_b": 0.2, "p_grade_c": 0.75, "p_scrap": 0.05}
            for name, (coil, x, *_) in defects.items() if coil == plan["coil_id"]]


def _write(root, defects=DEFECTS, runs=None, vectors=None, models=None, other=OTHER_CLASS):
    """A store that keeps the contract. ``runs`` gives the cuts of each run by coil: by default the
    run ``r`` cuts every coil but P as in CUTS, and the run ``other`` leaves each in one piece."""
    runs = runs or {"r": {c: cut for c, cut in CUTS.items() if c != "P"},
                    "other": {c: ((0, cut[-1][1], "A"),) for c, cut in CUTS.items()}}
    lengths = {coil: 50.0 for coil, *_ in defects.values()}
    for planned in runs.values():
        lengths.update({c: float(cut[-1][1]) for c, cut in planned.items()})
    of = {i: (models or {}).get(i, MODEL) for i in defects}
    if vectors is None:
        vectors = np.array([_vector(angle, length) for *_, angle, length in defects.values()])
    plans, pieces, known = [], [], []
    for run, planned in runs.items():
        for coil, cut in planned.items():
            plan, of_plan = _plan(run, coil, cut)
            of_defects = _known(plan, of_plan, defects, other)
            holding = {d["piece_idx"] for d in of_defects}
            plans.append(plan)
            pieces += [{**p, "max_severity": 0.5, "sev_lo": 0.4, "sev_hi": 0.6}
                       if p["piece_idx"] in holding else p for p in of_plan]
            known += of_defects
    out = SQLiteStore(root)
    for table, its_rows in {
            contract.COILS_TABLE: [
                {"coil_id": c, "length_m": length, "width_m": 1.0, "grade": "DP600",
                 "source_version": SOURCE} for c, length in lengths.items()],
            contract.IMAGES_TABLE: [
                {"image_id": f"i-{i}", "coil_id": coil, "split": "test" if coil == "T" else "pool",
                 "image_uri": f"sha256:{i}", "source_version": SOURCE}
                for i, (coil, *_) in defects.items()],
            OBT_TABLE: [
                {"segmentation_id": i, "coil_id": coil, "line_id": "L", "image_id": f"i-{i}",
                 "event_ts": START, "date_key": START.date(), "defect_kind": "local",
                 "cnn_model_uri": of[i], "cnn_dim": vectors.shape[1], "pos_x_m": float(x),
                 "pos_y_m": 0.5, "source_version": SOURCE} for i, (coil, x, *_) in defects.items()],
            contract.PLANS_TABLE: plans, contract.PLAN_PIECES_TABLE: pieces,
            contract.PLAN_DEFECTS_TABLE: known,
            contract.MANIFEST_TABLE: [
                {"model_name": name, "model_version": 1, "image_id": "i-b1", "coil_id": "B"}
                for name in ("head", "severity")]}.items():
        out.create_table(table)
        out.append(table, its_rows)
    names = list(defects)
    for model in set(of.values()):
        mine = [k for k, i in enumerate(names) if of[i] == model]
        out.write_embeddings(model, [names[k] for k in mine], vectors[mine])
    return out


@pytest.fixture
def store(tmp_path):
    out = _write(tmp_path / "store")
    yield out
    out.close()


def _list(store, n=2, defect_id="q"):
    return alike.look_alikes(store, "r", defect_id, n)


def _said(*lines):
    return [(of["segmentation_id"], of["coil_id"], of["piece_idx"], of["common"]) for of in lines]


def _cos(degrees):
    return pytest.approx(np.cos(np.radians(degrees)), abs=1e-6)


def test_the_store_of_these_tests_keeps_the_contract(store):
    assert contract.violations(store) == []


def test_a_line_is_a_sold_piece_by_its_nearest_defect_and_the_nearest_comes_first(store):
    found = _list(store)
    assert (found["defect"], found["model"]) == ("q", MODEL)
    # b1 and b2 are on one piece; b3, the nearest of all, is on scrap; d's vector is a long one
    assert _said(*found["of_other_coils"]) == [("b1", "B", 0, 3), ("d", "D", 0, 4)]
    assert [of["cosine"] for of in found["of_other_coils"]] == [_cos(4), _cos(30)]
    assert _said(found["next"]) == [("e1", "E", 0, 5)]
    # the coil's other pieces, the most alike first: not the complaint's own, where its exact twin
    # a is
    assert _said(*found["of_the_coil"]) == [("o2", "Q", 4, 4), ("o", "Q", 2, 4)]


def test_another_defect_of_the_coil_has_a_list_of_its_own(store):
    found = _list(store, defect_id="o")
    assert _said(*found["of_the_coil"]) == [("o2", "Q", 4, 4), ("a", "Q", 1, 4)]
    assert _said(*found["of_other_coils"])[0][0] == "d"            # 10 degrees from it, b2 14


def test_the_count_is_taken_among_the_defects_of_the_likeliest_class(store, tmp_path):
    """On the other coils, e2 is of another class; the nearest defect of another coil may be of any
    class, and is 4 degrees from b1 and b2, 3 from b3, 10 from d and 60 from e1."""
    found = _list(store, n=9)
    assert (found["likeliest_class"], found["common_of"]) == ("scratches", 5)
    assert [of["common"] for of in found["of_other_coils"]] == [3, 4, 5]
    everywhere = _write(tmp_path / "one class", other=())
    of_all, alone = _list(everywhere, n=9), _list(everywhere, n=9, defect_id="s")
    everywhere.close()
    assert of_all["common_of"] == 6 and [of["common"] for of in of_all["of_other_coils"]] == [
        3, 5, 6]                                                    # e2 is 5 degrees from s
    assert alone["common_of"] == 6
    of_another = _write(tmp_path / "another", other={"q"})
    none = _list(of_another)
    of_another.close()
    assert none["common_of"] == 0 and {of["common"] for of in none["of_other_coils"]} == {0}


def test_the_scrap_is_not_listed_and_is_counted(store, tmp_path):
    """Three pieces cut out as scrap hold a defect: b3 at 3 degrees, s, on the complaint's own coil,
    at 25, and e2, as near as d, the last line. Were o's piece scrap too, o would be the nearest of
    the coil, at 20. Were every piece of the other coils, the nearest would be b3 still."""
    found = _list(store)
    assert found["scrap_of_other_coils"]["pieces"] == 2
    assert _said(found["scrap_of_other_coils"]["nearest"]) == [("b3", "B", 1, 1)]
    assert found["scrap_of_the_coil"]["pieces"] == 1
    assert _said(found["scrap_of_the_coil"]["nearest"]) == [("s", "Q", 3, 4)]
    assert _list(store, n=1)["scrap_of_other_coils"]["pieces"] == 1     # e2 is after b1
    more = tuple((x0, x1, "scrap" if x0 in (60, 90) else grade) for x0, x1, grade in CUTS["Q"])
    twice = _write(tmp_path / "twice", runs={"r": {"Q": more, "B": CUTS["B"]}})
    of_the_coil = _list(twice)["scrap_of_the_coil"]
    twice.close()
    assert of_the_coil["pieces"] == 2 and of_the_coil["nearest"]["segmentation_id"] == "o"
    all_scrap = {c: tuple((x0, x1, "scrap") for x0, x1, _ in cut) if c in "BDE" else cut
                 for c, cut in CUTS.items() if c != "P"}
    scrapped = _write(tmp_path / "scrapped", runs={"r": all_scrap})
    found = _list(scrapped)
    scrapped.close()
    assert found["of_other_coils"] == [] and found["next"] is None
    assert found["scrap_of_other_coils"]["pieces"] == 5
    assert _said(found["scrap_of_other_coils"]["nearest"]) == [("b3", "B", 1, 1)]


def test_a_list_longer_than_the_run_ends_with_nothing_after_it(store):
    found = _list(store, n=9)
    assert [line[0] for line in _said(*found["of_other_coils"])] == ["b1", "d", "e1"]
    assert found["next"] is None


def test_what_the_run_did_not_plan_is_left_out_and_counted(store):
    """p, on a coil that only another run planned, and t1 and t2, on a coil that no run planned,
    would come before e1; the plans of the other run cut the same coils in one piece. A group of
    defects has no place: its coil is not one that lacks a plan, and a plan does not lack it."""
    store.append(contract.COILS_TABLE, [{"coil_id": "G", "length_m": 9.0, "width_m": 1.0}])
    store.append(contract.IMAGES_TABLE, [
        {"image_id": f"i-{i}", "coil_id": coil, "split": "pool"} for i, coil in GROUPS.items()])
    store.append(OBT_TABLE, [{
        "segmentation_id": i, "coil_id": coil, "line_id": "L", "image_id": f"i-{i}",
        "event_ts": START, "date_key": START.date(), "defect_kind": "group",
        "cnn_model_uri": MODEL, "cnn_dim": 2} for i, coil in GROUPS.items()])
    found = _list(store, n=9)
    assert {of["plan_id"] for of in found["of_other_coils"]} == {"r-B", "r-D", "r-E"}
    assert found["common_of"] == 5 and found["coils_not_planned"] == 2
    assert found["in_no_piece"] == 0


@pytest.mark.parametrize("table", [contract.PLAN_DEFECTS_TABLE, contract.PLAN_PIECES_TABLE])
def test_the_defects_that_a_plan_does_not_hold_are_counted(store, table):
    """A run that was stopped before its last rows: the coil B is planned, and its defects are in
    no piece of the store."""
    store.db.execute(f"DELETE FROM {table} WHERE plan_id = 'r-B'")
    found = _list(store, n=9)
    assert [line[0] for line in _said(*found["of_other_coils"])] == ["d", "e1"]
    assert (found["in_no_piece"], found["common_of"], found["lost"]) == (3, 2, 0)


def test_the_defects_that_the_obt_does_not_hold_are_counted(store):
    store.db.execute(f"DELETE FROM {OBT_TABLE} WHERE coil_id = 'B'")
    found = _list(store, n=9)
    assert [line[0] for line in _said(*found["of_other_coils"])] == ["d", "e1"]
    assert (found["lost"], found["in_no_piece"]) == (3, 0)
    assert found == by_hand(store, "r", "q", 9)


@pytest.mark.parametrize("defect_id", ["q", "a", "o", "o2", "s", "b1", "b3", "d", "e1", "e2"])
@pytest.mark.parametrize("n", [1, 2, 9])
def test_the_list_is_that_of_the_rows(store, defect_id, n):
    assert _list(store, n, defect_id) == by_hand(store, "r", defect_id, n)


@pytest.mark.parametrize("block", [1, 7, 1024])
def test_the_nearest_elsewhere_is_never_on_the_same_coil(block):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(60, 5))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    coils = rng.integers(0, 9, 60).astype(str)
    v[coils == "3"] = v[coils == "3"][0]                           # one image, several times
    by_loops = [max(float(v[i] @ v[j]) for j in range(60) if coils[j] != coils[i])
                for i in range(60)]
    found = alike.nearest_elsewhere(v, coils, block)
    assert found == pytest.approx(by_loops, abs=1e-6) and (found == np.round(found, 6)).all()
    assert (alike.nearest_elsewhere(v[:3], ["a", "a", "a"]) == -1.0).all()


def test_the_count_tells_two_prints_of_a_mark_from_the_usual_likeness_of_a_class(tmp_path):
    """Sixty defects on twenty coils, of two classes: the images of one are all alike, and those of
    the other are not. The complaint's is of the loose one. Two prints of its mark look less like it
    than two defects of the tight class look like each other."""
    rng = np.random.default_rng(1)
    names = [f"n{k:02d}" for k in range(60)]
    defects = {"q": ("Q", 5.0, 0, 1),
               **{i: (f"C{k % 20:02d}", 2.0 + k // 20 * 10, 0, 1) for k, i in enumerate(names)}}
    runs = {"r": {coil: ((0, 50, "C"),) for coil, *_ in defects.values()}}
    tight, loose, _ = np.linalg.qr(rng.normal(size=(30, 3)))[0].T
    base = np.vstack([loose, np.tile(tight, (30, 1)), np.tile(loose, (30, 1))])
    spread = np.repeat([1.0, 0.2, 1.0], [1, 30, 30])[:, None] / 30 ** 0.5
    base += spread * rng.normal(size=(61, 30))

    def lists(name, vectors, *defect_ids):
        store = _write(tmp_path / name, defects, runs, vectors=vectors, other=set(names[:30]))
        found = [_list(store, 5, i) for i in defect_ids]
        store.close()
        return found

    def counts(found):
        return [of["common"] / found["common_of"] for of in found["of_other_coils"]]

    def printed(times):
        """The mark of the complaint, on its coil and on this number of others."""
        v = base.copy()
        prints = [0, *range(31, 31 + times)]
        v[prints] = base[0] + 0.5 * rng.normal(size=(times + 1, 30)) / 30 ** 0.5
        return v

    def cosines(found):
        return [of["cosine"] for of in (*found["of_other_coils"], found["next"])]

    first = np.array([counts(found)[0] for found in lists("nothing", base, *names)])
    assert all(0.35 < np.median(of) < 0.65 for of in (first[:30], first[30:]))
    [two] = lists("two", printed(2), "q")
    unit = base[1:31] / np.linalg.norm(base[1:31], axis=1, keepdims=True)
    usual_in_the_tight_class = np.median((unit @ unit.T)[np.triu_indices(30, 1)])
    assert two["of_other_coils"][1]["cosine"] < usual_in_the_tight_class
    assert {of["segmentation_id"] for of in two["of_other_coils"][:2]} == {"n30", "n31"}
    assert max(counts(two)[:2]) <= 0.07 and min(counts(two)[2:]) > 0.07
    [twenty] = lists("twenty", printed(20), "q")
    after_the_two, over_the_list = cosines(two)[1] - cosines(two)[2], np.ptp(cosines(twenty))
    assert after_the_two > over_the_list                      # the two stand out, the twenty do not
    assert 10 <= twenty["next"]["common"] <= 20
    [alone] = lists("alone", np.vstack([-tight - loose, base[1:]]), "q")
    assert counts(alone) == [1.0] * 5 and alone["next"]["common"] == 30


def test_the_measure_reads_the_list_that_the_module_makes(tmp_path, monkeypatch):
    """``run_look_alikes_neu.py`` makes its lines by code of its own, one for each place. The module
    is asked the same: the image that asks alone on its coil, the crop asked for alone on another,
    and each other place on a coil of its own, in one piece."""
    rng = np.random.default_rng(2)
    places = np.repeat(np.arange(12), 2)
    X, before = rng.normal(size=(12, 6))[places] + rng.normal(size=(24, 6)), []
    for i in range(0, 24, 2):                                      # i + 1 is the crop asked for
        defects = {f"d{k:02d}": ("J" if k == i + 1 else f"C{places[k]:02d}", 1.0 + k % 2, 0, 1)
                   for k in range(24)}
        store = _write(tmp_path / str(i), defects, {"r": {
            coil: ((0, 50, "C"),) for coil, *_ in defects.values()}}, vectors=X)
        lines = _list(store, 12, f"d{i:02d}")["of_other_coils"]
        store.close()
        before.append([of["segmentation_id"] for of in lines].index(f"d{i + 1:02d}"))
    unit = X / np.linalg.norm(X, axis=1, keepdims=True)
    for n in range(1, 12):
        monkeypatch.setattr(runner, "LINES", n)
        shown = runner.shown(np.round(unit @ unit.T, alike.DECIMALS), places)
        assert [bool(shown[i, i + 1]) for i in range(0, 24, 2)] == [k < n for k in before], n
    assert len(set(before)) > 4


def test_the_likeliest_class_comes_with_its_probability():
    said = json.dumps({"crazing": 0.2, "scratches": 0.5, "patches": 0.3})
    assert alike.likeliest(said) == ("scratches", 0.5)


# -- what cannot be compared -----------------------------------------------------------------------

@pytest.mark.parametrize("n", [0, -1])
def test_a_list_has_one_line_or_more(store, n):
    with pytest.raises(ValueError, match=f"one line or more, not {n}"):
        _list(store, n)


def test_a_defect_that_the_run_does_not_hold_has_no_list(store):
    for run, defect in (("r", "p"), ("r", "t1"), ("none", "q")):
        with pytest.raises(LookupError, match=f"planned 0 defects '{defect}', not one"):
            alike.look_alikes(store, run, defect, 1)


def test_the_vectors_are_of_one_model_and_none_is_missing(tmp_path):
    store = _write(tmp_path / "two", models={"d": "another"})
    with pytest.raises(ValueError, match="name 2 embedding models"):
        _list(store)
    key = ("segmentation_id",)
    store.update(OBT_TABLE, [{"segmentation_id": "d", "cnn_model_uri": MODEL}], key)
    with pytest.raises(LookupError, match="^1 segmentations have no backbone embedding"):
        _list(store)                                               # the other model's is there
    store.update(OBT_TABLE, [{"segmentation_id": "d", "cnn_model_uri": None}], key)
    with pytest.raises(ValueError, match="and 1 name none"):
        _list(store)
    store.close()


@pytest.mark.parametrize("length", [0.0, np.nan, np.inf])
def test_a_vector_without_a_direction_is_refused(tmp_path, length):
    store = _write(tmp_path / "flat", {**DEFECTS, "e1": ("E", 10.0, 45, length)})
    with pytest.raises(ValueError, match="has no direction"):
        _list(store)
    store.close()
