"""The defects that look like a complaint's, on a small run written by hand: a vector is an angle,
so that each cosine and each count can be checked on paper."""
import datetime as dt
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from datamining.cutting.constraints import CuttingConstraints
from datamining.cutting.plan_rows import config_of
from steeldefect_decision import alike, alike_sheet, case, case_facts, planning
from steeldefect_decision.tests.listed import by_hand, without_rows
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import manifest

START = dt.datetime(2026, 1, 1, 6, tzinfo=dt.timezone.utc)
MODEL = "backbone"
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


def _plan(run, coil, cut, source):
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
            "severity_model_version": "models:/severity/1", "source_version": source,
            "created_ts": START, **config_of(CuttingConstraints(cut_cost=1.0), (100, 20),
                                             planning.EXPECTED, planning.PROMISE)}, pieces


def _minutes(name):
    """When a defect passed: a minute of its own."""
    return START + dt.timedelta(minutes=zlib.crc32(name.encode()) % 600)


def _known(plan, pieces, defects, other):
    """What a plan was made from: every defect of its coil, in the piece that holds it."""
    return [{"plan_id": plan["plan_id"], "segmentation_id": name, "area_frac": 0.1,
             "piece_idx": next(p["piece_idx"] for p in pieces if p["x0_m"] <= x <= p["x1_m"]),
             "class_probabilities": json.dumps({"crazing": 0.8, "scratches": 0.2} if name in other
                                               else {"crazing": 0.1, "scratches": 0.9}),
             "severity": 0.5, "severity_lo": 0.4, "severity_hi": 0.6, "p_grade_a": 0.0,
             "p_grade_b": 0.2, "p_grade_c": 0.75, "p_scrap": 0.05}
            for name, (coil, x, *_) in defects.items() if coil == plan["coil_id"]]


def _write(root, defects=DEFECTS, runs=None, source="made-up", sources=None, vectors=None,
           models=None, digests=None, other=OTHER_CLASS):
    """A store that keeps the contract. ``runs`` gives the cuts of each run by coil: by default the
    run ``r`` cuts every coil but P as in CUTS, and the run ``other`` leaves each in one piece."""
    runs = runs or {"r": {c: cut for c, cut in CUTS.items() if c != "P"},
                    "other": {c: ((0, cut[-1][1], "A"),) for c, cut in CUTS.items()}}
    lengths = {coil: 50.0 for coil, *_ in defects.values()}
    for planned in runs.values():
        lengths.update({c: float(cut[-1][1]) for c, cut in planned.items()})
    sources, models, digests = sources or {}, models or {}, digests or {}
    of = {i: models.get(i, MODEL) for i in defects}
    if vectors is None:
        vectors = np.array([_vector(angle, length) for *_, angle, length in defects.values()])
    plans, pieces, known = [], [], []
    for run, planned in runs.items():
        for coil, cut in planned.items():
            plan, of_plan = _plan(run, coil, cut, sources.get(coil, source))
            plans.append(plan)
            pieces += of_plan
            known += _known(plan, of_plan, defects, other)
    out = SQLiteStore(root)
    for table, its_rows in {
            contract.COILS_TABLE: [
                {"coil_id": c, "length_m": length, "width_m": 1.0, "grade": "DP600",
                 "customer": f"customer-{c}", "source_version": sources.get(c, source)}
                for c, length in lengths.items()],
            contract.IMAGES_TABLE: [
                {"image_id": f"i-{i}", "coil_id": coil, "split": "test" if coil == "T" else "pool",
                 "image_uri": digests.get(i, f"sha256:{i}"),
                 "source_version": sources.get(coil, source)} for i, (coil, *_) in defects.items()],
            OBT_TABLE: [
                {"segmentation_id": i, "coil_id": coil, "line_id": "L", "image_id": f"i-{i}",
                 "event_ts": _minutes(i), "date_key": START.date(), "defect_kind": "local",
                 "cnn_model_uri": of[i], "cnn_dim": vectors.shape[1], "pos_x_m": float(x),
                 "pos_y_m": 0.5, "source_version": sources.get(coil, source)}
                for i, (coil, x, *_) in defects.items()],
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


def _file(store, x=45.0, n=2, defect_id=None):
    return case_facts.case_file(store, case_facts.Complaint("r", "Q", x, 0.5), n, defect_id)


def _list(store, **asked):
    return _file(store, **asked)["D3"]["look_alikes"]


def _said(lines):
    return [(of["known"]["segmentation_id"], of["coil"]["coil_id"], of["piece"]["piece_idx"],
             of["common"]) for of in lines]


def _cos(degrees):
    return pytest.approx(np.cos(np.radians(degrees)), abs=1e-6)


def test_the_store_of_these_tests_keeps_the_contract(store):
    assert contract.violations(store) == []


# -- the list --------------------------------------------------------------------------------------

def test_a_line_is_a_sold_piece_by_its_nearest_defect_and_the_nearest_comes_first(store):
    found = _list(store)
    assert found["compared"]["known"]["segmentation_id"] == "q" and found["model"] == MODEL
    # b1 and b2 are on one piece; b3, the nearest of all, is on scrap; d's vector is a long one
    assert _said(found["of_other_coils"]) == [("b1", "B", 0, 3), ("d", "D", 0, 4)]
    assert [of["cosine"] for of in found["of_other_coils"]] == [_cos(4), _cos(30)]
    assert (found["next"]["segmentation_id"], found["next"]["common"]) == ("e1", 5)
    # the coil's other pieces, the most alike first: not the complaint's own, where its exact twin
    # a is
    assert _said(found["of_the_coil"]) == [("o2", "Q", 4, 4), ("o", "Q", 2, 4)]


def test_the_count_is_taken_among_the_defects_of_the_likeliest_class(store, tmp_path):
    """On the other coils, e2 is of another class; the nearest defect of another coil may be of any
    class, and is 4 degrees from b1 and b2, 3 from b3, 10 from d and 60 from e1."""
    found = _list(store, n=9)
    assert (found["likeliest_class"], found["common_of"]) == ("scratches", 5)
    assert [of["common"] for of in found["of_other_coils"]] == [3, 4, 5]
    everywhere = _write(tmp_path / "one class", other=())
    of_all = _list(everywhere, n=9)
    alone = _list(everywhere, n=9, defect_id="s")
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
    the coil, at 20."""
    found = _list(store)
    nearest = found["scrap_of_other_coils"]["nearest"]
    assert (nearest["segmentation_id"], nearest["coil_id"], nearest["piece_idx"]) == ("b3", "B", 1)
    assert found["scrap_of_other_coils"]["pieces"] == 2 and nearest["common"] == 1
    assert found["scrap_of_the_coil"]["pieces"] == 1
    assert found["scrap_of_the_coil"]["nearest"]["segmentation_id"] == "s"
    assert _list(store, n=1)["scrap_of_other_coils"]["pieces"] == 1     # e2 is after b1
    more = tuple((x0, x1, "scrap" if x0 in (60, 90) else grade) for x0, x1, grade in CUTS["Q"])
    twice = _write(tmp_path / "twice", runs={"r": {"Q": more, "B": CUTS["B"]}})
    of_the_coil = _list(twice)["scrap_of_the_coil"]
    twice.close()
    assert of_the_coil["pieces"] == 2 and of_the_coil["nearest"]["segmentation_id"] == "o"
    all_scrap = {c: tuple((x0, x1, "scrap") for x0, x1, _ in cut) if c in "BDE" else cut
                 for c, cut in CUTS.items() if c != "P"}
    scrapped = _write(tmp_path / "scrapped", runs={"r": all_scrap})
    found, text = _list(scrapped), case.render(_file(scrapped))
    scrapped.close()
    assert found["of_other_coils"] == [] and found["next"] is None
    assert found["scrap_of_other_coils"]["pieces"] == 5
    assert ("- Pieces of the other coils cut out as scrap that hold a recorded defect, not listed: "
            "5. The nearest is B, 1, at 1 of 5 (0.999).") in text
    assert "On the other coils: none." in text and "How common a likeness is" in text


def test_a_list_longer_than_the_run_ends_with_nothing_after_it(store):
    found = _list(store, n=9)
    assert [line[0] for line in _said(found["of_other_coils"])] == ["b1", "d", "e1"]
    assert found["next"] is None
    assert "- No other sold piece of the run holds a recorded defect." in case.render(
        _file(store, n=9))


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
    assert {of["piece"]["plan_id"] for of in found["of_other_coils"]} == {"r-B", "r-D", "r-E"}
    assert found["common_of"] == 5 and found["coils_not_planned"] == 2
    assert found["in_no_piece"] == 0


@pytest.mark.parametrize("table", [contract.PLAN_DEFECTS_TABLE, contract.PLAN_PIECES_TABLE])
def test_the_defects_that_a_plan_does_not_hold_are_counted(store, table):
    """A run that was stopped before its last rows: the coil B is planned, and its defects are in
    no piece of the store."""
    store.db.execute(f"DELETE FROM {table} WHERE plan_id = 'r-B'")
    found = _file(store, n=9)
    listed, text = found["D3"]["look_alikes"], case.render(found)
    assert [line[0] for line in _said(listed["of_other_coils"])] == ["d", "e1"]
    assert (listed["in_no_piece"], listed["common_of"]) == (3, 2)
    assert "- Defects recorded on the coils of the run that their plans do not hold, not " \
           "compared: 3." in text
    assert "No other sold piece" not in text


@pytest.mark.parametrize("defect_id", ["q", "a", "o", "o2", "s", "b1", "b3", "d", "e1", "e2"])
@pytest.mark.parametrize("n", [1, 2, 9])
def test_the_list_is_that_of_the_rows(store, defect_id, n):
    assert alike.look_alikes(store, "r", defect_id, n) == by_hand(store, "r", defect_id, n)


@pytest.mark.parametrize("n", [1, 2, 9])
def test_the_file_quotes_the_rows_of_each_line(store, n):
    listed = _list(store, n=n)
    assert without_rows(listed) == by_hand(store, "r", "q", n)
    for of in (*listed["of_the_coil"], *listed["of_other_coils"]):
        name, coil = of["known"]["segmentation_id"], of["coil"]["coil_id"]
        assert (of["place"]["segmentation_id"], of["place"]["event_ts"]) == (
            name, _minutes(name).isoformat())
        assert of["image"]["image_uri"] == f"sha256:{name}"
        assert (of["known"]["plan_id"], of["piece"]["plan_id"]) == (f"r-{coil}", f"r-{coil}")
        assert of["piece"]["x0_m"] <= of["place"]["pos_x_m"] <= of["piece"]["x1_m"]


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
        found = [alike.look_alikes(store, "r", i, 5) for i in defect_ids]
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


# -- what is compared ------------------------------------------------------------------------------

def test_without_a_defect_at_the_place_nothing_is_compared(store):
    found = _file(store, x=50.0)                                   # q and a are 5 m away
    assert found["D3"]["look_alikes"] == {"compared": None}
    text = case.render(found)
    assert "within 1 m of the place: there is nothing to compare." in text
    assert "| look-alike |" not in text and COMPUTED.strip() not in text
    beyond = case_facts.case_file(store, case_facts.Complaint("r", "Q", 50.0, 0.5, 2.0), 2)
    assert "No defect is recorded within 2 m of the place: there is nothing" in case.render(beyond)


def test_a_named_defect_of_the_coil_is_compared_wherever_the_place_is(store):
    found = _file(store, x=50.0, defect_id="o")
    listed = found["D3"]["look_alikes"]
    assert listed["compared"]["known"]["segmentation_id"] == "o"
    assert _said(listed["of_the_coil"]) == [("o2", "Q", 4, 4), ("a", "Q", 1, 4)]
    assert _said(listed["of_other_coils"])[0][0] == "d"            # 10 degrees from it, b2 14
    assert "The defect compared is `o`, recorded 30.00 m from the place." in case.render(found)
    beside, nearest = (case.render(_file(store, defect_id=name)) for name in ("a", "q"))
    assert "The defect compared is `a`, recorded 0.20 m from the place." in beside
    assert "The defect compared is `q`, the nearest of the 2 recorded at the place." in nearest
    beyond = case.render(_file(store, x=44.198, defect_id="a"))    # the tolerance is 1 m
    assert "The defect compared is `a`, recorded 1.002 m from the place." in beyond
    with pytest.raises(LookupError, match="holds no defect 'b1'"):
        _file(store, defect_id="b1")


@pytest.mark.parametrize("n", [0, -1])
@pytest.mark.parametrize("x", [45.0, 50.0])
def test_a_list_has_a_line_whether_a_defect_is_there_or_not(store, n, x):
    with pytest.raises(ValueError, match=f"one line or more, not {n}"):
        _file(store, x=x, n=n)
    with pytest.raises(ValueError, match=f"one line or more, not {n}"):
        alike.look_alikes(store, "r", "q", n)


def test_a_defect_that_the_run_does_not_hold_has_no_list(store):
    for run, defect in (("r", "p"), ("r", "t1"), ("none", "q")):
        with pytest.raises(LookupError, match=f"planned 0 defects '{defect}', not one"):
            alike.look_alikes(store, run, defect, 1)


def test_the_rows_of_a_list_are_read_in_as_many_queries_whatever_its_length(store, monkeypatch):
    asked, query = [], SQLiteStore.query
    monkeypatch.setattr(SQLiteStore, "query",
                        lambda self, *args: asked.append(args) or query(self, *args))
    for n in (1, 3):
        _file(store, n=n)
        asked.append(None)
    assert asked.index(None) == len(asked) // 2 - 1


@pytest.mark.parametrize("table, key, missing", [
    (contract.IMAGES_TABLE, "image_id = 'i-d'", "i-d"),
    (contract.COILS_TABLE, "coil_id = 'D'", "D")])
def test_a_row_that_a_line_lacks_is_named(tmp_path, capsys, table, key, missing):
    store = _write(tmp_path / "store")
    store.db.execute(f"DELETE FROM {table} WHERE {key}")
    store.db.commit()
    store.close()
    with pytest.raises(SystemExit):
        case.main([str(tmp_path), *ASKED, "--alike", "2"])
    assert f"a row of the store names '{missing}', which the store does not hold" in \
        capsys.readouterr().err


def test_the_vectors_are_of_one_model_and_none_is_missing(tmp_path):
    store = _write(tmp_path / "two", models={"d": "another"})
    with pytest.raises(ValueError, match="name 2 embedding models"):
        _file(store)
    key = ("segmentation_id",)
    store.update(OBT_TABLE, [{"segmentation_id": "d", "cnn_model_uri": MODEL}], key)
    with pytest.raises(LookupError, match="^1 segmentations have no backbone embedding"):
        _file(store)                                               # the other model's is there
    store.update(OBT_TABLE, [{"segmentation_id": "d", "cnn_model_uri": None}], key)
    with pytest.raises(ValueError, match="and 1 name none"):
        _file(store)
    store.close()


@pytest.mark.parametrize("length", [0.0, np.nan, np.inf])
def test_a_vector_without_a_direction_is_refused(tmp_path, length):
    store = _write(tmp_path / "flat", {**DEFECTS, "e1": ("E", 10.0, 45, length)})
    with pytest.raises(ValueError, match="has no direction"):
        _file(store)
    store.close()


# -- the text --------------------------------------------------------------------------------------

HEAD = ("| look-alike | coil, piece | customer | sold as | area (m²) | passed (UTC) | place (m) | "
        "how common such a likeness is (cosine) | likeliest class | defect | image |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
PART = """### Where a defect looks like this one

The defect compared is `q`, the nearest of the 2 recorded at the place. It passed at 2026-01-01 \
{q} UTC, and its likeliest class is scratches (0.90). The complaint may be about another of the 2: \
`--defect ID` compares it. Each line is a sold piece of the run that holds a recorded defect, with \
the one most like it by the cosine of their vectors (`backbone`), the most alike first. A line is \
a lead, for a person who looks at the two images: it does not say that the defect is the same, nor \
its cause. The class that the file gives beside it is read from the same vector, and confirms \
nothing. How often such a list finds a mark that comes back is not known. A piece that is not \
listed is not cleared.
{source}
How common a likeness is reads `c of M (cosine)`, `common` of `common_of` in the JSON. M: the \
defects of the other coils whose likeliest class is the one of the defect compared. c: those of \
them that have a defect at least this alike on a coil other than their own. A few, say 5% of M or \
less: such a likeness is rare for the class, yet about one complaint in twenty has such a first \
line by chance. Half: it is the usual one. Nearly all: most defects of the class have one more \
alike than this. Where M is small c says little, and `0 of 0` says nothing. It is neither the \
number of defects that look like the one compared, nor a chance that two are the same. A line that \
stands out from those after it says more, but a mark left on many coils does not stand out, and it \
raises c by up to as many defects.

On this coil, the other sold pieces that hold a recorded defect:

{head}
| 1 | Q, 4 | customer-Q | B | 20.0 | 2026-01-01 {o2} | 110.00, 0.50 | 4 of 5 (0.985) | scratches \
(0.90) | o2 | i-o2 |
| 2 | Q, 2 | customer-Q | B | 30.0 | 2026-01-01 {o} | 80.00, 0.50 | 4 of 5 (0.940) | scratches \
(0.90) | o | i-o |

On the other coils, the 2 most alike:

{head}
| 3 | B, 0 | customer-B | C | 30.0 | 2026-01-01 {b1} | 10.00, 0.50 | 3 of 5 (0.998) | scratches \
(0.90) | b1 | i-b1 |
| 4 | D, 0 | customer-D | B | 50.0 | 2026-01-01 {d} | 10.00, 0.50 | 4 of 5 (0.866) | scratches \
(0.90) | d | i-d |

- The next piece would be E, 0, at 5 of 5 (0.000). The list stops at the number asked for, not \
where the likeness ends.
- Pieces of this coil cut out as scrap that hold a recorded defect, not listed: 1. The nearest is \
Q, 3, at 4 of 5 (0.906).
- Pieces of the other coils cut out as scrap at least as alike as the last line, not listed: 2. \
The nearest is B, 1, at 1 of 5 (0.999).
- Coils with a recorded defect that this run did not plan, not compared: 2.
- The heat, the rolls and what was delivered are not in the store: this list knows only what the \
recorded defects look like.
- The other coils may be other customers': the list is for the quality team, and is to be taken \
out of what is sent to the customer.
- The store holds the digest of each image, not the image: `--sheet FILE --images FOLDER` puts \
them side by side, under the numbers of these lines.

"""
CROPS = ("The simulator puts on one coil, close together, the crops of a photograph that have at "
         "least 100 x 100 pixels in common: a line of this coil next to the place may be one of "
         "them. Crops that share less, and those of another photograph of the place, can lie on "
         "two coils: a line of another coil may show the same place. "
         "steeldefect_perception/manifest/neu_det.csv gives the place that each image of NEU-DET "
         "shows.\n")
SYNTHETIC = ("The vectors are synthetic, drawn from the class of each image and from its group "
             "of near-duplicates, and not computed from it: these lines show how the file reads, "
             "and nothing of how well a likeness is found.\n")
#: What "How to check this file" says more when a list was asked for.
COMPUTED = """
Of the list of look-alikes, a line quotes the rows of its coil, of its defect and, in the JSON, of \
its image, and those of the plan that the run made of its coil. Its cosine is computed from the \
vectors that the store holds of the recorded defects, and its count from the cosines and from the \
class probabilities of `cutting_plan_defects`.
"""


def _part_as_written(source=""):
    return PART.format(source=source, head=HEAD, **{
        name: _minutes(name).strftime("%H:%M") for name in ("q", "o", "o2", "b1", "d")})


def _part(text):
    return text[text.index("### Where"):text.index("## D4")]


@pytest.mark.parametrize("source, says", [
    ("made-up", ""), ("neu-det-v1+sim-coil-v1", CROPS), ("ci-fixture", SYNTHETIC)])
def test_the_part_word_for_word(tmp_path, source, says):
    store = _write(tmp_path / "store", source=source)
    text = case.render(_file(store))
    store.close()
    assert _part(text) == _part_as_written(says) and text.endswith(COMPUTED)


def test_the_sources_of_the_lines_are_named_with_the_others(tmp_path):
    """The complaint's coil and those of the lines may come from two sources."""
    store = _write(tmp_path / "store", sources={"B": "neu-det-v1+sim-coil-v1"})
    without = case_facts.case_file(store, case_facts.Complaint("r", "Q", 45.0, 0.5))
    found = _file(store)
    store.close()
    assert without["sources"] == ["made-up"]
    assert found["sources"] == ["made-up", "neu-det-v1+sim-coil-v1"] and CROPS in case.render(found)


def test_what_is_said_of_a_likeness_is_in_the_json_when_the_list_is_asked_for(tmp_path):
    store = _write(tmp_path / "store", source="ci-fixture")
    asked, without = (json.loads(case.as_json(case_facts.case_file(
        store, case_facts.Complaint("r", "Q", 45.0, 0.5), n)))["notes"] for n in (2, None))
    store.close()
    assert asked == {**without, **case_facts.NOTES_OF_A_LIKENESS, "likeness": SYNTHETIC.strip()}
    assert all(note in " ".join(PART.format(q="", source="", head="", o="", o2="", b1="", d="")
                                .split() + COMPUTED.split())
               for name, note in case_facts.NOTES_OF_A_LIKENESS.items() if name != "twice")
    assert not set(without) & {*case_facts.NOTES_OF_A_LIKENESS, "likeness"}


def test_the_text_says_nothing_of_what_is_not_there(tmp_path):
    defects = {"q": DEFECTS["q"], "b": DEFECTS["b1"], "d": DEFECTS["d"]}
    store = _write(tmp_path / "store", defects, {"r": {c: CUTS[c] for c in "QBD"}})
    text = case.render(_file(store, n=1))
    store.close()
    store = _write(tmp_path / "alone", {"q": DEFECTS["q"]}, {"r": {"Q": CUTS["Q"]}})
    alone = case.render(_file(store))
    store.close()
    store = _write(tmp_path / "scrap", {i: DEFECTS[i] for i in ("q", "b3")},
                   {"r": {c: CUTS[c] for c in "QB"}})
    scrap = case.render(_file(store))
    store.close()
    assert "On this coil, the other sold pieces that hold a recorded defect: none." in text
    assert "On the other coils, the 1 most alike:" in text
    for of in (alone, scrap):
        assert "On the other coils: none.\n" in of and "--sheet" not in of
        assert "The next piece" not in of and "No other sold piece" not in of
    assert "How common" not in alone and "scrap" not in _part(alone)
    assert "How common a likeness is" in scrap
    assert "The nearest is B, 1, at 1 of 1 (0.999)." in scrap
    assert "other customers'" in scrap and "other customers'" not in alone


def test_each_line_says_the_class_of_its_own_defect(tmp_path):
    store = _write(tmp_path / "store", other={"d"})
    lines = [line.strip("| ").split(" | ")[-3:]
             for line in case.render(_file(store)).splitlines() if line.startswith("| ")]
    store.close()
    assert ["scratches (0.90)", "b1", "i-b1"] in lines and ["crazing (0.80)", "d", "i-d"] in lines


def test_the_simulator_puts_no_group_on_two_coils():
    """The crops that the simulator's search linked are on one coil, in its three layouts."""
    frames = manifest.read()
    images, layouts = frames["images"], frames["layouts"]
    unit = layouts["image_id"].map(dict(zip(images["image_id"], images["group"])))
    coils = layouts.assign(unit=unit).groupby(["layout_alpha", "unit"])["coil_id"].nunique()
    assert len(coils) == 3 * images["group"].nunique() and (coils == 1).all()


# -- the command -----------------------------------------------------------------------------------

ASKED = ("--run", "r", "--coil", "Q", "--x", "45", "--y", "0.5")


def test_the_option_adds_one_part_and_changes_nothing_else(store, tmp_path, capsys):
    def digests():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (tmp_path / "store").rglob("*") if p.is_file()}

    def printed(*more):
        assert case.main([str(tmp_path), *ASKED, *more]) == 0
        return capsys.readouterr().out

    before = digests()
    without, asked = printed(), printed("--alike", "2")
    assert "### Where" not in without and printed("--alike", "2") == asked
    assert asked == without.replace("## D4,", _part_as_written() + "## D4,") + COMPUTED
    line = json.loads(printed("--alike", "2", "--json"))["D3"]["look_alikes"]["of_other_coils"][0]
    assert line["piece"]["key"] == {"plan_id": "r-B", "piece_idx": 0}
    assert line["image"]["values"]["image_uri"] == "sha256:b1" and line["cosine"] == _cos(4)
    assert digests() == before


@pytest.mark.parametrize("more, says", [
    (("--defect", "o"), "--defect and --sheet go with --alike"),
    (("--sheet", "s.png", "--images", "i"), "--defect and --sheet go with --alike"),
    (("--alike", "2", "--sheet", "s.png"), "--sheet and --images go together"),
    (("--alike", "2", "--images", "i"), "--sheet and --images go together"),
    (("--alike", "0"), "a list has one line or more, not 0"),
    (("--alike", "2", "--defect", "b1"), "the plan of the coil holds no defect 'b1'")])
def test_the_command_refuses_what_it_cannot_do(store, tmp_path, capsys, more, says):
    with pytest.raises(SystemExit):
        case.main([str(tmp_path), *ASKED, *more])
    assert capsys.readouterr().err.strip().endswith(f"error: {says}")


def test_the_command_says_that_the_store_lacks_a_vector(tmp_path, capsys):
    store = _write(tmp_path / "store", models={"d": "another"})
    store.update(OBT_TABLE, [{"segmentation_id": "d", "cnn_model_uri": MODEL}],
                 ("segmentation_id",))
    store.close()
    with pytest.raises(SystemExit):
        case.main([str(tmp_path), *ASKED, "--alike", "2"])
    assert "error: 1 segmentations have no backbone embedding, e.g. ['d']" in \
        capsys.readouterr().err


# -- the sheet -------------------------------------------------------------------------------------

COLOURS = {"q": (200, 0, 0), "a": (90, 90, 0), "o": (0, 200, 0), "o2": (0, 90, 90),
           "b1": (0, 0, 200), "b2": (90, 0, 90)}
SIDE, GAP, LINE = alike_sheet.SIDE, alike_sheet.GAP, alike_sheet.LINE


def _digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def drawn(tmp_path):
    """The images of six defects, one colour each, in a folder and one below it, and their store.
    The names of the files say a class, as NEU-DET's do."""
    digests = {}
    (tmp_path / "images" / "a folder.png").mkdir(parents=True)
    (tmp_path / "images" / "notes.txt").write_text("no image", encoding="utf-8")
    for k, (name, colour) in enumerate(COLOURS.items()):
        path = tmp_path / "images" / ("more" if k % 2 else ".") / \
            f"scratches_{k}{('.png', '.jpg', '.JPG')[k % 3]}"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (300, 300), colour).save(path)
        digests[name] = _digest(path)
    store = _write(tmp_path / "store", digests=digests)
    yield store
    store.close()


def _corner(k, across=6):
    """Where the image of a cell starts."""
    return (GAP + k % across * (SIDE + GAP),
            GAP + k // across * (SIDE + alike_sheet.CAPTION + GAP))


def _pixel(image, k, right=0.5, down=0.5, across=6):
    x, y = _corner(k, across)
    return image.getpixel((x + int(right * (SIDE - 1)), y + int(down * (SIDE - 1))))


def _near(colour):
    return tuple(pytest.approx(c, abs=3) for c in colour)              # a JPEG is not exact


def _written(text):
    """The pixels of a line of text."""
    wide = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text)) + 2
    out = Image.new("L", (wide, LINE), 255)
    ImageDraw.Draw(out).text((0, 0), text, fill=0)
    return np.asarray(out)


def _reads(image, x, y, text):
    """Whether this line of text starts there."""
    its = _written(text)
    return (np.asarray(image.convert("L"))[y:y + LINE, x:x + its.shape[1]] == its).all()


def test_the_sheet_shows_the_image_of_each_line_and_says_which_it_lacks(drawn, tmp_path):
    found = _file(drawn)
    for across in (2, 6):
        image, missing = alike_sheet.sheet(found, tmp_path / "images", across)
        for k, name in enumerate(("q", "o2", "o", "b1")):
            assert _pixel(image, k, across=across) == _near(COLOURS[name]), name
        assert missing == ["sha256:d"] and _pixel(image, 4, across=across) == (255, 255, 255)
        x, y = _corner(4, across)
        assert image.getpixel((x, y)) == (0, 0, 0)
        assert _reads(image, x + 8, y + 8, "not in the folder,")
        assert _reads(image, x + 8, y + 8 + LINE, "or not readable")
        assert image.size[0] == across * (SIDE + GAP) + GAP
    assert image.size == alike_sheet.sheet(found, tmp_path / "images")[0].size    # 6 by default
    assert [cell.caption for cell in alike_sheet.cells(found)] == [
        ("the defect compared", "Q, piece 1", "q"),
        ("look-alike 1, 4 of 5 (0.985)", "Q, piece 4", "o2"),
        ("look-alike 2, 4 of 5 (0.940)", "Q, piece 2", "o"),
        ("look-alike 3, 3 of 5 (0.998)", "B, piece 0", "b1"),
        ("look-alike 4, 4 of 5 (0.866)", "D, piece 0", "d")]


def test_each_caption_is_under_its_image_and_the_warnings_are_under_all(drawn, tmp_path):
    found = _file(drawn)
    image, _ = alike_sheet.sheet(found, tmp_path / "images", across=2)
    for k, cell in enumerate(alike_sheet.cells(found)):
        x, y = _corner(k, 2)
        assert all(_reads(image, x, y + SIDE + alike_sheet.BELOW + i * LINE, line)
                   for i, line in enumerate(cell.caption))
    draw, y = ImageDraw.Draw(image), _corner(5, 2)[1] + SIDE + alike_sheet.CAPTION + GAP
    numbers = ("The numbers of the pieces are those of the plans of the run `r`. The other pieces "
               "of the complaint's coil come first, then those of the other coils: the numbers do "
               "not rank them all.")
    for text in (numbers, *(found["notes"][n] for n in ("sources", "lead", "common", "customers"))):
        words = text.split()
        while words:
            n = next(n for n in range(len(words), 0, -1)
                     if draw.textlength(" ".join(words[:n])) <= 2 * SIDE + GAP)
            assert _reads(image, GAP, y, " ".join(words[:n])), words[:n]
            words, y = words[n:], y + LINE
        y += LINE
    assert y == image.size[1]


def test_the_sheet_of_simulated_coils_says_so(tmp_path):
    store = _write(tmp_path / "store", source="neu-det-v1+sim-coil-v1")
    found = _file(store)
    store.close()
    plain = {**found, "notes": {**found["notes"], "likeness": ""}}
    heights = [alike_sheet.sheet(of, tmp_path)[0].size[1] for of in (plain, found)]
    assert "The simulator puts" in found["notes"]["likeness"]
    assert heights[1] == heights[0] + 3 * LINE              # two lines and a blank one
    assert "are simulated" in found["notes"]["sources"]


def test_a_caption_wider_than_its_image_loses_its_middle():
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    coil = "COIL-2026-10-0004711-A-of-the-second-line, piece 12"
    cut = alike_sheet._fitted(draw, coil, SIDE)
    head, tail = cut.split("..")
    assert coil.startswith(head) and coil.endswith(tail) and abs(len(head) - len(tail)) <= 1
    assert draw.textlength(cut) <= SIDE < draw.textlength(coil[:len(head) + 1] + ".." + tail)
    assert alike_sheet._fitted(draw, "sim-pool-0007, piece 12", SIDE) == "sim-pool-0007, piece 12"


def test_a_long_name_does_not_run_over_the_next_caption(tmp_path):
    coil = "COIL-2026-10-0004711-A-of-the-second-line"
    store = _write(tmp_path / "store", {"q": (coil, 45.0, 0, 1), "b1": DEFECTS["b1"]},
                   {"r": {coil: CUTS["Q"], "B": CUTS["B"]}})
    found = case_facts.case_file(store, case_facts.Complaint("r", coil, 45.0, 0.5), 1)
    store.close()
    image, _ = alike_sheet.sheet(found, tmp_path)
    x, y = _corner(0)
    beside = image.crop((x + SIDE, y + SIDE, x + SIDE + GAP, y + SIDE + alike_sheet.CAPTION))
    assert beside.getextrema() == ((255, 255),) * 3


@pytest.mark.parametrize("mode, dark, light", [
    ("L", 40, 200), ("I;16", 300, 4000), ("I", 70_000, 90_000), ("F", 0.1, 0.4)])
def test_an_image_keeps_its_shape_and_a_deep_one_is_spread_over_its_range(
        tmp_path, mode, dark, light):
    """400 x 200, the left half dark: it fills the width of a cell, and half its height."""
    path = tmp_path / f"deep{'.png' if mode in ('L', 'I;16') else '.tif'}"
    halves = np.full((200, 400), light, {"L": np.uint8, "I;16": np.uint16, "I": np.int32,
                                         "F": np.float32}[mode])
    halves[:, :200] = dark
    Image.fromarray(halves).save(path)
    with Image.open(path) as image:
        assert image.mode == mode
    image = alike_sheet._drawn(path)
    seen = (dark, light) if mode == "L" else (0, 255)
    assert image.size == (SIDE, SIDE // 2) and image.mode == "RGB"
    assert [image.getpixel((x, 50))[0] for x in (10, 190)] == list(seen)
    Image.fromarray(np.full((9, 9), light, halves.dtype)).save(path)    # of one tone
    assert len(np.unique(np.asarray(alike_sheet._drawn(path)))) == 1


def test_a_deep_image_of_the_other_byte_order_is_spread_too(tmp_path):
    halves = np.full((9, 9), 4000, ">u2")
    halves[:, :4] = 300
    Image.frombytes("I;16B", (9, 9), halves.tobytes()).save(tmp_path / "x.tif")
    assert set(np.unique(alike_sheet._drawn(tmp_path / "x.tif"))) == {0, 255}


def test_the_command_draws_the_sheet_and_names_what_it_did_not_find(drawn, tmp_path, capsys):
    out = tmp_path / "sheet.png"
    asked = [str(tmp_path), *ASKED, "--alike", "2", "--sheet", str(out), "--images",
             str(tmp_path / "images")]
    assert case.main(asked) == 0
    printed = capsys.readouterr()
    assert printed.err.strip().endswith(
        "does not hold 1 of the images, or not as files that can be read "
        "(.bmp, .jpeg, .jpg, .png, .tif, .tiff): sha256:d")
    assert "scratches_" not in printed.err and printed.out == case.render(_file(drawn))
    with Image.open(out) as image:
        assert _pixel(image, 3) == _near(COLOURS["b1"])


def test_a_file_that_cannot_be_read_costs_neither_the_sheet_nor_the_case_file(
        drawn, tmp_path, capsys, monkeypatch):
    """One held by another program, one cut short before its digest was taken, one too large to be
    opened, and an image without an address."""
    images = {name: next((tmp_path / "images").rglob(f"scratches_{k}.*"))
              for k, name in enumerate(COLOURS)}
    whole, read, opened = images["b1"].read_bytes(), Path.read_bytes, Image.open
    images["b1"].write_bytes(whole[:len(whole) // 2])

    def read_bytes(path):
        if path == images["o"]:
            raise PermissionError(f"{path} is used by another program")
        return read(path)

    def open_image(path):
        if path == images["o2"]:
            raise Image.DecompressionBombError("too many pixels")
        return opened(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Image, "open", open_image)
    drawn.update(contract.IMAGES_TABLE, [
        {"image_id": "i-b1", "image_uri": _digest(images["b1"])},
        {"image_id": "i-d", "image_uri": None}], ("image_id",))
    out = tmp_path / "sheet.png"
    assert case.main([str(tmp_path), *ASKED, "--alike", "2", "--sheet", str(out), "--images",
                      str(tmp_path / "images")]) == 0
    printed = capsys.readouterr()
    assert printed.out.startswith("# Case file") and "scratches_" not in printed.err
    assert "does not hold 4 of the images" in printed.err
    assert printed.err.strip().endswith("one without an address")
    with opened(out) as image:
        assert _pixel(image, 0) == _near(COLOURS["q"])
        assert all(_pixel(image, k) == (255, 255, 255) for k in (1, 2, 3, 4))


@pytest.mark.parametrize("name, says", [("sheet.none", "unknown file extension"),
                                        ("sheet.psd", "'PSD'"), ("no folder/sheet.png", "No such")])
def test_a_sheet_that_cannot_be_written_is_told_after_the_case_file(
        drawn, tmp_path, capsys, name, says):
    with pytest.raises(SystemExit):
        case.main([str(tmp_path), *ASKED, "--alike", "2", "--sheet", str(tmp_path / name),
                   "--images", str(tmp_path / "images")])
    printed = capsys.readouterr()
    assert printed.out == case.render(_file(drawn))
    assert f"{Path(name).name} cannot be written: " in printed.err and says in printed.err


@pytest.mark.parametrize("more", [(), ("--json",), ("--output", "case.md")])
def test_the_sheet_is_drawn_whatever_the_file_is_written_as(
        drawn, tmp_path, monkeypatch, capsys, more):
    """One line, so that no image is missing: nothing is said of the images then."""
    monkeypatch.chdir(tmp_path)
    assert case.main([str(tmp_path), *ASKED, "--alike", "1", "--sheet", "sheet.png", "--images",
                      "images", *more]) == 0
    assert (tmp_path / "sheet.png").is_file() and capsys.readouterr().err == ""


def test_a_file_held_by_another_program_does_not_end_the_search(drawn, tmp_path, monkeypatch):
    held, read = tmp_path / "images" / "0.png", Path.read_bytes
    held.write_bytes(b"")

    def read_bytes(path):
        if path == held:
            raise PermissionError("used by another program")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert alike_sheet.sheet(_file(drawn), tmp_path / "images")[1] == ["sha256:d"]


def test_with_nothing_to_compare_no_sheet_is_drawn(drawn, tmp_path, capsys):
    out = tmp_path / "sheet.png"
    asked = [str(tmp_path), "--run", "r", "--coil", "Q", "--x", "50", "--y", "0.5", "--alike", "2",
             "--sheet", str(out), "--images", str(tmp_path / "images")]
    assert case.main(asked) == 0
    printed = capsys.readouterr()
    assert "there is nothing to compare" in printed.out and not out.exists()
    assert printed.err.strip() == \
        f"there is nothing to compare: no sheet is drawn, and {out} is not written"


# -- more ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("x, y, within", [
    (39.5, 0.5, True), (39.1, 0.5, True), (38.9, 0.5, False), (39.1, 0.0, False)])
def test_a_line_next_to_the_defect_compared_may_be_the_same_mark(tmp_path, x, y, within):
    """Across the cut at 40 m: one mark recorded twice is a line, and no second mark."""
    defects = {"q": ("Q", 40.0 + 1e-9, 0, 1), "n": ("Q", x, 3, 1), "o": ("Q", 80.0, 20, 1),
               "b": DEFECTS["b1"]}
    store = _write(tmp_path / "store", defects, {"r": {c: CUTS[c] for c in "QB"}})
    store.db.execute(f"UPDATE {OBT_TABLE} SET pos_y_m = {y} WHERE segmentation_id = 'n'")
    text = case.render(_file(store, x=40.0, defect_id="q"))
    store.close()
    says = ("- Within 1 m of the defect compared: look-alike 1. It may be the same mark recorded "
            "twice, and no second one.")
    assert (says in text) == within and ("same mark" in text) == within


def test_the_defects_that_the_obt_does_not_hold_are_counted(store):
    store.db.execute(f"DELETE FROM {OBT_TABLE} WHERE coil_id = 'B'")
    found = _file(store, n=9)
    listed, text = found["D3"]["look_alikes"], case.render(found)
    assert [line[0] for line in _said(listed["of_other_coils"])] == ["d", "e1"]
    assert (listed["lost"], listed["in_no_piece"]) == (3, 0)
    assert "- Defects that the plans of the run hold and `obt_segmentations` does not, not " \
           "compared: 3." in text and "No other sold piece" not in text
    assert without_rows(listed) == by_hand(store, "r", "q", 9)


def test_alone_at_the_place_no_other_is_named(tmp_path):
    store = _write(tmp_path / "store", {"q": DEFECTS["q"], "b": DEFECTS["b1"]},
                   {"r": {c: CUTS[c] for c in "QB"}})
    text = case.render(_file(store))
    store.close()
    assert "the nearest of the 1 recorded at the place" in text
    assert "may be about another" not in text


def test_the_number_of_defects_at_the_place_follows_the_tolerance(store):
    near = case_facts.case_file(store, case_facts.Complaint("r", "Q", 45.0, 0.5, 0.1), 2)
    assert "the nearest of the 1 recorded at the place" in case.render(near)


def test_nothing_is_said_of_the_images_when_none_is_missing(drawn, tmp_path, capsys):
    assert case.main([str(tmp_path), *ASKED, "--alike", "1", "--sheet", str(tmp_path / "s.png"),
                      "--images", str(tmp_path / "images")]) == 0
    assert capsys.readouterr().err == ""
