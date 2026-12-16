"""The coil simulator's draws: the severity rule, the coils, the layouts for each alpha, by
near-duplicate group, the scrap bands and the flatness profiles."""
import numpy as np
import pytest

from steeldefect_simulator import coils as sim

CLASSES = sorted(sim.BASE_SEVERITY)


def _subset(n_per_class, seed=0):
    names = [c for c in CLASSES for _ in range(n_per_class)]
    ids = [f"img-{k:04d}" for k in range(len(names))]
    severity = np.random.default_rng(seed).uniform(0.0, 0.6, len(names)).round(6)
    return ids, names, severity


def test_the_severity_rule_is_the_declared_formula():
    got = sim.severity_rule(["crazing", "patches", "scratches"], [0.5, 1.0, 0.0],
                            [0.01, -0.02, 0.0], [0.0, 0.2, 0.0])
    want = [0.60 * (0.5 + 0.4) + 0.01, 0.25 * 1.3 - 0.02 + 0.2, 0.40 * 0.5]
    assert np.allclose(got, want, atol=1e-6)
    assert sim.severity_rule(["crazing"], [1.0], [0.0], [0.3]).tolist() == [1.0]
    assert sim.severity_rule(["patches"], [0.0], [-0.5], [0.0]).tolist() == [0.0]
    permuted = dict(zip(CLASSES, np.roll([sim.BASE_SEVERITY[c] for c in CLASSES], 1)))
    assert sim.severity_rule(["crazing"], [0.0], [0.0], [0.0], base=permuted)[0] == \
        round(permuted["crazing"] * 0.5, 6)


def test_the_severity_draws_have_the_declared_law():
    d = sim.severity_draws(200_000)
    assert abs(d["noise"].std() - sim.SEVERITY_NOISE_SD) < 0.001 and abs(d["noise"].mean()) < 0.001
    hit = d["outlier"] > 0
    assert abs(hit.mean() - sim.OUTLIER_P) < 0.003
    assert d["outlier"][hit].min() >= sim.OUTLIER_SHIFT[0]
    assert d["outlier"][hit].max() <= sim.OUTLIER_SHIFT[1]
    again = sim.severity_draws(200_000)
    assert all(np.array_equal(d[k], again[k]) for k in d)
    assert not np.array_equal(d["noise"], sim.severity_draws(200_000, seed=1)["noise"])


@pytest.mark.parametrize("alpha", sim.ALPHAS)
def test_a_layout_places_every_image_once_on_coils_of_twenty(alpha):
    ids, names, severity = _subset(30)
    out = sim.layout(ids, names, ids, "pool", alpha, severity)
    assert len(out["coils"]) == 9 and all(c["n_images"] == 20 for c in out["coils"])
    assert sorted(i for c in out["coils"] for i in c["image_ids"]) == sorted(ids)
    by_coil = {c["coil_id"]: c for c in out["coils"]}
    for p in out["images"]:
        coil = by_coil[p["coil_id"]]
        assert p["image_id"] in coil["image_ids"]
        assert 0 <= p["pos_x_m"] <= coil["length_m"] and 0 <= p["pos_y_m"] <= coil["width_m"]
        assert sim.COIL_LENGTH_M[0] <= coil["length_m"] <= sim.COIL_LENGTH_M[1]
        assert sim.COIL_WIDTH_M[0] <= coil["width_m"] <= sim.COIL_WIDTH_M[1]
    assert all(abs(sum(c["class_mixture"]) - 1) < 1e-5 for c in out["coils"])
    again = sim.layout(ids, names, ids, "pool", alpha, severity)
    assert again == out
    assert sim.layout(ids, names, ids, "pool", alpha, severity, seed=1) != out
    assert sim.layout(ids, names, ids, "pool", alpha, severity, disposition=1) != out


def test_a_small_alpha_concentrates_the_coils_and_coils_do_not_depend_on_it():
    ids, names, severity = _subset(60)
    class_of = dict(zip(ids, names))
    share = {}
    layouts = {a: sim.layout(ids, names, ids, "test", a, severity) for a in sim.ALPHAS}
    for a, out in layouts.items():
        share[a] = sim.concentration(out["coils"], class_of)["top_class_share"]
    assert share[0.1] > share[1.0] > share[10.0]
    keep = ("coil_id", "length_m", "width_m", "grade", "customer", "flatness_pattern",
            "flatness_profile_seed", "has_scrap_band", "scrap_band_length_m")
    first = [{k: c[k] for k in keep} for c in layouts[0.1]["coils"]]
    assert all([{k: c[k] for k in keep} for c in out["coils"]] == first
               for out in layouts.values())


def test_the_ab_slice_has_one_image_per_coil_whatever_alpha():
    ids, names, severity = _subset(10)
    out = sim.layout(ids, names, ids, "ab_slice", None, severity)
    assert len(out["coils"]) == 60 and all(c["n_images"] == 1 for c in out["coils"])
    assert all(c["alpha"] is None and c["class_mixture"] is None for c in out["coils"])
    assert sorted(p["image_id"] for p in out["images"]) == sorted(ids)
    with pytest.raises(ValueError, match="alpha"):
        sim.layout(ids, names, ids, "pool", None, severity)
    with pytest.raises(ValueError, match="one group"):
        sim.layout(ids, names, ids[:-1], "pool", 1.0, severity)


def test_a_group_sits_on_one_coil_close_together():
    ids, names, severity = _subset(60, seed=4)
    # groups of 1 to 7 images of one class, as overlapping crops of one region
    groups, k = [], 0
    for c in CLASSES:
        sizes = [7, 5, 3, 2, 1] * 6
        idx = [i for i, name in enumerate(names) if name == c]
        start = 0
        for s in sizes:
            groups += [f"g{k}"] * min(s, len(idx) - start)
            start += s
            k += 1
            if start >= len(idx):
                break
    assert len(groups) == len(ids)
    for subset, alpha in (("pool", 0.1), ("test", 10.0), ("ab_slice", None)):
        out = sim.layout(ids, names, groups, subset, alpha, severity)
        where = {p["image_id"]: p for p in out["images"]}
        by_group = {}
        for i, g in zip(ids, groups):
            by_group.setdefault(g, []).append(where[i])
        for members in by_group.values():
            assert len({m["coil_id"] for m in members}) == 1
            xs, ys = [m["pos_x_m"] for m in members], [m["pos_y_m"] for m in members]
            assert max(xs) - min(xs) <= 2 * sim.GROUP_SPREAD_M + 1e-9
            assert max(ys) - min(ys) <= 2 * sim.GROUP_SPREAD_M + 1e-9
        sizes = [c["n_images"] for c in out["coils"]]
        if subset == "ab_slice":
            assert len(out["coils"]) == len(by_group)
        else:
            assert all(s >= sim.IMAGES_PER_COIL for s in sizes[:-1])
            assert sum(sizes) == len(ids)


def test_a_scrap_band_raises_the_severities_it_covers_and_no_other():
    ids, names, severity = _subset(60, seed=3)
    out = sim.layout(ids, names, ids, "test", 1.0, severity)
    rule = dict(zip(ids, severity))
    by_coil = {c["coil_id"]: c for c in out["coils"]}
    banded = [c for c in out["coils"] if c["has_scrap_band"]]
    assert banded, "no coil drew a band: pick another seed for this test"
    for p in out["images"]:
        coil = by_coil[p["coil_id"]]
        inside = (coil["scrap_band_start_m"] is not None
                  and coil["scrap_band_start_m"] <= p["pos_x_m"] <= coil["scrap_band_end_m"])
        assert p["in_scrap_band"] == inside
        if inside:
            assert p["severity_true"] >= max(rule[p["image_id"]], sim.SCRAP_BAND_SEVERITY[0])
        else:
            assert p["severity_true"] == rule[p["image_id"]]
    for c in banded:
        assert c["scrap_band_end_m"] - c["scrap_band_start_m"] <= c["scrap_band_length_m"] + 1e-9
        assert any(p["in_scrap_band"] for p in out["images"] if p["coil_id"] == c["coil_id"])
    assert all(c["scrap_band_start_m"] is None for c in out["coils"] if not c["has_scrap_band"])


def test_flatness_profiles_come_back_the_same_from_their_seed():
    coil = sim.coil_draws("pool", 3)[1]
    a = sim.flatness_profile(coil["flatness_pattern"], coil["flatness_profile_seed"])
    b = sim.flatness_profile(coil["flatness_pattern"], coil["flatness_profile_seed"])
    assert a.shape == sim.FLATNESS_POINTS and np.array_equal(a, b)
    other = sim.flatness_profile(coil["flatness_pattern"], coil["flatness_profile_seed"] + 1)
    assert not np.array_equal(a, other)
    patterns = {c["flatness_pattern"] for c in sim.coil_draws("pool", 400)}
    assert len(patterns) == 14


def test_run_ids_and_coil_ids_say_what_they_are():
    assert sim.run_id(0.1) == "sim-coil-v1-alpha0.1-seed2026-d0"
    assert sim.coil_ids("ab_slice", 2) == ["sim-ab-0000", "sim-ab-0001"]
