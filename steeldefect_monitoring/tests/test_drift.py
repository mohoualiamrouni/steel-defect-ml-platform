"""The permutation MMD test: its statistic, its p-value, its level and its power."""
import numpy as np
import pytest

from steeldefect_monitoring import drift


def _direct(reference, current):
    """Unbiased MMD^2 computed term by term, with the pooled median bandwidth."""
    d2 = drift.squared_distances(np.vstack([reference, current]))
    gamma = drift.median_gamma(d2)
    k = np.exp(-gamma * d2)
    m, n = len(reference), len(current)
    kxx = (k[:m, :m].sum() - m) / (m * (m - 1))
    kyy = (k[m:, m:].sum() - n) / (n * (n - 1))
    return kxx + kyy - 2 * k[:m, m:].mean(), gamma


def test_the_statistic_is_the_unbiased_mmd():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 8)), rng.normal(0.3, 1, size=(25, 8))
    result = drift.mmd_test(x, y, 50, np.random.default_rng(1))
    statistic, gamma = _direct(x, y)
    assert result.statistic == pytest.approx(statistic, abs=1e-12)
    assert result.gamma == pytest.approx(gamma)
    assert (result.n_reference, result.n_current, result.permutations) == (40, 25, 50)


def test_the_bandwidth_does_not_depend_on_which_cohort_is_which():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(30, 5)), rng.normal(size=(20, 5))
    assert drift.mmd_test(x, y, 10, np.random.default_rng(0)).gamma == pytest.approx(
        drift.mmd_test(y, x, 10, np.random.default_rng(0)).gamma)


def test_the_p_value_is_one_plus_exceedances_over_b_plus_one(monkeypatch):
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(20, 4)), rng.normal(size=(15, 4))
    result = drift.mmd_test(x, y, 99, np.random.default_rng(7))
    assert result.p_value * 100 == pytest.approx(round(result.p_value * 100))
    assert 1 / 100 <= result.p_value <= 1
    monkeypatch.setattr(drift, "CHUNK", 7)               # chunking changes nothing
    assert drift.mmd_test(x, y, 99, np.random.default_rng(7)).p_value == result.p_value


def test_the_level_holds_on_exchangeable_cohorts():
    rng = np.random.default_rng(4)
    p = [drift.mmd_test(rng.normal(size=(60, 16)), rng.normal(size=(30, 16)), 199, rng).p_value
         for _ in range(400)]
    rate = np.mean(np.asarray(p) <= 0.05)
    assert rate <= 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 400)
    assert np.mean(np.asarray(p) <= 0.5) == pytest.approx(0.5, abs=0.08)  # p is uniform-ish


def test_a_shift_is_detected():
    rng = np.random.default_rng(5)
    result = drift.mmd_test(rng.normal(size=(100, 16)), rng.normal(0.5, 1, size=(50, 16)), 199,
                            rng)
    assert result.p_value == pytest.approx(1 / 200) and result.drift(0.05)
    assert not result.drift(0.001)


def test_refusals():
    rng = np.random.default_rng(6)
    with pytest.raises(ValueError):
        drift.mmd_test(rng.normal(size=(1, 3)), rng.normal(size=(5, 3)))
    with pytest.raises(ValueError):
        drift.mmd_test(rng.normal(size=(5, 3)), rng.normal(size=(5, 4)))
    with pytest.raises(ValueError):
        drift.mmd_test(rng.normal(size=(5, 3)), rng.normal(size=(5, 3)), permutations=0)
    with pytest.raises(ValueError, match="distinct"):
        drift.mmd_test(np.ones((4, 3)), np.ones((4, 3)))


def test_grouped_permutations_move_whole_groups():
    """Five groups, three to the reference: ten splits. The Monte Carlo p-value is close to the
    exact one, the share of the ten splits whose statistic reaches the observed one."""
    import itertools

    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(12, 4)), rng.normal(0.4, 1, size=(8, 4))
    ref_groups, cur_groups = np.repeat([0, 1, 2], 4), np.repeat([3, 4], 4)
    grouped = drift.mmd_test(x, y, 4000, np.random.default_rng(0), ref_groups, cur_groups)
    plain = drift.mmd_test(x, y, 200, np.random.default_rng(0))
    assert grouped.grouped and not plain.grouped
    assert grouped.statistic == pytest.approx(plain.statistic)
    pooled, groups = np.vstack([x, y]), np.r_[ref_groups, cur_groups]
    splits = [_direct(pooled[np.isin(groups, chosen)], pooled[~np.isin(groups, chosen)])[0]
              for chosen in itertools.combinations(range(5), 3)]
    exact = np.mean(np.asarray(splits) >= grouped.statistic - 1e-12)
    assert grouped.p_value == pytest.approx(exact, abs=0.03)


def test_group_refusals():
    rng = np.random.default_rng(8)
    x, y = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
    with pytest.raises(ValueError, match="both cohorts"):
        drift.mmd_test(x, y, 10, rng, [0, 0, 1, 1, 2, 2], [2, 2, 3, 3, 4, 4])
    with pytest.raises(ValueError, match="neither"):
        drift.mmd_test(x, y, 10, rng, [0, 0, 1, 1, 2, 2], None)
    with pytest.raises(ValueError, match="one group per row"):
        drift.mmd_test(x, y, 10, rng, [0, 1], [2, 3, 4, 5, 6, 7])
    with pytest.raises(ValueError, match="two groups"):
        drift.mmd_test(x, y, 10, rng, [0] * 6, [1, 1, 2, 2, 3, 3])


def test_the_monitor_returns_a_drift_checks_row_and_permutes_coils_by_default():
    from steeldefect_platform.contract import DRIFT_TABLE
    from steeldefect_platform.obt_schema import table_columns

    rng = np.random.default_rng(9)
    reference, ref_coils = rng.normal(size=(40, 6)), np.repeat(np.arange(8), 5)
    monitor = drift.DriftMonitor(reference, "ci-backbone", "cycle-0", permutations=99,
                                 reference_groups=ref_coils)
    current, cur_coils = rng.normal(0.8, 1, size=(30, 6)), np.repeat(np.arange(8, 14), 5)
    row = monitor.check(current, "cycle-1", rng, current_groups=cur_coils, run_id="r1",
                        source_version="synthetic-cal-v1")
    # The table's first columns are the monitor's row; the drift-check job adds the rest.
    columns = [name for name, _ in table_columns(DRIFT_TABLE)]
    assert columns[:len(row)] == list(row)
    assert columns[len(row):] == ["n_reference_coils", "n_current_coils", "permutations",
                                  "cohorts_sha256", "job_json"]
    assert row["statistic"] == drift.STATISTIC + ";permuted=coils"
    assert row["drift"] is True and row["n_reference"] == 40 and row["n_current"] == 30
    assert row["checked_ts"].tzinfo is not None and row["alpha"] == 0.05
    with pytest.raises(ValueError, match="current rows' coils"):
        monitor.check(current, "cycle-2", rng)
    with pytest.raises(ValueError, match="needs the reference rows' coils"):
        drift.DriftMonitor(reference, "x", "y")
    images = drift.DriftMonitor(reference, "x", "y", permutations=99, permute="images")
    quiet = images.check(rng.normal(size=(30, 6)), "c", rng)
    assert quiet["statistic"].endswith(";permuted=images") and quiet["p_value"] > 0.01
    with pytest.raises(ValueError, match="not used"):
        images.check(current, "c", rng, current_groups=cur_coils)
    with pytest.raises(ValueError):
        drift.DriftMonitor(reference, "x", "y", permute="units")
    with pytest.raises(ValueError):
        drift.DriftMonitor(reference, "x", "y", reference_groups=ref_coils, permute="images")
    with pytest.raises(ValueError):
        drift.DriftMonitor(reference, "x", "y", alpha=0, permute="images")


def test_several_bandwidths_keep_the_level_and_report_each_mmd():
    rng = np.random.default_rng(10)
    p = []
    for _ in range(300):
        result = drift.mmd_test(rng.normal(size=(50, 12)), rng.normal(size=(30, 12)), 199, rng,
                                bandwidths=drift.BANDWIDTHS)
        p.append(result.p_value)
    assert len(result.mmd2) == len(drift.BANDWIDTHS) and result.bandwidths == drift.BANDWIDTHS
    assert np.mean(np.asarray(p) <= 0.05) <= 0.05 + 1.96 * np.sqrt(0.05 * 0.95 / 300)
    with pytest.raises(ValueError, match="several"):
        result.gamma


def test_a_small_bandwidth_sees_a_fine_scale_change_the_median_misses():
    """Points on two well-separated clusters; the current cohort's points are jittered within
    their cluster (standard deviation 0.6 instead of 0.3). The median distance is set by the
    gap between the clusters; the change is at the scale within them (seeded: 0.55 of the streams
    detected with the bandwidths, 0.075 with the median alone)."""
    rng = np.random.default_rng(11)
    centres = np.array([[0.0] * 6, [10.0] + [0.0] * 5])
    def cohort(size, spread):
        return centres[rng.integers(0, 2, size)] + spread * rng.normal(size=(size, 6))
    fine, median_only = [], []
    for _ in range(40):
        ref, cur = cohort(60, 0.3), cohort(40, 0.6)
        fine.append(drift.mmd_test(ref, cur, 199, rng, bandwidths=drift.BANDWIDTHS).p_value)
        median_only.append(drift.mmd_test(ref, cur, 199, rng).p_value)
    assert np.mean(np.asarray(fine) <= 0.05) > np.mean(np.asarray(median_only) <= 0.05) + 0.3


def test_bandwidth_refusals():
    rng = np.random.default_rng(12)
    x, y = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
    for bad in ((), (0.0,), (1.0, 1.0), (-1.0, 2.0)):
        with pytest.raises(ValueError, match="bandwidth"):
            drift.mmd_test(x, y, 10, rng, bandwidths=bad)
