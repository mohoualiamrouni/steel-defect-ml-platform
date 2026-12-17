"""Target and decoy thresholds: the false discovery rate read off the decoys, the smallest
threshold under the level, and links made by targets only."""
import numpy as np

from steeldefect_simulator import linking

GRID = (0.90, 0.95, 0.97, 0.98, 0.99)


def _peaks(values, n=1000):
    """``n`` same-class peaks: the given ones, the rest far below every threshold."""
    out = np.full(n, 0.3)
    out[:len(values)] = values
    return out


def test_the_rate_is_the_mean_decoy_count_times_the_family_over_its_links():
    same = {"identity": _peaks([0.995] * 40 + [0.975] * 10 + [0.955] * 50),
            "rot90": _peaks([0.999] * 5), "rot180": _peaks([]), "rot270": _peaks([0.96]),
            "flip_rows": _peaks([0.96] * 8 + [0.975]),
            "flip_columns": _peaks([0.96] * 4 + [0.92] * 40),     # chance just above 0.90
            "transpose": _peaks([0.955] * 4), "antitranspose": _peaks([])}
    table = linking.fdr_table(same, ("identity",), grid=GRID)
    by_t = {row["threshold"]: row for row in table}
    assert by_t[0.95]["links"] == 100
    assert by_t[0.95]["decoys"] == {"flip_rows": 9, "flip_columns": 4, "transpose": 4,
                                    "antitranspose": 0}
    assert by_t[0.95]["fdr"] == round(17 / 4 / 100, 4)
    assert by_t[0.90]["fdr"] == round(57 / 4 / 100, 4)
    assert by_t[0.97]["links"] == 50 and by_t[0.97]["fdr"] == round(0.25 / 50, 4)
    assert by_t[0.98]["fdr"] == 0.0
    assert linking.family_threshold(table, 0.05) == 0.95
    assert linking.family_threshold(table, 0.01) == 0.97
    rot = linking.fdr_table(same, linking.FAMILIES["rotations"], grid=GRID)
    by_r = {row["threshold"]: row for row in rot}
    assert by_r[0.95]["links"] == 6
    assert by_r[0.95]["expected_false"] == round(17 / 4 * 3, 2)


def test_without_any_link_the_rate_is_zero_and_the_grid_ends_the_search():
    same = {s: _peaks([]) for s in ("identity", *linking.DECOYS)}
    table = linking.fdr_table(same, ("identity",), grid=GRID)
    assert all(row["fdr"] == 0.0 for row in table)
    noisy = {**same, "identity": _peaks([0.995]), "flip_rows": _peaks([0.999] * 100)}
    assert linking.family_threshold(linking.fdr_table(noisy, ("identity",), grid=GRID)) == 0.99


def test_links_come_from_targets_at_their_family_threshold_never_from_decoys():
    n = 5
    results = {s: np.full((n, n, 3), np.nan, dtype=np.float32)
               for s in (*linking.FAMILIES["identity"], *linking.FAMILIES["rotations"],
                         *linking.DECOYS)}
    results["identity"][0, 1] = (0.975, 3, -4)
    results["identity"][2, 3] = (0.965, 0, 0)
    results["rot90"][1, 4] = (0.975, 1, 1)          # below the rotations' 0.98
    results["rot270"][0, 2] = (0.99, 0, 2)
    results["flip_rows"][3, 4] = (1.0, 0, 0)        # a decoy: never a link
    pairs, peak, shift, sym = linking.links(results, {"identity": 0.97, "rotations": 0.98})
    assert pairs.tolist() == [[0, 1], [0, 2]]
    assert sym == ["identity", "rot270"]
    assert np.allclose(peak, [0.975, 0.99]) and shift.tolist() == [[3, -4], [0, 2]]
    assert linking.links({s: np.full((2, 2, 3), np.nan) for s in results},
                         {"identity": 0.97, "rotations": 0.98})[0].shape == (0, 2)
