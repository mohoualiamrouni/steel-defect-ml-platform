"""H3's summary: the coil bootstrap of the grade-A and scrap area fractions."""
import numpy as np
import pandas as pd

from datamining.pipeline.run_pipeline import summarize_h3


def test_the_intervals_are_the_b_plus_one_p_th_resampled_means():
    # The same draws by hand: the coils resampled, A's interval first, then scrap's.
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"area_frac_A": rng.uniform(0.0, 0.6, 30),
                       "area_frac_scrap": rng.uniform(0.0, 0.1, 30)})
    out = summarize_h3(df, n_boot=500, random_state=3)
    draws = np.random.default_rng(3)
    for column, key in (("area_frac_A", "grade_A_frac_ci95"), ("area_frac_scrap", "scrap_frac_ci95")):
        x = df[column].to_numpy(dtype=float)
        means = x[draws.integers(0, 30, size=(500, 30))].mean(axis=1)
        expected = np.quantile(means, [0.025, 0.975], method="weibull")
        assert out[key] == [round(float(v), 4) for v in expected]


def test_the_verdicts_read_the_means():
    # Mean grade A 0.30 >= 0.25; mean scrap 0.06 > 0.05.
    df = pd.DataFrame({"area_frac_A": [0.2, 0.4], "area_frac_scrap": [0.04, 0.08]})
    out = summarize_h3(df, n_boot=100)
    assert out["H3a_pass_grade_A_ge_0.25"] and not out["H3b_pass_scrap_le_0.05"]
    assert (out["n_coils_grade_A_ge_25pct"], out["n_coils_scrap_le_5pct"]) == (1, 1)
