"""The README's results on NEU-DET are the tracked summaries'. For each row of its table: the row
gives the mean scores, the estimate and the 95% interval at four decimals as the summary holds
them, its reading opens with the summary's verdict, and the paragraph that reports the result
gives the same estimate with the same interval.
H5-G's interval by image stays in its primary's bullet, as its protocol asks."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "neu"


def _summary(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _verdict(passed):
    return "holds" if passed else "does not hold"


def _rows():
    """(row prefix, means (first, second), estimate, low, high, reading's first words) per row,
    from the summaries."""
    p2 = _summary("outputs_neu_p1p2_summary.json")
    p1 = p2["P1_curve"]
    at_100 = p1["budgets"].index(100)
    h5 = _summary("outputs_perception_neu_summary.json")
    h5g = _summary("outputs_perception_neu_groups_summary.json")
    h6 = _summary("outputs_loop_h6_neu_summary.json")["results"]
    curve_17 = next(c for c in h6["learning_curves"] if c["budget"] == 17)
    h8 = _summary("outputs_clustering_dinov2_neu_summary.json")["results"]["primary"]
    h7 = _summary("outputs_monitoring_neu_summary.json")["novelty"]["h7"]
    folds = h7["per_fold"]

    def arms(summary):
        return tuple(summary["per_embedding"][arm]["macro_f1_mean"]
                     for arm in ("dinov2_vits14", "efficientnet_b0"))

    return [
        ("| P2 (H2):", (p2["P2_H2"]["fusion_nmi"], p2["P2_H2"]["cnn_only_nmi"]),
         p2["P2_H2"]["delta_nmi"], *p2["P2_H2"]["delta_ci"], "met" if p2["P2_H2"]["H2_pass"] else "not met"),
        ("| P1:", (p1["mean"]["typiclust"][at_100], p1["mean"]["random"][at_100]), None, None, None, None),
        ("| H5:", arms(h5), h5["primary"]["estimate"], h5["primary"]["ci_low"], h5["primary"]["ci_high"],
         _verdict(h5["primary"]["passed"])),
        ("| H5-G:", arms(h5g), h5g["primary"]["estimate"], h5g["primary"]["ci_low"],
         h5g["primary"]["ci_high"], _verdict(h5g["primary"]["passed"])),
        ("| H8:", (h8["compared_nmi"], h8["baseline_nmi"]), h8["estimate"], *h8["interval"],
         h8["reading"].split(":")[0]),
        ("| H6:", (curve_17["typiclust"]["macro_f1_mean"], curve_17["random"]["macro_f1_mean"]),
         h6["primary"]["estimate"], h6["primary"]["ci_low"], h6["primary"]["ci_high"],
         h6["primary"]["reading"]),
        ("| H7:", tuple(sum(f["measures"][s]["auroc"] for f in folds) / len(folds) for s in ("knn", "msp")),
         h7["estimate"], h7["ci_low"], h7["ci_high"], h7["reading"]),
    ]


ROWS = _rows()


def _readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2212" not in text, "the README writes its minus signs in ASCII"
    return text


@pytest.mark.parametrize("prefix,means,estimate,low,high,reading", ROWS, ids=[r[0][2:-1] for r in ROWS])
def test_the_readme_gives_each_result_as_its_summary_does(prefix, means, estimate, low, high, reading):
    text = _readme()
    rows = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(rows) == 1, f"the README's table has {len(rows)} rows for {prefix!r}"
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert f"{means[0]:.4f} against {means[1]:.4f}" in cells, (prefix, cells)
    if reading is not None:
        assert cells[4] == reading or cells[4].startswith((reading + ":", reading + ";", reading + " on")), (
            prefix, cells[4], reading)
    if estimate is None:
        assert "no interval" in cells, (prefix, cells)
        return
    interval = f"{low:+.4f} to {high:+.4f}"
    assert f"{estimate:+.4f}, {interval}" in cells, (prefix, cells)
    # the paragraph that reports the result gives the same estimate with the same interval
    flat = " ".join(text.split())
    sentence = (re.escape(f"{estimate:+.4f}") + r", with a 95% (?:bootstrap )?interval (?:by unit )?from "
                + re.escape(interval))
    assert re.search(sentence, flat), f"no paragraph of the README reports {prefix!r} with {interval}"


def test_h5g_s_interval_by_image_stays_in_its_primary_s_bullet():
    # h5g-perception-by-group.md, Reporting: a secondary that points the other way is reported in
    # the same paragraph as the primary
    bullets = re.split(r"\n(?=- )|\n\n", _readme())
    primary = [b for b in bullets if "**H5-G does not hold.**" in b]
    assert len(primary) == 1
    assert "+0.0014 to +0.0322" in " ".join(primary[0].split())
