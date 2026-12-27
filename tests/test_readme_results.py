"""The README's results on NEU-DET are the tracked summaries'. For each row of its table: the row
gives the mean scores, the estimate and the 95% interval at four decimals as the summary holds
them, its reading opens with the summary's verdict, and the paragraph that reports the result,
found by its opening words, gives the same estimate with the same interval and the same verdict.
P1 has no interval: its row says so, and its row and its paragraph give the two means as the
summary holds them, with a reading that follows from its savings ratio.
H5-G's interval by image stays in its primary's bullet (docs/protocols/README.md, Readings)."""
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
    """(row prefix, means (first, second), (estimate, low, high) or None, reading's first words,
    words of the paragraph that reports it) per row, from the summaries."""
    p1p2 = _summary("outputs_neu_p1p2_summary.json")
    p1, h2 = p1p2["P1_curve"], p1p2["P2_H2"]
    at_100 = p1["budgets"].index(100)
    typiclust, random = p1["mean"]["typiclust"][at_100], p1["mean"]["random"][at_100]
    assert p1p2["P1_H1"]["savings_ratio"] == 1.0 and typiclust < random   # what P1's reading says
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

    def interval(primary):
        return primary["estimate"], primary["ci_low"], primary["ci_high"]

    met = "met" if h2["H2_pass"] else "not met"
    h5_says, h5g_says = (_verdict(s["primary"]["passed"]) for s in (h5, h5g))
    h8_says = h8["reading"].split(":")[0]
    saves_nothing = "active learning saves no labels at that budget"
    return [
        ("| P2 (H2):", (h2["fusion_nmi"], h2["cnn_only_nmi"]), (h2["delta_nmi"], *h2["delta_ci"]), met,
         ("**P2, feature fusion**", f"so H2 is {met}")),
        ("| P1:", (typiclust, random), None,
         f"TypiClust's mean is {random - typiclust:.4f} lower: {saves_nothing}",
         ("**P1, active learning**", f"{random:.4f} against {typiclust:.4f} for TypiClust", f"so {saves_nothing}")),
        ("| H5:", arms(h5), interval(h5["primary"]), h5_says,
         ("**Perception, H5**", f"so H5 {h5_says} on this split by image")),
        ("| H5-G:", arms(h5g), interval(h5g["primary"]), h5g_says, (f"**H5-G {h5g_says}.**",)),
        ("| H8:", (h8["compared_nmi"], h8["baseline_nmi"]), (h8["estimate"], *h8["interval"]), h8_says,
         (f"**H8 is {h8_says}**",)),
        ("| H6:", (curve_17["typiclust"]["macro_f1_mean"], curve_17["random"]["macro_f1_mean"]),
         interval(h6["primary"]), h6["primary"]["reading"], (f"**H6 {h6['primary']['reading']}.**",)),
        ("| H7:", tuple(sum(f["measures"][s]["auroc"] for f in folds) / len(folds) for s in ("knn", "msp")),
         interval(h7), h7["reading"], (f"**Novelty (H7) is {h7['reading']}.**",)),
    ]


ROWS = _rows()


def _readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2212" not in text, "the README writes its minus signs in ASCII"
    return text


def _paragraphs(text):
    """The README's paragraphs and top-level list items (their nested items included), each on
    one line."""
    return [" ".join(p.split()) for p in re.split(r"\n(?=- )|\n\n", text) if p.strip()]


@pytest.mark.parametrize("prefix,means,gain,reading,says", ROWS, ids=[r[0][2:-1] for r in ROWS])
def test_the_readme_gives_each_result_as_its_summary_does(prefix, means, gain, reading, says):
    text = _readme()
    rows = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(rows) == 1, f"the README's table has {len(rows)} rows for {prefix!r}"
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert cells[2] == f"{means[0]:.4f} against {means[1]:.4f}", (prefix, cells)
    assert cells[4] == reading or cells[4].startswith((reading + ":", reading + ";", reading + " on")), (
        prefix, cells[4], reading)
    paragraphs = [p for p in _paragraphs(text) if says[0] in p]
    assert len(paragraphs) == 1, f"{len(paragraphs)} paragraphs of the README hold {says[0]!r}"
    for words in says:
        assert words in paragraphs[0], (prefix, words)
    if gain is None:
        assert cells[3] == "no interval", (prefix, cells)
        return
    estimate, low, high = gain
    interval = f"{low:+.4f} to {high:+.4f}"
    assert cells[3] == f"{estimate:+.4f}, {interval}", (prefix, cells)
    # the paragraph that reports the result gives the same estimate with the same interval
    sentence = (re.escape(f"{estimate:+.4f}") + r", with a 95% (?:bootstrap )?interval (?:by unit )?from "
                + re.escape(interval))
    assert re.search(sentence, paragraphs[0]), f"the paragraph on {prefix!r} does not give {interval}"


def test_h5g_s_interval_by_image_stays_in_its_primary_s_bullet():
    # h5g-perception-by-group.md, Reporting: a secondary that points the other way is reported in
    # the same paragraph as the primary. The protocol does not define the term; the registry says
    # that this interval, which would pass where the primary does not, is reported there
    by_image = _summary("outputs_perception_neu_groups_summary.json")["interval_by_image"]
    primary = [p for p in _paragraphs(_readme()) if "**H5-G does not hold.**" in p]
    assert len(primary) == 1
    assert f"from {by_image['ci_low']:+.4f} to {by_image['ci_high']:+.4f}" in primary[0]
