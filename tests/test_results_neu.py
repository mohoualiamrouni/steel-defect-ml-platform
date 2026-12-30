"""The results of docs/results-neu.md are the tracked summaries'. For each row of its table: the row
gives the mean scores, the estimate and the 95% interval at four decimals (two for H9, in m² of
grade A) as the summary holds them, its reading opens with the summary's verdict, and the paragraph
that reports the result (H7's is in docs/monitoring.md), found by its opening words, gives the same
estimate with the same interval and the same verdict.
P1 has no interval: its row says so, and its row and its paragraph give the two means as the
summary holds them, with a reading that follows from its savings ratio.
H5-G's interval by image stays in its primary's bullet (docs/protocols/README.md, Readings), and
H9's bullet holds what its protocol wants there."""
import json
import math
import re
from pathlib import Path

import pytest

from steeldefect_simulator import coils

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "neu"
#: The decimals of a row whose values are not scores between 0 and 1.
DECIMALS = {"| H9:": 2}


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
    h9_summary = _summary("outputs_regret_neu_summary.json")
    h9, coil = h9_summary["h9"], h9_summary["studies"]["cost 10, alpha 1"]["worth"]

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
        ("| H9:", (coil["last"], coil["6"]), tuple(h9["gain"][k] for k in ("mean", "low", "high")),
         h9["reading"], (f"**H9 {h9['reading']}.**",)),
    ]


ROWS = _rows()


def _page(name="results-neu.md"):
    text = (ROOT / "docs" / name).read_text(encoding="utf-8")
    assert "\u2212" not in text, "these pages write their minus signs in ASCII"
    return text


def _paragraphs(text):
    """A page's paragraphs and top-level list items (their nested items included), each on one
    line."""
    return [" ".join(p.split()) for p in re.split(r"\n(?=- )|\n\n", text) if p.strip()]


@pytest.mark.parametrize("prefix,means,gain,reading,says", ROWS, ids=[r[0][2:-1] for r in ROWS])
def test_the_page_gives_each_result_as_its_summary_does(prefix, means, gain, reading, says):
    text, d = _page(), DECIMALS.get(prefix, 4)
    rows = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(rows) == 1, f"the page's table has {len(rows)} rows for {prefix!r}"
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert cells[2] == f"{means[0]:,.{d}f} against {means[1]:,.{d}f}", (prefix, cells)
    assert cells[4] == reading or cells[4].startswith((reading + ":", reading + ";", reading + " on")), (
        prefix, cells[4], reading)
    paragraphs = [p for page in (text, _page("monitoring.md")) for p in _paragraphs(page)
                  if says[0] in p]
    assert len(paragraphs) == 1, f"{len(paragraphs)} paragraphs of the pages hold {says[0]!r}"
    for words in says:
        assert words in paragraphs[0], (prefix, words)
    if gain is None:
        assert cells[3] == "no interval", (prefix, cells)
        return
    estimate, low, high = gain
    interval = f"{low:+.{d}f} to {high:+.{d}f}"
    assert cells[3] == f"{estimate:+.{d}f}, {interval}", (prefix, cells)
    # the paragraph that reports the result gives the same estimate with the same interval
    sentence = (re.escape(f"{estimate:+.{d}f}") + r"(?: m² of grade A a coil)?, with a 95% "
                r"(?:bootstrap )?interval (?:by unit )?from " + re.escape(interval))
    assert re.search(sentence, paragraphs[0]), f"the paragraph on {prefix!r} does not give {interval}"


def test_h5g_s_interval_by_image_stays_in_its_primary_s_bullet():
    # h5g-perception-by-group.md, Reporting: a secondary that points the other way is reported in
    # the same paragraph as the primary. The protocol does not define the term; the registry says
    # that this interval, which would pass where the primary does not, is reported there
    by_image = _summary("outputs_perception_neu_groups_summary.json")["interval_by_image"]
    primary = [p for p in _paragraphs(_page()) if "**H5-G does not hold.**" in p]
    assert len(primary) == 1
    assert f"from {by_image['ci_low']:+.4f} to {by_image['ci_high']:+.4f}" in primary[0]


def _percents(*values):
    return tuple(round(100 * v) for v in values)


def _with_interval(of):
    """An estimate and its interval, a bound of 0.00 with a third decimal."""
    low, high = (f"{v:+.{2 if abs(v) >= 0.005 else 3}f}" for v in (of["low"], of["high"]))
    return f"{of['mean']:+.2f} ({low} to {high})"


def _with_the_noise(of):
    """The interval of a gain on coils with a band, with the noise of the coils left in."""
    half = (of["high"] - of["low"]) / 2 * math.hypot(1, of["se_noise"] / of["se"])
    return f"{of['mean'] - half:+.2f} to {of['mean'] + half:+.2f}"


def test_h9_s_bullet_holds_what_its_protocol_wants_there():
    # h9-cutting-regret.md, Reporting: the gain's share of a coil's worth in its sentence, the share
    # of the loss, both against the pilot's intervals, the gain over surer first champions, the gain
    # had every coil a scrap band, and each secondary gain on the other side of 0, with their
    # intervals
    summary = _summary("outputs_regret_neu_summary.json")
    h9, studies = summary["h9"], summary["studies"]
    main, expected = studies["cost 10, alpha 1"], summary["design"]["expected"]
    primary = [p for p in _paragraphs(_page()) if f"**H9 {h9['reading']}.**" in p]
    assert len(primary) == 1
    on_the_pool = _summary("outputs_regret_pilot_neu_summary.json")["studies"]["cost 10, alpha 1"]
    of_band = {name: of["gain_with_band"] for name, of in studies.items()}
    band = {name: _with_interval(of) for name, of in of_band.items()}
    assert set(h9["against_the_pilot"].values()) == {"inside"}
    # the gains below 0 are these five, and the bullet gives each beside its setting
    assert sorted(h9["gains_on_the_other_side_of_0"]) == sorted(
        f"{name}: gain_with_band" for name in studies if name != "cost 5, alpha 1")
    for words in (
            f"{h9['gain']['high']:+.2f}, or {100 * main['relative_gain']['mean']:.2f}% of what a "
            "coil is worth with the first champions' plans.",
            "take away {}% ({}% to {}%) of the loss".format(
                *_percents(*(h9["share"][k] for k in ("mean", "low", "high")))),
            "Both values fall inside the intervals that the pilot had announced, "
            "{:.2f} to {:.2f} m² and ".format(*expected["gain"])
            + "{}% to {}%.".format(*_percents(*expected["share"])),
            "over surer first champions, the gain on the test is "
            + _with_interval(main["gain_over_a_warm_first"])[:-1],
            "Had every coil one ({}% do), ".format(*_percents(coils.SCRAP_BAND_P))
            + f"the gain would be {band['cost 10, alpha 1']}, "
            f"after {on_the_pool['gain_with_band']['mean']:+.2f} on the pool.",
            f"with a cut at 20 m², {band['cost 20, alpha 1']}, "
            f"and at 40, {band['cost 40, alpha 1']}, and, with a cut at 10,",
            f"{band['cost 10, alpha 0.1']} with about two of the six classes on a coil (α = 0.1)",
            f"{band['cost 10, alpha 10']} with about four (α = 10)",
            f"the first and the last would hold 0 ({_with_the_noise(of_band['cost 10, alpha 1'])}, "
            f"and {_with_the_noise(of_band['cost 10, alpha 10'])})"):
        assert words in primary[0], words
    # why the bullet calls these intervals rough, and how many classes it says that a coil holds
    assert all(of["se_noise"] > of["se_images"] for of in of_band.values())
    mixtures = _summary("outputs_simulator_neu_summary.json")["concentration"]
    assert [round(2 * mixtures[alpha]["test"]["classes_per_coil"]) / 2
            for alpha in ("0.1", "1", "10")] == [2, 3.5, 4]


def test_the_page_gives_h9_s_other_readings_as_its_summary_does():
    summary, text = _summary("outputs_regret_neu_summary.json"), " ".join(_page().split())
    studies, main = summary["studies"], summary["studies"]["cost 10, alpha 1"]
    costs = [_with_interval(studies[f"cost {c}, alpha 1"]["gain"]) for c in (5, 20, 40)]
    steps = [_with_interval(step) for step in main["steps"].values()]
    point, short = main["policies"]["point"], main["failing_m2"]
    held = [100 * summary["severity_intervals"][who]["drawn"] for who in ("true", "last")]
    for words in (
            f"200 times over: {main['coils']:,} coils.", f"laid on {main['coils']:,} coils |",
            f"| holds: {100 * main['relative_gain']['mean']:.2f}% of a coil's worth, ",
            "the gain is {} at 5 m², {} at 20 and {} at 40, with Holm's adjusted p-values all "
            "below 0.000001: a gain is shown at each.".format(*costs),
            "From 6 labels to 17 the plans gain {}, from 17 to 28 {}, from 28 to 39 {} and from 39 "
            "to 50 {}.".format(*steps),
            f"the gain is {point['mean']:+.2f} with an interval that holds 0 "
            f"({point['low']:+.2f} to {point['high']:+.2f}): with it, H9 would not have held.",
            "they hold {:.1f}% with the true classes and {:.1f}% with those that the last "
            "champions name.".format(*held),
            f"{short['last']:.1f} m² a coil with the last champions' plans, against "
            f"{short['first']:.1f} with the first's."):
        assert text.count(words) == 1, words
    assert all(of["shows"] == "gain" and of["adjusted"] < 1e-6
               for of in summary["other_costs"].values())
    # said without their values: the other gains whose intervals lie above 0
    assert all(of["low"] > 0 for of in (
        studies["cost 10, alpha 0.1"]["gain"], studies["cost 10, alpha 10"]["gain"],
        main["gain_without_band"], main["gain_drawn"], main["policies"]["upper"]))


def test_the_page_says_what_h9_s_size_rests_on_as_the_pilot_found_it():
    pilot = _summary("outputs_regret_pilot_neu_summary.json")
    after = _summary("outputs_regret_pilot_after_neu_summary.json")
    text, orders = " ".join(_page().split()), pilot["orders"]
    least, _, median, _, most = orders["taught"]["gain"]["min_quartiles_max"]
    below = sum(order["stale"]["gain"]["mean"] < 0 for order in orders["each"])
    teaching = _summary("outputs_regret_neu_summary.json")["design"]["teaching_images"]
    for words in (
            f"dealt to the classes in {len(orders['each'])} other orders, the gain goes from "
            f"{least:.1f} to {most:.1f} m² (median {median:.1f}), against "
            f"{orders['declared']['gain']['mean']:.1f} in the simulator's order.",
            f"the gain is below 0 in {below} of the {len(orders['each'])}.",
            f"a severity model taught by {teaching:,} measured defects"):
        assert text.count(words) == 1, words
    # "cost the plans more than the labels brought them"
    assert all(after["lost_when"][what]["last"]["mean"] > after["gain_on_these_coils"]["mean"]
               for what in ("120 measured defects", "area unknown"))
