"""The case file of a complaint: what the store holds of the piece that a customer complains about.

    python -m steeldefect_decision.case FOLDER --run decision --coil sim-pool-0007 --x 125 --y 1.1

:mod:`steeldefect_decision.case_facts` gathers the facts from the store; this module writes them, as
Markdown in the order of an 8D report or as JSON, and is the command. It adds no fact of its own:
the parts of the report that the store says nothing of are left to the quality team.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from steeldefect_decision.case_facts import (
    ON_THE_CUT_M, SCRAP, Complaint, Row, case_file, move_of,
)
from steeldefect_decision.planning import EXPECTED, POINT, UPPER
from steeldefect_platform.storage import SQLiteStore

#: How a piece gets its quality, by the policy of its plan.
RULES = {
    EXPECTED: "a piece is sold as the best quality that it has a chance of at least {asked} to "
              "hold, and is scrapped if there is none",
    POINT: "each defect has the quality of its severity at its likeliest class, a piece has that "
           "of its worst defect, and no chance is asked for",
    UPPER: "each defect has the quality of the upper end of its severity's interval at its "
           "likeliest class, a piece has that of its worst defect, and no chance is asked for"}


def _said(value: Any, spec: str = "") -> str:
    return "not stated" if value is None else format(value, spec)


def _figure(value: Optional[float], digits: int, *limits: Optional[float]) -> str:
    """A number with this many decimals, or with more, up to nine, if it would else seem to reach a
    limit that it is read against: 0.8997, and not 0.900, where a chance of 0.9 is asked for."""
    if value is None:
        return _said(value)
    for more in range(digits, 10):
        printed = f"{value:.{more}f}"
        if all(np.sign(float(printed) - limit) == np.sign(value - limit)
               for limit in limits if limit is not None):
            return printed
    return f"{value:.{digits}f}"                                  # as good as at the limit


def _many(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _table(head: Sequence[str], lines: Sequence[Sequence[str]]) -> List[str]:
    return ["", *(f"| {' | '.join(cells)} |" for cells in (head, ["---"] * len(head), *lines)), ""]


def _likeliest(known: Row) -> str:
    """The class that the plan's classifier found the likeliest, and its probability."""
    name, chance = max(json.loads(known["class_probabilities"]).items(), key=lambda kv: kv[1])
    return f"{name} ({chance:.2f})"


def _defect_table(case: Mapping[str, Any], defects: Sequence[Mapping[str, Any]]) -> List[str]:
    said, within = {None: "no manifest", True: "yes", False: "no"}, case["complaint"]["tolerance_m"]
    limits, lines = case["D4"]["severity_below"].values(), []
    for d in defects:
        known, place, piece = d["known"], d["place"], d["piece"]
        severity, low, high = (_figure(known[of], 2, *limits)
                               for of in ("severity", "severity_lo", "severity_hi"))
        lines.append([
            known["segmentation_id"], f"{place['pos_x_m']:.2f}, {place['pos_y_m']:.2f}",
            _figure(d["distance_m"], 2, within), f"{piece['piece_idx']}, {piece['grade']}",
            _likeliest(known), f"{severity} ({low} to {high})", f"{known['p_scrap']:.3f}",
            place["image_id"], said[d["taught"]["classifier"]], said[d["judged_the_promotion"]],
            said[d["taught"]["severity_model"]]])
    return _table(("defect", "place (m)", "distance (m)", "piece",
                   "likeliest class (its probability)",
                   "severity if of that class (nominal 90% interval)", "chance of scrap", "image",
                   "taught the classifier", "judged its promotion", "taught the severity model"),
                  lines)


def _where(piece: Row) -> Tuple[str, str]:
    """A piece's extent, along the coil and across it."""
    return (f"{piece['x0_m']:.2f} to {piece['x1_m']:.2f}",
            f"{piece['y0_m']:.2f} to {piece['y1_m']:.2f}")


def _the_place(case: Mapping[str, Any]) -> List[str]:
    """The pieces at the place, and the defects recorded there."""
    problem, notes, lines = case["D2"], case["notes"], []
    within = case["complaint"]["tolerance_m"]
    held_in = (f"`cutting_plan_defects`, plan_id={case['D4']['plan']['plan_id']}; their places and "
               f"images: `obt_segmentations`")
    for p in problem["pieces"]:
        piece, far = p["piece"], p["distance_m"]
        at = "holds" if far <= ON_THE_CUT_M else f"is {_figure(far, 2, within)} m from"
        along, across = _where(piece)
        lines.append(
            f"- Piece {piece['piece_idx']} {at} the place: {along} m along, {across} m across, "
            f"{piece['area_m2']:.1f} m², "
            f"{'scrapped' if piece['grade'] == SCRAP else 'sold as ' + piece['grade']}. "
            f"{piece.address}")
    if len(problem["pieces"]) > 1:
        lines.append(f"- {notes['pieces']}")
    if any(p["piece"]["grade"] == SCRAP for p in problem["pieces"]):
        lines.append(f"- {notes['scrapped']}")
    if problem["defects_at_the_place"]:
        lines += [f"- Recorded within {within:g} m of the place: "
                  f"{len(problem['defects_at_the_place'])} of the coil's defects ({held_in}).",
                  *_defect_table(case, problem["defects_at_the_place"])]
    else:
        lines.append(f"- No defect is recorded within {within:g} m of the place. "
                     f"{notes['missed']}")
        nearest = problem["nearest_defect"]
        if nearest is not None:
            piece, far = nearest["piece"], _figure(nearest["distance_m"], 2, within)
            lines.append(f"- The nearest recorded defect of the coil is {far} m away, on piece "
                         f"{piece['piece_idx']} ({piece['grade']}). {nearest['known'].address}")
        lines.append("")
    if problem["other_defects_of_the_pieces"]:
        lines += [f"Elsewhere on the pieces above ({held_in}):",
                  *_defect_table(case, problem["other_defects_of_the_pieces"])]
    return lines


def _totals(sold: Sequence[Mapping[str, Any]]) -> List[str]:
    return _table(("sold as", "pieces", "area (m²)", "with a recorded defect",
                   "of these, expected to be worse"),
                  [[s["quality"], str(s["pieces"]), _said(s["area_m2"], ".1f"),
                    str(s["with_a_recorded_defect"]), _said(s["expected_worse"], ".2f")
                    if s["with_a_recorded_defect"] else "not asked"] for s in sold])


def _what_was_sold(case: Mapping[str, Any]) -> List[str]:
    """The coil's other pieces, then those of the customer's coils in the run, and the run's, after
    the plans that these totals may count wrongly."""
    others, lines = case["D3"]["other_pieces_of_the_coil"], []
    run, customer = case["complaint"]["run_id"], case["D2"]["coil"]["customer"]
    for p in others:
        piece, n = p["piece"], p["recorded_defects"]
        lines.append([str(piece["piece_idx"]), *_where(piece), f"{piece['area_m2']:.1f}",
                      piece["grade"], str(n),
                      _figure(piece["grade_chance"], 3, case["D4"]["chance_asked"]) if n
                      else "not asked"])
    of_the_coil = ["No other piece of this coil was sold.", ""] if not others else [
        f"Sold from this coil, besides the pieces above (`cutting_plan_pieces`, "
        f"plan_id={case['D4']['plan']['plan_id']}):",
        *_table(("piece", "along (m)", "across (m)", "area (m²)", "sold as", "recorded defects",
                 "chance that it holds that quality"), lines)]
    of_the_customer = [] if customer is None else [
        f"Sold from all the coils of {customer} in the run `{run}`, this one included:",
        *_totals(case["D3"]["sold_to_the_customer"])]
    whose = {None: "not stated", True: "yes", False: "no"}
    at_fault = [[p["plan_id"], whose[p["of_the_customer"]], "; ".join(p["found"])]
                for p in case["D3"]["plans_at_fault"]]
    of_the_plans = [] if not at_fault else [
        f"The contract of the tables finds a fault in these plans of the run `{run}`. "
        f"{case['notes']['faults']}",
        *_table(("plan", "a coil of this customer", "found"), at_fault)]
    return [*of_the_coil, *of_the_plans, *of_the_customer,
            f"Sold from all the coils of the run `{run}`:",
            *_totals(case["D3"]["sold_in_the_run"]),
            "What is expected comes from the chances of the plan, whose limits D4 gives.", ""]


def _the_promise(case: Mapping[str, Any]) -> List[str]:
    """The plan's rule, and the chances that it saw for the pieces at the place."""
    promised, lines = case["D4"], []
    plan, asked = promised["plan"], promised["chance_asked"]
    rule = RULES[plan["policy"]].format(asked=_said(asked, "g"))
    limits = ", ".join(f"{quality} below {limit:g}"
                       for quality, limit in promised["severity_below"].items())
    for p in case["D2"]["pieces"]:
        of = p["chances"]
        lines.append([str(p["piece"]["piece_idx"]), p["piece"]["grade"],
                      str(p["recorded_defects"]),
                      *(["not asked"] * 3 if of is None else
                        [_figure(of[q], 3, asked) for q in "ABC"])])
    return [f"- The run `{plan['run_id']}` wrote the plan on {plan['created_ts']}. {plan.address}",
            f"- Its policy is `{plan['policy']}`: {rule}. A piece on which no defect was recorded "
            f"is sold as {next(iter(promised['severity_below']))}. The qualities by severity: "
            f"{limits}, and scrap from there on.",
            *_table(("piece", "in the plan", "recorded defects", "chance of A", "of B or better",
                     "of C or better"), lines), case["notes"]["chances"], ""]


def _the_models(case: Mapping[str, Any]) -> List[str]:
    """The plan's models, the moves of ``@champion``, and the other plans."""
    promised, notes = case["D4"], case["notes"]
    plan, then = promised["plan"], promised["champion_on_record_at_the_plan"]
    lines = [f"- The classifier: `{plan['classifier_model_version']}`. The severity model: "
             f"`{plan['severity_model_version']}`."]
    if then is None:
        lines.append("- The store has no record of `@champion` from before the plan.")
    else:
        held, read = then["champion_after"], move_of(then)[2] in ("refused", "failed")
        lines.append("- The last record of `@champion` from before the plan "
                     + (f"has it at version {held}" if held is not None else "has it unset" if read
                        else "is of a move whose outcome it does not give") + f". {then.address}")
    for move in promised["champion_moves"]:
        when, kind, status, detail = move_of(move)
        later = "" if when <= pd.Timestamp(plan["created_ts"]) else ", after the plan"
        why = f", for the reason `{_one_line(move['reason'])}`" if move.values.get("reason") else ""
        lines.append(f"- Move of `@champion` on {when.isoformat()}{later} ({kind}, {status}): "
                     f"`{_one_line(_said(detail))}`{why}. {move.address}")
    lines.append(f"- {notes['moves']}")
    if promised["other_plans_of_the_coil"]:
        lines.append(f"- The store also holds other plans of this coil, "
                     f"{', '.join(f'`{p}`' for p in promised['other_plans_of_the_coil'])}. "
                     f"{notes['plans']}")
    return lines


def _the_drift(case: Mapping[str, Any]) -> List[str]:
    """What the drift checks said of the coil's campaigns."""
    unchecked, lines = list(case["D2"]["inspection"]["campaigns"]), []
    for c in case["D4"]["drift_checks"]:
        coil, check = c["coil"], c["check"]
        found = (f"on {_said(check['checked_ts'])}: {'an alarm' if check['drift'] else 'no alarm'} "
                 f"(p = {_figure(check['p_value'], 4, check['alpha'])}, level "
                 f"{_said(check['alpha'])}), with {_many(coil['n_drawn'], 'image')} of this coil. "
                 f"{check.address}")
        its = coil["cohort"] if coil["role"] == "current" else check["reference_cohort"]
        unchecked = [campaign for campaign in unchecked if campaign != its]
        lines.append(f"- Its campaign `{its}` was checked for drift against "
                     f"`{check['reference_cohort']}` {found}" if coil["role"] == "current" else
                     f"- Its campaign `{its}` was the reference that `{coil['cohort']}` was "
                     f"checked against {found}")
    lines += [f"- Its campaign `{campaign}` was not checked for drift." for campaign in unchecked]
    return [*(lines or ["- The inspection gives this coil no campaign, and no drift check looked "
                        "at it."]), f"- {case['notes']['drift']}"]


def render(case: Mapping[str, Any]) -> str:
    """A case file as Markdown, in the order of an 8D report."""
    said, notes, coil = case["complaint"], case["notes"], case["D2"]["coil"]
    seen = case["D2"]["inspection"]
    lines = [
        f"# Case file: coil {said['coil_id']}, at {said['x_m']} m along and {said['y_m']} m across",
        "", f"{notes['sources']} The rows quoted here come from "
            f"{', '.join(f'`{s}`' for s in case['sources'])}.", "",
        "## D1, the team", "", "To be written by the quality team.", "",
        "## D2, the problem", "", notes["place"], "",
        f"- In the customer's words: {_one_line(said['words']) or '(none given)'}",
        f"- The coil: {_said(coil['length_m'])} m by {_said(coil['width_m'])} m, steel grade "
        f"{_said(coil['grade'])}, customer {_said(coil['customer'])}. {coil.address}",
        f"- The inspection recorded {_many(seen['recorded_defects'], 'defect')} on it"
        + (f", on {', '.join(f'`{line}`' for line in seen['lines'])}, from {seen['first_ts']} to "
           f"{seen['last_ts']}." if seen["recorded_defects"] else ".")
        + (f" It recorded groups of defects too, which have no place and which the plan does not "
           f"use: {seen['recorded_groups']}." if seen["recorded_groups"] else ""),
        *_the_place(case), notes["taught"], "",
        "## D3, what else was sold", "", notes["sold"], "", *_what_was_sold(case),
        "## D4, why the inspection promised this quality", "", *_the_promise(case),
        *_the_models(case), *_the_drift(case), f"- {notes['cause']}", "",
        "## D5 to D8", "", "To be written by the quality team.", "",
        "## How to check this file", "", notes["computed"]]
    return "\n".join(lines) + "\n"


def _strict(part: Any) -> Any:
    """A part of the file as strict JSON holds it: a row as a mapping, and an infinite number, such
    as the end of an interval that has no bound, as the text ``inf``."""
    if isinstance(part, Row):
        part = dataclasses.asdict(part)
    if isinstance(part, dict):
        return {name: _strict(held) for name, held in part.items()}
    if isinstance(part, list):
        return [_strict(held) for held in part]
    return str(part) if isinstance(part, float) and math.isinf(part) else part


def as_json(case: Mapping[str, Any]) -> str:
    """The same facts for a program: each row with its table, its key and its values."""
    return json.dumps(_strict(case), indent=2, allow_nan=False) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m steeldefect_decision.case",
                                     description="What the store holds of a complaint.")
    parser.add_argument("folder", help="the folder of a run of python -m steeldefect_loop, whose "
                                       "coils python -m steeldefect_decision planned")
    parser.add_argument("--run", required=True, help="the run whose plan the coil was cut by")
    parser.add_argument("--coil", required=True)
    parser.add_argument("--x", type=float, required=True,
                        help="metres from the head of the coil, the end that the inspection saw "
                             "first: the coil's length minus a count from its other end")
    parser.add_argument("--y", type=float, required=True,
                        help="metres across it, from the edge where the inspection counts 0")
    parser.add_argument("--tolerance", type=float, default=Complaint.tolerance_m,
                        help="how far from the place the defect and its piece may be (m)")
    parser.add_argument("--words", default="", help="what the customer wrote")
    parser.add_argument("--json", action="store_true", help="the facts as JSON")
    parser.add_argument("--output", help="write the file there, in UTF-8, instead of printing it")
    args = parser.parse_args(argv)
    root = Path(args.folder) / "store"
    if not (root / "steeldefect.sqlite").is_file():
        parser.error(f"{args.folder} has no store/steeldefect.sqlite")
    complaint = Complaint(args.run, args.coil, args.x, args.y, args.tolerance, args.words)
    try:
        with contextlib.closing(SQLiteStore(root, read_only=True)) as store:
            case = case_file(store, complaint)
    except KeyError as exc:
        parser.error(f"a row of the store names {exc}, which the store does not hold")
    except (LookupError, ValueError) as exc:
        parser.error(str(exc))
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        writing = (". Another program is writing to the store, or was stopped while it did: then "
                   "the next one that writes to it puts it right"
                   if (root / "steeldefect.sqlite-journal").exists() else "")
        parser.error(f"{args.folder} cannot be read: {exc}{writing}")
    said = as_json(case) if args.json else render(case)
    if args.output:
        try:
            Path(args.output).write_bytes(said.encode("utf-8"))
        except OSError as exc:
            parser.error(f"{args.output} cannot be written: {exc}")
        return 0
    if hasattr(sys.stdout, "reconfigure"):     # a pipe on Windows takes no letter outside cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    print(said, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
