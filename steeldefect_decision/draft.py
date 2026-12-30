"""A draft of D2 to D4 of the 8D report on a complaint: a short text, for the quality team.

    python -m steeldefect_decision.draft FOLDER --run decision --coil sim-pool-0007 --x 125 --y 1.1

The case file (:mod:`steeldefect_decision.case`) quotes every row and is long. This text keeps what
is needed first: the pieces at the place and what was recorded there, what to settle before anything
else, the other pieces that were sold, and why the inspection promised this quality. The program
writes each line from the facts of the case file, and leaves a blank for what the store does not
hold: the answers, what was held back, what made the defect. It is no answer to the customer.

``--check FILE`` compares a text that came back with the draft, written again from the store with
the same arguments. It gives the lines of the draft that the text does not hold as they are written,
whether the text or the store has changed since, and the other lines of the text, a completed blank
among them. It judges none of these: whether a sentence written by hand is true, a program cannot
tell from the store.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from steeldefect_decision.case import (
    arguments, asked_for, chances_of, coil_of, drift_of, figure, give, likeliest, many, one_line,
    recorded_on, rule_of, table_of,
)
from steeldefect_decision.case_facts import ON_THE_CUT_M, SCRAP, Row

#: How a line ends that people are to complete.
BLANK = "To be written by the quality team."


def _by_class(defects: Sequence[Mapping[str, Any]]) -> str:
    """How many defects there are of each likeliest class, the most frequent first."""
    of = Counter(likeliest(d["known"])[0] for d in defects)
    return ", ".join(f"{n} {name}" for name, n in
                     sorted(of.items(), key=lambda kv: (-kv[1], kv[0]))) or "none"


def _fate(piece: Row) -> str:
    return "scrapped" if piece["grade"] == SCRAP else f"sold as {piece['grade']}"


def _at_the_place(case: Mapping[str, Any]) -> List[str]:
    """The pieces that the tolerance reaches, what the plan made of them, and what was recorded
    there."""
    problem, within, lines = case["D2"], case["complaint"]["tolerance_m"], []
    there, nearest = problem["defects_at_the_place"], problem["nearest_defect"]
    for p in problem["pieces"]:
        piece, far = p["piece"], p["distance_m"]
        here = [d for d in there if d["known"]["piece_idx"] == piece["piece_idx"]]
        lines.append([str(piece["piece_idx"]), _fate(piece),
                      "on it" if far <= ON_THE_CUT_M else f"{figure(far, 2, within)} m from it",
                      _by_class(here), str(p["recorded_defects"] - len(here))])
    lines = table_of(("piece", "in the plan", "the place is",
                      f"recorded within {within:g} m of the place, by likeliest class",
                      "recorded elsewhere on it"), lines)
    if not there:
        lines += [f"No defect is recorded within {within:g} m of the place. "
                  f"{case['notes']['missed']}", ""]
    if nearest is not None:
        name, chance = likeliest(nearest["known"])
        lines += [f"The nearest recorded defect is {figure(nearest['distance_m'], 2, within)} m "
                  f"from the place, on piece {nearest['known']['piece_idx']} "
                  f"({_fate(nearest['piece'])}). Its likeliest class is {name}, with a probability "
                  f"of {chance:.2f}, and its image is `{nearest['place']['image_id']}`. The plan "
                  f"takes a defect as a point: one that it has on a piece may reach the piece "
                  f"beside.", ""]
    return lines


def _from_the_other(at: float, whole: Optional[float], what: str) -> str:
    """The same place, counted from the other end of the coil or from its other edge."""
    if whole is None:
        return f"the store does not state the {what} of the coil"
    return f"{whole - at:.2f} m from the other" if at <= whole else "past the other"


def _to_settle(case: Mapping[str, Any]) -> List[str]:
    """What the store cannot tell, and what the draft depends on."""
    said, problem, coil = case["complaint"], case["D2"], case["D2"]["coil"]
    ask = [f"From which end and which edge did they count, of the coil or of the piece that they "
           f"hold? The place is taken at {said['x_m']} m from the end of the coil that the "
           f"inspection saw first "
           f"({_from_the_other(said['x_m'], coil['length_m'], 'length')}), and at {said['y_m']} m "
           f"from the edge where it counts 0, which the store does not name "
           f"({_from_the_other(said['y_m'], coil['width_m'], 'width')}). If they counted "
           f"otherwise, the complaint may be about another place or other pieces: write this draft "
           f"again with the place counted from this end and this edge. The case file gives where "
           f"each piece begins and ends, except those scrapped elsewhere on the coil."]
    if case["D4"]["other_plans_of_the_coil"]:
        ask.append("Was the coil cut by this plan? The complaint says so, not the store, which "
                   "holds other plans of it.")
    pieces = [p["piece"] for p in problem["pieces"]]
    sizes = [f"{k['x1_m'] - k['x0_m']:.2f} m by {k['y1_m'] - k['y0_m']:.2f} m" for k in pieces]
    held = [f"{k['piece_idx']} ({size})" for k, size in zip(pieces, sizes)]
    which = (f"Which piece do they hold: {', '.join(held[:-1])} or {held[-1]}?" if len(held) > 1
             else f"Do they hold the piece {held[0]}?")
    if len(set(sizes)) < len(sizes):
        which += " The size does not tell all of these apart."
    ask.append(f"{which} No other piece is within {said['tolerance_m']:g} m of the place: another "
               f"size may mean a place farther off, or another end, coil or plan.")
    if any(piece["grade"] == SCRAP for piece in pieces):
        ask.append(case["notes"]["scrapped"])
    if problem["defects_at_the_place"]:
        ask.append("Is a defect recorded there the one that they found? The store cannot say: the "
                   "case file names the image of each.")
    return [*ask, "What quality had they ordered? The store does not say.",
            f"The answers: {BLANK}"]


def _sold(case: Mapping[str, Any]) -> List[str]:
    """The sold pieces of the coil besides those of D2, by quality, how many pieces the customer has
    in the run, and what these lists leave out."""
    sold = case["D3"]
    of_the_coil: Dict[str, List[str]] = {}
    for p in sold["other_pieces_of_the_coil"]:
        of_the_coil.setdefault(p["piece"]["grade"], []).append(str(p["piece"]["piece_idx"]))
    theirs = sold["sold_to_the_customer"]
    count = {s["quality"]: str(s["pieces"]) for s in theirs or ()}
    wrong = sum(p["of_the_customer"] is True for p in sold["plans_at_fault"])
    limits = [
        "A coil is in no count if the store holds no plan of it for this run, or does not state "
        "its customer. The run plans none without a recorded defect and none kept to test the "
        "models.",
        "These pieces were planned: the store does not say what was delivered. Scrapped pieces are "
        "in neither list, nor are those sold to other customers: the case file counts all that the "
        "run sold.",
        "That no defect is recorded on a piece does not clear it: the inspection may have missed "
        "one, and one recorded on the piece beside may reach it.",
        *([f"The rows of {many(wrong, 'plan')} of this customer do not agree, and the case file "
           f"names them: the last column may be wrong."] if wrong else ()),
        f"Blocked, sorted or recalled: {BLANK}"]
    return [*table_of(
        ("sold as", "the pieces of this coil besides those of D2",
         "all the pieces of this customer in the run"),
        [[quality, ", ".join(of_the_coil.get(quality, ["none"])),
          "not stated" if theirs is None else count.get(quality, "0")]
         for quality in sorted({*case["D4"]["severity_below"], *of_the_coil, *count})]),
        *(f"- {line}" for line in limits)]


def _what_a_chance_is(case: Mapping[str, Any]) -> List[str]:
    """What the chances of the pieces at the place do not show."""
    problem, lines = case["D2"], []
    if case["D4"]["chance_asked"] is None and any(p["chances"] for p in problem["pieces"]):
        lines.append("The plan did not use these chances: it went by the severities, which the "
                     "case file gives.")
    if any(p["chances"] is None for p in problem["pieces"]):
        lines.append("No model was asked about a piece without a recorded defect.")
    known = {d["place"]["image_id"]: (*d["taught"].values(), d["judged_the_promotion"])
             for of in ("defects_at_the_place", "other_defects_of_the_pieces")
             for d in problem[of]}
    if known:
        seen = sum(True in of for of in known.values())
        unsaid = sum(True not in of and None in of for of in known.values())
        lines.append(
            f"A chance is what the models saw in the recorded defects alone. {seen} of "
            f"{many(len(known), 'image')} behind these chances had served to teach the classifier "
            f"or the severity model, or to judge whether the classifier should replace the one "
            f"before"
            + (f", and the store does not say it of {unsaid} more" if unsaid else "")
            + ": what a model says of such an image is no test of it.")
    return lines


def write(case: Mapping[str, Any]) -> str:
    """The draft, in Markdown."""
    said, notes, words = case["complaint"], case["notes"], one_line(case["complaint"]["words"])
    why = [*_what_a_chance_is(case), *(line for line, _ in drift_of(case)), notes["drift"],
           f"{notes['cause']} What made this one: {BLANK}"]
    lines = [
        f"# Draft of D2 to D4: coil {said['coil_id']}, at {said['x_m']} m along and "
        f"{said['y_m']} m across, run {said['run_id']}", "",
        "For the quality team to complete. This is no answer to the customer. The case file of the "
        "complaint says from which rows each line comes. The run is the computation that planned "
        "how the coils are cut.", "", notes["sources"], "",
        "## D2, the problem", "",
        "- In the customer's words: " + (f'"{words}"' if words else "(none given)"),
        f"- The coil: {coil_of(case)}.", f"- {recorded_on(case)}",
        *_at_the_place(case), "To settle first, with the customer or in the plant:", "",
        *(f"- {line}" for line in _to_settle(case)), "",
        "## D3, what else was sold", *_sold(case), "",
        "## D4, why the inspection promised this quality", "",
        f"The rule of the plan: {rule_of(case)}", *chances_of(case), *(f"- {line}" for line in why)]
    return "\n".join(lines) + "\n"


def _standing(own: Sequence[str], theirs: Sequence[str]) -> Dict[int, int]:
    """Where the lines of the draft stand in a text: the number of each in the draft, and in the
    text. As many as can stand there in their order, as they are written or with their blank
    completed, on its line or below; the heading of a part of the report completes no blank. What is
    written between them, or quoted from them, changes nothing."""
    n, m = len(own), len(theirs)
    fits, best = ([[0] * (m + 1) for _ in range(n + 1)] for _ in range(2))
    for i in reversed(range(n)):
        asked = own[i][:-len(BLANK)].rstrip() if own[i].endswith(BLANK) else None
        for j in reversed(range(m)):
            if theirs[j] == own[i]:
                fits[i][j] = n + 2                         # rather as it is written than completed
            elif asked and theirs[j].startswith(asked) and (
                    theirs[j] != asked
                    or (j + 1 < m and not theirs[j + 1].startswith(("# ", "## ")))):
                fits[i][j] = n + 1
            best[i][j] = max(best[i + 1][j], best[i][j + 1],
                             fits[i][j] and fits[i][j] + best[i + 1][j + 1])
    at, i, j = {}, 0, 0
    while i < n and j < m:
        if best[i][j] == best[i][j + 1]:
            j += 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            at[i] = j
            i, j = i + 1, j + 1
    return at


def check(case: Mapping[str, Any], text: str) -> Tuple[List[str], List[str]]:
    """The lines of the draft that a text does not hold in their place as they are written, and the
    other lines of the text. A blank may be completed in its place, not taken out. Empty lines
    count for nothing."""
    own, theirs = ([line.rstrip() for line in of.splitlines() if line.strip()]
                   for of in (write(case), text))
    at = _standing(own, theirs)
    as_written = {j for i, j in at.items() if theirs[j] == own[i]}
    return ([line for i, line in enumerate(own) if i not in at],
            [line for j, line in enumerate(theirs) if j not in as_written])


def _told(gone: Sequence[str], others: Sequence[str]) -> str:
    """What the check found, for a person."""
    lines = [f"{many(len(gone), 'line')} of the draft changed, moved or taken out, or the store "
             "or the arguments have changed since" if gone else "Every line of the draft is there, "
             "as it was written or with its blank completed",
             *(f"    {line}" for line in gone),
             f"{many(len(others), 'other line')} in the text, that nobody checked",
             *(f"    {line}" for line in others)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = arguments("python -m steeldefect_decision.draft",
                       "A draft of D2 to D4 of the 8D report on a complaint, for the quality team.")
    parser.add_argument("--check", metavar="FILE",
                        help="compare this text with the draft instead of writing it, for the "
                             "same run, coil, place, tolerance and words. The exit code is 1 if a "
                             "line of the draft is changed, moved or taken out; a blank may be "
                             "completed")
    args = parser.parse_args(argv)
    if args.output and Path(args.output).exists():
        parser.error(f"{args.output} is there already and may hold what people wrote: name a file "
                     f"that is not")
    case = asked_for(parser, args)
    if args.check is None:
        give(parser, write(case), args.output)
        return 0
    try:
        text = Path(args.check).read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as exc:
        parser.error(f"{args.check} cannot be read: {exc}")
    gone, others = check(case, text)
    give(parser, _told(gone, others), args.output)
    return int(bool(gone))


if __name__ == "__main__":
    raise SystemExit(main())
