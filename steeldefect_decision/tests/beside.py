"""The draft of D2 to D4 read beside the case file of the same complaint: what it says is found
again in the text that ``case.render`` writes, row by row, or in its JSON."""
import json
import re
from collections import Counter

from steeldefect_decision import case, draft, planning
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE

#: The tables of the platform, whose names have no place in a draft.
TABLES = [table.split(".")[-1] for table in (*contract.KEYS, OBT_TABLE) if "_" in table]


def rows_of(text, head):
    """The cells of the first table of a text whose head begins so; none if there is no such one."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith(head)), len(lines))
    out = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        out.append([cell.strip() for cell in line.strip("|").split("|")])
    return out


def _after(text, mark):
    return text.split(mark, 1)[1] if mark in text else ""


def _starting(text, start):
    return [line for line in text.split("\n") if line.startswith(start)]


def _the_problem(page, file, quoted):
    """D2: the coil, its inspection, the pieces, the defects that the file lists one by one, and the
    nearest of all, which its JSON quotes where no defect is at the place."""
    for start in ("- The coil: ", "- The inspection recorded "):
        (line,), (whole,) = _starting(page, start), _starting(file, start)
        assert whole.startswith(line)
    said, whole = ({*re.findall(r"within (\S+) m of the place", of)} for of in (page, file))
    assert said == whole and len(said) == 1
    pieces = rows_of(page, "| piece | in the plan | the place is |")
    told = re.findall(r"^- Piece (\d+) (?:holds|is ([\d.]+) m from) the place: ([\d.]+) to "
                      r"([\d.]+) m along, ([\d.]+) to ([\d.]+) m across, .* m², "
                      r"(scrapped|sold as \w+)\. ", file, re.M)
    assert [cells[:3] for cells in pieces] == [
        [number, fate, f"{far} m from it" if far else "on it"] for number, far, *_, fate in told]
    ((asked, alike),) = re.findall(
        r"^- (?:Which piece do they hold: |Do they hold the piece )(.*)\? "
        r"(The size does not tell all of these apart\. )?No other piece is within", page, re.M)
    size = r"(\d+) \(([\d.]+) m by ([\d.]+) m\)"
    assert re.fullmatch(rf"{size}(, {size})*( or {size})?", asked)
    sizes = re.findall(size, asked)
    assert bool(alike) == (len({tuple(of) for _, *of in sizes}) < len(sizes))
    for (number, long, wide), (piece, _, *ends, _) in zip(sizes, told, strict=True):
        x0, x1, y0, y1 = map(float, ends)       # the ends are printed to the centimetre
        assert number == piece
        assert abs(float(long) - (x1 - x0)) < 0.011 and abs(float(wide) - (y1 - y0)) < 0.011
    there = rows_of(_after(file, "\n- Recorded within ").split("\nElsewhere on")[0], "| defect |")
    elsewhere = rows_of(_after(file, "\nElsewhere on the pieces above"), "| defect |")
    likeliest = [(*re.fullmatch(r"(.*) \((.*)\)", cells[4]).groups(), *cells[3].split(", "))
                 for cells in there]
    assert {(number, name): int(n) for number, _, _, classes, _ in pieces if classes != "none"
            for n, name in (each.split(" ", 1) for each in classes.split(", "))
            } == Counter((number, name) for name, _, number, _ in likeliest)
    assert {cells[0]: int(cells[-1]) for cells in pieces if cells[-1] != "0"} == Counter(
        cells[3].split(", ")[0] for cells in elsewhere)
    nearest = re.findall(r"^The nearest recorded defect is ([\d.]+) m from the place, on piece "
                         r"(\d+) \((scrapped|sold as \w+)\)\. Its likeliest class is (.*), with a "
                         r"probability of ([\d.]+), and its image is `(.*)`\. The plan takes", page,
                         re.M)
    if quoted is None:
        assert nearest == []
    else:
        known, piece = quoted["known"]["values"], quoted["piece"]["values"]
        chances = json.loads(known["class_probabilities"])
        name = max(chances, key=chances.get)
        assert [said[1:] for said in nearest] == [
            (str(known["piece_idx"]), _fate(piece["grade"]), name, f"{chances[name]:.2f}",
             quoted["image"]["key"]["image_id"])]
    if there:
        (name, chance, number, grade), cells = likeliest[0], there[0]
        assert nearest == [(cells[2], number, _fate(grade), name, chance, cells[7])]
    else:
        assert [found[:3] for found in nearest] == [
            (far, number, _fate(grade)) for far, number, grade in re.findall(
                r"nearest recorded defect of the coil is ([\d.]+) m away, on piece (\d+) \((\w+)\)",
                file)]
    return [*there, *elsewhere]


def _fate(grade):
    return "scrapped" if grade == "scrap" else f"sold as {grade}"


def _what_was_sold(page, file, customer):
    """D3: of the coil, piece by piece in the file, then to the customer."""
    sold = rows_of(page, "| sold as | the pieces of this coil besides those of D2 |")
    others = {}
    for cells in rows_of(file, "| piece | along (m) |"):
        others.setdefault(cells[4], []).append(cells[0])
    assert {quality: held.split(", ") for quality, held, _ in sold if held != "none"} == others
    theirs = rows_of(_after(file, f"\nSold from all the coils of {customer} in the run"),
                     "| sold as | pieces |")
    assert {cells[2] for cells in sold} == {"not stated"} if customer is None else (
        {cells[0]: cells[2] for cells in sold if cells[2] != "0"}
        == {cells[0]: cells[1] for cells in theirs})
    at_fault = [cells[1] for cells in rows_of(file, "| plan | a coil of this customer |")]
    assert re.findall(r"The rows of (\d+) plans? of this customer do not agree", page) == (
        [str(at_fault.count("yes"))] if "yes" in at_fault else [])


def _the_promise(page, file, defects):
    """D4: the rule, the chances, how many images the models knew, and the drift checks."""
    ((policy, rule),) = re.findall(r"^- Its policy is `(.*?)`: (.*)$", file, re.M)
    assert _starting(page, "The rule of the plan: ") == [f"The rule of the plan: {rule}"]
    assert ("The plan did not use these chances" in page) == (
        policy != planning.EXPECTED and bool(defects))
    chances = "| piece | in the plan | recorded defects | chance of A |"
    assert rows_of(page, chances) == rows_of(file, chances) != []
    assert ("No model was asked about a piece" in page) == ("| not asked |" in page)
    images = {cells[7]: cells[8:11] for cells in defects}
    known = sum("yes" in of for of in images.values())
    unsaid = sum("yes" not in of and "no manifest" in of for of in images.values())
    assert re.findall(r"^- A chance is .* alone\. (\d+) of (\d+) images? behind .* the one before"
                      r"(?:, and the store does not say it of (\d+) more)?: ", page, re.M) == (
        [(str(known), str(len(images)), str(unsaid or ""))] if images else [])
    drift, whole = (_starting(text, "- Its campaign ")
                    + _starting(text, "- The inspection gives this coil ") for text in (page, file))
    assert len(drift) == len(whole) > 0
    assert all(full.startswith(line) for line, full in zip(drift, whole))


def agrees_with_the_file(found):
    """Compare the draft of a case file with its whole text."""
    page, file = draft.write(found), case.render(found)
    defects = _the_problem(page, file, json.loads(case.as_json(found))["D2"]["nearest_defect"])
    _what_was_sold(page, file, found["D2"]["coil"]["customer"])
    _the_promise(page, file, defects)
    # a line that is not always there stands exactly when the file says the same
    for name, line in (("missed", found["notes"]["missed"]),
                       ("plans", "- Was the coil cut by this plan? "),
                       ("scrapped", f"- {found['notes']['scrapped']}"),
                       ("pieces", "- Which piece do they hold: ")):
        assert (line in page) == (found["notes"][name] in file), name
    # what the draft leaves to the case file: the names of the models, the plans and the tables
    plan = found["D4"]["plan"]
    for name in (plan["classifier_model_version"], plan["severity_model_version"], "@champion",
                 plan["plan_id"], *found["D4"]["other_plans_of_the_coil"], *TABLES,
                 *(p["plan_id"] for p in found["D3"]["plans_at_fault"])):
        assert name not in page, name
    assert not re.search(r"\b(None|nan|NaT|inf)\b", page)
    assert draft.check(found, page) == ([], [])
    return page
