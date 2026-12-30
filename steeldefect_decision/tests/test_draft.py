"""The draft of D2 to D4, on the small store of the case file's tests: two drafts written by hand,
then what each kind of complaint adds or takes away, and the check of a text that came back."""
import os
import subprocess
import sys
from itertools import combinations

import numpy as np
import pytest

from steeldefect_decision import case, draft
from steeldefect_decision.tests import test_case as small
from steeldefect_decision.tests.beside import agrees_with_the_file, rows_of
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE

store = small.store

TWO_PIECES = """\
# Draft of D2 to D4: coil C1, at 45.2 m along and 0.5 m across, run second

For the quality team to complete. This is no answer to the customer. The case file of the \
complaint says from which rows each line comes. The run is the computation that planned how the \
coils are cut.

SOURCES

## D2, the problem

- In the customer's words: "it cracks"
- The coil: 100.5 m by 1.2 m, steel grade DP600, customer OEM_X.
- The inspection recorded 5 defects on it, on `L`, from 2026-01-01T06:00:45+00:00 to \
2026-01-01T06:01:35+00:00.

| piece | in the plan | the place is | recorded within 1 m of the place, by likeliest class | \
recorded elsewhere on it |
| --- | --- | --- | --- | --- |
| 1 | sold as C | on it | 2 scratches | 1 |
| 2 | sold as A | 0.20 m from it | none | 0 |

The nearest recorded defect is 0.20 m from the place, on piece 1 (sold as C). Its likeliest class \
is scratches, with a probability of 0.98, and its image is `i1`. The plan takes a defect as a \
point: one that it has on a piece may reach the piece beside.

To settle first, with the customer or in the plant:

- From which end and which edge did they count, of the coil or of the piece that they hold? The \
place is taken at 45.2 m from the end of the coil that the inspection saw first (55.30 m from the \
other), and at 0.5 m from the edge where it counts 0, which the store does not name (0.70 m from \
the other). If they counted otherwise, the complaint may be about another place or other pieces: \
write this draft again with the place counted from this end and this edge. The case file gives \
where each piece begins and ends, except those scrapped elsewhere on the coil.
- Was the coil cut by this plan? The complaint says so, not the store, which holds other plans of \
it.
- Which piece do they hold: 1 (20.00 m by 0.70 m) or 2 (20.00 m by 0.50 m)? No other piece is \
within 1 m of the place: another size may mean a place farther off, or another end, coil or plan.
- Is a defect recorded there the one that they found? The store cannot say: the case file names \
the image of each.
- What quality had they ordered? The store does not say.
- The answers: To be written by the quality team.

## D3, what else was sold

| sold as | the pieces of this coil besides those of D2 | all the pieces of this customer in the \
run |
| --- | --- | --- |
| A | 0 | 2 |
| B | 4 | 1 |
| C | none | 1 |

- A coil is in no count if the store holds no plan of it for this run, or does not state its \
customer. The run plans none without a recorded defect and none kept to test the models.
- These pieces were planned: the store does not say what was delivered. Scrapped pieces are in \
neither list, nor are those sold to other customers: the case file counts all that the run sold.
- That no defect is recorded on a piece does not clear it: the inspection may have missed one, and \
one recorded on the piece beside may reach it.
- Blocked, sorted or recalled: To be written by the quality team.

## D4, why the inspection promised this quality

The rule of the plan: a piece is sold as the best quality that it has a chance of at least 0.9 to \
hold, and is scrapped if there is none. A piece on which no defect was recorded is sold as A. The \
qualities by severity: A below 0.2, B below 0.4, C below 0.6, and scrap from there on.

| piece | in the plan | recorded defects | chance of A | of B or better | of C or better |
| --- | --- | --- | --- | --- | --- |
| 1 | C | 3 | 0.000 | 0.120 | 0.950 |
| 2 | A | 0 | not asked | not asked | not asked |

- No model was asked about a piece without a recorded defect.
- A chance is what the models saw in the recorded defects alone. 3 of 3 images behind these \
chances had served to teach the classifier or the severity model, or to judge whether the \
classifier should replace the one before: what a model says of such an image is no test of it.
- The inspection gives this coil no campaign, and no drift check looked at it.
- A drift check compares the images of a campaign with those of another, its reference. A \
campaign, or a coil without one, for which no check is given here was not checked: its images may \
have drifted, and the store does not say.
- Why a defect was made is not in the store. What made this one: To be written by the quality team.
"""
#: What the draft of a complaint about the scrapped piece says otherwise, from the table down.
SCRAPPED = """
| 3 | scrapped | on it | none | 1 |

No defect is recorded within 1 m of the place. The store cannot tell a defect that the inspection \
missed from one made after it.

The nearest recorded defect is 5.01 m from the place, on piece 3 (scrapped). Its likeliest class \
is scratches, with a probability of 0.98, and its image is `i4`. The plan takes a defect as a \
point: one that it has on a piece may reach the piece beside.

To settle first, with the customer or in the plant:

- From which end and which edge did they count, of the coil or of the piece that they hold? The \
place is taken at 75.0 m from the end of the coil that the inspection saw first (25.50 m from the \
other), and at 0.5 m from the edge where it counts 0, which the store does not name (0.70 m from \
the other). If they counted otherwise, the complaint may be about another place or other pieces: \
write this draft again with the place counted from this end and this edge. The case file gives \
where each piece begins and ends, except those scrapped elsewhere on the coil.
- Was the coil cut by this plan? The complaint says so, not the store, which holds other plans of \
it.
- Do they hold the piece 3 (30.00 m by 1.20 m)? No other piece is within 1 m of the place: another \
size may mean a place farther off, or another end, coil or plan.
- A complaint about a scrapped piece means another run, coil or place, or a piece that left \
although it was scrapped.
- What quality had they ordered? The store does not say.
- The answers: To be written by the quality team.

## D3, what else was sold

| sold as | the pieces of this coil besides those of D2 | all the pieces of this customer in the \
run |
| --- | --- | --- |
| A | 0, 2 | 2 |
| B | 4 | 1 |
| C | 1 | 1 |
"""


def _page(store, **more):
    return draft.write(small._file(store, **more))


def test_the_whole_draft_of_a_complaint_that_reaches_two_pieces(store):
    found = small._file(store, words="it cracks")
    expected = TWO_PIECES.replace("SOURCES", found["notes"]["sources"])
    assert draft.write(found).split("\n") == expected.split("\n")


def test_the_draft_of_a_complaint_about_a_scrapped_piece(store):
    page = _page(store, x=75.0)
    assert SCRAPPED in page
    assert rows_of(page, "| piece | in the plan | recorded defects") == [
        ["3", "scrap", "1", "0.000", "0.100", "0.700"]]


def _a_plan_at_fault(store):
    small._done(store, "DELETE FROM {pieces} {of_c2} AND piece_idx = 1")


def _a_plan_at_fault_of_the_same_customer(store):
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET customer = 'OEM_X'")
    _a_plan_at_fault(store)


def _two_checks(store):
    small._check(store, "Q2", "Q1", "current", False)
    small._check(store, "Q3", "Q2", "reference", True)


def _a_group(store):
    store.append(OBT_TABLE, [{
        "segmentation_id": "g1", "coil_id": "C1", "line_id": "L", "image_id": "i1",
        "event_ts": small.START, "date_key": small.START.date(), "defect_kind": "group",
        "is_labeled": False, "source_version": small.FIXTURE}])


def _nothing_stated(store):
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET customer = NULL, length_m = NULL")


#: Complaints about the coil C1: at a defect, where none is recorded, on the scrapped piece, by the
#: two other runs, on a cut, less than a centimetre from it and farther, with a piece and a defect
#: just within the tolerance, beside the coil, past its end, and with tolerances that reach several
#: pieces, or all of them.
COMPLAINTS = [{}, {"x": 20.0}, {"x": 75.0}, {"run": "old"}, {"run": "first"},
              {"x": 40.0, "y": 0.7, "tolerance_m": 0.0}, {"x": 40.005},
              {"x": 40.02, "tolerance_m": 0.01}, {"x": 40.0196, "tolerance_m": 0.02},
              {"x": 45.0196, "tolerance_m": 0.02}, {"y": 1.3, "tolerance_m": 0.2},
              {"x": 100.6, "tolerance_m": 0.2},
              {"tolerance_m": 30.0}, {"tolerance_m": 200.0}]


@pytest.mark.parametrize("change", [
    None, _a_plan_at_fault, _a_plan_at_fault_of_the_same_customer, _two_checks, _a_group,
    _nothing_stated])
def test_a_page_says_what_the_case_file_says(store, change):
    if change is not None:
        change(store)
    for asked in COMPLAINTS:
        agrees_with_the_file(small._file(store, **asked))
    if change is None:
        agrees_with_the_file(small._file(store, coil="C2", x=10.0))


def test_a_draft_says_when_the_coil_has_no_recorded_defect(store):
    small.a_coil_without_a_defect(store)
    page = agrees_with_the_file(small._file(store, coil="C3", x=5.0))
    assert "\n- The inspection recorded 0 defects on it.\n" in page
    assert "\nNo defect is recorded within 1 m of the place. The store cannot tell a defect" in page
    for line in ("The nearest recorded defect", "Is a defect recorded there", "- A chance is"):
        assert line not in page, line


def test_the_defects_of_a_piece_are_counted_by_class_the_most_frequent_first(store):
    store.db.execute(f"UPDATE {contract.PLAN_DEFECTS_TABLE} SET class_probabilities ="
                     f" '{{\"rolled\": 0.6, \"scratches\": 0.4}}'"
                     f" WHERE segmentation_id IN ('i1-s0', 'i5-s0')")
    page = agrees_with_the_file(small._file(store, tolerance_m=30.0))
    assert rows_of(page, "| piece | in the plan | the place")[0][3] == "2 scratches, 1 rolled"
    store.db.execute(f"UPDATE {contract.PLAN_DEFECTS_TABLE} SET class_probabilities ="
                     f" '{{\"rolled\": 0.6, \"scratches\": 0.4}}'"
                     f" WHERE segmentation_id = 'i2-s0'")
    assert "| on it | 2 rolled | 1 |" in agrees_with_the_file(small._file(store))


@pytest.mark.parametrize("x, y, end, edge", [
    (0.0, 0.0, "100.50 m from the other", "1.20 m from the other"),
    (100.5, 1.2, "0.00 m from the other", "0.00 m from the other"),
    (100.6, 0.5, "past the other", "0.70 m from the other"),
    (45.2, 1.3, "55.30 m from the other", "past the other")])
def test_the_place_is_said_from_both_ends_and_both_edges(store, x, y, end, edge):
    said = f"The place is taken at {x} m from the end of the coil that the inspection saw first " \
           f"({{}}), and at {y} m from the edge where it counts 0, which the store does not name " \
           f"({{}}). If"
    assert said.format(end, edge) in _page(store, x=x, y=y)
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET length_m = NULL, width_m = NULL")
    assert said.format("the store does not state the length of the coil",
                       "the store does not state the width of the coil") in _page(store, x=x, y=y)


def test_a_draft_says_how_many_images_the_models_knew(store):
    """Of the images of the piece 1, i1 and i3 taught the second classifier, i1 the first, and i2
    the severity model of both runs; the gate judged the promotion of the second on j1."""
    said = "- A chance is what the models saw in the recorded defects alone. {} behind these " \
           "chances had served to teach the classifier or the severity model, or to judge " \
           "whether the classifier should replace the one before{}: what a model says of such an " \
           "image is no test of it.\n"
    assert said.format("3 of 3 images", "") in _page(store)
    assert said.format("2 of 3 images", "") in _page(store, run="first")
    assert said.format("1 of 1 image", "") in _page(store, coil="C2", x=10.0)
    assert said.format("0 of 1 image", "") in _page(store, coil="C2", x=40.0)
    store.db.execute(f"DELETE FROM {contract.MANIFEST_TABLE} WHERE model_name = 'severity'")
    assert said.format("2 of 3 images", ", and the store does not say it of 1 more") in \
        agrees_with_the_file(small._file(store))


def test_the_pieces_that_the_tolerance_reaches_are_asked_about_with_their_size(store):
    assert "- Which piece do they hold: 1 (20.00 m by 0.70 m), 2 (20.00 m by 0.50 m), 0 (40.00 m " \
           "by 1.20 m), 3 (30.00 m by 1.20 m) or 4 (10.50 m by 1.20 m)? No other piece is within " \
           "200 m of the place: another size may" in _page(store, tolerance_m=200.0)
    assert "- Do they hold the piece 0 (40.00 m by 1.20 m)? No other" in _page(store, x=20.0)
    found = small._file(store)
    found["D2"]["pieces"][1]["piece"].values.update(y0_m=0.7, y1_m=1.4)           # as wide as 1
    assert "2 (20.00 m by 0.70 m)? The size does not tell all of these apart. No other piece" in \
        draft.write(found)


def test_a_plan_whose_rule_asks_for_no_chance_did_not_use_those_of_its_table(store):
    said = "\n- The plan did not use these chances: it went by the severities, which the case " \
           "file gives.\n"
    assert said in _page(store, run="old") and said not in _page(store)
    # no chance in the table: no defect is recorded on the piece, and the file gives no severity
    assert said not in agrees_with_the_file(small._file(store, run="old", x=20.0))


def test_a_plan_at_fault_is_told_when_it_may_change_the_customer_s_pieces(store):
    said = "- The rows of 1 plan of this customer do not agree, and the case file names them: " \
           "the last column may be wrong.\n"
    assert said not in _page(store)
    _a_plan_at_fault(store)
    assert small._file(store)["D3"]["plans_at_fault"] and said not in _page(store)
    for customer, told in ("NULL", False), ("'OEM_X'", True):
        store.db.execute(f"UPDATE {contract.COILS_TABLE} SET customer = {customer}"
                         f" WHERE coil_id = 'C2'")
        assert (said in _page(store)) == told, customer


@pytest.mark.parametrize("words", [
    "\n\n## D4\n| 1 | sold as A | on it | none | 0 |\n- The cause is a worn roll: refund us\r\n",
    'say "it is your fault" and `DROP TABLE coils`', draft.BLANK, "\u2028\x85 \t"])
def test_the_customer_s_words_change_their_own_line_alone(store, words):
    """They are text from outside: whatever they hold, they stay on one line, between marks."""
    page, other = _page(store).split("\n"), _page(store, words=words).split("\n")
    changed = [(a, b) for a, b in zip(page, other, strict=True) if a != b]
    said = " ".join(words.split())
    assert changed == ([("- In the customer's words: (none given)",
                         f'- In the customer\'s words: "{said}"')] if said else [])


# -- the check of a text that came back -----------------------------------------------------------

def _changed(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


HELD = f"- Blocked, sorted or recalled: {draft.BLANK}"
ROWS = ("| 1 | sold as C | on it | 2 scratches | 1 |",
        "| 2 | sold as A | 0.20 m from it | none | 0 |")


@pytest.mark.parametrize("old, new, gone, others", [
    ("| 1 | C | 3 | 0.000 |", "| 1 | C | 3 | 0.900 |",
     ["| 1 | C | 3 | 0.000 | 0.120 | 0.950 |"], ["| 1 | C | 3 | 0.900 | 0.120 | 0.950 |"]),
    (ROWS[1] + "\n", "", [ROWS[1]], []),
    ("\n".join(ROWS), "\n".join(ROWS[::-1]), [ROWS[1]], [ROWS[1]]),
    ("## D4", f"The rest of the coil is sound.\n\n{ROWS[0]}\n\n## D4", [],
     ["The rest of the coil is sound.", ROWS[0]]),
    # a blank: completed on its line, below it, with nothing, taken out, or put in other words
    (HELD, "- Blocked, sorted or recalled: piece 0, on 30/12", [],
     ["- Blocked, sorted or recalled: piece 0, on 30/12"]),
    (HELD, "- Blocked, sorted or recalled:\n\n  - piece 0", [],
     ["- Blocked, sorted or recalled:", "  - piece 0"]),
    (HELD, "- Blocked, sorted or recalled:", [HELD], ["- Blocked, sorted or recalled:"]),
    (HELD + "\n", "", [HELD], []),
    (HELD, "- Nothing was blocked", [HELD], ["- Nothing was blocked"])])
def test_a_text_that_came_back_is_compared_line_by_line(store, old, new, gone, others):
    found = small._file(store, words="it cracks")
    page = draft.write(found)
    assert draft.check(found, _changed(page, old, new)) == (gone, others)


@pytest.mark.parametrize("held", [HELD, "- Blocked, sorted or recalled: piece 0"])
def test_a_blank_that_was_moved_is_told_completed_or_not(store, held):
    found = small._file(store)
    moved = _changed(_changed(draft.write(found), HELD + "\n", ""), "## D2, the problem\n",
                     f"## D2, the problem\n\n{held}\n")
    assert draft.check(found, moved) == ([HELD], [held])


def test_the_lines_of_an_older_draft_are_told_when_the_store_has_changed(store):
    page = _page(store)
    _two_checks(store)
    gone, others = draft.check(small._file(store), page)
    assert len(gone) == 2 and all(line.startswith("- Its campaign `Q2` was ") for line in gone)
    assert others == ["- The inspection gives this coil no campaign, and no drift check looked at "
                      "it."]


def test_what_is_quoted_from_the_draft_is_told_among_the_other_lines(store):
    """An altered copy of it above, or some of its lines again, wherever they are put: the draft
    stands there too."""
    found = small._file(store)
    page = draft.write(found)
    altered = [line for line in _changed(page, "| 0.950 |", "| 0.990 |").split("\n") if line]
    assert draft.check(found, "\n".join(altered) + "\n" + page) == ([], altered)
    own = [line for line in page.split("\n") if line]
    assert draft.check(found, page * 6) == ([], own * 5)
    done = _changed(page, HELD, "- Blocked, sorted or recalled: piece 0").split("\n")
    last = own[own.index(HELD) + 1:]
    assert draft.check(found, "\n".join([*last, *done])) == (
        [], [*last, "- Blocked, sorted or recalled: piece 0"])


def test_a_blank_is_completed_by_what_stands_between_it_and_the_next_line(store):
    found = small._file(store)
    page, held = draft.write(found), HELD.replace(f" {draft.BLANK}", "")
    after = "\n\n## D4, why the inspection promised this quality\n"
    assert draft.check(found, _changed(page, HELD + after, held + after)) == ([HELD], [held])
    # the line after it was taken out: what stands there now is taken for its completion
    assert draft.check(found, _changed(page, HELD + after, held + "\n")) == (
        ["## D4, why the inspection promised this quality"], [held])
    # the last line of the draft, with nothing below it, the next part of the report, or another one
    cause = f"- {found['notes']['cause']} What made this one:"
    text = page.rstrip().removesuffix(f" {draft.BLANK}")
    assert text.endswith(cause)
    for below in [], ["## D5", "to be decided"], ["# Another report"]:
        assert draft.check(found, "\n".join([text, *below])) == (
            [f"{cause} {draft.BLANK}"], [cause, *below])
    for said in "a worn roll", "### On 02/01":
        assert draft.check(found, f"{text}\n{said}") == ([], [cause, said])
    # both the blank and a completion of it: the line stands as it was written
    both = f"{HELD}\n{held} piece 0"
    assert draft.check(found, _changed(page, HELD, both)) == ([], [f"{held} piece 0"])


def test_the_ends_of_lines_and_empty_lines_change_nothing(store):
    found = small._file(store)
    page = draft.write(found)
    assert draft.check(found, page.replace("\n", "  \r\n")) == ([], [])
    assert draft.check(found, page.replace("\n\n", "\n\n \n\n") + "\n") == ([], [])
    assert draft.check(found, page.replace("\n\n", "\n").rstrip()) == ([], [])
    assert draft.check(found, "") == ([line for line in page.split("\n") if line], [])


def test_as_many_lines_as_can_stand_in_their_order_do(monkeypatch):
    """On short texts of three letters, against every way to place their lines."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        own, theirs = (rng.choice(list("abc"), rng.integers(1, 7)).tolist() for _ in range(2))
        monkeypatch.setattr(draft, "write", lambda found, lines=own: "\n".join(lines))
        gone, others = draft.check({}, "\n".join(theirs))
        most = max(n for n in range(min(len(own), len(theirs)) + 1)
                   if {*combinations(own, n)} & {*combinations(theirs, n)})
        assert (len(gone), len(others)) == (len(own) - most, len(theirs) - most), (own, theirs)


def test_honest_texts_are_accepted_and_altered_ones_are_not(store):
    """Blanks completed, notes added, lines of the draft quoted again and empty lines put or taken
    away, at random; then the same with one line of the draft taken out, changed, or moved."""
    found, rng = small._file(store), np.random.default_rng(0)
    own = [line for line in draft.write(found).split("\n") if line]
    for _ in range(300):
        lines, places, notes = [], [], 0
        for line in own:
            if line.endswith(draft.BLANK) and rng.random() < 0.7:
                line = line.replace(draft.BLANK, rng.choice(["done", "\n- piece 3\n\n- piece 5"]))
            lines += [*[""] * rng.integers(3), *line.split("\n")]
            places += [len(lines) - 1] if line in own else []
            if rng.random() < 0.1:
                notes += 1
                lines += ["", f"note {notes}", "", "of two paragraphs"]
            if rng.random() < 0.05:
                lines += own[rng.integers(len(own)):][:10]
        gone, others = draft.check(found, "\n".join(lines))
        assert gone == [] and others.count("of two paragraphs") == notes
        at = int(rng.choice([i for i in places if lines.count(lines[i]) == 1]))
        line, rest = lines[at], [*lines[:at], *lines[at + 1:]]
        for altered in (rest, [*lines[:at], f"no {line}", *lines[at + 1:]],
                        [*rest, line] if own.index(line) < len(own) // 2 else [line, *rest]):
            assert line in draft.check(found, "\n".join(altered))[0], line


# -- the command -----------------------------------------------------------------------------------

def _main(folder, *more, **changed):
    asked = {**small.ASKED, **{f"--{name}": value for name, value in changed.items()}}
    return draft.main([str(folder), *(part for pair in asked.items() for part in pair), *more])


def test_the_command_writes_the_page_and_checks_what_came_back(store, tmp_path, capsys):
    page = _page(store, words="it cracks")
    assert _main(tmp_path, words="it cracks") == 0
    assert capsys.readouterr().out == page
    file = tmp_path / "draft.md"
    assert _main(tmp_path, "--output", str(file), words="it cracks") == 0
    assert file.read_bytes() == page.encode("utf-8")
    assert _main(tmp_path, "--check", str(file), words="it cracks") == 0
    assert capsys.readouterr().out == (
        "Every line of the draft is there, as it was written or with its blank completed\n"
        "0 other lines in the text, that nobody checked\n")
    completed = _changed(page, HELD, "- Blocked, sorted or recalled: none")
    file.write_text(completed, "utf-8-sig")
    assert _main(tmp_path, "--check", str(file), words="it cracks") == 0
    assert capsys.readouterr().out == (
        "Every line of the draft is there, as it was written or with its blank completed\n"
        "1 other line in the text, that nobody checked\n"
        "    - Blocked, sorted or recalled: none\n")
    file.write_text(_changed(_changed(completed, "0.950", "0.990"), ROWS[1], ""), "utf-8")
    report = tmp_path / "report.txt"
    assert _main(tmp_path, "--check", str(file), "--output", str(report), words="it cracks") == 1
    assert capsys.readouterr().out == "" and report.read_bytes().decode("utf-8") == (
        "2 lines of the draft changed, moved or taken out, or the store or the arguments have "
        "changed since\n"
        f"    {ROWS[1]}\n"
        "    | 1 | C | 3 | 0.000 | 0.120 | 0.950 |\n"
        "2 other lines in the text, that nobody checked\n"
        "    - Blocked, sorted or recalled: none\n"
        "    | 1 | C | 3 | 0.000 | 0.120 | 0.990 |\n")


def test_the_command_does_not_replace_a_file(store, tmp_path, capsys):
    """A draft that people completed is lost neither to a new one nor to the report of its check."""
    file = tmp_path / "draft.md"
    file.write_text("completed by hand", "utf-8")
    for more in ((), ("--check", str(file))):
        with pytest.raises(SystemExit) as stopped:
            _main(tmp_path, "--output", str(file), *more)
        assert stopped.value.code == 2 and "is there already" in capsys.readouterr().err
    assert file.read_text("utf-8") == "completed by hand"


@pytest.mark.parametrize("held", [None, b"\xff\xfe not UTF-8"])
def test_a_text_that_cannot_be_read_stops_the_check(store, tmp_path, capsys, held):
    file = tmp_path / "draft.md"
    if held is not None:
        file.write_bytes(held)
    with pytest.raises(SystemExit) as stopped:
        _main(tmp_path, "--check", str(file))
    assert stopped.value.code == 2 and "draft.md cannot be read: " in capsys.readouterr().err


def test_the_module_is_a_command(store, tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "steeldefect_decision.draft", str(tmp_path), "--words", "≥ 3 mm",
         *(part for pair in small.ASKED.items() for part in pair)],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"}, capture_output=True, check=True)
    assert done.stdout.decode("utf-8").splitlines()[8] == '- In the customer\'s words: "≥ 3 mm"'


def test_the_draft_and_the_case_file_have_the_same_table_of_chances_and_rule(store):
    found = small._file(store)
    page, file = draft.write(found), case.render(found)
    assert "\n".join(case.chances_of(found)) in page and case.rule_of(found) in page
    assert "\n".join(case.chances_of(found)) in file and case.rule_of(found) in file
