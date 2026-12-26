"""Where the files of the NEU runs moved on 26/12/2026, and the proof that only their paths changed.

The runs on NEU-DET recorded the SHA-256 of their code by path, and their pre-registered
protocols cite files by path. The migration moved those files out of the repository root and
out of the packages: the runners to ``experiments/neu/``, their records to ``results/neu/`` (the
calibration records to ``results/neu/checks/``), the protocols to ``docs/protocols/`` and the
simulator's declaration to ``docs/simulator.md``. ``docs/provenance/moves.json`` lists every
moved file, its kind and its SHA-256 before and after, and every line the migration changed in
a runner.

- A runner's new text is its old text with one rule applied (:func:`rewrite`), its ``HERE``
  line pointed at the repository root, and the declared lines of :data:`DECLARED`; one line,
  :data:`EXEMPT`, keeps a recorded value. :func:`migrate` replays that and :func:`undo`
  reverses it, so the digest a record holds for a runner is checked against today's file
  without the git history (:func:`expected_digest`, :func:`lookup`).
- A record (``outputs_*.json``) moved with its bytes unchanged; ``regenerable`` marks the one
  record that may be written again (the exploratory H5-by-group summary).
- A document moved with its bytes unchanged; dated notes may follow below its notes mark,
  the text above it stays as registered (:func:`document_problems`). ``bytes_before`` and
  ``mark_before`` give its length at the move and whether it had its mark.

Files that a record hashes and that did not move were left byte for byte as they were, even
where their text cites an old path: ``moves.json`` lists them under ``stale_references``.
``tests/test_provenance.py`` checks all of it; ``python -m steeldefect_platform.provenance``
runs the checks that need no git history.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVES_FILE = "docs/provenance/moves.json"
KINDS = ("runner", "record", "document")

#: The latency files' name prefix: the runner adds the platform to it.
PREFIXES = {"outputs_serving_latency_": "results/neu/outputs_serving_latency_"}
#: Every runner's ``HERE``: the folder that held it, then the repository root two folders up.
HERE_BEFORE = "HERE = os.path.dirname(os.path.abspath(__file__))"
HERE_AFTER = "HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))"
#: Lines the rule does not produce, by runner (new path) and reason: their old and new text.
DECLARED = {
    "experiments/neu/run_perception_neu_groups.py": {
        # groups.FROZEN names H5's summary by its old path, and groups.py stays as it was (H8's
        # calibration records its digest): the frozen-file check opens the summary where it is.
        "frozen-map": ('        path = os.path.join(HERE, *name.split("/"))',
                       '        path = H5_SUMMARY if name == "outputs_perception_neu_summary.json" '
                       'else os.path.join(HERE, *name.split("/"))'),
    },
}
#: Lines that keep an old path, by runner: a value written into a record, not a file opened.
EXEMPT = {
    # neu_manifest.json records where the simulator's rule was declared; H6, H8 and the pilot
    # record that file's SHA-256, which a rebuild must give again.
    "experiments/neu/run_simulator_neu.py": (
        '        "declared_in": "steeldefect_simulator/SIMULATOR.md", "seed": coils.SEED,',),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def full_path(path: str) -> str:
    """The absolute path of a repository-relative ``path`` (``/`` separators)."""
    return os.path.join(ROOT, *path.split("/"))


def read_bytes(path: str) -> bytes:
    with open(full_path(path), "rb") as fh:
        return fh.read()


@functools.lru_cache(maxsize=None)
def manifest() -> dict:
    with open(full_path(MOVES_FILE), encoding="utf-8") as fh:
        return json.load(fh)


def entries() -> List[dict]:
    return manifest()["files"]


@functools.lru_cache(maxsize=None)
def _index() -> Tuple[Dict[str, dict], Dict[str, dict]]:
    return ({e["old"]: e for e in entries()}, {e["new"]: e for e in entries()})


def entry(path: str):
    """The moved file's entry, by its old or its new path; None for a file that did not move."""
    old, new = _index()
    return old.get(path) or new.get(path)


def current_path(path: str) -> str:
    """Where the file a record names as ``path`` is now (``path`` itself if it did not move)."""
    found = entry(path)
    return found["new"] if found else path


def translate_keys(mapping: Mapping[str, object]) -> Dict[str, object]:
    """A record's path-keyed mapping, keyed by where the files are now."""
    return {current_path(key): value for key, value in mapping.items()}


# -- the rule ----------------------------------------------------------------------------------

def _rules(pairs: Sequence[Tuple[str, str]]):
    olds = sorted((old for old, _ in pairs), key=len, reverse=True)
    whole = re.compile(r"(?<![\w/.-])(" + "|".join(map(re.escape, olds)) + r")(?![\w-])")
    joins = []
    for old, new in pairs:
        parts = old.split("/")
        if len(parts) == 2:     # a document in a package: "package", "NAME.md"
            rx = re.compile("([\"'])" + re.escape(parts[0]) + r"\1(\s*,\s*)\1"
                            + re.escape(parts[1]) + r"\1")
            joins.append((rx, new.split("/")))
    prefix = re.compile(r"(?<![\w/.-])(" + "|".join(map(re.escape, PREFIXES)) + ")")
    return whole, joins, prefix


def rewrite(text: str, pairs: Sequence[Tuple[str, str]]) -> str:
    """The migration's rule on ``text``, for the moves ``pairs`` (old path, new path).

    - An old path written as one string, not inside a longer name or path, becomes the new path:
      ``run_x.py``, ``outputs_x.json``, ``steeldefect_loop/PROTOCOL_H6.md``.
    - An old document path written as two consecutive string literals, ``"steeldefect_loop",
      "PROTOCOL_H6.md"``, becomes the new path's components; the whitespace before the last
      component is kept, so no line is added.
    - The latency files' prefix ``outputs_serving_latency_`` gains its folder.

    A new path is never matched again, so the rule changes nothing the second time."""
    mapping = dict(pairs)
    whole, joins, prefix = _rules(pairs)
    text = whole.sub(lambda m: mapping[m.group(1)], text)
    for rx, parts in joins:
        def repl(m, parts=parts):
            q, sep = m.group(1), m.group(2)
            head = f"{q}, {q}".join(parts[:-1])
            return f"{q}{head}{q}{sep}{q}{parts[-1]}{q}"
        text = rx.sub(repl, text)
    return prefix.sub(lambda m: PREFIXES[m.group(1)], text)


def pairs() -> List[Tuple[str, str]]:
    return [(e["old"], e["new"]) for e in entries()]


def _lines(data: bytes) -> List[str]:
    return data.decode("utf-8").split("\n")


def migrate(base: bytes, new: str, moves: Sequence[Tuple[str, str]]) -> bytes:
    """The runner's text after the migration: the rule on ``base`` (its text before), its
    ``HERE`` line, its declared lines, and its exempted lines as they were."""
    before = _lines(base)
    after = rewrite(base.decode("utf-8"), moves).split("\n")
    if len(after) != len(before):
        raise ValueError(f"{new}: the rule changed the number of lines")
    if before.count(HERE_BEFORE) != 1:
        raise ValueError(f"{new}: {HERE_BEFORE!r} is not there exactly once")
    after[before.index(HERE_BEFORE)] = HERE_AFTER
    for old_line, new_line in DECLARED.get(new, {}).values():
        if before.count(old_line) != 1:
            raise ValueError(f"{new}: the declared line {old_line!r} is not there exactly once")
        after[before.index(old_line)] = new_line
    for line in EXEMPT.get(new, ()):
        if before.count(line) != 1:
            raise ValueError(f"{new}: the exempted line {line!r} is not there exactly once")
        after[before.index(line)] = line
    return "\n".join(after).encode("utf-8")


def edits(base: bytes, after: bytes) -> List[dict]:
    """The lines ``after`` changed in ``base``, numbered from 1 (same number of lines)."""
    before, now = _lines(base), _lines(after)
    if len(before) != len(now):
        raise ValueError("the migration changed the number of lines")
    return [{"line": i + 1, "before": b, "after": a}
            for i, (b, a) in enumerate(zip(before, now)) if b != a]


def undo(current: bytes, found: Mapping) -> bytes:
    """A runner's text before the migration, from its text now and its entry's edits."""
    lines = _lines(current)
    for edit in found["edits"]:
        i = edit["line"] - 1
        if i >= len(lines) or lines[i] != edit["after"]:
            raise ValueError(f"{found['new']}, line {edit['line']}: not the migration's text")
        lines[i] = edit["before"]
    return "\n".join(lines).encode("utf-8")


def expected_digest(key: str) -> str:
    """The SHA-256 a record should hold for the file it names ``key``, if that file has not
    changed since. A record written before the migration names a moved file by its old path:
    a runner's text now, with the migration undone, or any other moved file as it is. A record
    written after it names the file where it is."""
    found = _index()[0].get(key)
    if found is None:
        return sha256_bytes(read_bytes(key))
    data = read_bytes(found["new"])
    if found["kind"] == "runner":
        data = undo(data, found)
    elif found["kind"] == "document":
        data = data[:found["bytes_before"]]     # without the notes added after the move
    return sha256_bytes(data)


def lookup(mapping: Mapping[str, object], path: str) -> Tuple[str, object]:
    """The key and value under which a record's path-keyed ``mapping`` holds the file now at
    ``path``: its own path, or the old one in a record written before the migration."""
    found = entry(path)
    for key in (path, found["old"] if found else None):
        if key is not None and key in mapping:
            return key, mapping[key]
    raise KeyError(path)


# -- the checks ---------------------------------------------------------------------------------

def runner_problems(found: Mapping, current: bytes) -> List[str]:
    """What is wrong with a moved runner as it is now: its edits undone must give the digest
    before, and the migration replayed on that must give it back."""
    try:
        base = undo(current, found)
    except ValueError as err:
        return [str(err)]
    out = []
    if sha256_bytes(base) != found["sha256_before"]:
        out.append(f"{found['new']}: with the migration undone, not the file it moved")
    elif migrate(base, found["new"], pairs()) != current:
        out.append(f"{found['new']}: not the migration's rule on the file it moved")
    return out


def document_problems(found: Mapping, current: bytes) -> List[str]:
    """A moved document keeps its text before, byte for byte; what follows it opens with the
    notes mark once (the documents that had none gain it), and the mark is never repeated."""
    size, mark = found["bytes_before"], found["mark"].encode("utf-8")
    out = []
    if sha256_bytes(current[:size]) != found["sha256_before"]:
        out.append(f"{found['new']}: its text before the migration changed")
    if current.count(mark) != (1 if found["mark_before"] or len(current) > size else 0):
        out.append(f"{found['new']}: the mark {found['mark']!r} is not there once")
    if not found["mark_before"] and len(current) > size and not current[size:].startswith(mark):
        out.append(f"{found['new']}: what follows its text does not open with the mark")
    return out


def problems(paths: Iterable[str] = ()) -> List[str]:
    """Every problem of the moved files as they are now (all of them, or those of ``paths``).

    A runner changed after the migration is not judged here: the migration's own commit is
    (:func:`history_problems`), and the tests that freeze a runner say whether it may change."""
    wanted = set(paths)
    out = []
    for found in entries():
        if wanted and found["new"] not in wanted:
            continue
        if not os.path.exists(full_path(found["new"])):
            out.append(f"{found['new']} is absent")
            continue
        current = read_bytes(found["new"])
        if found["kind"] == "runner":
            if sha256_bytes(current) == found["sha256_after"]:
                out += runner_problems(found, current)
        elif found["kind"] == "document":
            out += document_problems(found, current)
        elif not found.get("regenerable") and sha256_bytes(current) != found["sha256_before"]:
            out.append(f"{found['new']}: the record changed")
        if os.path.exists(full_path(found["old"])):
            out.append(f"{found['old']} exists again")
    return out


#: Why the history check would fail after a squash or a rebase of the move's pull request.
MERGED_HOW = ("the move's pull request is merged with a merge commit, never squashed, and rebased "
              "only while main is still the base")


def migration_commit(git) -> str:
    """The commit that added ``moves.json``: the migration's own commit. ``git(*args)`` runs
    git in the repository and gives its output as bytes."""
    found = git("log", "--diff-filter=A", "--format=%H", "--", MOVES_FILE).decode("ascii").split()
    if len(found) != 1:
        raise ValueError(f"{len(found)} commits added {MOVES_FILE}, not one")
    return found[0]


def history_problems(git) -> List[str]:
    """What the migration's commit did beyond ``moves.json``, from the git history: its parent
    is the base; it deleted the old paths and added the new ones and ``moves.json``, and it
    changed or added only the files the manifest lists (``edited_in_place``, ``added``); every
    file it moved had the digest before, and its new bytes are the rule's (runners) or the old
    ones."""
    base = manifest()["base"]
    commit = migration_commit(git)
    out = []
    parent = git("rev-parse", f"{commit}^").decode("ascii").strip()
    if parent != base:
        out.append(f"the migration's commit {commit[:12]} follows {parent[:12]}, not the base "
                   f"({MERGED_HOW})")
    lines = git("diff", "--name-status", "--no-renames", base, commit).decode("utf-8").splitlines()
    found = {tuple(line.split("\t")) for line in lines}
    expected = ({("D", e["old"]) for e in entries()} | {("A", e["new"]) for e in entries()}
                | {("A", MOVES_FILE)}
                | {("M", e["path"]) for e in manifest()["edited_in_place"]}
                | {("A", e["path"]) for e in manifest().get("added", [])})
    if found != expected:
        out.append(f"the migration's commit differs from moves.json: {sorted(found ^ expected)} "
                   f"({MERGED_HOW})")
    moves = pairs()
    for found_entry in entries():
        before = git("show", f"{base}:{found_entry['old']}")
        after = git("show", f"{commit}:{found_entry['new']}")
        name = found_entry["new"]
        if sha256_bytes(before) != found_entry["sha256_before"]:
            out.append(f"{name}: the base's file has another digest")
        if found_entry["kind"] != "runner":
            if after != before:
                out.append(f"{name}: moved with other bytes")
            continue
        if migrate(before, name, moves) != after:
            out.append(f"{name}: not the rule's text")
        elif (sha256_bytes(after) != found_entry["sha256_after"]
              or edits(before, after) != found_entry["edits"]):
            out.append(f"{name}: moves.json does not give the migration's edits")
    return out


def main() -> int:
    found = problems()
    for line in found:
        print(line)
    later = [e["new"] for e in entries() if e["kind"] == "runner"
             and os.path.exists(full_path(e["new"]))
             and sha256_bytes(read_bytes(e["new"])) != e["sha256_after"]]
    for name in later:
        print(f"{name}: changed after the move, which only the git history proves")
    print(f"{len(entries())} moved files, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
