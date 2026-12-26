"""The migration of 26/12/2026 (``docs/provenance/moves.json``, ``steeldefect_platform.provenance``):
the moved files are where it says, with the bytes it says; each runner's text is the rule's on
the text it had; the records hold the digests the moved files had; the migration's commit
changed nothing else; the runners and the checks still import. The rule itself is checked on
texts written here."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from steeldefect_platform import provenance

ROOT = Path(provenance.ROOT)
MOVES = provenance.manifest()
#: Moves on names made up here, for the rule's own tests.
PAIRS = [("run_a.py", "experiments/neu/run_a.py"),
         ("outputs_a_summary.json", "results/neu/outputs_a_summary.json"),
         ("pkg/PROTOCOL_A.md", "docs/protocols/a.md"), ("pkg/NOTE.md", "docs/note.md")]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                          check=True).stdout


def _has_history() -> bool:
    try:
        _git("cat-file", "-e", MOVES["base"] + "^{commit}")
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def _digests(obj):
    """Every (key, value) of a record whose value is a SHA-256."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                yield key, value
            yield from _digests(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _digests(value)


# ---- the manifest and the files as they are ---------------------------------------------------

def test_the_manifest_lists_each_move_once_by_repository_paths():
    files = MOVES["files"]
    assert re.fullmatch(r"[0-9a-f]{40}", MOVES["base"])
    olds, news = [e["old"] for e in files], [e["new"] for e in files]
    assert len(set(olds)) == len(set(news)) == len(files)
    assert {k: sum(e["kind"] == k for e in files) for k in provenance.KINDS} == {
        "runner": 11, "record": 16, "document": 8}
    folders = {"runner": ("experiments/neu/",), "record": ("results/neu/",),
               "document": ("docs/protocols/", "docs/simulator.md")}
    for e in files:
        for path in (e["old"], e["new"]):
            assert "\\" not in path and ":" not in path and not path.startswith("/"), path
            assert ".." not in path.split("/"), path
        assert e["new"].startswith(folders[e["kind"]]), e["new"]
        if e["kind"] != "document":         # runners and records keep their names
            assert e["new"].rsplit("/", 1)[1] == e["old"], e["new"]
    for e in MOVES["edited_in_place"] + MOVES["added"] + MOVES["stale_references"]:
        assert provenance.entry(e["path"]) is None and (ROOT / e["path"]).is_file(), e["path"]


def test_the_moved_files_are_the_migration_s():
    assert provenance.problems() == []


def test_every_record_holds_the_digests_the_moved_files_had():
    checked = 0
    for path in sorted((ROOT / "results").rglob("*.json")):
        for key, value in _digests(json.loads(path.read_text(encoding="utf-8"))):
            found = provenance.entry(key)
            if found is not None and key == found["old"]:
                assert value == found["sha256_before"], (path.name, key)
                checked += 1
    assert checked > 0


def test_a_record_s_key_finds_today_s_file_and_its_digest():
    found = provenance.entry("run_loop_h6_neu.py")
    assert found is provenance.entry("experiments/neu/run_loop_h6_neu.py")
    assert provenance.current_path("run_loop_h6_neu.py") == "experiments/neu/run_loop_h6_neu.py"
    assert provenance.current_path("steeldefect_loop/h6.py") == "steeldefect_loop/h6.py"
    # a record written before the migration holds the digest the runner had then; one written
    # after names it where it is
    assert provenance.expected_digest("run_loop_h6_neu.py") == found["sha256_before"]
    assert provenance.expected_digest(found["new"]) == found["sha256_after"]
    # a protocol as it was at the move, without the notes added since
    protocol = provenance.entry("steeldefect_loop/PROTOCOL_H6.md")
    assert provenance.expected_digest(protocol["old"]) == protocol["sha256_before"]
    assert provenance.lookup({"run_loop_h6_neu.py": 1}, found["new"]) == ("run_loop_h6_neu.py", 1)
    assert provenance.lookup({found["new"]: 2, "run_loop_h6_neu.py": 1}, found["new"]) == (
        found["new"], 2)
    with pytest.raises(KeyError):
        provenance.lookup({}, found["new"])
    assert provenance.translate_keys({"outputs_loop_h6_neu_summary.json": 3, "a/b.py": 4}) == {
        "results/neu/outputs_loop_h6_neu_summary.json": 3, "a/b.py": 4}


def test_the_migration_s_commit_changed_only_what_the_manifest_declares():
    if not _has_history():
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail("the CI checks out the whole history (fetch-depth: 0) for this test")
        pytest.skip("this checkout has no git history")
    assert provenance.history_problems(_git) == []


def test_no_module_imports_the_runners_folder_as_a_package():
    try:
        files = _git("ls-files", "-z", "--", "*.py").decode("utf-8").split("\0")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("this checkout has no git history")
    for name in filter(None, files):
        for node in ast.walk(ast.parse((ROOT / name).read_text(encoding="utf-8"))):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            # experiments.neu.run_x would be a second copy of run_x, with its own Stop class
            assert not any(m.split(".")[0] == "experiments" for m in modules), name


# ---- the runners and the checks still start ------------------------------------------------

def _run(args, cwd, pythonpath=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize("runner", ["run_loop_pilot_neu.py", "run_perception_neu_groups.py"])
def test_a_runner_starts_by_its_path_from_another_folder(runner, tmp_path):
    out = _run([str(ROOT / "experiments" / "neu" / runner), "--help"], cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]


@pytest.mark.parametrize("module", ["steeldefect_loop.h6_check", "steeldefect_loop.pilot_check"])
def test_the_synthetic_checks_find_the_runners_without_pythonpath(module):
    out = _run(["-m", module, "--help"], cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]


def test_the_frozen_monitoring_check_runs_with_the_runners_folder_on_pythonpath():
    # check.py stays as it was (its record hashes it): it imports the H5-G runner by name
    code = "from steeldefect_monitoring import check; print(len(check.ab_structure()[0]))"
    out = _run(["-c", code], cwd=ROOT, pythonpath=str(ROOT / "experiments" / "neu"))
    assert out.returncode == 0 and int(out.stdout) > 0, out.stderr[-2000:]


# ---- the rule, on texts written here ------------------------------------------------------

def test_the_rule_turns_whole_old_paths_into_new_ones_and_nothing_else():
    text = ('python run_a.py --check  # run_a.pyc run_ab.py xrun_a.py dir/run_a.py\n'
            'S = os.path.join(HERE, "outputs_a_summary.json")\n'
            'P = "pkg/PROTOCOL_A.md"; Q = os.path.join(HERE, "pkg",\n'
            '                                  "PROTOCOL_A.md")\n'
            "R = os.path.join(HERE, 'pkg', 'NOTE.md')  # the bare name PROTOCOL_A.md stays\n"
            'L = f"outputs_serving_latency_{platform}.json"\n')
    out = provenance.rewrite(text, PAIRS)
    assert out == ('python experiments/neu/run_a.py --check  # run_a.pyc run_ab.py xrun_a.py '
                   'dir/run_a.py\n'
                   'S = os.path.join(HERE, "results/neu/outputs_a_summary.json")\n'
                   'P = "docs/protocols/a.md"; Q = os.path.join(HERE, "docs", "protocols",\n'
                   '                                  "a.md")\n'
                   "R = os.path.join(HERE, 'docs', 'note.md')  # the bare name PROTOCOL_A.md stays\n"
                   'L = f"results/neu/outputs_serving_latency_{platform}.json"\n')
    assert provenance.rewrite(out, PAIRS) == out        # a new path is never matched again


def _runner(base: bytes, new="experiments/neu/run_a.py") -> dict:
    after = provenance.migrate(base, new, PAIRS)
    return {"new": new, "edits": provenance.edits(base, after), "sha256_before": _sha(base),
            "sha256_after": _sha(after)}, after


def test_a_runner_s_migration_is_undone_exactly_and_any_other_change_is_found(monkeypatch):
    monkeypatch.setattr(provenance, "pairs", lambda: PAIRS)
    base = (f'"""Run with python run_a.py."""\nimport os\n{provenance.HERE_BEFORE}\n'
            'S = os.path.join(HERE, "outputs_a_summary.json")\n').encode()
    found, after = _runner(base)
    assert after.decode().split("\n")[2] == provenance.HERE_AFTER
    assert [e["line"] for e in found["edits"]] == [1, 3, 4]
    assert provenance.undo(after, found) == base
    assert provenance.runner_problems(found, after) == []
    for changed in (after.replace(b"import os", b"import sys"), after + b"x = 1\n",
                    after.replace(b"results/neu/", b"results/"),
                    after.replace(provenance.HERE_AFTER.encode(), provenance.HERE_BEFORE.encode())):
        assert provenance.runner_problems(found, changed), changed
    # edits that hide a change are no help: the rule is replayed on what they undo
    hidden = after.replace(b"import os", b"import sys")
    forged = {**found, "edits": found["edits"] + [
        {"line": 2, "before": "import os", "after": "import sys"}]}
    assert provenance.runner_problems(forged, hidden) == [
        "experiments/neu/run_a.py: not the migration's rule on the file it moved"]


def test_declared_and_exempted_lines(monkeypatch):
    new = "experiments/neu/run_a.py"
    base = (f'{provenance.HERE_BEFORE}\nX = "outputs_a_summary.json"\nY = "run_a.py"\n').encode()
    monkeypatch.setattr(provenance, "EXEMPT", {new: ('Y = "run_a.py"',)})
    monkeypatch.setattr(provenance, "DECLARED", {new: {"why": ('X = "outputs_a_summary.json"',
                                                                'X = None')}})
    assert provenance.migrate(base, new, PAIRS).decode().split("\n")[1:3] == [
        'X = None', 'Y = "run_a.py"']
    with pytest.raises(ValueError, match="exactly once"):
        provenance.migrate(base.replace(provenance.HERE_BEFORE.encode(), b"HERE = '.'"), new,
                           PAIRS)
    with pytest.raises(ValueError, match="declared line"):
        provenance.migrate(base.replace(b"X = ", b"Z = "), new, PAIRS)


def test_a_document_only_grows_below_its_mark():
    mark = "\n## Notes after the run\n"
    base = f"# P\n\ntext\n{mark}\na note\n".encode()
    found = {"new": "docs/p.md", "bytes_before": len(base), "sha256_before": _sha(base),
             "mark": mark, "mark_before": True}
    assert provenance.document_problems(found, base) == []
    assert provenance.document_problems(found, base + b"\n### A later note\n") == []
    assert provenance.document_problems(found, base.replace(b"text", b"texts"))
    assert provenance.document_problems(found, base.replace(b"a note", b"a nate"))
    assert provenance.document_problems(found, base + mark.encode())
    plain = b"# S\n\nthe rules\n"
    unmarked = {**found, "bytes_before": len(plain), "sha256_before": _sha(plain),
                "mark_before": False}
    assert provenance.document_problems(unmarked, plain) == []
    assert provenance.document_problems(unmarked, plain + mark.encode() + b"\nmoved\n") == []
    assert provenance.document_problems(unmarked, plain + b"\nmoved\n")
    assert provenance.document_problems(unmarked, plain + (mark * 2).encode())


def test_the_history_check_finds_what_a_commit_did_beyond_its_manifest(monkeypatch):
    base_sha, commit = "b" * 40, "c" * 40
    runner = f'{provenance.HERE_BEFORE}\nS = "outputs_a_summary.json"\n'.encode()
    record = b'{"a": 1}\n'
    entry, after = _runner(runner)
    manifest = {"base": base_sha, "edited_in_place": [{"path": ".gitignore"}], "added": [],
                "files": [
        {"old": "run_a.py", "kind": "runner", **entry},
        {"old": "outputs_a_summary.json", "new": "results/neu/outputs_a_summary.json",
         "kind": "record", "sha256_before": _sha(record)}]}
    monkeypatch.setattr(provenance, "manifest", lambda: manifest)
    blobs = {(base_sha, "run_a.py"): runner, (base_sha, "outputs_a_summary.json"): record,
             (commit, "experiments/neu/run_a.py"): after,
             (commit, "results/neu/outputs_a_summary.json"): record}
    diff = ["D\trun_a.py", "A\texperiments/neu/run_a.py", "D\toutputs_a_summary.json",
            "A\tresults/neu/outputs_a_summary.json", "A\tdocs/provenance/moves.json",
            "M\t.gitignore"]

    def fake(parent=base_sha, extra=(), files=blobs):
        def git(*args):
            if args[0] == "log":
                return f"{commit}\n".encode()
            if args[0] == "rev-parse":
                return f"{parent}\n".encode()
            if args[0] == "diff":
                return "\n".join([*diff, *extra]).encode()
            at, path = args[1].split(":", 1)
            return files[(at, path)]
        return git

    assert provenance.history_problems(fake()) == []
    assert "merge commit" in " ".join(provenance.history_problems(fake(parent="d" * 40)))
    assert provenance.history_problems(fake(extra=["M\tsteeldefect_perception/groups.py"]))
    for key, data in (((commit, "results/neu/outputs_a_summary.json"), b'{"a": 2}\n'),
                      ((commit, "experiments/neu/run_a.py"), after + b"x = 1\n"),
                      ((base_sha, "outputs_a_summary.json"), b'{"a": 0}\n')):
        assert provenance.history_problems(fake(files={**blobs, key: data})), key
