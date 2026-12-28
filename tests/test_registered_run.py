"""What a pre-registered run checks (experiments/neu/registered_run.py), in a small git
repository made for the test."""
import hashlib
import json
import subprocess
import time
from importlib import metadata

import pytest

import registered_run
from registered_run import Registration, Stop

PLAN = Registration("docs/plan.md", "\n## Results\n", ("code/run.py", "code/rule.py"))


def _git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   cwd=folder, check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A repository whose plan and code are committed, and on a remote branch."""
    for name, text in {"docs/plan.md": "# Plan\n\nOne read.\n\n## Results\n\nNone yet.\n",
                       "code/run.py": "print(1)\n", "code/rule.py": "RULE = 0.5\n"}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(text.encode())
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "plan")
    _git(tmp_path, "update-ref", "refs/remotes/origin/plan", "HEAD")
    monkeypatch.setattr(registered_run, "HERE", str(tmp_path))
    return tmp_path


def test_a_plan_that_is_committed_and_pushed_may_run(repository):
    found = PLAN.committed_and_pushed()
    assert found["remote_branches"] == ["origin/plan"] and len(found["commit"]) == 40
    assert found["protocol_blob"] and found["branch"]


def test_a_plan_that_is_not_yet_pushed_may_not(repository):
    (repository / "code/rule.py").write_bytes(b"RULE = 0.1\n")
    with pytest.raises(Stop, match="commit the protocol and the code"):
        PLAN.committed_and_pushed()
    _git(repository, "commit", "-q", "-am", "another rule")
    with pytest.raises(Stop, match="push the commit"):
        PLAN.committed_and_pushed()
    _git(repository, "update-ref", "refs/remotes/origin/plan", "HEAD")
    PLAN.committed_and_pushed()
    (repository / "code/new.py").write_bytes(b"NEW = 1\n")
    with pytest.raises(Stop, match="untracked .'code/new.py'."):
        Registration(PLAN.protocol, PLAN.mark, ("code/new.py",)).committed_and_pushed()


def test_a_folder_that_git_does_not_know_may_not(tmp_path, monkeypatch):
    monkeypatch.setattr(registered_run, "HERE", str(tmp_path))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(Stop, match="git could not tell"):
        PLAN.committed_and_pushed()


def test_the_plan_s_digest_is_that_of_the_text_above_its_results(repository):
    before = PLAN.digests()
    assert before["protocol"] == hashlib.sha256(b"# Plan\n\nOne read.\n").hexdigest()
    assert before["code"]["code/rule.py"] == hashlib.sha256(b"RULE = 0.5\n").hexdigest()
    plan = repository / "docs/plan.md"
    text = plan.read_bytes()
    plan.write_bytes(text + b"It held.\n")
    assert PLAN.digests() == before
    plan.write_bytes(text.replace(b"One read.", b"Two reads."))
    assert PLAN.digests()["protocol"] != before["protocol"]
    plan.write_bytes(text + b"\n## Results\n")
    with pytest.raises(Stop, match="exactly once"):
        PLAN.digests()


def test_another_version_of_a_library_stops_the_run(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text(f"# numpy==0\nnumpy=={metadata.version('numpy')}\nscipy==0.0.1\n", "utf-8")
    assert registered_run.check_environment(("numpy",), lock=str(lock)) == {
        "numpy": metadata.version("numpy")}
    with pytest.raises(Stop, match="scipy"):
        registered_run.check_environment(("numpy", "scipy"), lock=str(lock))


def test_a_number_that_is_not_finite_is_written_as_none(tmp_path):
    path = tmp_path / "summary.json"
    registered_run.write_summary({"a": float("nan"), "b": [1, (float("inf"), 2.5)], "c": True,
                                  "d": {"e": -float("inf")}, "f": "é"}, str(path))
    raw = path.read_bytes()
    assert json.loads(raw) == {"a": None, "b": [1, [None, 2.5]], "c": True, "d": {"e": None},
                               "f": "é"}
    assert raw.endswith(b"}\n") and b"\r" not in raw
    with pytest.raises(TypeError):
        registered_run.write_summary({"a": object()}, str(path))
    assert path.read_bytes() == raw                      # what was there is not lost


def test_the_modules_of_the_repository_that_were_loaded_are_named():
    loaded = registered_run.loaded_modules()
    name = "experiments/neu/registered_run.py"
    assert loaded[name] == registered_run.sha256_file(registered_run.path_of(name))
    assert all(not n.startswith("..") for n in loaded)


_GIVEN = []


def _give(given):
    _GIVEN[:] = given


def _length_of(task):
    return len(_GIVEN[task[1]])


def _fail_or_leave_a_file(task):
    if task == ("fails",):
        raise ValueError("no such layout")
    time.sleep(0.2)
    open(task[0], "w").close()


def test_a_task_that_fails_stops_the_run_at_once(tmp_path):
    tasks = [("fails",), *((str(tmp_path / str(k)),) for k in range(60))]
    with pytest.raises(RuntimeError, match=r"the task \('fails',\) failed") as raised:
        registered_run.do_all(_fail_or_leave_a_file, tasks, 2, _give, [], lambda _: None)
    assert "no such layout" in str(raised.value.__cause__)
    assert len(list(tmp_path.iterdir())) < 20                   # the others were given up


def test_the_tasks_are_done_in_other_processes():
    said, tasks = [], [("measure", k % 3, k) for k in range(41)]
    found = registered_run.do_all(_length_of, tasks, 2, _give, ["a", "bb", "ccc"], said.append)
    assert found == {task: task[1] + 1 for task in tasks}
    assert said == ["20 of 41 tasks", "40 of 41 tasks"]
    assert _GIVEN == []
