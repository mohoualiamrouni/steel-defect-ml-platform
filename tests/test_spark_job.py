"""The CI's ``spark`` job runs every test module marked ``spark``, and only those.

The ``test`` job has no Spark and skips these modules, so a module that the ``spark`` job
does not name runs nowhere; the job names its modules one by one in its pytest command,
with ``-m spark``, which would deselect every test of a module named there unmarked.
"""
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _named_by_the_spark_job():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"))
    commands = " ".join(step.get("run", "") for step in workflow["jobs"]["spark"]["steps"])
    assert re.search(r"\bpytest\b[^\n]* -m spark\b", commands), commands
    return set(re.findall(r"[\w./-]+\.py", commands))


def _marked_spark():
    # Tracked files and new ones not ignored by git (vendored code that git ignores is not
    # collected either: see pytest.ini).
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                            "*.py"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    marker = re.compile(r"^pytestmark = pytest\.mark\.spark\b", re.M)
    return {f for f in files
            if (ROOT / f).is_file() and marker.search((ROOT / f).read_text(encoding="utf-8"))}


def test_the_spark_job_runs_every_module_marked_spark():
    marked = _marked_spark()
    assert len(marked) >= 5, marked
    assert _named_by_the_spark_job() == marked
