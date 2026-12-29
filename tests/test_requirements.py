"""requirements.txt names every package the code imports, and requirements-lock.txt gives
each of them one exact version.

OpenCV was imported by the NEU-DET script and absent from requirements.txt: the README
told the reader to install it by hand. joblib was imported by eight modules and installed
only as a dependency of other packages, scikit-learn among them.
"""
import ast
import os
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

import pytest
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
#: The folders whose modules are imported by name, outside any package (conftest.py puts them
#: on the import path): the command-line scripts, the NEU-DET runners and those of the strip sets.
IMPORT_PATH_DIRS = {"scripts", "experiments/neu", "experiments/strips"}

#: Modules whose distribution goes by another name.
DISTRIBUTION = {"PIL": "pillow", "cv2": "opencv-python-headless", "sklearn": "scikit-learn",
                "skimage": "scikit-image", "yaml": "pyyaml", "imblearn": "imbalanced-learn",
                "umap": "umap-learn", "delta": "delta-spark",
                "python_multipart": "python-multipart"}
#: Imported, and left out of requirements.txt on purpose.
NOT_REQUIRED = {
    "pyspark": "part of the Databricks Runtime; the CI job `spark` installs its own",
    "delta": "part of the Databricks Runtime; the CI job `spark` installs its own",
}
#: What the tests may import besides.
TEST_ONLY = {
    "pytest": "the test runner, installed next to requirements.txt",
    "packaging": "installed with pytest, which depends on it",
    "cloudpickle": "optional: its test falls back on the copy that joblib ships",
}


def _normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _tracked_python_files():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return out.split()


def _is_test(path):
    parts = Path(path).parts
    return "tests" in parts or parts[-1] == "conftest.py"


def _third_party_imports():
    """``{module: files that import it}``, without the standard library and this repository."""
    files = _tracked_python_files()
    # This repository's modules: its top-level folders, the modules at its root, and the
    # command-line modules of the folders conftest.py puts on the import path.
    # databricks/ holds Databricks notebooks, not a package, and shares its name with the
    # databricks-sdk distribution: an import of databricks must stay a third-party import.
    first_party = ({f.split("/")[0] for f in files if "/" in f and not f.startswith("databricks/")}
                   | {Path(f).stem for f in files if "/" not in f}
                   | {Path(f).stem for f in files if Path(f).parent.as_posix() in IMPORT_PATH_DIRS})
    found = {}
    for f in files:
        for node in ast.walk(ast.parse((ROOT / f).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top not in sys.stdlib_module_names and top not in first_party:
                    found.setdefault(top, set()).add(f)
    return found


def _requirements():
    """``{distribution: minimum version}`` of requirements.txt."""
    minimums = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        found = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)>=([0-9][0-9A-Za-z.]*)", line)
        assert found, f"requirements.txt: expected name>=version, got {line!r}"
        assert _normalized(found.group(1)) not in minimums, f"{found.group(1)} is listed twice"
        minimums[_normalized(found.group(1))] = Version(found.group(2))
    return minimums


def _lock():
    """``{distribution: version}`` of requirements-lock.txt."""
    locked = {}
    for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        # Exact public versions only: no range, no extra, no URL, no "+cpu" label.
        found = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][0-9A-Za-z.]*)", line)
        assert found, f"requirements-lock.txt: expected name==version, got {line!r}"
        assert _normalized(found.group(1)) not in locked, f"{found.group(1)} is locked twice"
        locked[_normalized(found.group(1))] = Version(found.group(2))
    return locked


def test_every_imported_package_is_in_requirements():
    declared = set(_requirements())
    undeclared = []
    for module, files in sorted(_third_party_imports().items()):
        if module in NOT_REQUIRED or _normalized(DISTRIBUTION.get(module, module)) in declared:
            continue
        outside_tests = sorted(f for f in files if not _is_test(f))
        if outside_tests or module not in TEST_ONLY:
            undeclared.append(f"{module}: {', '.join((outside_tests or sorted(files))[:3])}")
    assert undeclared == [], ("imported, and absent from requirements.txt (add the package, or "
                              "name its distribution in DISTRIBUTION)")


def test_every_requirement_is_imported():
    imported = {_normalized(DISTRIBUTION.get(module, module)) for module in _third_party_imports()}
    assert sorted(set(_requirements()) - imported) == []


def test_the_exceptions_are_still_exceptions():
    imports = _third_party_imports()
    declared = set(_requirements())
    for module in list(NOT_REQUIRED) + list(TEST_ONLY):
        assert module in imports, f"{module} is no longer imported: remove it from the table"
        assert _normalized(DISTRIBUTION.get(module, module)) not in declared, module
    for module in TEST_ONLY:
        assert all(_is_test(f) for f in imports[module]), f"{module} is imported outside the tests"


def test_the_lock_gives_every_requirement_a_version_at_or_above_its_minimum():
    minimums, locked = _requirements(), _lock()
    assert sorted(set(minimums) - set(locked)) == []
    assert [f"{name}: {locked[name]} < {minimum}" for name, minimum in minimums.items()
            if locked[name] < minimum] == []


def test_the_ci_job_locked_runs_the_locked_versions():
    """In the job, the installed packages are the lock's, each at its version, and no other."""
    if os.environ.get("STEELDEFECT_REQUIRE_LOCKED") != "1":
        pytest.skip("only the CI job `locked` installs requirements-lock.txt")
    # The interpreter's site-packages, as pip freeze reads it. The whole of sys.path would
    # also hold the packages that setuptools vendors, once something has imported it.
    site_packages = sorted({sysconfig.get_paths()[key] for key in ("purelib", "platlib")})
    installed = {_normalized(dist.metadata["Name"]): Version(Version(dist.version).public)
                 for dist in metadata.distributions(path=site_packages)}
    installed.pop("pip", None)          # pip freeze, which the lock comes from, leaves it out
    locked = _lock()
    differences = [f"{name}: installed {installed.get(name)}, locked {locked.get(name)}"
                   for name in sorted(set(installed) | set(locked))
                   if installed.get(name) != locked.get(name)]
    assert differences == []
