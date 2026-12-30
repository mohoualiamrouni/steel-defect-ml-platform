"""What the container holds is enough for what it runs, and only that: the runtime's modules
import nothing but the standard library, this package and the packages of
``requirements-image.txt``; those are in the lock; the Dockerfile pins its base by digest, runs
as a numeric non-root user and copies no model; the build context lets in only the package and
the lock; the CI job runs the image hardened and never pushes it."""
import ast
import re
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parent
#: Modules the container runs: everything but the packaging and the tests.
RUNTIME = ("__init__.py", "__main__.py", "images.py", "runtime.py", "app.py", "batch.py",
           "smoke.py")
PACKAGING = ("export.py", "ci_model.py")
DISTRIBUTION = {"PIL": "pillow", "python_multipart": "python-multipart"}


def _normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _image_requirements():
    lines = (PACKAGE / "requirements-image.txt").read_text(encoding="utf-8").splitlines()
    return {_normalized(line.strip()) for line in lines if line.strip() and
            not line.startswith("#")}


def _imports(path):
    """Every module ``path`` imports, at the top or inside a function, outside this package."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found - {"steeldefect_serving"} - set(sys.stdlib_module_names)


def test_every_module_is_classified():
    modules = {p.name for p in PACKAGE.glob("*.py")}
    assert modules == set(RUNTIME) | set(PACKAGING)


def test_the_runtime_imports_only_the_image_packages():
    allowed = _image_requirements()
    for name in RUNTIME:
        used = {_normalized(DISTRIBUTION.get(m, m)) for m in _imports(PACKAGE / name)}
        assert used <= allowed, (name, used - allowed)


def test_the_image_packages_are_locked():
    locked = {_normalized(line.split("==")[0])
              for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
              if "==" in line and not line.startswith("#")}
    assert _image_requirements() <= locked
    assert "torch" not in _image_requirements() and "onnx" not in _image_requirements()


def test_the_dockerfile():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    instructions = [line for line in text.splitlines() if line and not line.startswith("#")]
    base = [line for line in instructions if line.startswith("FROM ")]
    assert len(base) == 1 and re.search(r":3\.12\.\d+-slim[\w-]*@sha256:[0-9a-f]{64}$", base[0])
    users = [line for line in instructions if line.startswith("USER ")]
    assert users and re.fullmatch(r"USER [1-9]\d*:[1-9]\d*", users[-1])
    copies = " ".join(line for line in instructions if line.startswith(("COPY", "ADD")))
    assert "model" not in copies.replace("STEELDEFECT_MODEL_DIR", "") and "outputs" not in copies
    assert "-c /tmp/requirements/requirements-lock.txt" in text
    assert any(line.startswith("HEALTHCHECK") for line in instructions)


def test_the_ci_job_runs_the_container_hardened():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  docker:\n", 1)[1].split("\n  notebooks:\n", 1)[0]
    run = job.split("docker run -d", 1)[1].split("steeldefect-serving:ci", 1)[0]
    for flag in ("--read-only", "--tmpfs /tmp", "--cap-drop ALL",
                 "--security-opt no-new-privileges", "--cpus 2", ":/model:ro",
                 "127.0.0.1:8000:8000"):
        assert flag in run, flag
    assert "check-freeze" in job and "pip check" in job and "--threads 2" in job
    # the base image is pulled before the build, by the name that the Dockerfile gives; if its
    # registry refuses, the same digest is asked of Docker Hub, whose name the build then reads
    before = job.split("docker build", 1)[0]
    assert "sed -n 's/^FROM //p' Dockerfile" in before
    assert 'hub="docker.io/library/${base##*/}"' in before
    assert 'docker pull "$hub" && sed -i "s|^FROM .*|FROM $hub|" Dockerfile' in before
    assert "docker push" not in job


def test_the_build_context_is_an_allowlist():
    lines = [line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8")
             .splitlines() if line.strip() and not line.startswith("#")]
    assert lines[0] == "*"
    assert {line for line in lines if line.startswith("!")} == {"!requirements-lock.txt",
                                                                 "!steeldefect_serving/"}
    assert "steeldefect_serving/outputs/" in lines and "steeldefect_serving/tests/" in lines
