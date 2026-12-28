"""What a pre-registered run checks before it computes anything, and once more before it writes.

The runners of H5 to H8 are frozen, each with its own copy of these checks. The runs that came
after them share this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Stop(Exception):
    """A check failed: nothing was computed, or what the run reads changed while it ran."""


def path_of(name: str) -> str:
    """The path of a file named from the repository's root."""
    return os.path.join(HERE, *name.split("/"))


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_environment(names: Sequence[str], installed: Optional[Mapping[str, str]] = None,
                      lock: Optional[str] = None) -> Dict[str, str]:
    """The versions of these libraries; any that differs from requirements-lock.txt stops the
    run."""
    with open(lock or path_of("requirements-lock.txt"), encoding="utf-8") as fh:
        pins = dict(line.strip().split("==", 1) for line in fh
                    if "==" in line and not line.lstrip().startswith("#"))
    installed = dict(installed or {name: metadata.version(name) for name in names})
    wrong = {name: (installed[name], pins[name]) for name in names if installed[name] != pins[name]}
    if wrong:
        raise Stop(f"the libraries are not the lock's: {wrong} (installed, locked): run it in an "
                   f"environment built from requirements-lock.txt")
    return installed


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Stop(f"git could not tell whether the protocol was committed and pushed: {exc}")


@dataclass(frozen=True)
class Registration:
    """A protocol and the files that its run executes or reads, named from the repository's root.
    The protocol's SHA-256 is that of its text above ``mark``: notes may be added below."""
    protocol: str
    mark: str
    code: Tuple[str, ...]

    def protocol_sha256(self) -> str:
        with open(path_of(self.protocol), "rb") as fh:
            parts = fh.read().split(self.mark.encode("utf-8"))
        if len(parts) != 2:
            raise Stop(f"{self.protocol} must hold the heading {self.mark.strip()!r} exactly once")
        return hashlib.sha256(parts[0]).hexdigest()

    def digests(self) -> Dict:
        return {"protocol": self.protocol_sha256(),
                "code": {name: sha256_file(path_of(name)) for name in self.code}}

    def committed_and_pushed(self) -> Dict:
        """The protocol and the code are tracked, no tracked file differs from the commit, and a
        remote branch holds it: the protocol was pushed before the run."""
        files = (self.protocol, *self.code)
        untracked = [f for f in files if not git("ls-files", "--", f).strip()]
        changed = git("status", "--porcelain", "--untracked-files=no").strip()
        if untracked or changed:
            raise Stop(f"commit the protocol and the code before the run: untracked {untracked}, "
                       f"changed {changed.splitlines()[:5]}")
        remotes = git("branch", "-r", "--contains", "HEAD").split()
        if not remotes:
            raise Stop("push the commit before the run: no remote branch holds it")
        return {"commit": git("rev-parse", "HEAD").strip(),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "remote_branches": remotes,
                "protocol_blob": git("rev-parse", f"HEAD:{self.protocol}").strip()}


def do_all(do: Callable, tasks: Sequence[Tuple], processes: int, give: Callable, given: Any,
           say: Callable[[str], None]) -> Dict[Tuple, Any]:
    """The result of ``do(task)`` for each task, by task, computed by other processes. Each starts
    with ``give(given)``: what the tasks work on is sent once to a process, not once a task. A
    task that fails stops the run: those that have not started are given up."""
    results = {}
    with ProcessPoolExecutor(processes, initializer=give, initargs=(given,)) as workers:
        waiting = {workers.submit(do, task): task for task in tasks}
        try:
            for done in as_completed(waiting):
                if done.exception() is not None:
                    raise RuntimeError(f"the task {waiting[done]} failed") from done.exception()
                results[waiting[done]] = done.result()
                if len(results) % 20 == 0:
                    say(f"{len(results)} of {len(tasks)} tasks")
        except BaseException:
            workers.shutdown(wait=False, cancel_futures=True)
            raise
    return results


def loaded_modules() -> Dict[str, str]:
    """The SHA-256 of every module of the repository that this process imported."""
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if (isinstance(path, str) and path.endswith(".py") and os.path.isabs(path)
                and os.path.normcase(path).startswith(os.path.normcase(HERE + os.sep))):
            out[os.path.relpath(path, HERE).replace(os.sep, "/")] = sha256_file(path)
    return dict(sorted(out.items()))


def finite(value):
    """``value`` with every float that is not finite written as None: a NaN must not stop the
    summary of a run that is over."""
    if isinstance(value, Mapping):
        return {key: finite(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_summary(summary: Mapping, path: str) -> None:
    data = (json.dumps(finite(summary), indent=2, allow_nan=False) + "\n").encode("utf-8")
    with open(path, "wb") as fh:          # serialised whole before the file is opened
        fh.write(data)
