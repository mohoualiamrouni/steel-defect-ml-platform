"""The optional steps of a training run may fail without stopping it, but never silently."""
from __future__ import annotations

import contextlib
import json
import traceback
from pathlib import Path
from typing import Dict, Iterator, List


class OptionalSteps:
    """Runs the optional steps of a training run: figures, comparisons, reports.

    A step that raises is printed with its traceback and recorded, and the run goes on.
    The run writes the record to ``failed_steps.json`` and returns it, and the command
    line exits with status 1 when it is not empty: a figure that broke used to leave
    nothing but a traceback in the log of a run that ended with status 0.
    """

    def __init__(self, prefix: str = "[train]") -> None:
        self.prefix = prefix
        self.failed: List[Dict[str, str]] = []

    @contextlib.contextmanager
    def run(self, name: str) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            self.record(name, exc)

    def record(self, name: str, exc: BaseException) -> None:
        print(f"{self.prefix} {name} failed: {type(exc).__name__}: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        self.failed.append({"step": name, "error": f"{type(exc).__name__}: {exc}"})

    def write(self, out_dir) -> Path:
        """Write the record to ``out_dir/failed_steps.json`` (an empty list when none
        failed) and return the path."""
        path = Path(out_dir) / "failed_steps.json"
        path.write_text(json.dumps(self.failed, indent=2), encoding="utf-8")
        return path


def exit_on_failed_steps(summary: dict, prefix: str = "[train]") -> None:
    """End the command line with status 1 when ``summary['failed_steps']`` is not empty."""
    failed = summary.get("failed_steps") or []
    if failed:
        names = ", ".join(step["step"] for step in failed)
        print(f"{prefix} {len(failed)} optional step(s) failed: {names}")
        raise SystemExit(1)
