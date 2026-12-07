"""Uniform task dispatcher for the SteelDefect platform Databricks job.

A Databricks Asset Bundle (``databricks.yml``) runs each DAG node as a
``spark_python_task`` that points at THIS file and passes the task name as the
first parameter::

    python run_task.py <task> --params '{"cycle_start": "2026-06-01"}'
    python run_task.py <task> --param eval_dataset_id=2026-05-eval --param promote=true

The dispatcher maps a ``JOBS_DAG`` task name to its platform entrypoint in
:mod:`steeldefect_platform.jobs`, so the whole pipeline is invoked through one
deployable, testable surface instead of a pile of ad-hoc notebooks.

The conceptual node ``segmenter_train`` is intentionally absent from :data:`TASKS`
(declared as such in the bundle and the runbook): external GPU training, run off-cluster.
``online_regroup`` used to be absent too, as a continuous stream; it now runs as a
scheduled task that processes what arrived and stops (``trigger(availableNow=True)``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# spark_python_task runs this as a FILE, so make the package importable
# regardless of the working directory the Databricks task starts in.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steeldefect_platform import jobs  # noqa: E402

#: task name (matches steeldefect_platform.jobs.JOBS_DAG) -> entrypoint callable.
TASKS = {
    "ingest": jobs.job_ingest,
    "al_pool_build": jobs.job_al_pool_build,
    "ab_decision": jobs.job_ab_decision,
    "defect_regroup_train": jobs.job_defect_regroup,
    "online_regroup": jobs.job_online_regroup,
    "severity_score": jobs.job_severity,
    "cutting_plan": jobs.job_cutting,
    "drift_monitor": jobs.job_drift_monitor,
    "optimize_obt": jobs.job_optimize_obt,
    "ssl_pretrain": jobs.job_ssl_pretrain,
    "embedding_refresh": jobs.job_ssl_refresh,
    "openset_score": jobs.job_ssl_openset,
    "flatness_features": jobs.job_flatness_features,
    "flatness_train": jobs.job_flatness_train,
    "flatness_assign": jobs.job_flatness_assign,
}


def parse(argv=None):
    """The task and its keyword arguments, from the command line.

    ``--params`` is a JSON object; each ``--param KEY=VALUE`` adds one argument, as a
    string, and may not repeat a key. A value that people type belongs in ``--param``: a
    JSON template filled with it lets the value close its string and add keys.
    """
    parser = argparse.ArgumentParser(description="SteelDefect platform task runner")
    parser.add_argument("task", choices=sorted(TASKS),
                        help="JOBS_DAG node to execute")
    parser.add_argument("--params", default="{}",
                        help="JSON object of keyword arguments for the task")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help="one keyword argument, as a string (repeatable)")
    args = parser.parse_args(argv)
    kwargs = json.loads(args.params)
    if not isinstance(kwargs, dict):
        parser.error(f"--params: expected a JSON object, got {args.params!r}")
    for item in args.param:
        key, sep, value = item.partition("=")
        if not sep or not key or key in kwargs:
            parser.error(f"--param {item!r}: expected KEY=VALUE with a new KEY")
        kwargs[key] = value
    return args.task, kwargs


def main(argv=None) -> int:
    import time

    from steeldefect_platform.logging_utils import get_logger

    task, kwargs = parse(argv)
    log = get_logger("steeldefect.run_task")
    log.info("task '%s' started (params=%s)", task, kwargs)
    t0 = time.time()
    try:
        result = TASKS[task](**kwargs)
    except Exception:
        # Log a full traceback before failing the Databricks task (loud failure).
        log.exception("task '%s' FAILED after %.1fs", task, time.time() - t0)
        raise
    log.info("task '%s' done in %.1fs", task, time.time() - t0)
    if result is not None:  # e.g. drift_monitor returns a verdict dict
        print(json.dumps(result, default=str))  # machine-readable result on stdout
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
