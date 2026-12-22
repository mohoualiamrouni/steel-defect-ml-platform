"""The moves of ``@champion`` that no A/B decision makes: the first champion, and a rollback.

Both are the compare-and-set the A/B decision job uses
(:func:`steeldefect_platform.mlflow_registry.promote_if_champion`): the alias moves only if it
still points at the version the caller expects. MLflow cannot make that atomic: it is a read,
then a write, then a read back.

Each move is recorded in ``steeldefect.champion_moves`` before the registry is called, as
``pending``, then given its status, as the decision job records its promotions
(``ab_testing.promotion.apply_promotion``):

* ``applied``: the alias points at the version asked for;
* ``refused``: the alias held another version than the one expected, and was left alone;
* ``failed`` or ``unknown``: the registry call raised, and the alias read back holds another
  version, or could not be read.

A move that is not applied raises after its row is settled. Rows are appended, never merged: a
second move with the same id breaks the table's key, which the contract reports.
"""
from __future__ import annotations

import datetime as _dt
import logging
from typing import Any, Dict, Optional

from steeldefect_platform.contract import CHAMPION_MOVES_TABLE

FIRST_CHAMPION, ROLLBACK = "first_champion", "rollback"
PENDING, APPLIED, REFUSED, FAILED, UNKNOWN = "pending", "applied", "refused", "failed", "unknown"
logger = logging.getLogger(__name__)


def _call_registry(model_name: str, version: int,
                   expected: Optional[int]) -> Dict[str, Any]:
    """The move's outcome: its status, the alias before and after, and why."""
    from steeldefect_platform.mlflow_registry import alias_version, promote_if_champion

    try:
        cas = promote_if_champion(model_name, version, expected)
    except Exception as exc:  # noqa: BLE001 - recorded, then raised by the caller
        logger.exception("moving @champion of %s to v%s failed", model_name, version)
        error = f"registry error: {type(exc).__name__}: {exc}"
        try:
            now = alias_version(model_name)
        except Exception as again:  # noqa: BLE001 - the outcome is unknown, and says so
            return {"status": UNKNOWN, "champion_before": None, "champion_after": None,
                    "detail": f"{error}; @champion could not be read back "
                              f"({type(again).__name__}): check it by hand"}
        return {"status": APPLIED if now == version else FAILED, "champion_before": None,
                "champion_after": now,
                "detail": f"{error}; @champion reads {'unset' if now is None else f'v{now}'}"}
    return {"status": APPLIED if cas["applied"] else REFUSED,
            "champion_before": cas["champion_before"], "champion_after": cas["champion_after"],
            "detail": cas["detail"]}


def _move(store, model_name: str, kind: str, version: int, expected: Optional[int],
          reason: str, run_id: str, source_version: str, move_id: str,
          now: Optional[_dt.datetime]) -> Dict[str, Any]:
    row = {"move_id": move_id, "model_name": model_name, "kind": kind,
           "expected_champion": expected, "requested_version": int(version), "status": PENDING,
           "champion_before": None, "champion_after": None,
           "detail": "written before the registry is called", "reason": reason,
           "source_version": source_version, "run_id": run_id,
           "moved_ts": now or _dt.datetime.now(_dt.timezone.utc)}
    store.create_table(CHAMPION_MOVES_TABLE)
    store.append(CHAMPION_MOVES_TABLE, [row])
    outcome = _call_registry(model_name, int(version), expected)
    store.update(CHAMPION_MOVES_TABLE, [{"move_id": move_id, **outcome}], keys=("move_id",))
    row.update(outcome)
    if outcome["status"] != APPLIED:
        raise RuntimeError(f"{kind} {outcome['status']}: {outcome['detail']}")
    return row


def first_champion(store, model_name: str, version: int, run_id: str, source_version: str,
                   now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Point ``@champion`` at ``version`` of a model that has no champion yet."""
    return _move(store, model_name, FIRST_CHAMPION, version, None,
                 "the loop's first head, trained on the oracle's initial set", run_id,
                 source_version, f"{run_id}-{FIRST_CHAMPION}", now)


def rollback(store, model_name: str, version: int, expected_champion: int, reason: str,
             run_id: str, source_version: str, sequence: int,
             now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Point ``@champion`` back at ``version`` if it still points at ``expected_champion``;
    ``sequence`` numbers the run's rollbacks, so that the move's id is the same in every
    run."""
    return _move(store, model_name, ROLLBACK, version, int(expected_champion), reason, run_id,
                 source_version, f"{run_id}-{ROLLBACK}-{int(sequence)}", now)
