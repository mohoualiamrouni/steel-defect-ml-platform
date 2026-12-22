"""The moves of ``@champion`` that no A/B decision makes: the first champion, and a rollback.

Both are the compare-and-set the A/B decision job uses
(:func:`steeldefect_platform.mlflow_registry.promote_if_champion`): the alias moves only if it
still points at the version the caller expects, so a rollback cannot undo a promotion it did
not see. Each move, applied or refused, is recorded in ``steeldefect.champion_moves`` with the
version asked for, what the alias held before and after, and why. A move that is refused
raises after its row is written.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, Optional

from steeldefect_platform.contract import CHAMPION_MOVES_TABLE, KEYS

FIRST_CHAMPION, ROLLBACK = "first_champion", "rollback"


def _move(store, model_name: str, kind: str, version: int, expected: Optional[int],
          reason: str, run_id: str, source_version: str, move_id: str,
          now: Optional[_dt.datetime]) -> Dict[str, Any]:
    from steeldefect_platform.mlflow_registry import promote_if_champion

    outcome = promote_if_champion(model_name, int(version), expected)
    row = {"move_id": move_id, "model_name": model_name, "kind": kind,
           "expected_champion": expected, "requested_version": int(version),
           "champion_before": outcome["champion_before"],
           "champion_after": outcome["champion_after"], "applied": bool(outcome["applied"]),
           "detail": outcome["detail"], "reason": reason, "source_version": source_version,
           "run_id": run_id, "moved_ts": now or _dt.datetime.now(_dt.timezone.utc)}
    store.create_table(CHAMPION_MOVES_TABLE)
    store.merge(CHAMPION_MOVES_TABLE, [row], keys=KEYS[CHAMPION_MOVES_TABLE])
    if not outcome["applied"]:
        raise RuntimeError(f"{kind} refused: {outcome['detail']}")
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
