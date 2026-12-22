"""A move of @champion that no decision makes is recorded before the registry is called, then
settled: applied, refused, failed or unknown. A registry error is recorded, never lost, and a
move recorded twice breaks the table's key. The registry is replaced by stubs here; the loop's
tests run the real one."""
import pytest

from steeldefect_loop import champion
from steeldefect_platform import contract, mlflow_registry
from steeldefect_platform.storage import SQLiteStore


@pytest.fixture
def store(tmp_path):
    s = SQLiteStore(tmp_path)
    yield s
    s.close()


def _rows(store):
    return store.query(f"SELECT * FROM {contract.CHAMPION_MOVES_TABLE} ORDER BY move_id")


def _applied(name, version, expected, **kwargs):
    return {"applied": True, "champion_before": expected, "champion_after": version,
            "detail": f"set to v{version}"}


def test_a_move_is_written_pending_before_the_registry_is_called(store, monkeypatch):
    seen = []

    def registry(name, version, expected, **kwargs):
        seen.append(_rows(store)["status"].tolist())
        return _applied(name, version, expected)

    monkeypatch.setattr(mlflow_registry, "promote_if_champion", registry)
    row = champion.first_champion(store, "m", 1, "run", "ci-fixture")
    assert seen == [[champion.PENDING]]
    assert row["status"] == champion.APPLIED
    got = _rows(store)
    assert got[["move_id", "kind", "status", "champion_after"]].values.tolist() == [
        ["run-first_champion", champion.FIRST_CHAMPION, champion.APPLIED, 1]]
    assert contract.violations(store) == []


def test_a_refused_move_raises_after_its_row_is_settled(store, monkeypatch):
    monkeypatch.setattr(mlflow_registry, "promote_if_champion",
                        lambda name, version, expected, **kw: {
                            "applied": False, "champion_before": 3, "champion_after": 3,
                            "detail": "@champion holds v3"})
    with pytest.raises(RuntimeError, match="rollback refused: @champion holds v3"):
        champion.rollback(store, "m", 1, expected_champion=2, reason="scripted", run_id="run",
                          source_version="ci-fixture", sequence=1)
    got = _rows(store).iloc[0]
    assert (got["move_id"], got["status"], got["expected_champion"], got["champion_after"]) == (
        "run-rollback-1", champion.REFUSED, 2, 3)


@pytest.mark.parametrize("read_back, status", [(1, champion.APPLIED), (2, champion.FAILED),
                                               (OSError("down"), champion.UNKNOWN)])
def test_a_registry_error_is_recorded_with_what_the_alias_reads(store, monkeypatch, read_back,
                                                                 status):
    def registry(*args, **kwargs):
        raise ConnectionError("registry unreachable")

    def alias(name, *args, **kwargs):
        if isinstance(read_back, Exception):
            raise read_back
        return read_back

    monkeypatch.setattr(mlflow_registry, "promote_if_champion", registry)
    monkeypatch.setattr(mlflow_registry, "alias_version", alias)
    if status == champion.APPLIED:              # the write went through before the error
        assert champion.first_champion(store, "m", 1, "run", "ci-fixture")["status"] == status
    else:
        with pytest.raises(RuntimeError, match=f"first_champion {status}"):
            champion.first_champion(store, "m", 1, "run", "ci-fixture")
    got = _rows(store).iloc[0]
    assert got["status"] == status and "ConnectionError: registry unreachable" in got["detail"]


def test_a_move_recorded_twice_breaks_the_key(store, monkeypatch):
    monkeypatch.setattr(mlflow_registry, "promote_if_champion", _applied)
    champion.first_champion(store, "m", 1, "run", "ci-fixture")
    with pytest.raises(ValueError, match="several rows"):
        champion.first_champion(store, "m", 1, "run", "ci-fixture")
    assert any(contract.CHAMPION_MOVES_TABLE in v for v in contract.key_violations(store))
