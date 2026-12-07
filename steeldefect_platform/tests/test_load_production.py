"""load_production serves the version @champion points at, or raises.

The deprecated stage is read only when the alias is unset. A stand-in for MLflow records
which URI each flavor loaded."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from steeldefect_platform import mlflow_registry

NAME = "steeldefect_severity_xgb"


class _Client:
    def __init__(self, aliases, stage_versions, registry_error=None):
        self.aliases = aliases
        self.stage_versions = stage_versions
        self.registry_error = registry_error

    def get_registered_model(self, name):
        if self.registry_error is not None:
            raise self.registry_error
        return SimpleNamespace(aliases=self.aliases)

    def get_latest_versions(self, name, stages):
        return self.stage_versions


def _load(monkeypatch, aliases, stage_versions=(), flavors=("python_function", "sklearn"),
          load_error=None, registry_error=None):
    """Call load_production on a stand-in MLflow; return (result, loads made)."""
    loads = []

    def flavor(name):
        def load_model(uri):
            loads.append((name, uri))
            if load_error is not None:
                raise load_error
            return f"{name} model from {uri}"
        return SimpleNamespace(load_model=load_model)

    fake = SimpleNamespace(
        models=SimpleNamespace(get_model_info=lambda uri: SimpleNamespace(
            flavors=dict.fromkeys(flavors, {}))),
        sklearn=flavor("sklearn"), pyfunc=flavor("pyfunc"),
        tracking=SimpleNamespace(MlflowClient=None))
    monkeypatch.setattr(mlflow_registry, "_mlflow", lambda: fake)
    client = _Client(aliases, list(stage_versions), registry_error)
    try:
        return mlflow_registry.load_production(NAME, client=client), loads
    except Exception as exc:
        exc.loads = loads
        raise


def test_it_loads_the_version_the_alias_points_at(monkeypatch):
    model, loads = _load(monkeypatch, {"champion": "3"}, stage_versions=["v1"])
    assert loads == [("sklearn", f"models:/{NAME}@champion")]
    assert model == f"sklearn model from models:/{NAME}@champion"


def test_a_failed_load_of_the_champion_raises_instead_of_loading_the_stage(monkeypatch):
    # Any error moved on to the stage, which may hold an older version than the champion.
    with pytest.raises(OSError, match="artifact download") as info:
        _load(monkeypatch, {"champion": "3"}, stage_versions=["v1"],
              load_error=OSError("artifact download interrupted"))
    assert info.value.loads == [("sklearn", f"models:/{NAME}@champion")]


def test_a_registry_error_raises(monkeypatch):
    with pytest.raises(ConnectionError):
        _load(monkeypatch, {"champion": "3"}, registry_error=ConnectionError("registry down"))


def test_the_stage_serves_only_when_the_alias_is_unset(monkeypatch):
    model, loads = _load(monkeypatch, {}, stage_versions=["v1"])
    assert loads == [("sklearn", f"models:/{NAME}/Production")]


def test_no_alias_and_no_stage_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="No version of model"):
        _load(monkeypatch, {}, stage_versions=[])


def test_a_model_without_the_sklearn_flavor_loads_as_pyfunc(monkeypatch):
    # The pyfunc load used to be a retry after a failed scikit-learn load, whatever the
    # failure was.
    model, loads = _load(monkeypatch, {"champion": "2"}, flavors=("python_function",))
    assert loads == [("pyfunc", f"models:/{NAME}@champion")]
