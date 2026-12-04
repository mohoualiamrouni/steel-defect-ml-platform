"""The severity model: SMOTE's guard, the grouped tuning folds, the grouped split."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

from datamining.features import severity_model
from datamining.features.severity_model import _apply_smote, optuna_tune, train_severity_model


def test_smote_skips_a_class_too_small_to_have_a_neighbour():
    # One high-severity defect: SMOTE has no neighbour to interpolate towards. The old
    # guard raised k back to 1 and SMOTE failed.
    rng = np.random.default_rng(0)
    targets = np.concatenate([rng.uniform(0.0, 0.3, 30), rng.uniform(0.3, 0.6, 30), [0.9]])
    features = rng.normal(size=(len(targets), 4))
    out_x, out_y = _apply_smote(features, targets)
    assert out_x is features and out_y is targets


def test_smote_oversamples_the_rarer_classes():
    rng = np.random.default_rng(1)
    targets = np.concatenate([rng.uniform(0.0, 0.3, 40), rng.uniform(0.3, 0.6, 12),
                              rng.uniform(0.6, 1.0, 4)])
    features = rng.normal(size=(len(targets), 4))
    out_x, out_y = _apply_smote(features, targets)
    assert len(out_y) == 3 * 40 and out_x.shape == (120, 4)


def test_the_tuning_folds_keep_each_coil_whole(monkeypatch):
    seen = {}

    def recording_cross_val_score(model, X, y, cv, groups, scoring):
        seen.update(cv=cv, groups=groups)
        return np.array([-0.1, -0.1, -0.1])

    monkeypatch.setattr(severity_model, "cross_val_score", recording_cross_val_score)
    coils = np.repeat(np.arange(6), 5)
    optuna_tune(np.zeros((30, 3)), np.zeros(30), n_trials=1, groups=coils)
    assert isinstance(seen["cv"], GroupKFold) and seen["cv"].n_splits == 3
    assert seen["groups"] is coils


def test_a_grouped_split_keeps_each_coil_on_one_side(monkeypatch):
    rng = np.random.default_rng(2)
    coils = np.repeat(np.arange(10), 8)
    features, targets = rng.normal(size=(80, 3)), rng.uniform(0.0, 1.0, 80)
    fitted = {}
    real_fit = severity_model.fit_severity_model

    def recording_fit(X, y, **kwargs):
        fitted["rows"] = {tuple(row) for row in X}
        return real_fit(X, y, **kwargs)

    monkeypatch.setattr(severity_model, "fit_severity_model", recording_fit)
    train_severity_model(features, targets, n_estimators=10, use_smote=False, groups=coils)
    train_coils = {c for c, row in zip(coils, features) if tuple(row) in fitted["rows"]}
    test_coils = set(coils) - train_coils
    assert test_coils and all((tuple(row) in fitted["rows"]) == (c in train_coils)
                              for c, row in zip(coils, features))
