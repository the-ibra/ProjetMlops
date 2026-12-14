"""Tests unitaires de base du pipeline d'entraînement UCI Leaf."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from leaf_classifier.data.prepare import COLUMN_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from leaf_classifier.modeling.evaluate import compute_metrics
from leaf_classifier.modeling.train import build_pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def trained_pipeline(params):
    df = pd.read_csv(ROOT / "data" / "raw" / "leaf.csv", header=None, names=COLUMN_NAMES)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["seed"], stratify=y
    )
    pipe = build_pipeline(params)
    pipe.fit(X_train, y_train)
    return pipe, X_test, y_test


def test_model_is_pipeline(trained_pipeline):
    pipe, _, _ = trained_pipeline
    assert isinstance(pipe, Pipeline)


def test_pipeline_has_scaler_and_classifier(trained_pipeline):
    pipe, _, _ = trained_pipeline
    step_names = [name for name, _ in pipe.steps]
    assert "scaler" in step_names
    assert "classifier" in step_names


def test_accuracy_and_f1_reasonable(trained_pipeline):
    pipe, X_test, y_test = trained_pipeline
    y_pred = pipe.predict(X_test)
    assert accuracy_score(y_test, y_pred) >= 0.70
    assert f1_score(y_test, y_pred, average="macro", zero_division=0) >= 0.65


def test_predict_proba_shape_and_sum(trained_pipeline):
    pipe, X_test, _ = trained_pipeline
    proba = pipe.predict_proba(X_test)
    assert proba.shape == (len(X_test), 30)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_compute_metrics_keys(trained_pipeline):
    pipe, X_test, y_test = trained_pipeline
    m = compute_metrics(y_test, pipe.predict(X_test))
    for k in ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"):
        assert k in m
        assert 0.0 <= m[k] <= 1.0
