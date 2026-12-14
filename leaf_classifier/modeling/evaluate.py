"""Évaluation locale du modèle sur le jeu de test.

Lit :
  - data/processed/test.csv
  - models/model.joblib

Produit :
  - reports/metrics.json
  - reports/confusion_matrix.json
  - reports/classification_report.txt
  - reports/class_distribution.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
TARGET_COLUMN = "species"


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    test_df = pd.read_csv(ROOT / "data/processed/test.csv")
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    train_df = pd.read_csv(ROOT / "data/processed/train.csv")
    y_train = train_df[TARGET_COLUMN]

    model = joblib.load(ROOT / "models" / "model.joblib")
    classes = [int(c) for c in model.classes_]
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred)
    cls_report = classification_report(y_test, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    confusion = {"labels": classes, "matrix": cm.tolist()}
    dist = {
        "train": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "train_total": len(y_train),
        "test_total": len(y_test),
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "confusion_matrix.json").write_text(json.dumps(confusion, indent=2), encoding="utf-8")
    (reports_dir / "classification_report.txt").write_text(cls_report, encoding="utf-8")
    (reports_dir / "class_distribution.json").write_text(json.dumps(dist, indent=2), encoding="utf-8")

    print("\n📊 Métriques :")
    for k, v in metrics.items():
        print(f"  {k:25s} = {v:.4f}")
    print(f"\n{cls_report}")


if __name__ == "__main__":
    main()
