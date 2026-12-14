"""Entraînement du modèle Random Forest sur le dataset UCI Leaf.

Lit data/processed/train.csv (produit par prepare.py),
entraîne un Pipeline sklearn et sauvegarde models/model.joblib.

Usage (via DVC) :
    python -m leaf_classifier.modeling.train
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

TARGET_COLUMN = "species"


def build_pipeline(params: dict) -> Pipeline:
    mc = params["model"]
    clf = RandomForestClassifier(
        n_estimators=mc["n_estimators"],
        max_depth=mc.get("max_depth"),
        min_samples_split=mc.get("min_samples_split", 2),
        random_state=mc.get("random_state", params["seed"]),
        n_jobs=-1,
        class_weight="balanced",   # compense les classes déséquilibrées
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))

    df = pd.read_csv(ROOT / "data/processed/train.csv")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    pipeline = build_pipeline(params)
    pipeline.fit(X, y)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    print(f"✓ Modèle entraîné — {len(X)} lignes, {y.nunique()} classes")
    print(f"  → {model_path}")


if __name__ == "__main__":
    main()
