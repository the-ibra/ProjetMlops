"""Préparation du dataset UCI Leaf : split stratifié train/test.

Lit data/raw/leaf.csv, assigne les noms de colonnes,
exclut specimen_number, puis écrit :
  - data/processed/train.csv
  - data/processed/test.csv

Usage (via DVC) :
    python -m leaf_classifier.data.prepare
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]

COLUMN_NAMES = [
    "species",
    "specimen_number",
    "eccentricity",
    "aspect_ratio",
    "elongation",
    "solidity",
    "stochastic_convexity",
    "isoperimetric_factor",
    "maximal_indentation_depth",
    "lobedness",
    "average_intensity",
    "average_contrast",
    "smoothness",
    "third_moment",
    "uniformity",
    "entropy",
]

FEATURE_COLUMNS = COLUMN_NAMES[2:]
TARGET_COLUMN = "species"


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    seed = params["seed"]
    test_size = params["test_size"]

    # Lecture
    df = pd.read_csv(ROOT / "data/raw/leaf.csv", header=None, names=COLUMN_NAMES)

    # Sélection des colonnes utiles (on exclut specimen_number)
    df = df[[TARGET_COLUMN] + FEATURE_COLUMNS].copy()

    # Split stratifié sur les classes
    # Note : certaines classes ont 8 exemples min — on adapte si test trop petit
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    train_df = pd.concat([y_train, X_train], axis=1).reset_index(drop=True)
    test_df = pd.concat([y_test, X_test], axis=1).reset_index(drop=True)

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    # Rapport de distribution
    dist = {
        "train": {
            "rows": len(train_df),
            "classes": int(train_df[TARGET_COLUMN].nunique()),
            "class_counts": train_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        },
        "test": {
            "rows": len(test_df),
            "classes": int(test_df[TARGET_COLUMN].nunique()),
            "class_counts": test_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        },
        "seed": seed,
        "test_size": test_size,
    }
    report_path = ROOT / "reports" / "data_split.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(dist, indent=2), encoding="utf-8")

    print(f"✓ Train : {len(train_df)} lignes | Test : {len(test_df)} lignes")
    print(f"  → {out_dir / 'train.csv'}")
    print(f"  → {out_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
