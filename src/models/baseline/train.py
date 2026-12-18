"""Baseline XGBoost : entraînement + évaluation sur le dataset de features.

Sert de référence pour mesurer l'apport du modèle JEV. Le split est
TEMPOREL (train sur les matchs anciens, test sur les récents) pour éviter
tout leakage.

Usage:
    python -m src.models.baseline.train
    python -m src.models.baseline.train --data data/processed/match_dataset.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from ...evaluation.metrics import evaluate_predictions, temporal_train_test_split
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.evaluation.metrics import evaluate_predictions, temporal_train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "match_dataset.parquet"
MODELS_DIR = PROJECT_ROOT / "models"

# Colonnes techniques exclues des features
NON_FEATURE_COLS = {"match_id", "blue_win", "game_creation_timestamp"}

# Hyperparamètres par défaut (config.yaml peut surcharger)
DEFAULT_XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "eval_metric": "logloss",
    "early_stopping_rounds": 30,
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Charge le dataset et retourne (DataFrame, liste des features)."""
    df = pd.read_parquet(path)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    # Ne garde que les features numériques exploitables par XGBoost
    numeric_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(df[c])
    ]
    dropped = set(feature_cols) - set(numeric_cols)
    if dropped:
        logger.info(f"Features non numériques ignorées : {sorted(dropped)}")
    logger.info(f"Dataset : {len(df)} matchs, {len(numeric_cols)} features numériques")
    return df, numeric_cols


def train_xgboost(
    data_path: Path = DEFAULT_DATA,
    output_dir: Path = MODELS_DIR,
    test_ratio: float = 0.2,
    params: dict | None = None,
) -> dict:
    """Entraîne XGBoost et évalue sur le split temporel. Retourne le rapport."""
    from xgboost import XGBClassifier

    params = {**DEFAULT_XGB_PARAMS, **(params or {})}
    early_stopping = params.pop("early_stopping_rounds", None)

    df, feature_cols = load_dataset(data_path)
    train, test = temporal_train_test_split(df, test_ratio=test_ratio)

    X_train, y_train = train[feature_cols], train["blue_win"]
    X_test, y_test = test[feature_cols], test["blue_win"]

    logger.info(f"Entraînement XGBoost ({len(feature_cols)} features, params={params})...")
    model = XGBClassifier(**params)
    fit_kwargs = {}
    if early_stopping:
        fit_kwargs["eval_set"] = [(X_test, y_test)]
        fit_kwargs["verbose"] = False
        try:
            model.set_params(early_stopping_rounds=early_stopping)
        except Exception:
            pass
    model.fit(X_train, y_train, **fit_kwargs)

    # Évaluation
    y_proba = model.predict_proba(X_test)[:, 1]
    importance = {k: float(v) for k, v in zip(feature_cols, model.feature_importances_)}
    report = evaluate_predictions(
        y_test.to_numpy(),
        y_proba,
        model_name="XGBoost baseline",
        feature_importance=importance,
    )

    print("\n" + report.summary())
    print(f"\nECE (erreur de calibration) : {report.ece:.4f}")  # type: ignore[attr-defined]

    # Sauvegarde
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "xgboost_baseline.json"
    model.save_model(model_path)

    report_path = output_dir / "xgboost_baseline_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": report.model_name,
            "n_samples": report.n_samples,
            "accuracy": report.accuracy,
            "log_loss": report.log_loss,
            "brier_score": report.brier_score,
            "auc_roc": report.auc_roc,
            "baseline_accuracy": report.baseline_accuracy,
            "ece": report.ece,  # type: ignore[attr-defined]
            "calibration_bins": report.calibration_bins,
            "feature_importance": report.feature_importance,
            "feature_cols": feature_cols,
            "params": params,
        }, f, indent=2)

    logger.info(f"Modèle sauvegardé : {model_path}")
    logger.info(f"Rapport sauvegardé : {report_path}")

    return {
        "report": report,
        "model": model,
        "feature_cols": feature_cols,
        "test_df": test,
        "y_proba": y_proba,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline XGBoost")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Chemin du dataset parquet")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Ratio du split temporel de test")
    parser.add_argument("--output-dir", type=str, default=str(MODELS_DIR), help="Dossier de sortie")
    args = parser.parse_args()

    train_xgboost(
        data_path=Path(args.data),
        output_dir=Path(args.output_dir),
        test_ratio=args.test_ratio,
    )


if __name__ == "__main__":
    main()
