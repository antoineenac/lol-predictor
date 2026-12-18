"""Métriques d'évaluation partagées : baseline tabulaire et modèle JEV.

Toutes les métriques sont calculées à partir de probabilités prédites
(P(blue win)) et du label réel, pour permettre une comparaison à armes égales
entre XGBoost et le modèle JEV. L'accent est mis sur la CALIBRATION :
un modèle de décision doit donner des probabilités fiables, pas seulement
un bon taux de classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """Rapport d'évaluation complet d'un modèle de prédiction."""

    model_name: str
    n_samples: int
    accuracy: float
    log_loss: float
    brier_score: float
    auc_roc: float
    baseline_accuracy: float
    calibration_bins: list[dict] = field(default_factory=list)
    feature_importance: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Résumé texte du rapport."""
        lines = [
            f"=== Évaluation : {self.model_name} ===",
            f"Échantillons : {self.n_samples}",
            f"Accuracy      : {self.accuracy:.3f} (baseline majorité : {self.baseline_accuracy:.3f})",
            f"Log Loss      : {self.log_loss:.3f} (plus bas = mieux)",
            f"Brier Score   : {self.brier_score:.3f} (plus bas = mieux, 0 = parfait)",
            f"AUC-ROC       : {self.auc_roc:.3f}",
        ]
        if self.calibration_bins:
            lines.append("")
            lines.append("Calibration (probabilité prédite vs fréquence réelle) :")
            for b in self.calibration_bins:
                lines.append(
                    f"  predit {b['predicted_mean']:.2f} -> reel {b['actual_rate']:.2f} "
                    f"({b['count']} matchs)"
                )
        if self.feature_importance:
            lines.append("")
            lines.append("Top 10 features :")
            top = sorted(self.feature_importance.items(), key=lambda kv: -kv[1])[:10]
            for name, importance in top:
                lines.append(f"  {name}: {importance:.4f}")
        return "\n".join(lines)


def brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Brier score : erreur quadratique moyenne des probabilités.

    0 = parfait, 1 = pire. Pénalise les prédictions confiantes et fausses.
    """
    return float(np.mean((y_proba - y_true) ** 2))


def calibration_table(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> list[dict]:
    """Table de calibration : pour chaque bin de probabilités prédites,
    la fréquence réelle de victoire. Un modèle bien calibré a des points
    sur la diagonale (prédit 0.7 → 70% de victoires réelles).
    """
    bins = np.linspace(0, 1, n_bins + 1)
    indices = np.digitize(y_proba, bins) - 1
    indices = np.clip(indices, 0, n_bins - 1)

    table = []
    for i in range(n_bins):
        mask = indices == i
        count = int(mask.sum())
        if count == 0:
            continue
        table.append({
            "bin_lower": float(bins[i]),
            "bin_upper": float(bins[i + 1]),
            "predicted_mean": float(y_proba[mask].mean()),
            "actual_rate": float(y_true[mask].mean()),
            "count": count,
        })
    return table


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """ECE : écart moyen pondéré entre probabilités prédites et fréquences réelles."""
    table = calibration_table(y_true, y_proba, n_bins)
    total = sum(b["count"] for b in table)
    if total == 0:
        return 0.0
    return sum(
        (b["count"] / total) * abs(b["predicted_mean"] - b["actual_rate"])
        for b in table
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "model",
    feature_importance: dict[str, float] | None = None,
) -> EvaluationReport:
    """Évalue des probabilités prédites et produit un rapport complet.

    Args:
        y_true: Labels réels (0/1, 1 = blue win).
        y_proba: Probabilités prédites P(blue win), entre 0 et 1.
        model_name: Nom du modèle pour le rapport.
        feature_importance: Importances des features (optionnel).

    Returns:
        EvaluationReport avec toutes les métriques.
    """
    y_true = np.asarray(y_true)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 1e-7, 1 - 1e-7)
    y_pred = (y_proba > 0.5).astype(int)

    baseline = max(y_true.mean(), 1 - y_true.mean())

    report = EvaluationReport(
        model_name=model_name,
        n_samples=len(y_true),
        accuracy=float(accuracy_score(y_true, y_pred)),
        log_loss=float(log_loss(y_true, y_proba)),
        brier_score=brier_score(y_true, y_proba),
        auc_roc=float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        baseline_accuracy=float(baseline),
        calibration_bins=calibration_table(y_true, y_proba),
        feature_importance=feature_importance or {},
    )
    report.ece = expected_calibration_error(y_true, y_proba)  # type: ignore[attr-defined]
    return report


def temporal_train_test_split(
    df: pd.DataFrame,
    timestamp_col: str = "game_creation_timestamp",
    test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split temporel : train sur les matchs les plus anciens, test sur les récents.

    Évite le leakage temporel qu'un split aléatoire introduirait (des matchs
    futurs influenceraient les features historiques des matchs passés).
    """
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_ratio))
    train = df_sorted.iloc[:split_idx]
    test = df_sorted.iloc[split_idx:]
    logger.info(
        f"Split temporel : {len(train)} train / {len(test)} test "
        f"(test = {test_ratio:.0%} plus récents)"
    )
    return train, test
