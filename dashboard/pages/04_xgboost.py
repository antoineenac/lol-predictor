"""Page Baseline XGBoost — résultats de la baseline tabulaire (à venir)."""

from dashboard.pages._placeholder import render_placeholder

render_placeholder(
    "🌳 Baseline XGBoost",
    "Modèle tabulaire de référence pour prédire l'issue des matchs.",
    [
        "Métriques : accuracy, log loss, Brier score, AUC-ROC",
        "Courbe de calibration des probabilités",
        "Feature importance du modèle",
        "Analyses d'erreurs par patch, elo ou composition",
    ],
)
