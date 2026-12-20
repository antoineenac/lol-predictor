"""Page Comparaison — XGBoost vs JEV à armes égales (à venir)."""

from dashboard.pages._placeholder import render_placeholder

render_placeholder(
    "⚖️ Comparaison",
    "Comparaison de la baseline XGBoost et du modèle JEV avec les métriques partagées.",
    [
        "Tableau comparatif des métriques (src/evaluation/metrics.py)",
        "Courbes de calibration superposées",
        "Performance par segment (patch, elo, rôle)",
        "Conclusion : quel modèle pour quel usage",
    ],
)
