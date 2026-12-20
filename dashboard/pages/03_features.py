"""Page Features — feature engineering anti-leakage (à venir)."""

from dashboard.pages._placeholder import render_placeholder

render_placeholder(
    "🛠️ Features",
    "Construction des features historiques, calculées sans leakage.",
    [
        "Familles de features : champions, joueurs (elo, mastery, KDA), matchups, contexte",
        "Principe anti-leakage : features calculées sur les matchs strictement antérieurs",
        "Importance des features et corrélations avec la victoire",
        "Split temporel train / test",
    ],
)
