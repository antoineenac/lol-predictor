"""Page Modèle JEV — fine-tuning QLoRA du modèle de décision (à venir)."""

from dashboard.pages._placeholder import render_placeholder

render_placeholder(
    "🧠 Modèle JEV",
    "LLM fine-tuné (Qwen2.5-3B, QLoRA 4-bit) sortant [P(blue), P(red)] calibré.",
    [
        "Principe JEV : distribution de probabilités sur verbaliseurs plutôt que texte libre",
        "Entrée option B : prompt texte + bloc JSON structuré (flag include_structured)",
        "Loss listwise + pénalité KL vers le modèle de base",
        "Zero-shot vs fine-tuné : métriques et courbes de calibration",
    ],
)
