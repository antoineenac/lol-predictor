"""Page Vue d'ensemble — explication globale du projet LoL Match Predictor.

Première page du dashboard : objectif, pipeline, chiffres clés calculés sur
les vraies données du repo, modèles comparés, décisions figées et avancement.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.theme import DARK, ORANGE, TEXT, WHITE, YELLOW, apply_theme, card, hero

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data
def load_project_stats() -> dict:
    """Calcule les chiffres clés du projet depuis les données processed.

    Détecte les matchs synthétiques (IDs ``EUW1_9000000xxx`` produits par
    ``scripts/generate_synthetic_data.py``, timestamps en secondes) pour les
    distinguer des vrais matchs API Riot (timestamps en millisecondes).

    Returns:
        Dictionnaire de statistiques (nb matchs, features, patches, période,
        win rate blue side). Retourne des valeurs None si les données sont
        absentes.
    """
    parquet = ROOT / "data" / "processed" / "match_features_full.parquet"
    if not parquet.exists():
        return {"available": False}

    df = pd.read_parquet(parquet)
    is_synthetic = df["match_id"].str.match(r"^EUW1_9000000\d{3}$")
    real = df[~is_synthetic]

    # Vrais matchs : timestamps en ms. Matchs synthétiques : en secondes.
    ts = real["game_creation_timestamp"].astype("int64")
    ts = ts.where(ts < 1e11, ts // 1000)
    dates = pd.to_datetime(ts, unit="s", utc=True)

    return {
        "available": True,
        "n_matches": len(df),
        "n_real": len(real),
        "n_synthetic": int(is_synthetic.sum()),
        "n_columns": len(df.columns),
        "n_patches": real["patch_version"].nunique(),
        "date_min": dates.min().strftime("%d/%m/%Y"),
        "date_max": dates.max().strftime("%d/%m/%Y"),
        "blue_win_rate": float(real["blue_win"].mean()),
        "n_queues": real["queue_id"].nunique(),
    }


def _pipeline_html() -> str:
    """Construit le schéma du pipeline en HTML/CSS aux couleurs Mistral."""
    steps = [
        ("📥 Collecte", "API Riot<br/>matchs, rangs, masteries"),
        ("🛠️ Features", "historiques anti-leakage<br/>champions, joueurs, matchups"),
        ("🗂️ Dataset", "parquet + JSONL<br/>split temporel train/test"),
        ("🌳 🧠 Modèles", "XGBoost (baseline)<br/>JEV QLoRA (Qwen2.5-3B)"),
        ("📏 Évaluation", "métriques partagées<br/>accent sur la calibration"),
    ]
    boxes = []
    for i, (title, body) in enumerate(steps):
        boxes.append(
            f"""
            <div style="flex:1; background:{WHITE}; border:1px solid #F0E4DA;
                        border-top:4px solid {ORANGE}; border-radius:10px;
                        padding:14px; text-align:center; min-width:150px;">
                <div style="font-weight:700; color:{DARK}; margin-bottom:6px;">{title}</div>
                <div style="font-size:0.85em; color:{TEXT};">{body}</div>
            </div>"""
        )
        if i < len(steps) - 1:
            boxes.append(
                f"""<div style="align-self:center; font-size:1.6em; font-weight:700;
                             color:{ORANGE}; padding:0 4px;">→</div>"""
            )
    return f"""<div style="display:flex; gap:8px; align-items:stretch;
                         margin:12px 0 24px 0; flex-wrap:wrap;">{"".join(boxes)}</div>"""


def main() -> None:
    """Rend la page Vue d'ensemble."""
    apply_theme()
    hero(
        "⚔️ LoL Match Predictor",
        "Prédire l'issue de matchs League of Legends avec un modèle de décision JEV "
        "(LLM fine-tuné), comparé à une baseline XGBoost.",
    )

    st.header("Le projet en 30 secondes")
    cols = st.columns(3)
    with cols[0]:
        card(
            "🎯 Objectif",
            "Prédire quelle équipe (blue ou red) gagnera un match de LoL à partir des "
            "champions, des joueurs (elo, mastery, KDA) et du contexte (patch, side).",
        )
    with cols[1]:
        card(
            "🧠 Approche JEV",
            "Un LLM fine-tuné en QLoRA qui sort directement "
            "<b>[P(blue), P(red)]</b> — une distribution calibrée sur des verbaliseurs, "
            "pas du texte libre à parser.",
        )
    with cols[2]:
        card(
            "⚖️ Comparaison",
            "Une baseline <b>XGBoost</b> sur les mêmes features et les mêmes métriques "
            "partagées, pour évaluer ce que le LLM apporte vraiment.",
        )

    st.header("Pipeline")
    st.markdown(_pipeline_html(), unsafe_allow_html=True)

    stats = load_project_stats()
    st.header("Chiffres clés")
    if stats["available"]:
        cols = st.columns(5)
        cols[0].metric("Matchs collectés", f"{stats['n_real']:,}".replace(",", " "))
        cols[1].metric("Colonnes du dataset", stats["n_columns"])
        cols[2].metric("Patches couverts", stats["n_patches"])
        cols[3].metric("Win rate blue side", f"{stats['blue_win_rate']:.1%}")
        cols[4].metric("Période", f"{stats['date_min']} → {stats['date_max']}")
        st.caption(
            f"Source : `data/processed/match_features_full.parquet` — statistiques "
            f"calculées sur les {stats['n_real']:,} vrais matchs API Riot "
            f"({stats['n_queues']} files de jeu : classée solo/duo, flex, draft).".replace(",", " ")
        )
        if stats["n_synthetic"] > 0:
            st.warning(
                f"⚠️ **Qualité des données** : {stats['n_synthetic']} matchs **synthétiques** "
                "(IDs `EUW1_9000000xxx` du script de tests, timestamps en secondes) sont "
                "mélangés aux vrais matchs dans `match_features_full.parquet`, "
                "`match_dataset.parquet` et `data/raw/matches/`. Pensez à régénérer les "
                "datasets processed en les excluant avant le prochain entraînement."
            )
    else:
        st.warning("Aucune donnée processed trouvée. Lancer d'abord le pipeline features.")

    st.header("Les deux modèles comparés")
    cols = st.columns(2)
    with cols[0]:
        card(
            "🌳 Baseline XGBoost",
            "Modèle tabulaire classique (gradient boosting) sur les features "
            "différentielles et matchups. Rapide, interprétable, sert de référence. "
            "<br/><i>État : entraîné, accuracy 0.70 sur données synthétiques.</i>",
        )
    with cols[1]:
        card(
            "🧠 Modèle JEV (Qwen2.5-3B-Instruct, QLoRA 4-bit)",
            "Entrée option B : prompt texte + bloc JSON structuré. Loss listwise sur "
            "les verbaliseurs <i>blue</i>/<i>red</i> + pénalité KL vers le modèle de base. "
            "<br/><i>État : code prêt, fine-tuning à exécuter sur GPU NVIDIA.</i>",
        )

    st.header("Décisions de conception figées")
    st.markdown(
        """
        - **Modèle** : Qwen2.5-3B-Instruct en QLoRA 4-bit (upgrade 7B possible)
        - **Entrée JEV** : option B = prompt texte + JSON structuré (`include_structured`)
        - **Loss** : listwise sur les verbaliseurs `" blue"` / `" red"` + pénalité KL
        - **Padding à gauche** pour que `logits[:, -1]` lise le dernier vrai token
        - **Anti-leakage** : features historiques sur matchs strictement antérieurs,
          split temporel (pas aléatoire) pour train/test
        - **Métriques partagées** dans `src/evaluation/metrics.py` (calibration d'abord)
        """
    )

    st.header("Avancement des phases")
    st.table(
        pd.DataFrame(
            [
                ["0 — Fondations", "✅ Terminée", "Structure, docs, conventions"],
                ["1 — Collecte API Riot", "✅ Validée en live", "28 854 vrais matchs collectés"],
                ["2 — Feature engineering", "✅ Terminée", "282 colonnes, anti-leakage testé"],
                ["3 — Baseline XGBoost", "✅ Terminée", "Métriques partagées"],
                ["4 — JEV (QLoRA)", "🟡 Code prêt", "Fine-tuning à lancer sur GPU"],
            ],
            columns=["Phase", "État", "Preuve"],
        )
    )

    st.header("Pour aller plus loin")
    st.markdown(
        """
        - Feuille de route : `PLAN.md` · Guide JEV pas à pas : `docs/jev_guide.md`
        - Reprise de session : `docs/HANDOFF.md` · Conventions : `CONVENTIONS.md`
        - Tests : `pytest tests/ -q` (82 attendus)
        - Utiliser la **navigation latérale** pour explorer les données, les features
          et les résultats des modèles (pages en construction).
        """
    )
    st.markdown(
        f"""<div style="text-align:center; color:{TEXT}; font-size:0.85em;
                     margin-top:32px; padding-top:12px; border-top:2px solid {YELLOW};">
            Dashboard généré localement — charte inspirée de Mistral ·
            {datetime.now(timezone.utc).strftime("%d/%m/%Y")}
        </div>""",
        unsafe_allow_html=True,
    )


main()
