"""Page DAPT — Domain-Adaptive Pretraining avant le fine-tuning JEV.

Explique ce qu'est le DAPT, la différence avec l'approche JEV naïve,
les données utilisées et l'ordre des étapes du pipeline complet.
Références : docs/scraping_plan.md, NOTES.md, src/models/jev/dapt.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.theme import DARK, ORANGE, TEXT, YELLOW, apply_theme, card, hero

ROOT = Path(__file__).resolve().parents[2]
DAPT_REPORT = ROOT / "models" / "dapt-test" / "dapt_report.json"


@st.cache_data
def load_dapt_report() -> dict | None:
    """Charge le rapport du premier run DAPT (smoke test) s'il existe."""
    if not DAPT_REPORT.exists():
        return None
    try:
        return json.loads(DAPT_REPORT.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def main() -> None:
    """Rend la page DAPT."""
    apply_theme()
    hero(
        "🎓 DAPT — adaptation de domaine",
        "Domain-Adaptive Pretraining : continuer le pré-entraînement du LLM sur du texte "
        "League of Legends AVANT le fine-tuning JEV sur les matchs.",
    )

    # ------------------------------------------------------------------
    st.header("1. C'est quoi, le DAPT ?")
    st.markdown(
        """
        Le **DAPT** (*Domain-Adaptive Pretraining*, Gururangan et al. 2020,
        ["Don't Stop Pretraining"](https://arxiv.org/abs/2004.10964)) est une technique
        simple : au lieu de fine-tuner un LLM généraliste directement sur la tâche cible,
        on **continue son pré-entraînement** (objectif causal LM classique : prédire le
        token suivant) sur un **grand corpus de texte du domaine** — ici tout ce qui
        parle de League of Legends : guides champions, mécaniques, discussions Reddit,
        données Data Dragon…

        Le papier montre des **gains même avec des corpus bien plus petits** que le
        pré-entraînement initial. Pour un domaine étroit comme LoL sur un modèle 3B,
        notre cible figée est **100M tokens dédupliqués de qualité** (1B en stretch goal,
        coût compute de plusieurs jours).
        """
    )
    st.markdown(
        f"""
        <div style="background:{DARK}; border-radius:10px; padding:16px 24px; color:white;
                    font-size:1.05em; text-align:center;">
            LLM généraliste → <b style="color:{YELLOW};">DAPT sur texte LoL</b>
            → modèle <b>adapté au domaine</b> → <b style="color:{YELLOW};">fine-tuning JEV</b>
            sur les matchs → [P(blue), P(red)]
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    st.header("2. DAPT + JEV vs approche JEV naïve")
    st.markdown(
        """
        L'approche **naïve** fine-tune le LLM de base directement sur les prompts de
        matchs. Le problème : le modèle doit apprendre **en même temps** le domaine LoL
        (vocabulaire, champions, rôles, méta) **et** la tâche de décision, avec seulement
        ~30K exemples de matchs. Résultat observé dans nos premiers runs : sur-apprentissage
        rapide (train loss 0.002, val log loss 1.31) et signal faible.
        """
    )
    comparison = pd.DataFrame(
        [
            {
                "": "Ordre",
                "JEV naïve": "Fine-tune direct sur les matchs",
                "DAPT + JEV": "DAPT sur le corpus texte D'ABORD, puis fine-tune JEV",
            },
            {
                "": "Données",
                "JEV naïve": "~30K prompts de matchs (features tabulaires mises en texte)",
                "DAPT + JEV": "100M tokens de texte LoL (wiki, Reddit, Data Dragon) PUIS les matchs",
            },
            {
                "": "Objectif d'apprentissage",
                "JEV naïve": "Domaine ET tâche de décision simultanément",
                "DAPT + JEV": "Domaine d'abord (causal LM), tâche de décision ensuite (loss JEV)",
            },
            {
                "": "Risque principal",
                "JEV naïve": "Sur-apprentissage, le modèle « apprend LoL » sur 30K exemples au lieu de prédire",
                "DAPT + JEV": "Corpus de mauvaise qualité (d'où les filtres de scraping)",
            },
            {
                "": "Coût",
                "JEV naïve": "Un fine-tune",
                "DAPT + JEV": "Un DAPT (réutilisable pour plusieurs fine-tunes) + un fine-tune",
            },
        ]
    )
    st.dataframe(comparison, width="stretch", hide_index=True, height=280)

    # ------------------------------------------------------------------
    st.header("3. Les données utilisées")
    cols = st.columns(2)
    with cols[0]:
        card(
            "📚 Le corpus (page Scraping)",
            "Tout le texte de `data/text/` : wiki officiel Riot (173 champions + ~70 pages "
            "mécanique), Reddit paginé via Arctic Shift (subs LoL + rôles), Data Dragon "
            "(champions, items, sorts). Cible : **100M tokens dédupliqués de qualité** — "
            "comptage réel avec le tokenizer Qwen2.5. Les filtres qualité du scraping "
            "(dédup, score/longueur min, bots exclus) garantissent un corpus exploitable.",
        )
    with cols[1]:
        card(
            "⚙️ Comment dapt.py l'utilise",
            "**Packing** : les documents sont tokenisés, concaténés avec EOS puis découpés "
            "en chunks de 512 tokens — aucun token perdu (l'ancienne version tronquait "
            "chaque ligne à 512 tokens et perdait l'essentiel des pages wiki). Stockage "
            "compact `array('i')` (~4 octets/token) pour packer 100M+ tokens sans exploser "
            "la RAM. Entraînement causal LM en **LoRA r=16** (lr 1e-4), checkpoint/reprise. "
            "Script : `python -m src.models.jev.dapt --epochs 1 --batch-size 2`.",
        )

    report = load_dapt_report()
    if report:
        history = report.get("history", [])
        st.markdown(
            f"""
            **Premier run DAPT (smoke test)** — `models/dapt-test/dapt_report.json` :
            {report.get('num_documents', '?'):,} documents, {report.get('epochs')} epoch,
            batch {report.get('batch_size')}, lr {report.get('learning_rate')},
            train loss finale **{history[-1].get('train_loss', float('nan')):.3f}**
            """.replace(",", " ")
            + " — valide le pipeline (chargement, packing, boucle, checkpoint), à relancer "
            "sur le corpus complet avec un split train/valid pour suivre la perplexité."
        )

    # ------------------------------------------------------------------
    st.header("4. Dans quel ordre ? Le pipeline complet")
    st.markdown(
        "L'ordre des étapes compte : chaque étape produit ce que la suivante consomme."
    )
    steps = [
        ("1", "📥 Matchs", "Collecte API Riot + enrichissement joueurs (rang, maîtrise, historique). Produire un maximum de matchs ENRICHIS."),
        ("2", "🛠️ Features", "Pipeline feature engineering anti-leakage → parquet (31 700+ matchs × 311 colonnes actuellement)."),
        ("3", "🕷️ Corpus texte", "Scraping wiki / Reddit / Data Dragon jusqu'à la cible 100M tokens (en cours, voir page Scraping)."),
        ("4", "🎓 DAPT", "Continued pretraining du modèle de base sur le corpus → base ADAPTÉE au domaine LoL. Mesurer la perplexité sur un split valid du corpus."),
        ("5", "🗂️ Dataset JEV", "Export `jev_dataset.jsonl` depuis le parquet (option B : prompt texte + JSON structuré)."),
        ("6", "🔍 Zero-shot", "Évaluer la base (adaptée DAPT) SANS fine-tuning : baseline gratuite, mesure de ce que le modèle sait déjà."),
        ("7", "🏋️ Fine-tuning JEV", "Loss listwise sur verbaliseurs + pénalité KL, split temporel, meilleur adaptateur selon val_log_loss."),
        ("8", "⚖️ Évaluation", "JEV vs XGBoost avec les métriques partagées (accuracy, log loss, Brier, AUC, ECE) — à armes égales."),
    ]
    for num, title, body in steps:
        st.markdown(
            f"""<div style="border-left:4px solid {ORANGE}; padding:6px 14px; margin:6px 0;
                         background:white; border-radius:0 8px 8px 0;">
                <b>{num}. {title}</b><br/><span style="color:{TEXT};">{body}</span></div>""",
            unsafe_allow_html=True,
        )
    st.caption(
        "Point clé : la base adaptée DAPT (étape 4) est RÉUTILISABLE — on pourra refaire "
        "plusieurs fine-tunes JEV (autres hyperparamètres, option A vs B) sans refaire le DAPT."
    )


main()
