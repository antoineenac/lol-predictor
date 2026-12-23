"""Page Modèle JEV — le modèle de décision, son fonctionnement, le fine-tuning.

Contenu :
1. Qu'est-ce qu'un modèle de décision JEV (LLM-as-Jev) et comment ça marche.
2. L'entrée option B (prompt texte + JSON structuré) avec un vrai exemple.
3. La loss JEV (listwise + pénalité KL) et le setup de fine-tuning.
4. Les résultats de la première tentative (honnêtes, sur petit échantillon).
5. La feuille de route : on recommence avec des données plus complètes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import DARK, ORANGE, RED, TEXT, YELLOW, apply_theme, card, hero, style_fig

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
JSONL = ROOT / "data" / "processed" / "jev_dataset.jsonl"


@st.cache_data
def load_training_reports() -> list[dict]:
    """Charge les training_report.json des premières tentatives JEV."""
    reports = []
    for run_dir in sorted(MODELS_DIR.glob("jev-*")):
        report_path = run_dir / "training_report.json"
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["run"] = run_dir.name
                reports.append(report)
            except (json.JSONDecodeError, OSError):
                continue
    return reports


@st.cache_data
def load_example_prompt(max_lines: int = 4000) -> tuple[str, int]:
    """Choisit le meilleur exemple de prompt du dataset JEV (scan scoré).

    Score : pénalise les noms « Inconnu », récompense les rangs variés,
    les matchups par rôle et les différentielles non nulles.

    Returns:
        Tuple (prompt, score) — le prompt le mieux scoré parmi les
        ``max_lines`` premières lignes.
    """
    if not JSONL.exists():
        return "", -1
    tiers = ("Fer", "Bronze", "Argent", "Or", "Platine", "Diamant",
             "Émeraude", "Master", "Challenger")
    best_prompt, best_score = "", -10**9
    with open(JSONL, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            try:
                prompt = json.loads(line).get("input", "")
            except json.JSONDecodeError:
                continue
            score = -3 * prompt.count("Inconnu")
            score += sum(prompt.count(t) for t in tiers)
            score += prompt.count("winrate champion")
            m = re.search(r'"blue_matchup_winrate_by_role":\{([^}]*)\}', prompt)
            if m:
                score += 2 * m.group(1).count(":")
            if '"diff_rank_score_mean":0.0' not in prompt:
                score += 2
            if score > best_score:
                best_score, best_prompt = score, prompt
    return best_prompt, best_score


@st.cache_data
def count_jsonl_examples() -> int:
    """Compte les exemples du dataset JEV."""
    if not JSONL.exists():
        return 0
    with open(JSONL, encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    """Rend la page Modèle JEV."""
    apply_theme()
    hero(
        "🧠 Modèle JEV",
        "Un LLM fine-tuné qui sort directement [P(blue), P(red)] calibré — "
        "pas du texte libre à parser. Fonctionnement, fine-tuning et premiers résultats.",
    )

    # ------------------------------------------------------------------
    st.header("1. Qu'est-ce qu'un modèle de décision JEV ?")
    st.markdown(
        """
        Un LLM définit une distribution de probabilité sur le **prochain token**
        (vocabulaire de ~150 000 tokens). L'approche **JEV** (*LLM-as-Jev*,
        [arXiv 2610.02076](https://arxiv.org/abs/2610.02076)) consiste à
        **restreindre cette distribution à un ensemble fini d'options** via des
        tokens « verbaliseurs » — ici `" blue"` et `" red"` :
        """
    )
    st.markdown(
        f"""
        <div style="background:{DARK}; border-radius:10px; padding:18px 24px; color:white;
                    font-family:monospace; font-size:0.95em; line-height:1.9;">
            logits du dernier token (vocab ~150k)<br/>
            <span style="color:{YELLOW};">&nbsp;&nbsp;&nbsp;&nbsp;↓ log-softmax restreint aux verbaliseurs</span><br/>
            P(<span style="color:#7FB3FF;"> blue</span>) + P(<span style="color:#FF8A80;"> red</span>) = 1<br/>
            <b>→ distribution de décision [P(blue), P(red)] directement exploitable</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        - **Pas de parsing** : la sortie est déjà une distribution calibrée sur les options.
        - **Padding à GAUCHE obligatoire** : la loss lit `logits[:, -1, :]` (dernier vrai token) ;
          avec du padding à droite elle lirait un token de padding.
        - **Verbaliseurs avec espace** (`" blue"`) : en début de réponse, le token est `" blue"`
          et non `"blue"` — vérifié par `find_verbalizer_tokens`.
        """
    )

    # ------------------------------------------------------------------
    st.header("2. L'entrée : option B (texte + JSON structuré)")
    st.markdown(
        """
        Chaque match est converti en prompt par `src/feature_engineering/encoder.py` :
        un **descriptif texte** des deux équipes (champions, rang, maîtrise, winrates)
        **+ un bloc JSON structuré** de features clés (différentielles blue − red,
        matchups par rôle). Le flag `include_structured` permet l'A/B test option A vs B.
        Voici un **vrai prompt** de notre dataset :
        """
    )
    prompt, score = load_example_prompt()
    if prompt:
        st.code(prompt[:1800] + ("\n…" if len(prompt) > 1800 else ""), language="text")
        st.caption(
            f"Exemple sélectionné par score parmi les 4 000 premiers exemples "
            f"(score {score} : rangs, matchups, différentielles ; les noms « Inconnu » "
            "sont pénalisés)."
        )
        if "Inconnu" in prompt:
            st.warning(
                "⚠️ **Bug connu dans l'export du dataset** : les noms de champions "
                "apparaissent comme « Inconnu » dans TOUS les prompts actuels. Cause : "
                "`scripts/build_jev_dataset.py` exporte depuis `match_dataset.parquet`, "
                "dont le pipeline retire les colonnes `*_champion_name` — alors que "
                "`match_features_full.parquet` les contient. Correctif proposé : exporter "
                "depuis `match_features_full.parquet` (comme documenté dans "
                "`docs/jev_guide.md`) et régénérer le JSONL. Signalé à la session data."
            )
    n_examples = count_jsonl_examples()
    st.caption(
        f"Dataset JEV actuel : **{n_examples:,}** exemples "
        f"(`data/processed/jev_dataset.jsonl`).".replace(",", " ")
    )

    # ------------------------------------------------------------------
    st.header("3. La loss JEV et le fine-tuning")
    cols = st.columns(2)
    with cols[0]:
        card(
            "📐 Loss listwise + pénalité KL",
            "La loss compare la distribution de décision [P(blue), P(red)] à la cible "
            "(one-hot du vainqueur) — cross-entropy **sur les options**, pas sur tout le "
            "vocabulaire. Une **pénalité KL** optionnelle maintient le modèle proche des "
            "probabilités du modèle de base : préserve le calibrage et évite l'oubli "
            "catastrophique. Astuce VRAM : la référence KL est obtenue en désactivant les "
            "adaptateurs LoRA sur le MÊME modèle (`disable_adapter_layers`).",
        )
    with cols[1]:
        card(
            "⚙️ Setup de fine-tuning",
            "Modèle : **Qwen2.5-3B-Instruct** · adaptateurs **LoRA r=16, alpha=32** "
            "(seuls ~1-5 % des poids s'entraînent). Le 4-bit QLoRA n'est pas supporté sur "
            "Windows (bitsandbytes/triton) → **LoRA float16** sur GPU NVIDIA. "
            "Hyperparamètres des premières tentatives : lr 2e-4, batch 1, grad accumulation 4, "
            "kl_weight 0.1, 1–3 epochs. Validation sur **split temporel**, meilleur adaptateur "
            "sauvegardé selon `val_log_loss` (+ `training_report.json`).",
        )

    # ------------------------------------------------------------------
    st.header("4. Résultats de la première tentative")
    st.markdown(
        """
        Premiers runs effectués sur **petit échantillon** (validation ~160 matchs) — à prendre
        comme des **smoke tests** qui valident le pipeline, pas comme des résultats finaux.
        On recommencera avec des données plus complètes (section 5).
        """
    )
    reports = load_training_reports()
    if reports:
        rows = []
        for report in reports:
            history = report.get("history", [])
            best = min(history, key=lambda h: h.get("val_log_loss", 99)) if history else {}
            rows.append(
                {
                    "Run": report["run"],
                    "Epochs": report.get("epochs"),
                    "KL weight": report.get("kl_weight"),
                    "Train loss (final)": (
                        f"{history[-1].get('train_loss', float('nan')):.3f}" if history else "—"
                    ),
                    "Val log loss (meilleur)": (
                        f"{best.get('val_log_loss', float('nan')):.3f}" if best else "—"
                    ),
                    "Val accuracy": (
                        f"{best.get('val_accuracy', float('nan')):.3f}" if best else "—"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            height=35 * (len(rows) + 1) + 10,
        )

        fig = go.Figure()
        for report in reports:
            history = report.get("history", [])
            if len(history) > 1:
                fig.add_trace(
                    go.Scatter(
                        x=[h["epoch"] + 1 for h in history],
                        y=[h["val_log_loss"] for h in history],
                        mode="lines+markers",
                        name=f"{report['run']} (val log loss)",
                    )
                )
        if fig.data:
            style_fig(fig, "Val log loss par epoch (plus bas = mieux)")
            fig.add_hline(
                y=0.693,
                line_dash="dash",
                line_color=RED,
                annotation_text="hasard (log loss d'une proba 50/50)",
            )
            fig.update_layout(xaxis_title="Epoch", yaxis_title="Val log loss", height=350)
            st.plotly_chart(fig, width="stretch")

        st.markdown(
            """
            **Lecture honnête de ces premiers runs :**
            - `jev-test` (KL=0) : train loss 0.002 contre val log loss 1.31 → **sur-apprentissage**
              massif, la pénalité KL est nécessaire.
            - `jev-v1` (1 epoch, KL=0.1) : val log loss 0.98, accuracy 0.54 — mieux que le hasard
              mais loin du compte.
            - `jev-v3` (3 epochs, KL=0.1) : val log loss **0.697** (meilleur), accuracy stable à
              **0.52** ≈ hasard (50 %) sur ~160 matchs de validation.
            - Baseline XGBoost sur 60 matchs : accuracy 0.58, AUC 0.63, log loss 0.68.
            - Conclusion : le **pipeline fonctionne de bout en bout** (loss qui descend, KL qui
              régularise, checkpoints, rapports), mais le signal est faible sur ces petits
              échantillons — d'où la reprise avec des données plus complètes.
            """
        )
    else:
        st.info("Aucun training_report.json trouvé dans models/jev-*.")

    # ------------------------------------------------------------------
    st.header("5. On recommence avec des données plus complètes")
    st.markdown(
        """
        **Pourquoi les premiers runs étaient limités :** la plupart des prompts montrent
        « non classé » partout — l'enrichissement joueurs (rang/maîtrise) ne couvre qu'une
        petite fraction des matchs, et les premiers fine-tunes utilisaient un sous-ensemble
        réduit. **Le plan pour la reprise, dans l'ordre :**
        """
    )
    steps = [
        (
            "1",
            "📥 Collecte & enrichissement",
            "Continuer la collecte de matchs (31 700+ déjà) et surtout **étendre "
            "l'enrichissement joueurs** (rang, maîtrise, historique) — levier n°1 : les "
            "features joueurs sont actuellement imputées pour ~99 % des matchs.",
        ),
        (
            "2",
            "🕷️ Corpus texte (page Scraping)",
            "Atteindre la cible de **100M tokens** de texte LoL de qualité (wiki officiel, "
            "Reddit paginé, Data Dragon…).",
        ),
        (
            "3",
            "🎓 DAPT (page DAPT)",
            "Adaptation de domaine du modèle de base sur ce corpus AVANT le fine-tuning JEV — "
            "le modèle assimile le vocabulaire et les concepts LoL.",
        ),
        (
            "4",
            "🗂️ Export dataset JEV",
            "Régénérer `jev_dataset.jsonl` depuis le parquet features à jour (option B : "
            "texte + JSON structuré).",
        ),
        (
            "5",
            "🔍 Zero-shot d'abord",
            "Évaluer le modèle de base SANS entraînement (baseline gratuite du paper) pour "
            "mesurer ce qu'il sait déjà.",
        ),
        (
            "6",
            "🏋️ Fine-tuning JEV",
            "Fine-tuner depuis la base adaptée DAPT, loss listwise + KL, validation "
            "temporelle, meilleur adaptateur sauvegardé.",
        ),
        (
            "7",
            "⚖️ Évaluation finale",
            "Comparer JEV vs XGBoost avec les **métriques partagées** "
            "(`src/evaluation/metrics.py`) : accuracy, log loss, Brier, AUC, calibration (ECE).",
        ),
    ]
    for num, title, body in steps:
        st.markdown(
            f"""<div style="border-left:4px solid {ORANGE}; padding:6px 14px; margin:6px 0;
                         background:white; border-radius:0 8px 8px 0;">
                <b>{num}. {title}</b><br/><span style="color:{TEXT};">{body}</span></div>""",
            unsafe_allow_html=True,
        )


main()
