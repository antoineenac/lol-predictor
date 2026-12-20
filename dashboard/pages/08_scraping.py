"""Page Scraping — les sources du corpus texte LoL et leurs volumes.

Le corpus `data/text/` alimente le DAPT (adaptation de domaine du modèle,
voir page DAPT) et le contexte des prompts JEV. Volumes calculés en direct
depuis les fichiers ; détails du plan dans `docs/scraping_plan.md`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import ORANGE, RED, TEXT, YELLOW, apply_theme, card, hero, style_fig

ROOT = Path(__file__).resolve().parents[2]
TEXT_DIR = ROOT / "data" / "text"
CORPUS_STATS = TEXT_DIR / "corpus_stats.json"
TOKEN_TARGET = 100_000_000  # cible figée : 100M tokens dédupliqués de qualité


@st.cache_data(ttl=60)
def load_corpus_files() -> pd.DataFrame:
    """Mesure les fichiers .txt du corpus en direct (taille, nb lignes)."""
    rows = []
    for path in sorted(TEXT_DIR.glob("*.txt")):
        size = path.stat().st_size
        with open(path, "rb") as f:
            n_lines = sum(1 for _ in f)
        rows.append({"Fichier": path.name, "Taille (Mo)": size / 1e6, "Lignes": n_lines})
    return pd.DataFrame(rows)


@st.cache_data
def load_corpus_stats() -> dict | None:
    """Charge le comptage tokens réel (tokenizer Qwen2.5) s'il existe."""
    if not CORPUS_STATS.exists():
        return None
    try:
        return json.loads(CORPUS_STATS.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def main() -> None:
    """Rend la page Scraping."""
    apply_theme()
    hero(
        "🕷️ Scraping & corpus texte",
        "Les sources de texte League of Legends qui alimentent le DAPT "
        "(adaptation de domaine) et le contexte des prompts JEV.",
    )

    # ------------------------------------------------------------------
    st.header("Les sources")
    cols = st.columns(2)
    with cols[0]:
        card(
            "📖 Wiki officiel Riot (wiki.leagueoflegends.com)",
            "API MediaWiki `prop=extracts&explaintext` → texte brut propre, zéro boilerplate. "
            "Couverture : **173 champions + ~70 pages de mécanique** (une requête par page, "
            "limite exlimit=1). Script : `scrape_lol.py`. "
            "<br/><i>Le wiki Fandom a été abandonné (pas d'extension TextExtracts, HTML plein "
            "de navigation) — archive dans `data/text/_archive_fandom/`.</i>",
        )
        card(
            "💬 Reddit via l'API Arctic Shift",
            "`comments/search` **paginé par subreddit + fenêtres temporelles** `after`/`before` "
            "(archive depuis fin 2014), curseur persisté (reprise sur incident). Subreddits "
            "prioritaires : leagueoflegends, summonerschool, LeagueofLegendsMeta, TrueLoL, "
            "competitivelol + subs de rôles. Scripts : `scrape_massive.py`, `scrape_lol.py`. "
            "<br/><i>Levier principal vers les 100M tokens : ~50–60 tokens/commentaire → "
            "1M commentaires ≈ 50–60M tokens.</i>",
        )
    with cols[1]:
        card(
            "🎮 Data Dragon (Riot)",
            "Données statiques du jeu : champions, items, sorts détaillés "
            "(`champions_data_dragon.txt`, `items_data_dragon.txt`, `wiki_spells_detailed.txt`). "
            "Source de référence pour les sorts (les extracts wiki ont les sections "
            "« Abilities » vides, templatisées).",
        )
        card(
            "⚠️ esports_games.txt (legacy)",
            "20,8M tokens mais **template répétitif** (139K lignes quasi identiques, champ "
            "patch vide) et **non reproductible** (aucun script versionné). Diversité "
            "effective quasi nulle malgré 88 % du volume brut. "
            "<br/><i>Phase 2 : régénérer via script versionné ou déprécier.</i>",
        )

    st.markdown(
        """
        **Prévu (Phase 2)** : patch notes officielles Riot (~1–5M tokens), Liquipedia via
        son API officielle (~0,5–2M tokens), wiki complet par catégories.
        **Phase 3** : manifeste par source, dédup inter-sources, split train/valid
        pour mesurer la perplexité DAPT.
        """
    )

    # ------------------------------------------------------------------
    st.header("Volumes du corpus (mesurés en direct)")
    files = load_corpus_files()
    if files.empty:
        st.warning("Aucun fichier .txt dans data/text/.")
    else:
        total_mo = files["Taille (Mo)"].sum()
        cols = st.columns(3)
        cols[0].metric("Fichiers .txt", len(files))
        cols[1].metric("Volume total", f"{total_mo:.1f} Mo")
        cols[2].metric("Lignes de texte", f"{int(files['Lignes'].sum()):,}".replace(",", " "))

        top = files.nlargest(10, "Taille (Mo)").sort_values("Taille (Mo)")
        fig = go.Figure(
            go.Bar(
                x=top["Taille (Mo)"],
                y=top["Fichier"],
                orientation="h",
                marker_color=ORANGE,
                hovertemplate="%{y}<br>%{x:.2f} Mo<extra></extra>",
            )
        )
        style_fig(fig, "Top 10 fichiers par taille")
        fig.update_layout(xaxis_title="Mo", height=400)
        st.plotly_chart(fig, width="stretch")

        stats = load_corpus_stats()
        if stats:
            total_tokens = sum(f.get("tokens", 0) for f in stats.get("files", {}).values())
            progress = min(1.0, total_tokens / TOKEN_TARGET)
            st.markdown("**Progression vers la cible de 100M tokens** (comptage tokenizer réel)")
            st.progress(progress, text=f"{total_tokens/1e6:.1f}M / 100M tokens ({progress:.0%})")
            st.caption(
                "Comptage réel avec le tokenizer Qwen2.5-3B (`corpus_stats.json`, "
                "`python -m src.data_collection.count_tokens`). Attention : ce comptage date "
                "de sa dernière exécution — les scrapes Reddit en cours l'enrichissent "
                "continuellement (relancer le comptage pour une mesure à jour). "
                "La cible 100M tokens dédupliqués de qualité est figée "
                "(Gururangan et al. 2020 : des gains DAPT même avec des corpus plus petits)."
            )

    # ------------------------------------------------------------------
    st.header("Qualité & fiabilité du scraping")
    cols = st.columns(2)
    with cols[0]:
        card(
            "🧹 Déduplication & checkpoints",
            "Chaque texte écrit est hashé dans un index `.seen` (zéro doublon, y compris "
            "entre runs) ; chaque source a un `.checkpoint.json` (curseur de pagination) "
            "pour reprendre après incident. Fin de l'append aveugle qui doublonnait "
            "l'ancien corpus.",
        )
    with cols[1]:
        card(
            "🛡️ Filtres qualité (Reddit)",
            "Score minimum, longueur minimum, exclusion `[deleted]`/`[removed]`, décodage "
            "des entités HTML, **bots AutoMod filtrés**, retry tenacity sur 429/5xx/timeout "
            "(4xx non retryable). Objectif : pas de memes/toxicité dans le corpus DAPT.",
        )

    st.info(
        "📄 Plan complet et commandes : `docs/scraping_plan.md` · comptage tokens : "
        "`python -m src.data_collection.count_tokens` · scraping massif : "
        "`python -m src.data_collection.scrape_massive --reddit --start 2024-01-01`"
    )


main()
