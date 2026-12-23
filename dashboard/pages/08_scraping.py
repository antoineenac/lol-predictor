"""Page Scraping — les sources du corpus texte LoL et leurs volumes.

Le corpus `data/text/` alimente UNIQUEMENT le DAPT (adaptation de domaine du
LLM, voir page DAPT) — les prompts JEV viennent des features de matchs, pas
du scraping. Volumes mesurés en direct depuis les fichiers + dernières mesures
de la session scraping. Plan : `docs/scraping_plan.md`,
relevé détaillé : `docs/scraping_sources.md`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import ORANGE, RED, TEXT, apply_theme, card, hero, style_fig

ROOT = Path(__file__).resolve().parents[2]
TEXT_DIR = ROOT / "data" / "text"
CORPUS_STATS = TEXT_DIR / "corpus_stats.json"
TOKEN_TARGET = 100_000_000  # cible figée : 100M tokens dédupliqués de qualité

# Dernière mesure complète du corpus (session scraping, tokenizer Qwen2.5 réel).
# esports_games.txt a été ARCHIVÉ (décision utilisateur) → le corpus actif est
# maintenant 100 % Reddit + wiki officiel + Data Dragon + patch notes + lore.
# L'API Arctic Shift est en panne depuis le 2026-12-21 (issue #99, pas d'ETA) :
# les dumps mensuels BitTorrent prennent le relais pour Reddit.
MEASURED_TOKENS = 78_400_000
MEASURED_AT = "dernière mesure de la session scraping"
GROWTH_PER_HOUR = 6_000_000  # ~5-7M tokens/h via Reddit (quand l'API répond)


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


def main() -> None:
    """Rend la page Scraping."""
    apply_theme()
    hero(
        "🕷️ Scraping & corpus texte",
        "Les sources de texte League of Legends qui alimentent le DAPT "
        "(adaptation de domaine du LLM). Les prompts JEV viennent des features "
        "de matchs, pas du scraping.",
    )

    # ------------------------------------------------------------------
    st.header("État du corpus")
    cols = st.columns(4)
    cols[0].metric("Tokens mesurés", f"{MEASURED_TOKENS/1e6:.1f}M")
    cols[1].metric("Cible", "100M tokens")
    cols[2].metric("Progression", f"{MEASURED_TOKENS/TOKEN_TARGET:.0%}")
    cols[3].metric("Croissance", f"~{GROWTH_PER_HOUR/1e6:.0f}M tokens/h")
    st.progress(
        MEASURED_TOKENS / TOKEN_TARGET,
        text=f"{MEASURED_TOKENS/1e6:.1f}M / 100M tokens — mesure du {MEASURED_AT} "
        "(session scraping, tokenizer Qwen2.5 réel)",
    )
    st.caption(
        "Corpus en croissance live (collecte Reddit en cours). Dernière mesure complète : "
        f"{MEASURED_AT} — pour une mesure exacte à jour : "
        "`python -m src.data_collection.count_tokens` (stats dans "
        "`data/text/corpus_stats.json`). Cible figée : 100M tokens dédupliqués de qualité "
        "(Gururangan et al. 2020 : des gains DAPT même avec des corpus plus petits). "
        "Le corpus actif est maintenant 100 % Reddit + wiki officiel + Data Dragon + "
        "patch notes (esports_games archivé)."
    )

    # ------------------------------------------------------------------
    st.header("Les sources (corpus actif)")
    sources = pd.DataFrame(
        [
            {
                "Source": "💬 Reddit via Arctic Shift (API)",
                "Contenu": "Posts + commentaires, filtrés (score ≥ 2, ≥ 100 cars, deleted/removed et bots AutoMod exclus)",
                "Volume": "≈ 314 Mo · **~74M tokens** (l'essentiel du corpus)",
                "Script": "scrape_massive.py --reddit (via scrape_lol.py) — ⚠️ API en panne depuis le 2026-12-21 (HTTP 500/530, issue #99, pas d'ETA) : le scraper réessaie toutes les heures, les dumps (ligne suivante) prennent le relais",
            },
            {
                "Source": "🧲 Dumps mensuels Arctic Shift (BitTorrent)",
                "Contenu": "Reddit complet du mois en JSONL.zst (commentaires RC ~55 Go, posts RS ~17 Go), filtré localement sur les 8 subreddits LoL ciblés ; docs filtrés rejoignent les reddit_<sub>.txt existants (dédup cross-source API/dump via .seen partagé)",
                "Volume": "~72 Go/mois téléchargés (data/dumps/, gitignoré) · yield dump 2026-11 : 40,4M lignes posts → 2 222 docs écrits (~0,4M tokens), commentaires en cours",
                "Script": "fetch_dump.py (BitTorrent/libtorrent) + filter_dump.py (streaming zstd, checkpoint/reprise) — trackés dans le registre de jobs (page Scripts)",
            },
            {
                "Source": "📜 Patch notes (wiki officiel Riot)",
                "Contenu": "426 patch notes, de V0.8 beta (2011) à V26.x (2026), format <<<DOC>>>",
                "Volume": "6,53 Mo · **1,86M tokens** (collectés en ~4,5 min, zéro erreur)",
                "Script": "scrape_patchnotes.py — a servi de source de secours pendant la panne Arctic Shift",
            },
            {
                "Source": "📖 Lore & wiki officiel Riot",
                "Contenu": "Extracts MediaWiki en texte brut (zéro boilerplate) : 173 champions + mécaniques, runes, items, sorts, modes, monstres, et **lore Runeterra** (wiki_universe.txt : 1 811 pages régions/factions/champions)",
                "Volume": "~9,9 Mo · **~2,2M tokens** (dont lore ~2,0M collecté en ~37 min, zéro erreur)",
                "Script": "scrape_massive.py --wiki + scrape_wiki_extra.py (lore)",
            },
            {
                "Source": "🎮 Data Dragon (Riot)",
                "Contenu": "Sorts détaillés fr_FR (173 champions × passif + Q/W/E/R), champions (346 lignes), items (820 lignes)",
                "Volume": "~1,13 Mo · ~1 339 docs · **~339K tokens**",
                "Script": "scrape_lol.py (spells_detailed) — champions/items orphelins (script ad-hoc non versionné)",
            },
        ]
    )
    st.dataframe(sources, width="stretch", hide_index=True, height=340)
    st.caption(
        "Volumes Reddit déduits du total corpus moins les autres sources. "
        "**Archives (hors corpus DAPT)** : `esports_games.txt` (56 Mo / 20,8M tokens, "
        "template répétitif non reproductible) déplacé dans `data/text/_archive_esports/` "
        "(décision utilisateur) ; ancien wiki Fandom dans `data/text/_archive_fandom/`. "
        "Référence complète : `docs/scraping_sources.md` (sources 1 à 7)."
    )

    with st.expander("🗂️ Subreddits : validés dans l'archive vs morts") :
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                "**✅ Avec données** (sondes live) : `summonerschool` (le gros morceau : "
                "54,6 Mo / ~96K docs / 12,5M tokens), `leagueoflegends`, `lol`, "
                "`LeagueofLegendsMeta`, `lolesports`, `aram`, `urf`, `TopLane`."
            )
        with col2:
            st.markdown(
                "**❌ Morts dans l'archive Arctic Shift** : `TrueLoL` (fin 2013), "
                "`competitivelol` (2015), `midlane` (2016), `junglemain`/`ADCarry`/"
                "`supportmain` (aucune donnée). Ne pas les remettre dans les cibles."
            )

    st.markdown(
        """
        **Format de stockage** : un `.txt` par source/catégorie dans `data/text/` (gitignoré),
        documents séparés par le délimiteur `<<<DOC>>>` (corrige un bug de dédup sur textes
        multi-paragraphes) + sidecars `.seen` (hashes SHA1, zéro doublon) et
        `.checkpoint.json` (curseurs de reprise). Monitoring des runs dans `runs/`.
        **Déjà fait** : patch notes (426 notes), lore Runeterra (1 811 pages), dumps
        mensuels BitTorrent en cours. **Reste à faire (Phase 2/3)** : Liquipedia
        (API officielle), manifeste par source, dédup inter-sources, split train/valid
        pour la perplexité DAPT.
        """
    )

    # ------------------------------------------------------------------
    st.header("Volumes des fichiers (mesurés en direct)")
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
        style_fig(fig, "Top 10 fichiers par taille (live)")
        fig.update_layout(xaxis_title="Mo", height=400)
        st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    st.header("Qualité & fiabilité")
    cols = st.columns(2)
    with cols[0]:
        card(
            "🧹 Déduplication & checkpoints",
            "Chaque document écrit est hashé (SHA1) dans un index `.seen` — zéro doublon, "
            "y compris entre runs ; chaque source a un `.checkpoint.json` (curseur de "
            "pagination) pour reprendre après incident. Fin de l'append aveugle qui "
            "doublonnait l'ancien corpus.",
        )
    with cols[1]:
        card(
            "🛡️ Filtres qualité (Reddit)",
            "Score ≥ 2, longueur ≥ 100 caractères, exclusion `[deleted]`/`[removed]`, "
            "décodage des entités HTML, **bots AutoMod filtrés**, retry tenacity sur "
            "429/5xx/timeout (4xx non retryable). Objectif : pas de memes/toxicité "
            "dans le corpus DAPT.",
        )

    st.info(
        "📄 Plan complet : `docs/scraping_plan.md` · relevé détaillé des sources : "
        "`docs/scraping_sources.md` · comptage tokens : "
        "`python -m src.data_collection.count_tokens` · scraping massif : "
        "`python -m src.data_collection.scrape_massive --reddit --start 2024-01-01 --loop` · "
        "patch notes : `python -m src.data_collection.scrape_patchnotes` · "
        "lore wiki : `python -m src.data_collection.scrape_wiki_extra` · "
        "dumps : `fetch_dump.py` + `filter_dump.py`"
    )


main()
