"""Page Données — ce qu'on collecte (API Riot) et les features qu'on en extrait.

Deux parties :
1. Les données récoltées : matchs bruts match-v5, contextes joueurs
   (rang, maîtrise), corpus texte — avec volumes, couverture et plots.
2. Les features extraites : familles de features du pipeline, principe
   anti-leakage et corrélations avec le label.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import (
    DARK,
    ORANGE,
    RED,
    YELLOW,
    apply_theme,
    card,
    hero,
    style_fig,
)

ROOT = Path(__file__).resolve().parents[2]
PARQUET = ROOT / "data" / "processed" / "match_features_full.parquet"
PLAYERS_DIR = ROOT / "data" / "raw" / "players"
MATCHES_DIR = ROOT / "data" / "raw" / "matches"
PLAYERS_PARQUET_DIR = ROOT / "data" / "raw" / "players_parquet"


@st.cache_data(ttl=300)
def load_raw_collection_stats() -> dict:
    """Mesure la collecte brute en direct (matchs, plateformes, contextes parquet).

    Returns:
        Dict avec n_matches, regions (dict plateforme -> nb), parquet_parts,
        parquet_mb.
    """
    stats = {"n_matches": 0, "regions": {}, "parquet_parts": 0, "parquet_mb": 0.0}
    if MATCHES_DIR.exists():
        files = list(MATCHES_DIR.glob("*.json"))
        stats["n_matches"] = len(files)
        regions: dict[str, int] = {}
        for f in files:
            region = f.name.split("_")[0]
            regions[region] = regions.get(region, 0) + 1
        stats["regions"] = regions
    if PLAYERS_PARQUET_DIR.exists():
        parts = list(PLAYERS_PARQUET_DIR.glob("*.parquet"))
        stats["parquet_parts"] = len(parts)
        stats["parquet_mb"] = sum(p.stat().st_size for p in parts) / 1e6
    return stats

QUEUE_NAMES = {400: "Normal Draft", 420: "Classée Solo/Duo", 440: "Classée Flex"}
RANK_ORDER = [
    "IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD",
    "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER", "UNRANKED",
]
ROLES = ("top", "jungle", "middle", "bottom", "utility")


@st.cache_data
def load_matches() -> pd.DataFrame:
    """Charge le dataset features complet (une ligne par match)."""
    return pd.read_parquet(PARQUET)


@st.cache_data
def load_player_contexts() -> pd.DataFrame:
    """Charge les contextes joueurs enrichis (rang, maîtrise) depuis le raw.

    Returns:
        DataFrame avec match_id, puuid et rank_tier par contexte joueur.
    """
    records = []
    for filepath in sorted(PLAYERS_DIR.glob("*.json")):
        with open(filepath, encoding="utf-8") as f:
            ctx = json.load(f)
        records.append(
            {
                "match_id": ctx.get("match_id"),
                "puuid": ctx.get("puuid"),
                "rank_tier": ctx.get("rank_tier") or "UNRANKED",
            }
        )
    return pd.DataFrame(records)


def classify_features(columns: list[str]) -> dict[str, list[str]]:
    """Range les colonnes du dataset par famille de features.

    Args:
        columns: Noms de colonnes du parquet processed.

    Returns:
        Dict famille -> liste de colonnes.
    """
    families: dict[str, list[str]] = {}
    for col in columns:
        if col in ("match_id", "blue_win", "game_creation_timestamp"):
            family = "Identifiants & label"
        elif col.endswith("_champion_name"):
            family = "Noms de champions (lisibilité)"
        elif col.startswith("diff_"):
            family = "Différentielles (blue − red)"
        elif "matchup" in col:
            family = "Matchups (duels de lane)"
        elif col.startswith(("blue_", "red_")) and any(
            key in col for key in ("rank", "mastery", "hist_")
        ):
            family = "Joueurs (rang, maîtrise, historique)"
        elif "champion" in col or "winrate" in col:
            family = "Champions (ids, winrates historiques)"
        else:
            family = "Contexte (patch, file, rôles)"
        families.setdefault(family, []).append(col)
    return families


def main() -> None:
    """Rend la page Données."""
    apply_theme()
    hero(
        "📊 Données",
        "Ce qu'on récolte via l'API Riot, et les features qu'on en extrait "
        "sans leakage pour prédire l'issue des matchs.",
    )

    df = load_matches()
    contexts = load_player_contexts()

    # ------------------------------------------------------------------
    st.header("Ce qu'on collecte")
    cols = st.columns(3)
    with cols[0]:
        card(
            "📥 Matchs bruts (API Riot match-v5)",
            f"<b>{len(df):,}</b> matchs stockés en JSON dans <code>data/raw/matches/</code>. "
            "Chaque match contient ~150 champs par joueur : KDA, CS, or, dégâts, vision, "
            "items, runes, sorts, pings… plus les équipes, la durée, la file et le patch.".replace(",", " "),
        )
    with cols[1]:
        card(
            "🎖️ Contextes joueurs (enrichissement)",
            f"<b>{len(contexts):,}</b> contextes dans <code>data/raw/players/</code> : rang "
            "(tier, division, LP), maîtrise champion (niveau, points) et stats du match, "
            "récupérés via league-v4 et champion-mastery-v4.".replace(",", " "),
        )
    with cols[2]:
        card(
            "📚 Corpus texte (data/text/)",
            "Wiki LoL officiel (dont lore Runeterra), Reddit (API + dumps mensuels), "
            "Data Dragon, patch notes : corpus de **~78M tokens** pour le **DAPT** "
            "(adaptation de domaine du LLM — voir pages Scraping et DAPT). "
            "Cible : 100M tokens.",
        )

    # ------------------------------------------------------------------
    st.header("Volumes")
    n_patches = df["patch_version"].nunique()
    ts = df["game_creation_timestamp"].astype("int64")
    ts = ts.where(ts < 1e11, ts // 1000)
    dates = pd.to_datetime(ts, unit="s", utc=True)
    cols = st.columns(5)
    cols[0].metric("Matchs", f"{len(df):,}".replace(",", " "))
    cols[1].metric("Contextes joueurs", f"{len(contexts):,}".replace(",", " "))
    cols[2].metric("Joueurs distincts", f"{contexts['puuid'].nunique():,}".replace(",", " "))
    cols[3].metric("Patches", n_patches)
    cols[4].metric("Période", f"{dates.min():%d/%m/%Y} → {dates.max():%d/%m/%Y}")
    st.caption(
        "Métriques ci-dessus calculées sur le dataset features (parquet processed, "
        "généré par le pipeline)."
    )

    # --- Collecte brute, mesurée en direct ---------------------------------
    raw = load_raw_collection_stats()
    st.markdown("**📥 Collecte brute en direct** (`data/raw/`, rafraîchi toutes les 5 min)")
    rcols = st.columns(4)
    rcols[0].metric("Matchs bruts collectés", f"{raw['n_matches']:,}".replace(",", " "))
    rcols[1].metric("Plateformes / régions", len(raw["regions"]))
    rcols[2].metric("Contextes joueurs (parquet)", f"{raw['parquet_mb']:.0f} Mo")
    rcols[3].metric("Parts parquet joueurs", f"{raw['parquet_parts']:,}".replace(",", " "))
    top_regions = sorted(raw["regions"].items(), key=lambda kv: -kv[1])[:6]
    regions_txt = " · ".join(f"{r} : {n:,}".replace(",", " ") for r, n in top_regions)
    st.caption(
        f"Top plateformes : {regions_txt}. Checkpoints par région : "
        "`data/raw/checkpoint_region_*.json` (collecte multi-région via "
        "`scripts/launch_multi_region_collection.py`). "
        f"⚠️ Le dataset features ci-dessus ({len(df):,} matchs) peut être en retard sur "
        "la collecte brute : **vérifier la page Scripts qu'aucun pipeline n'est déjà en "
        "cours** avant de relancer `python -m src.feature_engineering.pipeline` "
        "(ne jamais lancer deux pipelines en parallèle)."
    )

    # ------------------------------------------------------------------
    st.header("Couverture temporelle et files de jeu")
    col1, col2 = st.columns(2)

    with col1:
        per_patch = (
            df.groupby(["patch_ordinal", "patch_version"]).size().reset_index(name="n")
            .sort_values("patch_ordinal")
        )
        fig = go.Figure(
            go.Bar(
                x=per_patch["patch_version"],
                y=per_patch["n"],
                marker_color=ORANGE,
                hovertemplate="%{x}<br>%{y} matchs<extra></extra>",
            )
        )
        style_fig(fig, "Matchs collectés par patch")
        fig.update_layout(xaxis_title="Patch", yaxis_title="Matchs", height=380)
        st.plotly_chart(fig, width="stretch")

    with col2:
        per_queue = df["queue_id"].value_counts().rename_axis("queue").reset_index(name="n")
        per_queue["file"] = per_queue["queue"].map(QUEUE_NAMES).fillna(
            per_queue["queue"].astype(str)
        )
        fig = go.Figure(
            go.Pie(
                labels=per_queue["file"],
                values=per_queue["n"],
                hole=0.45,
                marker_colors=[ORANGE, YELLOW, RED],
                textinfo="label+percent",
                hovertemplate="%{label}<br>%{value} matchs<extra></extra>",
            )
        )
        style_fig(fig, "Répartition par file de jeu")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    st.header("Champions les plus joués")
    name_cols = [f"{side}_{role}_champion_name" for side in ("blue", "red") for role in ROLES]
    long = df[name_cols + ["blue_win"]].melt(
        id_vars="blue_win", var_name="col", value_name="champion"
    )
    long["win"] = np.where(
        long["col"].str.startswith("blue_"), long["blue_win"], 1 - long["blue_win"]
    )
    top = (
        long.groupby("champion")
        .agg(n=("champion", "size"), winrate=("win", "mean"))
        .nlargest(15, "n")
        .reset_index()
        .sort_values("n")
    )
    fig = go.Figure(
        go.Bar(
            x=top["n"],
            y=top["champion"],
            orientation="h",
            marker=dict(
                color=top["winrate"],
                colorscale=[[0, RED], [0.5, YELLOW], [1, ORANGE]],
                cmin=0.4,
                cmax=0.6,
                colorbar=dict(title="Winrate"),
            ),
            hovertemplate="%{y}<br>%{x} parties<br>winrate %{marker.color:.1%}<extra></extra>",
        )
    )
    style_fig(fig, "Top 15 champions (couleur = winrate une fois joué)")
    fig.update_layout(xaxis_title="Parties jouées", height=450)
    st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    st.header("Enrichissement joueurs : rang et maîtrise")
    n_covered = contexts["match_id"].nunique()
    coverage = n_covered / len(df)
    cols = st.columns(3)
    cols[0].metric("Matchs enrichis", f"{n_covered:,}".replace(",", " "))
    cols[1].metric("Couverture", f"{coverage:.1%}")
    cols[2].metric("Joueurs distincts", f"{contexts['puuid'].nunique():,}".replace(",", " "))

    rank_dist = (
        contexts["rank_tier"].value_counts().reindex(RANK_ORDER).dropna().reset_index()
    )
    rank_dist.columns = ["rang", "n"]
    fig = go.Figure(
        go.Bar(
            x=rank_dist["rang"],
            y=rank_dist["n"],
            marker_color=ORANGE,
            hovertemplate="%{x}<br>%{y} contextes<extra></extra>",
        )
    )
    style_fig(fig, "Distribution des rangs (contextes enrichis)")
    fig.update_layout(xaxis_title="Rang", yaxis_title="Contextes", height=350)
    st.plotly_chart(fig, width="stretch")

    if coverage < 0.5:
        st.warning(
            f"⚠️ **Limite actuelle** : seuls {coverage:.1%} des matchs ont un enrichissement "
            "rang/maîtrise. Pour les autres, les features joueurs sont imputées "
            "(valeurs neutres). Étendre la collecte d'enrichissement "
            "(league-v4 + champion-mastery-v4) est le levier n°1 pour améliorer "
            "la qualité des features joueurs."
        )

    # ------------------------------------------------------------------
    st.header("Features extraites")
    st.markdown(
        "Le pipeline (`src/feature_engineering/pipeline.py`) transforme chaque match brut "
        "en une ligne de features. **Principe anti-leakage** : toutes les features "
        "historiques (winrates champions, matchups, historique joueurs) sont calculées "
        "uniquement sur les matchs **strictement antérieurs** — jamais sur le match "
        "courant ni le futur."
    )

    families = classify_features(list(df.columns))
    rows = [
        {
            "Famille": fam,
            "Nb colonnes": len(cols),
            "Exemples": ", ".join(f"`{c}`" for c in cols[:3]),
        }
        for fam, cols in sorted(families.items(), key=lambda kv: -len(kv[1]))
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Features les plus corrélées avec la victoire (blue_win)")
    numeric = df.select_dtypes("number").columns
    exclude = {"blue_win", "game_creation_timestamp", "patch_ordinal", "queue_id"}
    corr = (
        df[[c for c in numeric if c not in exclude]]
        .corrwith(df["blue_win"])
        .dropna()
    )
    top_corr = corr.reindex(corr.abs().nlargest(12).index).sort_values()
    fig = go.Figure(
        go.Bar(
            x=top_corr.values,
            y=top_corr.index,
            orientation="h",
            marker_color=[ORANGE if v >= 0 else DARK for v in top_corr.values],
            hovertemplate="%{y}<br>corrélation %{x:.3f}<extra></extra>",
        )
    )
    style_fig(fig, "Corrélation de Pearson avec blue_win (orange = positive)")
    fig.update_layout(xaxis_title="Corrélation", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Corrélations descriptives (une ligne par match) — elles ne préjugent pas de "
        "l'importance dans un modèle multivarié comme XGBoost."
    )


main()
