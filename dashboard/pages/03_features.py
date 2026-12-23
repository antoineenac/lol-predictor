"""Page Features — les features construites, illustrées sur un match réel.

Contenu :
1. Le principe anti-leakage et les règles d'imputation.
2. Les familles de features (tableau exhaustif + dictionnaire des colonnes).
3. Le walkthrough complet d'UN match réel de nos données : compositions,
   duels de lane, features joueurs, contexte, différentielles, verdict.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import DARK, ORANGE, RED, TEXT, apply_theme, card, hero, style_fig

ROOT = Path(__file__).resolve().parents[2]
PARQUET = ROOT / "data" / "processed" / "match_features_full.parquet"

ROLES = [("top", "Top"), ("jungle", "Jungle"), ("middle", "Mid"), ("bottom", "ADC"), ("utility", "Support")]
QUEUE_NAMES = {400: "Normal Draft", 420: "Classée Solo/Duo", 440: "Classée Flex"}
SIDE_COLORS = {"blue": "#2563EB", "red": RED}  # couleurs sémantiques d'équipe
MIN_CHAMPION_GAMES = 5   # cf. compute_champion_winrates
MIN_MATCHUP_GAMES = 3   # cf. compute_matchup_winrates


@st.cache_data
def load_features() -> pd.DataFrame:
    """Charge le dataset features complet (une ligne par match)."""
    return pd.read_parquet(PARQUET)


# ---------------------------------------------------------------------------
# Classification et description des colonnes (dictionnaire exhaustif)
# ---------------------------------------------------------------------------

def classify_column(col: str) -> str:
    """Range une colonne dans sa famille de features."""
    if col in ("match_id", "blue_win", "game_creation_timestamp"):
        return "Identifiants & label"
    if col.endswith("_champion_name"):
        return "Compositions (noms, lisibilité)"
    if col.startswith("diff_"):
        return "Différentielles (blue − red)"
    if "matchup" in col:
        return "Matchups (duels de lane)"
    if "champion_winrate" in col or "champion_games" in col:
        return "Winrates champions historiques"
    if "champion_id" in col or col.endswith(("_roles_filled", "_unique_champions")):
        return "Compositions (ids, rôles)"
    if "elo" in col:
        return "Joueurs — Elo glissant"
    if "rank" in col or "unranked" in col:
        return "Joueurs — rang"
    if "mastery" in col:
        return "Joueurs — maîtrise"
    if "hist_" in col or "history" in col:
        return "Joueurs — historique"
    if col.startswith(("patch", "queue", "is_ranked", "day_", "hour_", "is_weekend")):
        return "Contexte (patch, file, temps)"
    return "Autres"


FAMILY_DESCRIPTIONS = {
    "Identifiants & label": "Clés du match et cible à prédire. Le timestamp sert à l'anti-leakage et aux splits temporels.",
    "Compositions (ids, rôles)": "Les 10 champions par rôle, rôles remplis, diversité de la composition.",
    "Compositions (noms, lisibilité)": "Noms des champions pour l'affichage et les prompts JEV (exclus des features ML).",
    "Winrates champions historiques": "Winrate de chaque champion sur ses matchs STRICTEMENT antérieurs (min 5 games, sinon imputé à 0.5).",
    "Matchups (duels de lane)": "Winrate du champion CONTRE son vis-à-vis de lane, sur les rencontres antérieures (min 3, sinon 0.5).",
    "Joueurs — rang": "Score continu tier×400 + division×100 + LP, agrégé par équipe (moyenne/min/max) et par rôle.",
    "Joueurs — Elo glissant": "Rating Elo pré-match recalculé sur les matchs antérieurs (init 1500, K=32, zero-sum) — alternative rigorous au rang snapshot.",
    "Joueurs — maîtrise": "Niveau de maîtrise du champion et log des points de maîtrise.",
    "Joueurs — historique": "Winrate, KDA, CS moyens sur les 10 derniers matchs du joueur + expérience champion/rôle (fenêtre glissante, sans leakage).",
    "Contexte (patch, file, temps)": "Patch ordinal + one-hot, file de jeu, jour/heure/week-end (le meta dérive avec le temps).",
    "Différentielles (blue − red)": "Écart blue − red pour chaque paire numérique — souvent plus informatif que les valeurs absolues.",
    "Autres": "Features dérivées diverses.",
}


def describe_column(col: str) -> str:
    """Génère une description lisible d'une colonne à partir de son nom."""
    if col == "match_id":
        return "Identifiant unique du match (API Riot)"
    if col == "blue_win":
        return "Label : 1 si l'équipe bleue a gagné le match"
    if col == "game_creation_timestamp":
        return "Timestamp de création du match (ms) — anti-leakage et splits temporels"
    if col == "patch_version":
        return "Version du patch (ex: 16.21)"
    if col == "patch_ordinal":
        return "Patch encodé en entier ordinal (16.21 → 1621) pour capturer la dérive du meta"
    if col.startswith("patch_"):
        return f"One-hot : le match est joué sur le patch {col[6:]}"
    if col == "queue_id":
        return "ID de la file de jeu Riot (400=draft, 420=soloQ, 440=flex…)"
    if col == "is_ranked_soloq":
        return "1 si file classée Solo/Duo (420)"
    if col == "is_ranked_flex":
        return "1 si file classée Flex (440)"
    if col == "day_of_week":
        return "Jour de la semaine (0=lundi)"
    if col == "hour_utc":
        return "Heure UTC de création du match"
    if col == "is_weekend":
        return "1 si week-end (le meta change le week-end)"

    m = re.match(r"^(blue|red|diff)_(.+)$", col)
    if not m:
        return "Feature dérivée"
    side, rest = m.groups()
    side_txt = {"blue": "équipe bleue", "red": "équipe rouge", "diff": "différentielle blue − red"}[side]

    role_match = re.match(r"^(top|jungle|middle|bottom|utility)_(.+)$", rest)
    role_txt = ""
    if role_match:
        role_fr = dict(ROLES)[role_match.group(1)]
        role_txt = f" (rôle {role_fr})"
        rest = role_match.group(2)

    if rest == "champion_id":
        return f"ID du champion{role_txt} de l'{side_txt}"
    if rest == "champion_name":
        return f"Nom du champion{role_txt} (lisibilité / prompts JEV)"
    if rest == "champion_winrate":
        return (f"Winrate historique du champion{role_txt} de l'{side_txt} — matchs strictement "
                f"antérieurs, min {MIN_CHAMPION_GAMES} games sinon imputé à 0.5")
    if rest == "champion_games":
        return f"Nombre de matchs antérieurs du champion{role_txt} (fiabilité du winrate)"
    if rest == "matchup_winrate":
        return (f"Winrate du champion{role_txt} de l'{side_txt} CONTRE son vis-à-vis de lane "
                f"(min {MIN_MATCHUP_GAMES} rencontres sinon 0.5) — détecte les counterpicks")
    if rest == "matchup_games":
        return f"Nombre de rencontres antérieures de ce duel de lane{role_txt}"
    if rest == "roles_filled":
        return f"Nombre de rôles remplis dans l'{side_txt} (5 attendu)"
    if rest == "unique_champions":
        return f"Nombre de champions uniques dans l'{side_txt} (diversité)"
    if rest == "unranked_count":
        return f"Nombre de joueurs non classés dans l'{side_txt}"
    if rest == "no_history_count":
        return f"Nombre de joueurs sans historique dans l'{side_txt} (features imputées)"

    agg = ""
    agg_match = re.match(r"^(.+)_(mean|min|max)$", rest)
    if agg_match:
        rest, agg = agg_match.group(1), f" — agrégat {agg_match.group(2)} sur les 5 joueurs"

    metrics = {
        "rank_score": "score de rang continu (tier×400 + division×100 + LP)",
        "rank_tier_numeric": "tier numérique (Iron=0 … Challenger=9)",
        "rank_lp": "LP dans la division",
        "is_unranked": "1 si joueur non classé",
        "elo_rating": "rating Elo glissant pré-match (init 1500, K=32, zero-sum)",
        "elo_games": "nombre de matchs ayant alimenté l'Elo du joueur",
        "mastery_level": "niveau de maîtrise du champion",
        "mastery_points_log": "log(1 + points de maîtrise) du champion",
        "hist_winrate": "winrate sur les 10 derniers matchs du joueur (antérieurs uniquement)",
        "hist_avg_kda": "KDA moyen sur les 10 derniers matchs du joueur",
        "hist_avg_cs": "CS moyen sur les 10 derniers matchs du joueur",
        "hist_avg_kills": "kills moyens sur les 10 derniers matchs",
        "hist_avg_deaths": "deaths moyens sur les 10 derniers matchs",
        "hist_avg_assists": "assists moyens sur les 10 derniers matchs",
        "hist_champion_games": "nombre de matchs antérieurs sur CE champion (expérience)",
        "hist_champion_winrate": "winrate du joueur sur CE champion (matchs antérieurs)",
        "hist_role_games": "nombre de matchs antérieurs sur CE rôle (expérience)",
        "has_history": "1 si le joueur a un historique exploitable",
        "history_count": "nombre de matchs antérieurs dans la fenêtre",
    }
    if rest in metrics:
        return f"{metrics[rest]}{role_txt} de l'{side_txt}{agg}"
    return f"Feature « {rest} »{role_txt} de l'{side_txt}{agg}"


# ---------------------------------------------------------------------------
# Sélection du match exemple (les plus riches en historique)
# ---------------------------------------------------------------------------

@st.cache_data
def rank_example_matches(df: pd.DataFrame, n: int = 25) -> list[str]:
    """Classe les matchs par richesse d'historique pour choisir l'exemple.

    Score = games champions + rencontres de matchups + joueurs avec historique.
    """
    champ_games = [c for c in df.columns if c.endswith("_champion_games")]
    matchup_games = [c for c in df.columns if c.endswith("_matchup_games")]
    score = (
        df[champ_games].clip(upper=10).sum(axis=1)
        + 2 * df[matchup_games].clip(upper=5).sum(axis=1)
        + 5 * (10 - df["blue_no_history_count"].fillna(10) - df["red_no_history_count"].fillna(10))
    )
    top = score.nlargest(n)
    return list(df.loc[top.index, "match_id"])


# ---------------------------------------------------------------------------
# Helpers d'affichage du match exemple
# ---------------------------------------------------------------------------

def _fmt(value: object, digits: int = 2) -> str:
    """Formate une valeur numérique pour l'affichage."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def _int_or(row: pd.Series, col: str, default: int = 0) -> int:
    """Lit une colonne entier en tolerant les NaN (matchs sans contextes)."""
    value = row.get(col, default)
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_or(row: pd.Series, col: str, default: float = 0.0) -> float:
    """Lit une colonne flottante en tolerant les NaN."""
    value = row.get(col, default)
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _imputed_flag(games: object, minimum: int) -> str:
    """Retourne ⚠️ si la valeur a été imputée (pas assez d'historique)."""
    try:
        if games is None or pd.isna(games):
            return " ⚠️"
        return " ⚠️" if float(games) < minimum else ""
    except (TypeError, ValueError):
        return " ⚠️"


def _team_mean(row: pd.Series, prefix: str, suffix: str) -> float:
    """Moyenne d'une feature sur les 5 rôles d'une équipe."""
    values = [row.get(f"{prefix}_{role}_{suffix}", np.nan) for role, _ in ROLES]
    return float(np.nanmean(values)) if not all(pd.isna(v) for v in values) else np.nan


def build_snapshot_timeline() -> go.Figure:
    """Construit la timeline pédagogique des snapshots temporels (exemple « Alice »).

    Deux lanes : les matchs joués (haut) et les snapshots rang/maîtrise fetchés
    (bas). Des flèches relient chaque snapshot au match qu'il alimente — un match
    n'est nourri que par le snapshot de l'apparition PRÉCÉDENTE du joueur.
    """
    blue = "#2563EB"
    fig = go.Figure()

    matches = [("Match A", 1), ("Match B", 4), ("Match C", 7)]
    snaps = [("S1", 1.8), ("S2", 4.8), ("S3", 7.8)]

    fig.add_trace(
        go.Scatter(
            x=[d for _, d in matches], y=[1] * len(matches), mode="markers+text",
            marker=dict(symbol="square", size=18, color=blue),
            text=[m for m, _ in matches], textposition="top center",
            textfont=dict(size=13, color=blue),
            name="Matchs", hovertemplate="%{text} — jour %{x}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[d for _, d in snaps], y=[0] * len(snaps), mode="markers+text",
            marker=dict(symbol="diamond", size=18, color=ORANGE),
            text=[s for s, _ in snaps], textposition="bottom center",
            textfont=dict(size=13, color=ORANGE),
            name="Snapshots",
            hovertemplate="%{text} — snapshot rang/maîtrise fetché jour %{x}<extra></extra>",
        )
    )

    # Lignes snapshot -> match alimenté (shapes en coordonnées data, robustes)
    arrows = [
        (1.8, 0, 4, 1, "S1 → alimente le match B"),
        (4.8, 0, 7, 1, "S2 → alimente le match C"),
        (7.8, 0, 9.3, 1, "S3 → prochain match"),
    ]
    for x0, y0, x1, y1, label in arrows:
        fig.add_shape(
            type="line", x0=x0, y0=y0, x1=x1, y1=y1,
            line=dict(color=ORANGE, width=2.5),
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2 + 0.16, text=label, showarrow=False,
            font=dict(size=11, color=TEXT),
            bgcolor="rgba(255,255,255,0.85)", borderpad=2,
        )

    # Match A : aucun snapshot antérieur (offset en pixels, vertical)
    fig.add_annotation(
        x=1, y=1, ax=0, ay=75,
        showarrow=True, arrowhead=2, arrowcolor=RED,
        text="Match A : aucun snapshot antérieur<br>→ rang/mastery = None, "
             "<b>has_pre_match_snapshot=0</b> (« non classé »)",
        font=dict(size=11, color=RED), align="center",
        bgcolor="rgba(255,255,255,0.85)", borderpad=3,
    )

    # Labels de lanes
    fig.add_annotation(x=0.1, y=1.55, text="<b>Matchs joués</b>",
                       showarrow=False, xanchor="left", font=dict(size=13, color=blue))
    fig.add_annotation(x=0.1, y=-0.55, text="<b>Snapshots rang/maîtrise (fetchés)</b>",
                       showarrow=False, xanchor="left", font=dict(size=13, color=ORANGE))

    style_fig(fig, "Snapshots temporels : chaque match est nourri par le snapshot de l'apparition PRÉCÉDENTE")
    fig.update_layout(
        xaxis=dict(
            title="Temps", range=[0, 10],
            tickmode="array", tickvals=list(range(1, 9)),
            ticktext=[f"Jour {i}" for i in range(1, 9)],
        ),
        yaxis=dict(visible=False, range=[-0.9, 1.9]),
        height=400, showlegend=False, margin=dict(l=20, r=20, t=70, b=40),
    )
    return fig


def main() -> None:
    """Rend la page Features."""
    apply_theme()
    hero(
        "🛠️ Features",
        "Ce que le pipeline construit pour chaque match — et le détail complet "
        "sur UN match réel de nos données.",
    )

    df = load_features()

    # ------------------------------------------------------------------
    st.header("Le principe : zéro leakage temporel")
    cols = st.columns(3)
    with cols[0]:
        card(
            "🔒 Règle d'or",
            "Toute feature doit être calculable AVANT le coup d'envoi du match prédit. "
            "Les features historiques utilisent uniquement les matchs "
            "<b>strictement antérieurs</b> (timestamp &lt; celui du match) — l'historique "
            "est mis à jour APRÈS le calcul.",
        )
    with cols[1]:
        card(
            "🚫 Interdits (connus après le match)",
            "Kills/deaths/assists du match, durée, items, or, vision score, "
            "dégâts… Tout ce qui n'existe qu'une fois le match joué est exclu "
            "des features.",
        )
    with cols[2]:
        card(
            "🩹 Imputation des inconnus",
            "Winrates sans historique suffisant → <b>0.5</b> (neutre) · "
            "rang manquant (non classé) → <b>0</b> · autres numériques → "
            "<b>médiane</b> de la colonne. Les ⚠️ de cette page signalent "
            "les valeurs imputées.",
        )

    # ------------------------------------------------------------------
    st.header("🔭 Zoom pédagogique : les snapshots temporels (rang & maîtrise)")
    st.markdown(
        "Mécanisme anti-leakage structurel ajouté le 2026-12-23 "
        "(`docs/jev_dataset_multiregion.md`, section « Fix structurel ») — "
        "il répond à un problème que les features historiques ne couvraient pas."
    )
    cols = st.columns(2)
    with cols[0]:
        card(
            "❌ Avant : l'anachronisme",
            "Les API Riot (League-V4, Champion-Mastery-V4) ne retournent que des "
            "valeurs <b>ACTUELLES</b>. Un contexte fetché aujourd'hui pour un match de "
            "mai 2025 contient le rang du joueur <b>d'aujourd'hui</b> → anachronisme "
            "jusqu'à ~19 mois dans les features rank/mastery. L'API ne permettant "
            "aucun historique rétrospectif, les matchs d'avant le 19/12/2026 ne "
            "pourront jamais être corrigés rétroactivement.",
        )
    with cols[1]:
        card(
            "✅ Après : les snapshots temporels (3 piliers)",
            "1. <b>Horodatage</b> : chaque ligne de contexte porte `fetched_at`.<br/>"
            "2. <b>Refresh</b> : le collecteur re-fetche le snapshot d'un joueur qui "
            "réapparaît avec un snapshot périmé (`--snapshot-refresh-days`, défaut 1 jour) "
            "→ historique de snapshots par joueur.<br/>"
            "3. <b>Join pré-match strict</b> : pour un match M à l'instant T, les champs "
            "rang/mastery sont ceux du dernier snapshot fetché <b>strictement avant T</b> "
            "(même sémantique que les hist_*) — sinon None + `has_pre_match_snapshot=0`.",
        )
    st.plotly_chart(build_snapshot_timeline(), width="stretch")
    st.caption(
        "Exemple : Alice joue le match A (jour 1) — le snapshot S1 est fetché après ; "
        "elle rejoue le match B (jour 4) : refresh → S2, mais les features de B "
        "utilisent <b>S1</b> (le dernier snapshot strictement antérieur) ; S2 servira "
        "pour son prochain match. Le match A n'a aucun snapshot antérieur → "
        "« non classé » (dégradation honnête, volume préservé). "
        "<b>Mesure réelle (2026-12-23)</b> : 4,0 % des lignes ont un snapshot pré-match ; "
        "1 563 matchs soloQ sur 159 017 ont 10/10 joueurs couverts — la couverture "
        "<b>croît chaque jour</b> avec la collecte (politique de refresh)."
    )

    # ------------------------------------------------------------------
    st.header("Les familles de features")
    st.caption(
        f"Dataset actuel : **{len(df):,}** matchs × **{len(df.columns)}** colonnes "
        f"(`data/processed/match_features_full.parquet`).".replace(",", " ")
    )
    families: dict[str, list[str]] = {}
    for col in df.columns:
        families.setdefault(classify_column(col), []).append(col)
    rows = [
        {
            "Famille": fam,
            "Nb": len(cols),
            "Ce que ça capture": FAMILY_DESCRIPTIONS.get(fam, ""),
            "Exemples": ", ".join(f"`{c}`" for c in cols[:3]),
        }
        for fam, cols in sorted(families.items(), key=lambda kv: -len(kv[1]))
    ]
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        height=35 * (len(rows) + 1) + 10,  # hauteur adaptée : pas de scroll vertical
    )

    with st.expander(f"📖 Dictionnaire complet des {len(df.columns)} colonnes"):
        dictionary = pd.DataFrame(
            {
                "Colonne": list(df.columns),
                "Famille": [classify_column(c) for c in df.columns],
                "Description": [describe_column(c) for c in df.columns],
            }
        )
        st.dataframe(dictionary, width="stretch", hide_index=True, height=400)

    # ------------------------------------------------------------------
    st.header("Exemple réel : le détail d'UN match")
    st.markdown(
        "On prend un vrai match de nos données et on déroule **tout ce que le modèle "
        "voit avant le coup d'envoi**. Les matchs proposés sont ceux avec le plus "
        "d'historique disponible (winrates champions, matchups, historique joueurs)."
    )
    example_ids = rank_example_matches(df)
    selected_id = st.selectbox(
        "Match exemple",
        options=example_ids,
        format_func=lambda mid: f"{mid} — {df.loc[df['match_id'] == mid, 'patch_version'].iloc[0]}"
        f" · {pd.to_datetime(df.loc[df['match_id'] == mid, 'game_creation_timestamp'].iloc[0], unit='ms', utc=True):%d/%m/%Y %H:%M} UTC",
    )
    row = df[df["match_id"] == selected_id].iloc[0]

    # --- Carte d'identité ------------------------------------------------
    ts = pd.to_datetime(int(row["game_creation_timestamp"]), unit="ms", utc=True)
    winner = "🔵 Blue" if int(row["blue_win"]) == 1 else "🔴 Red"
    st.markdown(
        f"""
        <div style="background:{DARK}; border-left:6px solid {ORANGE}; border-radius:10px;
                    padding:16px 22px; color:white; margin:12px 0;">
            <div style="font-size:1.15em; font-weight:700;">{selected_id}</div>
            <div style="opacity:0.85; margin-top:4px;">
                {ts:%d/%m/%Y à %H:%M} UTC · patch <b>{row['patch_version']}</b> ·
                {QUEUE_NAMES.get(int(row['queue_id']), f"file {int(row['queue_id'])}")} ·
                région {selected_id.split('_')[0]}
            </div>
            <div style="margin-top:6px;">Résultat réel (que le modèle devait prédire) :
                <b style="color:{'#FFD800'};">{winner} win</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Compositions & duels de lane -------------------------------------
    st.subheader("① Compositions et duels de lane")
    st.caption(
        "Winrates calculés sur les matchs strictement antérieurs à celui-ci. "
        "⚠️ = pas assez d'historique → valeur imputée à 0.5 (neutre)."
    )
    lane_rows = []
    for role, role_fr in ROLES:
        lane_rows.append(
            {
                "Rôle": role_fr,
                "Champion blue": row.get(f"blue_{role}_champion_name", "—"),
                "WR champion blue": _fmt(row.get(f"blue_{role}_champion_winrate"), 3)
                + _imputed_flag(row.get(f"blue_{role}_champion_games", 0), MIN_CHAMPION_GAMES),
                "Matchup blue": _fmt(row.get(f"blue_{role}_matchup_winrate"), 3)
                + _imputed_flag(row.get(f"blue_{role}_matchup_games", 0), MIN_MATCHUP_GAMES),
                "Champion red": row.get(f"red_{role}_champion_name", "—"),
                "WR champion red": _fmt(row.get(f"red_{role}_champion_winrate"), 3)
                + _imputed_flag(row.get(f"red_{role}_champion_games", 0), MIN_CHAMPION_GAMES),
                "Matchup red": _fmt(row.get(f"red_{role}_matchup_winrate"), 3)
                + _imputed_flag(row.get(f"red_{role}_matchup_games", 0), MIN_MATCHUP_GAMES),
            }
        )
    st.dataframe(pd.DataFrame(lane_rows), width="stretch", hide_index=True)
    st.caption(
        "« Matchup blue » = winrate du champion blue CONTRE le champion red de la lane "
        "(rencontres antérieures). Un matchup > 0.5 avec plusieurs games = counterpick. "
        "Games disponibles dans le dictionnaire des colonnes (`*_champion_games`, `*_matchup_games`)."
    )

    # --- Features joueurs par rôle ----------------------------------------
    st.subheader("② Features joueurs par rôle")
    player_rows = []
    for role, role_fr in ROLES:
        player_rows.append(
            {
                "Rôle": role_fr,
                "Rang blue": _fmt(row.get(f"blue_{role}_rank_score"), 0),
                "Elo blue": _fmt(row.get(f"blue_{role}_elo_rating"), 0),
                "Maîtrise blue": _fmt(row.get(f"blue_{role}_mastery_level"), 0),
                "Exp. champion blue": _fmt(row.get(f"blue_{role}_hist_champion_games"), 0),
                "Rang red": _fmt(row.get(f"red_{role}_rank_score"), 0),
                "Elo red": _fmt(row.get(f"red_{role}_elo_rating"), 0),
                "Maîtrise red": _fmt(row.get(f"red_{role}_mastery_level"), 0),
                "Exp. champion red": _fmt(row.get(f"red_{role}_hist_champion_games"), 0),
            }
        )
    st.dataframe(pd.DataFrame(player_rows), width="stretch", hide_index=True)
    st.caption(
        "Rang = score continu (tier×400 + division×100 + LP, 0 si non classé) · "
        "Elo = rating glissant pré-match recalculé sur les matchs antérieurs (init 1500, K=32) · "
        "Exp. champion = matchs antérieurs du joueur sur ce champion. "
        "Si le match n'a pas de contextes joueurs enrichis, ces valeurs sont imputées (médiane / 0)."
    )

    # --- Comparaison d'équipes + radar ------------------------------------
    st.subheader("③ Comparaison des deux équipes")
    dimensions = [
        ("Rang moyen (score)", "rank_score_mean", 4000, 0),
        ("Elo moyen", "elo_rating_mean", 2500, 0),
        ("Maîtrise moyenne", "mastery_level_mean", 30, 1),
        ("Winrate hist. moyen", "hist_winrate_mean", 1, 3),
        ("KDA hist. moyen", "hist_avg_kda_mean", 10, 2),
        ("CS hist. moyen", "hist_avg_cs_mean", 400, 0),
    ]
    comp_rows = []
    radar_axes, radar_blue, radar_red = [], [], []
    extra_dims = [
        ("WR champions moyen", _team_mean(row, "blue", "champion_winrate"),
         _team_mean(row, "red", "champion_winrate"), 1, 3),
        ("WR matchups moyen", _team_mean(row, "blue", "matchup_winrate"),
         _team_mean(row, "red", "matchup_winrate"), 1, 3),
    ]
    for label, suffix, scale, digits in dimensions:
        blue_v = row.get(f"blue_{suffix}", np.nan)
        red_v = row.get(f"red_{suffix}", np.nan)
        comp_rows.append(
            {
                "Dimension": label,
                "Blue": _fmt(blue_v, digits),
                "Red": _fmt(red_v, digits),
                "Diff (blue − red)": _fmt(blue_v - red_v if pd.notna(blue_v) and pd.notna(red_v) else np.nan, digits),
            }
        )
        radar_axes.append(label)
        radar_blue.append(float(np.clip(blue_v / scale, 0, 1)) if pd.notna(blue_v) else 0.0)
        radar_red.append(float(np.clip(red_v / scale, 0, 1)) if pd.notna(red_v) else 0.0)
    for label, blue_v, red_v, scale, digits in extra_dims:
        comp_rows.append(
            {
                "Dimension": label,
                "Blue": _fmt(blue_v, digits),
                "Red": _fmt(red_v, digits),
                "Diff (blue − red)": _fmt(blue_v - red_v if pd.notna(blue_v) and pd.notna(red_v) else np.nan, digits),
            }
        )
        radar_axes.append(label)
        radar_blue.append(float(np.clip(blue_v / scale, 0, 1)) if pd.notna(blue_v) else 0.0)
        radar_red.append(float(np.clip(red_v / scale, 0, 1)) if pd.notna(red_v) else 0.0)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        st.caption(
            f"Joueurs non classés : blue {_int_or(row, 'blue_unranked_count')} · "
            f"red {_int_or(row, 'red_unranked_count')} — "
            f"sans historique : blue {_int_or(row, 'blue_no_history_count')} · "
            f"red {_int_or(row, 'red_no_history_count')}."
        )
    with col2:
        fig = go.Figure()
        for side, values, color in (
            ("Blue", radar_blue, SIDE_COLORS["blue"]),
            ("Red", radar_red, SIDE_COLORS["red"]),
        ):
            fig.add_trace(
                go.Scatterpolar(
                    r=values + values[:1],
                    theta=radar_axes + radar_axes[:1],
                    fill="toself",
                    name=side,
                    line=dict(color=color),
                    fillcolor=color,
                    opacity=0.35,
                )
            )
        style_fig(fig, "Profil des équipes (axes normalisés 0–1)")
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=420,
            margin=dict(l=60, r=60, t=60, b=40),
        )
        st.plotly_chart(fig, width="stretch")

    # --- Différentielles ---------------------------------------------------
    st.subheader("④ Features différentielles (blue − red)")
    st.markdown(
        "Le modèle reçoit aussi les **écarts** entre équipes — souvent plus informatifs "
        "que les valeurs absolues. Barre orange = avantage blue, barre rouge = avantage red "
        "(valeurs normalisées par dimension, survol pour la valeur brute)."
    )
    diff_rows = []
    for label, suffix, scale, digits in dimensions:
        blue_v = row.get(f"blue_{suffix}", np.nan)
        red_v = row.get(f"red_{suffix}", np.nan)
        if pd.notna(blue_v) and pd.notna(red_v):
            diff_rows.append((label, blue_v - red_v, scale, digits))
    for label, blue_v, red_v, scale, digits in extra_dims:
        if pd.notna(blue_v) and pd.notna(red_v):
            diff_rows.append((label, blue_v - red_v, scale, digits))

    if diff_rows:
        labels = [d[0] for d in diff_rows][::-1]
        norm = [float(np.clip(d[1] / d[2], -1, 1)) for d in diff_rows][::-1]
        raw = [d[1] for d in diff_rows][::-1]
        digits_list = [d[3] for d in diff_rows][::-1]
        fig = go.Figure(
            go.Bar(
                x=norm,
                y=labels,
                orientation="h",
                marker_color=[ORANGE if v >= 0 else RED for v in norm],
                customdata=[[f"{v:.{d}f}"] for v, d in zip(raw, digits_list)],
                hovertemplate="%{y}<br>diff brute : %{customdata[0]}<extra></extra>",
            )
        )
        style_fig(fig, "Écarts blue − red (normalisés)")
        fig.update_layout(xaxis_title="Avantage (normalisé)", height=380, xaxis=dict(range=[-1, 1]))
        st.plotly_chart(fig, width="stretch")

    # --- Contexte -----------------------------------------------------------
    st.subheader("⑤ Contexte du match")
    ctx_cols = st.columns(5)
    ctx_cols[0].metric("Patch ordinal", _int_or(row, "patch_ordinal", -1))
    ctx_cols[1].metric("Jour", _int_or(row, "day_of_week", -1))
    ctx_cols[2].metric("Heure UTC", _int_or(row, "hour_utc", -1))
    ctx_cols[3].metric("Week-end", "oui" if _int_or(row, "is_weekend") else "non")
    ctx_cols[4].metric(
        "File classée",
        "SoloQ" if _int_or(row, "is_ranked_soloq") else ("Flex" if _int_or(row, "is_ranked_flex") else "normale"),
    )

    # --- Verdict ------------------------------------------------------------
    n_imputed = sum(
        1
        for role, _ in ROLES
        for side in ("blue", "red")
        if _float_or(row, f"{side}_{role}_champion_games") < MIN_CHAMPION_GAMES
    ) + sum(
        1
        for role, _ in ROLES
        for side in ("blue", "red")
        if _float_or(row, f"{side}_{role}_matchup_games") < MIN_MATCHUP_GAMES
    )
    st.info(
        f"🧾 **Bilan pour ce match** : {len(df.columns)} colonnes au total, dont "
        f"{n_imputed} winrates de lane imputés à 0.5 (historique insuffisant — signalé ⚠️ plus haut). "
        f"Le modèle devait prédire `blue_win` à partir de ces seules informations pré-match ; "
        f"la réalité : **{winner} win**."
    )


main()
