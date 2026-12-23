"""Features joueurs : rang, mastery, historique — SANS leakage temporel.

Règle d'or : pour prédire un match M, on n'utilise que les informations
disponibles AVANT le début de M. Les features historiques d'un joueur sont
donc calculées exclusivement sur ses matchs strictement antérieurs à M.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

TIER_NUMERIC = {
    "IRON": 0,
    "BRONZE": 1,
    "SILVER": 2,
    "GOLD": 3,
    "PLATINUM": 4,
    "EMERALD": 5,
    "DIAMOND": 6,
    "MASTER": 7,
    "GRANDMASTER": 8,
    "CHALLENGER": 9,
}
DIVISION_NUMERIC = {"IV": 0, "III": 1, "II": 2, "I": 3}


try:
    from .context_io import load_player_contexts as _load_contexts
    from .elo_features import compute_elo_features
except ImportError:
    from context_io import load_player_contexts as _load_contexts
    from elo_features import compute_elo_features


def load_player_contexts(players_dir: Path) -> pd.DataFrame:
    """Charge tous les contextes joueurs en DataFrame.

    Délègue à context_io : fusionne les parts parquet
    (data/raw/players_parquet/, écrites par enrich_players --output-format
    parquet) et les fichiers JSON historiques (data/raw/players/), avec
    dédoublonnage sur (match_id, puuid).
    """
    return _load_contexts(players_dir)


def encode_rank(tier: Optional[str], division: Optional[str], lp: Optional[int]) -> dict:
    """Encode le rang en features numériques continues.

    Combine tier + division + LP en un score continu pour capturer la
    progression intra-tier (ex: Gold I 90 LP > Gold II 10 LP).
    """
    # Gère les cas None, NaN (float), et chaînes vides
    if tier is None or not isinstance(tier, str) or not tier:
        return {
            "rank_score": None,
            "rank_tier_numeric": None,
            "rank_lp": None,
            "is_unranked": 1,
        }
    tier_n = TIER_NUMERIC.get(tier.upper(), -1)
    div_n = DIVISION_NUMERIC.get((division or "I").upper() if isinstance(division, str) else "I", 3)
    lp_val = int(lp) if lp is not None and not pd.isna(lp) else 0
    # Score continu : chaque tier vaut 400 points (4 divisions x 100 LP)
    rank_score = tier_n * 400 + div_n * 100 + lp_val
    return {
        "rank_score": rank_score,
        "rank_tier_numeric": tier_n,
        "rank_lp": lp_val,
        "is_unranked": 0,
    }


def compute_historical_features(
    contexts: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """Calcule les features historiques par joueur, SANS leakage.

    Pour chaque ligne (joueur, match), les features sont calculées sur les
    `window` matchs du joueur strictement antérieurs (timestamp < celui du
    match courant). Si pas d'historique, les features sont NaN (à imputer
    ou à indiquer via un flag `has_history`).

    Args:
        contexts: DataFrame des contextes joueurs (une ligne par joueur/match).
        window: Nombre de matchs passés à considérer.

    Returns:
        DataFrame enrichi avec les colonnes de features historiques.
    """
    df = contexts.sort_values("game_creation_timestamp").reset_index(drop=True)

    # Historiques par joueur : liste de (timestamp, win, kda, cs, role, champion_id)
    history: dict[str, list[dict]] = defaultdict(list)

    records = []
    for row in df.itertuples(index=False):
        puuid = row.puuid
        current_ts = row.game_creation_timestamp

        # Matchs strictement antérieurs
        past = [h for h in history[puuid] if h["timestamp"] < current_ts]
        recent = past[-window:]

        features = {
            "puuid": puuid,
            "match_id": row.match_id,
            "has_history": int(len(recent) > 0),
            "history_count": len(recent),
        }

        if recent:
            wins = sum(h["win"] for h in recent)
            features["hist_winrate"] = wins / len(recent)
            features["hist_avg_kills"] = sum(h["kills"] for h in recent) / len(recent)
            features["hist_avg_deaths"] = sum(h["deaths"] for h in recent) / len(recent)
            features["hist_avg_assists"] = sum(h["assists"] for h in recent) / len(recent)
            kdas = [(h["kills"] + h["assists"]) / max(1, h["deaths"]) for h in recent]
            features["hist_avg_kda"] = sum(kdas) / len(kdas)
            features["hist_avg_cs"] = sum(h["cs"] for h in recent) / len(recent)
            # Expérience sur le champion actuel
            champ_games = [h for h in past if h["champion_id"] == row.champion_id]
            features["hist_champion_games"] = len(champ_games)
            if champ_games:
                features["hist_champion_winrate"] = sum(h["win"] for h in champ_games) / len(
                    champ_games
                )
            else:
                features["hist_champion_winrate"] = None
            # Expérience sur le rôle actuel
            role_games = [h for h in past if h["role"] == row.team_position]
            features["hist_role_games"] = len(role_games)
        else:
            features["hist_winrate"] = None
            features["hist_avg_kills"] = None
            features["hist_avg_deaths"] = None
            features["hist_avg_assists"] = None
            features["hist_avg_kda"] = None
            features["hist_avg_cs"] = None
            features["hist_champion_games"] = 0
            features["hist_champion_winrate"] = None
            features["hist_role_games"] = 0

        records.append(features)

        # Ajoute le match courant à l'historique APRÈS calcul des features
        history[puuid].append(
            {
                "timestamp": current_ts,
                "win": int(row.win),
                "kills": row.kills,
                "deaths": row.deaths,
                "assists": row.assists,
                "cs": row.cs,
                "role": row.team_position,
                "champion_id": row.champion_id,
            }
        )

    features_df = pd.DataFrame(records)
    logger.info(
        f"Features historiques calculées (window={window}) — "
        f"{features_df['has_history'].mean():.1%} des lignes ont un historique"
    )
    return features_df


def build_player_features(
    contexts: pd.DataFrame,
    history_window: int = 10,
) -> pd.DataFrame:
    """Construit la table de features joueurs complète (une ligne par joueur/match).

    Combine : rang encodé, mastery, features historiques (sans leakage).
    Ne contient QUE des infos disponibles avant le match.
    """
    df = contexts.copy()

    # Rang encodé
    rank_features = df.apply(
        lambda r: encode_rank(r["rank_tier"], r["rank_division"], r["rank_lp"]),
        axis=1,
        result_type="expand",
    )
    df = pd.concat([df, rank_features], axis=1)

    # Mastery (déjà dans le contexte, on normalise juste)
    df["mastery_level"] = df["champion_mastery_level"].fillna(0)
    df["mastery_points_log"] = (
        df["champion_mastery_points"].fillna(0).clip(lower=0).apply(math.log1p)
    )

    # Features historiques sans leakage
    hist_df = compute_historical_features(df, window=history_window)
    df = df.merge(hist_df, on=["puuid", "match_id"], how="left")

    # Rating Elo glissant — reconstruit depuis les matchs strictement
    # antérieurs (alternative rigorous au rang snapshot, qui est une
    # valeur *actuelle* et donc leakée pour les vieux matchs)
    elo_df = compute_elo_features(df)
    df = df.merge(elo_df, on=["puuid", "match_id"], how="left")

    # Colonnes de features finales (pre-match uniquement)
    feature_cols = [
        "puuid",
        "match_id",
        "team_id",
        "team_position",
        "champion_id",
        "rank_score",
        "rank_tier_numeric",
        "rank_lp",
        "is_unranked",
        "mastery_level",
        "mastery_points_log",
        "elo_rating",
        "elo_games",
        "has_history",
        "history_count",
        "hist_winrate",
        "hist_avg_kda",
        "hist_avg_cs",
        "hist_champion_games",
        "hist_champion_winrate",
        "hist_role_games",
    ]
    # Diagnostics du join temporel des snapshots (présents si la policy
    # « pre_match » a été appliquée en amont dans le pipeline)
    extra_cols = [c for c in ("has_pre_match_snapshot", "snapshot_lag_ms") if c in df.columns]
    return df[feature_cols + extra_cols]
