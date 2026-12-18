"""Features contextuelles : patch, côté de map, file de jeu.

Toutes disponibles AVANT le match. La durée et les stats de fin de match
sont volontairement exclues (leakage).
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Encodage ordinal des patches (14.1 < 14.2 < ...) pour capturer la dérive.meta
# On encode "majeur.mineur" en entier : 14.1 -> 141, 14.10 -> 1410


def encode_patch(patch: str) -> int:
    """Encode une version de patch en entier ordinale (ex: '14.2' -> 142)."""
    if not patch:
        return -1
    parts = patch.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return major * 100 + minor
    except (ValueError, IndexError):
        return -1


def build_contextual_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features contextuelles à la table des matchs."""
    df = matches.copy()

    # Patch encodé (ordinal) + one-hot des patches courants
    df["patch_ordinal"] = df["patch_version"].apply(encode_patch)
    patch_dummies = pd.get_dummies(df["patch_version"], prefix="patch")
    df = pd.concat([df, patch_dummies], axis=1)

    # File de jeu (420 = ranked soloQ, etc.)
    df["is_ranked_soloq"] = (df["queue_id"] == 420).astype(int)
    df["is_ranked_flex"] = (df["queue_id"] == 440).astype(int)

    # Feature temporelle : jour de la semaine / heure (le meta change le week-end)
    if "game_creation_timestamp" in df.columns:
        # Timestamp Riot en millisecondes
        dt = pd.to_datetime(df["game_creation_timestamp"], unit="ms", utc=True)
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_utc"] = dt.dt.hour
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    logger.info("Features contextuelles ajoutées (patch, file, temporalité)")
    return df
