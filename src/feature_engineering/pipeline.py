"""Pipeline de feature engineering complet.

Transforme les données brutes (data/raw/) en un dataset ML prêt à l'emploi :
une ligne par match, avec les features des deux équipes, des features
différentielles (blue - red) et le label (blue_win).

Usage:
    python -m src.feature_engineering.pipeline
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .champion_features import build_champion_features, load_matches
    from .contextual_features import build_contextual_features
    from .player_features import build_player_features, load_player_contexts
except ImportError:
    from champion_features import build_champion_features, load_matches
    from contextual_features import build_contextual_features
    from player_features import build_player_features, load_player_contexts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

ROLES = ("top", "jungle", "middle", "bottom", "utility")

# Features joueurs à agréger par équipe
PLAYER_AGG_FEATURES = [
    "rank_score", "mastery_level", "mastery_points_log",
    "hist_winrate", "hist_avg_kda", "hist_avg_cs",
    "hist_champion_games", "hist_role_games",
]


def aggregate_team_features(player_features: pd.DataFrame) -> pd.DataFrame:
    """Agrège les features des 5 joueurs par équipe, UNE ligne par match.

    Produit les colonnes blue_* et red_* : stats team-level (moyenne, min, max)
    et features par rôle. Construction en une passe (pas de pivot intermédiaire
    qui introduirait des NaN par écrasement).
    """
    records = []
    for match_id, match_group in player_features.groupby("match_id"):
        record = {"match_id": match_id}
        for team_id, team in match_group.groupby("team_id"):
            side = "blue" if team_id == 100 else "red"

            for feat in PLAYER_AGG_FEATURES:
                values = team[feat].dropna()
                record[f"{side}_{feat}_mean"] = values.mean() if len(values) else np.nan
                record[f"{side}_{feat}_min"] = values.min() if len(values) else np.nan
                record[f"{side}_{feat}_max"] = values.max() if len(values) else np.nan

            # Features par rôle (le rang du jungler compte plus que la moyenne)
            for role in ROLES:
                role_row = team[team["team_position"].str.lower() == role]
                if len(role_row):
                    record[f"{side}_{role}_rank_score"] = role_row["rank_score"].iloc[0]
                    record[f"{side}_{role}_mastery_level"] = role_row["mastery_level"].iloc[0]
                    record[f"{side}_{role}_hist_champion_games"] = role_row["hist_champion_games"].iloc[0]

            # Flags équipe
            record[f"{side}_unranked_count"] = int(team["is_unranked"].sum())
            record[f"{side}_no_history_count"] = int((team["has_history"] == 0).sum())

        records.append(record)

    return pd.DataFrame(records)


def add_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features différentielles (blue - red).

    Souvent plus informatives que les valeurs absolues pour un modèle :
    ex: diff_rank_score_mean = écart de rang moyen entre les équipes.
    """
    df = df.copy()
    blue_cols = [c for c in df.columns if c.startswith("blue_") and c.replace("blue_", "red_") in df.columns]

    for blue_col in blue_cols:
        red_col = blue_col.replace("blue_", "red_", 1)
        # On ne différencie que les features numériques
        if pd.api.types.is_numeric_dtype(df[blue_col]):
            diff_name = blue_col.replace("blue_", "diff_", 1)
            df[diff_name] = df[blue_col] - df[red_col]

    logger.info(f"Features différentielles ajoutées ({len(blue_cols)} paires)")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute les valeurs manquantes de manière réaliste.

    - Winrates historiques manquants (pas assez de data) -> 0.5 (neutre)
    - Stats historiques manquantes -> médiane de la colonne + flag
    - Rank score manquant (unranked) -> valeur basse (Iron)
    """
    df = df.copy()

    # Winrates -> 0.5 (neutre) quand inconnus
    winrate_cols = [c for c in df.columns if "winrate" in c]
    for col in winrate_cols:
        df[col] = df[col].fillna(0.5)

    # Rank score manquant -> 0 (Iron IV 0 LP, baseline basse)
    rank_cols = [c for c in df.columns if "rank_score" in c]
    for col in rank_cols:
        df[col] = df[col].fillna(0)

    # Autres numériques -> médiane (0 si colonne entièrement vide)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any() and col != "blue_win":
            median = df[col].median()
            df[col] = df[col].fillna(median if pd.notna(median) else 0)

    return df


def run_pipeline(
    raw_dir: Path = DATA_RAW,
    output_dir: Path = DATA_PROCESSED,
    history_window: int = 10,
    min_champion_games: int = 5,
) -> pd.DataFrame:
    """Exécute le pipeline complet et sauvegarde le dataset."""
    logger.info("=" * 60)
    logger.info("Pipeline de feature engineering — démarrage")
    logger.info("=" * 60)

    # 1. Charge les données brutes
    matches = load_matches(raw_dir / "matches")
    contexts = load_player_contexts(raw_dir / "players")

    # 2. Features champions (winrates sans leakage)
    logger.info("\n[1/4] Features champions...")
    matches = build_champion_features(matches, min_games_for_winrate=min_champion_games)

    # 3. Features contextuelles
    logger.info("\n[2/4] Features contextuelles...")
    matches = build_contextual_features(matches)

    # 4. Features joueurs + agrégation par équipe
    logger.info("\n[3/4] Features joueurs...")
    player_feats = build_player_features(contexts, history_window=history_window)
    team_feats = aggregate_team_features(player_feats)

    # 5. Assemblage final
    logger.info("\n[4/4] Assemblage du dataset final...")
    dataset = matches.merge(team_feats, on="match_id", how="left")
    dataset = add_differential_features(dataset)
    dataset = impute_missing(dataset)

    # Colonnes à exclure des features (identifiants, label, brute non pre-match)
    exclude_cols = {"match_id", "blue_win", "game_creation_timestamp"}
    id_cols = [c for c in dataset.columns if c.endswith("_champion_name")]
    exclude_cols.update(id_cols)

    feature_cols = [c for c in dataset.columns if c not in exclude_cols]
    logger.info(f"Dataset final : {len(dataset)} matchs x {len(feature_cols)} features")

    # Sauvegarde
    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / "match_features_full.parquet"
    dataset.to_parquet(full_path, index=False)

    ml_path = output_dir / "match_dataset.parquet"
    # game_creation_timestamp est conserve pour permettre les splits temporels
    # (colonne technique, exclue des features par les scripts d'entraînement)
    ml_dataset = dataset[["match_id", "blue_win", "game_creation_timestamp"] + feature_cols]
    ml_dataset.to_parquet(ml_path, index=False)

    # CSV pour inspection rapide
    ml_dataset.head(100).to_csv(output_dir / "match_dataset_sample.csv", index=False)

    logger.info(f"\nSauvegardé : {ml_path}")
    logger.info(f"Label balance : blue wins = {dataset['blue_win'].mean():.1%}")
    logger.info("=" * 60)
    return ml_dataset


if __name__ == "__main__":
    run_pipeline()
