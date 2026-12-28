"""Pipeline de feature engineering complet.

Transforme les données brutes (data/raw/) en un dataset ML prêt à l'emploi :
une ligne par match, avec les features des deux équipes, des features
différentielles (blue - red) et le label (blue_win).

Usage:
    python -m src.feature_engineering.pipeline
"""

from __future__ import annotations

import logging
from collections.abc import Callable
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
    "rank_score",
    "elo_rating",
    "elo_games",
    "mastery_level",
    "mastery_points_log",
    "hist_winrate",
    "hist_avg_kda",
    "hist_avg_cs",
    "hist_champion_games",
    "hist_role_games",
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
                if feat not in team.columns:
                    continue  # feature absente (ex: données anciennes sans Elo)
                values = team[feat].dropna()
                record[f"{side}_{feat}_mean"] = values.mean() if len(values) else np.nan
                record[f"{side}_{feat}_min"] = values.min() if len(values) else np.nan
                record[f"{side}_{feat}_max"] = values.max() if len(values) else np.nan

            # Features par rôle (le rang du jungler compte plus que la moyenne)
            for role in ROLES:
                role_row = team[team["team_position"].str.lower() == role]
                if len(role_row):
                    record[f"{side}_{role}_rank_score"] = role_row["rank_score"].iloc[0]
                    if "elo_rating" in role_row.columns:
                        record[f"{side}_{role}_elo_rating"] = role_row["elo_rating"].iloc[0]
                    record[f"{side}_{role}_mastery_level"] = role_row["mastery_level"].iloc[0]
                    record[f"{side}_{role}_hist_champion_games"] = role_row[
                        "hist_champion_games"
                    ].iloc[0]

            # Flags équipe
            record[f"{side}_unranked_count"] = int(team["is_unranked"].sum())
            record[f"{side}_no_history_count"] = int((team["has_history"] == 0).sum())
            # Couverture des snapshots pré-match (présente si le join temporel
            # « pre_match » a été appliqué en amont) : fraction des 5 joueurs de
            # l'équipe dont le rang/mastery provient d'un snapshot strictement
            # antérieur au match. Utile comme feature (fiabilité du rang) et
            # pour filtrer le dataset sur les matchs entièrement couverts.
            if "has_pre_match_snapshot" in team.columns:
                record[f"{side}_pre_match_coverage"] = float(
                    team["has_pre_match_snapshot"].mean()
                )

        records.append(record)

    return pd.DataFrame(records)


def add_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features différentielles (blue - red).

    Souvent plus informatives que les valeurs absolues pour un modèle :
    ex: diff_rank_score_mean = écart de rang moyen entre les équipes.
    """
    df = df.copy()
    blue_cols = [
        c for c in df.columns if c.startswith("blue_") and c.replace("blue_", "red_") in df.columns
    ]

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


# Seuils de rang (tier_numeric * 400 = score minimum du tier)
RANK_THRESHOLDS = {
    "IRON": 0,
    "BRONZE": 400,
    "SILVER": 800,
    "GOLD": 1200,
    "PLATINUM": 1600,
    "EMERALD": 2000,
    "DIAMOND": 2400,
    "MASTER": 2800,
    "GRANDMASTER": 3200,
    "CHALLENGER": 3600,
}


def filter_by_min_rank(df: pd.DataFrame, min_tier: str = "MASTER") -> pd.DataFrame:
    """Filtre les matchs où les DEUX équipes ont un rang moyen >= min_tier.

    Args:
        df: Dataset avec colonnes blue_rank_score_mean et red_rank_score_mean.
        min_tier: Tier minimum (ex: "MASTER", "DIAMOND").

    Returns:
        DataFrame filtré.
    """
    threshold = RANK_THRESHOLDS.get(min_tier.upper(), 0)
    if threshold == 0:
        return df

    blue_col = "blue_rank_score_mean"
    red_col = "red_rank_score_mean"
    if blue_col not in df.columns or red_col not in df.columns:
        logger.warning(f"Colonnes {blue_col}/{red_col} absentes, filtre ignoré")
        return df

    # Les deux équipes doivent atteindre le seuil
    # (unranked = score 0 ou NaN → exclus automatiquement)
    mask = (df[blue_col] >= threshold) & (df[red_col] >= threshold)
    filtered = df[mask].copy()
    logger.info(
        f"Filtre rang >= {min_tier} ({threshold}+) : "
        f"{len(filtered):,}/{len(df):,} matchs conservés ({len(filtered)/max(1,len(df)):.1%})"
    )
    return filtered


def run_pipeline(
    raw_dir: Path = DATA_RAW,
    output_dir: Path = DATA_PROCESSED,
    history_window: int = 10,
    min_champion_games: int = 5,
    min_rank_tier: str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    snapshot_policy: str = "pre_match",
    max_snapshot_age_days: float | None = None,
    snapshot_grace_hours: float | None = None,
    output_suffix: str = "",
) -> pd.DataFrame:
    """Exécute le pipeline complet et sauvegarde le dataset.

    Args:
        raw_dir: Dossier des données brutes.
        output_dir: Dossier de sortie.
        history_window: Fenêtre d'historique joueur.
        min_champion_games: Min matchs pour winrate champion.
        min_rank_tier: Tier minimum pour filtrer (ex: "MASTER"). None = pas de filtre.
        progress_callback: Callback optionnel (progress 0..1, message) appelé à
            chaque étape — utilisé pour le registre de jobs du dashboard.
        snapshot_policy: « pre_match » (défaut) substitue les snapshots
            rang/mastery par le dernier fetch strictement antérieur au match
            (anti-leakage strict, voir temporal_contexts) ; « latest » garde le
            comportement historique (snapshot au moment de la collecte).
        max_snapshot_age_days: Borne optionnelle sur l'âge du snapshot pré-match
            utilisé (None = pas de borne).
        snapshot_grace_hours: Grâce optionnelle APRÈS la fin du match (ex: 24 =
            un snapshot fetché jusqu'à 24 h après la fin qualifie). Trade-off
            documenté : le snapshot inclut alors le delta LP du match (~±20-30 LP)
            = fuite faible du label, acceptée explicitement. None = strict.
        output_suffix: Suffixe ajouté aux noms des parquets de sortie (ex:
            "_strict") pour écrire une variante sans écraser les parquets
            existants (ex: match_features_full_strict.parquet).
    """

    def report(progress: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(progress, message)

    logger.info("=" * 60)
    logger.info("Pipeline de feature engineering — démarrage")
    logger.info("=" * 60)

    # 1. Charge les données brutes
    report(0.05, "Chargement des données brutes…")
    matches = load_matches(raw_dir / "matches")
    contexts = load_player_contexts(raw_dir / "players")

    # 1b. Join temporel des snapshots rang/mastery (anti-leakage strict)
    if snapshot_policy == "pre_match":
        try:
            from .temporal_contexts import apply_pre_match_snapshots
        except ImportError:
            from temporal_contexts import apply_pre_match_snapshots

        max_age_ms = int(max_snapshot_age_days * 86_400_000) if max_snapshot_age_days else None
        grace_ms = (
            int(snapshot_grace_hours * 3_600_000) if snapshot_grace_hours is not None else None
        )
        contexts = apply_pre_match_snapshots(
            contexts, max_snapshot_age_ms=max_age_ms, post_match_grace_ms=grace_ms
        )
    elif snapshot_policy != "latest":
        raise ValueError(f"snapshot_policy inconnu : {snapshot_policy!r}")

    # 2. Features champions (winrates sans leakage)
    logger.info("\n[1/4] Features champions...")
    matches = build_champion_features(matches, min_games_for_winrate=min_champion_games)
    report(0.35, "Features champions calculées")

    # 3. Features contextuelles
    logger.info("\n[2/4] Features contextuelles...")
    matches = build_contextual_features(matches)
    report(0.45, "Features contextuelles ajoutées")

    # 4. Features joueurs + agrégation par équipe
    logger.info("\n[3/4] Features joueurs...")
    player_feats = build_player_features(contexts, history_window=history_window)
    team_feats = aggregate_team_features(player_feats)
    report(0.80, "Features joueurs agrégées par équipe")

    # 5. Assemblage final
    logger.info("\n[4/4] Assemblage du dataset final...")
    report(0.90, "Assemblage du dataset final…")
    dataset = matches.merge(team_feats, on="match_id", how="left")
    dataset = add_differential_features(dataset)
    dataset = impute_missing(dataset)

    # 6. Filtre par rang minimum (optionnel)
    if min_rank_tier:
        dataset = filter_by_min_rank(dataset, min_rank_tier)

    # Colonnes à exclure des features (identifiants, label, brute non pre-match)
    exclude_cols = {"match_id", "blue_win", "game_creation_timestamp"}
    id_cols = [c for c in dataset.columns if c.endswith("_champion_name")]
    exclude_cols.update(id_cols)

    feature_cols = [c for c in dataset.columns if c not in exclude_cols]
    logger.info(f"Dataset final : {len(dataset)} matchs x {len(feature_cols)} features")

    # Sauvegarde
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = (f"_{min_rank_tier.lower()}" if min_rank_tier else "") + output_suffix
    full_path = output_dir / f"match_features_full{suffix}.parquet"
    dataset.to_parquet(full_path, index=False)

    ml_path = output_dir / f"match_dataset{suffix}.parquet"
    # game_creation_timestamp est conserve pour permettre les splits temporels
    # (colonne technique, exclue des features par les scripts d'entraînement)
    ml_dataset = dataset[["match_id", "blue_win", "game_creation_timestamp"] + feature_cols]
    ml_dataset.to_parquet(ml_path, index=False)

    # CSV pour inspection rapide
    ml_dataset.head(100).to_csv(output_dir / f"match_dataset{suffix}_sample.csv", index=False)

    logger.info(f"\nSauvegardé : {ml_path}")
    logger.info(f"Label balance : blue wins = {dataset['blue_win'].mean():.1%}")
    logger.info("=" * 60)
    report(1.0, f"{len(dataset)} matchs × {len(feature_cols)} features")
    return ml_dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline de feature engineering")
    parser.add_argument(
        "--min-rank",
        type=str,
        default=None,
        choices=list(RANK_THRESHOLDS.keys()),
        help="Tier minimum pour filtrer les matchs (ex: MASTER)",
    )
    parser.add_argument(
        "--snapshot-policy",
        type=str,
        default="pre_match",
        choices=["pre_match", "latest"],
        help=(
            "pre_match (défaut) : snapshots rang/mastery strictement antérieurs au "
            "match (anti-leakage) ; latest : snapshot au moment de la collecte"
        ),
    )
    parser.add_argument(
        "--snapshot-grace-hours",
        type=float,
        default=None,
        help=(
            "Grâce après la FIN du match (ex: 24) : un snapshot fetché jusqu'à N h "
            "après la fin qualifie. Inclut le delta LP du match (fuite faible "
            "acceptée). Défaut: None = strict pré-début."
        ),
    )
    parser.add_argument(
        "--launched-by",
        type=str,
        default=None,
        help="Qui lance le job (ex: agent:<session>, cron) — affiché dans le dashboard",
    )
    args = parser.parse_args()

    try:
        from src.utils.job_registry import track_job
    except ImportError:
        track_job = None  # Exécution directe hors package : pas de tracking

    if track_job is None:
        run_pipeline(
            min_rank_tier=args.min_rank,
            snapshot_policy=args.snapshot_policy,
            snapshot_grace_hours=args.snapshot_grace_hours,
        )
    else:
        with track_job(
            script="feature_engineering.pipeline",
            objective=(
                f"Feature engineering sur data/raw (min_rank={args.min_rank or 'aucun'}, "
                f"snapshots={args.snapshot_policy}"
                f"{f', grâce={args.snapshot_grace_hours}h' if args.snapshot_grace_hours else ''})"
            ),
            launched_by=args.launched_by,
        ) as job:
            run_pipeline(
                min_rank_tier=args.min_rank,
                progress_callback=job.set_progress,
                snapshot_policy=args.snapshot_policy,
                snapshot_grace_hours=args.snapshot_grace_hours,
            )
