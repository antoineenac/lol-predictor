"""Construit le dataset de fine-tuning JEV depuis les données collectées.

Chaîne de construction :
1. ``run_pipeline()`` : features pré-match (anti-leakage temporel) sur tous les
   matchs bruts + contextes joueurs → ``data/processed/match_dataset.parquet``.
2. Filtre qualité :
   - ``queue_id == 420`` (ranked soloQ — cohérent avec le prompt JEV ; le stock
     historique EUW1 contient des normales 400/430/440) ;
   - matchs ayant des contextes joueurs réels (sinon les features sont des
     imputations neutres sans signal).
3. Tri temporel croissant — ``finetune.py`` splitte les 15 % DERNIERS en
   validation (split temporel, jamais aléatoire).
4. ``export_jev_dataset()`` → ``data/processed/jev_dataset.jsonl``
   (option B : prompt texte + bloc JSON structuré, ``include_structured=True``).

Usage:
    python scripts/build_jev_dataset.py
    python scripts/build_jev_dataset.py --min-rank MASTER
    python scripts/build_jev_dataset.py --skip-pipeline  # réexporte depuis le parquet existant
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.feature_engineering.context_io import load_player_contexts  # noqa: E402
from src.feature_engineering.encoder import export_jev_dataset  # noqa: E402
from src.feature_engineering.pipeline import (  # noqa: E402
    DATA_PROCESSED,
    DATA_RAW,
    run_pipeline,
)
from src.utils.job_registry import track_job  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SOLOQ_QUEUE_ID = 420


def build_jev_dataset(
    min_rank_tier: str | None = None,
    skip_pipeline: bool = False,
    output_name: str = "jev_dataset.jsonl",
    job=None,
) -> Path:
    """Construit le JSONL JEV et retourne son chemin."""
    suffix = f"_{min_rank_tier.lower()}" if min_rank_tier else ""
    features_path = DATA_PROCESSED / f"match_dataset{suffix}.parquet"
    output_path = DATA_PROCESSED / output_name

    # 1. Pipeline de features (long : chargement de tous les matchs bruts)
    if not skip_pipeline:
        def report(progress: float, message: str) -> None:
            if job is not None:
                job.set_progress(progress * 0.8, message)

        run_pipeline(
            raw_dir=DATA_RAW,
            output_dir=DATA_PROCESSED,
            min_rank_tier=min_rank_tier,
            progress_callback=report,
        )
    else:
        logger.info(f"Pipeline sauté — réexport depuis {features_path}")

    # 2. Chargement du dataset de features
    dataset = pd.read_parquet(features_path)
    logger.info(f"Dataset features : {len(dataset):,} matchs × {len(dataset.columns)} colonnes")

    # 3. Filtres qualité
    before = len(dataset)
    dataset = dataset[dataset["queue_id"] == SOLOQ_QUEUE_ID]
    logger.info(f"Filtre soloQ (420) : {len(dataset):,}/{before:,} matchs conservés")

    # Matchs avec contextes joueurs réels (sinon features imputées neutres)
    contexts = load_player_contexts(DATA_RAW / "players")
    context_match_ids = set(contexts["match_id"].unique())
    before = len(dataset)
    dataset = dataset[dataset["match_id"].isin(context_match_ids)]
    logger.info(
        f"Filtre contextes joueurs : {len(dataset):,}/{before:,} matchs conservés "
        f"({len(context_match_ids):,} matchs avec contextes au total)"
    )

    # 4. Tri temporel croissant (le split train/val de finetune.py prend les
    #    15 % derniers → validation sur les matchs les plus récents)
    dataset = dataset.sort_values("game_creation_timestamp").reset_index(drop=True)

    # 5. Export JSONL option B
    if job is not None:
        job.set_progress(0.9, f"Export de {len(dataset):,} exemples JEV…")
    n = export_jev_dataset(dataset, output_path, include_structured=True)

    # 6. Statistiques
    blue_rate = dataset["blue_win"].mean()
    t_min = pd.to_datetime(dataset["game_creation_timestamp"].min(), unit="ms")
    t_max = pd.to_datetime(dataset["game_creation_timestamp"].max(), unit="ms")
    logger.info("=" * 60)
    logger.info(f"Dataset JEV : {n:,} exemples → {output_path}")
    logger.info(f"  Label balance : blue wins = {blue_rate:.1%}")
    logger.info(f"  Période : {t_min} → {t_max}")
    logger.info(f"  Split temporel à l'entraînement : 85% train / 15% val (fin de période)")
    logger.info("=" * 60)

    # Aperçu du premier prompt
    with open(output_path, "r", encoding="utf-8") as f:
        first = f.readline()
    import json

    example = json.loads(first)
    logger.info("Aperçu du prompt (500 premiers caractères) :")
    logger.info(example["input"][:500])
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-rank", type=str, default=None, help="Filtre tier min (ex: MASTER)")
    parser.add_argument("--skip-pipeline", action="store_true", help="Réexporte depuis le parquet existant")
    parser.add_argument("--output-name", type=str, default="jev_dataset.jsonl")
    parser.add_argument("--launched-by", type=str, default="agent:performance")
    args = parser.parse_args()

    with track_job(
        script="feature_engineering.build_jev_dataset",
        objective=(
            f"Construction du dataset JEV depuis les données collectées "
            f"(filtre soloQ 420 + contextes réels, tri temporel, option B)"
            + (f", rang >= {args.min_rank}" if args.min_rank else "")
        ),
        launched_by=args.launched_by,
    ) as job:
        build_jev_dataset(
            min_rank_tier=args.min_rank,
            skip_pipeline=args.skip_pipeline,
            output_name=args.output_name,
            job=job,
        )


if __name__ == "__main__":
    main()
