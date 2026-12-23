"""Chargement des contextes joueurs (JSON et/ou parquet) en DataFrame.

Source de vérité unique pour lire :
- data/raw/players_parquet/ : parts parquet écrites par
  `enrich_players --output-format parquet` (format recommandé, chargement rapide)
- data/raw/players/ : fichiers JSON historique (un fichier par contexte)

Les deux sources sont fusionnées et dédoublonnées sur (match_id, puuid) — en cas
doublon le parquet l'emporte — ce qui rend la transition JSON -> parquet
transparente et incrémentale.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def load_player_contexts(
    players_dir: Path,
    parquet_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Charge tous les contextes joueurs en DataFrame.

    Args:
        players_dir: Dossier descontexts JSON (data/raw/players).
        parquet_dir: Dossier des parts parquet (défaut: <players_dir.parent>/players_parquet).

    Returns:
        DataFrame dédoublonné sur (match_id, puuid).

    Raises:
        ValueError: si aucune source ne contient de contextes.
    """
    if parquet_dir is None:
        parquet_dir = players_dir.parent / "players_parquet"

    frames: list[pd.DataFrame] = []

    # 1. Parts parquet (format recommandé)
    if parquet_dir.exists():
        parts = sorted(parquet_dir.glob("*.parquet"))
        frames_parquet = []
        for p in parts:
            try:
                frames_parquet.append(pd.read_parquet(p))
            except Exception as e:
                # Part en cours d'écriture par la collecte concurrente : on la
                # ignore, elle sera lue au prochain run.
                logger.warning(f"Part parquet illisible ignorée {p.name}: {e}")
        if frames_parquet:
            df_parquet = pd.concat(frames_parquet, ignore_index=True)
            frames.append(df_parquet)
            logger.info(
                f"  {len(df_parquet)} contextes lus depuis {len(frames_parquet)} parts parquet "
                f"({parquet_dir})"
            )

    # 2. Fichiers JSON (historique / fallback)
    json_files = sorted(players_dir.glob("*.json")) if players_dir.exists() else []
    if json_files:
        records = []
        for filepath in json_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
            except Exception as e:
                logger.warning(f"Erreur lecture {filepath.name}: {e}")
        if records:
            frames.append(pd.DataFrame(records))
            logger.info(
                f"  {len(records)} contextes lus depuis {len(json_files)} fichiers JSON "
                f"({players_dir})"
            )

    if not frames:
        raise ValueError(f"Aucun contexte joueur trouvé dans {players_dir} ni {parquet_dir}")

    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    # Le parquet est concaténé en premier : il l'emporte en cas de doublon
    df = df.drop_duplicates(subset=["match_id", "puuid"], keep="first")
    if len(df) < before:
        logger.info(f"  {before - len(df)} doublons (match_id, puuid) supprimés")

    logger.info(f"Chargé {len(df)} contextes joueurs ({df['puuid'].nunique()} joueurs uniques)")
    return df
