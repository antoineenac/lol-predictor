"""Enrichissement batch des joueurs — rang + mastery pour tous les matchs collectés.

À lancer APRÈS collect_fast.py. Parcourt tous les matchs bruts dans data/raw/matches/,
extrait les PUUIDs uniques, et récupère en parallèle :
- Le rang soloQ de chaque joueur (League-V4)
- Toutes les masteries champions de chaque joueur (Champion-Mastery-V4)

Puis génère les contextes PlayerMatchContext :
- en JSON dans data/raw/players/ (défaut, incrémental : les fichiers existants
  sont skippés sauf --force)
- en parquet dans data/raw/players_parquet/ (--output-format parquet, écrit par
  parts ; les paires (match_id, puuid) déjà présentes sont skippées)

Le store SQLite `data/raw/enrichment.db` est incrémental : chaque batch n'écrit
que les joueurs du batch (l'ancien enrichment_cache.json monolithique est migré
automatiquement au premier run, puis peut être supprimé).

Usage:
    python -m src.data_collection.enrich_players
    python -m src.data_collection.enrich_players --batch-size 20 --max-concurrent 15
    python -m src.data_collection.enrich_players --output-format parquet
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Optional

from dotenv import load_dotenv

try:
    from .enrichment_store import EnrichmentStore
    from .riot_client import Platform, RiotAPIError
    from .riot_client_async import AsyncRiotAPIClient
    from .schemas import LeagueEntryDTO, PlayerMatchContext
except ImportError:
    from enrichment_store import EnrichmentStore
    from riot_client import Platform
    from riot_client_async import AsyncRiotAPIClient
    from schemas import LeagueEntryDTO, PlayerMatchContext

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
MATCHES_DIR = DATA_RAW_DIR / "matches"
PLAYERS_DIR = DATA_RAW_DIR / "players"
PLAYERS_PARQUET_DIR = DATA_RAW_DIR / "players_parquet"
STORE_DB_FILE = DATA_RAW_DIR / "enrichment.db"
LEGACY_CACHE_FILE = DATA_RAW_DIR / "enrichment_cache.json"

# Taille du cache LRU des masteries pendant la génération (borné en RAM)
MASTERY_LRU_MAXSIZE = 2048
# Nombre de matchs bufférisés avant écriture d'une part parquet
PARQUET_FLUSH_MATCHES = 1000


# ---------------------------------------------------------------------------
# Lecture streaming des matchs bruts (2 passes, RAM constante)
# ---------------------------------------------------------------------------


def iter_match_files(matches_dir: Optional[Path] = None) -> Iterator[tuple[str, dict, list[dict]]]:
    """Itère sur les matchs bruts sans tout charger en RAM.

    Yields:
        (match_id, info, participants) pour chaque fichier valide.
    """
    matches_dir = matches_dir or MATCHES_DIR
    for filepath in sorted(matches_dir.glob("*.json")):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            yield (
                data["metadata"]["matchId"],
                data["info"],
                data["info"]["participants"],
            )
        except Exception as e:
            logger.warning(f"Erreur lecture {filepath.name}: {e}")


def collect_unique_puuids(matches_dir: Optional[Path] = None) -> set[str]:
    """Passe 1 : extrait tous les PUUIDs uniques de tous les matchs."""
    matches_dir = matches_dir or MATCHES_DIR
    puuids: set[str] = set()
    for _match_id, _info, participants in iter_match_files(matches_dir):
        for p in participants:
            puuid = p.get("puuid", "")
            if puuid:
                puuids.add(puuid)
    return puuids


# ---------------------------------------------------------------------------
# Cache LRU borné pour les masteries pendant la génération
# ---------------------------------------------------------------------------


class MasteryLRU:
    """Charge les masteries par PUUID à la demande, avec cache borné."""

    def __init__(self, store: EnrichmentStore, maxsize: int = MASTERY_LRU_MAXSIZE):
        self.store = store
        self.maxsize = maxsize
        self._cache: OrderedDict[str, Optional[dict[str, dict]]] = OrderedDict()

    def get(self, puuid: str) -> Optional[dict[str, dict]]:
        """Retourne {championId: mastery} pour ce joueur (None si absent/erreur)."""
        if puuid in self._cache:
            self._cache.move_to_end(puuid)
            return self._cache[puuid]
        found, data = self.store.get_masteries(puuid)
        self._cache[puuid] = data if found else None
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return self._cache[puuid]


# ---------------------------------------------------------------------------
# Construction d'un contexte joueur
# ---------------------------------------------------------------------------


def build_context(
    participant: dict,
    info: dict,
    match_id: str,
    rank: Optional[LeagueEntryDTO],
    mastery_data: Optional[dict],
) -> PlayerMatchContext:
    """Construit le PlayerMatchContext d'un participant depuis le cache."""
    puuid = participant.get("puuid", "")
    champion_id = participant.get("championId", 0)

    return PlayerMatchContext(
        puuid=puuid,
        match_id=match_id,
        champion_id=champion_id,
        champion_name=participant.get("championName", ""),
        team_id=participant.get("teamId", 0),
        team_position=participant.get("teamPosition", ""),
        win=participant.get("win", False),
        rank_tier=rank.tier if rank else None,
        rank_division=rank.rank if rank else None,
        rank_lp=rank.leaguePoints if rank else None,
        rank_tier_numeric=rank.tier_numeric if rank else None,
        champion_mastery_level=mastery_data.get("championLevel") if mastery_data else None,
        champion_mastery_points=mastery_data.get("championPoints") if mastery_data else None,
        kills=participant.get("kills", 0),
        deaths=participant.get("deaths", 0),
        assists=participant.get("assists", 0),
        cs=participant.get("totalMinionsKilled", 0) + participant.get("neutralMinionsKilled", 0),
        gold_earned=participant.get("goldEarned", 0),
        damage_to_champions=participant.get("totalDamageDealtToChampions", 0),
        vision_score=participant.get("visionScore", 0),
        game_duration_seconds=info.get("gameDuration", 0),
        patch_version=".".join(info.get("gameVersion", "").split(".")[:2]),
        queue_id=info.get("queueId", 0),
        game_creation_timestamp=info.get("gameCreation", 0),
    )


# ---------------------------------------------------------------------------
# Sortie parquet (parts) — helpers
# ---------------------------------------------------------------------------


def load_existing_pairs(parquet_dir: Path) -> set[tuple[str, str]]:
    """Charge les paires (match_id, puuid) déjà présentes dans les parts parquet."""
    import pandas as pd

    pairs: set[tuple[str, str]] = set()
    if not parquet_dir.exists():
        return pairs
    for filepath in sorted(parquet_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(filepath, columns=["match_id", "puuid"])
            pairs.update(zip(df["match_id"], df["puuid"]))
        except Exception as e:
            logger.warning(f"Erreur lecture {filepath.name}: {e}")
    return pairs


# ---------------------------------------------------------------------------
# Enrichissement
# ---------------------------------------------------------------------------


async def enrich_all(
    client: AsyncRiotAPIClient,
    platform: Platform,
    store: EnrichmentStore,
    batch_size: int = 20,
    output_format: str = "json",
    force: bool = False,
) -> None:
    """Enrichit tous les joueurs des matchs collectés, puis génère les contextes."""
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)

    # Migration one-shot de l'ancien cache monolithique
    store.migrate_from_legacy_cache(LEGACY_CACHE_FILE)

    # Passe 1 : PUUIDs uniques (streaming, RAM constante)
    logger.info("Lecture des matchs bruts (passe 1/2)...")
    all_puuids = collect_unique_puuids()
    logger.info(f"  {len(all_puuids)} joueurs uniques")

    cached_ranks, cached_masteries = store.enriched_puuids()
    puuids_to_fetch = [p for p in all_puuids if p not in cached_ranks or p not in cached_masteries]
    logger.info(
        f"  {len(puuids_to_fetch)} joueurs à enrichir "
        f"({len(all_puuids) - len(puuids_to_fetch)} déjà en base)"
    )

    # Passe API : fetch par batch en parallèle, écriture incrémentale par batch
    for i in range(0, len(puuids_to_fetch), batch_size):
        batch = puuids_to_fetch[i : i + batch_size]
        logger.info(f"\nBatch {i // batch_size + 1}: {len(batch)} joueurs...")

        ranks_task = client.get_league_entries_batch(batch, platform)
        masteries_task = client.get_champion_masteries_batch(batch, platform)
        ranks_result, masteries_result = await asyncio.gather(ranks_task, masteries_task)

        for puuid, entries in ranks_result.items():
            if entries is not None:
                soloq = next(
                    (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                    None,
                )
                store.set_rank(puuid, soloq)

        for puuid, masteries in masteries_result.items():
            if masteries is not None:
                store.set_masteries(puuid, masteries)

        # Commit incrémental : seul ce batch est écrit, pas tout le cache
        store.commit()
        logger.info(
            f"  Cache sauvegardé ({store.count_ranks()} rangs, "
            f"{store.count_masteries()} masteries)"
        )

    # Passe 2 : génération des contextes (streaming)
    logger.info("\nGénération des contextes joueurs (passe 2/2)...")
    ranks_map = store.get_all_ranks()
    masteries_lru = MasteryLRU(store)

    if output_format == "parquet":
        generated = _generate_parquet(ranks_map, masteries_lru, force)
    else:
        generated = _generate_json(ranks_map, masteries_lru, force)

    logger.info(f"\n{generated} contextes joueurs générés")


def _iter_contexts(
    ranks_map: dict[str, Optional[dict]],
    masteries_lru: MasteryLRU,
) -> Iterator[PlayerMatchContext]:
    """Itère sur tous les contextes (match, participant) en streaming."""
    for match_id, info, participants in iter_match_files():
        for participant in participants:
            puuid = participant.get("puuid", "")
            champion_id = participant.get("championId", 0)

            rank_data = ranks_map.get(puuid)
            rank = LeagueEntryDTO(**rank_data) if rank_data else None

            masteries = masteries_lru.get(puuid) or {}
            mastery_data = masteries.get(str(champion_id))

            yield build_context(participant, info, match_id, rank, mastery_data)


def _generate_json(
    ranks_map: dict[str, Optional[dict]],
    masteries_lru: MasteryLRU,
    force: bool,
) -> int:
    """Génère les contextes en JSON, un fichier par (match, joueur). Incrémental."""
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    generated = 0
    skipped = 0
    for context in _iter_contexts(ranks_map, masteries_lru):
        filepath = PLAYERS_DIR / f"{context.match_id}_{context.puuid}.json"
        if filepath.exists() and not force:
            skipped += 1
            continue
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(context.model_dump(), f, indent=2)
        generated += 1
    if skipped:
        logger.info(f"  {skipped} contextes déjà présents, skippés (--force pour régénérer)")
    logger.info(f"  Contextes JSON dans {PLAYERS_DIR}")
    return generated


def _generate_parquet(
    ranks_map: dict[str, Optional[dict]],
    masteries_lru: MasteryLRU,
    force: bool,
) -> int:
    """Génère les contextes en parquet, écrits par parts. Incrémental."""
    import pandas as pd

    PLAYERS_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    existing = set() if force else load_existing_pairs(PLAYERS_PARQUET_DIR)
    if existing:
        logger.info(f"  {len(existing)} paires (match, joueur) déjà en parquet, skippées")

    run_id = int(time.time())
    part_idx = 0
    buffer: list[dict] = []
    generated = 0
    match_count = 0
    current_match_id: Optional[str] = None

    def flush() -> None:
        nonlocal part_idx, buffer
        if not buffer:
            return
        df = pd.DataFrame.from_records(buffer)
        filepath = PLAYERS_PARQUET_DIR / f"part-{run_id}-{part_idx:04d}.parquet"
        df.to_parquet(filepath, index=False)
        logger.info(f"  Part écrite: {filepath.name} ({len(df)} lignes)")
        part_idx += 1
        buffer = []

    for context in _iter_contexts(ranks_map, masteries_lru):
        if context.match_id != current_match_id:
            current_match_id = context.match_id
            match_count += 1
            if match_count % PARQUET_FLUSH_MATCHES == 0:
                flush()

        if (context.match_id, context.puuid) in existing:
            continue

        buffer.append(context.model_dump())
        generated += 1

    flush()
    logger.info(f"  Contextes parquet dans {PLAYERS_PARQUET_DIR}")
    return generated


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


async def async_main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Enrichissement batch des joueurs")
    parser.add_argument("--platform", type=str, default="EUW1", choices=[p.name for p in Platform])
    parser.add_argument("--batch-size", type=int, default=20, help="Joueurs par batch")
    parser.add_argument("--max-concurrent", type=int, default=15, help="Requêtes concurrentes max")
    parser.add_argument(
        "--output-format",
        type=str,
        default="json",
        choices=["json", "parquet"],
        help="Format de sortie des contextes (défaut: json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Régénère les contextes déjà existants (défaut: skip incrémental)",
    )
    args = parser.parse_args()

    platform = Platform[args.platform]

    async with AsyncRiotAPIClient(
        platform=platform,
        max_concurrent=args.max_concurrent,
    ) as client:
        with EnrichmentStore(STORE_DB_FILE) as store:
            await enrich_all(
                client,
                platform,
                store,
                batch_size=args.batch_size,
                output_format=args.output_format,
                force=args.force,
            )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
