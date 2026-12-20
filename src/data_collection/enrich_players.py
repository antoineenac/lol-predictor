"""Enrichissement batch des joueurs — rang + mastery, orienté COMPLÉTUDE.

Stratégie « données complètes d'abord » (décision projet) : plutôt que
d'enrichir les joueurs dans un ordre quelconque puis de générer les contextes
à la fin, on traite les joueurs **groupés par match** (matchs récents d'abord)
et on **génère les contextes au fil de l'eau** dès qu'un match a ses 10
joueurs enrichis. Les premiers matchs complets sont ainsi disponibles en
quelques minutes, pas après des jours de fetch.

Flux :
1. Indexation des matchs bruts (streaming) : participants par match,
   ordre de fetch groupé par match, matchs les plus récents d'abord
   (contexts les moins leakés : le snapshot rang/mastery est d'autant plus
   proche du pré-match que le match est récent).
2. Migration one-shot de l'ancien cache monolithique vers SQLite.
3. Fetch par batch (rang League-V4 + masteries Champion-Mastery-V4),
   commit SQLite incrémental après chaque batch.
4. Dès qu'un match a tous ses joueurs enrichis → génération immédiate de
   ses 10 contextes (JSON ou parquet par parts, skip des déjà générés).

Le store SQLite `data/raw/enrichment.db` est incrémental et resumable :
un run interrompu reprend où il en était (joueurs déjà en base skippés,
contextes déjà générés skippés).

Usage:
    python -m src.data_collection.enrich_players --output-format parquet
    python -m src.data_collection.enrich_players --batch-size 30 --max-concurrent 10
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
# Nombre de contextes bufférisés avant écriture d'une part parquet (~100 matchs)
PARQUET_FLUSH_CONTEXTS = 1000
# Intervalle max entre deux flushs parquet (secondes) — durable même à débit lent
PARQUET_FLUSH_INTERVAL = 120.0


# ---------------------------------------------------------------------------
# Lecture streaming des matchs bruts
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
    """Construit le PlayerMatchContext d'un participant depuis le store."""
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
# Suivi de complétude des matchs
# ---------------------------------------------------------------------------


class MatchCompletionTracker:
    """Suit quels matchs ont tous leurs joueurs enrichis (rang + masteries).

    Un joueur est « enrichi » quand ses DEUX endpoints (rang et masteries)
    sont en base. `mark_enriched` est appelé uniquement pour les joueurs
    dont le fetch a réellement réussi dans ce run.
    """

    def __init__(self, match_participants: dict[str, list[str]], enriched: set[str]):
        self.remaining: dict[str, int] = {}
        self.player_matches: dict[str, list[str]] = {}
        for match_id, puuids in match_participants.items():
            self.remaining[match_id] = 0
            for puuid in puuids:
                if not puuid:
                    continue
                self.player_matches.setdefault(puuid, []).append(match_id)
                if puuid not in enriched:
                    self.remaining[match_id] += 1
        self.completed: set[str] = {m for m, r in self.remaining.items() if r == 0}

    def mark_enriched(self, puuid: str) -> list[str]:
        """Décrémente les matchs de ce joueur ; retourne les nouvellement complets."""
        newly_completed: list[str] = []
        for match_id in self.player_matches.get(puuid, []):
            if match_id in self.completed:
                continue
            self.remaining[match_id] -= 1
            if self.remaining[match_id] <= 0:
                self.completed.add(match_id)
                newly_completed.append(match_id)
        return newly_completed


# ---------------------------------------------------------------------------
# Écriture des contextes au fil de l'eau (JSON ou parquet par parts)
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


class ContextWriter:
    """Écrit les contextes au fil de l'eau, avec skip des déjà générés.

    - mode « parquet » : buffer + parts de PARQUET_FLUSH_CONTEXTS lignes ;
      skip des paires (match_id, puuid) déjà présentes dans les parts.
    - mode « json » : un fichier par contexte ; skip si le fichier existe.
    """

    def __init__(self, output_format: str, force: bool = False):
        self.output_format = output_format
        self.force = force
        self.generated = 0
        self.skipped = 0
        self._buffer: list[dict] = []
        self._run_id = int(time.time())
        self._part_idx = 0
        self._last_flush = time.monotonic()
        self._existing_pairs: set[tuple[str, str]] = set()
        if output_format == "parquet":
            PLAYERS_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            if not force:
                self._existing_pairs = load_existing_pairs(PLAYERS_PARQUET_DIR)
                if self._existing_pairs:
                    logger.info(f"  {len(self._existing_pairs)} paires déjà en parquet, skippées")
        else:
            PLAYERS_DIR.mkdir(parents=True, exist_ok=True)

    def write_context(self, context: PlayerMatchContext) -> None:
        """Écrit (ou skip) un contexte."""
        if self.output_format == "parquet":
            if not self.force and (context.match_id, context.puuid) in self._existing_pairs:
                self.skipped += 1
                return
            self._buffer.append(context.model_dump())
            self.generated += 1
            if len(self._buffer) >= PARQUET_FLUSH_CONTEXTS or (
                time.monotonic() - self._last_flush >= PARQUET_FLUSH_INTERVAL
            ):
                self._flush()
        else:
            filepath = PLAYERS_DIR / f"{context.match_id}_{context.puuid}.json"
            if filepath.exists() and not self.force:
                self.skipped += 1
                return
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(context.model_dump(), f, indent=2)
            self.generated += 1

    def _flush(self) -> None:
        if not self._buffer:
            return
        import pandas as pd

        df = pd.DataFrame.from_records(self._buffer)
        filepath = PLAYERS_PARQUET_DIR / f"part-{self._run_id}-{self._part_idx:04d}.parquet"
        df.to_parquet(filepath, index=False)
        logger.info(f"  Part écrite : {filepath.name} ({len(df)} lignes)")
        self._part_idx += 1
        self._buffer = []
        self._last_flush = time.monotonic()

    def close(self) -> None:
        """Flush final du buffer parquet."""
        self._flush()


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
) -> dict:
    """Enrichit les joueurs groupés par match et génère les contextes au fil de l'eau.

    Returns:
        Résumé : matchs_total, matchs_complets, contextes_générés,
        contextes_skippés, joueurs_to_fetch.
    """
    # Migration one-shot de l'ancien cache monolithique
    store.migrate_from_legacy_cache(LEGACY_CACHE_FILE)

    # Passe 1 : indexation des matchs (streaming)
    logger.info("Indexation des matchs bruts...")
    match_participants: dict[str, list[str]] = {}
    match_ts: dict[str, int] = {}
    for match_id, info, participants in iter_match_files():
        match_participants[match_id] = [p.get("puuid", "") for p in participants]
        match_ts[match_id] = info.get("gameCreation", 0)
    total_matches = len(match_participants)
    logger.info(f"  {total_matches} matchs indexés")

    cached_ranks, cached_masteries = store.enriched_puuids()
    enriched = cached_ranks & cached_masteries

    # Ordre de fetch : groupé par match, matchs les plus récents d'abord
    ordered_match_ids = sorted(match_participants, key=lambda m: match_ts.get(m, 0), reverse=True)
    ordered_puuids: list[str] = []
    seen: set[str] = set()
    for match_id in ordered_match_ids:
        for puuid in match_participants[match_id]:
            if puuid and puuid not in seen:
                seen.add(puuid)
                ordered_puuids.append(puuid)
    to_fetch = [p for p in ordered_puuids if p not in enriched]
    logger.info(
        f"  {len(seen)} joueurs uniques : {len(to_fetch)} à enrichir, "
        f"{len(enriched)} déjà en base"
    )

    tracker = MatchCompletionTracker(match_participants, enriched)
    logger.info(f"  {len(tracker.completed)}/{total_matches} matchs déjà complets")

    ranks_map = store.get_all_ranks()
    masteries_lru = MasteryLRU(store)
    writer = ContextWriter(output_format, force)

    def generate_match(match_id: str) -> None:
        """Génère les contextes d'un match complet (fichier relu à la demande)."""
        path = MATCHES_DIR / f"{match_id}.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"  Lecture impossible pour {match_id}: {e}")
            return
        info = data["info"]
        for participant in info["participants"]:
            puuid = participant.get("puuid", "")
            champion_id = participant.get("championId", 0)
            rank_data = ranks_map.get(puuid)
            rank = LeagueEntryDTO(**rank_data) if rank_data else None
            masteries = masteries_lru.get(puuid) or {}
            mastery_data = masteries.get(str(champion_id))
            writer.write_context(build_context(participant, info, match_id, rank, mastery_data))

    # Catch-up : matchs déjà complets grâce aux runs précédents
    catchup = sorted(tracker.completed, key=lambda m: match_ts.get(m, 0), reverse=True)
    for match_id in catchup:
        generate_match(match_id)
    if catchup:
        logger.info(f"  Catch-up : {len(catchup)} matchs complets générés")

    # Fetch par batch + génération au fil de l'eau
    for i in range(0, len(to_fetch), batch_size):
        batch = to_fetch[i : i + batch_size]
        ranks_result, masteries_result = await asyncio.gather(
            client.get_league_entries_batch(batch, platform),
            client.get_champion_masteries_batch(batch, platform),
        )

        for puuid, entries in ranks_result.items():
            if entries is not None:
                soloq = next(
                    (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                    None,
                )
                store.set_rank(puuid, soloq)
                ranks_map[puuid] = soloq
        for puuid, masteries in masteries_result.items():
            if masteries is not None:
                store.set_masteries(puuid, masteries)

        # Un joueur n'est « enrichi » que si ses DEUX endpoints ont réussi
        newly_enriched = [
            p
            for p in batch
            if ranks_result.get(p) is not None and masteries_result.get(p) is not None
        ]
        store.commit()

        newly_completed: list[str] = []
        for puuid in newly_enriched:
            newly_completed.extend(tracker.mark_enriched(puuid))
        for match_id in newly_completed:
            generate_match(match_id)

        done = len(tracker.completed)
        logger.info(
            f"  Batch {i // batch_size + 1}: {len(newly_enriched)}/{len(batch)} enrichis | "
            f"{done}/{total_matches} matchs complets ({done / max(1, total_matches):.1%}) | "
            f"{writer.generated} contextes générés"
        )

    writer.close()
    done = len(tracker.completed)
    logger.info(
        f"\nTerminé : {done}/{total_matches} matchs complets "
        f"({done / max(1, total_matches):.1%}), {writer.generated} contextes générés, "
        f"{writer.skipped} skippés (déjà présents)"
    )
    if done < total_matches:
        logger.info(
            f"  {total_matches - done} matchs incomplets (joueurs en échec de fetch) — "
            "relance le script pour retenter"
        )
    return {
        "matchs_total": total_matches,
        "matchs_complets": done,
        "contextes_générés": writer.generated,
        "contextes_skippés": writer.skipped,
        "joueurs_to_fetch": len(to_fetch),
    }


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
