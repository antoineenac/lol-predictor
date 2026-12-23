"""Enrichissement batch des joueurs — entonnoir orienté COMPLÉTUDE CIBLE.

Stratégie « données complètes pour la catégorie cible » (décision projet) :
au lieu d'enrichir tous les joueurs de tous les matchs avec les deux
endpoints, on traite les matchs **par chunks, du plus récent au plus ancien**,
et on applique un entonnoir :

1. **Rangs d'abord** : fetch League-V4 pour les joueurs qui n'ont pas encore
   de rang en base (1 requête/joueur).
2. **Qualification** : un match est retenu si ses DEUX équipes ont un
   rank_score moyen >= `--min-rank` (miroir de `filter_by_min_rank` du
   pipeline). Sans `--min-rank`, tous les matchs sont retenus.
3. **Masteries différées** : fetch Champion-Mastery-V4 uniquement pour les
   joueurs des matchs retenus qui n'ont pas encore leurs masteries.
4. **Génération** : contextes du match retenus dès qu'il est complet
   (rangs + masteries), au fil de l'eau, en JSON ou parquet par parts.

Le store SQLite `data/raw/enrichment.db` est incrémental et resumable :
run interrompu → reprise exacte (joueurs en base skippés, contextes déjà
générés skippés, qualification recalculée localement). Les échecs de fetch
laissent le match « incomplet » et seront retentés au run suivant.

Usage:
    python -m src.data_collection.enrich_players --queues 420 --min-rank MASTER --output-format parquet
    python -m src.data_collection.enrich_players --queues 420 --ranks-only   # diagnostic : combien de matchs qualifiés ?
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
# Encodage du rang — MIROIR de feature_engineering/pipeline.py
# (RANK_THRESHOLDS) et player_features.py (TIER_NUMERIC / DIVISION_NUMERIC /
# encode_rank). Toute modification de l'encodage doit être répercutée des
# deux côtés pour que la qualification ici == le filtre du pipeline.
# ---------------------------------------------------------------------------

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
RANK_THRESHOLDS = {tier: n * 400 for tier, n in TIER_NUMERIC.items()}


def rank_score(entry: Optional[dict]) -> Optional[float]:
    """Score continu du rang (miroir de encode_rank) ; None si unranked/invalide."""
    if not entry:
        return None
    tier = TIER_NUMERIC.get(str(entry.get("tier", "")).upper(), -1)
    if tier < 0:
        return None
    division = entry.get("rank") or "I"
    div = DIVISION_NUMERIC.get(division.upper(), 3) if isinstance(division, str) else 3
    lp = entry.get("leaguePoints") or 0
    return tier * 400 + div * 100 + lp


def team_rank_mean(puuids: list[str], ranks_map: dict[str, Optional[dict]]) -> float:
    """Moyenne des rank_score de l'équipe ; les unranked sont exclus (dropna).

    Équipe entièrement unranked → 0.0 (comportement d'imputation du pipeline).
    """
    scores = []
    for puuid in puuids:
        score = rank_score(ranks_map.get(puuid))
        if score is not None:
            scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0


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
    fetched_at: int = 0,
) -> PlayerMatchContext:
    """Construit le PlayerMatchContext d'un participant depuis le store.

    ``fetched_at`` horodate (epoch ms) le fetch des valeurs rang/mastery de cette
    ligne — requis pour le join « snapshot strictement pré-match » en feature
    engineering. 0 = inconnu (legacy).
    """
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
        fetched_at=fetched_at,
    )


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

    - mode « parquet » : buffer + parts (flush à PARQUET_FLUSH_CONTEXTS ou
      ``flush_interval``) ; skip des paires déjà présentes. L'ensemble
      ``existing_pairs`` est mis à jour à chaque flush : il reflète la vérité
      DISQUE (utilisé par collect_region pour ne déclarer un match « pending »
      terminé qu'une fois ses contextes réellement écrit)
    - mode « json » : un fichier par contexte ; skip si le fichier existe.
    """

    def __init__(
        self,
        output_format: str,
        force: bool = False,
        flush_interval: float = PARQUET_FLUSH_INTERVAL,
    ):
        self.output_format = output_format
        self.force = force
        self.flush_interval = flush_interval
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

    @property
    def existing_pairs(self) -> set[tuple[str, str]]:
        """Paires (match_id, puuid) déjà générées (mode parquet)."""
        return self._existing_pairs

    def write_context(self, context: PlayerMatchContext) -> None:
        """Écrit (ou skip) un contexte."""
        if self.output_format == "parquet":
            if not self.force and (context.match_id, context.puuid) in self._existing_pairs:
                self.skipped += 1
                return
            self._buffer.append(context.model_dump())
            self.generated += 1
            if len(self._buffer) >= PARQUET_FLUSH_CONTEXTS:
                self._flush()
            else:
                self.flush_if_due()
        else:
            filepath = PLAYERS_DIR / f"{context.match_id}_{context.puuid}.json"
            if filepath.exists() and not self.force:
                self.skipped += 1
                return
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(context.model_dump(), f, indent=2)
            self.generated += 1

    def flush_if_due(self, force: bool = False) -> None:
        """Flush le buffer si l'intervalle est écoulé (ou si force=True)."""
        if self.output_format != "parquet" or not self._buffer:
            return
        if force or (time.monotonic() - self._last_flush >= self.flush_interval):
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        import pandas as pd

        df = pd.DataFrame.from_records(self._buffer)
        filepath = PLAYERS_PARQUET_DIR / f"part-{self._run_id}-{self._part_idx:04d}.parquet"
        df.to_parquet(filepath, index=False)
        logger.info(f"  Part écrite : {filepath.name} ({len(df)} lignes)")
        # La vérité disque avance : les paires flushées ne seront plus
        # régénérées après un redémarrage.
        self._existing_pairs.update((row["match_id"], row["puuid"]) for row in self._buffer)
        self._part_idx += 1
        self._buffer = []
        self._last_flush = time.monotonic()

    def close(self) -> None:
        """Flush final du buffer parquet."""
        self._flush()


# ---------------------------------------------------------------------------
# Enrichissement — entonnoir par chunks de matchs
# ---------------------------------------------------------------------------


async def enrich_all(
    client: AsyncRiotAPIClient,
    platform: Platform,
    store: EnrichmentStore,
    batch_size: int = 30,
    output_format: str = "json",
    force: bool = False,
    queues: Optional[set[int]] = None,
    min_rank_tier: Optional[str] = None,
    ranks_only: bool = False,
) -> dict:
    """Enrichit les matchs ciblés par entonnoir : rangs → qualification → masteries → contextes.

    Args:
        queues: Files à cibler (ex: {420}) ; None = toutes les files.
        min_rank_tier: Tier minimum requis pour les DEUX équipes (ex: "MASTER") ;
            None = pas de filtre de qualification.
        ranks_only: Si True, fetch les rangs et évalue la qualification sans
            fetcher les masteries ni générer de contextes (mode diagnostic).

    Returns:
        Résumé chiffré du run (matchs ciblés, qualifiés, générés, requêtes).
    """
    store.migrate_from_legacy_cache(LEGACY_CACHE_FILE)

    threshold = None
    if min_rank_tier:
        threshold = RANK_THRESHOLDS.get(min_rank_tier.upper())
        if threshold is None:
            raise ValueError(
                f"Tier inconnu : {min_rank_tier} (choisir parmi {list(RANK_THRESHOLDS)})"
            )

    # 1. Indexation des matchs ciblés (streaming)
    logger.info("Indexation des matchs bruts...")
    match_participants: dict[str, list[tuple[str, int]]] = {}  # match_id -> [(puuid, teamId)]
    match_ts: dict[str, int] = {}
    for match_id, info, participants in iter_match_files():
        if queues is not None and info.get("queueId", 0) not in queues:
            continue
        match_participants[match_id] = [
            (p.get("puuid", ""), p.get("teamId", 0)) for p in participants
        ]
        match_ts[match_id] = info.get("gameCreation", 0)
    total = len(match_participants)
    logger.info(
        f"  {total} matchs indexés"
        + (f" (files {sorted(queues)})" if queues else "")
        + (f" — filtre {min_rank_tier} (>= {threshold})" if threshold else "")
    )

    # 2. État du store
    ranks_map = store.get_all_ranks()  # puuid -> entry (None = unranked, clé présente)
    rank_ts_map = store.get_all_rank_fetched_ats()  # puuid -> epoch ms du fetch
    mastery_ts_map = store.get_all_masteries_fetched_ats()
    _, mastery_rows = store.enriched_puuids()
    mastery_set = set(mastery_rows)

    ordered_match_ids = sorted(match_participants, key=lambda m: match_ts.get(m, 0), reverse=True)
    matches_per_chunk = max(1, batch_size // 10)

    writer = ContextWriter(output_format, force)
    masteries_lru = MasteryLRU(store)

    stats = {
        "ranks_fetched": 0,
        "masteries_fetched": 0,
        "fetch_failures": 0,
        "matches_rank_complete": 0,
        "matches_qualifying": 0,
        "matches_generated": 0,
        "matches_already_done": 0,
        "matches_non_qualifying": 0,
        "matches_incomplete": 0,
    }

    def players_of(match_id: str) -> list[str]:
        return [p for p, _team in match_participants[match_id] if p]

    def rank_complete(match_id: str) -> bool:
        return all(p in ranks_map for p in players_of(match_id))

    def mastery_complete(match_id: str) -> bool:
        return all(p in mastery_set for p in players_of(match_id))

    def already_generated(match_id: str) -> bool:
        puuids = players_of(match_id)
        if output_format == "parquet":
            return all((match_id, p) in writer.existing_pairs for p in puuids)
        return all((PLAYERS_DIR / f"{match_id}_{p}.json").exists() for p in puuids)

    def qualifies(match_id: str) -> bool:
        if threshold is None:
            return True
        parts = match_participants[match_id]
        blue = [p for p, team in parts if team == 100]
        red = [p for p, team in parts if team != 100]
        return (
            team_rank_mean(blue, ranks_map) >= threshold
            and team_rank_mean(red, ranks_map) >= threshold
        )

    def generate_match(match_id: str) -> None:
        """Génère les contextes d'un match (fichier relu à la demande)."""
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
            # Horodatage du snapshot = max(fetch rang, fetch masteries) : les deux
            # valeurs de la ligne sont « aussi récentes que » ce timestamp.
            fetched_at = max(rank_ts_map.get(puuid, 0), mastery_ts_map.get(puuid, 0))
            writer.write_context(
                build_context(participant, info, match_id, rank, mastery_data, fetched_at)
            )

    async def fetch_ranks(puuids: list[str]) -> None:
        if not puuids:
            return
        result = await client.get_league_entries_batch(puuids, platform)
        for puuid, entries in result.items():
            if entries is not None:
                soloq = next(
                    (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                    None,
                )
                rank_ts_map[puuid] = store.set_rank(puuid, soloq)
                ranks_map[puuid] = soloq
                stats["ranks_fetched"] += 1
            else:
                stats["fetch_failures"] += 1
        store.commit()

    async def fetch_masteries(puuids: list[str]) -> None:
        if not puuids or ranks_only:
            return
        result = await client.get_champion_masteries_batch(puuids, platform)
        for puuid, masteries in result.items():
            if masteries is not None:
                mastery_ts_map[puuid] = store.set_masteries(puuid, masteries)
                mastery_set.add(puuid)
                stats["masteries_fetched"] += 1
            else:
                stats["fetch_failures"] += 1
        store.commit()

    # 3. Boucle par chunks de matchs (du plus récent au plus ancien)
    for i in range(0, len(ordered_match_ids), matches_per_chunk):
        chunk = ordered_match_ids[i : i + matches_per_chunk]

        # Phase A — rangs manquants du chunk (dédoublonnés)
        needing_ranks: list[str] = []
        seen: set[str] = set()
        for match_id in chunk:
            for puuid in players_of(match_id):
                if puuid not in ranks_map and puuid not in seen:
                    seen.add(puuid)
                    needing_ranks.append(puuid)
        for j in range(0, len(needing_ranks), batch_size):
            await fetch_ranks(needing_ranks[j : j + batch_size])

        # Phase B — qualification, masteries des retenus, génération
        for match_id in chunk:
            if not rank_complete(match_id):
                stats["matches_incomplete"] += 1
                continue
            stats["matches_rank_complete"] += 1
            if not force and already_generated(match_id) and mastery_complete(match_id):
                stats["matches_already_done"] += 1
                continue
            if not qualifies(match_id):
                stats["matches_non_qualifying"] += 1
                continue
            stats["matches_qualifying"] += 1
            if ranks_only:
                continue
            needing_masteries = [p for p in players_of(match_id) if p not in mastery_set]
            for j in range(0, len(needing_masteries), batch_size):
                await fetch_masteries(needing_masteries[j : j + batch_size])
            if not mastery_complete(match_id):
                stats["matches_incomplete"] += 1
                continue
            generate_match(match_id)
            stats["matches_generated"] += 1

        logger.info(
            f"  Chunk {i // matches_per_chunk + 1}/"
            f"{(len(ordered_match_ids) + matches_per_chunk - 1) // matches_per_chunk} : "
            f"{stats['matches_qualifying']} qualifiés, {stats['matches_generated']} générés | "
            f"{writer.generated} contextes | requetes: {stats['ranks_fetched']} rangs, "
            f"{stats['masteries_fetched']} masteries"
        )

    writer.close()
    summary = {
        "matchs_cibles": total,
        "matchs_rang_complets": stats["matches_rank_complete"],
        "matchs_qualifies": stats["matches_qualifying"],
        "matchs_generes": stats["matches_generated"],
        "matchs_deja_faits": stats["matches_already_done"],
        "matchs_non_qualifies": stats["matches_non_qualifying"],
        "matchs_incomplets": stats["matches_incomplete"],
        "contextes_générés": writer.generated,
        "contextes_skippés": writer.skipped,
        "requetes_rangs": stats["ranks_fetched"],
        "requetes_masteries": stats["masteries_fetched"],
        "echecs_fetch": stats["fetch_failures"],
    }
    logger.info(f"\nTerminé : {summary}")
    if stats["matches_incomplete"]:
        logger.info(
            f"  {stats['matches_incomplete']} matchs incomplets (échecs de fetch) — "
            "relance le script pour retenter"
        )
    return summary


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


async def async_main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Enrichissement batch des joueurs (entonnoir)")
    parser.add_argument("--platform", type=str, default="EUW1", choices=[p.name for p in Platform])
    parser.add_argument("--batch-size", type=int, default=30, help="Joueurs max par requête batch")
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
    parser.add_argument(
        "--queues",
        type=str,
        default="",
        help="Files à cibler séparées par virgules (ex: 420). Vide = toutes les files",
    )
    parser.add_argument(
        "--min-rank",
        type=str,
        default="",
        help=f"Tier minimum pour les DEUX équipes (ex: MASTER). Choix: {list(RANK_THRESHOLDS)}",
    )
    parser.add_argument(
        "--ranks-only",
        action="store_true",
        help="Fetch les rangs et évalue la qualification sans masteries ni génération (diagnostic)",
    )
    args = parser.parse_args()

    queues = {int(q.strip()) for q in args.queues.split(",") if q.strip()} if args.queues else None
    min_rank_tier = args.min_rank.strip() or None
    if min_rank_tier and min_rank_tier.upper() not in RANK_THRESHOLDS:
        parser.error(
            f"--min-rank invalide : {min_rank_tier} (choisir parmi {list(RANK_THRESHOLDS)})"
        )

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
                queues=queues,
                min_rank_tier=min_rank_tier,
                ranks_only=args.ranks_only,
            )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
