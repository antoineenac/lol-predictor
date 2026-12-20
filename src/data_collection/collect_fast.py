"""Collecte rapide de matchs LoL — découplée de l'enrichissement.

Différences avec collect_matches.py :
1. Collecte UNIQUEMENT les données brutes des matchs (1 req/match au lieu de ~21)
2. Requêtes parallèles via asyncio (5-10x plus rapide)
3. L'enrichissement (rang + mastery) est fait APRÈS via enrich_players.py
4. Cache disque persistant pour survie aux redémarrages

Optimisations (branche optims-collecte) :
- Appartenance aux ensembles en O(1) (sets) au lieu de scans de listes O(n)
- Dédup persistante des summoners déjà requêtés (processed_summoner_puuids) :
  un PUUID n'est jamais requêté deux fois, même entre deux runs
- File BFS bornée (--max-queue-size) contre l'explosion récursive
- Filtre de queue passé côté API en mono-file (évite de télécharger des
  matchs hors cible)
- Checkpoint compact, atomique et temporisé (--checkpoint-interval)

Stratégie :
- Phase 1 (ce script) : BFS à partir des seeds, collecte les matchs bruts
- Phase 2 (enrich_players.py) : enrichit tous les joueurs uniques en batch

Usage:
    python -m src.data_collection.collect_fast --seed-riot-ids "Pseudo#TAG" --max-matches 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

try:
    from .riot_client import Platform, RiotAPIError, ForbiddenError, NotFoundError
    from .riot_client_async import AsyncRiotAPIClient
except ImportError:
    from riot_client import Platform, RiotAPIError
    from riot_client_async import AsyncRiotAPIClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_FILE = DATA_RAW_DIR / "checkpoint_fast.json"

QUEUE_NAMES = {
    400: "Normal Draft",
    420: "Ranked SoloQ",
    430: "Normal Blind",
    440: "Ranked Flex",
    450: "ARAM",
}


# ---------------------------------------------------------------------------
# Checkpoint persistant
# ---------------------------------------------------------------------------


def load_checkpoint() -> dict:
    """Charge le checkpoint ou en crée un nouveau."""
    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(
                f"Checkpoint chargé: {data.get('total_matches', 0)} matchs, {len(data.get('summoner_queue', []))} en file"
            )
            return data
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Checkpoint corrompu ({e}), nouveau départ")
    return {
        "processed_match_ids": [],
        "summoner_queue": [],
        "processed_summoner_puuids": [],
        "total_matches": 0,
        "failed_match_ids": [],
    }


def save_checkpoint(state: dict) -> None:
    """Sauvegarde le checkpoint (JSON compact, écriture atomique via fichier tmp).

    Les sets en mémoire sont sérialisés en listes triées.
    """
    serializable = {
        key: (sorted(value) if isinstance(value, set) else value) for key, value in state.items()
    }
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = CHECKPOINT_FILE.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(serializable, f, separators=(",", ":"))
    tmp_file.replace(CHECKPOINT_FILE)


def save_match_raw(match_data: dict, match_id: str) -> None:
    """Sauvegarde les données brutes d'un match."""
    matches_dir = DATA_RAW_DIR / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    filepath = matches_dir / f"{match_id}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(match_data, f, indent=2)


def load_seed_file(path: Path) -> list[str]:
    """Charge des PUUIDs seeds depuis un fichier (1 par ligne, # = commentaire)."""
    puuids: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                puuids.append(line)
    return puuids


# ---------------------------------------------------------------------------
# Collecteur async
# ---------------------------------------------------------------------------


class FastCollector:
    """Collecte rapide de matchs bruts avec requêtes parallèles."""

    def __init__(
        self,
        client: AsyncRiotAPIClient,
        platform: Platform = Platform.EUW1,
        queue_ids: Optional[set[int]] = None,
        matches_per_summoner: int = 100,
        batch_size: int = 10,
        max_queue_size: int = 20000,
        checkpoint_interval: float = 30.0,
    ):
        self.client = client
        self.platform = platform
        self.queue_ids = queue_ids
        self.matches_per_summoner = matches_per_summoner
        self.batch_size = batch_size
        self.max_queue_size = max_queue_size
        self.checkpoint_interval = checkpoint_interval

        raw = load_checkpoint()
        # Sets en mémoire pour des appartenances en O(1) ; sérialisés en listes
        self.state: dict = {
            "processed_match_ids": set(raw.get("processed_match_ids", [])),
            "failed_match_ids": set(raw.get("failed_match_ids", [])),
            "summoner_queue": list(raw.get("summoner_queue", [])),
            "processed_summoner_puuids": set(raw.get("processed_summoner_puuids", [])),
            "total_matches": int(raw.get("total_matches", 0)),
        }
        # Miroir de la file pour des appartenances en O(1) (non persisté)
        self._queued: set[str] = set(self.state["summoner_queue"])

    async def collect_summoner_matches(self, puuid: str) -> tuple[list[str], list[str]]:
        """Récupère les IDs de matchs d'un summoner.

        Returns:
            (match_ids, participant_puuids_à_ajouter)
        """
        try:
            match_ids = await self.client.get_match_ids_by_puuid(
                puuid,
                platform=self.platform,
                count=self.matches_per_summoner,
            )
            return (match_ids, [])
        except Exception as e:
            logger.warning(f"Erreur IDs pour {puuid[:8]}: {e}")
            return ([], [])

    async def process_match_batch(self, match_ids: list[str]) -> tuple[int, list[str]]:
        """Traite un batch de matchs en parallèle.

        Returns:
            (nb_matchs_collectés, puuids_candidats_pour_la_file)
        """
        # Filtre les matchs déjà traités — O(1) par match grâce au set
        new_ids = [m for m in match_ids if m not in self.state["processed_match_ids"]]
        if not new_ids:
            return (0, [])

        # Fetch en parallèle
        results = await self.client.get_matches_batch(new_ids, self.platform)

        collected = 0
        candidate_puuids: list[str] = []
        seen_candidates: set[str] = set()

        for match_id, match_data in results.items():
            if match_data is None:
                self.state["failed_match_ids"].add(match_id)
                continue

            try:
                info = match_data["info"]
                queue_id = info.get("queueId", 0)

                # Filtre par queue (filet de sécurité — les IDs sont déjà
                # pré-filtrés côté API quand queue_ids est défini)
                if self.queue_ids is not None and queue_id not in self.queue_ids:
                    continue

                # Sauvegarde brute
                save_match_raw(match_data, match_id)
                self.state["processed_match_ids"].add(match_id)
                self.state["total_matches"] += 1
                collected += 1

                # Extrait les PUUIDs des participants pour exploration récursive
                for p in info.get("participants", []):
                    puuid = p.get("puuid", "")
                    if puuid and puuid not in seen_candidates:
                        seen_candidates.add(puuid)
                        candidate_puuids.append(puuid)

                duration_min = info.get("gameDuration", 0) // 60
                logger.info(
                    f"✓ {match_id} ({self.state['total_matches']}) "
                    f"- queue={queue_id} {duration_min}min"
                )

            except Exception as e:
                logger.error(f"Erreur traitement {match_id}: {e}")
                self.state["failed_match_ids"].add(match_id)

        return (collected, candidate_puuids)

    async def _fetch_match_ids(self, batch: list[str]) -> list[str]:
        """Récupère les IDs de matchs du batch.

        - File unique (ex: --queues 420) : filtre passé côté API — évite de
          télécharger des matchs hors cible qui seraient jetés après coup.
        - Aucune file ou files multiples : une requête non filtrée par
          summoner (comportement historique). L'API n'accepte qu'un seul
          paramètre `queue` ; multiplier les appels pour plusieurs files
          coûterait plus de quota que le filtrage client-side économisé.
        """
        queue_filter: Optional[int] = None
        if self.queue_ids is not None and len(self.queue_ids) == 1:
            queue_filter = next(iter(self.queue_ids))

        results = await self.client.get_match_ids_batch(
            batch,
            self.platform,
            count=self.matches_per_summoner,
            queue=queue_filter,
        )
        all_match_ids: list[str] = []
        for puuid, ids in results.items():
            if ids is None:
                # Erreur transitoire : on ne marque PAS le summoner comme
                # traité pour pouvoir le retenter au prochain run
                self.state["processed_summoner_puuids"].discard(puuid)
                continue
            all_match_ids.extend(ids)
        return list(dict.fromkeys(all_match_ids))  # dédoublonne

    async def run(self, seed_puuids: list[str], max_matches: int) -> None:
        """Lance la collecte BFS complète."""
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

        # Initialise la file : seeds + reste du checkpoint, en excluant les
        # summoners déjà requêtés lors d'un run précédent (dédup persistante)
        queue = [
            p
            for p in dict.fromkeys(seed_puuids + self.state["summoner_queue"])
            if p not in self.state["processed_summoner_puuids"]
        ]
        self._queued = set(queue)
        self.state["summoner_queue"] = queue

        remaining = max_matches - self.state["total_matches"]

        logger.info("=" * 60)
        logger.info(f"Collecte rapide — objectif: {max_matches} matchs")
        logger.info(f"Déjà collectés: {self.state['total_matches']}")
        logger.info(f"File d'attente: {len(queue)} summoners (max {self.max_queue_size})")
        logger.info(f"Batch size: {self.batch_size} summoners en parallèle")
        logger.info("=" * 60)

        processed = 0
        last_save = time.monotonic()
        while queue and remaining > 0:
            # Prend un batch de summoners
            batch = queue[: self.batch_size]
            del queue[: self.batch_size]
            for puuid in batch:
                self._queued.discard(puuid)
                # Marqué comme requêté ; retiré si la requête échoue (voir
                # _fetch_match_ids)
                self.state["processed_summoner_puuids"].add(puuid)
            self.state["summoner_queue"] = queue
            processed += len(batch)

            logger.info(
                f"\n[Batch {processed // self.batch_size}] {len(batch)} summoners, {len(queue)} en file, {remaining} matchs restants"
            )

            # Récupère les IDs de matchs pour tout le batch en parallèle
            all_match_ids = await self._fetch_match_ids(batch)

            # Traite les matchs par chunk
            for i in range(0, len(all_match_ids), self.batch_size * 3):
                chunk = all_match_ids[i : i + self.batch_size * 3]
                collected, candidate_puuids = await self.process_match_batch(chunk)
                remaining -= collected

                # Ajoute les nouveaux PUUIDs à la file (bornée + dédup O(1))
                dropped = 0
                for puuid in candidate_puuids:
                    if puuid in self._queued or puuid in self.state["processed_summoner_puuids"]:
                        continue
                    if len(queue) >= self.max_queue_size:
                        dropped += 1
                        continue
                    queue.append(puuid)
                    self._queued.add(puuid)
                if dropped:
                    logger.warning(
                        f"  File pleine ({self.max_queue_size}) : {dropped} PUUIDs non empilés"
                    )
                self.state["summoner_queue"] = queue

                # Checkpoint temporisé (plus réécriture à chaque chunk)
                if time.monotonic() - last_save >= self.checkpoint_interval:
                    save_checkpoint(self.state)
                    last_save = time.monotonic()

                if remaining <= 0:
                    break

        save_checkpoint(self.state)

        logger.info("=" * 60)
        logger.info("Collecte terminée !")
        logger.info(f"  Matchs collectés: {self.state['total_matches']}")
        logger.info(f"  Matchs échoués: {len(self.state['failed_match_ids'])}")
        logger.info(f"  Summoners requêtés: {len(self.state['processed_summoner_puuids'])}")
        logger.info(f"  Summoners restants: {len(self.state['summoner_queue'])}")
        logger.info(f"  Données dans: {DATA_RAW_DIR}")
        logger.info("=" * 60)
        logger.info("\nProchaine étape : lance l'enrichissement avec :")
        logger.info("  python -m src.data_collection.enrich_players")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


async def async_main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Collecte rapide de matchs LoL (découplée de l'enrichissement)",
    )
    parser.add_argument(
        "--seed-riot-ids", type=str, default="", help='Riot IDs "Pseudo#TAG" séparés par virgules'
    )
    parser.add_argument("--seed-puuids", type=str, default="", help="PUUIDs séparés par virgules")
    parser.add_argument(
        "--seed-file",
        type=str,
        default="",
        help="Fichier de PUUIDs seeds (1 par ligne, # = commentaire)",
    )
    parser.add_argument("--max-matches", type=int, default=500, help="Nombre max de matchs")
    parser.add_argument(
        "--matches-per-summoner", type=int, default=100, help="Matchs par summoner (max 100)"
    )
    parser.add_argument("--batch-size", type=int, default=10, help="Summoners en parallèle")
    parser.add_argument("--platform", type=str, default="EUW1", choices=[p.name for p in Platform])
    parser.add_argument(
        "--queues", type=str, default="", help="IDs de files séparés par virgules (vide = toutes)"
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=10, help="Requêtes HTTP concurrentes max"
    )
    parser.add_argument(
        "--max-queue-size",
        type=int,
        default=20000,
        help="Taille max de la file BFS (anti-explosion)",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=30.0,
        help="Secondes entre deux sauvegardes du checkpoint",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simule sans appeler l'API")

    args = parser.parse_args()

    # Parse queues
    queue_ids: Optional[set[int]] = None
    if args.queues:
        queue_ids = {int(q.strip()) for q in args.queues.split(",") if q.strip()}

    platform = Platform[args.platform]

    # Seeds
    seed_puuids = []
    if args.seed_puuids:
        seed_puuids = [p.strip() for p in args.seed_puuids.split(",") if p.strip()]
    if args.seed_file:
        seed_puuids.extend(load_seed_file(Path(args.seed_file)))

    riot_ids = []
    if args.seed_riot_ids:
        riot_ids = [r.strip() for r in args.seed_riot_ids.split(",") if r.strip()]

    if not seed_puuids and not riot_ids:
        logger.error(
            'Aucun seed fourni ! Utilise --seed-riot-ids "Pseudo#TAG", --seed-puuids ou --seed-file'
        )
        sys.exit(1)

    if args.dry_run:
        logger.info("DRY RUN — aucune requête API")
        logger.info(f"  Seeds: {len(seed_puuids)} PUUIDs + {len(riot_ids)} Riot IDs")
        logger.info(f"  Plateforme: {platform.value}")
        logger.info(f"  Files: {queue_ids or 'toutes'}")
        logger.info(f"  Objectif: {args.max_matches} matchs")
        logger.info(f"  Batch: {args.batch_size} summoners, {args.max_concurrent} req concurrentes")
        logger.info(
            f"  File max: {args.max_queue_size}, checkpoint toutes les {args.checkpoint_interval}s"
        )
        return

    async with AsyncRiotAPIClient(
        platform=platform,
        max_concurrent=args.max_concurrent,
    ) as client:
        # Résout les Riot IDs
        if riot_ids:
            logger.info(f"Résolution de {len(riot_ids)} Riot IDs...")
            for riot_id in riot_ids:
                try:
                    puuid = await client.get_puuid_by_riot_id(riot_id, platform)
                    if puuid not in seed_puuids:
                        seed_puuids.append(puuid)
                    logger.info(f"  {riot_id} -> {puuid[:12]}...")
                except RiotAPIError as e:
                    logger.error(f"  {riot_id}: {e}")

        collector = FastCollector(
            client=client,
            platform=platform,
            queue_ids=queue_ids,
            matches_per_summoner=args.matches_per_summoner,
            batch_size=args.batch_size,
            max_queue_size=args.max_queue_size,
            checkpoint_interval=args.checkpoint_interval,
        )

        try:
            await collector.run(seed_puuids, args.max_matches)
        except KeyboardInterrupt:
            logger.info("\nInterruption — sauvegarde du checkpoint...")
            save_checkpoint(collector.state)
            logger.info("Progression sauvegardée. Relance pour reprendre.")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
