"""Script principal de collecte de matchs LoL via l'API Riot.

Stratégie de collecte :
1. Part de "summoners seed" (joueurs connus, ex: hauts elos)
2. Pour chaque summoner, récupère ses matchs ranked soloQ récents
3. Pour chaque match, extrait les 10 participants
4. Enrichit avec rang + mastery de chaque participant
5. Stocke tout en JSON brut + checkpoint pour reprise sur incident

Usage:
    python -m src.data_collection.collect_matches --seed-puuids puuid1,puuid2 --max-matches 100

Ou avec un fichier de seeds :
    python -m src.data_collection.collect_matches --seed-file seeds.txt --max-matches 500
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from dotenv import load_dotenv

if TYPE_CHECKING:
    from src.utils.job_registry import JobHandle

# Support du run en script direct ou en module
try:
    from .riot_client import (
        ForbiddenError,
        NotFoundError,
        Platform,
        RiotAPIClient,
        RiotAPIError,
    )
    from .schemas import (
        ChampionMasteryDTO,
        LeagueEntryDTO,
        MatchDTO,
        MatchCollectionCheckpoint,
        PlayerMatchContext,
        SummonerDTO,
    )
except ImportError:
    from riot_client import (
        ForbiddenError,
        NotFoundError,
        Platform,
        RiotAPIClient,
        RiotAPIError,
    )
    from schemas import (
        ChampionMasteryDTO,
        LeagueEntryDTO,
        MatchDTO,
        MatchCollectionCheckpoint,
        PlayerMatchContext,
        SummonerDTO,
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Chemins
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_FILE = DATA_RAW_DIR / "checkpoint.json"
SEEDS_FILE = PROJECT_ROOT / "configs" / "seed_summoners.txt"

# Constantes
RANKED_SOLOQ_QUEUE_ID = 420
DEFAULT_MAX_MATCHES = 100
DEFAULT_MATCHES_PER_SUMMONER = 20
CHECKPOINT_INTERVAL = 10  # Sauvegarde le checkpoint tous les N matchs

# Mapping queueId -> nom lisible
QUEUE_NAMES = {
    400: "Normal Draft",
    420: "Ranked SoloQ",
    430: "Normal Blind",
    440: "Ranked Flex",
    450: "ARAM",
}


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Crée les dossiers nécessaires s'ils n'existent pas."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matches_dir = DATA_RAW_DIR / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    players_dir = DATA_RAW_DIR / "players"
    players_dir.mkdir(parents=True, exist_ok=True)


def load_checkpoint() -> MatchCollectionCheckpoint:
    """Charge le checkpoint de progression ou en crée un nouveau."""
    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(f"Checkpoint chargé: {data.get('total_matches_collected', 0)} matchs collectés")
            return MatchCollectionCheckpoint(**data)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Checkpoint corrompu ({e}), nouveau départ")
    return MatchCollectionCheckpoint()


def save_checkpoint(checkpoint: MatchCollectionCheckpoint) -> None:
    """Sauvegarde le checkpoint de progression."""
    checkpoint.last_updated_timestamp = time.time()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint.model_dump(), f, indent=2)


def save_match_raw(match_data: dict, match_id: str) -> None:
    """Sauvegarde les données brutes d'un match en JSON."""
    matches_dir = DATA_RAW_DIR / "matches"
    filepath = matches_dir / f"{match_id}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(match_data, f, indent=2)


def save_player_context(context: PlayerMatchContext) -> None:
    """Sauvegarde le contexte enrichi d'un joueur pour un match."""
    players_dir = DATA_RAW_DIR / "players"
    filepath = players_dir / f"{context.match_id}_{context.puuid}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(context.model_dump(), f, indent=2)


def load_seed_summoners(seed_file: Optional[Path] = None, seed_puuids: Optional[list[str]] = None) -> list[str]:
    """Charge les PUUIDs de départ depuis un fichier ou une liste."""
    puuids: list[str] = []

    if seed_puuids:
        puuids.extend(seed_puuids)

    if seed_file and seed_file.exists():
        with open(seed_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    puuids.append(line)
        logger.info(f"Chargé {len(puuids)} seeds depuis {seed_file}")

    return list(dict.fromkeys(puuids))  # Dédoublonne en préservant l'ordre


# ---------------------------------------------------------------------------
# Collecte
# ---------------------------------------------------------------------------

class MatchCollector:
    """Orchestre la collecte de matchs et l'enrichissement des données."""

    def __init__(
        self,
        client: RiotAPIClient,
        platform: Platform = Platform.EUW1,
        matches_per_summoner: int = DEFAULT_MATCHES_PER_SUMMONER,
        queue_ids: Optional[set[int]] = None,
    ):
        self.client = client
        self.platform = platform
        self.matches_per_summoner = matches_per_summoner
        self.queue_ids = queue_ids  # None = toutes les files
        self.checkpoint = load_checkpoint()

        # Cache local pour éviter les appels redondants
        self._summoner_cache: dict[str, SummonerDTO] = {}
        self._rank_cache: dict[str, Optional[LeagueEntryDTO]] = {}
        self._mastery_cache: dict[str, dict[int, ChampionMasteryDTO]] = {}

    def get_summoner(self, puuid: str) -> Optional[SummonerDTO]:
        """Récupère les infos d'un summoner (avec cache)."""
        if puuid in self._summoner_cache:
            return self._summoner_cache[puuid]
        try:
            data = self.client.get_summoner_by_puuid(puuid, self.platform)
            summoner = SummonerDTO(**data)
            self._summoner_cache[puuid] = summoner
            return summoner
        except NotFoundError:
            logger.warning(f"Summoner introuvable: {puuid}")
            return None
        except RiotAPIError as e:
            logger.error(f"Erreur API pour summoner {puuid}: {e}")
            return None

    def get_soloq_rank(self, puuid: str) -> Optional[LeagueEntryDTO]:
        """Récupère le rang soloQ d'un joueur (avec cache)."""
        if puuid in self._rank_cache:
            return self._rank_cache[puuid]
        try:
            entries = self.client.get_league_entries(puuid, self.platform)
            soloq_entry = next(
                (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                None,
            )
            rank = LeagueEntryDTO(**soloq_entry) if soloq_entry else None
            self._rank_cache[puuid] = rank
            return rank
        except RiotAPIError as e:
            logger.error(f"Erreur API pour rang {puuid}: {e}")
            self._rank_cache[puuid] = None
            return None

    def get_champion_mastery(self, puuid: str, champion_id: int) -> Optional[ChampionMasteryDTO]:
        """Récupère la mastery d'un joueur sur un champion (avec cache)."""
        if puuid not in self._mastery_cache:
            self._mastery_cache[puuid] = {}

        if champion_id in self._mastery_cache[puuid]:
            return self._mastery_cache[puuid][champion_id]

        try:
            data = self.client.get_champion_mastery_by_champion(puuid, champion_id, self.platform)
            mastery = ChampionMasteryDTO(**data)
            self._mastery_cache[puuid][champion_id] = mastery
            return mastery
        except NotFoundError:
            # Le joueur n'a jamais joué ce champion
            self._mastery_cache[puuid][champion_id] = None  # type: ignore
            return None
        except RiotAPIError as e:
            logger.error(f"Erreur API pour mastery {puuid}/{champion_id}: {e}")
            return None

    def enrich_participant(
        self, participant: dict, match_info: dict, match_id: str
    ) -> Optional[PlayerMatchContext]:
        """Enrichit les données d'un participant avec rang + mastery."""
        puuid = participant.get("puuid", "")
        champion_id = participant.get("championId", 0)

        # Rang soloQ
        rank = self.get_soloq_rank(puuid)

        # Mastery sur le champion joué
        mastery = self.get_champion_mastery(puuid, champion_id)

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
            champion_mastery_level=mastery.championLevel if mastery else None,
            champion_mastery_points=mastery.championPoints if mastery else None,
            kills=participant.get("kills", 0),
            deaths=participant.get("deaths", 0),
            assists=participant.get("assists", 0),
            cs=participant.get("totalMinionsKilled", 0) + participant.get("neutralMinionsKilled", 0),
            gold_earned=participant.get("goldEarned", 0),
            damage_to_champions=participant.get("totalDamageDealtToChampions", 0),
            vision_score=participant.get("visionScore", 0),
            game_duration_seconds=match_info.get("gameDuration", 0),
            patch_version=".".join(match_info.get("gameVersion", "").split(".")[:2]),
            queue_id=match_info.get("queueId", 0),
            game_creation_timestamp=match_info.get("gameCreation", 0),
        )

    def process_match(self, match_id: str) -> Optional[list[str]]:
        """Traite un match complet : sauvegarde brute + enrichissement joueurs.

        Returns:
            La liste des PUUIDs des participants si le match a été traité
            avec succès, None sinon (ignoré ou erreur).
        """
        if match_id in self.checkpoint.processed_match_ids:
            logger.debug(f"Match {match_id} déjà traité, skip")
            return None

        try:
            # 1. Récupère les données brutes du match
            match_data = self.client.get_match(match_id, self.platform)
            match = MatchDTO(**match_data)

            # Vérifie que c'est bien un match d'une file visée
            if self.queue_ids is not None and match.info.queueId not in self.queue_ids:
                logger.debug(f"Match {match_id} ignoré (queue {match.info.queueId} not in {self.queue_ids})")
                return None

            # 2. Sauvegarde brute
            save_match_raw(match_data, match_id)

            # 3. Enrichit chaque participant
            for participant in match_data["info"]["participants"]:
                context = self.enrich_participant(participant, match_data["info"], match_id)
                if context:
                    save_player_context(context)

            # 4. Met à jour le checkpoint
            self.checkpoint.processed_match_ids.append(match_id)
            self.checkpoint.total_matches_collected += 1

            logger.info(
                f"✓ Match {match_id} collecté "
                f"({self.checkpoint.total_matches_collected} total) "
                f"- {match.info.gameMode} {match.info.duration_minutes:.0f}min"
            )
            return [p.get("puuid", "") for p in match_data["info"]["participants"]]

        except NotFoundError:
            logger.warning(f"Match {match_id} introuvable (peut-être supprimé)")
            self.checkpoint.failed_match_ids.append(match_id)
            return None
        except RiotAPIError as e:
            logger.error(f"Erreur API sur match {match_id}: {e}")
            self.checkpoint.failed_match_ids.append(match_id)
            return None
        except Exception as e:
            logger.error(f"Erreur inattendue sur match {match_id}: {type(e).__name__}: {e}")
            self.checkpoint.failed_match_ids.append(match_id)
            return None

    def collect_from_summoner(self, puuid: str, max_new_matches: int) -> int:
        """Collecte les matchs récents d'un summoner.

        Returns:
            Nombre de nouveaux matchs collectés.
        """
        summoner = self.get_summoner(puuid)
        if not summoner:
            return 0

        display_name = summoner.name or puuid[:12]
        logger.info(f"Collecte pour {display_name} (niveau {summoner.summonerLevel})")

        try:
            match_ids = self.client.get_match_ids_by_puuid(
                puuid,
                platform=self.platform,
                count=self.matches_per_summoner,
                # Pas de filtre queue côté API : on filtre client-side dans process_match
                # pour supporter plusieurs files simultanément.
            )
        except RiotAPIError as e:
            logger.error(f"Impossible de récupérer les matchs de {display_name}: {e}")
            return 0

        new_matches = 0
        for match_id in match_ids:
            if max_new_matches <= 0:
                break
            if match_id in self.checkpoint.processed_match_ids:
                continue

            participant_puuids = self.process_match(match_id)
            if participant_puuids is not None:
                new_matches += 1
                max_new_matches -= 1

                # Explore les participants pour la collecte récursive
                # (réutilise les données déjà fetchées, pas de double appel API)
                for p_puuid in participant_puuids:
                    if p_puuid and p_puuid not in self.checkpoint.summoner_queue:
                        self.checkpoint.summoner_queue.append(p_puuid)

                # Checkpoint périodique
                if self.checkpoint.total_matches_collected % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(self.checkpoint)

        return new_matches

    def run(
        self,
        seed_puuids: list[str],
        max_matches: int,
        job: Optional[JobHandle] = None,
    ) -> None:
        """Lance la collecte complète.

        Args:
            seed_puuids: PUUIDs de départ.
            max_matches: Nombre max de matchs à collecter.
            job: Handle de job optionnel pour déclarer la progression
                dans le registre du dashboard (src.utils.job_registry).
        """
        ensure_dirs()

        if job is not None:
            job.set_message("Initialisation de la collecte…")

        # Initialise la file avec les seeds + ce qui reste du checkpoint
        queue = list(seed_puuids)
        queue.extend([p for p in self.checkpoint.summoner_queue if p not in queue])
        self.checkpoint.summoner_queue = queue

        logger.info("=" * 60)
        logger.info(f"Démarrage collecte — objectif: {max_matches} matchs")
        logger.info(f"Déjà collectés: {self.checkpoint.total_matches_collected}")
        logger.info(f"File d'attente: {len(queue)} summoners")
        logger.info("=" * 60)

        remaining = max_matches - self.checkpoint.total_matches_collected
        processed_summoners = 0

        while queue and remaining > 0:
            puuid = queue.pop(0)
            self.checkpoint.summoner_queue = queue  # Met à jour la file restante
            processed_summoners += 1

            logger.info(f"\n[{processed_summoners}] Traitement de {puuid[:8]}... ({len(queue)} en file)")

            try:
                new_matches = self.collect_from_summoner(puuid, remaining)
                remaining -= new_matches
            except ForbiddenError:
                logger.error("Clé API invalide ou expirée ! Arrêt de la collecte.")
                save_checkpoint(self.checkpoint)
                sys.exit(1)
            except Exception as e:
                logger.error(f"Erreur sur le summoner {puuid}: {e}")

            # Sauvegarde après chaque summoner
            save_checkpoint(self.checkpoint)

            if job is not None:
                done = max_matches - remaining
                job.set_progress(
                    done / max(1, max_matches),
                    f"{self.checkpoint.total_matches_collected} matchs collectés · "
                    f"{len(queue)} summoners en file",
                )

        # Sauvegarde finale
        save_checkpoint(self.checkpoint)

        logger.info("=" * 60)
        logger.info("Collecte terminée !")
        logger.info(f"  Matchs collectés: {self.checkpoint.total_matches_collected}")
        logger.info(f"  Matchs échoués: {len(self.checkpoint.failed_match_ids)}")
        logger.info(f"  Summoners restants en file: {len(self.checkpoint.summoner_queue)}")
        logger.info(f"  Données dans: {DATA_RAW_DIR}")
        logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main() -> None:
    """Point d'entrée du script."""
    load_dotenv()  # Charge RIOT_API_KEY depuis .env

    parser = argparse.ArgumentParser(
        description="Collecte de matchs LoL via l'API Riot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--seed-puuids",
        type=str,
        default="",
        help="PUUIDs de départ séparés par des virgules",
    )
    parser.add_argument(
        "--seed-riot-ids",
        type=str,
        default="",
        help='Riot IDs de départ ("Pseudo#TAG") séparés par des virgules — résolus en PUUIDs via Account-V1',
    )
    parser.add_argument(
        "--seed-file",
        type=str,
        default=str(SEEDS_FILE),
        help=f"Fichier contenant les PUUIDs seeds (défaut: {SEEDS_FILE})",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=DEFAULT_MAX_MATCHES,
        help=f"Nombre max de matchs à collecter (défaut: {DEFAULT_MAX_MATCHES})",
    )
    parser.add_argument(
        "--matches-per-summoner",
        type=int,
        default=DEFAULT_MATCHES_PER_SUMMONER,
        help=f"Matchs à récupérer par summoner (défaut: {DEFAULT_MATCHES_PER_SUMMONER})",
    )
    parser.add_argument(
        "--platform",
        type=str,
        default="EUW1",
        choices=[p.name for p in Platform],
        help="Plateforme Riot (défaut: EUW1)",
    )
    parser.add_argument(
        "--queues",
        type=str,
        default="",
        help="IDs de files séparés par des virgules (ex: 400,420,430,440). Vide = toutes les files. "
             "400=Normal Draft, 420=Ranked SoloQ, 430=Normal Blind, 440=Ranked Flex, 450=ARAM",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simule la collecte sans appeler l'API (pour tester)",
    )
    parser.add_argument(
        "--launched-by",
        type=str,
        default=None,
        help="Qui lance la collecte (ex: agent:<session>, cron) — affiché dans le dashboard",
    )

    args = parser.parse_args()

    # Charge les seeds
    seed_puuids = []
    if args.seed_puuids:
        seed_puuids = [p.strip() for p in args.seed_puuids.split(",") if p.strip()]

    seed_file = Path(args.seed_file) if args.seed_file else None
    seed_puuids = load_seed_summoners(seed_file, seed_puuids)

    platform = Platform[args.platform]

    # Résout les Riot IDs en PUUIDs (nécessite le client, donc après sa création)
    riot_ids = []
    if args.seed_riot_ids:
        riot_ids = [r.strip() for r in args.seed_riot_ids.split(",") if r.strip()]

    if not seed_puuids and not riot_ids:
        logger.error(
            "Aucun summoner seed fourni !\n"
            "Utilise --seed-riot-ids \"Pseudo#TAG\" (recommandé), --seed-puuids <puuid1,puuid2> "
            "ou crée configs/seed_summoners.txt"
        )
        sys.exit(1)

    # Parse les queues
    queue_ids: Optional[set[int]] = None
    if args.queues:
        queue_ids = {int(q.strip()) for q in args.queues.split(",") if q.strip()}

    if args.dry_run:
        logger.info("Mode DRY RUN — aucune requête API ne sera effectuée")
        logger.info(f"  Seeds: {len(seed_puuids)} PUUIDs + {len(riot_ids)} Riot IDs")
        logger.info(f"  Plateforme: {platform.value}")
        if queue_ids:
            names = [QUEUE_NAMES.get(q, str(q)) for q in sorted(queue_ids)]
            logger.info(f"  Files: {names}")
        else:
            logger.info("  Files: toutes")
        logger.info(f"  Objectif: {args.max_matches} matchs")
        return

    # Crée le client et lance la collecte
    try:
        client = RiotAPIClient(platform=platform)
    except ValueError as e:
        logger.error(str(e))
        logger.error("Crée un fichier .env avec RIOT_API_KEY=ta-cle (voir .env.example)")
        sys.exit(1)

    # Résout les Riot IDs en PUUIDs
    if riot_ids:
        logger.info(f"Résolution de {len(riot_ids)} Riot IDs en PUUIDs...")
        for riot_id in riot_ids:
            try:
                puuid = client.get_puuid_by_riot_id(riot_id, platform)
                if puuid not in seed_puuids:
                    seed_puuids.append(puuid)
                logger.info(f"  {riot_id} -> {puuid[:12]}...")
            except RiotAPIError as e:
                logger.error(f"  {riot_id}: impossible à résoudre ({e})")

    collector = MatchCollector(
        client=client,
        platform=platform,
        matches_per_summoner=args.matches_per_summoner,
        queue_ids=queue_ids,
    )

    try:
        from src.utils.job_registry import track_job
    except ImportError:
        track_job = None  # Exécution directe hors package : pas de tracking

    objective = (
        f"Collecter jusqu'à {args.max_matches} matchs "
        f"(plateforme {platform.value}, files: {args.queues or 'toutes'})"
    )

    try:
        if track_job is not None:
            with track_job(
                script="data_collection.collect_matches",
                objective=objective,
                launched_by=args.launched_by,
            ) as job:
                collector.run(seed_puuids, args.max_matches, job=job)
        else:
            collector.run(seed_puuids, args.max_matches)
    except KeyboardInterrupt:
        logger.info("\nInterruption utilisateur — sauvegarde du checkpoint...")
        save_checkpoint(collector.checkpoint)
        logger.info("Progression sauvegardée. Relance le script pour reprendre.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
