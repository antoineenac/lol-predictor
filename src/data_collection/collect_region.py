"""Collecte multi-région from zero — passe ATOMIQUE match + contexte joueur.

Conçu pour exploiter l'indépendance des buckets de rate limit Riot par hôte
de routing (vérifié empiriquement par rafales concurrentes) :

- **16 hôtes plateforme** (``euw1.api...`` etc.) pour League-V4,
  Champion-Mastery-V4, Summoner-V4 — indépendants entre plateformes ;
- **4 hôtes cluster** (``europe/americas/asia/sea.api...``) pour Match-V5 et
  Account-V1 — indépendants entre clusters mais PARTAGÉS par toutes les
  plateformes du cluster (ex. europe = EUW1+EUN1+TR1+RU).

Chaque région tourne dans sa propre tâche asyncio avec son propre checkpoint
(reprise sur incident) et des seeds tirés de la ladder League-V4 (aucun joueur
connu requis, avec repli sur les tiers inférieurs). Le client HTTP et les
budgets de requêtes sont PARTAGÉS PAR HÔTE entre les régions (un client unique
aux limiters par hôte + un budget à fenêtre glissante par hôte), calibrés SOUS
les limites Riot (marge : 12 req/s et 90 req/120 s par hôte en défaut) pour
éviter les 429 en rafale.

Contrairement à la chaîne collect_fast → enrich_players, collecte et
enrichissement sont FUSIONNÉS : chaque match est sauvegardé puis immédiatement
enrichi (rangs + masteries de ses 10 joueurs, cachés dans le store SQLite) et
ses contextes sont générés dans la foulée. Pas de filtre de rang : tous les
matchs de la file cible sont retenus.

**Garantie anti-perte (pendings = vérité disque)** : un match reste dans
``pending_contexts`` du checkpoint TANT QUE ses paires (match_id, puuid) ne
sont pas réellement flushées dans un part parquet. Un kill du process ne perd
donc jamais de contextes silencieusement : au redémarrage, les pendings sont
régénérés (write_context déduplique contre le disque). Le balayage des
pendings a lieu à chaque sauvegarde de checkpoint (flush + sweep).

Usage:
    python -m src.data_collection.collect_region --platform NA1 --max-matches 2000
    python scripts/launch_multi_region_collection.py --platforms all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv

try:
    from .enrich_players import ContextWriter, build_context
    from .enrichment_store import EnrichmentStore
    from .riot_client import Platform, RiotAPIError
    from .riot_client_async import AsyncRiotAPIClient
    from .schemas import LeagueEntryDTO
except ImportError:
    from enrich_players import ContextWriter, build_context
    from enrichment_store import EnrichmentStore
    from riot_client import Platform, RiotAPIError
    from riot_client_async import AsyncRiotAPIClient
    from schemas import LeagueEntryDTO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
MATCHES_DIR = DATA_RAW_DIR / "matches"
STORE_DB_FILE = DATA_RAW_DIR / "enrichment.db"


# ---------------------------------------------------------------------------
# Budget de requêtes à fenêtre glissante (calibration débit soutenu)
# ---------------------------------------------------------------------------


class SlidingWindowBudget:
    """Budget de requêtes à fenêtre glissante pour calibrer le débit soutenu.

    Le limiter du client borne le débit instantané par hôte (avec marge) ;
    ce budget borne le débit SOUTENU par hôte (ex. 90 req / 120 s) pour rester
    sous la fenêtre longue des headers Riot (100:120) et éviter les rafales
    de 429. Il est PARTAGÉ par hôte entre les régions : les régions d'un même
    cluster partagent le budget du hôte cluster pour Match-V5.
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests et window_seconds doivent être > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self, n: int = 1) -> None:
        """Réserve n requêtes dans la fenêtre, en attendant si nécessaire."""
        if n < 1:
            return
        if n > self.max_requests:
            raise ValueError(f"n={n} dépasse le budget max={self.max_requests}")
        async with self._lock:
            while True:
                now = time.monotonic()
                self._timestamps = [t for t in self._timestamps if now - t < self.window_seconds]
                if len(self._timestamps) + n <= self.max_requests:
                    self._timestamps.extend([now] * n)
                    return
                oldest = self._timestamps[0]
                wait = self.window_seconds - (now - oldest) + 0.05
                await asyncio.sleep(max(wait, 0.01))


# ---------------------------------------------------------------------------
# Checkpoint par région
# ---------------------------------------------------------------------------


def checkpoint_path_for(platform: Platform, data_raw_dir: Path = DATA_RAW_DIR) -> Path:
    """Chemin du checkpoint d'une région."""
    return data_raw_dir / f"checkpoint_region_{platform.value}.json"


def load_region_checkpoint(path: Path) -> dict:
    """Charge le checkpoint d'une région ou en crée un nouveau."""
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Checkpoint {path.name} corrompu ({e}), nouveau départ")
    return {
        "processed_match_ids": [],
        "failed_match_ids": [],
        "summoner_queue": [],
        "processed_summoner_puuids": [],
        "pending_contexts": {},
        "total_matches": 0,
    }


def save_region_checkpoint(path: Path, state: dict) -> None:
    """Sauvegarde atomique du checkpoint (sets sérialisés en listes triées)."""
    serializable = {
        key: (sorted(value) if isinstance(value, set) else value) for key, value in state.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = path.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(serializable, f, separators=(",", ":"))
    tmp_file.replace(path)


# ---------------------------------------------------------------------------
# Collecteur régional — collecte + enrichissement fusionnés
# ---------------------------------------------------------------------------


class RegionCollector:
    """Collecte + enrichissement fusionnés pour UNE région (plateforme).

    Pour chaque chunk de matchs : fetch des détails → sauvegarde JSON →
    fetch des rangs/masteries manquants des participants (cache store) →
    génération immédiate des contextes. Tant que les contextes d'un match ne
    sont pas flushés sur disque, il reste dans ``pending_contexts`` et sera
    régénéré au run suivant (anti-perte sur kill).
    """

    def __init__(
        self,
        client: AsyncRiotAPIClient,
        platform: Platform,
        store: EnrichmentStore,
        writer: ContextWriter,
        platform_budget: SlidingWindowBudget,
        cluster_budget: SlidingWindowBudget,
        queue_ids: Optional[set[int]] = None,
        matches_per_summoner: int = 20,
        summoner_batch_size: int = 5,
        match_batch_size: int = 5,
        enrich_batch_size: int = 10,
        max_queue_size: int = 20000,
        checkpoint_interval: float = 30.0,
        matches_dir: Path = MATCHES_DIR,
        checkpoint_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        snapshot_refresh_days: float = 1.0,
        max_match_age_hours: Optional[float] = None,
    ):
        self.client = client
        self.platform = platform
        self.store = store
        self.writer = writer
        # Budgets PAR HÔTE partagés entre régions : platform_budget pour les
        # endpoints plateforme (ladder, rangs, masteries), cluster_budget pour
        # Match-V5 (IDs + détails) — partagé avec les autres plateformes du
        # même cluster régional.
        self.platform_budget = platform_budget
        self.cluster_budget = cluster_budget
        self.queue_ids = queue_ids
        self.matches_per_summoner = matches_per_summoner
        self.summoner_batch_size = summoner_batch_size
        self.match_batch_size = match_batch_size
        self.enrich_batch_size = enrich_batch_size
        self.max_queue_size = max_queue_size
        self.checkpoint_interval = checkpoint_interval
        self.matches_dir = matches_dir
        self.checkpoint_path = checkpoint_path or checkpoint_path_for(platform)
        self.progress_callback = progress_callback

        raw = load_region_checkpoint(self.checkpoint_path)
        self.state: dict = {
            "processed_match_ids": set(raw.get("processed_match_ids", [])),
            "failed_match_ids": set(raw.get("failed_match_ids", [])),
            "summoner_queue": list(raw.get("summoner_queue", [])),
            "processed_summoner_puuids": set(raw.get("processed_summoner_puuids", [])),
            "pending_contexts": {},
            "total_matches": int(raw.get("total_matches", 0)),
        }
        # Évite de re-télécharger les matchs déjà présents sur disque (toutes
        # régions confondues — les match_ids sont préfixés par plateforme).
        if self.matches_dir.exists():
            self.state["processed_match_ids"].update(
                p.stem for p in self.matches_dir.glob("*.json")
            )
        self._queued: set[str] = set(self.state["summoner_queue"])

        # Caches lazy bornés aux joueurs touchés par CETTE région
        self.ranks_map: dict[str, Optional[dict]] = {}
        self._mastery_known: set[str] = set()
        self._id_failures: dict[str, int] = {}

        # Refresh policy des snapshots rang/mastery : un joueur qui réapparaît
        # avec un snapshot plus vieux que snapshot_refresh_days (ou inconnu = 0,
        # ex. legacy) est re-fetché. Cela construit un historique temporel de
        # snapshots par joueur dans les parts parquet (une ligne par apparition,
        # chacune horodatée via fetched_at) — requis pour le join pré-match strict
        # côté feature engineering (temporal_contexts.apply_pre_match_snapshots).
        self.snapshot_refresh_ms = int(snapshot_refresh_days * 86_400_000)
        self._rank_ts_map: dict[str, int] = {}
        self._mastery_ts_map: dict[str, int] = {}
        # Mode « récent uniquement » : ne collecter que les matchs de moins de
        # N heures (filtre startTime côté API, fenêtre glissante recalculée à
        # chaque batch). None = pas de filtre temporel (comportement historique).
        self.max_match_age_hours = max_match_age_hours

        self.stats = {
            "ranks_fetched": 0,
            "masteries_fetched": 0,
            "snapshot_refreshes": 0,
            "fetch_failures": 0,
            "matches_collected": 0,
            "matches_completed": 0,
            "matches_incomplete": 0,
        }

        self._load_pending_contexts(raw)

    # ------------------------------------------------------------------
    # Pendings : vérité disque + migration des anciens checkpoints
    # ------------------------------------------------------------------

    def _read_match_players(self, match_id: str) -> Optional[list[str]]:
        """PUUIDs des participants d'un match depuis son JSON disque."""
        try:
            with open(self.matches_dir / f"{match_id}.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            return [p.get("puuid", "") for p in data["info"].get("participants", [])]
        except Exception as e:
            self.log(f"lecture impossible {match_id} : {e}")
            return None

    def _players_on_disk(self, match_id: str, players: list[str]) -> bool:
        """True si toutes les paires (match_id, puuid) sont flushées sur disque."""
        pairs = self.writer.existing_pairs
        return all((match_id, p) in pairs for p in players if p)

    def _load_pending_contexts(self, raw: dict) -> None:
        """Charge les pendings, en migrant/réparant les anciens formats.

        - Nouveau format : ``pending_contexts`` = {match_id: [puuids]}.
        - Ancien format : liste ``pending_context_match_ids`` + ``context_done_match_ids``.
          Les matchs « done » dont les paires ne sont PAS sur disque (buffer
          perdu lors d'un kill) sont réintégrés aux pendings — auto-réparation.
        """
        pending_raw = raw.get("pending_contexts")
        if isinstance(pending_raw, dict):
            self.state["pending_contexts"] = {
                mid: list(players) for mid, players in pending_raw.items()
            }
            return

        # Migration ancien format
        old_pending = list(raw.get("pending_context_match_ids", []))
        old_done = list(raw.get("context_done_match_ids", []))
        if not old_pending and not old_done:
            return
        self.log(
            f"migration checkpoint : {len(old_pending)} pendings, "
            f"{len(old_done)} done à vérifier sur disque"
        )
        repaired = 0
        for match_id in old_pending + old_done:
            players = self._read_match_players(match_id)
            if not players:
                continue
            if match_id in old_pending or not self._players_on_disk(match_id, players):
                self.state["pending_contexts"][match_id] = players
                if match_id in old_done:
                    repaired += 1
        if repaired:
            self.log(f"auto-réparation : {repaired} matchs done sans contextes disque → pendings")

    def _sweep_pending(self) -> int:
        """Retire des pendings les matchs dont les contextes sont sur disque.

        Returns:
            Nombre de matchs sortis des pendings.
        """
        pending = self.state["pending_contexts"]
        done = [mid for mid, players in pending.items() if self._players_on_disk(mid, players)]
        for mid in done:
            del pending[mid]
            self.stats["matches_completed"] += 1
        return len(done)

    def _checkpoint_save(self, force_flush: bool = False) -> None:
        """Flush si dû + balayage des pendings + sauvegarde du checkpoint."""
        self.writer.flush_if_due(force=force_flush)
        self._sweep_pending()
        save_region_checkpoint(self.checkpoint_path, self.state)

    # ------------------------------------------------------------------
    # Helpers internes
    # ------------------------------------------------------------------

    def log(self, message: str) -> None:
        logger.info(f"[{self.platform.value}] {message}")

    def _queue_filter(self) -> Optional[int]:
        """Filtre queue passé côté API (mono-file uniquement)."""
        if self.queue_ids is not None and len(self.queue_ids) == 1:
            return next(iter(self.queue_ids))
        return None

    def _has_rank(self, puuid: str) -> bool:
        if puuid in self.ranks_map:
            return True
        found, entry = self.store.get_rank(puuid)
        if found:
            self.ranks_map[puuid] = entry
        return found

    def _rank_ts(self, puuid: str) -> int:
        """Epoch ms du fetch du rang en store (0 = inconnu/legacy), avec cache."""
        if puuid not in self._rank_ts_map:
            self._rank_ts_map[puuid] = self.store.get_rank_fetched_at(puuid)
        return self._rank_ts_map[puuid]

    def _mastery_ts(self, puuid: str) -> int:
        """Epoch ms du fetch des masteries en store (0 = inconnu/legacy)."""
        if puuid not in self._mastery_ts_map:
            self._mastery_ts_map[puuid] = self.store.get_masteries_fetched_at(puuid)
        return self._mastery_ts_map[puuid]

    def _snapshot_stale(self, ts: int, now_ms: int) -> bool:
        """True si le snapshot est inconnu (0) ou plus vieux que la refresh policy."""
        return ts <= 0 or (now_ms - ts) > self.snapshot_refresh_ms

    def _has_masteries(self, puuid: str) -> bool:
        if puuid in self._mastery_known:
            return True
        if self.store.has_masteries(puuid):
            self._mastery_known.add(puuid)
            return True
        return False

    def _save_match_raw(self, match_data: dict, match_id: str) -> None:
        self.matches_dir.mkdir(parents=True, exist_ok=True)
        with open(self.matches_dir / f"{match_id}.json", "w", encoding="utf-8") as f:
            json.dump(match_data, f, indent=2)

    # ------------------------------------------------------------------
    # Seeding from zero via la ladder League-V4
    # ------------------------------------------------------------------

    async def seed_from_ladder(
        self,
        tier: str = "DIAMOND",
        division: str = "I",
        pages: int = 2,
        queue_name: str = "RANKED_SOLO_5x5",
        fallback_tiers: tuple[str, ...] = ("EMERALD", "PLATINUM", "GOLD"),
    ) -> list[str]:
        """Seeds from zero : PUUIDs de la ladder (aucun joueur connu requis).

        Si le tier demandé ne renvoie aucun joueur sur cette région (petits
        serveurs SEA par ex.), retombe sur les tiers inférieurs.
        """
        for candidate_tier in (tier, *fallback_tiers):
            puuids: list[str] = []
            for page in range(1, pages + 1):
                await self.platform_budget.acquire(1)
                try:
                    entries = await self.client.get_league_ladder_entries(
                        queue_name, candidate_tier, division, page, self.platform
                    )
                except RiotAPIError as e:
                    self.log(f"seed ladder {candidate_tier} page {page} échouée : {e}")
                    break
                if not entries:
                    break
                puuids.extend(e["puuid"] for e in entries if e.get("puuid"))
            if puuids:
                self.log(
                    f"{len(puuids)} seeds ladder ({candidate_tier} {division}, "
                    f"{pages} pages max)"
                )
                return puuids
            self.log(f"ladder {candidate_tier} vide sur {self.platform.value}, tier suivant")
        self.log("aucun seed ladder trouvé (tous tiers essayés)")
        return []

    # ------------------------------------------------------------------
    # Enrichissement + génération de contextes (cœur atomique)
    # ------------------------------------------------------------------

    async def complete_contexts(self, matches: dict[str, dict]) -> None:
        """Enrichit les joueurs des matchs puis génère leurs contextes.

        Rangs et masteries ne sont fetchés que pour les joueurs absents du
        store (cache inter-runs et inter-régions). write_context déduplique
        contre le disque : régénérer un match déjà partiellement flushé ne
        réécrit que les paires manquantes. Un match dont il manque encore des
        données (fetch en échec) reste dans les pendings.
        """
        puuids: list[str] = []
        seen: set[str] = set()
        for data in matches.values():
            for p in data["info"].get("participants", []):
                puuid = p.get("puuid", "")
                if puuid and puuid not in seen:
                    seen.add(puuid)
                    puuids.append(puuid)

        # 1. Rangs manquants OU périmés (refresh policy → historique de snapshots)
        now_ms = int(time.time() * 1000)
        had_rank = {p for p in puuids if self._has_rank(p)}
        needing_ranks = [
            p for p in puuids if p not in had_rank or self._snapshot_stale(self._rank_ts(p), now_ms)
        ]
        for j in range(0, len(needing_ranks), self.enrich_batch_size):
            sub = needing_ranks[j : j + self.enrich_batch_size]
            await self.platform_budget.acquire(len(sub))
            result = await self.client.get_league_entries_batch(sub, self.platform)
            for puuid, entries in result.items():
                if entries is None:
                    self.stats["fetch_failures"] += 1
                    continue
                soloq = next(
                    (e for e in entries if e.get("queueType") == "RANKED_SOLO_5x5"),
                    None,
                )
                self._rank_ts_map[puuid] = self.store.set_rank(puuid, soloq)
                self.ranks_map[puuid] = soloq
                self.stats["ranks_fetched"] += 1
                if puuid in had_rank:
                    self.stats["snapshot_refreshes"] += 1
        if needing_ranks:
            self.store.commit()

        # 2. Masteries manquantes OU périmées
        now_ms = int(time.time() * 1000)
        needing_masteries = [
            p
            for p in puuids
            if not self._has_masteries(p) or self._snapshot_stale(self._mastery_ts(p), now_ms)
        ]
        for j in range(0, len(needing_masteries), self.enrich_batch_size):
            sub = needing_masteries[j : j + self.enrich_batch_size]
            await self.platform_budget.acquire(len(sub))
            result = await self.client.get_champion_masteries_batch(sub, self.platform)
            for puuid, masteries in result.items():
                if masteries is None:
                    self.stats["fetch_failures"] += 1
                    continue
                self._mastery_ts_map[puuid] = self.store.set_masteries(puuid, masteries)
                self._mastery_known.add(puuid)
                self.stats["masteries_fetched"] += 1
        if needing_masteries:
            self.store.commit()

        # 3. Génération des contextes pour les matchs complets
        for match_id, data in matches.items():
            info = data["info"]
            participants = info.get("participants", [])
            players = [p.get("puuid", "") for p in participants]
            if not all(self._has_rank(p) for p in players) or not all(
                self._has_masteries(p) for p in players
            ):
                self.stats["matches_incomplete"] += 1
                continue  # reste en pending, retenté au run suivant
            masteries_map = {p: (self.store.get_masteries(p)[1] or {}) for p in players if p}
            for participant in participants:
                puuid = participant.get("puuid", "")
                rank_data = self.ranks_map.get(puuid)
                rank = LeagueEntryDTO(**rank_data) if rank_data else None
                mastery_data = masteries_map.get(puuid, {}).get(
                    str(participant.get("championId", 0))
                )
                # Horodatage du snapshot de CETTE ligne = max(fetch rang, fetch
                # masteries) — les deux valeurs sont « aussi récentes que » ce ts.
                fetched_at = max(self._rank_ts(puuid), self._mastery_ts(puuid))
                self.writer.write_context(
                    build_context(participant, info, match_id, rank, mastery_data, fetched_at)
                )

    async def retry_pending_contexts(self) -> None:
        """Régénère les contextes des matchs pendings (JSON déjà sauvegardé)."""
        pending = list(self.state["pending_contexts"].keys())
        if not pending:
            return
        self.log(f"{len(pending)} matchs pendings — régénération des contextes")
        for i in range(0, len(pending), self.match_batch_size):
            chunk = pending[i : i + self.match_batch_size]
            matches: dict[str, dict] = {}
            for match_id in chunk:
                try:
                    with open(self.matches_dir / f"{match_id}.json", "r", encoding="utf-8") as f:
                        matches[match_id] = json.load(f)
                except Exception as e:
                    self.log(f"lecture impossible {match_id} : {e}")
            if matches:
                await self.complete_contexts(matches)
        self._checkpoint_save(force_flush=True)

    # ------------------------------------------------------------------
    # Chunk de matchs : fetch → save → enrich → contextes → BFS
    # ------------------------------------------------------------------

    async def process_match_chunk(self, chunk_ids: list[str]) -> int:
        """Traite un chunk de matchs de bout en bout (passe atomique).

        Returns:
            Nombre de matchs collectés (JSON sauvegardé).
        """
        await self.cluster_budget.acquire(len(chunk_ids))
        results = await self.client.get_matches_batch(chunk_ids, self.platform)

        matches: dict[str, dict] = {}
        candidate_puuids: list[str] = []
        seen_candidates: set[str] = set()
        collected = 0

        for match_id, data in results.items():
            if data is None:
                self.state["failed_match_ids"].add(match_id)
                continue
            try:
                info = data["info"]
                if self.queue_ids is not None and info.get("queueId", 0) not in self.queue_ids:
                    # Hors cible : marqué traité pour ne pas le re-tenter
                    self.state["processed_match_ids"].add(match_id)
                    continue
                self._save_match_raw(data, match_id)
                self.state["processed_match_ids"].add(match_id)
                self.state["total_matches"] += 1
                players = [p.get("puuid", "") for p in info.get("participants", [])]
                self.state["pending_contexts"][match_id] = players
                matches[match_id] = data
                collected += 1
                self.stats["matches_collected"] += 1
                for puuid in players:
                    if puuid and puuid not in seen_candidates:
                        seen_candidates.add(puuid)
                        candidate_puuids.append(puuid)
            except Exception as e:
                self.log(f"erreur traitement {match_id} : {e}")
                self.state["failed_match_ids"].add(match_id)

        if matches:
            await self.complete_contexts(matches)

        # Empile les nouveaux participants pour l'exploration BFS (bornée)
        queue = self.state["summoner_queue"]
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
            self.log(f"file pleine ({self.max_queue_size}) : {dropped} PUUIDs non empilés")

        if collected and self.progress_callback:
            self.progress_callback(self.platform.value, self.state["total_matches"])
        return collected

    # ------------------------------------------------------------------
    # Boucle BFS principale
    # ------------------------------------------------------------------

    async def run(self, seed_puuids: list[str], max_matches: int) -> dict:
        """Lance la collecte BFS fusionnée (collecte + enrichissement)."""
        queue = [
            p
            for p in dict.fromkeys(seed_puuids + self.state["summoner_queue"])
            if p not in self.state["processed_summoner_puuids"]
        ]
        self._queued = set(queue)
        self.state["summoner_queue"] = queue

        self.log(
            f"démarrage : {self.state['total_matches']} matchs déjà collectés, "
            f"{len(queue)} summoners en file, objectif {max_matches}, "
            f"{len(self.state['pending_contexts'])} contextes pendings"
        )

        # Régénère d'abord les contextes pendings d'un run précédent
        await self.retry_pending_contexts()

        remaining = max_matches - self.state["total_matches"]
        last_save = time.monotonic()
        while queue and remaining > 0:
            batch = queue[: self.summoner_batch_size]
            del queue[: self.summoner_batch_size]
            for puuid in batch:
                self._queued.discard(puuid)
                self.state["processed_summoner_puuids"].add(puuid)
            self.state["summoner_queue"] = queue

            # 1. IDs de matchs du batch (filtre queue côté API si mono-file,
            #    filtre temporel glissant si max_match_age_hours est défini)
            await self.cluster_budget.acquire(len(batch))
            start_time = None
            if self.max_match_age_hours is not None:
                # Fenêtre glissante : recalculée à chaque batch pour ne collecter
                # que les matchs des dernières N heures.
                start_time = int(time.time()) - int(self.max_match_age_hours * 3600)
            ids_result = await self.client.get_match_ids_batch(
                batch,
                self.platform,
                count=self.matches_per_summoner,
                queue=self._queue_filter(),
                start_time=start_time,
            )
            new_ids: list[str] = []
            seen_ids: set[str] = set()
            for puuid, ids in ids_result.items():
                if ids is None:
                    # Erreur transitoire : remis en file (3 essais max par run,
                    # puis re-découvert plus tard via les participants BFS)
                    self.state["processed_summoner_puuids"].discard(puuid)
                    self._id_failures[puuid] = self._id_failures.get(puuid, 0) + 1
                    if self._id_failures[puuid] < 3 and len(queue) < self.max_queue_size:
                        queue.append(puuid)
                        self._queued.add(puuid)
                    continue
                for mid in ids:
                    if (
                        mid in seen_ids
                        or mid in self.state["processed_match_ids"]
                        or mid in self.state["failed_match_ids"]
                    ):
                        continue
                    seen_ids.add(mid)
                    new_ids.append(mid)

            # 2. Chunks de matchs : passe atomique complète
            for i in range(0, len(new_ids), self.match_batch_size):
                chunk_ids = new_ids[i : i + self.match_batch_size]
                collected = await self.process_match_chunk(chunk_ids)
                remaining -= collected
                if time.monotonic() - last_save >= self.checkpoint_interval:
                    self._checkpoint_save()
                    last_save = time.monotonic()
                if remaining <= 0:
                    break

            self.log(
                f"batch : +{len(new_ids)} ids candidats, total={self.state['total_matches']}, "
                f"file={len(queue)}, pendings={len(self.state['pending_contexts'])}, "
                f"req: {self.stats['ranks_fetched']} rangs / "
                f"{self.stats['masteries_fetched']} masteries"
            )

        self._checkpoint_save(force_flush=True)
        summary = {
            "platform": self.platform.value,
            "total_matches": self.state["total_matches"],
            "matches_completed": self.stats["matches_completed"],
            "matches_incomplete": self.stats["matches_incomplete"],
            "pending_contexts": len(self.state["pending_contexts"]),
            "summoners_processed": len(self.state["processed_summoner_puuids"]),
            "queue_remaining": len(self.state["summoner_queue"]),
            "ranks_fetched": self.stats["ranks_fetched"],
            "masteries_fetched": self.stats["masteries_fetched"],
            "snapshot_refreshes": self.stats["snapshot_refreshes"],
            "fetch_failures": self.stats["fetch_failures"],
        }
        self.log(f"terminé : {summary}")
        return summary


# ---------------------------------------------------------------------------
# Point d'entrée (mono-région, pour debug ou usage standalone)
# ---------------------------------------------------------------------------


async def async_main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Collecte régional from zero (passe atomique)")
    parser.add_argument("--platform", type=str, default="EUW1", choices=[p.name for p in Platform])
    parser.add_argument("--max-matches", type=int, default=2000)
    parser.add_argument("--queue", type=int, default=420)
    parser.add_argument("--seed-tier", type=str, default="DIAMOND")
    parser.add_argument("--seed-division", type=str, default="I")
    parser.add_argument("--seed-pages", type=int, default=2)
    parser.add_argument("--req-per-window", type=int, default=96)
    parser.add_argument("--window-seconds", type=float, default=120.0)
    parser.add_argument("--matches-per-summoner", type=int, default=20)
    parser.add_argument(
        "--snapshot-refresh-days",
        type=float,
        default=1.0,
        help=(
            "Ré-fetch rang/masteries d'un joueur réapparaissant avec un snapshot "
            "plus vieux que ce délai (0 = jamais de refresh, défaut 1.0 jour). "
            "Construit l'historique de snapshots requis pour le join pré-match."
        ),
    )
    parser.add_argument(
        "--max-match-age-hours",
        type=float,
        default=None,
        help=(
            "Ne collecter que les matchs de moins de N heures (filtre startTime "
            "côté API, fenêtre glissante). Ex: 24 = matchs des dernières 24 h. "
            "Défaut: None = pas de filtre (backfill historique inclus)."
        ),
    )
    args = parser.parse_args()

    platform = Platform[args.platform]
    platform_budget = SlidingWindowBudget(args.req_per_window, args.window_seconds)
    cluster_budget = SlidingWindowBudget(args.req_per_window, args.window_seconds)
    async with AsyncRiotAPIClient(platform=platform, max_concurrent=10) as client:
        with EnrichmentStore(STORE_DB_FILE) as store:
            writer = ContextWriter("parquet", flush_interval=30.0)
            try:
                collector = RegionCollector(
                    client,
                    platform,
                    store,
                    writer,
                    platform_budget,
                    cluster_budget,
                    queue_ids={args.queue},
                    matches_per_summoner=args.matches_per_summoner,
                    snapshot_refresh_days=args.snapshot_refresh_days,
                    max_match_age_hours=args.max_match_age_hours,
                )
                seeds = await collector.seed_from_ladder(
                    args.seed_tier, args.seed_division, args.seed_pages
                )
                await collector.run(seeds, args.max_matches)
            finally:
                writer.close()


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
