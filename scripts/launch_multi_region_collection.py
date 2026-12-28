"""Lance la collecte multi-région from zero (toutes les plateformes en parallèle).

Exploite l'indépendance des buckets de rate limit Riot PAR HÔTE de routing
(vérifié empiriquement par rafales concurrentes) : 16 hôtes plateforme
(League-V4, Mastery-V4) indépendants + 4 hôtes cluster (Match-V5) indépendants
entre eux mais partagés par les plateformes du cluster. D'où l'architecture :

- UN client HTTP unique partagé : ses limiters instantanés sont par hôte
  (clé = host de l'URL), donc corrects pour toutes les régions à la fois ;
- des budgets à fenêtre glissante PAR HÔTE partagés : un par plateforme
  (rangs/masteries/ladder) et un par cluster (IDs + détails de matchs),
  calibrés sous la limite app 100 req/2 min pour éviter le churn de 429 ;
- une tâche asyncio par plateforme avec son checkpoint dédié
  (checkpoint_region_*.json) ; store SQLite et ContextWriter partagés
  (méthodes synchrones → atomiques sous asyncio).

Chaque match est traité en passe ATOMIQUE : JSON brut sauvegardé + rangs +
masteries des 10 joueurs + contextes parquet générés immédiatement. Pas de
filtre de rang. Seeds from zero via la ladder League-V4 (aucun joueur connu
requis).

Conformément à AGENTS.md, le job est déclaré au registre via ``track_job``
(heartbeat automatique 10 s).

Usage:
    python scripts/launch_multi_region_collection.py --platforms all
    python scripts/launch_multi_region_collection.py --platforms EUW1,NA1,KR
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.data_collection.collect_region import (  # noqa: E402
    STORE_DB_FILE,
    RegionCollector,
    SlidingWindowBudget,
)
from src.data_collection.enrich_players import ContextWriter  # noqa: E402
from src.data_collection.enrichment_store import EnrichmentStore  # noqa: E402
from src.data_collection.riot_client import PLATFORM_TO_CLUSTER, Platform  # noqa: E402
from src.data_collection.riot_client_async import AsyncRiotAPIClient  # noqa: E402
from src.utils.job_registry import track_job  # noqa: E402

ALL_PLATFORM_NAMES = [p.name for p in Platform]


class ProgressAggregator:
    """Agrège les totaux par région pour le job registry (thread-safe).

    Les émissions vers le registre sont throttlées (PROGRESS_EMIT_INTERVAL)
    : 14 régions qui appellent set_progress à chaque chunk saturaient les
    écritures fichier et augmentaient le risque de collision de rename.
    """

    PROGRESS_EMIT_INTERVAL = 15.0

    def __init__(self, target_per_region: int, nb_regions: int):
        self.target_per_region = target_per_region
        self.nb_regions = nb_regions
        self.totals: dict[str, int] = {}
        self._lock = threading.Lock()
        self._last_emit = 0.0

    def update(self, platform_value: str, total: int) -> tuple[float, int, bool]:
        with self._lock:
            self.totals[platform_value] = total
            overall = sum(self.totals.values())
            target = self.target_per_region * self.nb_regions
            progress = min(1.0, overall / target) if target > 0 else 0.0
            now = time.monotonic()
            emit = (now - self._last_emit) >= self.PROGRESS_EMIT_INTERVAL
            if emit:
                self._last_emit = now
            return progress, overall, emit

    def snapshot(self) -> tuple[float, int]:
        with self._lock:
            overall = sum(self.totals.values())
            target = self.target_per_region * self.nb_regions
            progress = min(1.0, overall / target) if target > 0 else 0.0
            return progress, overall


def resolve_platform_host(platform: Platform) -> bool:
    """Pre-flight DNS : le host de la plateforme est-il résolvable ?

    PH2 et TH2 n'ont pas de host DNS (constaté empiriquement) — les écarter
    évite des minutes de retries de connexion inutiles.
    """
    host = f"{platform.value}.api.riotgames.com"
    try:
        socket.getaddrinfo(host, 443)
        return True
    except socket.gaierror:
        return False


async def run_region(
    platform: Platform,
    client: AsyncRiotAPIClient,
    platform_budget: SlidingWindowBudget,
    cluster_budget: SlidingWindowBudget,
    args: argparse.Namespace,
    store: EnrichmentStore,
    writer: ContextWriter,
    aggregator: ProgressAggregator,
    job,
) -> dict:
    """Une région : collecteur dédié, client et budgets PAR HÔTE partagés."""

    def on_progress(platform_value: str, total: int) -> None:
        progress, overall, emit = aggregator.update(platform_value, total)
        if not emit:
            return
        job.set_progress(
            progress * 0.99,
            f"Multi-région : {overall} matchs complets "
            f"(objectif {aggregator.target_per_region * aggregator.nb_regions})",
        )

    collector = RegionCollector(
        client,
        platform,
        store,
        writer,
        platform_budget,
        cluster_budget,
        queue_ids={args.queue},
        matches_per_summoner=args.matches_per_summoner,
        summoner_batch_size=args.summoner_batch_size,
        match_batch_size=args.match_batch_size,
        enrich_batch_size=args.enrich_batch_size,
        max_queue_size=args.max_queue_size,
        progress_callback=on_progress,
        snapshot_refresh_days=args.snapshot_refresh_days,
        max_match_age_hours=args.max_match_age_hours,
    )
    seeds = await collector.seed_from_ladder(args.seed_tier, args.seed_division, args.seed_pages)
    return await collector.run(seeds, args.max_matches_per_region)


async def async_main(args: argparse.Namespace, job) -> None:
    load_dotenv()

    if args.platforms.strip().lower() == "all":
        names = ALL_PLATFORM_NAMES
    else:
        names = [n.strip().upper() for n in args.platforms.split(",") if n.strip()]
    unknown = [n for n in names if n not in ALL_PLATFORM_NAMES]
    if unknown:
        raise ValueError(f"Plateformes inconnues : {unknown} (choix : {ALL_PLATFORM_NAMES})")
    platforms = [Platform[n] for n in names]

    # Pre-flight DNS : écarte les plateformes au host irresolvable (PH2, TH2)
    reachable = [p for p in platforms if resolve_platform_host(p)]
    unreachable = [p.name for p in platforms if p not in reachable]
    if unreachable:
        print(f"[SKIP] Plateformes au host DNS irresolvable : {unreachable}", file=sys.stderr)
    platforms = reachable
    if not platforms:
        raise RuntimeError("Aucune plateforme joignable")

    aggregator = ProgressAggregator(args.max_matches_per_region, len(platforms))
    job.set_progress(0.01, f"Multi-région : {len(platforms)} plateformes en parallèle")

    # Budgets PAR HÔTE partagés : un par plateforme (endpoints plateforme) et
    # un par cluster régional (Match-V5), partagé entre les plateformes du
    # cluster. Le client unique a ses limiters instantanés par hôte.
    platform_budgets = {
        p.value: SlidingWindowBudget(args.req_per_window, args.window_seconds) for p in platforms
    }
    cluster_budgets: dict[str, SlidingWindowBudget] = {}
    for p in platforms:
        cluster = PLATFORM_TO_CLUSTER[p].value
        if cluster not in cluster_budgets:
            cluster_budgets[cluster] = SlidingWindowBudget(args.req_per_window, args.window_seconds)

    with EnrichmentStore(STORE_DB_FILE) as store:
        writer = ContextWriter("parquet", flush_interval=30.0)
        try:
            async with AsyncRiotAPIClient(
                platform=platforms[0],
                max_concurrent=args.max_concurrent,
                rate_limit_requests=args.req_per_second,
            ) as client:
                results = await asyncio.gather(
                    *[
                        run_region(
                            p,
                            client,
                            platform_budgets[p.value],
                            cluster_budgets[PLATFORM_TO_CLUSTER[p].value],
                            args,
                            store,
                            writer,
                            aggregator,
                            job,
                        )
                        for p in platforms
                    ],
                    return_exceptions=True,
                )
        finally:
            writer.close()

    failures = []
    for platform, result in zip(platforms, results):
        if isinstance(result, Exception):
            failures.append((platform.value, result))
            print(f"[ERREUR] {platform.value} : {result}", file=sys.stderr)
        else:
            print(f"[OK] {result}")

    if failures:
        raise RuntimeError(
            f"{len(failures)} région(s) en échec : " + ", ".join(f"{p} ({e})" for p, e in failures)
        )

    progress, overall = aggregator.snapshot()
    job.set_progress(1.0, f"Multi-région terminé : {overall} matchs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platforms",
        type=str,
        default="all",
        help="'all' ou liste séparée par virgules (ex: EUW1,NA1,KR)",
    )
    parser.add_argument("--max-matches-per-region", type=int, default=2000)
    parser.add_argument("--queue", type=int, default=420, help="File cible (420 = soloQ)")
    parser.add_argument("--seed-tier", type=str, default="DIAMOND")
    parser.add_argument("--seed-division", type=str, default="I")
    parser.add_argument("--seed-pages", type=int, default=2)
    parser.add_argument(
        "--req-per-second",
        type=int,
        default=12,
        help=(
            "Plafond de req/s PAR HÔTE (défaut 12 < limite Riot 20) : la marge "
            "absorbe le décalage de fenêtre client/serveur qui déclenchait des "
            "429 en rafale à 20 req/s pile"
        ),
    )
    parser.add_argument(
        "--req-per-window",
        type=int,
        default=96,
        help="Budget de requêtes par HÔTE et par fenêtre (défaut 96 < limite 100)",
    )
    parser.add_argument("--window-seconds", type=float, default=120.0)
    parser.add_argument("--matches-per-summoner", type=int, default=20)
    parser.add_argument("--summoner-batch-size", type=int, default=5)
    parser.add_argument("--match-batch-size", type=int, default=5)
    parser.add_argument("--enrich-batch-size", type=int, default=10)
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=200,
        help="Requêtes HTTP concurrentes max (toutes régions, client partagé)",
    )
    parser.add_argument("--max-queue-size", type=int, default=20000)
    parser.add_argument(
        "--snapshot-refresh-days",
        type=float,
        default=1.0,
        help=(
            "Ré-fetch rang/masteries d'un joueur réapparaissant avec un snapshot "
            "plus vieux que ce délai (défaut 1.0 jour). Construit l'historique de "
            "snapshots horodatés requis pour le join pré-match anti-leakage."
        ),
    )
    parser.add_argument(
        "--max-match-age-hours",
        type=float,
        default=None,
        help=(
            "Ne collecter que les matchs de moins de N heures (ex: 24 = dernières "
            "24 h, filtre startTime glissant côté API). Défaut: None = backfill "
            "historique inclus."
        ),
    )
    parser.add_argument("--launched-by", type=str, default="agent:performance")
    args = parser.parse_args()

    with track_job(
        script="data_collection.collect_region (multi-région)",
        objective=(
            f"Collecte from zero multi-région ({args.platforms}), file {args.queue}, "
            f"objectif {args.max_matches_per_region} matchs/région, passe atomique "
            f"match + contexte joueur, sans filtre de rang"
        ),
        launched_by=args.launched_by,
    ) as job:
        asyncio.run(async_main(args, job))


if __name__ == "__main__":
    main()
