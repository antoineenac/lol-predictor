"""Lance la collecte multi-région from zero (toutes les plateformes en parallèle).

Exploite l'indépendance des buckets de rate limit Riot par région (vérifié
empiriquement) : une tâche asyncio par plateforme, chacune avec son client,
son budget de requêtes à fenêtre glissante (calibré sous la limite app
100 req/2 min de la clé dev) et son checkpoint ``checkpoint_region_*.json``.
Le store SQLite et le ContextWriter sont partagés (méthodes synchrones →
atomiques sous asyncio).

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
import sys
import threading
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
from src.data_collection.riot_client import Platform  # noqa: E402
from src.data_collection.riot_client_async import AsyncRiotAPIClient  # noqa: E402
from src.utils.job_registry import track_job  # noqa: E402

ALL_PLATFORM_NAMES = [p.name for p in Platform]


class ProgressAggregator:
    """Agrège les totaux par région pour le job registry (thread-safe)."""

    def __init__(self, target_per_region: int, nb_regions: int):
        self.target_per_region = target_per_region
        self.nb_regions = nb_regions
        self.totals: dict[str, int] = {}
        self._lock = threading.Lock()

    def update(self, platform_value: str, total: int) -> tuple[float, int]:
        with self._lock:
            self.totals[platform_value] = total
            overall = sum(self.totals.values())
            target = self.target_per_region * self.nb_regions
            progress = min(1.0, overall / target) if target > 0 else 0.0
            return progress, overall

    def snapshot(self) -> tuple[float, int]:
        with self._lock:
            overall = sum(self.totals.values())
            target = self.target_per_region * self.nb_regions
            progress = min(1.0, overall / target) if target > 0 else 0.0
            return progress, overall


async def run_region(
    platform: Platform,
    args: argparse.Namespace,
    store: EnrichmentStore,
    writer: ContextWriter,
    aggregator: ProgressAggregator,
    job,
) -> dict:
    """Une région : client dédié + budget dédié + checkpoint dédié."""

    def on_progress(platform_value: str, total: int) -> None:
        progress, overall = aggregator.update(platform_value, total)
        job.set_progress(
            progress * 0.99,
            f"Multi-région : {overall} matchs complets "
            f"(objectif {aggregator.target_per_region * aggregator.nb_regions})",
        )

    budget = SlidingWindowBudget(args.req_per_window, args.window_seconds)
    async with AsyncRiotAPIClient(
        platform=platform, max_concurrent=args.max_concurrent_per_region
    ) as client:
        collector = RegionCollector(
            client,
            platform,
            store,
            writer,
            budget,
            queue_ids={args.queue},
            matches_per_summoner=args.matches_per_summoner,
            summoner_batch_size=args.summoner_batch_size,
            match_batch_size=args.match_batch_size,
            enrich_batch_size=args.enrich_batch_size,
            max_queue_size=args.max_queue_size,
            progress_callback=on_progress,
        )
        seeds = await collector.seed_from_ladder(
            args.seed_tier, args.seed_division, args.seed_pages
        )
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

    aggregator = ProgressAggregator(args.max_matches_per_region, len(platforms))
    job.set_progress(0.01, f"Multi-région : {len(platforms)} plateformes en parallèle")

    with EnrichmentStore(STORE_DB_FILE) as store:
        writer = ContextWriter("parquet")
        try:
            results = await asyncio.gather(
                *[run_region(p, args, store, writer, aggregator, job) for p in platforms],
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
            f"{len(failures)} région(s) en échec : "
            + ", ".join(f"{p} ({e})" for p, e in failures)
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
        "--req-per-window",
        type=int,
        default=90,
        help="Budget de requêtes par région et par fenêtre (défaut 90 < limite 100)",
    )
    parser.add_argument("--window-seconds", type=float, default=120.0)
    parser.add_argument("--matches-per-summoner", type=int, default=20)
    parser.add_argument("--summoner-batch-size", type=int, default=10)
    parser.add_argument("--match-batch-size", type=int, default=10)
    parser.add_argument("--enrich-batch-size", type=int, default=30)
    parser.add_argument("--max-concurrent-per-region", type=int, default=10)
    parser.add_argument("--max-queue-size", type=int, default=20000)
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
