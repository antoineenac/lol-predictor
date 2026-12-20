"""Scraping massif autonome — collecte de texte LoL à grand volume.

- Reddit : pagination temporelle complète par subreddit (commentaires = gros
  du volume), avec checkpoint/reprise par subreddit. Relancer la commande
  reprend où elle s'était arrêtée ; avec ``--loop``, chaque itération ne
  récupère que les nouveaux commentaires (fin = maintenant).
- Wiki LoL : pages champions + catégories profondes (texte brut extracts).
- Data Dragon : sorts détaillés.

Usage:
    python -m src.data_collection.scrape_massive --reddit --start 2024-01-01
    python -m src.data_collection.scrape_massive --all --start 2024-01-01 --loop --interval 3600
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_collection.scrape_lol import (
    LoLWikiScraper,
    RedditScraper,
    TEXT_DIR,
    parse_date,
)
from src.utils.job_registry import track_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Subreddits LoL avec données RÉCENTES dans l'archive Arctic Shift.
# Validé par sondes live le 2025-12-20 (date du commentaire le plus récent) :
#   leagueoflegends 2010→2026-12, lol 2008→2026-12, summonerschool →2026-12,
#   LeagueofLegendsMeta →2026-11, lolesports →2026-12, aram →2026-12,
#   urf →2026-12, TopLane →2026-04 (petit).
# RETIRÉS (archive morte ou absente) : TrueLoL (fin 2013), competitivelol (2015),
# midlane (2016), junglemain / ADCarry / supportmain / LowEloTales /
# leagueoflegendscirclejerk / lolnews (aucune donnée).
SUBREDDITS = [
    "summonerschool",       # Guides, coaching (haute qualité)
    "leagueoflegends",      # Main sub (énorme volume)
    "lol",                  # Discussion générale (énorme volume)
    "LeagueofLegendsMeta",  # Meta discussion
    "lolesports",           # Esports
    "aram",                 # Mode de jeu ARAM
    "urf",                  # Mode de jeu URF
    "TopLane",              # Stratégie de rôle (petit mais ciblé)
]

# Catégories wiki à scraper en profondeur
WIKI_DEEP_CATEGORIES = [
    "runes", "items", "spells", "mechanics", "game_modes", "monsters",
]


def scrape_reddit_massive(
    start: int | None = None,
    end: int | None = None,
    max_comments_per_sub: int | None = None,
    min_score: int = 2,
    min_length: int = 100,
    delay: float = 1.0,
    subreddits: list[str] | None = None,
    job=None,
) -> int:
    """Scrape plusieurs subreddits avec pagination + checkpoint/reprise."""
    scraper = RedditScraper(delay=delay)
    total = 0
    subs = subreddits or SUBREDDITS

    for i, sub in enumerate(subs):
        logger.info(f"\n{'=' * 50}")
        logger.info(f"Subreddit: r/{sub}")
        logger.info(f"{'=' * 50}")
        if job is not None:
            job.set_progress(i / len(subs), f"r/{sub} ({i + 1}/{len(subs)})")
        output_file = TEXT_DIR / f"reddit_{sub}.txt"
        try:
            count = scraper.scrape_subreddit_history(
                subreddit=sub,
                start=start,
                end=end,
                min_score=min_score,
                min_length=min_length,
                max_comments=max_comments_per_sub,
                output_file=output_file,
                resume=True,
            )
            total += count
            logger.info(f"r/{sub}: {count} nouveaux textes")
        except Exception as e:
            logger.error(f"Erreur r/{sub}: {e}")

        time.sleep(delay * 2)  # pause entre subreddits

    return total


def scrape_wiki_massive(delay: float = 0.5, job=None) -> int:
    """Scrape le wiki LoL (champions + catégories profondes + sorts Data Dragon)."""
    scraper = LoLWikiScraper(delay=delay)
    total = 0

    logger.info("\n=== Wiki: Tous les champions ===")
    if job is not None:
        job.set_progress(0.1, "wiki champions")
    total += scraper.scrape_champions(limit=200, output_file=TEXT_DIR / "wiki_champions.txt")

    logger.info("\n=== Wiki: Catégories profondes ===")
    if job is not None:
        job.set_progress(0.5, "wiki catégories profondes")
    total += scraper.scrape_deep(categories=WIKI_DEEP_CATEGORIES, output_dir=TEXT_DIR)

    logger.info("\n=== Data Dragon: Sorts détaillés ===")
    if job is not None:
        job.set_progress(0.8, "sorts Data Dragon")
    total += scraper.scrape_spells_detailed(output_file=TEXT_DIR / "wiki_spells_detailed.txt")

    return total


def get_corpus_stats() -> dict:
    """Stats du corpus (approximation bytes/4 ; comptage réel via count_tokens)."""
    total_bytes = 0
    total_lines = 0
    files = sorted(TEXT_DIR.glob("*.txt"))
    for f in files:
        total_bytes += f.stat().st_size
        with open(f, "r", encoding="utf-8", errors="ignore") as fp:
            total_lines += sum(1 for _ in fp)
    return {
        "files": len(files),
        "bytes": total_bytes,
        "lines": total_lines,
        "tokens_approx": total_bytes // 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scraping massif autonome")
    parser.add_argument("--reddit", action="store_true", help="Scraper Reddit")
    parser.add_argument("--wiki", action="store_true", help="Scraper Wiki")
    parser.add_argument("--all", action="store_true", help="Tout scraper")
    parser.add_argument("--start", type=str, default=None, help="Début (YYYY-MM-DD ou epoch)")
    parser.add_argument("--end", type=str, default=None, help="Fin (YYYY-MM-DD ou epoch)")
    parser.add_argument("--max-comments", type=int, default=None, help="Plafond de commentaires/sub")
    parser.add_argument("--min-score", type=int, default=2, help="Score Reddit minimum")
    parser.add_argument("--delay", type=float, default=1.0, help="Délai entre requêtes (s)")
    parser.add_argument("--loop", action="store_true", help="Boucler (ne récupère que le neuf)")
    parser.add_argument("--interval", type=int, default=3600, help="Intervalle entre boucles (s)")
    args = parser.parse_args()

    do_reddit = args.reddit or args.all
    do_wiki = args.wiki or args.all
    if not do_reddit and not do_wiki:
        do_reddit = do_wiki = True

    start = parse_date(args.start)
    sources = ("reddit+wiki" if do_reddit and do_wiki else "reddit" if do_reddit else "wiki")
    objective = f"Scraping massif {sources}"
    if start:
        objective += f" depuis {args.start}"
    if args.loop:
        objective += " (boucle)"

    iteration = 0
    # Registre de jobs (règle projet) : launched_by via env JOB_LAUNCHED_BY
    with track_job(script="data_collection.scrape_massive", objective=objective) as job:
        while True:
            iteration += 1
            # En mode loop, la fin de fenêtre = maintenant → seuls les nouveaux
            # commentaires sont récupérés (reprise via checkpoints).
            end = parse_date(args.end) or int(datetime.now(timezone.utc).timestamp())

            logger.info(f"\n{'#' * 60}")
            logger.info(f"# ITERATION {iteration}")
            logger.info(f"{'#' * 60}")
            job.set_message(f"itération {iteration}")

            if do_wiki:
                scrape_wiki_massive(delay=args.delay * 0.5, job=job)

            if do_reddit:
                scrape_reddit_massive(
                    start=start,
                    end=end,
                    max_comments_per_sub=args.max_comments,
                    min_score=args.min_score,
                    delay=args.delay,
                    job=job,
                )

            stats = get_corpus_stats()
            logger.info(f"\n{'=' * 60}")
            logger.info(f"CORPUS: {stats['files']} fichiers, {stats['lines']:,} lignes")
            logger.info(f"Volume: {stats['bytes'] / 1e6:.1f} MB (~{stats['tokens_approx']:,} tokens approx)")
            logger.info(f"Target: 100M tokens ({stats['tokens_approx'] / 100_000_000 * 100:.1f}%)")
            logger.info("Comptage réel : python -m src.data_collection.count_tokens")
            logger.info(f"{'=' * 60}")
            job.set_message(
                f"itération {iteration} terminée — corpus ~{stats['tokens_approx']:,} tokens"
            )

            if not args.loop:
                break

            logger.info(f"\nProchaine iteration dans {args.interval}s...")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
