"""Scraping de contenu wiki officiel supplémentaire (lore, catégories).

Cible les gisements du wiki officiel (wiki.leagueoflegends.com) non couverts
par le scraping de base (champions + DEEP_PAGES + patch notes) :

- ``prefix:Universe:`` : ~2 150 pages de lore (régions, factions, champions,
  cosmologie de Runeterra) via ``list=search``
- Catégories thématiques : Lore, Summoner spells, Monsters, League of Legends,
  Runes, Items — écrites dans les fichiers thématiques existants (la dédup
  ``.seen`` évite de ré-ajouter les pages déjà collectées par DEEP_PAGES)

Source fiable et indépendante d'Arctic Shift — lancée pendant les pannes de
l'API Reddit (HTTP 530/500 observées les 2026-12-21/22).

Usage:
    python -m src.data_collection.scrape_wiki_extra --delay 0.4
    python -m src.data_collection.scrape_wiki_extra --groups universe --limit 30  # test
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from src.data_collection.scrape_lol import TEXT_DIR, LoLWikiScraper
from src.utils.job_registry import track_job

logger = logging.getLogger(__name__)

#: Groupes de scraping : (label, kind, cible, fichier de sortie)
#: kind = "prefix" (search prefix:) ou "category" (categorymembers)
GROUPS: list[tuple[str, str, str, str]] = [
    ("universe", "prefix", "Universe:", "wiki_universe.txt"),
    ("lore", "category", "Category:Lore", "wiki_lore.txt"),
    ("runes", "category", "Category:Runes", "wiki_runes.txt"),
    ("items", "category", "Category:Items", "wiki_items.txt"),
    ("monsters", "category", "Category:Monsters", "wiki_monsters.txt"),
    ("spells", "category", "Category:Summoner spells", "wiki_spells.txt"),
    ("mechanics", "category", "Category:League of Legends", "wiki_mechanics.txt"),
]


def scrape_groups(
    scraper: LoLWikiScraper,
    groups: list[tuple[str, str, str, str]] | None = None,
    limit: int | None = None,
    job=None,
) -> int:
    """Scrape chaque groupe dans son fichier de sortie. Returns: total docs écrits."""
    total = 0
    groups = groups or GROUPS
    for gi, (label, kind, target, filename) in enumerate(groups):
        output_file = TEXT_DIR / filename
        logger.info(f"\n=== Groupe '{label}' ({kind}: {target}) → {filename} ===")
        if job is not None:
            job.set_message(f"groupe {label} ({gi + 1}/{len(groups)})")
        try:
            if kind == "prefix":
                titles = scraper.search_prefix(target)
            else:
                titles = scraper.list_category_members(target)
        except Exception as e:
            logger.error(f"Énumération '{label}' échouée: {e}")
            continue
        if limit:
            titles = titles[:limit]
        # Progression globale du job sur l'ensemble des groupes
        if job is not None:
            job.set_progress(gi / len(groups), f"{label}: {len(titles)} pages")
        total += scraper.scrape_titles(titles, output_file, job=job, label=label)
        time.sleep(scraper.delay)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Scraping wiki officiel supplémentaire (lore, catégories)")
    parser.add_argument("--delay", type=float, default=0.4, help="Délai entre requêtes (s)")
    parser.add_argument("--limit", type=int, default=None, help="Nb max de pages par groupe (test)")
    parser.add_argument(
        "--groups",
        type=str,
        default="",
        help="Sous-ensemble de groupes (ex: universe,lore) — défaut: tous",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    groups = GROUPS
    if args.groups:
        wanted = set(args.groups.split(","))
        groups = [g for g in GROUPS if g[0] in wanted]

    # Registre de jobs (règle projet) : launched_by via env JOB_LAUNCHED_BY
    with track_job(
        script="data_collection.scrape_wiki_extra",
        objective="Contenu wiki supplémentaire : lore Universe: + catégories (corpus DAPT)",
    ) as job:
        scraper = LoLWikiScraper(delay=args.delay)
        total = scrape_groups(scraper, groups=groups, limit=args.limit, job=job)
        job.set_message(f"terminé — {total} nouveaux documents")
        logger.info(f"\nTotal général: {total} nouveaux documents")


if __name__ == "__main__":
    main()
