"""Scraper de patch notes LoL depuis le wiki officiel (wiki.leagueoflegends.com).

Les pages de versions (V1.0.0.120 … V25.10) contiennent les patch notes
complets : cosmetics, équilibrage champions/items/runes/sorts, corrections
de bugs. Source **indépendante d'Arctic Shift** — utile pendant les pannes
de l'API Reddit (HTTP 530 observés le 2026-12-21).

Filtrage : les pages « V* » du wiki incluent aussi Wild Rift et Legends of
Runeterra → filtrage par titre (regex) puis par contenu (l'extrait doit
mentionner « League of Legends » dans ses 300 premiers caractères).

Usage:
    python -m src.data_collection.scrape_patchnotes --delay 0.5
    python -m src.data_collection.scrape_patchnotes --limit 20   # test rapide
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import requests

from src.data_collection.scrape_lol import (
    TEXT_DIR,
    ScrapeError,
    _BaseScraper,
    save_text,
)
from src.utils.job_registry import track_job

logger = logging.getLogger(__name__)

API_URL = "https://wiki.leagueoflegends.com/api.php"
OUTPUT_FILE = TEXT_DIR / "patchnotes_wiki.txt"

#: Titres de pages de version LoL PC : V25.10, V14.1, V1.0.0.120, V9.24b…
#: Exclut les pages d'autres jeux taguées « (Wild Rift) », « (Legends of Runeterra) »…
VERSION_TITLE_RE = re.compile(r"^V\d+(\.\d+)+[a-z]?$")

#: Circuit breaker : abandon après ce nombre d'erreurs consécutives
MAX_CONSECUTIVE_FAILURES = 10


def is_lol_patch_title(title: str) -> bool:
    """Vrai si le titre ressemble à une page de patch LoL PC."""
    return bool(VERSION_TITLE_RE.match(title))


def is_lol_patch_extract(extract: str) -> bool:
    """Vrai si l'extrait est bien un patch note LoL (pas Wild Rift / LoR)."""
    return "League of Legends" in extract[:300]


class PatchNotesScraper(_BaseScraper):
    """Scrape les patch notes LoL du wiki officiel via ``prop=extracts``."""

    def list_version_pages(self) -> list[str]:
        """Énumère toutes les pages « V* » du wiki (pagination ``allpages``)."""
        titles: list[str] = []
        cont: dict = {}
        while True:
            params = {
                "action": "query",
                "list": "allpages",
                "apprefix": "V",
                "aplimit": "500",
                "format": "json",
            }
            params.update(cont)
            data = self._get_json(API_URL, params)
            titles += [p["title"] for p in data.get("query", {}).get("allpages", [])]
            if "continue" in data:
                cont = data["continue"]
                time.sleep(self.delay)
            else:
                break
        return titles

    def get_extract(self, title: str) -> str | None:
        """Extrait texte brut d'une page, ou None si absente/vide."""
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": title,
            "redirects": 1,
            "format": "json",
        }
        data = self._get_json(API_URL, params)
        for page in data.get("query", {}).get("pages", {}).values():
            if "missing" in page:
                return None
            extract = (page.get("extract") or "").strip()
            return extract or None
        return None

    def scrape(
        self,
        output_file: Path = OUTPUT_FILE,
        limit: int | None = None,
        min_length: int = 200,
        job=None,
    ) -> int:
        """Scrape toutes les pages de patch LoL et les sauvegarde (dédup inclus).

        Returns:
            Nombre de nouveaux documents écrits.
        """
        output_file = Path(output_file)
        titles = [t for t in self.list_version_pages() if is_lol_patch_title(t)]
        if limit:
            titles = titles[:limit]
        logger.info(f"{len(titles)} pages de patch candidates")

        total = 0
        texts: list[str] = []
        fail_streak = 0
        for i, title in enumerate(titles):
            try:
                extract = self.get_extract(title)
                fail_streak = 0
            except (ScrapeError, requests.RequestException) as e:
                fail_streak += 1
                logger.warning(f"Erreur {title} ({fail_streak} consécutives): {e}")
                if fail_streak >= MAX_CONSECUTIVE_FAILURES:
                    logger.error("Circuit breaker : trop d'erreurs consécutives, abandon")
                    break
                time.sleep(self.delay)
                continue

            if extract and len(extract) >= min_length and is_lol_patch_extract(extract):
                texts.append(f"{title}\n{extract}")
            else:
                logger.info(f"  ignoré (hors LoL ou trop court): {title}")

            if len(texts) >= 50:
                total += save_text(texts, output_file, min_length=min_length)
                texts = []
                logger.info(f"  [{i + 1}/{len(titles)}] {title} — {total} patchs écrits")
            if job is not None:
                job.set_progress((i + 1) / len(titles), f"{title} ({i + 1}/{len(titles)})")
            time.sleep(self.delay)

        if texts:
            total += save_text(texts, output_file, min_length=min_length)
        if job is not None:
            job.set_progress(1.0, f"{total} patchs écrits")
        logger.info(f"Total: {total} nouveaux patch notes dans {output_file.name}")
        return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Scraper de patch notes LoL (wiki officiel)")
    parser.add_argument("--delay", type=float, default=0.5, help="Délai entre requêtes (s)")
    parser.add_argument("--limit", type=int, default=None, help="Nb max de pages (test)")
    parser.add_argument("--output", type=str, default=str(OUTPUT_FILE))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    # Registre de jobs (règle projet) : launched_by via env JOB_LAUNCHED_BY
    with track_job(
        script="data_collection.scrape_patchnotes",
        objective="Patch notes LoL du wiki officiel (corpus DAPT)",
    ) as job:
        scraper = PatchNotesScraper(delay=args.delay)
        scraper.scrape(output_file=Path(args.output), limit=args.limit, job=job)


if __name__ == "__main__":
    main()
