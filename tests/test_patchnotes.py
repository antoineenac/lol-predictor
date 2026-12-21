"""Tests du scraper de patch notes (wiki officiel) — HTTP mocké, sans réseau."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection.scrape_lol import ScrapeError
from src.data_collection.scrape_patchnotes import (
    MAX_CONSECUTIVE_FAILURES,
    PatchNotesScraper,
    is_lol_patch_extract,
    is_lol_patch_title,
)

LOL_EXTRACT = (
    "This is the version article (patch notes) for patch 25.10 in  League of Legends.\n\n"
    "== New Cosmetics ==\nBlood Moon Ryze\n\n== Champion Balance ==\n"
    + "Aatrox: base damage increased. " * 20
)
WR_EXTRACT = "This is the version article for patch 5.0 in  Wild Rift.\n" + "content " * 50


class TestTitleFilter:
    @pytest.mark.parametrize("title", ["V25.10", "V25.01", "V14.1", "V1.0.0.120", "V9.24b", "V11.4"])
    def test_accepte_versions_lol(self, title):
        assert is_lol_patch_title(title) is True

    @pytest.mark.parametrize(
        "title",
        [
            "V0.5 (Wild Rift)",
            "V0.9.0 (Legends of Runeterra)",
            "Voracious Atakhan",
            "Vulnerable (Legends of Runeterra)",
            "Patch notes",
            "V",
            "Vs ai",
        ],
    )
    def test_rejette_hors_sujet(self, title):
        assert is_lol_patch_title(title) is False


class TestExtractFilter:
    def test_accepte_extrait_lol(self):
        assert is_lol_patch_extract(LOL_EXTRACT) is True

    def test_rejette_extrait_wild_rift(self):
        assert is_lol_patch_extract(WR_EXTRACT) is False

    def test_rejette_vide(self):
        assert is_lol_patch_extract("") is False


class TestListVersionPages:
    def test_pagination_allpages(self):
        scraper = PatchNotesScraper(delay=0)
        scraper._get_json = MagicMock(side_effect=[
            {"query": {"allpages": [{"title": "V25.10"}, {"title": "V25.09"}]},
             "continue": {"apcontinue": "V25.08"}},
            {"query": {"allpages": [{"title": "V14.1"}]}},
        ])
        titles = scraper.list_version_pages()
        assert titles == ["V25.10", "V25.09", "V14.1"]
        assert scraper._get_json.call_count == 2
        # Vérifie le paramètre de préfixe
        params = scraper._get_json.call_args_list[0][0][1]
        assert params["apprefix"] == "V"
        assert params["list"] == "allpages"


class TestScrape:
    def _make_scraper(self, titles, extracts):
        scraper = PatchNotesScraper(delay=0)
        scraper.list_version_pages = MagicMock(return_value=titles)
        scraper.get_extract = MagicMock(side_effect=lambda t: extracts.get(t))
        return scraper

    def test_flow_complet_et_dedup(self, tmp_path):
        out = tmp_path / "patchnotes.txt"
        scraper = self._make_scraper(
            ["V25.10", "V14.1", "V0.5 (Wild Rift)"],  # le 3e est filtré par titre
            {"V25.10": LOL_EXTRACT, "V14.1": LOL_EXTRACT},
        )
        assert scraper.scrape(output_file=out) == 2
        content = out.read_text(encoding="utf-8")
        assert "V25.10" in content and "V14.1" in content
        assert "Wild Rift" not in content
        # Re-run : dédup → 0 nouveau
        assert scraper.scrape(output_file=out) == 0

    def test_ignore_extraits_hors_lol_ou_courts(self, tmp_path):
        out = tmp_path / "patchnotes.txt"
        scraper = self._make_scraper(
            ["V25.10", "V14.1", "V9.24b"],
            {"V25.10": WR_EXTRACT, "V14.1": "trop court", "V9.24b": LOL_EXTRACT},
        )
        assert scraper.scrape(output_file=out) == 1
        content = out.read_text(encoding="utf-8")
        assert "V9.24b" in content
        assert "V25.10" not in content

    def test_page_missing_ignoree(self, tmp_path):
        out = tmp_path / "patchnotes.txt"
        scraper = self._make_scraper(["V25.10"], {"V25.10": None})
        assert scraper.scrape(output_file=out) == 0

    def test_circuit_breaker_sur_erreurs_consecutives(self, tmp_path):
        out = tmp_path / "patchnotes.txt"
        scraper = PatchNotesScraper(delay=0)
        scraper.list_version_pages = MagicMock(
            return_value=[f"V25.{i:02d}" for i in range(1, 30)]
        )
        scraper.get_extract = MagicMock(side_effect=ScrapeError("HTTP 530"))
        assert scraper.scrape(output_file=out) == 0
        # S'arrête après MAX_CONSECUTIVE_FAILURES erreurs, pas après les 29 pages
        assert scraper.get_extract.call_count == MAX_CONSECUTIVE_FAILURES
