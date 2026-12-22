"""Tests du scraping wiki supplémentaire (énumération + scrape_titles) — HTTP mocké."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection.scrape_lol import LoLWikiScraper, ScrapeError
from src.data_collection.scrape_wiki_extra import GROUPS, scrape_groups


def _make_scraper() -> LoLWikiScraper:
    scraper = LoLWikiScraper(delay=0)
    return scraper


class TestListCategoryMembers:
    def test_pagination_et_cmtype_page(self):
        scraper = _make_scraper()
        scraper._get_json = MagicMock(side_effect=[
            {"query": {"categorymembers": [{"title": "Precision"}, {"title": "Domination"}]},
             "continue": {"cmcontinue": "page|XXX"}},
            {"query": {"categorymembers": [{"title": "Sorcery"}]}},
        ])
        titles = scraper.list_category_members("Category:Runes")
        assert titles == ["Precision", "Domination", "Sorcery"]
        assert scraper._get_json.call_count == 2
        params = scraper._get_json.call_args_list[0][0][1]
        assert params["cmtitle"] == "Category:Runes"
        assert params["cmtype"] == "page"  # exclut fichiers et sous-catégories


class TestSearchPrefix:
    def test_pagination_sroffset(self):
        scraper = _make_scraper()
        scraper._get_json = MagicMock(side_effect=[
            {"query": {"search": [{"title": "Universe:Noxus"}], "searchinfo": {"totalhits": 2}}},
            {"query": {"search": [{"title": "Universe:Zaun"}], "searchinfo": {"totalhits": 2}}},
        ])
        titles = scraper.search_prefix("Universe:")
        assert titles == ["Universe:Noxus", "Universe:Zaun"]
        assert scraper._get_json.call_count == 2
        params = scraper._get_json.call_args_list[0][0][1]
        assert params["srsearch"] == "prefix:Universe:"
        assert params["srnamespace"] == 0

    def test_arret_quand_plus_de_resultats(self):
        scraper = _make_scraper()
        scraper._get_json = MagicMock(return_value=
            {"query": {"search": [], "searchinfo": {"totalhits": 0}}})
        assert scraper.search_prefix("Inexistant:") == []
        assert scraper._get_json.call_count == 1


class TestScrapeTitles:
    def test_flow_dedup_et_redirect(self, tmp_path):
        """Un titre redirigé (clé normalisée différente) doit quand même être écrit."""
        scraper = _make_scraper()
        # get_pages_extracts retourne une clé normalisée différente du titre demandé
        scraper.get_pages_extracts = MagicMock(side_effect=[
            {"Rune": "Rune\n" + "texte de la page rune " * 30},       # titre demandé: "Rune (LoL)"
            {"Precision": "Precision\n" + "texte precision " * 30},
        ])
        out = tmp_path / "wiki_test.txt"
        total = scraper.scrape_titles(["Rune (LoL)", "Precision"], out)
        assert total == 2
        content = out.read_text(encoding="utf-8")
        assert "texte de la page rune" in content
        assert "texte precision" in content
        # Re-run : dédup → 0
        scraper.get_pages_extracts = MagicMock(side_effect=[
            {"Rune": "Rune\n" + "texte de la page rune " * 30},
            {"Precision": "Precision\n" + "texte precision " * 30},
        ])
        assert scraper.scrape_titles(["Rune (LoL)", "Precision"], out) == 0

    def test_pages_vides_ignorees(self, tmp_path):
        scraper = _make_scraper()
        scraper.get_pages_extracts = MagicMock(return_value={})  # page missing
        out = tmp_path / "wiki_test.txt"
        assert scraper.scrape_titles(["Inexistante"], out) == 0

    def test_circuit_breaker(self, tmp_path):
        scraper = _make_scraper()
        scraper.get_pages_extracts = MagicMock(side_effect=ScrapeError("HTTP 500"))
        out = tmp_path / "wiki_test.txt"
        titles = [f"Page{i}" for i in range(30)]
        assert scraper.scrape_titles(titles, out, max_consecutive_failures=5) == 0
        assert scraper.get_pages_extracts.call_count == 5


class TestScrapeGroups:
    def test_mapping_groupes_vers_fichiers(self, tmp_path, monkeypatch):
        """Chaque groupe écrit dans son fichier thématique (dédup intra-fichier)."""
        import src.data_collection.scrape_wiki_extra as swe

        monkeypatch.setattr(swe, "TEXT_DIR", tmp_path)
        scraper = _make_scraper()
        scraper.list_category_members = MagicMock(return_value=["PageA", "PageB"])
        scraper.search_prefix = MagicMock(return_value=["Universe:X"])
        scraper.scrape_titles = MagicMock(return_value=2)

        groups = [g for g in GROUPS if g[0] in ("runes", "universe")]
        total = scrape_groups(scraper, groups=groups)
        assert total == 4  # 2 groupes × 2 docs (mock)
        # Vérifie que les bons fichiers cibles sont utilisés
        calls = [c[0][1] for c in scraper.scrape_titles.call_args_list]
        assert any("wiki_runes.txt" in str(c) for c in calls)
        assert any("wiki_universe.txt" in str(c) for c in calls)

    def test_groupes_config_coherents(self):
        """Chaque groupe a un label unique et un fichier .txt."""
        labels = [g[0] for g in GROUPS]
        assert len(labels) == len(set(labels))
        for label, kind, target, filename in GROUPS:
            assert kind in ("prefix", "category")
            assert filename.endswith(".txt")
            assert target
