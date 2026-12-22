"""Tests du téléchargement de dumps Arctic Shift (fetch_dump.py)."""

from __future__ import annotations

import re

from src.data_collection.fetch_dump import KNOWN_DUMPS, fetch_torrent_file


class TestKnownDumps:
    def test_format_infohashes(self):
        """Tous les infohashes sont des hex de 40 caractères."""
        assert len(KNOWN_DUMPS) >= 30
        for month, infohash in KNOWN_DUMPS.items():
            assert re.fullmatch(r"\d{4}-\d{2}", month), month
            assert re.fullmatch(r"[a-f0-9]{40}", infohash), (month, infohash)

    def test_mois_recents_presents(self):
        """Les mois récents (utiles pour combler nos gaps) sont mappés."""
        for month in ("2026-09", "2026-10", "2026-11", "2025-12"):
            assert month in KNOWN_DUMPS


class TestFetchTorrentFile:
    def test_utilise_le_cache_si_present(self, tmp_path):
        """Un .torrent déjà présent n'est pas re-téléchargé."""
        existing = tmp_path / "dump_2026-11.torrent"
        existing.write_bytes(b"fake-torrent-content")
        result = fetch_torrent_file(KNOWN_DUMPS["2026-11"], tmp_path, "2026-11")
        assert result == existing
        assert result.read_bytes() == b"fake-torrent-content"
