"""Tests de l'horodatage des snapshots (fetched_at) : store, build_context, backfill."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from src.data_collection.enrich_players import build_context
from src.data_collection.enrichment_store import EnrichmentStore
from src.feature_engineering.context_io import load_player_contexts


class TestStoreFetchedAt:
    def test_set_rank_stamps_and_returns_fetched_at(self, tmp_path: Path) -> None:
        with EnrichmentStore(tmp_path / "test.db") as store:
            before = int(time.time() * 1000)
            ts = store.set_rank("P1", {"tier": "GOLD", "rank": "I", "leaguePoints": 50})
            after = int(time.time() * 1000)
            assert before <= ts <= after
            assert store.get_rank_fetched_at("P1") == ts
            assert store.get_all_rank_fetched_ats() == {"P1": ts}

    def test_set_masteries_stamps_fetched_at(self, tmp_path: Path) -> None:
        with EnrichmentStore(tmp_path / "test.db") as store:
            ts = store.set_masteries(
                "P1",
                [{"championId": 1, "championLevel": 7, "championPoints": 1000, "lastPlayTime": 0}],
            )
            assert store.get_masteries_fetched_at("P1") == ts
            assert store.get_all_masteries_fetched_ats() == {"P1": ts}

    def test_explicit_fetched_at(self, tmp_path: Path) -> None:
        with EnrichmentStore(tmp_path / "test.db") as store:
            store.set_rank("P1", None, fetched_at=123456)
            assert store.get_rank_fetched_at("P1") == 123456

    def test_unknown_puuid_returns_zero(self, tmp_path: Path) -> None:
        with EnrichmentStore(tmp_path / "test.db") as store:
            assert store.get_rank_fetched_at("NOPE") == 0
            assert store.get_masteries_fetched_at("NOPE") == 0

    def test_migration_adds_column_to_legacy_db(self, tmp_path: Path) -> None:
        """Une base créée avec l'ancien schéma (sans fetched_at) est migrée :
        colonne ajoutée, lignes existantes à 0 (inconnu)."""
        db = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
            CREATE TABLE ranks (puuid TEXT PRIMARY KEY, entry TEXT);
            CREATE TABLE masteries (puuid TEXT PRIMARY KEY, data TEXT);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        """)
        conn.execute("INSERT INTO ranks VALUES ('P1', ?)", (json.dumps({"tier": "GOLD"}),))
        conn.commit()
        conn.close()

        with EnrichmentStore(db) as store:
            # Colonne ajoutée, ligne legacy à 0
            assert store.get_rank_fetched_at("P1") == 0
            # Et le store reste utilisable : nouveau fetch horodaté
            ts = store.set_rank("P2", {"tier": "SILVER"})
            assert store.get_rank_fetched_at("P2") == ts > 0
            # L'ancienne ligne est toujours lisible
            found, entry = store.get_rank("P1")
            assert found and entry["tier"] == "GOLD"


class TestBuildContextFetchedAt:
    def _participant(self) -> dict:
        return {
            "puuid": "P1",
            "championId": 1,
            "championName": "Annie",
            "teamId": 100,
            "teamPosition": "TOP",
            "win": True,
            "kills": 3,
            "deaths": 2,
            "assists": 4,
            "totalMinionsKilled": 100,
            "neutralMinionsKilled": 10,
            "goldEarned": 8000,
            "totalDamageDealtToChampions": 9000,
            "visionScore": 12,
        }

    def _info(self) -> dict:
        return {
            "gameDuration": 1800,
            "gameVersion": "16.24.1",
            "queueId": 420,
            "gameCreation": 1000,
        }

    def test_fetched_at_propagated(self) -> None:
        ctx = build_context(self._participant(), self._info(), "M1", None, None, fetched_at=777)
        assert ctx.fetched_at == 777

    def test_fetched_at_default_zero(self) -> None:
        ctx = build_context(self._participant(), self._info(), "M1", None, None)
        assert ctx.fetched_at == 0


class TestLegacyBackfill:
    def test_parquet_part_without_fetched_at_gets_mtime(self, tmp_path: Path) -> None:
        """Une part legacy (sans colonne fetched_at) reçoit une approximation
        par le mtime du fichier — bornée et > 0."""
        raw = tmp_path / "raw"
        players_dir = raw / "players"
        parquet_dir = raw / "players_parquet"
        parquet_dir.mkdir(parents=True)
        players_dir.mkdir(parents=True)

        part = parquet_dir / "part-1-0000.parquet"
        pd.DataFrame(
            [
                {
                    "match_id": "M1",
                    "puuid": "P1",
                    "rank_tier": "GOLD",
                    "game_creation_timestamp": 1000,
                    "kills": 1,
                    "win": True,
                    "champion_id": 1,
                    "team_id": 100,
                    "team_position": "TOP",
                },
            ]
        ).to_parquet(part, index=False)

        df = load_player_contexts(players_dir)
        assert "fetched_at" in df.columns
        ts = int(df.iloc[0]["fetched_at"])
        assert ts > 0
        # Cohérent avec le mtime du fichier (à la seconde près)
        assert abs(ts - int(part.stat().st_mtime * 1000)) < 2000

    def test_part_with_fetched_at_keeps_exact_value(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        players_dir = raw / "players"
        parquet_dir = raw / "players_parquet"
        parquet_dir.mkdir(parents=True)
        players_dir.mkdir(parents=True)

        pd.DataFrame(
            [
                {
                    "match_id": "M1",
                    "puuid": "P1",
                    "rank_tier": "GOLD",
                    "game_creation_timestamp": 1000,
                    "fetched_at": 42,
                    "kills": 1,
                    "win": True,
                    "champion_id": 1,
                    "team_id": 100,
                    "team_position": "TOP",
                },
            ]
        ).to_parquet(parquet_dir / "part-2-0000.parquet", index=False)

        df = load_player_contexts(players_dir)
        assert int(df.iloc[0]["fetched_at"]) == 42
