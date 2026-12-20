"""Tests pour l'enrichissement orienté complétude (enrich_players).

Couvre : MatchCompletionTracker, ContextWriter (JSON/parquet + skip),
et enrich_all de bout en bout avec un faux client (ordre de fetch groupé
par match récent d'abord, génération au fil de l'eau, reprise sur run
suivant, gestion des échecs de fetch).

Aucune clé API ni réseau nécessaires.
"""

from __future__ import annotations

import asyncio
import json

import pytest

try:
    from src.data_collection import enrich_players
    from src.data_collection.enrich_players import (
        ContextWriter,
        MatchCompletionTracker,
        build_context,
        enrich_all,
    )
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.data_collection.riot_client import Platform
    from src.feature_engineering.context_io import load_player_contexts
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_collection import enrich_players
    from src.data_collection.enrich_players import (
        ContextWriter,
        MatchCompletionTracker,
        build_context,
        enrich_all,
    )
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.data_collection.riot_client import Platform
    from src.feature_engineering.context_io import load_player_contexts


# ---------------------------------------------------------------------------
# Faux client d'enrichissement
# ---------------------------------------------------------------------------


class FakeEnrichClient:
    """Client factice : rang GOLD systématique, masteries sauf échecs déclarés."""

    def __init__(self, fail_masteries: set[str] | None = None):
        self.fail_masteries = fail_masteries or set()
        self.fetch_order: list[str] = []

    async def get_league_entries_batch(self, puuids, platform):
        self.fetch_order.extend(puuids)
        return {
            p: [
                {
                    "queueType": "RANKED_SOLO_5x5",
                    "tier": "GOLD",
                    "rank": "II",
                    "leaguePoints": 50,
                    "wins": 10,
                    "losses": 5,
                }
            ]
            for p in puuids
        }

    async def get_champion_masteries_batch(self, puuids, platform):
        return {
            p: (
                None
                if p in self.fail_masteries
                else [
                    {
                        "championId": 103,
                        "championLevel": 7,
                        "championPoints": 1000,
                        "lastPlayTime": 123,
                    }
                ]
            )
            for p in puuids
        }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def write_match(matches_dir, match_id: str, puuids: list[str], ts: int) -> None:
    """Écrit un match brut minimal au format API."""
    match = {
        "metadata": {"matchId": match_id, "participants": puuids},
        "info": {
            "gameDuration": 1800,
            "gameVersion": "14.1.523.1234",
            "queueId": 420,
            "gameCreation": ts,
            "participants": [
                {
                    "puuid": p,
                    "championId": 103,
                    "championName": "Ahri",
                    "teamId": 100 if i % 2 == 0 else 200,
                    "teamPosition": "MIDDLE",
                    "win": i % 2 == 0,
                    "kills": 5,
                    "deaths": 2,
                    "assists": 7,
                    "totalMinionsKilled": 200,
                    "neutralMinionsKilled": 10,
                }
                for i, p in enumerate(puuids)
            ],
        },
    }
    with open(matches_dir / f"{match_id}.json", "w", encoding="utf-8") as f:
        json.dump(match, f)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Dossiers isolés + 3 matchs partageant des joueurs (ts croissants)."""
    matches_dir = tmp_path / "matches"
    players_dir = tmp_path / "players"
    parquet_dir = tmp_path / "players_parquet"
    matches_dir.mkdir()

    # M_old (ts=1000) : A, B — M_new (ts=2000) : B, C — M_newest (ts=3000) : C, D
    write_match(matches_dir, "M_old", ["A", "B"], ts=1000)
    write_match(matches_dir, "M_new", ["B", "C"], ts=2000)
    write_match(matches_dir, "M_newest", ["C", "D"], ts=3000)

    monkeypatch.setattr(enrich_players, "MATCHES_DIR", matches_dir)
    monkeypatch.setattr(enrich_players, "PLAYERS_DIR", players_dir)
    monkeypatch.setattr(enrich_players, "PLAYERS_PARQUET_DIR", parquet_dir)
    monkeypatch.setattr(enrich_players, "LEGACY_CACHE_FILE", tmp_path / "no_legacy.json")

    store = EnrichmentStore(tmp_path / "enrichment.db")
    yield {
        "tmp_path": tmp_path,
        "matches_dir": matches_dir,
        "players_dir": players_dir,
        "parquet_dir": parquet_dir,
        "store": store,
    }
    store.close()


def run_enrich(env, client, **kwargs):
    """Lance enrich_all en sync dans les tests."""
    return asyncio.run(
        enrich_all(
            client,
            Platform.EUW1,
            env["store"],
            batch_size=kwargs.get("batch_size", 2),
            output_format=kwargs.get("output_format", "parquet"),
            force=kwargs.get("force", False),
        )
    )


# ---------------------------------------------------------------------------
# MatchCompletionTracker
# ---------------------------------------------------------------------------


def test_tracker_initial_state():
    """remaining compte les participants pas encore enrichis."""
    participants = {"M1": ["A", "B"], "M2": ["B", "C"]}
    tracker = MatchCompletionTracker(participants, enriched={"B"})
    assert tracker.remaining == {"M1": 1, "M2": 1}  # A et C manquent
    assert tracker.completed == set()

    tracker_full = MatchCompletionTracker(participants, enriched={"A", "B", "C"})
    assert tracker_full.completed == {"M1", "M2"}


def test_tracker_mark_enriched_completes_match():
    """Marquer le dernier joueur manquant complète le match (une seule fois)."""
    tracker = MatchCompletionTracker({"M1": ["A", "B"]}, enriched=set())
    assert tracker.mark_enriched("A") == []
    assert tracker.mark_enriched("B") == ["M1"]
    # Plus jamais retourné une seconde fois
    assert tracker.mark_enriched("B") == []
    assert tracker.mark_enriched("A") == []


def test_tracker_player_in_multiple_matches():
    """Un joueur partagé décrémente tous ses matchs."""
    tracker = MatchCompletionTracker({"M1": ["A", "B"], "M2": ["B", "C"]}, enriched={"A", "C"})
    # B est le dernier manquant des deux matchs
    assert sorted(tracker.mark_enriched("B")) == ["M1", "M2"]
    assert tracker.completed == {"M1", "M2"}


# ---------------------------------------------------------------------------
# ContextWriter
# ---------------------------------------------------------------------------


def make_context(match_id: str, puuid: str):
    return build_context(
        participant={"puuid": puuid, "championId": 103, "teamId": 100, "win": True},
        info={
            "gameDuration": 1800,
            "gameVersion": "14.1.523.1",
            "queueId": 420,
            "gameCreation": 1000,
        },
        match_id=match_id,
        rank=None,
        mastery_data=None,
    )


def test_writer_json_skip_existing(env):
    """Mode JSON : le second write du même contexte est skippé."""
    writer = ContextWriter("json")
    ctx = make_context("M1", "A")
    writer.write_context(ctx)
    writer.write_context(ctx)
    writer.close()
    assert writer.generated == 1
    assert writer.skipped == 1
    assert (env["players_dir"] / "M1_A.json").exists()


def test_writer_parquet_parts_and_skip(env, monkeypatch):
    """Mode parquet : parts écrites au seuil, skip des paires déjà présentes."""
    monkeypatch.setattr(enrich_players, "PARQUET_FLUSH_CONTEXTS", 3)
    writer = ContextWriter("parquet")
    for i in range(5):
        writer.write_context(make_context(f"M{i % 2}", f"P{i}"))
    writer.close()
    assert writer.generated == 5
    parts = sorted(env["parquet_dir"].glob("*.parquet"))
    assert len(parts) == 2  # flush à 3 puis flush final à 2

    # Nouveau writer : les 5 paires existantes sont skippées
    writer2 = ContextWriter("parquet")
    for i in range(5):
        writer2.write_context(make_context(f"M{i % 2}", f"P{i}"))
    writer2.close()
    assert writer2.generated == 0
    assert writer2.skipped == 5


# ---------------------------------------------------------------------------
# enrich_all de bout en bout
# ---------------------------------------------------------------------------


def test_enrich_all_fetch_order_recent_first(env):
    """Les joueurs des matchs récents sont fetchés en premier, groupés par match."""
    client = FakeEnrichClient()
    summary = run_enrich(env, client)

    # Ordre attendu : M_newest (C, D) puis M_new (B) puis M_old (A)
    assert client.fetch_order == ["C", "D", "B", "A"]
    assert summary["matchs_total"] == 3
    assert summary["matchs_complets"] == 3
    assert summary["contextes_générés"] == 6  # 3 matchs x 2 joueurs


def test_enrich_all_generates_complete_contexts(env):
    """Les contextes générés contiennent rang et mastery du store."""
    client = FakeEnrichClient()
    run_enrich(env, client)

    df = load_player_contexts(env["players_dir"])
    assert len(df) == 6
    row = df[(df["match_id"] == "M_newest") & (df["puuid"] == "C")].iloc[0]
    assert row["rank_tier"] == "GOLD"
    assert row["champion_mastery_level"] == 7
    assert row["cs"] == 210


def test_enrich_all_second_run_skips_everything(env):
    """Second run : tous les joueurs en base, contextes déjà générés → 0 généré."""
    run_enrich(env, FakeEnrichClient())
    summary = run_enrich(env, FakeEnrichClient())
    assert summary["joueurs_to_fetch"] == 0
    assert summary["matchs_complets"] == 3
    assert summary["contextes_générés"] == 0
    assert summary["contextes_skippés"] == 6  # catch-up skippé (déjà en parquet)


def test_enrich_all_failed_player_blocks_match_then_recovers(env):
    """Un joueur en échec de fetch bloque son match ; un run suivant le récupère."""
    # D échoue sur les masteries → M_newest incomplet
    summary = run_enrich(env, FakeEnrichClient(fail_masteries={"D"}))
    assert summary["matchs_complets"] == 2  # M_old et M_new seulement
    assert summary["contextes_générés"] == 4

    # Run suivant : D réussit → M_newest se complète et est généré
    summary2 = run_enrich(env, FakeEnrichClient())
    assert summary2["matchs_complets"] == 3
    assert summary2["contextes_générés"] == 2  # les 2 contextes de M_newest


def test_enrich_all_incremental_completion_within_run(env):
    """La génération au fil de l'eau : M_newest complet dès le 1er batch."""
    # batch_size=2 : batch 1 = [C, D] → M_newest complet immédiatement
    client = FakeEnrichClient()
    summary = run_enrich(env, client, batch_size=2)
    # Les 6 contextes sont générés, dont ceux de M_newest après le seul 1er batch
    assert summary["contextes_générés"] == 6
    # Vérifie que les contextes de M_newest existent bien dans les parts
    df = load_player_contexts(env["players_dir"])
    assert set(df[df["match_id"] == "M_newest"]["puuid"]) == {"C", "D"}
