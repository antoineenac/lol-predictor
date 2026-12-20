"""Tests pour l'enrichissement en entonnoir (enrich_players).

Couvre : encodage du rang (miroir pipeline), qualification Master+,
et enrich_all de bout en bout avec un faux client — filtre par files,
entonnoir rangs → qualification → masteries des qualifiés uniquement,
génération au fil de l'eau, mode ranks-only, reprise sur run suivant.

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
        build_context,
        enrich_all,
        rank_score,
        team_rank_mean,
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
        build_context,
        enrich_all,
        rank_score,
        team_rank_mean,
    )
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.data_collection.riot_client import Platform
    from src.feature_engineering.context_io import load_player_contexts


# ---------------------------------------------------------------------------
# Faux client d'enrichissement
# ---------------------------------------------------------------------------


def rank_entry(tier: str, division: str = "", lp: int = 50) -> dict:
    return {
        "queueType": "RANKED_SOLO_5x5",
        "tier": tier,
        "rank": division,
        "leaguePoints": lp,
        "wins": 10,
        "losses": 5,
    }


class FakeEnrichClient:
    """Client factice : rang par joueur configurable, masteries systématiques."""

    def __init__(self, tiers: dict[str, str] | None = None, fail_masteries: set[str] | None = None):
        self.tiers = tiers or {}
        self.fail_masteries = fail_masteries or set()
        self.ranks_fetched: list[str] = []
        self.masteries_fetched: list[str] = []

    async def get_league_entries_batch(self, puuids, platform):
        self.ranks_fetched.extend(puuids)
        return {
            p: [
                rank_entry(
                    self.tiers.get(p, "GOLD"), "II" if self.tiers.get(p, "GOLD") != "MASTER" else ""
                )
            ]
            for p in puuids
        }

    async def get_champion_masteries_batch(self, puuids, platform):
        self.masteries_fetched.extend(puuids)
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


def write_match(
    matches_dir, match_id: str, players: list[tuple[str, int]], ts: int, queue_id: int = 420
) -> None:
    """Écrit un match brut minimal. players = [(puuid, teamId), ...]."""
    match = {
        "metadata": {"matchId": match_id, "participants": [p for p, _ in players]},
        "info": {
            "gameDuration": 1800,
            "gameVersion": "14.1.523.1234",
            "queueId": queue_id,
            "gameCreation": ts,
            "participants": [
                {
                    "puuid": p,
                    "championId": 103,
                    "championName": "Ahri",
                    "teamId": team,
                    "teamPosition": "MIDDLE",
                    "win": team == 100,
                    "kills": 5,
                    "deaths": 2,
                    "assists": 7,
                    "totalMinionsKilled": 200,
                    "neutralMinionsKilled": 10,
                }
                for p, team in players
            ],
        },
    }
    with open(matches_dir / f"{match_id}.json", "w", encoding="utf-8") as f:
        json.dump(match, f)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Dossiers isolés + matchs de test :
    - M_master (ts=3000, 420) : 5 Masters blue vs 5 Masters red → qualifié
    - M_diamond (ts=2000, 420) : 5 Diamonds blue vs 5 Masters red → non qualifié
    - M_normal (ts=1000, 400) : hors cible si --queues 420
    """
    matches_dir = tmp_path / "matches"
    players_dir = tmp_path / "players"
    parquet_dir = tmp_path / "players_parquet"
    matches_dir.mkdir()

    blue_master = [(f"mb{i}", 100) for i in range(5)]
    red_master = [(f"mr{i}", 200) for i in range(5)]
    blue_diamond = [(f"db{i}", 100) for i in range(5)]
    write_match(matches_dir, "M_master", blue_master + red_master, ts=3000, queue_id=420)
    write_match(matches_dir, "M_diamond", blue_diamond + red_master, ts=2000, queue_id=420)
    write_match(
        matches_dir,
        "M_normal",
        [(f"nb{i}", 100) for i in range(5)] + [(f"nr{i}", 200) for i in range(5)],
        ts=1000,
        queue_id=400,
    )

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
        "blue_master": [p for p, _ in blue_master],
        "red_master": [p for p, _ in red_master],
        "blue_diamond": [p for p, _ in blue_diamond],
    }
    store.close()


def make_client(env) -> FakeEnrichClient:
    tiers = {p: "MASTER" for p in env["blue_master"] + env["red_master"]}
    tiers.update({p: "DIAMOND" for p in env["blue_diamond"]})
    return FakeEnrichClient(tiers=tiers)


def run_enrich(env, client, **kwargs):
    return asyncio.run(
        enrich_all(
            client,
            Platform.EUW1,
            env["store"],
            batch_size=kwargs.get("batch_size", 30),
            output_format=kwargs.get("output_format", "parquet"),
            force=kwargs.get("force", False),
            queues=kwargs.get("queues", {420}),
            min_rank_tier=kwargs.get("min_rank_tier", "MASTER"),
            ranks_only=kwargs.get("ranks_only", False),
        )
    )


# ---------------------------------------------------------------------------
# Encodage du rang (miroir pipeline)
# ---------------------------------------------------------------------------


def test_rank_score_encoding():
    """Master+ >= 2800 ; Diamond I 99 LP < 2800 ; unranked → None."""
    assert rank_score(rank_entry("MASTER", "", 0)) >= 2800
    assert rank_score(rank_entry("GRANDMASTER", "", 100)) >= 2800
    assert rank_score(rank_entry("DIAMOND", "I", 99)) == 6 * 400 + 3 * 100 + 99  # 2799
    assert rank_score(rank_entry("DIAMOND", "I", 99)) < 2800
    assert rank_score(None) is None
    assert rank_score({}) is None


def test_team_rank_mean_drops_unranked():
    """Les unranked sont exclus de la moyenne ; équipe full unranked → 0."""
    ranks_map = {
        "m1": rank_entry("MASTER", "", 0),
        "m2": rank_entry("MASTER", "", 0),
        "u1": None,  # unranked (clé présente, entrée null)
    }
    mean = team_rank_mean(["m1", "m2", "u1"], ranks_map)
    assert mean == rank_score(rank_entry("MASTER", "", 0))
    assert team_rank_mean(["u1"], ranks_map) == 0.0


# ---------------------------------------------------------------------------
# ContextWriter (inchangé dans son principe)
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
    writer = ContextWriter("json")
    ctx = make_context("M1", "A")
    writer.write_context(ctx)
    writer.write_context(ctx)
    writer.close()
    assert writer.generated == 1
    assert writer.skipped == 1
    assert (env["players_dir"] / "M1_A.json").exists()


def test_writer_parquet_parts_and_skip(env, monkeypatch):
    monkeypatch.setattr(enrich_players, "PARQUET_FLUSH_CONTEXTS", 3)
    monkeypatch.setattr(enrich_players, "PARQUET_FLUSH_INTERVAL", 9999.0)
    writer = ContextWriter("parquet")
    for i in range(5):
        writer.write_context(make_context(f"M{i % 2}", f"P{i}"))
    writer.close()
    assert writer.generated == 5
    assert len(list(env["parquet_dir"].glob("*.parquet"))) == 2

    writer2 = ContextWriter("parquet")
    for i in range(5):
        writer2.write_context(make_context(f"M{i % 2}", f"P{i}"))
    writer2.close()
    assert writer2.generated == 0
    assert writer2.skipped == 5


# ---------------------------------------------------------------------------
# enrich_all — entonnoir de bout en bout
# ---------------------------------------------------------------------------


def test_funnel_fetches_masteries_only_for_qualifying(env):
    """L'entonnoir : rangs pour tous les joueurs 420, masteries SEULEMENT pour les qualifiés."""
    client = make_client(env)
    summary = run_enrich(env, client)

    # Rangs fetchés pour les joueurs des 2 matchs 420 (pas ceux du match 400)
    fetched_ranks = set(client.ranks_fetched)
    assert set(env["blue_master"]) <= fetched_ranks
    assert set(env["blue_diamond"]) <= fetched_ranks
    assert not any(p.startswith("n") for p in fetched_ranks)  # match 400 ignoré

    # Masteries fetchées UNIQUEMENT pour les joueurs du match qualifié (M_master)
    fetched_masteries = set(client.masteries_fetched)
    assert fetched_masteries == set(env["blue_master"]) | set(env["red_master"])
    assert not (set(env["blue_diamond"]) & fetched_masteries)

    # Résumé : 2 matchs 420 ciblés, 1 qualifié, 1 généré, 1 non qualifié
    assert summary["matchs_cibles"] == 2
    assert summary["matchs_qualifies"] == 1
    assert summary["matchs_generes"] == 1
    assert summary["matchs_non_qualifies"] == 1
    assert summary["contextes_générés"] == 10  # 10 joueurs du match Master


def test_funnel_generates_only_qualifying_contexts(env):
    """Seuls les contextes du match Master+ sont générés, avec rang et mastery."""
    client = make_client(env)
    run_enrich(env, client)

    df = load_player_contexts(env["players_dir"])
    assert len(df) == 10
    assert set(df["match_id"]) == {"M_master"}
    row = df.iloc[0]
    assert row["rank_tier"] == "MASTER"
    assert row["champion_mastery_level"] == 7


def test_funnel_ranks_only_mode(env):
    """Mode diagnostic : rangs fetchés, qualification évaluée, aucune mastery, aucun contexte."""
    client = make_client(env)
    summary = run_enrich(env, client, ranks_only=True)

    assert summary["matchs_qualifies"] == 1
    assert summary["matchs_generes"] == 0
    assert summary["requetes_masteries"] == 0
    assert summary["contextes_générés"] == 0
    assert len(client.ranks_fetched) > 0
    assert len(client.masteries_fetched) == 0
    assert not list(env["parquet_dir"].glob("*.parquet"))


def test_funnel_restart_skips_already_done(env):
    """Second run : tout est en base et déjà généré → aucune requête, aucun contexte."""
    run_enrich(env, make_client(env))
    client2 = make_client(env)
    summary = run_enrich(env, client2)

    assert summary["requetes_rangs"] == 0
    assert summary["requetes_masteries"] == 0
    assert summary["contextes_générés"] == 0
    assert summary["matchs_deja_faits"] == 1
    assert len(client2.ranks_fetched) == 0
    assert len(client2.masteries_fetched) == 0


def test_funnel_failed_masteries_blocks_match_then_recovers(env):
    """Échec masteries sur un qualifié : match incomplet, récupéré au run suivant."""
    client = make_client(env)
    client.fail_masteries = {env["blue_master"][0]}
    summary = run_enrich(env, client)
    assert summary["matchs_generes"] == 0
    assert summary["matchs_incomplets"] == 1

    summary2 = run_enrich(env, make_client(env))
    assert summary2["matchs_generes"] == 1
    assert summary2["contextes_générés"] == 10


def test_funnel_no_min_rank_generates_all_targeted(env):
    """Sans --min-rank, tous les matchs ciblés sont générés (comportement large)."""
    client = make_client(env)
    summary = run_enrich(env, client, min_rank_tier=None)
    assert summary["matchs_qualifies"] == 2
    assert summary["matchs_generes"] == 2
    assert summary["contextes_générés"] == 20
