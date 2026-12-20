"""Tests de bout en bout : génération des contextes (JSON/parquet) puis chargement.

Couvre enrich_players._generate_json / _generate_parquet et
context_io.load_player_contexts (fusion + dédoublonnage), sur des dossiers
temporaires — aucune clé API ni réseau nécessaires.
"""

from __future__ import annotations

import json

import pytest

try:
    from src.data_collection import enrich_players
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.feature_engineering.context_io import load_player_contexts
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_collection import enrich_players
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.feature_engineering.context_io import load_player_contexts


# ---------------------------------------------------------------------------
# Fixtures : 2 matchs synthétiques + store peuplé
# ---------------------------------------------------------------------------


def write_match(matches_dir, match_id: str, puuids: list[str]) -> None:
    """Écrit un match brut minimal au format API."""
    match = {
        "metadata": {"matchId": match_id, "participants": puuids},
        "info": {
            "gameDuration": 1800,
            "gameVersion": "14.1.523.1234",
            "queueId": 420,
            "gameCreation": 1700000000000,
            "participants": [
                {
                    "puuid": p,
                    "championId": 103,
                    "championName": "Ahri",
                    "teamId": 100,
                    "teamPosition": "MIDDLE",
                    "win": True,
                    "kills": 5,
                    "deaths": 2,
                    "assists": 7,
                    "totalMinionsKilled": 200,
                    "neutralMinionsKilled": 10,
                }
                for p in puuids
            ],
        },
    }
    with open(matches_dir / f"{match_id}.json", "w", encoding="utf-8") as f:
        json.dump(match, f)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Dossiers isolés + store peuplé pour 2 joueurs."""
    matches_dir = tmp_path / "matches"
    players_dir = tmp_path / "players"
    parquet_dir = tmp_path / "players_parquet"
    matches_dir.mkdir()

    write_match(matches_dir, "M1", ["p1", "p2"])
    write_match(matches_dir, "M2", ["p1", "p3"])

    monkeypatch.setattr(enrich_players, "MATCHES_DIR", matches_dir)
    monkeypatch.setattr(enrich_players, "PLAYERS_DIR", players_dir)
    monkeypatch.setattr(enrich_players, "PLAYERS_PARQUET_DIR", parquet_dir)

    store = EnrichmentStore(tmp_path / "enrichment.db")
    store.set_rank(
        "p1",
        {
            "queueType": "RANKED_SOLO_5x5",
            "tier": "GOLD",
            "rank": "II",
            "leaguePoints": 42,
            "wins": 50,
            "losses": 40,
        },
    )
    store.set_rank("p2", None)  # unranked
    store.set_masteries(
        "p1",
        [
            {
                "championId": 103,
                "championLevel": 7,
                "championPoints": 250000,
                "lastPlayTime": 1700000000000,
            }
        ],
    )
    store.set_masteries("p2", [])
    store.set_masteries("p3", [])
    store.commit()

    yield {
        "tmp_path": tmp_path,
        "matches_dir": matches_dir,
        "players_dir": players_dir,
        "parquet_dir": parquet_dir,
        "store": store,
    }
    store.close()


def make_gen_args(env):
    """Prépare (ranks_map, masteries_lru) comme le fait enrich_all."""
    ranks_map = env["store"].get_all_ranks()
    lru = enrich_players.MasteryLRU(env["store"])
    return ranks_map, lru


# ---------------------------------------------------------------------------
# Génération JSON
# ---------------------------------------------------------------------------


def test_generate_json_creates_contexts(env):
    """Un fichier JSON par (match, joueur), avec rang et mastery du store."""
    ranks_map, lru = make_gen_args(env)
    generated = enrich_players._generate_json(ranks_map, lru, force=False)

    assert generated == 4  # 2 matchs x 2 joueurs
    files = sorted(env["players_dir"].glob("*.json"))
    assert len(files) == 4

    with open(env["players_dir"] / "M1_p1.json", encoding="utf-8") as f:
        ctx = json.load(f)
    assert ctx["rank_tier"] == "GOLD"
    assert ctx["rank_lp"] == 42
    assert ctx["champion_mastery_level"] == 7
    assert ctx["champion_mastery_points"] == 250000
    assert ctx["cs"] == 210
    assert ctx["patch_version"] == "14.1"

    # p2 est unranked : rang None mais contexte quand même généré
    with open(env["players_dir"] / "M1_p2.json", encoding="utf-8") as f:
        ctx = json.load(f)
    assert ctx["rank_tier"] is None


def test_generate_json_is_incremental(env):
    """Sans --force, les contextes existants sont skippés."""
    ranks_map, lru = make_gen_args(env)
    assert enrich_players._generate_json(ranks_map, lru, force=False) == 4
    assert enrich_players._generate_json(ranks_map, lru, force=False) == 0
    assert enrich_players._generate_json(ranks_map, lru, force=True) == 4


# ---------------------------------------------------------------------------
# Génération parquet + chargement fusionné
# ---------------------------------------------------------------------------


def test_generate_parquet_then_load(env):
    """Les parts parquet sont écrites puis relues par context_io."""
    ranks_map, lru = make_gen_args(env)
    generated = enrich_players._generate_parquet(ranks_map, lru, force=False)
    assert generated == 4

    parts = list(env["parquet_dir"].glob("*.parquet"))
    assert len(parts) == 1

    df = load_player_contexts(env["players_dir"])
    assert len(df) == 4
    row = df[(df["match_id"] == "M1") & (df["puuid"] == "p1")].iloc[0]
    assert row["rank_tier"] == "GOLD"
    assert row["champion_mastery_level"] == 7


def test_parquet_generation_is_incremental(env):
    """Les paires (match, joueur) déjà en parquet sont skippées."""
    ranks_map, lru = make_gen_args(env)
    assert enrich_players._generate_parquet(ranks_map, lru, force=False) == 4
    assert enrich_players._generate_parquet(ranks_map, lru, force=False) == 0


def test_load_merges_parquet_and_json_with_dedup(env):
    """context_io fusionne parquet + JSON et dédoublonne sur (match_id, puuid)."""
    ranks_map, lru = make_gen_args(env)
    enrich_players._generate_parquet(ranks_map, lru, force=False)
    enrich_players._generate_json(ranks_map, lru, force=False)

    # 4 contexts parquet + 4 JSON identiques -> 4 après dédoublonnage
    df = load_player_contexts(env["players_dir"])
    assert len(df) == 4
    assert df[["match_id", "puuid"]].drop_duplicates().shape[0] == 4


def test_load_raises_when_empty(tmp_path):
    """ValueError si aucune source ne contient de contextes."""
    with pytest.raises(ValueError):
        load_player_contexts(tmp_path / "players", tmp_path / "players_parquet")
