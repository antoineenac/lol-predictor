"""Tests pour les optimisations de collect_fast (sets, dédup, BFS bornée, filtre queue).

Utilise un faux client async — aucune clé API ni réseau nécessaires.
Lancement : pytest tests/test_collect_fast_optims.py -v
"""

from __future__ import annotations

import asyncio
import json

import pytest

try:
    from src.data_collection import collect_fast
    from src.data_collection.collect_fast import FastCollector
    from src.data_collection.riot_client import Platform
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_collection import collect_fast
    from src.data_collection.collect_fast import FastCollector
    from src.data_collection.riot_client import Platform


# ---------------------------------------------------------------------------
# Faux client async
# ---------------------------------------------------------------------------


def make_match(match_id: str, participant_puuids: list[str], queue_id: int = 420) -> dict:
    """Construit un match minimal au format API."""
    return {
        "metadata": {"matchId": match_id, "participants": participant_puuids},
        "info": {
            "queueId": queue_id,
            "gameDuration": 1800,
            "participants": [
                {"puuid": p, "championId": 1, "teamId": 100} for p in participant_puuids
            ],
        },
    }


class FakeClient:
    """Client factice : ids déterministes, matchs synthétiques."""

    def __init__(self, fail_puuids: set[str] | None = None):
        self.fail_puuids = fail_puuids or set()
        self.ids_calls: list[dict] = []

    async def get_match_ids_batch(self, puuids, platform, count=100, queue=None):
        self.ids_calls.append({"puuids": list(puuids), "queue": queue})
        result = {}
        for p in puuids:
            if p in self.fail_puuids:
                result[p] = None  # erreur transitoire
            else:
                suffix = f"-q{queue}" if queue else ""
                result[p] = [f"match-{p}{suffix}"]
        return result

    async def get_matches_batch(self, match_ids, platform):
        return {
            mid: make_match(mid, [f"participant-of-{mid}-a", f"participant-of-{mid}-b"])
            for mid in match_ids
        }


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Redirige checkpoint et données brutes vers des dossiers temporaires."""
    monkeypatch.setattr(collect_fast, "CHECKPOINT_FILE", tmp_path / "checkpoint_fast.json")
    monkeypatch.setattr(collect_fast, "DATA_RAW_DIR", tmp_path / "raw")
    return tmp_path


# ---------------------------------------------------------------------------
# Checkpoint : sets sérialisés en listes, roundtrip complet
# ---------------------------------------------------------------------------


def test_checkpoint_roundtrip_with_sets(isolated_dirs):
    """save_checkpoint sérialise les sets ; load_checkpoint relit des listes."""
    tmp_path = isolated_dirs
    state = {
        "processed_match_ids": {"m2", "m1"},
        "failed_match_ids": set(),
        "summoner_queue": ["p1", "p2"],
        "processed_summoner_puuids": {"p9"},
        "total_matches": 2,
    }
    collect_fast.save_checkpoint(state)

    # Fichier compact (pas d'indent) et atomique (pas de .tmp restant)
    raw_text = (tmp_path / "checkpoint_fast.json").read_text(encoding="utf-8")
    assert "\n" not in raw_text
    assert not (tmp_path / "checkpoint_fast.tmp").exists()

    raw = collect_fast.load_checkpoint()
    assert set(raw["processed_match_ids"]) == {"m1", "m2"}
    assert raw["summoner_queue"] == ["p1", "p2"]
    assert set(raw["processed_summoner_puuids"]) == {"p9"}
    assert raw["total_matches"] == 2


def test_collector_loads_checkpoint_into_sets(isolated_dirs):
    """Le collecteur convertit les listes du checkpoint en sets en mémoire."""
    tmp_path = isolated_dirs
    with open(tmp_path / "checkpoint_fast.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "processed_match_ids": ["m1", "m2"],
                "summoner_queue": ["p1"],
                "processed_summoner_puuids": ["p0"],
                "total_matches": 2,
                "failed_match_ids": [],
            },
            f,
        )

    collector = FastCollector(client=FakeClient(), platform=Platform.EUW1)
    assert collector.state["processed_match_ids"] == {"m1", "m2"}
    assert isinstance(collector.state["processed_match_ids"], set)
    assert collector.state["processed_summoner_puuids"] == {"p0"}
    assert collector._queued == {"p1"}


# ---------------------------------------------------------------------------
# Filtre de queue côté API
# ---------------------------------------------------------------------------


def test_fetch_match_ids_passes_queue_filter_single_queue(isolated_dirs):
    """Mono-file : le filtre est passé côté API (1 requête filtrée)."""
    client = FakeClient()
    collector = FastCollector(client=client, platform=Platform.EUW1, queue_ids={420})

    ids = asyncio.run(collector._fetch_match_ids(["p1", "p2"]))

    assert len(client.ids_calls) == 1
    assert client.ids_calls[0]["queue"] == 420
    assert sorted(ids) == ["match-p1-q420", "match-p2-q420"]


def test_fetch_match_ids_multi_queue_uses_unfiltered_call(isolated_dirs):
    """Files multiples : une requête non filtrée (comportement historique).

    L'API n'accepte qu'un seul paramètre queue ; fan-out par file coûterait
    plus de quota que le filtrage client économisé.
    """
    client = FakeClient()
    collector = FastCollector(client=client, platform=Platform.EUW1, queue_ids={420, 440})

    ids = asyncio.run(collector._fetch_match_ids(["p1"]))

    assert len(client.ids_calls) == 1
    assert client.ids_calls[0]["queue"] is None
    assert ids == ["match-p1"]


def test_fetch_match_ids_no_filter_when_queue_ids_none(isolated_dirs):
    """Sans queue_ids, une seule requête sans filtre de file."""
    client = FakeClient()
    collector = FastCollector(client=client, platform=Platform.EUW1, queue_ids=None)

    ids = asyncio.run(collector._fetch_match_ids(["p1"]))

    assert len(client.ids_calls) == 1
    assert client.ids_calls[0]["queue"] is None
    assert ids == ["match-p1"]


def test_fetch_error_not_marked_processed(isolated_dirs):
    """Un summoner en erreur n'est pas marqué comme requêté (retry possible)."""
    client = FakeClient(fail_puuids={"p-ko"})
    collector = FastCollector(client=client, platform=Platform.EUW1)
    collector.state["processed_summoner_puuids"].update({"p-ok", "p-ko"})

    asyncio.run(collector._fetch_match_ids(["p-ok", "p-ko"]))

    assert "p-ok" in collector.state["processed_summoner_puuids"]
    assert "p-ko" not in collector.state["processed_summoner_puuids"]


# ---------------------------------------------------------------------------
# BFS bornée + dédup persistante (run complet sur faux client)
# ---------------------------------------------------------------------------


def test_run_caps_queue_and_dedups_summoners(isolated_dirs):
    """run() : file bornée, summoners jamais requêtés deux fois, checkpoint écrit."""
    client = FakeClient()
    collector = FastCollector(
        client=client,
        platform=Platform.EUW1,
        queue_ids={420},
        batch_size=2,
        max_queue_size=3,
        checkpoint_interval=0.0,  # sauvegarde à chaque chunk pour le test
    )

    asyncio.run(collector.run(seed_puuids=["seed-a", "seed-b"], max_matches=10))

    # Chaque match collecte 2 PUUIDs candidats ; la file ne dépasse pas 3
    assert len(collector.state["summoner_queue"]) <= 3
    # Les seeds ont été requêtés et marqués comme tels
    assert {"seed-a", "seed-b"} <= collector.state["processed_summoner_puuids"]
    # Aucun summoner requêté deux fois
    queried = [p for call in client.ids_calls for p in call["puuids"]]
    assert len(queried) == len(set(queried))
    # Checkpoint persisté et rechargeable
    raw = collect_fast.load_checkpoint()
    assert raw["total_matches"] == collector.state["total_matches"]
    assert set(raw["processed_summoner_puuids"]) == collector.state["processed_summoner_puuids"]


def test_load_seed_file(tmp_path):
    """load_seed_file : 1 PUUID par ligne, commentaires et lignes vides ignorés."""
    seed_file = tmp_path / "seeds.txt"
    seed_file.write_text("# commentaire\npuuid-1\n\npuuid-2\n  \npuuid-3\n", encoding="utf-8")
    assert collect_fast.load_seed_file(seed_file) == ["puuid-1", "puuid-2", "puuid-3"]


def test_run_excludes_already_processed_summoners(isolated_dirs):
    """Un PUUID déjà requêté dans un run précédent n'est pas requêté à nouveau."""
    tmp_path = isolated_dirs
    with open(tmp_path / "checkpoint_fast.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "processed_match_ids": [],
                "summoner_queue": ["old-puuid"],
                "processed_summoner_puuids": ["old-puuid"],
                "total_matches": 0,
                "failed_match_ids": [],
            },
            f,
        )

    client = FakeClient()
    collector = FastCollector(client=client, platform=Platform.EUW1, batch_size=2)
    asyncio.run(collector.run(seed_puuids=["old-puuid", "new-puuid"], max_matches=1))

    queried = [p for call in client.ids_calls for p in call["puuids"]]
    assert "old-puuid" not in queried
    assert "new-puuid" in queried
