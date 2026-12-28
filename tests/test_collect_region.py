"""Tests pour la collecte multi-région from zero (passe atomique match + contexte).

Utilise un faux client async — aucune clé API ni réseau nécessaires.
Lancement : pytest tests/test_collect_region.py -v
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

try:
    from src.data_collection import enrich_players
    from src.data_collection.collect_region import (
        RegionCollector,
        SlidingWindowBudget,
        load_region_checkpoint,
    )
    from src.data_collection.enrich_players import ContextWriter
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.data_collection.riot_client import Platform
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_collection import enrich_players
    from src.data_collection.collect_region import (
        RegionCollector,
        SlidingWindowBudget,
        load_region_checkpoint,
    )
    from src.data_collection.enrich_players import ContextWriter
    from src.data_collection.enrichment_store import EnrichmentStore
    from src.data_collection.riot_client import Platform


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_match(match_id: str, puuids: list[str], queue_id: int = 420) -> dict:
    """Match minimal valide pour build_context (10 participants)."""
    participants = []
    for i, puuid in enumerate(puuids):
        participants.append(
            {
                "puuid": puuid,
                "championId": 100 + i,
                "championName": f"Champ{i}",
                "teamId": 100 if i < 5 else 200,
                "teamPosition": "TOP",
                "win": i < 5,
                "kills": 1,
                "deaths": 2,
                "assists": 3,
                "totalMinionsKilled": 100,
                "neutralMinionsKilled": 10,
                "goldEarned": 5000,
                "totalDamageDealtToChampions": 10000,
                "visionScore": 20,
            }
        )
    return {
        "metadata": {"matchId": match_id},
        "info": {
            "queueId": queue_id,
            "gameDuration": 1800,
            "gameVersion": "14.1.1",
            "gameCreation": 1700000000000,
            "participants": participants,
        },
    }


def make_rank_entry(puuid: str, tier: str = "IRON") -> dict:
    return {
        "queueType": "RANKED_SOLO_5x5",
        "tier": tier,
        "rank": "II",
        "puuid": puuid,
        "leaguePoints": 50,
        "wins": 10,
        "losses": 5,
    }


def make_masteries(champion_id: int = 100) -> list[dict]:
    return [
        {
            "championId": champion_id,
            "championLevel": 7,
            "championPoints": 12345,
            "lastPlayTime": 1700000000000,
        }
    ]


class FakeClient:
    """Client async factice avec journal d'appels."""

    def __init__(
        self,
        matches: dict[str, dict | None],
        ids_by_puuid: dict[str, list[str] | None],
        ranks: dict[str, list | None],
        masteries: dict[str, list | None],
        ladder: list[dict] | None = None,
    ):
        self.matches = matches
        self.ids_by_puuid = ids_by_puuid
        self.ranks = ranks
        self.masteries = masteries
        self.ladder = ladder or []
        self.requested_match_ids: list[str] = []
        self.calls = {"ids": 0, "matches": 0, "ranks": 0, "masteries": 0, "ladder": 0}
        self.ids_start_time: list[int | None] = []

    async def get_match_ids_batch(self, puuids, platform=None, count=100, queue=None,
                                  start_time=None, end_time=None):
        self.calls["ids"] += len(puuids)
        self.ids_start_time.append(start_time)
        return {p: self.ids_by_puuid.get(p, []) for p in puuids}

    async def get_matches_batch(self, match_ids, platform=None):
        self.calls["matches"] += len(match_ids)
        self.requested_match_ids.extend(match_ids)
        return {m: self.matches.get(m) for m in match_ids}

    async def get_league_entries_batch(self, puuids, platform=None):
        self.calls["ranks"] += len(puuids)
        return {p: self.ranks.get(p, []) for p in puuids}

    async def get_champion_masteries_batch(self, puuids, platform=None):
        self.calls["masteries"] += len(puuids)
        return {p: self.masteries.get(p, []) for p in puuids}

    async def get_league_ladder_entries(self, queue, tier, division, page=1, platform=None):
        self.calls["ladder"] += 1
        return self.ladder if page == 1 else []


def make_collector(
    tmp_path: Path,
    client: FakeClient,
    monkeypatch: pytest.MonkeyPatch,
    platform: Platform = Platform.NA1,
    cluster_budget: SlidingWindowBudget | None = None,
    max_match_age_hours: float | None = None,
) -> tuple[RegionCollector, EnrichmentStore, ContextWriter]:
    """Collecteur câblé sur des répertoires temporaires."""
    parquet_dir = tmp_path / "parquet"
    monkeypatch.setattr(enrich_players, "PLAYERS_PARQUET_DIR", parquet_dir)
    store = EnrichmentStore(tmp_path / "enrichment.db")
    writer = ContextWriter("parquet", flush_interval=0.05)
    platform_budget = SlidingWindowBudget(max_requests=10000, window_seconds=1.0)
    if cluster_budget is None:
        cluster_budget = SlidingWindowBudget(max_requests=10000, window_seconds=1.0)
    collector = RegionCollector(
        client,  # type: ignore[arg-type]
        platform,
        store,
        writer,
        platform_budget,
        cluster_budget,
        queue_ids={420},
        matches_dir=tmp_path / "matches",
        checkpoint_path=tmp_path / "checkpoint.json",
        match_batch_size=10,
        summoner_batch_size=10,
        max_match_age_hours=max_match_age_hours,
    )
    return collector, store, writer


def read_parquet_rows(parquet_dir: Path) -> list[dict]:
    import pandas as pd

    rows = []
    for f in sorted(parquet_dir.glob("*.parquet")):
        rows.extend(pd.read_parquet(f).to_dict("records"))
    return rows


# ---------------------------------------------------------------------------
# SlidingWindowBudget
# ---------------------------------------------------------------------------


def test_budget_laisse_passer_jusqua_la_limite():
    async def scenario() -> None:
        budget = SlidingWindowBudget(max_requests=3, window_seconds=10.0)
        start = time.monotonic()
        for _ in range(3):
            await budget.acquire(1)
        assert time.monotonic() - start < 1.0

    asyncio.run(scenario())


def test_budget_bloque_au_dela_de_la_limite():
    async def scenario() -> None:
        budget = SlidingWindowBudget(max_requests=2, window_seconds=0.2)
        await budget.acquire(1)
        await budget.acquire(1)
        start = time.monotonic()
        await budget.acquire(1)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.1, f"budget non bloquant ({elapsed:.3f}s)"

    asyncio.run(scenario())


def test_budget_acquire_multi_tokens():
    async def scenario() -> None:
        budget = SlidingWindowBudget(max_requests=2, window_seconds=0.2)
        await budget.acquire(2)  # consomme tout le budget d'un coup
        start = time.monotonic()
        await budget.acquire(1)  # doit attendre la fin de la fenêtre
        elapsed = time.monotonic() - start
        assert elapsed >= 0.1, f"multi-token non bloquant ({elapsed:.3f}s)"
        # Garde-fou : demander plus que le max est refusé
        with pytest.raises(ValueError):
            await budget.acquire(3)

    asyncio.run(scenario())


def test_budget_instances_independantes():
    async def scenario() -> None:
        b1 = SlidingWindowBudget(max_requests=1, window_seconds=10.0)
        b2 = SlidingWindowBudget(max_requests=1, window_seconds=10.0)
        await b1.acquire(1)  # sature b1
        start = time.monotonic()
        await b2.acquire(1)  # b2 reste disponible
        assert time.monotonic() - start < 1.0

    asyncio.run(scenario())


def test_budget_parametres_invalides():
    with pytest.raises(ValueError):
        SlidingWindowBudget(max_requests=0, window_seconds=1.0)
    with pytest.raises(ValueError):
        SlidingWindowBudget(max_requests=1, window_seconds=0.0)


def test_budget_cluster_partage_entre_regions_du_meme_cluster(tmp_path, monkeypatch):
    """Deux régions d'un même cluster partagent le budget du hôte cluster.

    EUW1 et EUN1 routent Match-V5 via le même hôte ``europe`` : leurs
    requêtes Match-V5 doivent consommer le MÊME budget (sinon saturation
    du bucket cluster et rafales de 429).
    """
    shared_cluster_budget = SlidingWindowBudget(max_requests=2, window_seconds=0.3)
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("EUW1_100", puuids)
    client = FakeClient(
        matches={"EUW1_100": match},
        ids_by_puuid={"seed": ["EUW1_100"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    c1, _, _ = make_collector(
        tmp_path / "r1", client, monkeypatch,
        platform=Platform.EUW1, cluster_budget=shared_cluster_budget,
    )
    c2, _, _ = make_collector(
        tmp_path / "r2", client, monkeypatch,
        platform=Platform.EUN1, cluster_budget=shared_cluster_budget,
    )

    async def scenario() -> None:
        await c1.cluster_budget.acquire(2)  # EUW1 sature le budget cluster partagé
        start = time.monotonic()
        await c2.cluster_budget.acquire(1)  # EUN1 doit attendre (même hôte)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.2, f"budget cluster non partagé ({elapsed:.3f}s)"

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# RegionCollector — passe atomique
# ---------------------------------------------------------------------------


def test_passe_atomique_match_complet_du_premier_coup(tmp_path, monkeypatch):
    """Un match est complet (JSON + 10 contextes) dès sa première passe."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_001", puuids)
    client = FakeClient(
        matches={"NA1_001": match},
        ids_by_puuid={"seed": ["NA1_001"]},
        ranks={p: [make_rank_entry(p, tier="IRON")] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, store, writer = make_collector(tmp_path, client, monkeypatch)

    async def scenario() -> dict:
        return await collector.run(["seed"], max_matches=1)

    summary = asyncio.run(scenario())
    writer.close()

    # JSON brut sauvegardé
    assert (tmp_path / "matches" / "NA1_001.json").exists()
    # 10 contextes générés immédiatement
    rows = read_parquet_rows(tmp_path / "parquet")
    assert len(rows) == 10
    assert {r["match_id"] for r in rows} == {"NA1_001"}
    # Rangs et masteries en base pour les 10 joueurs
    assert store.count_ranks() == 10
    assert store.count_masteries() == 10
    # Checkpoint : match sorti des pendings (contextes flushés sur disque)
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["total_matches"] == 1
    assert cp["pending_contexts"] == {}
    assert summary["matches_completed"] == 1


def test_pas_de_filtre_de_rang(tmp_path, monkeypatch):
    """Les matchs de joueurs IRON sont retenus (filtre de rang abandonné)."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_002", puuids)
    client = FakeClient(
        matches={"NA1_002": match},
        ids_by_puuid={"seed": ["NA1_002"]},
        ranks={p: [make_rank_entry(p, tier="IRON")] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=1))
    writer.close()

    rows = read_parquet_rows(tmp_path / "parquet")
    assert len(rows) == 10
    assert all(r["rank_tier"] == "IRON" for r in rows)


def test_match_incomplet_reste_pending_puis_retente(tmp_path, monkeypatch):
    """Un fetch en échec laisse le match en pending ; retente après correction."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_003", puuids)
    masteries = {p: make_masteries(100 + i) for i, p in enumerate(puuids)}
    masteries["p0"] = None  # échec de fetch pour p0
    client = FakeClient(
        matches={"NA1_003": match},
        ids_by_puuid={"seed": ["NA1_003"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries=masteries,
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=1))

    # Match collecté mais contextes non générés → reste dans les pendings
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["total_matches"] == 1
    assert list(cp["pending_contexts"].keys()) == ["NA1_003"]

    # Correction : p0 a désormais ses masteries → retente
    client.masteries["p0"] = make_masteries(100)
    asyncio.run(collector.retry_pending_contexts())
    writer.close()

    rows = read_parquet_rows(tmp_path / "parquet")
    assert len(rows) == 10
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["pending_contexts"] == {}


def test_reprise_sur_checkpoint_sans_refetch(tmp_path, monkeypatch):
    """Un second run ne re-télécharge pas les matchs déjà sur disque."""
    puuids = [f"p{i}" for i in range(10)]
    m1 = make_match("NA1_010", puuids)
    m2 = make_match("NA1_011", puuids)
    client = FakeClient(
        matches={"NA1_010": m1, "NA1_011": m2},
        ids_by_puuid={"seed": ["NA1_010"], "p1": ["NA1_010", "NA1_011"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=1))
    writer.close()
    assert set(client.requested_match_ids) == {"NA1_010"}

    # Second run : nouveau collecteur, même checkpoint et même disque
    client2 = FakeClient(
        matches={"NA1_010": m1, "NA1_011": m2},
        ids_by_puuid={"seed": ["NA1_010"], "p1": ["NA1_010", "NA1_011"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector2, _store2, writer2 = make_collector(tmp_path, client2, monkeypatch)
    asyncio.run(collector2.run(["seed"], max_matches=2))
    writer2.close()

    # NA1_010 n'a pas été re-téléchargé (déjà sur disque), NA1_011 si
    assert "NA1_010" not in client2.requested_match_ids
    assert "NA1_011" in client2.requested_match_ids
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["total_matches"] == 2


def test_seed_from_ladder(tmp_path, monkeypatch):
    """Le seeding from zero via la ladder fonctionne sans joueur connu."""
    client = FakeClient(
        matches={},
        ids_by_puuid={},
        ranks={},
        masteries={},
        ladder=[{"puuid": "ladder1"}, {"puuid": "ladder2"}],
    )
    collector, _store, _writer = make_collector(tmp_path, client, monkeypatch)

    async def scenario() -> list[str]:
        return await collector.seed_from_ladder("DIAMOND", "I", pages=3)

    seeds = asyncio.run(scenario())
    assert seeds == ["ladder1", "ladder2"]
    assert client.calls["ladder"] == 2  # page 1 pleine, page 2 vide → stop


def test_match_hors_file_cible_ignore(tmp_path, monkeypatch):
    """Un match d'une autre file n'est ni sauvegardé ni enrichi."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_020", puuids, queue_id=400)  # Normal Draft
    client = FakeClient(
        matches={"NA1_020": match},
        ids_by_puuid={"seed": ["NA1_020"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=5))
    writer.close()

    assert not (tmp_path / "matches" / "NA1_020.json").exists()
    assert read_parquet_rows(tmp_path / "parquet") == []
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["total_matches"] == 0
    assert "NA1_020" in cp["processed_match_ids"]  # marqué traité, pas re-tenté


def test_bfs_empile_les_participants(tmp_path, monkeypatch):
    """Les participants d'un match kolekté rejoignent la file BFS."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_030", puuids)
    client = FakeClient(
        matches={"NA1_030": match},
        ids_by_puuid={"seed": ["NA1_030"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=1))
    writer.close()

    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    # Les 10 participants sont en file pour la suite de l'exploration
    assert set(cp["summoner_queue"]) == set(puuids)


def test_echec_ids_remise_en_file(tmp_path, monkeypatch):
    """Un summoner dont la requête d'IDs échoue est remis en file."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_040", puuids)
    client = FakeClient(
        matches={"NA1_040": match},
        ids_by_puuid={"seed": None, "p1": ["NA1_040"]},  # seed échoue
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)

    async def scenario() -> None:
        # seed échoue 3 fois → abandonné pour ce run, sans boucle infinie
        await collector.run(["seed"], max_matches=1)

    asyncio.run(scenario())
    writer.close()
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["total_matches"] == 0
    assert "seed" not in cp["processed_summoner_puuids"]


def test_kill_sans_flush_ne_perd_pas_les_contextes(tmp_path, monkeypatch):
    """Anti-perte : un kill avant le flush parquet laisse le match en pending.

    Simule un kill : le match est collecté et ses contextes générés dans le
    buffer, mais le process est « tué » avant tout flush (writer non closed,
    nouveau writer au « redémarrage » qui ne voit rien sur disque).
    """
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_050", puuids)
    client = FakeClient(
        matches={"NA1_050": match},
        ids_by_puuid={"seed": ["NA1_050"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)

    async def scenario() -> None:
        # Collecte SANS run() : pas de flush final forcé
        await collector.process_match_chunk(["NA1_050"])
        collector._checkpoint_save(force_flush=False)  # buffer < intervalle → pas de flush

    asyncio.run(scenario())
    # « Kill » : on abandonne le writer avec son buffer non flushé
    assert read_parquet_rows(tmp_path / "parquet") == []  # rien sur disque
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert list(cp["pending_contexts"].keys()) == ["NA1_050"]  # toujours pending

    # « Redémarrage » : nouveau collecteur + nouveau writer (disque vide)
    collector2, _store2, writer2 = make_collector(tmp_path, client, monkeypatch)
    assert list(collector2.state["pending_contexts"].keys()) == ["NA1_050"]
    asyncio.run(collector2.retry_pending_contexts())
    writer2.close()

    rows = read_parquet_rows(tmp_path / "parquet")
    assert len(rows) == 10  # contextes régénérés après le kill
    cp = load_region_checkpoint(tmp_path / "checkpoint.json")
    assert cp["pending_contexts"] == {}


def test_filtre_age_match_passe_start_time(tmp_path, monkeypatch):
    """Avec max_match_age_hours=24, la requête d'IDs reçoit un startTime
    glissant ≈ maintenant - 24 h (fenêtre recalculée à chaque batch)."""
    import time

    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_050", puuids)
    client = FakeClient(
        matches={"NA1_050": match},
        ids_by_puuid={"seed": ["NA1_050"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(
        tmp_path, client, monkeypatch, max_match_age_hours=24
    )
    before = int(time.time())
    asyncio.run(collector.run(["seed"], max_matches=1))
    after = int(time.time())
    writer.close()

    assert client.ids_start_time, "start_time devrait être passé à get_match_ids_batch"
    for st in client.ids_start_time:
        assert st is not None
        # startTime ≈ now - 24h, tolérant le temps d'exécution du test
        assert before - 24 * 3600 - 60 <= st <= after - 24 * 3600 + 60


def test_sans_filtre_age_start_time_none(tmp_path, monkeypatch):
    """Sans max_match_age_hours, aucun startTime n'est passé (backfill historique)."""
    puuids = [f"p{i}" for i in range(10)]
    match = make_match("NA1_051", puuids)
    client = FakeClient(
        matches={"NA1_051": match},
        ids_by_puuid={"seed": ["NA1_051"]},
        ranks={p: [make_rank_entry(p)] for p in puuids},
        masteries={p: make_masteries(100 + i) for i, p in enumerate(puuids)},
    )
    collector, _store, writer = make_collector(tmp_path, client, monkeypatch)
    asyncio.run(collector.run(["seed"], max_matches=1))
    writer.close()

    assert client.ids_start_time
    assert all(st is None for st in client.ids_start_time)
