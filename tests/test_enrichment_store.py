"""Tests unitaires pour le store d'enrichissement SQLite (optims collecte).

Aucune clé API nécessaire : le store est testé sur des fichiers temporaires.
Lancement : pytest tests/test_enrichment_store.py -v
"""

from __future__ import annotations

import json

import pytest

try:
    from src.data_collection.enrichment_store import EnrichmentStore
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_collection.enrichment_store import EnrichmentStore


@pytest.fixture
def store(tmp_path):
    """Store SQLite dans un dossier temporaire."""
    s = EnrichmentStore(tmp_path / "enrichment.db")
    yield s
    s.close()


def test_set_and_get_rank(store):
    """Un rang enregistré est relu à l'identique."""
    entry = {"queueType": "RANKED_SOLO_5x5", "tier": "GOLD", "rank": "II", "leaguePoints": 42}
    store.set_rank("puuid-1", entry)
    store.commit()

    found, data = store.get_rank("puuid-1")
    assert found is True
    assert data == entry


def test_rank_unranked_vs_absent(store):
    """Un joueur unranked (entrée None) est distingué d'un joueur absent."""
    store.set_rank("puuid-unranked", None)
    store.commit()

    found, data = store.get_rank("puuid-unranked")
    assert found is True
    assert data is None

    found, data = store.get_rank("puuid-absent")
    assert found is False
    assert data is None


def test_set_masteries_compacts_fields(store):
    """Seuls les champs utiles sont stockés, indexés par championId."""
    masteries = [
        {
            "championId": 103,
            "championLevel": 7,
            "championPoints": 250000,
            "lastPlayTime": 1700000000000,
            "tokensEarned": 4,  # champ non conservé
            "chestGranted": True,  # champ non conservé
        }
    ]
    store.set_masteries("puuid-1", masteries)
    store.commit()

    found, data = store.get_masteries("puuid-1")
    assert found is True
    assert set(data.keys()) == {"103"}
    assert data["103"] == {
        "championLevel": 7,
        "championPoints": 250000,
        "lastPlayTime": 1700000000000,
    }


def test_get_all_ranks(store):
    """get_all_ranks charge tout, y compris les entrées None (unranked)."""
    store.set_rank("p1", {"tier": "GOLD"})
    store.set_rank("p2", None)
    store.commit()

    ranks = store.get_all_ranks()
    assert ranks == {"p1": {"tier": "GOLD"}, "p2": None}


def test_enriched_puuids(store):
    """enriched_puuids retourne les deux ensembles indépendamment."""
    store.set_rank("p1", {"tier": "GOLD"})
    store.set_masteries("p2", [{"championId": 1, "championLevel": 5}])
    store.commit()

    ranks, masteries = store.enriched_puuids()
    assert ranks == {"p1"}
    assert masteries == {"p2"}


def test_persistence_across_reopen(tmp_path):
    """Les données survivent à la fermeture/réouverture du store."""
    db_path = tmp_path / "enrichment.db"
    with EnrichmentStore(db_path) as s:
        s.set_rank("p1", {"tier": "DIAMOND"})
        s.set_masteries("p1", [{"championId": 64, "championLevel": 3}])
        s.commit()

    with EnrichmentStore(db_path) as s2:
        found, rank = s2.get_rank("p1")
        assert found and rank == {"tier": "DIAMOND"}
        found, masteries = s2.get_masteries("p1")
        assert found and masteries["64"]["championLevel"] == 3
        assert s2.count_ranks() == 1
        assert s2.count_masteries() == 1


def test_migrate_from_legacy_cache(tmp_path, store):
    """La migration importe l'ancien format (DTO complets indexés par championId)."""
    legacy = {
        "ranks": {
            "p1": {"queueType": "RANKED_SOLO_5x5", "tier": "GOLD", "rank": "I", "leaguePoints": 10},
            "p2": None,
        },
        "masteries": {
            "p1": {
                "103": {
                    "championId": 103,
                    "championLevel": 7,
                    "championPoints": 1000,
                    "lastPlayTime": 123,
                    "tokensEarned": 2,
                },
            }
        },
    }
    legacy_path = tmp_path / "enrichment_cache.json"
    with open(legacy_path, "w", encoding="utf-8") as f:
        json.dump(legacy, f)

    migrated = store.migrate_from_legacy_cache(legacy_path)
    assert migrated == 2

    found, rank = store.get_rank("p1")
    assert found and rank["tier"] == "GOLD"
    found, rank = store.get_rank("p2")
    assert found and rank is None  # unranked migré comme présent

    found, masteries = store.get_masteries("p1")
    assert found
    # Compacté pendant la migration : tokensEarned a disparu
    assert masteries["103"] == {
        "championLevel": 7,
        "championPoints": 1000,
        "lastPlayTime": 123,
    }


def test_migration_only_once(tmp_path, store):
    """Le drapeau meta empêche une seconde migration."""
    legacy_path = tmp_path / "enrichment_cache.json"
    with open(legacy_path, "w", encoding="utf-8") as f:
        json.dump({"ranks": {"p1": {"tier": "GOLD"}}, "masteries": {}}, f)

    assert store.migrate_from_legacy_cache(legacy_path) == 1
    # Deuxième appel : skip grâce au drapeau, même si le fichier existe toujours
    assert store.migrate_from_legacy_cache(legacy_path) == 0
    assert store.count_ranks() == 1


def test_migration_without_legacy_file(tmp_path, store):
    """Sans fichier legacy, la migration est un no-op marqué comme fait."""
    assert store.migrate_from_legacy_cache(tmp_path / "inexistant.json") == 0
    assert store.meta_get("legacy_migrated") == "no_file"


# ---------------------------------------------------------------------------
# Migration tolérante aux fichiers corrompus/tronqués
# ---------------------------------------------------------------------------


def _make_legacy_text() -> str:
    """Construit un cache legacy au format json.dump(indent=2)."""
    legacy = {
        "ranks": {
            f"p{i}": {
                "queueType": "RANKED_SOLO_5x5",
                "tier": "GOLD",
                "rank": "II",
                "leaguePoints": 10,
                "wins": 5,
                "losses": 3,
            }
            for i in range(5)
        },
        "masteries": {
            f"p{i}": {
                "103": {
                    "championId": 103,
                    "championLevel": 7,
                    "championPoints": 1000,
                    "lastPlayTime": 123,
                }
            }
            for i in range(5)
        },
    }
    return json.dumps(legacy, indent=2)


def test_migration_truncated_in_masteries_recovers_prefix(tmp_path, store):
    """Fichier tronqué dans « masteries » : préfixe valide récupéré, pas de crash."""
    text = _make_legacy_text()
    masteries_start = text.find('"masteries"')
    # Coupe au milieu de l'entrée du 3e joueur de la section masteries
    cut = text.find('"p3"', masteries_start) + 10
    cache = tmp_path / "enrichment_cache.json"
    with open(cache, "w", encoding="utf-8") as f:
        f.write(text[:cut])

    migrated = store.migrate_from_legacy_cache(cache)
    assert migrated == 5  # tous les rangs récupérés
    # p0, p1 et p2 sont complets avant la coupure (qui tombe dans l'entrée p3)
    assert store.count_masteries() == 3
    found, masteries = store.get_masteries("p2")
    assert found and masteries["103"]["championLevel"] == 7
    assert store.meta_get("legacy_migrated") == "done"


def test_migration_truncated_in_ranks_degrades_gracefully(tmp_path, store):
    """Fichier tronqué dans « ranks » : rangs partiels récupérés, masteries absentes."""
    text = _make_legacy_text()
    cut = text.find('"p3"') + 5  # première occurrence = section ranks
    cache = tmp_path / "enrichment_cache.json"
    with open(cache, "w", encoding="utf-8") as f:
        f.write(text[:cut])

    migrated = store.migrate_from_legacy_cache(cache)
    assert migrated >= 1  # au moins les rangs complets avant la coupure
    assert store.count_masteries() == 0
    assert store.meta_get("legacy_migrated") == "partial_ranks_only"


def test_migration_garbage_file_skips_gracefully(tmp_path, store):
    """Fichier illisible dès le premier octet : migration ignorée, pas de crash."""
    cache = tmp_path / "enrichment_cache.json"
    with open(cache, "w", encoding="utf-8") as f:
        f.write("ceci n'est pas du json {{{")

    assert store.migrate_from_legacy_cache(cache) == 0
    assert store.meta_get("legacy_migrated") == "unreadable"
    assert store.count_ranks() == 0
