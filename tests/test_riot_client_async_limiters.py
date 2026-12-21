"""Tests pour le rate limiting multi-buckets du client async Riot.

Vérifie que chaque bucket Riot (plateforme pour le routing plateforme,
cluster pour le routing régional) a son propre limiter indépendant,
et que les plateformes SEA valides sont correctement déclarées.
Aucune clé API ni réseau nécessaires.
Lancement : pytest tests/test_riot_client_async_limiters.py -v
"""

from __future__ import annotations

import asyncio
import time

try:
    from src.data_collection.riot_client import (
        PLATFORM_TO_CLUSTER,
        Platform,
        RegionalCluster,
    )
    from src.data_collection.riot_client_async import (
        AsyncRateLimiter,
        AsyncRiotAPIClient,
        bucket_key_for_url,
    )
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_collection.riot_client import (
        PLATFORM_TO_CLUSTER,
        Platform,
        RegionalCluster,
    )
    from src.data_collection.riot_client_async import (
        AsyncRateLimiter,
        AsyncRiotAPIClient,
        bucket_key_for_url,
    )


# ---------------------------------------------------------------------------
# Plateformes SEA (correction SEA1)
# ---------------------------------------------------------------------------


def test_sea1_n_est_pas_une_plateforme_valide():
    """'sea1' n'est pas une valeur de routing Riot valide."""
    values = {p.value for p in Platform}
    assert "sea1" not in values


def test_plateformes_sea_reelles_declarees():
    """Les 5 plateformes SEA (ex-Garena) existent et mappent sur le cluster SEA."""
    for name in ("PH2", "SG2", "TH2", "TW2", "VN2"):
        platform = Platform[name]
        assert PLATFORM_TO_CLUSTER[platform] == RegionalCluster.SEA


def test_toutes_les_plateformes_ont_un_cluster():
    """Anti-régression : chaque plateforme doit être couverte par le mapping."""
    for platform in Platform:
        assert platform in PLATFORM_TO_CLUSTER, f"{platform.name} sans cluster"


def test_oc1_route_vers_sea():
    """Régression : OC1 route vers le cluster SEA (vérifié empiriquement par
    sonde match-v5 by-puuid), pas AMERICAS comme le.mapping documenté."""
    assert PLATFORM_TO_CLUSTER[Platform.OC1] == RegionalCluster.SEA


# ---------------------------------------------------------------------------
# Clé de bucket déduite de l'URL
# ---------------------------------------------------------------------------


def test_bucket_key_plateforme():
    url = "https://euw1.api.riotgames.com/lol/league/v4/entries/by-puuid/abc"
    assert bucket_key_for_url(url) == "euw1"


def test_bucket_key_cluster_regional():
    url = "https://europe.api.riotgames.com/lol/match/v5/matches/EUW1_123"
    assert bucket_key_for_url(url) == "europe"


def test_bucket_key_distingue_plateforme_et_cluster():
    """EUW1 (plateforme) et europe (cluster) sont des buckets distincts."""
    platform_url = "https://euw1.api.riotgames.com/lol/summoner/v4/summoners/by-puuid/abc"
    regional_url = "https://europe.api.riotgames.com/lol/match/v5/matches/EUW1_123"
    assert bucket_key_for_url(platform_url) != bucket_key_for_url(regional_url)


# ---------------------------------------------------------------------------
# Limiters indépendants par bucket
# ---------------------------------------------------------------------------


def test_limiters_independants_par_bucket():
    """Saturer le bucket EUW1 ne doit pas bloquer le bucket NA1."""

    async def scenario() -> None:
        client = AsyncRiotAPIClient(
            api_key="RGAPI-test", rate_limit_requests=2, rate_limit_window=0.2
        )
        limiter_euw1 = await client._get_limiter("euw1")
        limiter_na1 = await client._get_limiter("na1")
        assert limiter_euw1 is not limiter_na1

        # Sature le bucket EUW1 (2 requêtes dans la fenêtre)
        await limiter_euw1.wait_if_needed()
        await limiter_euw1.wait_if_needed()

        # Le bucket NA1 doit rester immédiatement disponible
        start = time.monotonic()
        await limiter_na1.wait_if_needed()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1, f"bucket NA1 bloqué à tort ({elapsed:.3f}s)"

    asyncio.run(scenario())


def test_meme_bucket_est_bloquant():
    """Anti-régression : un même bucket saturé doit bien ralentir."""

    async def scenario() -> None:
        limiter = AsyncRateLimiter(max_requests=2, window_seconds=0.2)
        await limiter.wait_if_needed()
        await limiter.wait_if_needed()
        start = time.monotonic()
        await limiter.wait_if_needed()  # 3e requête : doit attendre
        elapsed = time.monotonic() - start
        assert elapsed >= 0.1, f"bucket non bloquant ({elapsed:.3f}s)"

    asyncio.run(scenario())


def test_get_limiter_reutilise_le_meme_instance():
    """Deux appels sur le même bucket retournent le même limiter."""

    async def scenario() -> None:
        client = AsyncRiotAPIClient(api_key="RGAPI-test")
        l1 = await client._get_limiter("euw1")
        l2 = await client._get_limiter("euw1")
        assert l1 is l2
        # Le bucket de la plateforme par défaut est l'attribut historique
        assert l1 is client.rate_limiter

    asyncio.run(scenario())


def test_update_headers_ne_touche_que_le_bucket_concerne():
    """Un header Riot reçu sur EUW1 ne modifie pas la limite de NA1."""

    async def scenario() -> None:
        client = AsyncRiotAPIClient(
            api_key="RGAPI-test", rate_limit_requests=20, rate_limit_window=1.0
        )
        limiter_euw1 = await client._get_limiter("euw1")
        limiter_na1 = await client._get_limiter("na1")

        limiter_euw1.update_from_headers({"X-App-Rate-Limit": "10:1,100:120"})

        assert limiter_euw1.max_requests == 10
        assert limiter_na1.max_requests == 20

    asyncio.run(scenario())


def test_hard_cap_jamais_depasse_par_les_headers():
    """Le plafond constructeur (marge sous les 20 req/s Riot) est respecté.

    Régression : à 20 req/s pile, le décalage de fenêtre client/serveur
    déclenchait des 429 en rafale ; l'orchestrateur tourne à 12 req/s.
    """

    async def scenario() -> None:
        client = AsyncRiotAPIClient(api_key="RGAPI-test", rate_limit_requests=12)
        limiter = await client._get_limiter("euw1")

        limiter.update_from_headers({"X-App-Rate-Limit": "100:120,20:1"})
        assert limiter.max_requests == 12, "le header ne doit pas dépasser le cap"

        # Un header plus strict que le cap reste appliqué
        limiter.update_from_headers({"X-App-Rate-Limit": "10:1,100:120"})
        assert limiter.max_requests == 10

    asyncio.run(scenario())


def test_client_cree_un_limiter_par_hote_de_requete():
    """Le client dérive bien le bucket depuis l'URL de chaque endpoint."""

    async def scenario() -> None:
        client = AsyncRiotAPIClient(api_key="RGAPI-test", platform=Platform.EUW1)
        # Simule les buckets rencontrés par les endpoints principaux
        keys = {
            bucket_key_for_url(client._platform_url(Platform.EUW1) + "/lol/league/v4/x"),
            bucket_key_for_url(client._platform_url(Platform.NA1) + "/lol/league/v4/x"),
            bucket_key_for_url(
                client._regional_url(RegionalCluster.EUROPE) + "/lol/match/v5/matches/y"
            ),
            bucket_key_for_url(
                client._regional_url(RegionalCluster.AMERICAS) + "/lol/match/v5/matches/y"
            ),
        }
        assert keys == {"euw1", "na1", "europe", "americas"}
        for key in keys:
            await client._get_limiter(key)
        assert set(client._limiters.keys()) == {"euw1", "na1", "europe", "americas"}

    asyncio.run(scenario())
