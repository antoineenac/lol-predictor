"""Client API Riot Games asynchrone avec aiohttp pour requêtes parallèles.

Différences avec riot_client.py (synchrone) :
- Requêtes concurrentes via aiohttp (plusieurs requêtes en vol simultanément)
- Rate limiting PAR BUCKET Riot : les limites sont appliquées par clé API et
  par région — chaque plateforme (League-V4, Champion-Mastery-V4, Summoner-V4)
  et chaque cluster régional (Match-V5, Account-V1) a son propre bucket
  indépendant. Un limiter par bucket (clé = hôte de l'URL) permet d'exploiter
  le parallélisme multi-région.
- Retry exponentiel sur 429/5xx
- Même gestion d'erreurs typées

Usage:
    async with AsyncRiotAPIClient(api_key="RGAPI-...") as client:
        match = await client.get_match("EUW1_1234567890")
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions typées (réutilise celles du client synchrone)
# ---------------------------------------------------------------------------

from .riot_client import (
    ForbiddenError,
    NotFoundError,
    Platform,
    RateLimitError,
    RegionalCluster,
    RiotAPIError,
    ServerError,
    PLATFORM_TO_CLUSTER,
)

# ---------------------------------------------------------------------------
# Rate Limiter async par bucket
# ---------------------------------------------------------------------------


@dataclass
class AsyncRateLimiter:
    """Rate limiter async basé sur une fenêtre glissante.

    Thread-safe pour usage concurrent : utilise un asyncio.Lock.

    Attributes:
        hard_cap: Plafond absolu de req/s (valeur du constructeur client).
            ``update_from_headers`` ne peut jamais dépasser ce plafond — cela
            permet à l'appelant de garder une MARGE sous la limite Riot
            (ex. 12 req/s au lieu de 20) pour absorber le décalage de fenêtre
            entre le limiter glissant client et la fenêtre côté Riot.
    """

    max_requests: int = 20
    window_seconds: float = 1.0
    hard_cap: Optional[int] = None
    _timestamps: list[float] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def wait_if_needed(self) -> None:
        """Bloque si nécessaire pour respecter la limite de débit."""
        async with self._lock:
            now = time.monotonic()
            self._timestamps = [t for t in self._timestamps if now - t < self.window_seconds]

            if len(self._timestamps) >= self.max_requests:
                oldest = min(self._timestamps)
                sleep_time = self.window_seconds - (now - oldest) + 0.05
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                now = time.monotonic()
                self._timestamps = [t for t in self._timestamps if now - t < self.window_seconds]

            self._timestamps.append(now)

    def update_from_headers(self, headers: dict[str, str]) -> None:
        """Ajuste la limite depuis les headers de réponse Riot.

        Utilise uniquement la fenêtre courte (≤2s) pour le débit instantané.
        Les fenêtres longues sont gérées par le retry sur 429.
        """
        best_ratio: Optional[float] = None
        for header_name in ("X-App-Rate-Limit", "X-Method-Rate-Limit"):
            raw = headers.get(header_name, "")
            if not raw:
                continue
            for segment in raw.split(","):
                try:
                    count, window = segment.strip().split(":")
                    window_f = float(window)
                    if window_f > 2.0:
                        continue
                    ratio = int(count) / window_f
                    if best_ratio is None or ratio < best_ratio:
                        best_ratio = ratio
                except (ValueError, ZeroDivisionError):
                    continue

        if best_ratio is not None:
            cap = self.hard_cap if self.hard_cap is not None else 20
            new_max = int(max(10, min(cap, best_ratio)))
            if new_max != self.max_requests:
                logger.info(f"Rate limit ajusté: {new_max} req/s (header Riot)")
                self.max_requests = new_max
                self.window_seconds = 1.0


def bucket_key_for_url(url: str) -> str:
    """Clé de bucket rate-limit déduite de l'hôte de l'URL.

    Les rate limits Riot s'appliquent par clé API ET par région : chaque
    plateforme (routing plateforme : League-V4, Champion-Mastery-V4,
    Summoner-V4) et chaque cluster régional (routing régional : Match-V5,
    Account-V1) possède son propre bucket indépendant. L'hôte de l'URL
    identifie exactement ce bucket (ex: ``euw1`` vs ``europe``),
    ce qui permet d'exploiter le parallélisme multi-région.
    """
    host = url.split("://", 1)[1]
    return host.split(".api.riotgames.com", 1)[0]


# ---------------------------------------------------------------------------
# Client async principal
# ---------------------------------------------------------------------------


class AsyncRiotAPIClient:
    """Client asynchrone pour l'API Riot Games avec requêtes parallèles.

    Example:
        >>> async with AsyncRiotAPIClient(api_key="RGAPI-...") as client:
        ...     match = await client.get_match("EUW1_1234567890")
    """

    BASE_URL_TEMPLATE = "https://{host}.api.riotgames.com"

    def __init__(
        self,
        api_key: Optional[str] = None,
        platform: Platform = Platform.EUW1,
        max_retries: int = 3,
        base_delay: float = 1.0,
        rate_limit_requests: int = 20,
        rate_limit_window: float = 1.0,
        timeout: float = 10.0,
        max_concurrent: int = 10,
    ):
        self.api_key = api_key or os.getenv("RIOT_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Clé API manquante. Fournis api_key=... ou définis RIOT_API_KEY dans .env"
            )

        self.platform = platform
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.timeout = timeout
        self.max_concurrent = max_concurrent
        # Un limiter par bucket Riot (clé = hôte de l'URL : plateforme ou
        # cluster régional). self.rate_limiter reste le limiter du bucket de
        # la plateforme par défaut (compatibilité) ; les autres buckets sont
        # créés à la demande dans _get_limiter. hard_cap = rate_limit_requests
        # : update_from_headers ne dépassera jamais ce plafond (marge possible
        # sous la limite Riot de 20 req/s).
        self.rate_limiter = AsyncRateLimiter(
            rate_limit_requests, rate_limit_window, hard_cap=rate_limit_requests
        )
        self._limiter_params = (rate_limit_requests, rate_limit_window, rate_limit_requests)
        self._limiters: dict[str, AsyncRateLimiter] = {platform.value: self.rate_limiter}
        self._limiters_lock = asyncio.Lock()
        self._session: Optional[aiohttp.ClientSession] = None
        self._semaphore = asyncio.Semaphore(max_concurrent)

        logger.info(
            f"AsyncRiotAPIClient initialisé (platform={platform.value}, max_concurrent={max_concurrent})"
        )

    async def __aenter__(self) -> "AsyncRiotAPIClient":
        connector = aiohttp.TCPConnector(limit=self.max_concurrent * 2)
        self._session = aiohttp.ClientSession(
            connector=connector,
            headers={"X-Riot-Token": self.api_key},
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._session:
            await self._session.close()

    # ------------------------------------------------------------------
    # Construction d'URLs
    # ------------------------------------------------------------------

    def _platform_url(self, platform: Platform) -> str:
        return self.BASE_URL_TEMPLATE.format(host=platform.value)

    def _regional_url(self, cluster: RegionalCluster) -> str:
        return self.BASE_URL_TEMPLATE.format(host=cluster.value)

    def _cluster_for_platform(self, platform: Platform) -> RegionalCluster:
        return PLATFORM_TO_CLUSTER.get(platform, RegionalCluster.EUROPE)

    async def _get_limiter(self, bucket_key: str) -> AsyncRateLimiter:
        """Retourne le limiter du bucket donné, en le créant si besoin."""
        async with self._limiters_lock:
            limiter = self._limiters.get(bucket_key)
            if limiter is None:
                limiter = AsyncRateLimiter(*self._limiter_params)
                self._limiters[bucket_key] = limiter
                logger.info(f"Nouveau bucket rate-limit: {bucket_key}")
            return limiter

    # ------------------------------------------------------------------
    # Requête HTTP async avec retry
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        url: str,
        params: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Effectue une requête HTTP async avec rate limiting et retry."""
        if not self._session:
            raise RuntimeError("Client non initialisé — utilise async with")

        limiter = await self._get_limiter(bucket_key_for_url(url))
        last_exception: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            retry_sleep: Optional[float] = None
            # Sémaphore AVANT limiter : la réservation de débit n'a lieu
            # qu'une fois un slot libre, donc l'envoi suit immédiatement
            # l'autorisation. Sans cela, les requêtes autorisées s'accumulent
            # dans la file du sémaphore et partent en rafale à la libération
            # (décalage allowance→envoi qui dépassait la fenêtre 20:1 Riot).
            async with self._semaphore:
                await limiter.wait_if_needed()
                try:
                    async with self._session.request(
                        method=method,
                        url=url,
                        params=params,
                    ) as response:
                        limiter.update_from_headers(dict(response.headers))

                        if response.status == 200:
                            return await response.json()

                        if response.status == 403:
                            raise ForbiddenError(
                                "Clé API invalide ou expirée. Vérifie RIOT_API_KEY dans .env",
                                status_code=403,
                            )

                        if response.status == 404:
                            text = await response.text()
                            raise NotFoundError(
                                f"Ressource introuvable: {url}",
                                status_code=404,
                            )

                        if response.status == 429:
                            retry_after = float(
                                response.headers.get("Retry-After", self.base_delay)
                            )
                            last_exception = RateLimitError(
                                f"Rate limit dépassé (429). Retry-After: {retry_after}s",
                                status_code=429,
                            )
                            if attempt < self.max_retries:
                                retry_sleep = self._retry_delay(attempt, retry_after)
                                app_count = response.headers.get("X-App-Rate-Limit-Count", "?")
                                method_count = response.headers.get(
                                    "X-Method-Rate-Limit-Count", "?"
                                )
                                logger.warning(
                                    f"429 sur {url} (app_count={app_count}, "
                                    f"method_count={method_count}), retry "
                                    f"{attempt + 1}/{self.max_retries} dans {retry_sleep:.1f}s"
                                )
                            else:
                                raise last_exception

                        elif 500 <= response.status < 600:
                            last_exception = ServerError(
                                f"Erreur serveur Riot ({response.status})",
                                status_code=response.status,
                            )
                            if attempt < self.max_retries:
                                retry_sleep = self._retry_delay(attempt)
                                logger.warning(
                                    f"Erreur {response.status}, retry "
                                    f"{attempt + 1}/{self.max_retries} dans {retry_sleep:.1f}s"
                                )
                            else:
                                raise last_exception

                        else:
                            text = await response.text()
                            raise RiotAPIError(
                                f"Erreur API {response.status}: {text[:200]}",
                                status_code=response.status,
                            )

                except asyncio.TimeoutError:
                    last_exception = RiotAPIError(f"Timeout après {self.timeout}s sur {url}")
                    if attempt < self.max_retries:
                        retry_sleep = self._retry_delay(attempt)
                    else:
                        raise last_exception

                except aiohttp.ClientError as e:
                    last_exception = RiotAPIError(f"Erreur connexion: {e}")
                    if attempt < self.max_retries:
                        retry_sleep = self._retry_delay(attempt)
                    else:
                        raise last_exception

            # Sleep de retry HORS sémaphore : ne pas monopoliser un slot
            # pendant l'attente (le jitter désynchronise les retries).
            if retry_sleep is not None:
                await asyncio.sleep(retry_sleep)

        raise last_exception or RiotAPIError("Erreur inconnue")

    def _retry_delay(self, attempt: int, retry_after: float = 0.0) -> float:
        """Délai de retry exponentiel avec jitter additif (0-1 s)."""
        base = max(retry_after, self.base_delay * (2**attempt))
        return base + random.uniform(0.0, 1.0)

    async def _get(self, url: str, params: Optional[dict[str, Any]] = None) -> Any:
        return await self._request("GET", url, params=params)

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    async def get_puuid_by_riot_id(
        self,
        riot_id: str,
        platform: Optional[Platform] = None,
    ) -> str:
        """Résout "Pseudo#TAG" → PUUID via Account-V1."""
        if "#" not in riot_id:
            raise ValueError(f"Riot ID invalide (format attendu: Pseudo#TAG): {riot_id}")
        platform = platform or self.platform
        cluster = self._cluster_for_platform(platform)
        game_name, tag_line = riot_id.rsplit("#", 1)
        url = (
            f"{self._regional_url(cluster)}/riot/account/v1/accounts/"
            f"by-riot-id/{game_name}/{tag_line}"
        )
        account = await self._get(url)
        return account["puuid"]

    async def get_summoner_by_puuid(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> dict[str, Any]:
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/summoner/v4/summoners/by-puuid/{puuid}"
        return await self._get(url)

    async def get_league_entries(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> list[dict[str, Any]]:
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/league/v4/entries/by-puuid/{puuid}"
        return await self._get(url)

    async def get_league_ladder_entries(
        self,
        queue: str,
        tier: str,
        division: str,
        page: int = 1,
        platform: Optional[Platform] = None,
    ) -> list[dict[str, Any]]:
        """Entrées de la ladder League-V4 par file/tier/division (seeding from zero).

        Permet de démarrer une collecte sur une région sans connaître aucun
        joueur : ex. queue="RANKED_SOLO_5x5", tier="DIAMOND", division="I".
        Réponse paginée (~205 entrées par page).
        """
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/league/v4/entries/{queue}/{tier}/{division}"
        return await self._get(url, params={"page": page})

    async def get_champion_masteries(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> list[dict[str, Any]]:
        platform = platform or self.platform
        url = (
            f"{self._platform_url(platform)}/lol/champion-mastery/v4/"
            f"champion-masteries/by-puuid/{puuid}"
        )
        return await self._get(url)

    async def get_match(self, match_id: str, platform: Optional[Platform] = None) -> dict[str, Any]:
        platform = platform or self.platform
        cluster = self._cluster_for_platform(platform)
        url = f"{self._regional_url(cluster)}/lol/match/v5/matches/{match_id}"
        return await self._get(url)

    async def get_match_ids_by_puuid(
        self,
        puuid: str,
        platform: Optional[Platform] = None,
        start: int = 0,
        count: int = 100,
        queue: Optional[int] = None,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> list[str]:
        platform = platform or self.platform
        cluster = self._cluster_for_platform(platform)
        url = f"{self._regional_url(cluster)}/lol/match/v5/matches/by-puuid/{puuid}/ids"

        params: dict[str, Any] = {"start": start, "count": min(count, 100)}
        if queue is not None:
            params["queue"] = queue
        if start_time is not None:
            params["startTime"] = start_time
        if end_time is not None:
            params["endTime"] = end_time

        return await self._get(url, params=params)

    # ------------------------------------------------------------------
    # Batch helpers — requêtes parallèles
    # ------------------------------------------------------------------

    async def get_matches_batch(
        self,
        match_ids: list[str],
        platform: Optional[Platform] = None,
    ) -> dict[str, Optional[dict[str, Any]]]:
        """Récupère plusieurs matchs en parallèle.

        Returns:
            Dict match_id -> données du match (ou None si erreur).
        """

        async def fetch_one(mid: str) -> tuple[str, Optional[dict]]:
            try:
                data = await self.get_match(mid, platform)
                return (mid, data)
            except Exception as e:
                logger.warning(f"Erreur sur match {mid}: {e}")
                return (mid, None)

        results = await asyncio.gather(*[fetch_one(mid) for mid in match_ids])
        return dict(results)

    async def get_match_ids_batch(
        self,
        puuids: list[str],
        platform: Optional[Platform] = None,
        count: int = 100,
        queue: Optional[int] = None,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> dict[str, Optional[list[str]]]:
        """Récupère les IDs de matchs pour plusieurs joueurs en parallèle.

        Args:
            queue: Filtre de file passé côté API (ex: 420 pour ranked soloQ).
                Évite de télécharger des matchs hors cible.
            start_time / end_time: Fenêtre temporelle (epoch secondes) passée
                côté API (startTime/endTime) — ex. ne collecter que les matchs
                des dernières 24 h.

        Returns:
            Dict puuid -> liste d'IDs, ou None si la requête a échoué
            (distinguable d'une liste vide = joueur sans match).
        """

        async def fetch_one(puuid: str) -> tuple[str, Optional[list[str]]]:
            try:
                ids = await self.get_match_ids_by_puuid(
                    puuid, platform, count=count, queue=queue,
                    start_time=start_time, end_time=end_time,
                )
                return (puuid, ids)
            except Exception as e:
                logger.warning(f"Erreur IDs pour {puuid[:8]}: {e}")
                return (puuid, None)

        results = await asyncio.gather(*[fetch_one(p) for p in puuids])
        return dict(results)

    async def get_league_entries_batch(
        self,
        puuids: list[str],
        platform: Optional[Platform] = None,
    ) -> dict[str, Optional[list[dict]]]:
        """Récupère les rangs pour plusieurs joueurs en parallèle."""

        async def fetch_one(puuid: str) -> tuple[str, Optional[list]]:
            try:
                entries = await self.get_league_entries(puuid, platform)
                return (puuid, entries)
            except Exception as e:
                logger.warning(f"Erreur rang pour {puuid[:8]}: {e}")
                return (puuid, None)

        results = await asyncio.gather(*[fetch_one(p) for p in puuids])
        return dict(results)

    async def get_champion_masteries_batch(
        self,
        puuids: list[str],
        platform: Optional[Platform] = None,
    ) -> dict[str, Optional[list[dict]]]:
        """Récupère toutes les masteries pour plusieurs joueurs en parallèle."""

        async def fetch_one(puuid: str) -> tuple[str, Optional[list]]:
            try:
                masteries = await self.get_champion_masteries(puuid, platform)
                return (puuid, masteries)
            except Exception as e:
                logger.warning(f"Erreur mastery pour {puuid[:8]}: {e}")
                return (puuid, None)

        results = await asyncio.gather(*[fetch_one(p) for p in puuids])
        return dict(results)
