"""Client API Riot Games avec rate limiting et retry automatique.

Gère :
- Rate limiting (20 req/s en dev, configurable)
- Retry exponentiel sur erreurs 429 (rate limit) et 5xx (serveur)
- Erreurs typées pour faciliter le debugging
- Support des clusters régionaux (europe, americas, asia, sea)
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions typées
# ---------------------------------------------------------------------------

class RiotAPIError(Exception):
    """Erreur de base pour l'API Riot."""

    def __init__(self, message: str, status_code: Optional[int] = None, response: Optional[dict] = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response or {}


class RateLimitError(RiotAPIError):
    """Erreur 429 — rate limit dépassé."""


class NotFoundError(RiotAPIError):
    """Erreur 404 — ressource introuvable."""


class ForbiddenError(RiotAPIError):
    """Erreur 403 — clé API invalide ou expirée."""


class ServerError(RiotAPIError):
    """Erreur 5xx — problème côté Riot."""


# ---------------------------------------------------------------------------
# Configuration régionale
# ---------------------------------------------------------------------------

class Platform(Enum):
    """Plateformes disponibles (routing par plateforme)."""

    EUW1 = "euw1"
    EUN1 = "eun1"
    NA1 = "na1"
    KR = "kr"
    BR1 = "br1"
    JP1 = "jp1"
    LA1 = "la1"
    LA2 = "la2"
    OC1 = "oc1"
    TR1 = "tr1"
    RU = "ru"
    # Plateformes SEA (ex-Garena, ajoutées en jan 2023) — "sea1" n'est PAS
    # une valeur de routing Riot valide.
    PH2 = "ph2"
    SG2 = "sg2"
    TH2 = "th2"
    TW2 = "tw2"
    VN2 = "vn2"


class RegionalCluster(Enum):
    """Clusters régionaux (routing pour Match-V5)."""

    EUROPE = "europe"
    AMERICAS = "americas"
    ASIA = "asia"
    SEA = "sea"


# Mapping plateforme -> cluster régional (routing Match-V5 / Account-V1).
# Vérifié empiriquement par sonde (match-v5 by-puuid d'un seed de chaque
# plateforme interrogé sur les 4 clusters) : OC1 route vers SEA et non
# AMERICAS contrairement au mapping documenté. PH2 et TH2 n'ont pas de host
# DNS résolvable (plateformes injoignables — l'orchestrateur les écarte au
# pre-flight DNS).
PLATFORM_TO_CLUSTER: dict[Platform, RegionalCluster] = {
    Platform.EUW1: RegionalCluster.EUROPE,
    Platform.EUN1: RegionalCluster.EUROPE,
    Platform.TR1: RegionalCluster.EUROPE,
    Platform.RU: RegionalCluster.EUROPE,
    Platform.NA1: RegionalCluster.AMERICAS,
    Platform.BR1: RegionalCluster.AMERICAS,
    Platform.LA1: RegionalCluster.AMERICAS,
    Platform.LA2: RegionalCluster.AMERICAS,
    Platform.OC1: RegionalCluster.SEA,
    Platform.KR: RegionalCluster.ASIA,
    Platform.JP1: RegionalCluster.ASIA,
    Platform.PH2: RegionalCluster.SEA,
    Platform.SG2: RegionalCluster.SEA,
    Platform.TH2: RegionalCluster.SEA,
    Platform.TW2: RegionalCluster.SEA,
    Platform.VN2: RegionalCluster.SEA,
}


# ---------------------------------------------------------------------------
# Rate Limiter
# ---------------------------------------------------------------------------

@dataclass
class RateLimiter:
    """Rate limiter simple basé sur une fenêtre glissante.

    Attributes:
        max_requests: Nombre max de requêtes par fenêtre.
        window_seconds: Durée de la fenêtre en secondes.
    """

    max_requests: int = 10
    window_seconds: float = 1.0
    _timestamps: list[float] = field(default_factory=list)

    def wait_if_needed(self) -> None:
        """Bloque si nécessaire pour respecter la limite de débit."""
        now = time.monotonic()
        # Nettoie les timestamps hors fenêtre
        self._timestamps = [t for t in self._timestamps if now - t < self.window_seconds]

        if len(self._timestamps) >= self.max_requests:
            oldest = min(self._timestamps)
            sleep_time = self.window_seconds - (now - oldest) + 0.05  # marge de sécurité
            if sleep_time > 0:
                logger.debug(f"Rate limit atteint, sleep {sleep_time:.2f}s")
                time.sleep(sleep_time)
            now = time.monotonic()
            self._timestamps = [t for t in self._timestamps if now - t < self.window_seconds]

        self._timestamps.append(now)

    def update_from_headers(self, headers: dict[str, str]) -> None:
        """Ajuste la limite depuis les headers de réponse Riot.

        Riot envoie des limites au format "20:1,100:120" (requêtes:secondes).
        On utilise uniquement la fenêtre la plus courte (1s) pour fixer le
        débit instantané, en ignorant les fenêtres longues (ex: 100:120) qui
        sont gérées par le retry sur 429. Plancher à 10 req/s pour exploiter
        le burst autorisé par les clés dev.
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
                    # Ignore les fenêtres > 2s : elles sont gérées par le retry 429
                    if window_f > 2.0:
                        continue
                    ratio = int(count) / window_f
                    if best_ratio is None or ratio < best_ratio:
                        best_ratio = ratio
                except (ValueError, ZeroDivisionError):
                    continue

        if best_ratio is not None:
            # Plancher à 10 req/s, plafond à 20 req/s (limite dev standard).
            new_max = int(max(10, min(20, best_ratio)))
            if new_max != self.max_requests:
                logger.info(f"Rate limit ajusté: {new_max} req/s (header Riot)")
                self.max_requests = new_max
                self.window_seconds = 1.0


# ---------------------------------------------------------------------------
# Client principal
# ---------------------------------------------------------------------------

class RiotAPIClient:
    """Client pour l'API Riot Games.

    Example:
        >>> client = RiotAPIClient(api_key="RGAPI-...")
        >>> match = client.get_match("EUW1_1234567890")
        >>> summoner = client.get_summoner_by_puuid("puuid-xxx", Platform.EUW1)
    """

    BASE_URL_TEMPLATE = "https://{host}.api.riotgames.com"

    def __init__(
        self,
        api_key: Optional[str] = None,
        platform: Platform = Platform.EUW1,
        max_retries: int = 3,
        base_delay: float = 1.0,
        rate_limit_requests: int = 10,
        rate_limit_window: float = 1.0,
        timeout: float = 10.0,
    ):
        """Initialise le client API.

        Args:
            api_key: Clé API Riot. Si None, lit la variable d'environnement RIOT_API_KEY.
            platform: Plateforme par défaut pour les endpoints plateforme-spécifiques.
            max_retries: Nombre max de retries sur erreurs retryables.
            base_delay: Délai de base pour le backoff exponentiel (secondes).
            rate_limit_requests: Nombre max de requêtes par fenêtre (défaut: 20).
            rate_limit_window: Durée de la fenêtre de rate limiting (défaut: 1s).
            timeout: Timeout des requêtes HTTP (défaut: 10s).

        Raises:
            ValueError: Si aucune clé API n'est fournie et que RIOT_API_KEY n'est pas définie.
        """
        self.api_key = api_key or os.getenv("RIOT_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Clé API manquante. Fournis api_key=... ou définis RIOT_API_KEY dans .env"
            )

        self.platform = platform
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.timeout = timeout
        self.rate_limiter = RateLimiter(rate_limit_requests, rate_limit_window)

        # Session HTTP réutilisable avec connection pooling
        self._session = requests.Session()
        self._session.headers.update({"X-Riot-Token": self.api_key})
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
        self._session.mount("https://", adapter)

        logger.info(f"RiotAPIClient initialisé (platform={platform.value})")

    # ------------------------------------------------------------------
    # Construction d'URLs
    # ------------------------------------------------------------------

    def _platform_url(self, platform: Platform) -> str:
        """Construit l'URL de base pour une plateforme."""
        return self.BASE_URL_TEMPLATE.format(host=platform.value)

    def _regional_url(self, cluster: RegionalCluster) -> str:
        """Construit l'URL de base pour un cluster régional."""
        return self.BASE_URL_TEMPLATE.format(host=cluster.value)

    def _cluster_for_platform(self, platform: Platform) -> RegionalCluster:
        """Retourne le cluster régional associé à une plateforme."""
        return PLATFORM_TO_CLUSTER.get(platform, RegionalCluster.EUROPE)

    # ------------------------------------------------------------------
    # Requête HTTP avec retry
    # ------------------------------------------------------------------

    def _request(
        self,
        method: str,
        url: str,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Effectue une requête HTTP avec rate limiting et retry.

        Args:
            method: Méthode HTTP (GET, POST...).
            url: URL complète de la requête.
            params: Paramètres de query string optionnels.

        Returns:
            Réponse JSON parsée en dictionnaire.

        Raises:
            ForbiddenError: Clé API invalide (403).
            NotFoundError: Ressource introuvable (404).
            RateLimitError: Rate limit dépassé après tous les retries (429).
            ServerError: Erreur serveur Riot après tous les retries (5xx).
            RiotAPIError: Autre erreur API.
        """
        last_exception: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            # Rate limiting avant chaque requête
            self.rate_limiter.wait_if_needed()

            try:
                response = self._session.request(
                    method=method,
                    url=url,
                    params=params,
                    timeout=self.timeout,
                )

                # Ajuste le rate limiter depuis les headers
                self.rate_limiter.update_from_headers(dict(response.headers))

                # Gestion des codes de statut
                if response.status_code == 200:
                    return response.json()

                if response.status_code == 403:
                    raise ForbiddenError(
                        "Clé API invalide ou expirée. Vérifie RIOT_API_KEY dans .env",
                        status_code=403,
                    )

                if response.status_code == 404:
                    raise NotFoundError(
                        f"Ressource introuvable: {url}",
                        status_code=404,
                        response=response.json() if response.content else {},
                    )

                if response.status_code == 429:
                    retry_after = float(response.headers.get("Retry-After", self.base_delay))
                    last_exception = RateLimitError(
                        f"Rate limit dépassé (429). Retry-After: {retry_after}s",
                        status_code=429,
                    )
                    if attempt < self.max_retries:
                        sleep_time = max(retry_after, self.base_delay * (2 ** attempt))
                        logger.warning(
                            f"429 reçu, retry {attempt + 1}/{self.max_retries} dans {sleep_time:.1f}s"
                        )
                        time.sleep(sleep_time)
                        continue
                    raise last_exception

                if 500 <= response.status_code < 600:
                    last_exception = ServerError(
                        f"Erreur serveur Riot ({response.status_code})",
                        status_code=response.status_code,
                        response=response.json() if response.content else {},
                    )
                    if attempt < self.max_retries:
                        sleep_time = self.base_delay * (2 ** attempt)
                        logger.warning(
                            f"Erreur {response.status_code}, retry {attempt + 1}/{self.max_retries} "
                            f"dans {sleep_time:.1f}s"
                        )
                        time.sleep(sleep_time)
                        continue
                    raise last_exception

                # Autre erreur client (400, etc.)
                raise RiotAPIError(
                    f"Erreur API {response.status_code}: {response.text[:200]}",
                    status_code=response.status_code,
                    response=response.json() if response.content else {},
                )

            except requests.exceptions.Timeout:
                last_exception = RiotAPIError(f"Timeout après {self.timeout}s sur {url}")
                if attempt < self.max_retries:
                    sleep_time = self.base_delay * (2 ** attempt)
                    logger.warning(f"Timeout, retry {attempt + 1}/{self.max_retries} dans {sleep_time:.1f}s")
                    time.sleep(sleep_time)
                    continue
                raise last_exception

            except requests.exceptions.ConnectionError as e:
                last_exception = RiotAPIError(f"Erreur de connexion: {e}")
                if attempt < self.max_retries:
                    sleep_time = self.base_delay * (2 ** attempt)
                    logger.warning(f"Erreur connexion, retry {attempt + 1}/{self.max_retries}")
                    time.sleep(sleep_time)
                    continue
                raise last_exception

        # Ne devrait jamais être atteint mais pour le type checker
        raise last_exception or RiotAPIError("Erreur inconnue")

    def _get(self, url: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Raccourci pour une requête GET."""
        return self._request("GET", url, params=params)

    # ------------------------------------------------------------------
    # Endpoints — Account-V1 (résolution Pseudo#TAG → PUUID)
    # ------------------------------------------------------------------

    def get_account_by_riot_id(
        self,
        game_name: str,
        tag_line: str,
        platform: Optional[Platform] = None,
    ) -> dict[str, Any]:
        """Résout un Riot ID (Pseudo#TAG) en compte (PUUID) via Account-V1.

        C'est la méthode recommandation pour retrouver un joueur par son pseudo :
        l'endpoint Summoner-V4 by-name est restreint pour les nouvelles apps.

        Args:
            game_name: Le pseudo (partie avant le #).
            tag_line: Le tag (partie après le #, ex: "EUW").
            platform: Plateforme (pour déterminer le cluster régional).

        Returns:
            Dict avec puuid, gameName, tagLine.
        """
        platform = platform or self.platform
        cluster = self._cluster_for_platform(platform)
        url = (
            f"{self._regional_url(cluster)}/riot/account/v1/accounts/"
            f"by-riot-id/{game_name}/{tag_line}"
        )
        return self._get(url)

    def get_puuid_by_riot_id(
        self,
        riot_id: str,
        platform: Optional[Platform] = None,
    ) -> str:
        """Raccourci : "Pseudo#TAG" → PUUID.

        Args:
            riot_id: Riot ID complet au format "Pseudo#TAG".
            platform: Plateforme (défaut: celle du client).

        Returns:
            Le PUUID du joueur.

        Raises:
            ValueError: Si le format du Riot ID est invalide.
            NotFoundError: Si le joueur n'existe pas.
        """
        if "#" not in riot_id:
            raise ValueError(f"Riot ID invalide (format attendu: Pseudo#TAG): {riot_id}")
        game_name, tag_line = riot_id.rsplit("#", 1)
        account = self.get_account_by_riot_id(game_name, tag_line, platform)
        return account["puuid"]

    def get_summoner_by_riot_id(
        self,
        riot_id: str,
        platform: Optional[Platform] = None,
    ) -> dict[str, Any]:
        """Combine Account-V1 + Summoner-V4 : "Pseudo#TAG" → infos summoner.

        Remplace get_summoner_by_name (endpoint restreint pour les nouvelles apps).
        """
        platform = platform or self.platform
        puuid = self.get_puuid_by_riot_id(riot_id, platform)
        return self.get_summoner_by_puuid(puuid, platform)

    # ------------------------------------------------------------------
    # Endpoints — Summoner-V4
    # ------------------------------------------------------------------

    def get_summoner_by_puuid(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> dict[str, Any]:
        """Récupère les infos d'un summoner par son PUUID.

        Args:
            puuid: PUUID du joueur (identifiant chiffré Riot).
            platform: Plateforme (défaut: celle du client).

        Returns:
            Dict avec id, accountId, puuid, profileIconId, summonerLevel.
            Note: le champ "name" peut être absent (retiré par Riot pour
            la protection de la vie privée).
        """
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/summoner/v4/summoners/by-puuid/{puuid}"
        return self._get(url)

    def get_summoner_by_name(
        self, summoner_name: str, platform: Optional[Platform] = None
    ) -> dict[str, Any]:
        """Récupère les infos d'un summoner par son nom.

        .. deprecated::
            Riot restreint cet endpoint pour les nouvelles applications
            (retourne 403). Utilisez get_summoner_by_riot_id() à la place,
            qui passe par Account-V1.
        """
        import warnings
        warnings.warn(
            "get_summoner_by_name est restreint par Riot pour les nouvelles apps "
            "(403). Utilisez get_summoner_by_riot_id('Pseudo#TAG') à la place.",
            DeprecationWarning,
            stacklevel=2,
        )
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/summoner/v4/summoners/by-name/{summoner_name}"
        return self._get(url)

    # ------------------------------------------------------------------
    # Endpoints — League-V4
    # ------------------------------------------------------------------

    def get_league_entries(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> list[dict[str, Any]]:
        """Récupère les entrées de ligue (rang) d'un joueur.

        Args:
            puuid: PUUID du joueur.
            platform: Plateforme (défaut: celle du client).

        Returns:
            Liste des entrées (RANKED_SOLO_5x5, RANKED_FLEX_SR, etc.).
            Chaque entrée contient: tier, rank, leaguePoints, wins, losses, etc.
        """
        platform = platform or self.platform
        url = f"{self._platform_url(platform)}/lol/league/v4/entries/by-puuid/{puuid}"
        return self._get(url)

    # ------------------------------------------------------------------
    # Endpoints — Champion-Mastery-V4
    # ------------------------------------------------------------------

    def get_champion_masteries(
        self, puuid: str, platform: Optional[Platform] = None
    ) -> list[dict[str, Any]]:
        """Récupère toutes les masteries champions d'un joueur.

        Args:
            puuid: PUUID du joueur.
            platform: Plateforme (défaut: celle du client).

        Returns:
            Liste des masteries (championId, championLevel, championPoints, etc.).
        """
        platform = platform or self.platform
        url = (
            f"{self._platform_url(platform)}/lol/champion-mastery/v4/"
            f"champion-masteries/by-puuid/{puuid}"
        )
        return self._get(url)

    def get_champion_mastery_by_champion(
        self, puuid: str, champion_id: int, platform: Optional[Platform] = None
    ) -> dict[str, Any]:
        """Récupère la mastery d'un joueur sur un champion spécifique.

        Args:
            puuid: PUUID du joueur.
            champion_id: ID du champion.
            platform: Plateforme (défaut: celle du client).

        Returns:
            Dict avec championId, championLevel, championPoints, lastPlayTime, etc.
        """
        platform = platform or self.platform
        url = (
            f"{self._platform_url(platform)}/lol/champion-mastery/v4/"
            f"champion-masteries/by-puuid/{puuid}/by-champion/{champion_id}"
        )
        return self._get(url)

    # ------------------------------------------------------------------
    # Endpoints — Match-V5
    # ------------------------------------------------------------------

    def get_match(
        self, match_id: str, platform: Optional[Platform] = None
    ) -> dict[str, Any]:
        """Récupère les détails complets d'un match.

        Args:
            match_id: ID du match (format: "EUW1_1234567890").
            platform: Plateforme d'origine du match (pour déterminer le cluster).

        Returns:
            Dict complet du match (metadata + info avec participants, teams, etc.).
        """
        platform = platform or self.platform
        cluster = self._cluster_for_platform(platform)
        url = f"{self._regional_url(cluster)}/lol/match/v5/matches/{match_id}"
        return self._get(url)

    def get_match_ids_by_puuid(
        self,
        puuid: str,
        platform: Optional[Platform] = None,
        start: int = 0,
        count: int = 20,
        queue: Optional[int] = None,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> list[str]:
        """Récupère la liste des IDs de matchs d'un joueur.

        Args:
            puuid: PUUID du joueur.
            platform: Plateforme (pour déterminer le cluster régional).
            start: Index de départ pour la pagination (défaut: 0).
            count: Nombre de matchs à récupérer (défaut: 20, max: 100).
            queue: Filtrer par type de file (420=Ranked SoloQ, 440=Ranked Flex, etc.).
            start_time: Timestamp Unix de début (secondes).
            end_time: Timestamp Unix de fin (secondes).

        Returns:
            Liste des IDs de matchs (ex: ["EUW1_1234567890", ...]).
        """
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

        return self._get(url, params=params)

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Ferme la session HTTP."""
        self._session.close()

    def __enter__(self) -> "RiotAPIClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
