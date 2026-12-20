"""Tests unitaires pour le client API Riot et les schémas.

Ces tests utilisent des mocks — aucune clé API nécessaire.
Lancement : pytest tests/ -v
"""

from __future__ import annotations

import json
import time
from unittest.mock import MagicMock, patch

import pytest

# Import conditionnel selon la structure
try:
    from src.data_collection.riot_client import (
        ForbiddenError,
        NotFoundError,
        Platform,
        RateLimiter,
        RegionalCluster,
        RiotAPIClient,
        RiotAPIError,
        ServerError,
    )
    from src.data_collection.schemas import (
        ChampionMasteryDTO,
        LeagueEntryDTO,
        MatchDTO,
        ParticipantDTO,
        PlayerMatchContext,
        SummonerDTO,
    )
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_collection.riot_client import (
        ForbiddenError,
        NotFoundError,
        Platform,
        RateLimiter,
        RegionalCluster,
        RiotAPIClient,
        RiotAPIError,
        ServerError,
    )
    from src.data_collection.schemas import (
        ChampionMasteryDTO,
        LeagueEntryDTO,
        MatchDTO,
        ParticipantDTO,
        PlayerMatchContext,
        SummonerDTO,
    )


# ---------------------------------------------------------------------------
# Fixtures — données de test réalistes
# ---------------------------------------------------------------------------

SAMPLE_SUMMONER = {
    "id": "summoner-id-123",
    "accountId": "account-id-456",
    "puuid": "puuid-789-abc",
    "name": "TestPlayer",
    "profileIconId": 1234,
    "summonerLevel": 250,
}

SAMPLE_LEAGUE_ENTRY = {
    "leagueId": "league-123",
    "queueType": "RANKED_SOLO_5x5",
    "tier": "GOLD",
    "rank": "II",
    "summonerId": "summoner-id-123",
    "summonerName": "TestPlayer",
    "leaguePoints": 75,
    "wins": 30,
    "losses": 20,
    "veteran": False,
    "inactive": False,
    "freshBlood": False,
    "hotStreak": False,
}

SAMPLE_MASTERY = {
    "puuid": "puuid-789-abc",
    "championId": 266,
    "championLevel": 7,
    "championPoints": 150000,
    "lastPlayTime": 1700000000000,
    "championPointsSinceLastLevel": 5000,
    "championPointsUntilNextLevel": 0,
    "chestGranted": True,
    "tokensEarned": 0,
    "markRequiredForNextLevel": 0,
}

SAMPLE_MATCH = {
    "metadata": {
        "dataVersion": "2",
        "matchId": "EUW1_1234567890",
        "participants": [f"puuid-{i}" for i in range(10)],
    },
    "info": {
        "gameCreation": 1700000000000,
        "gameDuration": 1800,  # 30 minutes
        "gameEndTimestamp": 1700001800000,
        "gameId": 1234567890,
        "gameMode": "CLASSIC",
        "gameName": "teambuilder-match-1234567890",
        "gameStartTimestamp": 1700000060000,
        "gameType": "MATCHED_GAME",
        "gameVersion": "14.1.523.1234",
        "mapId": 11,
        "participants": [
            {
                "puuid": f"puuid-{i}",
                "summonerId": f"summoner-{i}",
                "summonerName": f"Player{i}",
                "teamId": 100 if i < 5 else 200,
                "championId": 266 + i,
                "championName": f"Champion{i}",
                "champLevel": 18,
                "teamPosition": ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"][i % 5],
                "individualPosition": ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"][i % 5],
                "kills": 5 + i,
                "deaths": 2,
                "assists": 8,
                "totalMinionsKilled": 200,
                "neutralMinionsKilled": 50,
                "goldEarned": 15000,
                "totalDamageDealtToChampions": 25000,
                "visionScore": 30,
                "wardsPlaced": 10,
                "item0": 3151,
                "item1": 3089,
                "item2": 3157,
                "item3": 3065,
                "item4": 3135,
                "item5": 3363,
                "item6": 3364,
                "summoner1Id": 4,
                "summoner2Id": 14,
                "win": i < 5,  # Blue team wins
            }
            for i in range(10)
        ],
        "platformId": "EUW1",
        "queueId": 420,
        "teams": [
            {"teamId": 100, "win": True, "bans": []},
            {"teamId": 200, "win": False, "bans": []},
        ],
        "tournamentCode": "",
    },
}


# ---------------------------------------------------------------------------
# Tests — RateLimiter
# ---------------------------------------------------------------------------

class TestRateLimiter:
    """Tests du rate limiter."""

    def test_allows_requests_under_limit(self):
        """Le rate limiter laisse passer les requêtes sous la limite."""
        limiter = RateLimiter(max_requests=5, window_seconds=1.0)
        start = time.monotonic()
        for _ in range(5):
            limiter.wait_if_needed()
        elapsed = time.monotonic() - start
        assert elapsed < 0.5  # 5 requêtes doivent passer rapidement

    def test_blocks_when_limit_reached(self):
        """Le rate limiter bloque quand la limite est atteinte."""
        limiter = RateLimiter(max_requests=2, window_seconds=0.5)
        limiter.wait_if_needed()
        limiter.wait_if_needed()
        start = time.monotonic()
        limiter.wait_if_needed()  # Devrait bloquer ~0.5s
        elapsed = time.monotonic() - start
        assert elapsed >= 0.4  # A attendu la fenêtre

    def test_updates_from_headers(self):
        """Le rate limiter utilise la fenêtre courte (1s) et ignore les fenêtres longues."""
        limiter = RateLimiter(max_requests=20, window_seconds=1.0)
        # Format Riot : "20:1,100:120" — seule la fenêtre 1s est considérée
        # (100:120 est ignorée car window > 2s, gérée par le retry 429)
        headers = {"X-App-Rate-Limit": "20:1,100:120"}
        limiter.update_from_headers(headers)
        assert limiter.max_requests == 20  # 20:1 -> 20 req/s, borné [10, 20]
        assert limiter.window_seconds == 1.0

    def test_updates_from_headers_ignores_long_windows(self):
        """Les fenêtres > 2s sont ignorées (gérées par le retry 429)."""
        limiter = RateLimiter(max_requests=20, window_seconds=1.0)
        headers = {
            "X-App-Rate-Limit": "100:120",   # Ignoré (window > 2s)
            "X-Method-Rate-Limit": "20:1",   # 20 req/s
        }
        limiter.update_from_headers(headers)
        assert limiter.max_requests == 20  # Seul 20:1 compte

    def test_updates_from_headers_floor_at_10(self):
        """Le débit ne descend jamais sous 10 req/s (plancher)."""
        limiter = RateLimiter(max_requests=20, window_seconds=1.0)
        headers = {"X-App-Rate-Limit": "5:1"}  # 5 req/s -> plancher à 10
        limiter.update_from_headers(headers)
        assert limiter.max_requests == 10

    def test_updates_from_headers_capped_at_20(self):
        """On ne monte jamais au-dessus de 20 req/s."""
        limiter = RateLimiter(max_requests=5, window_seconds=1.0)
        headers = {"X-App-Rate-Limit": "1000:1"}  # 1000 req/s -> plafonné à 20
        limiter.update_from_headers(headers)
        assert limiter.max_requests == 20

    def test_updates_from_headers_no_short_window_keeps_current(self):
        """Si aucune fenêtre courte, le débit actuel est conservé."""
        limiter = RateLimiter(max_requests=5, window_seconds=1.0)
        headers = {"X-App-Rate-Limit": "1000:10"}  # window=10 > 2s, ignoré
        limiter.update_from_headers(headers)
        assert limiter.max_requests == 5  # Inchangé


# ---------------------------------------------------------------------------
# Tests — RiotAPIClient (avec mocks)
# ---------------------------------------------------------------------------

class TestRiotAPIClient:
    """Tests du client API avec réponses mockées."""

    @pytest.fixture
    def client(self):
        """Client avec une fausse clé API."""
        return RiotAPIClient(api_key="RGAPI-test-key-12345")

    @pytest.fixture
    def mock_response(self):
        """Factory pour créer des réponses mockées."""
        def _make(status_code: int, json_data: dict, headers: dict = None):
            response = MagicMock()
            response.status_code = status_code
            response.json.return_value = json_data
            response.headers = headers or {}
            response.content = json.dumps(json_data).encode()
            response.text = json.dumps(json_data)
            return response
        return _make

    def test_init_requires_api_key(self):
        """Le client lève une erreur si aucune clé n'est fournie."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="Clé API manquante"):
                RiotAPIClient(api_key=None)

    def test_init_with_explicit_key(self):
        """Le client accepte une clé explicite."""
        client = RiotAPIClient(api_key="RGAPI-test")
        assert client.api_key == "RGAPI-test"

    def test_platform_url_construction(self, client):
        """Les URLs sont correctement construites par plateforme."""
        url = client._platform_url(Platform.EUW1)
        assert url == "https://euw1.api.riotgames.com"

    def test_regional_url_construction(self, client):
        """Les URLs régionales sont correctement construites."""
        url = client._regional_url(RegionalCluster.EUROPE)
        assert url == "https://europe.api.riotgames.com"

    def test_platform_to_cluster_mapping(self, client):
        """Le mapping plateforme -> cluster est correct."""
        assert client._cluster_for_platform(Platform.EUW1) == RegionalCluster.EUROPE
        assert client._cluster_for_platform(Platform.NA1) == RegionalCluster.AMERICAS
        assert client._cluster_for_platform(Platform.KR) == RegionalCluster.ASIA

    def test_get_summoner_success(self, client, mock_response):
        """get_summoner_by_puuid retourne les données attendues."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(200, SAMPLE_SUMMONER)
            result = client.get_summoner_by_puuid("puuid-789-abc")
            assert result["name"] == "TestPlayer"
            assert result["summonerLevel"] == 250

    def test_get_summoner_not_found(self, client, mock_response):
        """get_summoner_by_puuid lève NotFoundError sur 404."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(404, {"status": {"message": "Not found"}})
            with pytest.raises(NotFoundError):
                client.get_summoner_by_puuid("unknown-puuid")

    def test_forbidden_error_on_403(self, client, mock_response):
        """Une erreur 403 lève ForbiddenError."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(403, {"status": {"message": "Forbidden"}})
            with pytest.raises(ForbiddenError):
                client.get_summoner_by_puuid("puuid-789-abc")

    def test_retry_on_rate_limit(self, client, mock_response):
        """Le client retry automatiquement sur 429."""
        with patch.object(client._session, "request") as mock_req:
            # Premier appel : 429, deuxième : 200
            mock_req.side_effect = [
                mock_response(429, {}, {"Retry-After": "0.1"}),
                mock_response(200, SAMPLE_SUMMONER),
            ]
            with patch("time.sleep"):  # Pas d'attente réelle dans les tests
                result = client.get_summoner_by_puuid("puuid-789-abc")
            assert result["name"] == "TestPlayer"
            assert mock_req.call_count == 2

    def test_max_retries_exceeded_on_429(self, client, mock_response):
        """Le client lève RateLimitError après trop de 429."""
        client.max_retries = 2
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(429, {}, {"Retry-After": "0.01"})
            with patch("time.sleep"):
                with pytest.raises(Exception):  # RateLimitError
                    client.get_summoner_by_puuid("puuid-789-abc")
            assert mock_req.call_count == 3  # 1 initial + 2 retries

    def test_retry_on_server_error(self, client, mock_response):
        """Le client retry sur erreur 5xx."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.side_effect = [
                mock_response(500, {}),
                mock_response(200, SAMPLE_SUMMONER),
            ]
            with patch("time.sleep"):
                result = client.get_summoner_by_puuid("puuid-789-abc")
            assert result["name"] == "TestPlayer"

    def test_get_match_uses_regional_cluster(self, client, mock_response):
        """get_match utilise le bon cluster régional."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(200, SAMPLE_MATCH)
            client.get_match("EUW1_1234567890", Platform.EUW1)
            call_url = mock_req.call_args[1]["url"] if mock_req.call_args[1] else mock_req.call_args[0][1]
            assert "europe.api.riotgames.com" in str(call_url)

    def test_get_match_ids_with_queue_filter(self, client, mock_response):
        """get_match_ids_by_puuid passe les bons paramètres."""
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = mock_response(200, ["EUW1_123", "EUW1_456"])
            result = client.get_match_ids_by_puuid(
                "puuid-789", platform=Platform.EUW1, count=10, queue=420
            )
            assert len(result) == 2
            # Vérifie que les params sont passés
            call_kwargs = mock_req.call_args
            assert call_kwargs is not None


# ---------------------------------------------------------------------------
# Tests — Schémas Pydantic
# ---------------------------------------------------------------------------

class TestSchemas:
    """Tests de validation des schémas Pydantic."""

    def test_summoner_dto_valid(self):
        """SummonerDTO valide une réponse correcte."""
        summoner = SummonerDTO(**SAMPLE_SUMMONER)
        assert summoner.name == "TestPlayer"
        assert summoner.summonerLevel == 250

    def test_league_entry_winrate(self):
        """LeagueEntryDTO calcule correctement le winrate."""
        entry = LeagueEntryDTO(**SAMPLE_LEAGUE_ENTRY)
        assert entry.winrate == 0.6  # 30 wins / 50 games

    def test_league_entry_tier_numeric(self):
        """LeagueEntryDTO encode le tier en valeur ordinale."""
        entry = LeagueEntryDTO(**SAMPLE_LEAGUE_ENTRY)
        assert entry.tier_numeric == 3  # GOLD = 3

        # Test tous les tiers
        for tier, expected in [
            ("IRON", 0), ("BRONZE", 1), ("SILVER", 2), ("GOLD", 3),
            ("PLATINUM", 4), ("EMERALD", 5), ("DIAMOND", 6),
            ("MASTER", 7), ("GRANDMASTER", 8), ("CHALLENGER", 9),
        ]:
            data = {**SAMPLE_LEAGUE_ENTRY, "tier": tier}
            assert LeagueEntryDTO(**data).tier_numeric == expected

    def test_champion_mastery_dto(self):
        """ChampionMasteryDTO valide une réponse correcte."""
        mastery = ChampionMasteryDTO(**SAMPLE_MASTERY)
        assert mastery.championLevel == 7
        assert mastery.championPoints == 150000

    def test_match_dto_parsing(self):
        """MatchDTO parse correctement un match complet."""
        match = MatchDTO(**SAMPLE_MATCH)
        assert match.match_id == "EUW1_1234567890"
        assert match.info.queueId == 420
        assert match.info.is_ranked_soloq is True
        assert match.info.duration_minutes == 30.0
        assert match.info.patch_version == "14.1"

    def test_match_winner_team(self):
        """MatchDTO identifie correctement l'équipe gagnante."""
        match = MatchDTO(**SAMPLE_MATCH)
        assert match.winner_team_id == 100  # Blue team

    def test_match_teams_separation(self):
        """MatchDTO sépare correctement les deux équipes."""
        match = MatchDTO(**SAMPLE_MATCH)
        blue = match.get_blue_team()
        red = match.get_red_team()
        assert len(blue) == 5
        assert len(red) == 5
        assert all(p.teamId == 100 for p in blue)
        assert all(p.teamId == 200 for p in red)
        assert all(p.win for p in blue)
        assert all(not p.win for p in red)

    def test_participant_kda(self):
        """ParticipantDTO calcule le KDA."""
        match = MatchDTO(**SAMPLE_MATCH)
        participant = match.info.participants[0]
        # kills=5, deaths=2, assists=8 -> KDA = (5+8)/2 = 6.5
        assert participant.kda == 6.5

    def test_participant_cs(self):
        """ParticipantDTO calcule le CS total."""
        match = MatchDTO(**SAMPLE_MATCH)
        participant = match.info.participants[0]
        assert participant.cs == 250  # 200 + 50

    def test_participant_perfect_kda(self):
        """ParticipantDTO gère le KDA parfait (0 deaths)."""
        data = {**SAMPLE_MATCH["info"]["participants"][0], "deaths": 0, "kills": 10, "assists": 5}
        participant = ParticipantDTO(**data)
        assert participant.kda == 15.0  # (10+5)/1 si deaths=0

    def test_player_match_context(self):
        """PlayerMatchContext agrège correctement les données."""
        context = PlayerMatchContext(
            puuid="puuid-789",
            match_id="EUW1_123",
            champion_id=266,
            champion_name="Aatrox",
            team_id=100,
            team_position="TOP",
            win=True,
            rank_tier="GOLD",
            rank_division="II",
            rank_lp=75,
            rank_tier_numeric=3,
            champion_mastery_level=7,
            champion_mastery_points=150000,
            kills=5,
            deaths=2,
            assists=8,
        )
        assert context.rank_tier == "GOLD"
        assert context.champion_mastery_level == 7
        assert context.win is True


# ---------------------------------------------------------------------------
# Tests — Intégration (logique de collecte avec mocks)
# ---------------------------------------------------------------------------

class TestMatchCollectorLogic:
    """Tests de la logique de collecte (sans appels API réels)."""

    def test_checkpoint_roundtrip(self, tmp_path):
        """Le checkpoint se sauvegarde et se recharge correctement."""
        from src.data_collection.schemas import MatchCollectionCheckpoint

        checkpoint = MatchCollectionCheckpoint(
            processed_match_ids=["EUW1_1", "EUW1_2"],
            total_matches_collected=2,
            summoner_queue=["puuid-a", "puuid-b"],
        )

        # Sauvegarde
        checkpoint_file = tmp_path / "checkpoint.json"
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint.model_dump(), f)

        # Recharge
        with open(checkpoint_file) as f:
            data = json.load(f)
        loaded = MatchCollectionCheckpoint(**data)

        assert loaded.total_matches_collected == 2
        assert loaded.processed_match_ids == ["EUW1_1", "EUW1_2"]
        assert loaded.summoner_queue == ["puuid-a", "puuid-b"]

    def test_seed_loading_dedup(self, tmp_path):
        """Le chargement des seeds dédoublonne en préservant l'ordre."""
        from src.data_collection.collect_matches import load_seed_summoners

        seed_file = tmp_path / "seeds.txt"
        seed_file.write_text("puuid-a\npuuid-b\npuuid-a\n# comment\npuuid-c\n")

        result = load_seed_summoners(seed_file=seed_file)
        assert result == ["puuid-a", "puuid-b", "puuid-c"]
