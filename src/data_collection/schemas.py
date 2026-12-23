"""Modèles Pydantic pour valider les réponses de l'API Riot.

Ces schémas garantissent que les données collectées ont la structure attendue
avant d'être stockées. Ils servent aussi de documentation vivante de l'API.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Summoner-V4
# ---------------------------------------------------------------------------


class SummonerDTO(BaseModel):
    """Réponse de /lol/summoner/v4/summoners/by-puuid/{puuid}.

    Note : Riot a progressivement retiré des champs pour la protection de la
    vie privée. Les réponses récentes ne contiennent que puuid, profileIconId
    et summonerLevel. Les champs id, accountId et name sont donc optionnels.
    """

    puuid: str = Field(description="Encrypted PUUID")
    id: Optional[str] = Field(default=None, description="Encrypted summoner ID (retiré récemment)")
    accountId: Optional[str] = Field(
        default=None, description="Encrypted account ID (retiré récemment)"
    )
    name: Optional[str] = Field(default=None, description="Summoner name (retiré récemment)")
    profileIconId: Optional[int] = Field(default=None, description="ID of the summoner icon")
    summonerLevel: int = Field(description="Summoner level")


# ---------------------------------------------------------------------------
# League-V4
# ---------------------------------------------------------------------------


class LeagueEntryDTO(BaseModel):
    """Une entrée de ligue (rang) d'un joueur.

    Note : les réponses récentes de League-V4 ne contiennent plus leagueId,
    summonerId ni summonerName (retirés pour la vie privée) ; le joueur est
    identifié par son puuid. Ces champs sont donc optionnels.
    """

    queueType: str = Field(description="RANKED_SOLO_5x5, RANKED_FLEX_SR, etc.")
    tier: str = Field(
        description="IRON, BRONZE, SILVER, GOLD, PLATINUM, EMERALD, DIAMOND, MASTER, GRANDMASTER, CHALLENGER"
    )
    rank: str = Field(description="IV, III, II, I (ou vide pour Master+)")
    puuid: Optional[str] = Field(default=None, description="Encrypted PUUID")
    leagueId: Optional[str] = Field(default=None, description="League ID (retiré récemment)")
    summonerId: Optional[str] = Field(
        default=None, description="Encrypted summoner ID (retiré récemment)"
    )
    summonerName: Optional[str] = Field(
        default=None, description="Summoner name (retiré récemment)"
    )
    leaguePoints: int = Field(description="LP dans la division")
    wins: int = Field(description="Nombre de victoires")
    losses: int = Field(description="Nombre de défaites")
    veteran: bool = Field(default=False)
    inactive: bool = Field(default=False)
    freshBlood: bool = Field(default=False)
    hotStreak: bool = Field(default=False)

    @property
    def winrate(self) -> float:
        """Calcule le winrate de la saison."""
        total = self.wins + self.losses
        return self.wins / total if total > 0 else 0.0

    @property
    def tier_numeric(self) -> int:
        """Encode le tier en valeur ordinale pour le ML."""
        tiers = {
            "IRON": 0,
            "BRONZE": 1,
            "SILVER": 2,
            "GOLD": 3,
            "PLATINUM": 4,
            "EMERALD": 5,
            "DIAMOND": 6,
            "MASTER": 7,
            "GRANDMASTER": 8,
            "CHALLENGER": 9,
        }
        return tiers.get(self.tier.upper(), -1)


# ---------------------------------------------------------------------------
# Champion-Mastery-V4
# ---------------------------------------------------------------------------


class ChampionMasteryDTO(BaseModel):
    """Mastery d'un joueur sur un champion."""

    puuid: str = Field(description="Encrypted PUUID")
    championId: int = Field(description="Champion ID")
    championLevel: int = Field(description="Niveau de mastery (1-10+)")
    championPoints: int = Field(description="Points de mastery cumulés")
    lastPlayTime: int = Field(description="Timestamp du dernier jeu (ms)")
    championPointsSinceLastLevel: int = Field(description="Points depuis le dernier niveau")
    championPointsUntilNextLevel: int = Field(description="Points restants pour le prochain niveau")
    markRequiredForNextLevel: int = Field(default=0)
    tokensEarned: int = Field(default=0)
    chestGranted: bool = Field(default=False)


# ---------------------------------------------------------------------------
# Match-V5
# ---------------------------------------------------------------------------


class MatchMetadataDTO(BaseModel):
    """Métadonnées d'un match."""

    dataVersion: str
    matchId: str
    participants: list[str] = Field(description="Liste des PUUIDs des participants")


class PerkSelectionDTO(BaseModel):
    """Sélection d'une rune."""

    perk: int
    var1: int = 0
    var2: int = 0
    var3: int = 0


class PerkStyleDTO(BaseModel):
    """Style de runes (précision, domination, etc.)."""

    description: str = "primaryStyle"  # ou "subStyle"
    selections: list[PerkSelectionDTO]
    style: int


class PerksDTO(BaseModel):
    """Runes complètes d'un participant."""

    statPerks: dict[str, int]
    styles: list[PerkStyleDTO]


class ParticipantDTO(BaseModel):
    """Données d'un participant dans un match."""

    puuid: str
    summonerId: str = ""
    summonerName: str = ""
    teamId: int = Field(description="100 = blue, 200 = red")
    championId: int
    championName: str
    champLevel: int
    teamPosition: str = Field(description="TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY")
    individualPosition: str = Field(default="", description="Position déclarée avant le match")
    role: str = Field(default="", description="Rôle (solo, duo, etc.)")

    # Stats de combat
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    totalMinionsKilled: int = 0
    neutralMinionsKilled: int = 0
    goldEarned: int = 0
    totalDamageDealtToChampions: int = 0
    visionScore: int = 0
    wardsPlaced: int = 0

    # Items (0 = pas d'item)
    item0: int = 0
    item1: int = 0
    item2: int = 0
    item3: int = 0
    item4: int = 0
    item5: int = 0
    item6: int = 0  # trinket

    # Sorts d'invocateur
    summoner1Id: int = 0
    summoner2Id: int = 0

    # Runes
    perks: Optional[PerksDTO] = None

    # Résultat
    win: bool = Field(description="True si l'équipe a gagné")

    # Challenges (stats avancées, optionnel)
    challenges: Optional[dict] = None

    @property
    def kda(self) -> float:
        """Calcule le KDA (Kill Death Assist ratio)."""
        if self.deaths == 0:
            return float(self.kills + self.assists)
        return (self.kills + self.assists) / self.deaths

    @property
    def cs(self) -> int:
        """Calcule le CS total (minions tués)."""
        return self.totalMinionsKilled + self.neutralMinionsKilled

    @property
    def items(self) -> list[int]:
        """Retourne la liste des 6 items (hors trinket)."""
        return [self.item0, self.item1, self.item2, self.item3, self.item4, self.item5]


class TeamDTO(BaseModel):
    """Données d'une équipe dans un match."""

    teamId: int = Field(description="100 = blue, 200 = red")
    win: bool

    # Objectives (dragons, barons, tours...)
    objectives: Optional[dict] = None

    # Bans
    bans: list[dict] = Field(default_factory=list)


class MatchInfoDTO(BaseModel):
    """Informations détaillées d'un match."""

    gameCreation: int = Field(description="Timestamp de création (ms)")
    gameDuration: int = Field(description="Durée en secondes")
    gameEndTimestamp: int = Field(description="Timestamp de fin (ms)")
    gameId: int
    gameMode: str = Field(description="CLASSIC, ARAM, etc.")
    gameName: str = ""
    gameStartTimestamp: int
    gameType: str = Field(description="MATCHED_GAME, etc.")
    gameVersion: str = Field(description="Version du patch (ex: '14.1.523.1234')")
    mapId: int
    participants: list[ParticipantDTO]
    platformId: str = Field(description="EUW1, NA1, etc.")
    queueId: int = Field(description="420=Ranked SoloQ, 440=Flex, 450=ARAM, etc.")
    teams: list[TeamDTO]
    tournamentCode: str = ""

    @property
    def patch_version(self) -> str:
        """Extrait la version de patch courte (ex: '14.1' depuis '14.1.523.1234')."""
        parts = self.gameVersion.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else self.gameVersion

    @property
    def duration_minutes(self) -> float:
        """Durée du match en minutes."""
        return self.gameDuration / 60.0

    @property
    def is_ranked_soloq(self) -> bool:
        """True si c'est un match ranked solo/duo."""
        return self.queueId == 420


class MatchDTO(BaseModel):
    """Réponse complète de /lol/match/v5/matches/{matchId}."""

    metadata: MatchMetadataDTO
    info: MatchInfoDTO

    @property
    def match_id(self) -> str:
        return self.metadata.matchId

    @property
    def winner_team_id(self) -> int:
        """Retourne le teamId de l'équipe gagnante (100 ou 200)."""
        for team in self.info.teams:
            if team.win:
                return team.teamId
        return -1  # Ne devrait pas arriver

    def get_participants_by_team(self, team_id: int) -> list[ParticipantDTO]:
        """Retourne les participants d'une équipe donnée."""
        return [p for p in self.info.participants if p.teamId == team_id]

    def get_blue_team(self) -> list[ParticipantDTO]:
        """Retourne les 5 participants de l'équipe bleue."""
        return self.get_participants_by_team(100)

    def get_red_team(self) -> list[ParticipantDTO]:
        """Retourne les 5 participants de l'équipe rouge."""
        return self.get_participants_by_team(200)


# ---------------------------------------------------------------------------
# Schémas internes au projet (données enrichies)
# ---------------------------------------------------------------------------


class PlayerMatchContext(BaseModel):
    """Contexte enrichi d'un joueur pour un match (agrège plusieurs endpoints).

    C'est l'objet central pour le feature engineering : il combine les infos
    du match avec le rang et la mastery du joueur AVANT le match.
    """

    # Identifiants
    puuid: str
    match_id: str

    # Infos match
    champion_id: int
    champion_name: str
    team_id: int  # 100 = blue, 200 = red
    team_position: str
    win: bool

    # Rang AVANT le match (récupéré via League-V4)
    rank_tier: Optional[str] = None
    rank_division: Optional[str] = None
    rank_lp: Optional[int] = None
    rank_tier_numeric: Optional[int] = None

    # Mastery AVANT le match (récupéré via Champion-Mastery-V4)
    champion_mastery_level: Optional[int] = None
    champion_mastery_points: Optional[int] = None

    # Stats du match (pour calcul de features historiques)
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    cs: int = 0
    gold_earned: int = 0
    damage_to_champions: int = 0
    vision_score: int = 0
    game_duration_seconds: int = 0

    # Contexte
    patch_version: str = ""
    queue_id: int = 0
    game_creation_timestamp: int = 0

    # Horodatage (epoch ms) du fetch des valeurs rang/mastery de CETTE ligne.
    # 0 = inconnu (lignes legacy écrites avant l'introduction du champ).
    # Permet le join « snapshot strictement pré-match » dans temporal_contexts.
    fetched_at: int = 0


class MatchCollectionCheckpoint(BaseModel):
    """État de progression pour reprise sur incident."""

    last_processed_summoner_puuid: Optional[str] = None
    processed_match_ids: list[str] = Field(default_factory=list)
    failed_match_ids: list[str] = Field(default_factory=list)
    summoner_queue: list[str] = Field(default_factory=list, description="PUUIDs restants à traiter")
    total_matches_collected: int = 0
    last_updated_timestamp: float = 0.0
