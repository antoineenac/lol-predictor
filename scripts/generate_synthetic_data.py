"""Générateur de données synthétiques au format API Riot.

Produit des faux matchs réalistes dans data/raw/ pour tester le pipeline
de feature engineering sans clé API. Les données suivent le même schéma
que les vraies réponses (MatchDTO + PlayerMatchContext).

Usage:
    python scripts/generate_synthetic_data.py --matches 200 --players 50
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# Pool de champions (id, nom) — échantillon représentatif
CHAMPIONS = [
    (266, "Aatrox"), (103, "Ahri"), (84, "Akali"), (12, "Alistar"),
    (32, "Amumu"), (34, "Anivia"), (1, "Annie"), (523, "Aphelios"),
    (22, "Ashe"), (136, "AurelionSol"), (221, "Zeri"), (157, "Yasuo"),
    (238, "Zed"), (98, "Shen"), (119, "Draven"), (222, "Jinx"),
    (81, "Ezreal"), (64, "LeeSin"), (120, "Hecarim"), (113, "Sejuani"),
    (60, "Elise"), (76, "Nidalee"), (56, "Nocturne"), (62, "MonkeyKing"),
    (5, "Bard"), (497, "Rakan"), (117, "Lulu"), (412, "Braum"),
    (89, "Leona"), (43, "Poppy"), (254, "Vi"), (133, "Riven"),
    (92, "Rell"), (555, "TahmKench"), (16, "Malphite"), (78, "Poppy"),
    (39, "Irelia"), (24, "Jax"), (86, "Garen"), (48, "Trundle"),
    (59, "JarvanIV"), (2, "Olaf"), (75, "Nasus"), (111, "Nautilus"),
    (201, "Nami"), (40, "Janna"), (37, "Sona"), (16, "Soraka"),
]

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND", "MASTER"]
TIER_WEIGHTS = [2, 8, 20, 30, 22, 12, 5, 1]  # Distribution type ranked
DIVISIONS = ["IV", "III", "II", "I"]

PATCHES = ["14.1", "14.2", "14.3", "14.4"]


class SyntheticPlayer:
    """Un joueur synthétique avec des caractéristiques cohérentes."""

    def __init__(self, player_id: int, rng: random.Random):
        self.puuid = f"synthetic-puuid-{player_id:04d}"
        self.name = f"Player{player_id:04d}"
        self.rng = rng
        # Rang stable dans le temps (avec petite variation)
        self.base_tier_idx = rng.choices(range(len(TIERS)), weights=TIER_WEIGHTS)[0]
        self.base_division_idx = rng.randrange(4)
        self.base_lp = rng.randrange(0, 100)
        # Skill caché (0-1) : influence le winrate réel
        self.skill = min(1.0, max(0.0, rng.gauss(0.5, 0.2)))
        # Champion pool : 3-7 champions de prédilection
        self.main_champions = rng.sample(CHAMPIONS, rng.randrange(3, 8))
        # Mastery par champion
        self.mastery: dict[int, dict] = {}
        for champ_id, _ in self.main_champions:
            self.mastery[champ_id] = {
                "level": rng.randrange(3, 8),
                "points": rng.randrange(10_000, 400_000),
            }
        # Historique de matchs (rempli au fil de la génération)
        self.match_history: list[dict] = []

    def get_rank(self) -> dict:
        """Rang actuel avec légère variation."""
        tier_idx = max(0, min(len(TIERS) - 1, self.base_tier_idx + self.rng.choice([0, 0, 0, -1, 1])))
        return {
            "tier": TIERS[tier_idx],
            "rank": DIVISIONS[self.base_division_idx] if tier_idx < 7 else "I",
            "lp": max(0, min(100, self.base_lp + self.rng.randrange(-10, 11))),
        }

    def get_mastery(self, champion_id: int) -> dict:
        """Mastery sur un champion (faible si hors main pool)."""
        if champion_id in self.mastery:
            m = self.mastery[champion_id]
            return {"level": m["level"], "points": m["points"]}
        return {
            "level": self.rng.randrange(1, 4),
            "points": self.rng.randrange(0, 5_000),
        }

    def pick_champion(self) -> tuple[int, str]:
        """Choisit un champion (biais vers les mains)."""
        if self.rng.random() < 0.7:
            return self.rng.choice(self.main_champions)
        return self.rng.choice(CHAMPIONS)


def generate_match(
    match_seq: int,
    players: list[SyntheticPlayer],
    rng: random.Random,
    base_timestamp: int,
) -> tuple[dict, list[dict]]:
    """Génère un match complet + les contextes joueurs enrichis.

    Returns:
        (match_data au format API, liste de PlayerMatchContext dicts)
    """
    match_id = f"EUW1_{9000000000 + match_seq}"
    patch = rng.choice(PATCHES)
    game_creation = base_timestamp + match_seq * rng.randrange(3600, 86400)
    duration = rng.randrange(1500, 2700)  # 25-45 min

    # Sélectionne 10 joueurs distincts
    selected = rng.sample(players, 10)
    random.shuffle(selected)
    blue_players = selected[:5]
    red_players = selected[5:]

    # Champion déjà pris (pas de doublon dans un match en draft)
    taken_champions: set[int] = set()

    participants = []
    contexts = []

    # Calcul du winner basé sur le skill agrégé + bruit
    blue_skill = sum(p.skill for p in blue_players) / 5
    red_skill = sum(p.skill for p in red_players) / 5
    blue_win_prob = 1.0 / (1.0 + pow(10, (red_skill - blue_skill) * 4))
    blue_wins = rng.random() < blue_win_prob

    for team_id, team_players, team_win in [
        (100, blue_players, blue_wins),
        (200, red_players, not blue_wins),
    ]:
        for role_idx, player in enumerate(team_players):
            # Champion unique dans le match
            for _ in range(20):
                champ_id, champ_name = player.pick_champion()
                if champ_id not in taken_champions:
                    break
            taken_champions.add(champ_id)

            rank = player.get_rank()
            mastery = player.get_mastery(champ_id)

            # Stats de fin de match (corrélées au skill, mais non utilisées en features)
            kills = max(0, int(rng.gauss(5 * player.skill + 2, 3)))
            deaths = max(0, int(rng.gauss(6 - 3 * player.skill, 2)))
            assists = max(0, int(rng.gauss(7 * player.skill + 3, 4)))
            cs = int(rng.gauss(180 + 120 * player.skill, 40))

            participant = {
                "puuid": player.puuid,
                "summonerId": f"summoner-{player.puuid}",
                "summonerName": player.name,
                "teamId": team_id,
                "championId": champ_id,
                "championName": champ_name,
                "champLevel": rng.randrange(14, 19),
                "teamPosition": ROLES[role_idx],
                "individualPosition": ROLES[role_idx],
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "totalMinionsKilled": cs,
                "neutralMinionsKilled": rng.randrange(0, 30),
                "goldEarned": 12000 + kills * 300 + cs * 20,
                "totalDamageDealtToChampions": 15000 + kills * 2000,
                "visionScore": rng.randrange(10, 60),
                "wardsPlaced": rng.randrange(5, 25),
                "item0": 3151, "item1": 3089, "item2": 3157,
                "item3": 3065, "item4": 3135, "item5": 3363, "item6": 3364,
                "summoner1Id": 4, "summoner2Id": rng.choice([12, 14, 6]),
                "win": team_win,
            }
            participants.append(participant)

            context = {
                "puuid": player.puuid,
                "match_id": match_id,
                "champion_id": champ_id,
                "champion_name": champ_name,
                "team_id": team_id,
                "team_position": ROLES[role_idx],
                "win": team_win,
                "rank_tier": rank["tier"],
                "rank_division": rank["rank"],
                "rank_lp": rank["lp"],
                "rank_tier_numeric": TIERS.index(rank["tier"]),
                "champion_mastery_level": mastery["level"],
                "champion_mastery_points": mastery["points"],
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "cs": cs,
                "gold_earned": participant["goldEarned"],
                "damage_to_champions": participant["totalDamageDealtToChampions"],
                "vision_score": participant["visionScore"],
                "game_duration_seconds": duration,
                "patch_version": patch,
                "queue_id": 420,
                "game_creation_timestamp": game_creation,
            }
            contexts.append(context)

            # Met à jour l'historique du joueur
            player.match_history.append({
                "timestamp": game_creation,
                "win": team_win,
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "champion_id": champ_id,
                "role": ROLES[role_idx],
            })

    match_data = {
        "metadata": {
            "dataVersion": "2",
            "matchId": match_id,
            "participants": [p.puuid for p in selected],
        },
        "info": {
            "gameCreation": game_creation,
            "gameDuration": duration,
            "gameEndTimestamp": game_creation + duration * 1000,
            "gameId": 9000000000 + match_seq,
            "gameMode": "CLASSIC",
            "gameName": f"teambuilder-match-{9000000000 + match_seq}",
            "gameStartTimestamp": game_creation + 60000,
            "gameType": "MATCHED_GAME",
            "gameVersion": f"{patch}.523.1234",
            "mapId": 11,
            "participants": participants,
            "platformId": "EUW1",
            "queueId": 420,
            "teams": [
                {"teamId": 100, "win": blue_wins, "bans": []},
                {"teamId": 200, "win": not blue_wins, "bans": []},
            ],
            "tournamentCode": "",
        },
    }
    return match_data, contexts


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère des données synthétiques de matchs LoL")
    parser.add_argument("--matches", type=int, default=200, help="Nombre de matchs (défaut: 200)")
    parser.add_argument("--players", type=int, default=50, help="Taille du pool de joueurs (défaut: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Seed aléatoire (défaut: 42)")
    parser.add_argument("--output", type=str, default=str(DATA_RAW), help="Dossier de sortie")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output)
    matches_dir = output_dir / "matches"
    players_dir = output_dir / "players"
    matches_dir.mkdir(parents=True, exist_ok=True)
    players_dir.mkdir(parents=True, exist_ok=True)

    print(f"Génération de {args.matches} matchs avec {args.players} joueurs...")

    players = [SyntheticPlayer(i, rng) for i in range(args.players)]
    base_timestamp = int(time.time()) - args.matches * 3600 * 12  # Etalé dans le temps

    for seq in range(args.matches):
        match_data, contexts = generate_match(seq, players, rng, base_timestamp)
        match_id = match_data["metadata"]["matchId"]

        with open(matches_dir / f"{match_id}.json", "w", encoding="utf-8") as f:
            json.dump(match_data, f, indent=2)

        for ctx in contexts:
            with open(players_dir / f"{match_id}_{ctx['puuid']}.json", "w", encoding="utf-8") as f:
                json.dump(ctx, f, indent=2)

        if (seq + 1) % 50 == 0:
            print(f"  {seq + 1}/{args.matches} matchs générés...")

    # Statistiques de sortie
    blue_wins = 0
    for f in matches_dir.glob("*.json"):
        with open(f) as fp:
            data = json.load(fp)
        if data["info"]["teams"][0]["win"]:
            blue_wins += 1

    print(f"\nTerminé ! {args.matches} matchs dans {matches_dir}")
    print(f"Contextes joueurs dans {players_dir}")
    print(f"Balance blue/red : {blue_wins}/{args.matches - blue_wins} "
          f"({blue_wins / args.matches:.1%} blue wins)")


if __name__ == "__main__":
    main()
