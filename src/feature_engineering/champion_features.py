"""Features champions : encodage, stats d'équipe, winrates (sans leakage).

Les winrates champions sont calculés sur les matchs strictement antérieurs
à celui qu'on prédit (même principe que pour les features joueurs).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


def load_matches(matches_dir: Path) -> pd.DataFrame:
    """Charge les matchs bruts en DataFrame aplati (une ligne par match).

    Les fichiers illisibles (JSON partiel en cours d'écriture par une collecte
    concurrente, corruption) sont ignorés avec un warning plutôt que de faire
    échouer tout le chargement.
    """
    records = []
    skipped = 0
    for filepath in sorted(matches_dir.glob("*.json")):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            info = data["info"]
            record = {
                "match_id": data["metadata"]["matchId"],
                "game_creation_timestamp": info["gameCreation"],
                "patch_version": ".".join(info.get("gameVersion", "").split(".")[:2]),
                "queue_id": info.get("queueId", 0),
                "blue_win": int(info["teams"][0]["win"]),
            }
            # Champions par équipe et par rôle
            for p in info["participants"]:
                side = "blue" if p["teamId"] == 100 else "red"
                role = p.get("teamPosition", "").lower()
                record[f"{side}_{role}_champion_id"] = p["championId"]
                record[f"{side}_{role}_champion_name"] = p["championName"]
        except Exception as e:
            skipped += 1
            logger.warning(f"Match illisible ignoré {filepath.name}: {e}")
            continue
        records.append(record)
    if skipped:
        logger.warning(f"{skipped} matchs illisibles ignorés")
    df = pd.DataFrame(records)
    logger.info(f"Chargé {len(df)} matchs depuis {matches_dir}")
    return df


def compute_champion_winrates(
    matches: pd.DataFrame,
    min_games: int = 5,
    default_winrate: float = 0.5,
) -> pd.DataFrame:
    """Calcule le winrate de chaque champion AVANT chaque match (sans leakage).

    Pour un match M à l'instant T, le winrate d'un champion c est calculé sur
    tous les matchs antérieurs à T où c était joué. Si moins de `min_games`
    matchs antérieurs, on retourne NaN (l'imputation sera faite au pipeline).

    Returns:
        DataFrame avec une colonne de winrate par slot (blue_top_champion_winrate, etc.)
    """
    df = matches.sort_values("game_creation_timestamp").reset_index(drop=True)

    # Historique : champion_id -> liste de (timestamp, win)
    champ_history: dict[int, list[tuple[int, int]]] = defaultdict(list)

    slot_cols = [
        f"{side}_{role}_champion_id"
        for side in ("blue", "red")
        for role in ("top", "jungle", "middle", "bottom", "utility")
    ]

    winrate_records = []
    for row in df.itertuples(index=False):
        current_ts = row.game_creation_timestamp
        blue_win = row.blue_win
        record = {"match_id": row.match_id}

        for slot in slot_cols:
            champ_id = getattr(row, slot)
            side = slot.split("_")[0]
            past = [w for ts, w in champ_history[champ_id] if ts < current_ts]
            col_name = slot.replace("_champion_id", "_champion_winrate")
            if len(past) >= min_games:
                record[col_name] = sum(past) / len(past)
            else:
                record[col_name] = None
            record[slot.replace("_champion_id", "_champion_games")] = len(past)

        winrate_records.append(record)

        # Met à jour l'historique APRÈS (leakage-free)
        for slot in slot_cols:
            champ_id = getattr(row, slot)
            side = slot.split("_")[0]
            won = blue_win if side == "blue" else 1 - blue_win
            champ_history[champ_id].append((current_ts, won))

    winrates_df = pd.DataFrame(winrate_records)
    coverage = winrates_df.filter(like="_champion_winrate").notna().mean().mean()
    logger.info(f"Winrates champions calculés — couverture: {coverage:.1%} des slots")
    return winrates_df


def build_team_composition_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Features de composition d'équipe (rôles remplis, diversité, etc.)."""
    df = matches.copy()

    for side in ("blue", "red"):
        # Nombre de rôles distincts remplis (devrait être 5, sinon match incomplet)
        role_cols = [f"{side}_{role}_champion_id" for role in ("top", "jungle", "middle", "bottom", "utility")]
        df[f"{side}_roles_filled"] = df[role_cols].notna().sum(axis=1)

        # Diversité : nombre de champions uniques dans l'équipe
        df[f"{side}_unique_champions"] = df[role_cols].nunique(axis=1)

    return df


def compute_matchup_winrates(
    matches: pd.DataFrame,
    min_games: int = 3,
) -> pd.DataFrame:
    """Calcule le winrate de chaque champion CONTRE son vis-à-vis (même rôle).

    Pour un match M à l'instant T et un rôle r :
    - blue_{r}_matchup_winrate = winrate du champion blue de r CONTRE le
      champion red de r, sur les matchs strictement antérieurs à T où ce
      duo precise (champion, adversaire) s'est rencontre.
    - red_{r}_matchup_winrate = l'inverse (winrate du champion red contre
      le champion blue).
    - *_matchup_games = nombre de rencontres anterieures (fiabilite).

    Si moins de `min_games` rencontres anterieures, la valeur est NaN
    (imputation neutre a 0.5 faite par le pipeline).

    Un matchup_winrate eleve (ex: 0.70 avec 10 games) indique un counterpick.
    """
    df = matches.sort_values("game_creation_timestamp").reset_index(drop=True)

    roles = ("top", "jungle", "middle", "bottom", "utility")
    # Historique : (champion_id, opponent_id) -> liste de (timestamp, win du champion)
    matchup_history: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    records = []
    for row in df.itertuples(index=False):
        current_ts = row.game_creation_timestamp
        blue_win = row.blue_win
        record = {"match_id": row.match_id}

        for role in roles:
            blue_champ = getattr(row, f"blue_{role}_champion_id", None)
            red_champ = getattr(row, f"red_{role}_champion_id", None)
            if blue_champ is None or red_champ is None or pd.isna(blue_champ) or pd.isna(red_champ):
                continue
            blue_champ, red_champ = int(blue_champ), int(red_champ)

            # Winrate du champion blue contre le champion red
            past_blue = [w for ts, w in matchup_history[(blue_champ, red_champ)] if ts < current_ts]
            # Winrate du champion red contre le champion blue
            past_red = [w for ts, w in matchup_history[(red_champ, blue_champ)] if ts < current_ts]

            record[f"blue_{role}_matchup_winrate"] = (
                sum(past_blue) / len(past_blue) if len(past_blue) >= min_games else None
            )
            record[f"red_{role}_matchup_winrate"] = (
                sum(past_red) / len(past_red) if len(past_red) >= min_games else None
            )
            record[f"blue_{role}_matchup_games"] = len(past_blue)
            record[f"red_{role}_matchup_games"] = len(past_red)

        records.append(record)

        # Met a jour l'historique APRES calcul (leakage-free)
        for role in roles:
            blue_champ = getattr(row, f"blue_{role}_champion_id", None)
            red_champ = getattr(row, f"red_{role}_champion_id", None)
            if blue_champ is None or red_champ is None or pd.isna(blue_champ) or pd.isna(red_champ):
                continue
            blue_champ, red_champ = int(blue_champ), int(red_champ)
            matchup_history[(blue_champ, red_champ)].append((current_ts, blue_win))
            matchup_history[(red_champ, blue_champ)].append((current_ts, 1 - blue_win))

    matchups_df = pd.DataFrame(records)
    wr_cols = [c for c in matchups_df.columns if c.endswith("_matchup_winrate")]
    if wr_cols:
        coverage = matchups_df[wr_cols].notna().mean().mean()
        logger.info(f"Matchups calcules — couverture: {coverage:.1%} des slots (min_games={min_games})")
    return matchups_df


def build_champion_features(
    matches: pd.DataFrame,
    min_games_for_winrate: int = 5,
    min_games_for_matchup: int = 3,
) -> pd.DataFrame:
    """Pipeline features champions complet : winrates globaux + matchups."""
    df = build_team_composition_features(matches)
    winrates = compute_champion_winrates(df, min_games=min_games_for_winrate)
    df = df.merge(winrates, on="match_id", how="left")
    matchups = compute_matchup_winrates(df, min_games=min_games_for_matchup)
    df = df.merge(matchups, on="match_id", how="left")
    return df
