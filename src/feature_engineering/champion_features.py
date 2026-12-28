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
#: Rôles valides en minuscules (clés de colonnes `{side}_{role}_*`).
VALID_ROLE_KEYS = frozenset(r.lower() for r in ROLES)


def _participant_role_key(participant: dict) -> str | None:
    """Clé de rôle normalisée d'un participant, ou None si position invalide.

    Riot laisse ``teamPosition`` vide ("") et ``individualPosition`` à
    "Invalid" pour les joueurs AFK/leaver des parties remakees (ex. match
    de 135 s). Sans ce garde-fou, le joueur atterrissait dans des colonnes
    junk ``{side}__champion_*`` (rôle vide) et son vrai slot restait NaN →
    prompt JEV avec « nan » et missingness qui prédit le label à ~97 %.
    Repli sur ``individualPosition`` si ``teamPosition`` est absent.
    """
    raw = participant.get("teamPosition") or participant.get("individualPosition") or ""
    key = str(raw).strip().lower()
    return key if key in VALID_ROLE_KEYS else None


def load_matches(matches_dir: Path) -> pd.DataFrame:
    """Charge les matchs bruts en DataFrame aplati (une ligne par match).

    Les fichiers illisibles (JSON partiel en cours d'écriture par une collecte
    concurrente, corruption) sont ignorés avec un warning plutôt que de faire
    échouer tout le chargement.

    Les participants dont la position est invalide (``teamPosition`` vide /
    ``individualPosition`` "Invalid" — joueurs AFK des parties remakées) sont
    ignorés : leur slot de rôle reste NaN, ce qui permet en aval de filtrer
    ces matchs (rôles incomplets) au lieu de polluer les prompts/features.
    """
    records = []
    skipped = 0
    invalid_position_players = 0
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
                role = _participant_role_key(p)
                if role is None:
                    invalid_position_players += 1
                    continue  # slot de rôle laissé NaN → match filtré en aval
                record[f"{side}_{role}_champion_id"] = p["championId"]
                record[f"{side}_{role}_champion_name"] = p["championName"]
        except Exception as e:
            skipped += 1
            logger.warning(f"Match illisible ignoré {filepath.name}: {e}")
            continue
        records.append(record)
    if skipped:
        logger.warning(f"{skipped} matchs illisibles ignorés")
    if invalid_position_players:
        logger.warning(
            f"{invalid_position_players} participants à position invalide ignorés "
            "(AFK/remake) — leurs matchs auront des rôles incomplets (NaN)"
        )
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

    Implémentation O(n) : les matchs sont triés par timestamp et traités par
    batch de même timestamp — les compteurs courants ne contiennent que les
    matchs strictement antérieurs (les matchs de même timestamp ne se voient
    pas, comme le filtre `ts < current_ts` de la version de référence).
    Équivalence vérifiée par test de régression sur fixture avec timestamps
    dupliqués.

    Returns:
        DataFrame avec une colonne de winrate par slot (blue_top_champion_winrate, etc.)
    """
    df = matches.sort_values("game_creation_timestamp", kind="stable").reset_index(drop=True)

    slot_cols = [
        f"{side}_{role}_champion_id"
        for side in ("blue", "red")
        for role in ("top", "jungle", "middle", "bottom", "utility")
    ]

    # champion_id -> [games, wins] (matchs strictement antérieurs au batch courant)
    champ_stats: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    winrate_records = []
    pending: list[tuple[int, int]] = []
    current_ts = None

    def flush_pending() -> None:
        for champ_id, won in pending:
            st = champ_stats[champ_id]
            st[0] += 1
            st[1] += won
        pending.clear()

    for row in df.itertuples(index=False):
        ts = row.game_creation_timestamp
        if current_ts is None:
            current_ts = ts
        elif ts != current_ts:
            flush_pending()
            current_ts = ts
        blue_win = row.blue_win
        record = {"match_id": row.match_id}

        for slot in slot_cols:
            champ_id = getattr(row, slot)
            games, wins = champ_stats[champ_id]
            record[slot.replace("_champion_id", "_champion_winrate")] = (
                wins / games if games >= min_games else None
            )
            record[slot.replace("_champion_id", "_champion_games")] = games
            side = slot.split("_")[0]
            pending.append((champ_id, blue_win if side == "blue" else 1 - blue_win))

        winrate_records.append(record)

    flush_pending()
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

    Implémentation O(n) : batch par timestamp + compteurs courants, sémantique
    identique à la version de référence (matchs de même timestamp exclus par
    le filtre strict ts < current_ts). Équivalence vérifiée par test.
    """
    df = matches.sort_values("game_creation_timestamp", kind="stable").reset_index(drop=True)

    roles = ("top", "jungle", "middle", "bottom", "utility")
    # (champion_id, opponent_id) -> [games, wins du champion] (ts strictement antérieurs)
    matchup_stats: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])

    records = []
    pending: list[tuple[int, int, int]] = []
    current_ts = None

    def flush_pending() -> None:
        for a, b, won in pending:
            st = matchup_stats[(a, b)]
            st[0] += 1
            st[1] += won
        pending.clear()

    for row in df.itertuples(index=False):
        ts = row.game_creation_timestamp
        if current_ts is None:
            current_ts = ts
        elif ts != current_ts:
            flush_pending()
            current_ts = ts
        blue_win = row.blue_win
        record = {"match_id": row.match_id}

        for role in roles:
            blue_champ = getattr(row, f"blue_{role}_champion_id", None)
            red_champ = getattr(row, f"red_{role}_champion_id", None)
            if blue_champ is None or red_champ is None or pd.isna(blue_champ) or pd.isna(red_champ):
                continue
            blue_champ, red_champ = int(blue_champ), int(red_champ)

            games_b, wins_b = matchup_stats[(blue_champ, red_champ)]
            games_r, wins_r = matchup_stats[(red_champ, blue_champ)]
            record[f"blue_{role}_matchup_winrate"] = (
                wins_b / games_b if games_b >= min_games else None
            )
            record[f"red_{role}_matchup_winrate"] = (
                wins_r / games_r if games_r >= min_games else None
            )
            record[f"blue_{role}_matchup_games"] = games_b
            record[f"red_{role}_matchup_games"] = games_r
            pending.append((blue_champ, red_champ, blue_win))
            pending.append((red_champ, blue_champ, 1 - blue_win))

        records.append(record)

    flush_pending()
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
