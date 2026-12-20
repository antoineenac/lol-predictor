"""Rating Elo glissant par joueur — reconstruit sans leakage temporel.

Contrast avec le rang snapshot (League-V4 = valeur *actuelle* du joueur, donc
inutilisable comme feature pré-match pour un vieux match) : le rating Elo est
recalculé exclusivement à partir des résultats des matchs **strictement
antérieurs**. C'est une feature pré-match rigoureuse, gratuite (aucun appel
API supplémentaire — les résultats des matchs sont déjà collectés) et
probablement plus prédictive qu'un rang périmé.

Principe :
- Chaque joueur démarre à `initial_rating` (1500) avec `elo_games = 0`.
- Pour un match M, la feature `elo_rating` d'un joueur est son rating AVANT M.
- Après le match, les ratings des participants sont mis à jour en zero-sum
  selon le résultat (score attendu depuis les moyennes d'équipe, K-factor 32).
- Les matchs partageant le même timestamp sont traités en deux phases
  (features de tous, puis updates de tous) pour garantir l'anti-leakage
  même en cas d'égalité de timestamps.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import pandas as pd

logger = logging.getLogger(__name__)

INITIAL_RATING = 1500.0
K_FACTOR = 32.0
SCALE = 400.0


def _expected_score(rating_a: float, rating_b: float) -> float:
    """Score attendu de l'équipe A contre l'équipe B (courbe logistique Elo)."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / SCALE))


def compute_elo_features(
    contexts: pd.DataFrame,
    k: float = K_FACTOR,
    initial_rating: float = INITIAL_RATING,
) -> pd.DataFrame:
    """Calcule `elo_rating` (pré-match) et `elo_games` par (joueur, match).

    Args:
        contexts: DataFrame des contextes joueurs (une ligne par joueur/match)
            avec au minimum les colonnes : puuid, match_id, team_id, win,
            game_creation_timestamp.
        k: K-factor de la mise à jour Elo.
        initial_rating: Rating de départ pour un joueur sans historique.

    Returns:
        DataFrame (puuid, match_id, elo_rating, elo_games), une ligne par
        contexte d'entrée. `elo_rating` est toujours le rating AVANT le match.
    """
    df = contexts[["puuid", "match_id", "team_id", "win", "game_creation_timestamp"]].copy()
    df = df.sort_values("game_creation_timestamp", kind="mergesort").reset_index(drop=True)

    ratings: dict[str, float] = defaultdict(lambda: initial_rating)
    games: dict[str, int] = defaultdict(int)

    # Regroupe les lignes par match, dans l'ordre temporel
    match_rows: list[tuple[int, str, pd.DataFrame]] = []
    for match_id, group in df.groupby("match_id", sort=False):
        ts = int(group["game_creation_timestamp"].iloc[0])
        match_rows.append((ts, match_id, group))
    match_rows.sort(key=lambda t: t[0])

    records: list[dict] = []

    # Traitement par groupe de timestamp : phase features puis phase updates
    i = 0
    n = len(match_rows)
    while i < n:
        ts = match_rows[i][0]
        j = i
        while j < n and match_rows[j][0] == ts:
            j += 1
        group_matches = match_rows[i:j]

        # Phase 1 : features pré-match pour TOUS les matchs du timestamp
        pending: list[tuple[pd.DataFrame, float]] = []
        for _ts, match_id, rows in group_matches:
            blue = rows[rows["team_id"] == 100]
            red = rows[rows["team_id"] != 100]
            blue_avg = (
                sum(ratings[p] for p in blue["puuid"]) / len(blue) if len(blue) else initial_rating
            )
            red_avg = (
                sum(ratings[p] for p in red["puuid"]) / len(red) if len(red) else initial_rating
            )

            for row in rows.itertuples(index=False):
                records.append(
                    {
                        "puuid": row.puuid,
                        "match_id": match_id,
                        "elo_rating": ratings[row.puuid],
                        "elo_games": games[row.puuid],
                    }
                )

            # Delta zero-sum calculé sur les moyennes d'équipe
            blue_win = bool(blue["win"].iloc[0]) if len(blue) else False
            expected_blue = _expected_score(blue_avg, red_avg)
            actual_blue = 1.0 if blue_win else 0.0
            delta = k * (actual_blue - expected_blue)
            pending.append((rows, delta))

        # Phase 2 : updates APRES les features de tout le groupe de timestamp
        for rows, delta in pending:
            for row in rows.itertuples(index=False):
                if row.team_id == 100:
                    ratings[row.puuid] += delta
                else:
                    ratings[row.puuid] -= delta
                games[row.puuid] += 1

        i = j

    features_df = pd.DataFrame(records)
    logger.info(
        f"Elo calculé : {len(features_df)} contextes, "
        f"{features_df['puuid'].nunique()} joueurs (K={k}, init={initial_rating})"
    )
    return features_df
