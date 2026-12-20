"""Tests pour le rating Elo glissant (elo_features) — anti-leakage inclus.

Lancement : pytest tests/test_elo_features.py -v
"""

from __future__ import annotations

import pandas as pd
import pytest

try:
    from src.feature_engineering.elo_features import (
        INITIAL_RATING,
        K_FACTOR,
        compute_elo_features,
    )
    from src.feature_engineering.player_features import build_player_features
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.feature_engineering.elo_features import (
        INITIAL_RATING,
        K_FACTOR,
        compute_elo_features,
    )
    from src.feature_engineering.player_features import build_player_features


def make_contexts(rows: list[dict]) -> pd.DataFrame:
    """Construit un DataFrame de contextes minimaux pour compute_elo_features."""
    return pd.DataFrame(rows)


def duel(match_id: str, ts: int, winner: str, loser: str) -> list[dict]:
    """Un match 1v1 : winner en blue (team 100), loser en red (team 200)."""
    return [
        {
            "puuid": winner,
            "match_id": match_id,
            "team_id": 100,
            "win": True,
            "game_creation_timestamp": ts,
        },
        {
            "puuid": loser,
            "match_id": match_id,
            "team_id": 200,
            "win": False,
            "game_creation_timestamp": ts,
        },
    ]


def rating_of(features: pd.DataFrame, puuid: str, match_id: str) -> float:
    """Extrait le elo_rating pré-match d'un joueur pour un match."""
    row = features[(features["puuid"] == puuid) & (features["match_id"] == match_id)]
    assert len(row) == 1
    return float(row["elo_rating"].iloc[0])


# ---------------------------------------------------------------------------
# Comportement de base
# ---------------------------------------------------------------------------


def test_first_match_uses_initial_rating():
    """Premier match d'un joueur : rating initial, 0 game d'historique."""
    ctx = make_contexts(duel("M1", 1000, "alice", "bob"))
    features = compute_elo_features(ctx)

    assert rating_of(features, "alice", "M1") == INITIAL_RATING
    assert rating_of(features, "bob", "M1") == INITIAL_RATING
    row = features[features["puuid"] == "alice"].iloc[0]
    assert row["elo_games"] == 0


def test_winner_gains_loser_loses_zero_sum():
    """Après une victoire, le gagnant monte, le perdant descend, zero-sum."""
    ctx = make_contexts(duel("M1", 1000, "alice", "bob") + duel("M2", 2000, "alice", "bob"))
    features = compute_elo_features(ctx)

    # M2 : alice a gagné M1 -> au-dessus de 1500 ; bob en dessous
    alice_m2 = rating_of(features, "alice", "M2")
    bob_m2 = rating_of(features, "bob", "M2")
    assert alice_m2 > INITIAL_RATING
    assert bob_m2 < INITIAL_RATING
    # Zero-sum : les écarts se compensent exactement
    assert (alice_m2 - INITIAL_RATING) == pytest.approx(INITIAL_RATING - bob_m2)
    # K=32, expected=0.5 (ratings égaux) -> delta = 16
    assert alice_m2 == pytest.approx(INITIAL_RATING + K_FACTOR * 0.5)


def test_elo_games_counts_prior_matches():
    """elo_games compte les matchs strictement antérieurs."""
    ctx = make_contexts(
        duel("M1", 1000, "alice", "bob")
        + duel("M2", 2000, "alice", "bob")
        + duel("M3", 3000, "alice", "bob")
    )
    features = compute_elo_features(ctx)

    games = features[features["puuid"] == "alice"].set_index("match_id")["elo_games"]
    assert games["M1"] == 0
    assert games["M2"] == 1
    assert games["M3"] == 2


# ---------------------------------------------------------------------------
# Anti-leakage (test décisif)
# ---------------------------------------------------------------------------


def test_current_match_outcome_does_not_affect_its_own_rating():
    """Le résultat du match M ne doit PAS influencer le rating utilisé pour M.

    Construction : alice gagne M1, perd M2, gagne M3.
    - Le rating pré-M3 dépend de M1 et M2 (vérifié par valeur exacte).
    - Inverser le résultat de M3 ne change PAS le rating pré-M3 (anti-leakage).
    - Inverser le résultat de M2 change le rating pré-M3 (M2 est bien inclus).
    """
    base = duel("M1", 1000, "alice", "bob") + duel("M2", 2000, "bob", "alice")

    # Rating pré-M3 attendu, calculé à la main :
    # M1 : ratings égaux -> expected 0.5, alice gagne -> delta +16
    #   alice 1516, bob 1484
    # M2 : alice (blue) perd. expected_alice = 1/(1+10^((1484-1516)/400))
    #   = 1/(1+10^-0.08) ≈ 0.54592 ; delta = 32*(0 - 0.54592) ≈ -17.47
    #   alice ≈ 1498.53
    expected_alice_m2 = 1.0 / (1.0 + 10.0 ** ((1484.0 - 1516.0) / 400.0))
    expected_alice_m3 = 1516.0 + K_FACTOR * (0.0 - expected_alice_m2)

    ctx_win_m3 = make_contexts(base + duel("M3", 3000, "alice", "bob"))
    ctx_lose_m3 = make_contexts(base + duel("M3", 3000, "bob", "alice"))

    f_win = compute_elo_features(ctx_win_m3)
    f_lose = compute_elo_features(ctx_lose_m3)

    # Valeur exacte conforme au calcul manuel (M1 + M2 inclus)
    assert rating_of(f_win, "alice", "M3") == pytest.approx(expected_alice_m3)
    # Anti-leakage : le résultat de M3 n'influence pas le rating pré-M3
    assert rating_of(f_win, "alice", "M3") == pytest.approx(rating_of(f_lose, "alice", "M3"))

    # Contrôle : inverser M2 DOIT changer le rating pré-M3 (M2 est bien pris en compte)
    ctx_flip_m2 = make_contexts(
        duel("M1", 1000, "alice", "bob")
        + duel("M2", 2000, "alice", "bob")
        + duel("M3", 3000, "alice", "bob")
    )
    f_flip = compute_elo_features(ctx_flip_m2)
    assert rating_of(f_flip, "alice", "M3") != pytest.approx(rating_of(f_win, "alice", "M3"))


def test_same_timestamp_matches_use_pre_timestamp_ratings():
    """Deux matchs au même timestamp : features calculées avant tout update."""
    # Cas pathologique : le même joueur dans deux matchs au même timestamp.
    # Sans la deux-phase, le rating de M2 inclurait le résultat de M1 (leakage).
    rows = [
        {
            "puuid": "alice",
            "match_id": "M1",
            "team_id": 100,
            "win": True,
            "game_creation_timestamp": 1000,
        },
        {
            "puuid": "bob",
            "match_id": "M1",
            "team_id": 200,
            "win": False,
            "game_creation_timestamp": 1000,
        },
        {
            "puuid": "alice",
            "match_id": "M2",
            "team_id": 100,
            "win": False,
            "game_creation_timestamp": 1000,
        },
        {
            "puuid": "carol",
            "match_id": "M2",
            "team_id": 200,
            "win": True,
            "game_creation_timestamp": 1000,
        },
    ]
    features = compute_elo_features(make_contexts(rows))

    # Les deux matchs sont au même timestamp : alice doit avoir le rating
    # initial dans LES DEUX (aucun update appliqué entre les features)
    assert rating_of(features, "alice", "M1") == INITIAL_RATING
    assert rating_of(features, "alice", "M2") == INITIAL_RATING


# ---------------------------------------------------------------------------
# Intégration dans build_player_features
# ---------------------------------------------------------------------------


def make_full_context(puuid: str, match_id: str, ts: int, team_id: int, win: bool) -> dict:
    """Contexte complet minimal pour build_player_features."""
    return {
        "puuid": puuid,
        "match_id": match_id,
        "champion_id": 103,
        "champion_name": "Ahri",
        "team_id": team_id,
        "team_position": "MIDDLE",
        "win": win,
        "rank_tier": "GOLD",
        "rank_division": "II",
        "rank_lp": 50,
        "rank_tier_numeric": 3,
        "champion_mastery_level": 7,
        "champion_mastery_points": 100000,
        "kills": 5,
        "deaths": 2,
        "assists": 7,
        "cs": 210,
        "gold_earned": 12000,
        "damage_to_champions": 20000,
        "vision_score": 30,
        "game_duration_seconds": 1800,
        "patch_version": "14.1",
        "queue_id": 420,
        "game_creation_timestamp": ts,
    }


def test_build_player_features_includes_elo_columns():
    """build_player_features expose elo_rating et elo_games."""
    rows = []
    for i, (winner, loser) in enumerate([("alice", "bob"), ("alice", "bob")], start=1):
        ts = i * 1000
        rows.append(make_full_context(winner, f"M{i}", ts, 100, True))
        rows.append(make_full_context(loser, f"M{i}", ts, 200, False))

    features = build_player_features(pd.DataFrame(rows))

    assert "elo_rating" in features.columns
    assert "elo_games" in features.columns
    alice = features[features["puuid"] == "alice"].set_index("match_id")
    assert alice.loc["M1", "elo_rating"] == INITIAL_RATING
    assert alice.loc["M2", "elo_rating"] > INITIAL_RATING  # a gagné M1
    assert alice.loc["M2", "elo_games"] == 1
