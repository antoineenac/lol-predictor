"""Tests de non-régression : versions O(n) optimisées vs implémentation de référence.

Les fonctions optimisées de champion_features.py (batch par timestamp + compteurs
courants) doivent produire des résultats STRICTEMENT identiques à l'algorithme de
référence (scan de liste avec filtre ts < current_ts), y compris sur des matchs
ayant des timestamps dupliqués (les matchs de même timestamp ne doivent PAS se
voir mutuellement — sémantique anti-leakage stricte).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.feature_engineering.champion_features import (
    compute_champion_winrates,
    compute_matchup_winrates,
)

ROLES = ("top", "jungle", "middle", "bottom", "utility")


def _make_matches(n: int, seed: int = 42, duplicate_ts: bool = True) -> pd.DataFrame:
    """Fixture synthétique : n matchs avec champions aléatoires et timestamps
    volontairement dupliqués pour tester la sémantique stricte ts < current_ts."""
    import random

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = {
            "match_id": f"M{i}",
            # Timestamps dupliqués : plusieurs matchs partagent le même ts
            "game_creation_timestamp": (i // 3) * 1000 if duplicate_ts else i * 1000,
            "blue_win": rng.randint(0, 1),
        }
        for role in ROLES:
            row[f"blue_{role}_champion_id"] = rng.randint(1, 20)
            row[f"red_{role}_champion_id"] = rng.randint(1, 20)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Implémentations de référence (algorithme original, lent mais correct)
# ---------------------------------------------------------------------------


def _reference_champion_winrates(matches: pd.DataFrame, min_games: int) -> pd.DataFrame:
    df = matches.sort_values("game_creation_timestamp").reset_index(drop=True)
    history: dict[int, list[tuple[int, int]]] = {}
    records = []
    for row in df.itertuples(index=False):
        current_ts = row.game_creation_timestamp
        record = {"match_id": row.match_id}
        for role in ROLES:
            for side in ("blue", "red"):
                champ = getattr(row, f"{side}_{role}_champion_id", None)
                if champ is None or pd.isna(champ):
                    continue
                champ = int(champ)
                past = [w for ts, w in history.get(champ, []) if ts < current_ts]
                record[f"{side}_{role}_champion_winrate"] = (
                    sum(past) / len(past) if len(past) >= min_games else None
                )
                record[f"{side}_{role}_champion_games"] = len(past)
        records.append(record)
        for role in ROLES:
            for side in ("blue", "red"):
                champ = getattr(row, f"{side}_{role}_champion_id", None)
                if champ is None or pd.isna(champ):
                    continue
                won = row.blue_win if side == "blue" else 1 - row.blue_win
                history.setdefault(int(champ), []).append((current_ts, won))
    return pd.DataFrame(records)


def _reference_matchup_winrates(matches: pd.DataFrame, min_games: int) -> pd.DataFrame:
    df = matches.sort_values("game_creation_timestamp").reset_index(drop=True)
    history: dict[tuple[int, int], list[tuple[int, int]]] = {}
    records = []
    for row in df.itertuples(index=False):
        current_ts = row.game_creation_timestamp
        blue_win = row.blue_win
        record = {"match_id": row.match_id}
        for role in ROLES:
            b = getattr(row, f"blue_{role}_champion_id", None)
            r = getattr(row, f"red_{role}_champion_id", None)
            if b is None or r is None or pd.isna(b) or pd.isna(r):
                continue
            b, r = int(b), int(r)
            past_b = [w for ts, w in history.get((b, r), []) if ts < current_ts]
            past_r = [w for ts, w in history.get((r, b), []) if ts < current_ts]
            record[f"blue_{role}_matchup_winrate"] = (
                sum(past_b) / len(past_b) if len(past_b) >= min_games else None
            )
            record[f"red_{role}_matchup_winrate"] = (
                sum(past_r) / len(past_r) if len(past_r) >= min_games else None
            )
            record[f"blue_{role}_matchup_games"] = len(past_b)
            record[f"red_{role}_matchup_games"] = len(past_r)
        records.append(record)
        for role in ROLES:
            b = getattr(row, f"blue_{role}_champion_id", None)
            r = getattr(row, f"red_{role}_champion_id", None)
            if b is None or r is None or pd.isna(b) or pd.isna(r):
                continue
            b, r = int(b), int(r)
            history.setdefault((b, r), []).append((current_ts, blue_win))
            history.setdefault((r, b), []).append((current_ts, 1 - blue_win))
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Helpers de comparaison
# ---------------------------------------------------------------------------


def _assert_frames_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Compare deux DataFrames de features : mêmes match_id dans le même ordre,
    mêmes valeurs (None/NaN compris)."""
    assert list(actual["match_id"]) == list(expected["match_id"]), "ordre des match_id différent"
    cols = [c for c in expected.columns if c != "match_id"]
    assert set(cols) == set(c for c in actual.columns if c != "match_id"), "colonnes différentes"
    for col in cols:
        a, e = actual[col], expected[col]
        for idx in range(len(e)):
            av, ev = a.iloc[idx], e.iloc[idx]
            if ev is None or (isinstance(ev, float) and pd.isna(ev)):
                assert av is None or pd.isna(av), f"{col}[{idx}]: attendu None/NaN, obtenu {av}"
            else:
                assert av == pytest.approx(ev), f"{col}[{idx}]: attendu {ev}, obtenu {av}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("min_games", [1, 3, 5])
def test_champion_winrates_optimized_matches_reference(min_games: int) -> None:
    matches = _make_matches(120, seed=7, duplicate_ts=True)
    expected = _reference_champion_winrates(matches, min_games)
    actual = compute_champion_winrates(matches, min_games=min_games)
    _assert_frames_equal(actual, expected)


@pytest.mark.parametrize("min_games", [1, 3, 5])
def test_matchup_winrates_optimized_matches_reference(min_games: int) -> None:
    matches = _make_matches(120, seed=11, duplicate_ts=True)
    expected = _reference_matchup_winrates(matches, min_games)
    actual = compute_matchup_winrates(matches, min_games=min_games)
    _assert_frames_equal(actual, expected)


def test_duplicate_timestamps_do_not_see_each_other() -> None:
    """Régression anti-leakage : des matchs de même timestamp ne doivent pas
    apparaître dans les features l'un de l'autre."""
    matches = pd.DataFrame(
        [
            {
                "match_id": "A",
                "game_creation_timestamp": 1000,
                "blue_win": 1,
                **{f"blue_{r}_champion_id": 1 for r in ROLES},
                **{f"red_{r}_champion_id": 2 for r in ROLES},
            },
            {
                "match_id": "B",
                "game_creation_timestamp": 1000,  # même timestamp que A
                "blue_win": 0,
                **{f"blue_{r}_champion_id": 1 for r in ROLES},
                **{f"red_{r}_champion_id": 2 for r in ROLES},
            },
            {
                "match_id": "C",
                "game_creation_timestamp": 2000,  # postérieur
                "blue_win": 1,
                **{f"blue_{r}_champion_id": 1 for r in ROLES},
                **{f"red_{r}_champion_id": 2 for r in ROLES},
            },
        ]
    )
    result = compute_champion_winrates(matches, min_games=1).set_index("match_id")
    # A et B (même ts) : aucun historique → games = 0
    assert result.loc["A", "blue_top_champion_games"] == 0
    assert result.loc["B", "blue_top_champion_games"] == 0
    # C voit A et B : champion 1 présent dans les 5 rôles blue des 2 matchs
    # → 10 games antérieurs stricts (5 rôles × 2 matchs)
    assert result.loc["C", "blue_top_champion_games"] == 10
    # champion 1 a gagné A (blue_win=1, 5 rôles) et perdu B (blue_win=0, 5 rôles)
    # → winrate 5/10 = 0.5
    assert result.loc["C", "blue_top_champion_winrate"] == pytest.approx(0.5)


def test_empty_and_single_match() -> None:
    """Cas limites : DataFrame vide et match unique."""
    empty = pd.DataFrame(
        columns=["match_id", "game_creation_timestamp", "blue_win"]
        + [f"{s}_{r}_champion_id" for s in ("blue", "red") for r in ROLES]
    )
    result = compute_champion_winrates(empty, min_games=1)
    assert len(result) == 0

    single = _make_matches(1, seed=3)
    result = compute_champion_winrates(single, min_games=1)
    assert len(result) == 1
    # Premier match : aucun historique
    assert result.iloc[0]["blue_top_champion_games"] == 0
