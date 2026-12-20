"""Tests du feature engineering : encodage, leakage temporel, agrégation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_engineering.player_features import encode_rank, compute_historical_features
from src.feature_engineering.encoder import (
    decode_rank_score,
    format_match_prompt,
    format_training_example,
)
from src.feature_engineering.pipeline import aggregate_team_features

# ---------------------------------------------------------------------------
# Encodage du rang
# ---------------------------------------------------------------------------


class TestRankEncoding:
    def test_encode_rank_gold(self):
        f = encode_rank("GOLD", "II", 75)
        # GOLD = tier 3 -> 3*400 + division II (2)*100 + 75 = 1475
        assert f["rank_score"] == 1475
        assert f["is_unranked"] == 0

    def test_encode_rank_unranked(self):
        f = encode_rank(None, None, None)
        assert f["rank_score"] is None
        assert f["is_unranked"] == 1

    def test_decode_rank_score_roundtrip(self):
        """decode_rank_score(encode_rank(x)) doit redonner un label cohérent."""
        f = encode_rank("GOLD", "II", 75)
        label = decode_rank_score(f["rank_score"])
        assert "Or" in label
        assert "II" in label
        assert "75" in label

    def test_decode_rank_score_zero(self):
        assert decode_rank_score(0) == "non classé"
        assert decode_rank_score(None) == "non classé"

    def test_decode_master(self):
        # Master = tier 7 -> 7*400 + lp
        label = decode_rank_score(7 * 400 + 50)
        assert "Master" in label


# ---------------------------------------------------------------------------
# Leakage temporel — le point critique
# ---------------------------------------------------------------------------


def _make_context(puuid: str, match_id: str, ts: int, win: bool, kills: int = 5) -> dict:
    return {
        "puuid": puuid,
        "match_id": match_id,
        "champion_id": 266,
        "champion_name": "Aatrox",
        "team_id": 100,
        "team_position": "TOP",
        "win": win,
        "rank_tier": "GOLD",
        "rank_division": "II",
        "rank_lp": 50,
        "rank_tier_numeric": 3,
        "champion_mastery_level": 5,
        "champion_mastery_points": 50000,
        "kills": kills,
        "deaths": 3,
        "assists": 7,
        "cs": 200,
        "gold_earned": 15000,
        "damage_to_champions": 25000,
        "vision_score": 30,
        "game_duration_seconds": 1800,
        "patch_version": "14.1",
        "queue_id": 420,
        "game_creation_timestamp": ts,
    }


class TestNoLeakage:
    def test_first_match_has_no_history(self):
        """Le tout premier match d'un joueur ne doit avoir AUCUN historique."""
        contexts = pd.DataFrame([_make_context("p1", "m1", ts=1000, win=True)])
        feats = compute_historical_features(contexts)
        row = feats[feats["match_id"] == "m1"].iloc[0]
        assert row["has_history"] == 0
        assert row["hist_winrate"] is None or pd.isna(row["hist_winrate"])

    def test_history_excludes_current_match(self):
        """Les features du match M ne doivent pas inclure le résultat de M."""
        contexts = pd.DataFrame(
            [
                _make_context("p1", "m1", ts=1000, win=True, kills=10),
                _make_context("p1", "m2", ts=2000, win=False, kills=0),
                _make_context("p1", "m3", ts=3000, win=True, kills=5),
            ]
        )
        feats = compute_historical_features(contexts)

        # Pour m2, l'historique = {m1} uniquement : winrate = 1.0 (m1 gagné)
        row_m2 = feats[feats["match_id"] == "m2"].iloc[0]
        assert row_m2["hist_winrate"] == 1.0
        assert row_m2["hist_avg_kills"] == 10.0  # Seulement m1

        # Pour m3, l'historique = {m1, m2} : winrate = 0.5
        row_m3 = feats[feats["match_id"] == "m3"].iloc[0]
        assert row_m3["hist_winrate"] == 0.5
        assert row_m3["history_count"] == 2

    def test_history_window_respected(self):
        """La fenêtre glissante ne doit pas dépasser `window` matchs."""
        contexts = pd.DataFrame(
            [_make_context("p1", f"m{i}", ts=1000 * i, win=True) for i in range(1, 16)]  # 15 matchs
        )
        feats = compute_historical_features(contexts, window=10)
        last = feats[feats["match_id"] == "m15"].iloc[0]
        assert last["history_count"] == 10  # Pas 14


# ---------------------------------------------------------------------------
# Agrégation équipe — non-régression du bug d'écrasement blue/red
# ---------------------------------------------------------------------------


class TestTeamAggregation:
    def _make_player_feats(self) -> pd.DataFrame:
        rows = []
        for team_id, base_score in ((100, 1000), (200, 2000)):
            for i, role in enumerate(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]):
                rows.append(
                    {
                        "puuid": f"p{team_id}_{i}",
                        "match_id": "m1",
                        "team_id": team_id,
                        "team_position": role,
                        "champion_id": 266 + i,
                        "rank_score": base_score + i * 10,
                        "rank_tier_numeric": 3,
                        "rank_lp": 50,
                        "is_unranked": 0,
                        "elo_rating": 1500.0 + (base_score - 1000) / 10 + i * 5,
                        "elo_games": 10 + i,
                        "mastery_level": 5,
                        "mastery_points_log": 10.0,
                        "has_history": 1,
                        "history_count": 5,
                        "hist_winrate": 0.5,
                        "hist_avg_kda": 2.5,
                        "hist_avg_cs": 200.0,
                        "hist_champion_games": 3,
                        "hist_champion_winrate": 0.6,
                        "hist_role_games": 10,
                    }
                )
        return pd.DataFrame(rows)

    def test_one_row_per_match(self):
        """Une ligne par match (pas de duplication blue/red)."""
        feats = self._make_player_feats()
        result = aggregate_team_features(feats)
        assert len(result) == 1
        assert result["match_id"].iloc[0] == "m1"

    def test_blue_and_red_both_populated(self):
        """Non-régression : les features blue ne doivent PAS être écrasées par NaN."""
        feats = self._make_player_feats()
        result = aggregate_team_features(feats)
        row = result.iloc[0]

        # Blue : base 1000, mean des 5 joueurs = 1000 + (0+10+20+30+40)/5 = 1020
        assert row["blue_rank_score_mean"] == pytest.approx(1020.0)
        # Red : base 2000 -> mean = 2020
        assert row["red_rank_score_mean"] == pytest.approx(2020.0)

        # Features par rôle des DEUX côtés
        assert row["blue_top_rank_score"] == 1000
        assert row["red_top_rank_score"] == 2000
        assert row["blue_utility_rank_score"] == 1040
        assert row["red_utility_rank_score"] == 2040

    def test_no_nan_in_aggregated_features(self):
        feats = self._make_player_feats()
        result = aggregate_team_features(feats)
        numeric = result.select_dtypes("number")
        assert not numeric.isna().any().any()


# ---------------------------------------------------------------------------
# Encoder JEV
# ---------------------------------------------------------------------------


class TestJEVEncoder:
    def _sample_match(self) -> dict:
        return {
            "match_id": "m1",
            "patch_version": "14.2",
            "blue_win": 1,
            "blue_top_champion_name": "Aatrox",
            "blue_top_rank_score": 1475.0,
            "blue_top_mastery_level": 7.0,
            "blue_top_hist_champion_games": 12.0,
            "blue_top_champion_winrate": 0.55,
            "blue_jungle_champion_name": "LeeSin",
            "blue_jungle_rank_score": 2100.0,
            "blue_jungle_mastery_level": 5.0,
            "blue_jungle_hist_champion_games": 3.0,
            "blue_jungle_champion_winrate": 0.5,
            "blue_middle_champion_name": "Ahri",
            "blue_middle_rank_score": 1300.0,
            "blue_middle_mastery_level": 4.0,
            "blue_middle_hist_champion_games": 0.0,
            "blue_middle_champion_winrate": 0.5,
            "blue_bottom_champion_name": "Jinx",
            "blue_bottom_rank_score": 1600.0,
            "blue_bottom_mastery_level": 6.0,
            "blue_bottom_hist_champion_games": 8.0,
            "blue_bottom_champion_winrate": 0.6,
            "blue_utility_champion_name": "Thresh",
            "blue_utility_rank_score": 1500.0,
            "blue_utility_mastery_level": 5.0,
            "blue_utility_hist_champion_games": 5.0,
            "blue_utility_champion_winrate": 0.5,
            "blue_rank_score_mean": 1595.0,
            "blue_hist_winrate_mean": 0.52,
            "red_top_champion_name": "Garen",
            "red_top_rank_score": 1200.0,
            "red_top_mastery_level": 3.0,
            "red_top_hist_champion_games": 2.0,
            "red_top_champion_winrate": 0.45,
            "red_jungle_champion_name": "Vi",
            "red_jungle_rank_score": 1100.0,
            "red_jungle_mastery_level": 4.0,
            "red_jungle_hist_champion_games": 1.0,
            "red_jungle_champion_winrate": 0.5,
            "red_middle_champion_name": "Zed",
            "red_middle_rank_score": 1400.0,
            "red_middle_mastery_level": 6.0,
            "red_middle_hist_champion_games": 20.0,
            "red_middle_champion_winrate": 0.55,
            "red_bottom_champion_name": "Ashe",
            "red_bottom_rank_score": 1000.0,
            "red_bottom_mastery_level": 2.0,
            "red_bottom_hist_champion_games": 0.0,
            "red_bottom_champion_winrate": 0.5,
            "red_utility_champion_name": "Nami",
            "red_utility_rank_score": 900.0,
            "red_utility_mastery_level": 3.0,
            "red_utility_hist_champion_games": 4.0,
            "red_utility_champion_winrate": 0.5,
            "red_rank_score_mean": 1140.0,
            "red_hist_winrate_mean": 0.48,
        }

    def test_prompt_contains_both_teams(self):
        prompt = format_match_prompt(self._sample_match())
        assert "Équipe BLEUE" in prompt
        assert "Équipe ROUGE" in prompt
        assert "Aatrox" in prompt
        assert "Garen" in prompt

    def test_prompt_decodes_ranks(self):
        prompt = format_match_prompt(self._sample_match())
        assert "Or II 75 LP" in prompt  # 1475 décodé
        assert "non classé" not in prompt

    def test_prompt_shows_mastery_and_experience(self):
        prompt = format_match_prompt(self._sample_match())
        assert "maîtrise 7" in prompt
        assert "12 parties sur ce champion" in prompt

    def test_training_example_structure(self):
        example = format_training_example(self._sample_match())
        assert example["winner"] == "blue"
        assert example["output"]["blue_win"] == 1.0
        assert example["output"]["red_win"] == 0.0
        assert "input" in example

    def test_training_example_red_win(self):
        match = self._sample_match()
        match["blue_win"] = 0
        example = format_training_example(match)
        assert example["winner"] == "red"
        assert example["output"]["red_win"] == 1.0
