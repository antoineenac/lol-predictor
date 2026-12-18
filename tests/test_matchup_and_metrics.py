"""Tests des matchups, de l'encodeur option B et des métriques d'évaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_engineering.champion_features import compute_matchup_winrates
from src.feature_engineering.encoder import (
    build_structured_features_block,
    format_match_prompt,
)
from src.evaluation.metrics import (
    brier_score,
    calibration_table,
    evaluate_predictions,
    expected_calibration_error,
    temporal_train_test_split,
)


# ---------------------------------------------------------------------------
# Matchups — anti-leakage et conventions
# ---------------------------------------------------------------------------

def _make_match(match_id: str, ts: int, blue_top: int, red_top: int, blue_win: int) -> dict:
    row = {
        "match_id": match_id,
        "game_creation_timestamp": ts,
        "blue_win": blue_win,
    }
    for role in ("top", "jungle", "middle", "bottom", "utility"):
        row[f"blue_{role}_champion_id"] = blue_top if role == "top" else 100
        row[f"red_{role}_champion_id"] = red_top if role == "top" else 200
    return row


class TestMatchups:
    def test_no_matchup_history_initially(self):
        """Sans rencontres antérieures, pas de matchup winrate (NaN)."""
        df = pd.DataFrame([_make_match("m1", 1000, blue_top=1, red_top=2, blue_win=1)])
        result = compute_matchup_winrates(df, min_games=3)
        row = result.iloc[0]
        assert pd.isna(row["blue_top_matchup_winrate"])
        assert row["blue_top_matchup_games"] == 0

    def test_matchup_excludes_current_match(self):
        """Le matchup winrate d'un match ne doit pas inclure ce match."""
        df = pd.DataFrame([
            _make_match("m1", 1000, blue_top=1, red_top=2, blue_win=1),
            _make_match("m2", 2000, blue_top=1, red_top=2, blue_win=1),
            _make_match("m3", 3000, blue_top=1, red_top=2, blue_win=0),
            _make_match("m4", 4000, blue_top=1, red_top=2, blue_win=1),
        ])
        result = compute_matchup_winrates(df, min_games=3)

        # Pour m4 : 3 rencontres antérieures (m1, m2, m3), champion 1 a gagné m1, m2, perdu m3
        row_m4 = result[result["match_id"] == "m4"].iloc[0]
        assert row_m4["blue_top_matchup_games"] == 3
        assert row_m4["blue_top_matchup_winrate"] == pytest.approx(2 / 3)
        # Côté red : champion 2 a gagné 1 match sur 3
        assert row_m4["red_top_matchup_winrate"] == pytest.approx(1 / 3)

    def test_matchup_min_games_threshold(self):
        """En dessous de min_games, le winrate reste NaN."""
        df = pd.DataFrame([
            _make_match("m1", 1000, blue_top=1, red_top=2, blue_win=1),
            _make_match("m2", 2000, blue_top=1, red_top=2, blue_win=1),
        ])
        result = compute_matchup_winrates(df, min_games=3)
        row_m2 = result[result["match_id"] == "m2"].iloc[0]
        assert row_m2["blue_top_matchup_games"] == 1
        assert pd.isna(row_m2["blue_top_matchup_winrate"])  # 1 < 3

    def test_matchup_symmetry(self):
        """blue_matchup_winrate + red_matchup_winrate = 1 (même historique)."""
        df = pd.DataFrame([
            _make_match("m1", 1000, blue_top=1, red_top=2, blue_win=1),
            _make_match("m2", 2000, blue_top=1, red_top=2, blue_win=0),
            _make_match("m3", 3000, blue_top=1, red_top=2, blue_win=1),
            _make_match("m4", 4000, blue_top=1, red_top=2, blue_win=1),
        ])
        result = compute_matchup_winrates(df, min_games=3)
        row = result[result["match_id"] == "m4"].iloc[0]
        total = row["blue_top_matchup_winrate"] + row["red_top_matchup_winrate"]
        assert total == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Encodeur option B
# ---------------------------------------------------------------------------

class TestStructuredEncoder:
    def _match(self) -> dict:
        return {
            "patch_version": "14.2",
            "blue_win": 1,
            "diff_rank_score_mean": 320.5,
            "diff_hist_winrate_mean": 0.08,
            "diff_mastery_level_mean": 1.2,
            "diff_hist_avg_kda_mean": 0.5,
            "diff_hist_champion_games_mean": 2.0,
            "diff_unranked_count": 0.0,
            "blue_top_matchup_winrate": 0.65,
            "blue_top_matchup_games": 8,
            "red_top_matchup_winrate": 0.35,
            "red_top_matchup_games": 8,
            "blue_jungle_matchup_winrate": None,
            "red_jungle_matchup_winrate": 0.4,
            "red_jungle_matchup_games": 5,
            "blue_top_champion_name": "Aatrox",
            "blue_top_rank_score": 1500.0,
            "blue_top_mastery_level": 6.0,
            "blue_top_hist_champion_games": 10.0,
            "blue_top_champion_winrate": 0.55,
        }

    def test_structured_block_is_valid_json(self):
        block = build_structured_features_block(self._match())
        parsed = json.loads(block)  # Ne doit pas lever d'erreur
        assert "differential_features" in parsed
        assert parsed["differential_features"]["diff_rank_score_mean"] == 320.5

    def test_structured_block_matchup_convention(self):
        """La convention est toujours le winrate du champion BLEU du rôle."""
        block = build_structured_features_block(self._match())
        parsed = json.loads(block)
        matchups = parsed["blue_matchup_winrate_by_role"]
        assert matchups["top"] == 0.65  # Valeur blue directe
        # Jungle : seul red a de l'historique (0.4) -> inversé en 0.6 pour blue
        assert matchups["jungle"] == pytest.approx(0.6)

    def test_structured_block_empty_when_no_features(self):
        assert build_structured_features_block({"patch_version": "14.1"}) == ""

    def test_prompt_option_b_contains_structured_block(self):
        prompt = format_match_prompt(self._match(), include_structured=True)
        assert "Features clés" in prompt
        assert "diff_rank_score_mean" in prompt
        assert "blue_matchup_winrate_by_role" in prompt

    def test_prompt_option_a_excludes_structured_block(self):
        prompt = format_match_prompt(self._match(), include_structured=False)
        assert "Features clés" not in prompt
        assert "diff_rank_score_mean" not in prompt


# ---------------------------------------------------------------------------
# Métriques d'évaluation
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_brier_score_perfect(self):
        assert brier_score(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0

    def test_brier_score_worst(self):
        assert brier_score(np.array([0, 1]), np.array([1.0, 0.0])) == 1.0

    def test_calibration_perfect_model(self):
        """Un modèle parfait a une ECE nulle."""
        y_true = np.array([0] * 50 + [1] * 50)
        y_proba = np.array([0.0] * 50 + [1.0] * 50)
        assert expected_calibration_error(y_true, y_proba) == pytest.approx(0.0)

    def test_calibration_table_structure(self):
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9])
        table = calibration_table(y_true, y_proba, n_bins=5)
        assert len(table) > 0
        for bin_ in table:
            assert "predicted_mean" in bin_
            assert "actual_rate" in bin_
            assert "count" in bin_

    def test_evaluate_predictions_report(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.3, 0.7, 0.9, 0.4, 0.6])
        report = evaluate_predictions(y_true, y_proba, model_name="test")
        assert report.model_name == "test"
        assert report.n_samples == 6
        assert 0 <= report.accuracy <= 1
        assert 0 <= report.brier_score <= 1
        assert report.baseline_accuracy == pytest.approx(0.5)
        assert "Accuracy" in report.summary()

    def test_temporal_split_no_shuffle(self):
        """Le split temporel garde les matchs récents pour le test."""
        df = pd.DataFrame({
            "match_id": [f"m{i}" for i in range(10)],
            "game_creation_timestamp": list(range(10)),
            "blue_win": [0, 1] * 5,
        })
        train, test = temporal_train_test_split(df, test_ratio=0.2)
        assert len(train) == 8
        assert len(test) == 2
        # Les timestamps de test sont tous postérieurs à ceux de train
        assert test["game_creation_timestamp"].min() > train["game_creation_timestamp"].max()
