"""Tests du join temporel des snapshots rang/mastery (anti-leakage strict).

Règle testée : pour une ligne (match M, joueur P), les champs snapshot sont
ceux du snapshot de P fetché STRICTEMENT avant le début de M
(fetched_at < game_creation_timestamp). Sinon → None + has_pre_match_snapshot=0.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.feature_engineering.temporal_contexts import apply_pre_match_snapshots


def _row(
    match_id: str,
    puuid: str,
    ts: int,
    fetched_at: int,
    tier: str | None,
    mastery: int | None,
    kills: int = 0,
) -> dict:
    return {
        "match_id": match_id,
        "puuid": puuid,
        "game_creation_timestamp": ts,
        "fetched_at": fetched_at,
        "rank_tier": tier,
        "rank_division": "I" if tier else None,
        "rank_lp": 50.0 if tier else None,
        "rank_tier_numeric": 3.0 if tier else None,
        "champion_mastery_level": mastery,
        "champion_mastery_points": (mastery or 0) * 1000 if mastery else None,
        "kills": kills,
        "win": True,
        "champion_id": 1,
        "team_id": 100,
        "team_position": "TOP",
    }


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestPreMatchSelection:
    def test_own_snapshot_when_fetched_before_match(self) -> None:
        """Snapshot fetché avant le début du match → utilisable pour ce match."""
        df = _df([_row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5)])
        out = apply_pre_match_snapshots(df)
        r = out.iloc[0]
        assert r["has_pre_match_snapshot"] == 1
        assert r["rank_tier"] == "GOLD"
        assert r["champion_mastery_level"] == 5
        assert r["snapshot_lag_ms"] == 500
        assert r["snapshot_source_match_id"] == "MA"

    def test_backfilled_row_uses_earlier_appearance(self) -> None:
        """Ligne dont le fetch est POSTérieur au match (backfill) → on prend le
        snapshot d'une apparition antérieure du joueur."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5),
                _row("MB", "P1", ts=2000, fetched_at=2500, tier="PLATINUM", mastery=7),
            ]
        )
        out = apply_pre_match_snapshots(df).set_index("match_id")
        # MB fetché à 2500 > début 2000 → snapshot de MA (fetché à 500)
        b = out.loc["MB"]
        assert b["has_pre_match_snapshot"] == 1
        assert b["rank_tier"] == "GOLD"
        assert b["champion_mastery_level"] == 5
        assert b["snapshot_lag_ms"] == 1500
        assert b["snapshot_source_match_id"] == "MA"

    def test_latest_pre_match_snapshot_wins(self) -> None:
        """Le snapshot pré-match le PLUS RÉCENT est retenu."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5),
                _row("MB", "P1", ts=2000, fetched_at=2500, tier="PLATINUM", mastery=7),
                _row("MC", "P1", ts=3000, fetched_at=3500, tier="DIAMOND", mastery=9),
            ]
        )
        out = apply_pre_match_snapshots(df).set_index("match_id")
        c = out.loc["MC"]
        # Candidats < 3000 : MA(500), MB(2500) → le plus récent = MB
        assert c["rank_tier"] == "PLATINUM"
        assert c["champion_mastery_level"] == 7
        assert c["snapshot_source_match_id"] == "MB"
        assert c["snapshot_lag_ms"] == 500

    def test_strict_inequality(self) -> None:
        """fetched_at == début du match ne qualifie PAS (strict <)."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5),
                _row("ME", "P1", ts=500, fetched_at=900, tier="DIAMOND", mastery=9),
            ]
        )
        out = apply_pre_match_snapshots(df).set_index("match_id")
        # ME démarre à 500 ; le snapshot de MA est fetché exactement à 500 → exclu
        e = out.loc["ME"]
        assert e["has_pre_match_snapshot"] == 0
        assert e["rank_tier"] is None or pd.isna(e["rank_tier"])

    def test_no_pre_match_snapshot_nulls_fields(self) -> None:
        """Aucune apparition antérieure → champs snapshot à None, stats intactes."""
        df = _df([_row("MD", "P1", ts=400, fetched_at=600, tier="DIAMOND", mastery=9, kills=7)])
        out = apply_pre_match_snapshots(df)
        r = out.iloc[0]
        assert r["has_pre_match_snapshot"] == 0
        assert r["rank_tier"] is None or pd.isna(r["rank_tier"])
        assert pd.isna(r["champion_mastery_level"])
        # Les stats du match ne sont JAMAIS modifiées
        assert r["kills"] == 7
        assert bool(r["win"]) is True

    def test_unknown_fetched_at_never_eligible(self) -> None:
        """fetched_at = 0 (legacy inconnu) n'est jamais un candidat pré-match."""
        df = _df(
            [
                _row("MF", "P2", ts=1000, fetched_at=0, tier="CHALLENGER", mastery=99),
                _row("MG", "P2", ts=2000, fetched_at=0, tier="CHALLENGER", mastery=99),
            ]
        )
        out = apply_pre_match_snapshots(df)
        assert (out["has_pre_match_snapshot"] == 0).all()
        assert out["rank_tier"].isna().all()

    def test_max_snapshot_age_bound(self) -> None:
        """Un snapshot trop vieux par rapport à la borne est refusé."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5),
                _row("MB", "P1", ts=100_000, fetched_at=200_000, tier="PLATINUM", mastery=7),
            ]
        )
        # Borne de 1000 ms : pour MB (T=100000), le snapshot de MA (500) a un lag
        # de 99500 ms > 1000 → refusé
        out = apply_pre_match_snapshots(df, max_snapshot_age_ms=1000).set_index("match_id")
        assert out.loc["MB", "has_pre_match_snapshot"] == 0
        # Sans borne, MB aurait été couvert par MA
        out2 = apply_pre_match_snapshots(df).set_index("match_id")
        assert out2.loc["MB", "has_pre_match_snapshot"] == 1

    def test_players_are_independent(self) -> None:
        """Le snapshot d'un joueur ne sert jamais un autre joueur."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5),
                _row("MB", "P2", ts=2000, fetched_at=2500, tier="DIAMOND", mastery=9),
            ]
        )
        out = apply_pre_match_snapshots(df).set_index("match_id")
        # P2 n'a aucune apparition antérieure → None (pas le GOLD de P1)
        assert out.loc["MB", "has_pre_match_snapshot"] == 0
        assert out.loc["MB", "rank_tier"] is None or pd.isna(out.loc["MB", "rank_tier"])

    def test_match_stats_never_substituted(self) -> None:
        """Seul le bloc snapshot est substitué ; kills/win/cs restent ceux du match."""
        df = _df(
            [
                _row("MA", "P1", ts=1000, fetched_at=500, tier="GOLD", mastery=5, kills=1),
                _row("MB", "P1", ts=2000, fetched_at=2500, tier="PLATINUM", mastery=7, kills=99),
            ]
        )
        out = apply_pre_match_snapshots(df).set_index("match_id")
        assert out.loc["MB", "kills"] == 99  # pas les 1 de MA
        assert out.loc["MB", "rank_tier"] == "GOLD"  # snapshot substitué

    def test_empty_dataframe(self) -> None:
        df = _df([])
        out = apply_pre_match_snapshots(df)
        assert len(out) == 0
        assert "has_pre_match_snapshot" in out.columns


class TestTeamCoverageAggregation:
    """La couverture pré-match doit remonter jusqu'au dataset match (par équipe)."""

    def _player_rows(self) -> pd.DataFrame:
        rows = []
        # Match M1 : blue 5/5 couverts, red 3/5 couverts
        for i, (team, pos, cov) in enumerate(
            [(100, "TOP", 1), (100, "JUNGLE", 1), (100, "MIDDLE", 1), (100, "BOTTOM", 1),
             (100, "UTILITY", 1), (200, "TOP", 1), (200, "JUNGLE", 1), (200, "MIDDLE", 1),
             (200, "BOTTOM", 0), (200, "UTILITY", 0)]
        ):
            rows.append({
                "match_id": "M1", "team_id": team, "team_position": pos,
                "rank_score": 1600.0, "mastery_level": 5, "hist_champion_games": 2,
                "is_unranked": 0, "has_history": 1, "has_pre_match_snapshot": cov,
            })
        return pd.DataFrame(rows)

    def test_pre_match_coverage_column(self) -> None:
        from src.feature_engineering.pipeline import aggregate_team_features

        out = aggregate_team_features(self._player_rows()).set_index("match_id")
        assert out.loc["M1", "blue_pre_match_coverage"] == pytest.approx(1.0)
        assert out.loc["M1", "red_pre_match_coverage"] == pytest.approx(0.6)

    def test_no_coverage_column_without_pre_match_join(self) -> None:
        """Sans la colonne has_pre_match_snapshot (policy latest), pas de colonne
        de couverture — rétrocompatibilité."""
        from src.feature_engineering.pipeline import aggregate_team_features

        df = self._player_rows().drop(columns=["has_pre_match_snapshot"])
        out = aggregate_team_features(df)
        assert "blue_pre_match_coverage" not in out.columns
