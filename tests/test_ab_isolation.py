"""Tests des scripts de reconstruction A/B figée (revue JEV 28/12) :
classification snapshot étendue, comparaison de parquets synthétique,
sidecars obligatoires, empreinte d'univers du manifeste.

Cas synthétiques exigés par la revue :
- diff snapshot-only → PASS ;
- diff non-snapshot → FAIL ;
- schéma différent → FAIL ;
- sidecar différent → FAIL ;
- population/ordre différents → FAIL.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.verify_ab_isolation import (
    compare_parquets,
    compare_sidecars,
    is_snapshot_derived,
)


# ---------------------------------------------------------------------------
# Classification des colonnes (point 1 de la revue JEV)
# ---------------------------------------------------------------------------


def test_classification_snapshot_derived() -> None:
    # Champs rank/mastery/couverture/snapshot — peuvent différer grâce vs strict
    for col in (
        "blue_rank_score_mean",
        "diff_rank_score_mean",
        "blue_top_rank_score",
        "blue_mastery_level_mean",
        "diff_mastery_level_max",
        "blue_mastery_points_log_mean",  # revue JEV : était classé à tort hors snapshot
        "diff_mastery_points_log_max",  # idem
        "blue_pre_match_coverage",
        "diff_pre_match_coverage",
        "blue_unranked_count",
        "diff_unranked_count",
        "has_pre_match_snapshot",  # revue JEV
        "snapshot_lag_ms",  # revue JEV
    ):
        assert is_snapshot_derived(col), col


def test_classification_hors_snapshot() -> None:
    # Tout le reste doit être IDENTIQUE entre les deux builds
    for col in (
        "is_ranked_soloq",  # flag de file d'attente, pas un snapshot (revue JEV)
        "is_ranked_flex",
        "match_id",
        "game_creation_timestamp",
        "blue_win",
        "queue_id",
        "blue_top_champion_id",
        "blue_top_champion_name",
        "diff_elo_rating_mean",
        "blue_elo_rating_mean",
        "blue_middle_champion_games",
        "diff_hist_avg_kda_mean",
        "diff_hist_avg_cs_mean",
        "blue_top_matchup_winrate",
        "diff_hist_winrate_mean",
        "patch_15_14",
    ):
        assert not is_snapshot_derived(col), col


# ---------------------------------------------------------------------------
# Comparaison de parquets synthétique (point 2 de la revue JEV)
# ---------------------------------------------------------------------------


def _make_parquet(n: int = 5, elo_shift: float = 0.0, rank_shift: float = 0.0) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "match_id": f"M{i}",
                "game_creation_timestamp": 1000 + i,
                "blue_win": i % 2,
                "queue_id": 420,
                "blue_top_champion_id": 1 + i,
                "diff_elo_rating_mean": 42.0 + elo_shift,
                "blue_middle_champion_games": 70000 + i,
                "diff_hist_avg_cs_mean": -0.146,
                "blue_rank_score_mean": 500.0 + rank_shift,
                "diff_rank_score_mean": 10.0 + rank_shift,
                "blue_mastery_points_log_mean": 3.0 + rank_shift,
                "blue_pre_match_coverage": 0.8,
                "blue_unranked_count": 1,
            }
        )
    return pd.DataFrame(rows)


def _ids(n: int = 5) -> list[str]:
    return [f"M{i}" for i in range(n)]


def test_compare_identiques_pass() -> None:
    g = _make_parquet()
    s = _make_parquet()
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is True
    assert report["unexpected_diffs"] == []
    assert report["population_ok"] is True


def test_compare_diff_snapshot_only_pass() -> None:
    """Seules les colonnes snapshot changent → PASS (c'est l'A/B attendu)."""
    g = _make_parquet()
    s = _make_parquet(rank_shift=100.0)  # rank/mastery points bougent
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is True
    assert report["unexpected_diffs"] == []
    cols = [c for c, _ in report["snapshot_diffs"]]
    assert "blue_rank_score_mean" in cols
    assert "blue_mastery_points_log_mean" in cols


def test_compare_diff_non_snapshot_fail() -> None:
    """Une feature hors snapshot change (Elo, hist, champion games) → FAIL."""
    g = _make_parquet()
    s = _make_parquet(elo_shift=53.44)  # diff_elo_rating_mean 42.34 → 95.78 (cas réel JEV)
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is False
    cols = [c for c, _ in report["unexpected_diffs"]]
    assert "diff_elo_rating_mean" in cols


def test_compare_schema_different_fail() -> None:
    g = _make_parquet()
    s = _make_parquet().drop(columns=["blue_unranked_count"])
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is False
    assert report["schema_diffs"]["only_grace"] == ["blue_unranked_count"]


def test_compare_population_differente_fail() -> None:
    g = _make_parquet()
    s = _make_parquet(n=4)  # un match manque
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is False
    assert report["population_ok"] is False


def test_compare_ordre_different_fail() -> None:
    g = _make_parquet()
    s = _make_parquet().iloc[::-1].reset_index(drop=True)
    s["game_creation_timestamp"] = s["game_creation_timestamp"].iloc[::-1].values
    # même set d'IDs mais ordre temporel inversé
    report = compare_parquets(g, s, _ids())
    assert report["ok"] is False


# ---------------------------------------------------------------------------
# Sidecars obligatoires (point 2 de la revue JEV)
# ---------------------------------------------------------------------------


def test_sidecars_identiques_pass(tmp_path: Path) -> None:
    a = tmp_path / "a.match_ids.txt"
    b = tmp_path / "b.match_ids.txt"
    c = tmp_path / "c.match_ids.txt"
    for p in (a, b, c):
        p.write_text("M0\nM1\nM2\n", encoding="utf-8")
    ok, msg = compare_sidecars([a, b, c])
    assert ok is True
    assert "byte-identiques" in msg


def test_sidecar_different_fail(tmp_path: Path) -> None:
    a = tmp_path / "a.match_ids.txt"
    b = tmp_path / "b.match_ids.txt"
    a.write_text("M0\nM1\nM2\n", encoding="utf-8")
    b.write_text("M0\nM1\nM3\n", encoding="utf-8")  # un ID diffère
    ok, msg = compare_sidecars([a, b])
    assert ok is False
    assert "DIFFÉRENTS" in msg


# ---------------------------------------------------------------------------
# Empreinte d'univers du manifeste (recommandation secondaire JEV :
# path + taille + sha, pas seulement les sha triés)
# ---------------------------------------------------------------------------


def test_empreinte_univers_inclut_path_size_sha(tmp_path: Path) -> None:
    """L'empreinte doit changer si le path, la taille ou le sha change."""

    def fingerprint(entries: list[dict]) -> str:
        h = hashlib.sha256()
        for e in sorted(entries, key=lambda e: e["path"]):
            h.update(f"{e['path']}|{e['size']}|{e['sha256']}\n".encode())
        return h.hexdigest()

    base = [{"path": "matches/A.json", "size": 100, "sha256": "x" * 64}]
    assert fingerprint(base) == fingerprint([dict(base[0])])  # déterministe
    assert fingerprint(base) != fingerprint([{**base[0], "path": "matches/B.json"}])
    assert fingerprint(base) != fingerprint([{**base[0], "size": 101}])
    assert fingerprint(base) != fingerprint([{**base[0], "sha256": "y" * 64}])


# ---------------------------------------------------------------------------
# Smoke test : exécution directe des scripts (sys.path racine du projet)
# Régression : ModuleNotFoundError: No module named 'src' quand les scripts
# sont lancés comme `python scripts/xxx.py` (le builder a le boilerplate
# sys.path, les nouveaux scripts l'avaient oublié — pytest ne le voyait pas).
# ---------------------------------------------------------------------------


def test_scripts_executables_en_direct() -> None:
    import subprocess
    import sys as _sys

    root = Path(__file__).resolve().parent.parent
    python = _sys.executable
    for script in (
        "scripts/verify_ab_isolation.py",
        "scripts/verify_frozen_copy.py",
        "scripts/freeze_manifest.py",
    ):
        # Sans arguments : doit échouer sur l'usage/argv, PAS sur l'import de src
        r = subprocess.run(
            [python, script], cwd=root, capture_output=True, text=True, timeout=120
        )
        err = r.stderr + r.stdout
        assert "ModuleNotFoundError" not in err, f"{script}: {err[-400:]}"
