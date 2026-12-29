"""Tests de la certification full-stream A/B sur une paire synthétique complète.

La fixture ``make_full_stream_pair`` construit deux variantes de 6 lignes
(split 4/2) dont les prompts JSONL sont **générés par**
``format_training_example(include_structured=True)`` depuis les lignes parquet
(avec colonnes texte : patch, champions, rangs par rôle), plus une ligne parquet
hors sidecar. Les constantes de schéma reprennent celles de
``tests/test_ab_loader.py`` (manifeste validé par ``validate_ab_manifest``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.validate_ab_full_stream import (
    PROJECT_ROOT,
    _verify_paired_ab,
    run_validation,
)
from src.feature_engineering.ab_loader import (
    COVERAGE_COLUMNS,
    AbIntegrityError,
    feature_list_sha256,
    sha256_file,
    validate_ab_manifest,
)
from src.feature_engineering.encoder import format_training_example

ROLES = ("top", "jungle", "middle", "bottom", "utility")
PER_ROLE_SUFFIXES = (
    "rank_score",
    "mastery_level",
    "hist_champion_games",
    "champion_winrate",
)
CHAMPION_NAMES = [
    "Ahri",
    "Jinx",
    "Lux",
    "Ezreal",
    "Leona",
    "Garen",
    "Zed",
    "Lulu",
    "Thresh",
    "Viego",
]

PER_ROLE_NUMERIC = sorted(
    f"{side}_{role}_{suffix}"
    for side in ("blue", "red")
    for role in ROLES
    for suffix in PER_ROLE_SUFFIXES
)
NUMERIC = sorted(
    [
        "blue_pre_match_coverage",
        "red_pre_match_coverage",
        "diff_pre_match_coverage",
        "blue_rank_score_mean",
        "red_rank_score_mean",
        "diff_rank_score_mean",
        "blue_top_champion_id",
        "queue_id",
        "diff_elo_rating_mean",
        "blue_hist_winrate_mean",
        "patch_15.1",
        *PER_ROLE_NUMERIC,
    ]
)
IDENTIFIERS = sorted(["blue_top_champion_id", "queue_id"])
COVERAGE_EXCLUDED = sorted(
    ["blue_pre_match_coverage", "red_pre_match_coverage", "diff_pre_match_coverage"]
)
MAIN = sorted(set(NUMERIC) - set(IDENTIFIERS) - set(COVERAGE_EXCLUDED))
BOOLEAN_FEATURES = ["patch_15.1"]
WINNERS = ["blue", "red", "blue", "red", "blue", "red"]
TIMESTAMPS = [1000, 2000, 3000, 4000, 5000, 6000]
ROWS = [
    {
        "blue_pre_match_coverage": 1.0,
        "red_pre_match_coverage": 1.0,
        "diff_pre_match_coverage": 0.0,
        "blue_rank_score_mean": 100.0,
        "red_rank_score_mean": 0.0,
        "diff_rank_score_mean": 100.0,
        "blue_top_champion_id": 11.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": 0.1,
        "blue_hist_winrate_mean": 0.6,
    },
    {
        "blue_pre_match_coverage": 0.8,
        "red_pre_match_coverage": 0.8,
        "diff_pre_match_coverage": 0.0,
        "blue_rank_score_mean": 50.0,
        "red_rank_score_mean": 50.0,
        "diff_rank_score_mean": 0.0,
        "blue_top_champion_id": 12.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": -0.2,
        "blue_hist_winrate_mean": 0.4,
    },
    {
        "blue_pre_match_coverage": 0.6,
        "red_pre_match_coverage": 0.4,
        "diff_pre_match_coverage": 0.2,
        "blue_rank_score_mean": 0.0,
        "red_rank_score_mean": 0.0,
        "diff_rank_score_mean": 0.0,
        "blue_top_champion_id": 13.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": 0.3,
        "blue_hist_winrate_mean": 0.55,
    },
    {
        "blue_pre_match_coverage": 0.0,
        "red_pre_match_coverage": 0.0,
        "diff_pre_match_coverage": 0.0,
        "blue_rank_score_mean": 0.0,
        "red_rank_score_mean": 20.0,
        "diff_rank_score_mean": -20.0,
        "blue_top_champion_id": 14.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": -0.1,
        "blue_hist_winrate_mean": 0.45,
    },
    {
        "blue_pre_match_coverage": 1.0,
        "red_pre_match_coverage": 0.5,
        "diff_pre_match_coverage": 0.5,
        "blue_rank_score_mean": 200.0,
        "red_rank_score_mean": 100.0,
        "diff_rank_score_mean": 100.0,
        "blue_top_champion_id": 15.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": 0.4,
        "blue_hist_winrate_mean": 0.7,
    },
    {
        "blue_pre_match_coverage": 0.2,
        "red_pre_match_coverage": 0.2,
        "diff_pre_match_coverage": 0.0,
        "blue_rank_score_mean": 0.0,
        "red_rank_score_mean": 0.0,
        "diff_rank_score_mean": 0.0,
        "blue_top_champion_id": 16.0,
        "queue_id": 420.0,
        "diff_elo_rating_mean": -0.3,
        "blue_hist_winrate_mean": 0.35,
    },
]
for _row, _patch_value in zip(ROWS, [True, False, True, False, True, False]):
    _row["patch_15.1"] = _patch_value

REFERENCE = {
    "train": {
        "any_real_rank": 3,
        "both_coverage_positive": 3,
        "both_coverage_ge_0_8": 2,
        "both_coverage_eq_1": 1,
        "coverage_missing": 0,
    },
    "validation": {
        "any_real_rank": 1,
        "both_coverage_positive": 2,
        "both_coverage_ge_0_8": 0,
        "both_coverage_eq_1": 0,
        "coverage_missing": 0,
    },
}


def _parquet_row(row: int, match_id: str) -> dict:
    """Ligne parquet complète (texte + numérique) pour le match ``row``."""
    record = {
        "match_id": match_id,
        "game_creation_timestamp": TIMESTAMPS[row],
        "blue_win": 1 if WINNERS[row] == "blue" else 0,
        "patch_version": "15.1",
    }
    for side_index, side in enumerate(("blue", "red")):
        for role_index, role in enumerate(ROLES):
            slot = row * 10 + side_index * 5 + role_index
            prefix = f"{side}_{role}"
            record[f"{prefix}_champion_name"] = CHAMPION_NAMES[
                slot % len(CHAMPION_NAMES)
            ]
            record[f"{prefix}_rank_score"] = float(120 + 37 * slot)
            record[f"{prefix}_mastery_level"] = float(3 + (slot % 5))
            record[f"{prefix}_hist_champion_games"] = float(2 + (slot % 7))
            record[f"{prefix}_champion_winrate"] = 0.45 + 0.01 * (slot % 5)
    for name, value in ROWS[row].items():
        record[name] = value
    return record


def _jsonl_example(row: int) -> dict:
    """Exemple JSONL dont le prompt est généré depuis la ligne parquet."""
    record = _parquet_row(row, f"M{row}")
    expected = format_training_example(record, include_structured=True)
    numeric = {
        name: (bool(record[name]) if name in BOOLEAN_FEATURES else float(record[name]))
        for name in NUMERIC
    }
    return {
        "input": expected["input"],
        "output": expected["output"],
        "winner": expected["winner"],
        "numeric_features": numeric,
    }


def make_full_stream_pair(tmp_path: Path) -> Path:
    """Crée deux variantes de 6 lignes + 1 ligne parquet hors sidecar."""
    ids = [f"M{index}" for index in range(6)]
    variants = {}
    for variant, policy, usage, leakage in (
        ("grace24h", "pre_match_plus_24h_grace", "development", "LP +/-20-30 acceptés"),
        ("strict", "strict_pre_match", "confirmation", "Aucun"),
    ):
        sidecar_name = f"{variant}.match_ids.txt"
        (tmp_path / sidecar_name).write_text("\n".join(ids) + "\n", encoding="utf-8")
        jsonl_name = f"{variant}.jsonl"
        (tmp_path / jsonl_name).write_text(
            "".join(
                json.dumps(_jsonl_example(row), ensure_ascii=False) + "\n"
                for row in range(6)
            ),
            encoding="utf-8",
        )
        frame_rows = [_parquet_row(row, ids[row]) for row in range(6)]
        frame_rows.append(_parquet_row(0, "EXTRA_HORS_SIDECAR"))
        frame = pd.DataFrame(frame_rows)
        parquet_name = f"{variant}.parquet"
        frame.to_parquet(tmp_path / parquet_name, index=False)
        variants[variant] = {
            "jsonl": jsonl_name,
            "jsonl_sha256": sha256_file(tmp_path / jsonl_name),
            "sidecar": sidecar_name,
            "parquet": parquet_name,
            "parquet_sha256": sha256_file(tmp_path / parquet_name),
            "parquet_rows": len(frame),
            "parquet_columns": len(frame.columns),
            "snapshot_policy": policy,
            "usage": usage,
            "accepted_leakage": leakage,
        }

    manifest = {
        "manifest_version": 1,
        "dataset_id": "synthetic_full_stream",
        "row_count": 6,
        "top_level_keys": ["input", "numeric_features", "output", "winner"],
        "split": {
            "method": "temporal_positional",
            "shuffle": False,
            "train": {"start": 0, "end": 4, "count": 4, "blue": 2, "red": 2},
            "validation": {"start": 4, "end": 6, "count": 2, "blue": 1, "red": 1},
        },
        "features": {
            "numeric_count": len(NUMERIC),
            "numeric": NUMERIC,
            "numeric_sha256": feature_list_sha256(NUMERIC),
            "main_count": len(MAIN),
            "main": MAIN,
            "main_sha256": feature_list_sha256(MAIN),
            "boolean_count": len(BOOLEAN_FEATURES),
            "boolean_features": BOOLEAN_FEATURES,
            "boolean_sha256": feature_list_sha256(BOOLEAN_FEATURES),
            "identifier_count": len(IDENTIFIERS),
            "identifiers": IDENTIFIERS,
            "coverage_count": len(COVERAGE_EXCLUDED),
            "coverage": COVERAGE_EXCLUDED,
        },
        "sidecar": {
            "row_count": 6,
            "unique_ids": 6,
            "sha256": sha256_file(tmp_path / "grace24h.match_ids.txt"),
        },
        "variants": variants,
        "required_mapping_columns": ["match_id", "game_creation_timestamp", "blue_win"],
        "coverage_columns": list(COVERAGE_COLUMNS),
        "coverage_reference": {"grace24h": REFERENCE, "strict": REFERENCE},
    }
    validate_ab_manifest(manifest)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def _refresh_manifest_hashes(
    manifest_path: Path,
    data_dir: Path,
    variants: tuple[str, ...] = ("grace24h", "strict"),
) -> None:
    """Recalcule les SHA du manifeste après une altération volontaire (tests)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for variant in variants:
        meta = manifest["variants"][variant]
        meta["jsonl_sha256"] = sha256_file(data_dir / meta["jsonl"])
        meta["parquet_sha256"] = sha256_file(data_dir / meta["parquet"])
    manifest["sidecar"]["sha256"] = sha256_file(
        data_dir / manifest["variants"]["grace24h"]["sidecar"]
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def test_full_stream_certification_ok(tmp_path: Path) -> None:
    """Certification complète : les deux variantes passent tous les contrôles."""
    manifest_path = make_full_stream_pair(tmp_path)
    report = run_validation(
        manifest_path,
        tmp_path,
        verify_sha256=True,
        launched_by="pytest",
        registry_dir=tmp_path,
    )
    assert report["ok"] is True
    assert report["scope"] == "full_dataset_certification"
    assert report["full_dataset_validated"] is True
    assert report["full_jsonl_stream_validated"] is True
    assert report["full_numeric_alignment_validated"] is True
    assert report["full_prompts_validated"] is True
    assert report["full_ab_mapping_validated"] is True
    assert report["source_hashes_verified"] is True
    assert report["pair_checks"] == {
        "sidecars_byte_identical": True,
        "match_ids_identical": True,
        "timestamps_identical": True,
        "y_identical": True,
    }
    assert report["source_sha256_rehashed_upfront"] is True
    assert set(report["source_sha256"]) == {"grace24h", "strict"}
    for variant in ("grace24h", "strict"):
        variant_report = report["variants"][variant]
        assert variant_report["rows_validated"] == 6
        assert variant_report["prompts_reencoded_compared"] == 6
        assert variant_report["full_numeric_alignment_verified"] is True
        assert variant_report["reference_counts_verified"] is True
        assert variant_report["mapping_verified"] is True
        assert variant_report["labels_train_blue"] == 2
        assert variant_report["labels_validation_blue"] == 1
        assert variant_report["boundary_timestamps"] == [4000, 5000]
        assert variant_report["prompt_include_structured"] is True
    reports = list(tmp_path.glob("*_report.json"))
    assert len(reports) == 1


def test_prompt_tamper_detected(tmp_path: Path) -> None:
    """Un prompt JSONL modifié est détecté par la comparaison octet par octet."""
    manifest_path = make_full_stream_pair(tmp_path)
    jsonl_path = tmp_path / "grace24h.jsonl"
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    example = json.loads(lines[2])
    example["input"] = example["input"] + "X"
    lines[2] = json.dumps(example, ensure_ascii=False)
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_manifest_hashes(manifest_path, tmp_path, ("grace24h",))
    with pytest.raises(AbIntegrityError, match="Prompt réencodé divergent"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )


def test_numeric_tamper_detected(tmp_path: Path) -> None:
    """Une feature numérique parquet modifiée est détectée par l'alignement."""
    manifest_path = make_full_stream_pair(tmp_path)
    parquet_path = tmp_path / "strict.parquet"
    frame = pd.read_parquet(parquet_path)
    frame.loc[frame["match_id"] == "M1", "blue_top_champion_id"] = 999.0
    frame.to_parquet(parquet_path, index=False)
    _refresh_manifest_hashes(manifest_path, tmp_path, ("strict",))
    with pytest.raises(AbIntegrityError, match="divergent"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )


def test_missing_parquet_row_detected(tmp_path: Path) -> None:
    """Un match_id cible absent du parquet est détecté comme manquant."""
    manifest_path = make_full_stream_pair(tmp_path)
    parquet_path = tmp_path / "grace24h.parquet"
    frame = pd.read_parquet(parquet_path)
    frame = frame[frame["match_id"] != "M4"]
    frame.to_parquet(parquet_path, index=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["variants"]["grace24h"]["parquet_rows"] = len(frame)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _refresh_manifest_hashes(manifest_path, tmp_path, ("grace24h",))
    with pytest.raises(AbIntegrityError, match="manquants"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )


def test_smoke_mode_never_certifies(tmp_path: Path) -> None:
    """Le mode smoke passe mais ne porte jamais full_dataset_validated."""
    manifest_path = make_full_stream_pair(tmp_path)
    report = run_validation(
        manifest_path,
        tmp_path,
        smoke_rows=3,
        verify_sha256=False,
        launched_by="pytest",
        registry_dir=tmp_path,
    )
    assert report["ok"] is True
    assert report["scope"] == "smoke_only_not_certification"
    assert report["full_dataset_validated"] is False
    assert report["full_jsonl_stream_validated"] is False
    assert report["full_numeric_alignment_validated"] is False
    assert report["full_prompts_validated"] is False
    assert report["full_ab_mapping_validated"] is False
    assert report["source_hashes_verified"] is False
    assert report["pair_checks"]["sidecars_byte_identical"] is True
    for variant in ("grace24h", "strict"):
        assert report["variants"][variant]["rows_validated"] == 3
        assert report["variants"][variant]["prompts_reencoded_compared"] == 3


def test_cli_subprocess_smoke(tmp_path: Path) -> None:
    """Le script s'exécute en sous-processus (boilerplate sys.path + UTF-8)."""
    manifest_path = make_full_stream_pair(tmp_path)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "validate_ab_full_stream.py"),
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(tmp_path),
            "--smoke-rows",
            "2",
            "--skip-sha-verify",
            "--registry-dir",
            str(tmp_path),
            "--launched-by",
            "pytest",
        ],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SMOKE OK" in result.stdout
    assert "PAS UNE CERTIFICATION FULL DATASET" in result.stdout


def test_full_mode_requires_sha_verification(tmp_path: Path) -> None:
    """Le mode complet refuse de tourner sans vérification SHA."""
    manifest_path = make_full_stream_pair(tmp_path)
    with pytest.raises(ValueError, match="exige la vérification SHA"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=False,
            launched_by="pytest",
            registry_dir=tmp_path,
        )


def test_cli_rejects_skip_sha_verify_in_full_mode(tmp_path: Path) -> None:
    """--skip-sha-verify est refusé en mode complet (parseur CLI)."""
    manifest_path = make_full_stream_pair(tmp_path)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "validate_ab_full_stream.py"),
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(tmp_path),
            "--skip-sha-verify",
            "--registry-dir",
            str(tmp_path),
        ],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 2
    assert "smoke" in result.stderr.lower()


def test_paired_timestamps_shift_detected(tmp_path: Path) -> None:
    """Contre-exemple JEV : des timestamps strict décalés de +1000 doivent échouer."""
    manifest_path = make_full_stream_pair(tmp_path)
    parquet_path = tmp_path / "strict.parquet"
    frame = pd.read_parquet(parquet_path)
    frame["game_creation_timestamp"] = frame["game_creation_timestamp"] + 1000
    frame.to_parquet(parquet_path, index=False)
    _refresh_manifest_hashes(manifest_path, tmp_path, ("strict",))
    with pytest.raises(AbIntegrityError, match="timestamps divergents"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )


def _paired_fixture() -> tuple[dict, dict]:
    arrays = {
        "match_ids": np.array(["M0", "M1", "M2"]),
        "timestamps": np.array([1000, 2000, 3000]),
        "y": np.array([1, 0, 1], dtype=np.int8),
    }
    paired = {
        "grace24h": {key: value.copy() for key, value in arrays.items()},
        "strict": {key: value.copy() for key, value in arrays.items()},
    }
    sidecars = {"grace24h": b"M0\nM1\nM2\n", "strict": b"M0\nM1\nM2\n"}
    return paired, sidecars


def test_paired_ab_ok() -> None:
    paired, sidecars = _paired_fixture()
    checks = _verify_paired_ab(paired, sidecars)
    assert checks == {
        "sidecars_byte_identical": True,
        "match_ids_identical": True,
        "timestamps_identical": True,
        "y_identical": True,
    }


def test_paired_ab_sidecar_mismatch() -> None:
    paired, sidecars = _paired_fixture()
    sidecars["strict"] = b"M0\nM1\nM3\n"
    with pytest.raises(AbIntegrityError, match="sidecars"):
        _verify_paired_ab(paired, sidecars)


def test_paired_ab_timestamps_mismatch() -> None:
    paired, sidecars = _paired_fixture()
    paired["strict"]["timestamps"] = paired["strict"]["timestamps"] + 1000
    with pytest.raises(AbIntegrityError, match="timestamps divergents"):
        _verify_paired_ab(paired, sidecars)


def test_paired_ab_labels_mismatch() -> None:
    paired, sidecars = _paired_fixture()
    paired["strict"]["y"] = np.array([0, 0, 1], dtype=np.int8)
    with pytest.raises(AbIntegrityError, match="labels divergents"):
        _verify_paired_ab(paired, sidecars)


def test_paired_ab_ids_mismatch() -> None:
    paired, sidecars = _paired_fixture()
    paired["strict"]["match_ids"] = np.array(["M0", "M1", "M9"])
    with pytest.raises(AbIntegrityError, match="IDs divergents"):
        _verify_paired_ab(paired, sidecars)


def test_failure_report_written(tmp_path: Path) -> None:
    """Un échec écrit un rapport avec ok=false, l'erreur et les flags à false."""
    manifest_path = make_full_stream_pair(tmp_path)
    jsonl_path = tmp_path / "grace24h.jsonl"
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    example = json.loads(lines[2])
    example["input"] = example["input"] + "X"
    lines[2] = json.dumps(example, ensure_ascii=False)
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_manifest_hashes(manifest_path, tmp_path, ("grace24h",))
    with pytest.raises(AbIntegrityError):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )
    reports = list(tmp_path.glob("*_report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "Prompt réencodé divergent" in report["error"]
    assert report["full_dataset_validated"] is False
    assert report["full_prompts_validated"] is False
    assert report["full_ab_mapping_validated"] is False


def test_unexpected_error_writes_failure_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une exception inattendue (RuntimeError) écrit aussi un rapport d'échec.

    Contre-exemple JEV : format_training_example mocké pour lever
    RuntimeError("boom inattendu") — avant le filet except Exception, aucun
    rapport n'était écrit.
    """
    manifest_path = make_full_stream_pair(tmp_path)

    def _boom(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("boom inattendu")

    monkeypatch.setattr(
        "scripts.validate_ab_full_stream.format_training_example", _boom
    )
    with pytest.raises(RuntimeError, match="boom inattendu"):
        run_validation(
            manifest_path,
            tmp_path,
            verify_sha256=True,
            launched_by="pytest",
            registry_dir=tmp_path,
        )
    reports = list(tmp_path.glob("*_report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert report["error"] == "RuntimeError: boom inattendu"
    assert report["full_dataset_validated"] is False
    assert report["full_jsonl_stream_validated"] is False
    assert report["full_numeric_alignment_validated"] is False
    assert report["full_prompts_validated"] is False
    assert report["full_ab_mapping_validated"] is False
    job_files = [
        path
        for path in tmp_path.glob("*.json")
        if path.name != "manifest.json" and not path.name.endswith("_report.json")
    ]
    assert len(job_files) == 1
    job = json.loads(job_files[0].read_text(encoding="utf-8"))
    assert job["status"] == "failed"


def test_dependencies_tracked_in_git() -> None:
    """Toutes les dépendances du script sont trackées (archive propre importable)."""
    dependencies = [
        "scripts/validate_ab_full_stream.py",
        "scripts/ab_validation_common.py",
        "src/feature_engineering/ab_loader.py",
        "src/feature_engineering/encoder.py",
        "src/utils/job_registry.py",
        "configs/jev_ab_20261229.json",
    ]
    for relative in dependencies:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=PROJECT_ROOT,
        )
        assert result.returncode == 0, f"Dépendance non trackée dans git : {relative}"
