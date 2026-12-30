"""Tests du validateur full-stream loader du pair 24 h et du manifeste versionné.

- Le manifeste commité ``configs/jev_24h_20261229.json`` doit satisfaire le
  contrat ``validate_ab_manifest`` (régression : révision 1 était incompatible).
- ``run_full_validation`` : succès mocké, divergence appariée détectée.
- ``main`` : rapport d'échec écrit puis exception re-levée ; code de sortie.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from scripts import validate_24h_loader_compat as v24h
from src.feature_engineering.ab_loader import load_ab_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_MANIFEST = PROJECT_ROOT / "configs" / "jev_24h_20261229.json"


def test_committed_manifest_satisfies_ab_loader_contract() -> None:
    """Le manifeste 24 h commité passe le contrat ab_loader (révision 2)."""
    manifest = load_ab_manifest(COMMITTED_MANIFEST)
    assert set(manifest["variants"]) == {"grace24h", "strict"}
    assert (
        manifest["variants"]["grace24h"]["snapshot_policy"]
        == "pre_match_plus_24h_grace"
    )
    assert manifest["variants"]["grace24h"]["usage"] == "development"
    assert manifest["variants"]["strict"]["snapshot_policy"] == "strict_pre_match"
    assert manifest["variants"]["strict"]["usage"] == "confirmation"
    split = manifest["split"]
    train, val = split["train"], split["validation"]
    # Bornes EXCLUSIVES : end - start == count, splits contigus, val finit à row_count.
    assert train["start"] == 0
    assert train["end"] - train["start"] == train["count"]
    assert val["end"] - val["start"] == val["count"]
    assert val["start"] == train["end"]
    assert val["end"] == manifest["row_count"]
    assert train["blue"] + train["red"] == train["count"]
    assert val["blue"] + val["red"] == val["count"]
    assert manifest["sidecar"]["row_count"] == manifest["row_count"]
    assert manifest["sidecar"]["unique_ids"] == manifest["row_count"]


def test_manifeste_grace_documentee_apres_la_fin_du_match() -> None:
    """Verrou revue JEV : la grâce 24 h court après la FIN du match, pas le début.

    Sémantique du code : ``temporal_contexts.py`` calcule le seuil comme
    ``debut + duree + post_match_grace_ms`` (``pipeline.py`` docstring
    « Grâce optionnelle APRÈS la fin du match »). Le manifeste doit le refleter.
    """
    manifest = load_ab_manifest(COMMITTED_MANIFEST)
    grace = manifest["variants"]["grace24h"]["accepted_leakage"].lower()
    strict = manifest["variants"]["strict"]["accepted_leakage"].lower()
    assert (
        "fin du match" in grace
    ), "la grâce doit être documentée après la FIN du match"
    assert (
        "apres le debut du match" not in grace
        and "après le début du match" not in grace
    )
    assert (
        "debut" in strict or "début" in strict
    ), "le strict doit rester documenté pré-début"
    description = manifest["description"].lower()
    assert "fin du match" in description


def test_manifeste_reclassement_datasets_independants() -> None:
    """Verrou décision utilisateur 30/12 : pair 24h reclassé en datasets indépendants.

    La dérive d'inputs entre les deux builds est prouvée (verify_ab_isolation
    exit 1, 151 colonnes hors snapshots, 47,1 % des lignes) : le manifeste doit
    l'interdire explicitement comme A/B contrôlée et désigner strict comme
    dataset 24h de référence.
    """
    manifest = load_ab_manifest(COMMITTED_MANIFEST)
    status = manifest["ab_status"]
    assert status["controlled_ab"] is False
    assert status["reference_variant"] == "strict"
    assert "independants" in status["status"].lower().replace("é", "e")
    assert (
        "b9a32ecb7f2a1aab4843259106fdb1253e3827ce7f403aef0c10e8813b976c19"
        in status["reason"]
    )
    assert "ne doit pas" in status["usage_policy"].lower()


def _fake_manifest() -> dict:
    return {
        "dataset_id": "fake",
        "row_count": 4,
        "split": {
            "train": {"start": 0, "end": 3, "count": 3, "blue": 2, "red": 1},
            "validation": {"start": 3, "end": 4, "count": 1, "blue": 0, "red": 1},
        },
        "variants": {
            "grace24h": {"sidecar": "g.txt"},
            "strict": {"sidecar": "s.txt"},
        },
    }


def _fake_numeric(n_rows: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        X=np.zeros((n_rows, 3), dtype=np.float32),
        quality={
            "full_numeric_alignment_verified": True,
            "mapping_verified": True,
            "coverage_mapping_verified": True,
            "reference_counts_verified": True,
            "reference_counts": {"any_real_rank": n_rows},
        },
    )


def _fake_mapping(timestamps: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        match_ids=np.asarray(["m1", "m2", "m3", "m4"]),
        timestamps=np.asarray(timestamps, dtype=np.int64),
        y=np.asarray([1, 0, 1, 0], dtype=np.int8),
    )


def _patched_loaders(timestamps_grace: list[int], timestamps_strict: list[int]):
    """Contexte de patch des loaders pour run_full_validation."""
    mapping_side_effect = lambda variant, *a, **k: _fake_mapping(
        timestamps_grace if variant == "grace24h" else timestamps_strict
    )
    return (
        mock.patch.object(v24h, "load_ab_manifest", return_value=_fake_manifest()),
        mock.patch.object(
            v24h, "load_ab_sidecar", return_value=["m1", "m2", "m3", "m4"]
        ),
        mock.patch.object(v24h, "load_ab_numeric_split", return_value=_fake_numeric()),
        mock.patch.object(v24h, "load_ab_mapping", side_effect=mapping_side_effect),
        mock.patch.object(v24h, "_sha256_file", return_value="deadbeef"),
    )


def test_run_full_validation_success_mocked(tmp_path: Path) -> None:
    patches = _patched_loaders([1, 2, 3, 4], [1, 2, 3, 4])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        report = v24h.run_full_validation(tmp_path / "manifest.json", tmp_path)
    assert report["ok"] is True
    assert report["full_loader_validation"] is True
    assert all(report["pair"].values())
    for variant in ("grace24h", "strict"):
        for split in ("train", "validation"):
            split_report = report["variants"][variant]["splits"][split]
            assert split_report["full_numeric_alignment_verified"] is True
            assert split_report["reference_counts_verified"] is True


def test_run_full_validation_detecte_divergence_appariee(tmp_path: Path) -> None:
    """Des timestamps strict décalés doivent faire échouer la validation."""
    patches = _patched_loaders([1, 2, 3, 4], [1001, 1002, 1003, 1004])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        report = v24h.run_full_validation(tmp_path / "manifest.json", tmp_path)
    assert report["ok"] is False
    assert report["pair"]["timestamps_identical"] is False
    assert report["pair"]["match_ids_identical"] is True


def test_main_ecrit_rapport_echec_puis_releve(tmp_path: Path) -> None:
    """Une exception inattendue produit un rapport ok=false puis propage."""
    report_out = tmp_path / "report.json"
    with mock.patch.object(
        v24h, "run_full_validation", side_effect=RuntimeError("boom inattendu")
    ), pytest.raises(RuntimeError, match="boom inattendu"):
        v24h.main(
            [
                "--manifest",
                str(tmp_path / "m.json"),
                "--data-dir",
                str(tmp_path),
                "--registry-dir",
                str(tmp_path),
                "--report-out",
                str(report_out),
                "--launched-by",
                "test",
            ]
        )
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "RuntimeError: boom inattendu" == report["error"]
    assert report["full_loader_validation"] is False


def test_main_code_de_sortie_suivant_ok(tmp_path: Path) -> None:
    """exit 0 si ok=True, exit 1 si ok=False (hors du context manager)."""
    for ok, expected in ((True, 0), (False, 1)):
        report_out = tmp_path / f"report_{ok}.json"
        fake_report = {"ok": ok, "full_loader_validation": ok}
        with mock.patch.object(v24h, "run_full_validation", return_value=fake_report):
            code = v24h.main(
                [
                    "--manifest",
                    str(tmp_path / "m.json"),
                    "--data-dir",
                    str(tmp_path),
                    "--registry-dir",
                    str(tmp_path),
                    "--report-out",
                    str(report_out),
                    "--launched-by",
                    "test",
                ]
            )
        assert code == expected
        assert json.loads(report_out.read_text(encoding="utf-8"))["ok"] is ok
