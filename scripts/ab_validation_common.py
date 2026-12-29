"""Helpers publics partagés de validation A/B (trackés, hors CODE_FILES).

Ce module héberge les fonctions de validation génériques utilisées par les
scripts de certification A/B, pour éviter les imports de fonctions privées
depuis des scripts non trackés (défaut relevé en revue JEV sur le commit
`9cb4da1`). Il est volontairement placé dans `scripts/` : le fingerprint
CODE_FILES (`build_jev_dataset.py` + `src/feature_engineering/*.py`) ne le
couvre pas, donc son ajout ne modifie pas l'empreinte de calcul.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.feature_engineering.ab_loader import AbIntegrityError, sha256_file

VARIANTS = ("grace24h", "strict")


def verify_source_hashes(
    manifest: dict[str, Any], data_dir: Path
) -> dict[str, dict[str, str]]:
    """Re-hash les artefacts sources et les compare au manifeste.

    Args:
        manifest: Manifeste A/B validé (clés ``variants`` et ``sidecar``).
        data_dir: Dossier contenant les artefacts (JSONL, sidecars, parquets).

    Returns:
        Empreintes SHA-256 réelles par variante et par artefact
        (``jsonl``, ``sidecar``, ``parquet``).

    Raises:
        AbIntegrityError: Si une empreinte diverge du manifeste.
    """
    actual_hashes: dict[str, dict[str, str]] = {}
    for variant in VARIANTS:
        meta = manifest["variants"][variant]
        expected = {
            "jsonl": meta["jsonl_sha256"],
            "sidecar": manifest["sidecar"]["sha256"],
            "parquet": meta["parquet_sha256"],
        }
        actual_hashes[variant] = {}
        for key, expected_sha in expected.items():
            path = data_dir / meta[key]
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                raise AbIntegrityError(
                    f"SHA-256 source {variant}/{key} divergent pour {path} : "
                    f"attendu {expected_sha}, obtenu {actual_sha}"
                )
            actual_hashes[variant][key] = actual_sha
    return actual_hashes
