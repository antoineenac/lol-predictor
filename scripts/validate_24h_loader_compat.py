"""Validation full-stream du pair 24 h **au niveau loader** (ab_loader).

Complément du countercheck JEV du 29/12 (DATA_OK=True, LOADER_COMPATIBLE=False
sur le manifeste révision 1). Ce script prouve, sur les 51 969 lignes des
deux variantes, via les loaders versionnés eux-mêmes :

- ``load_ab_manifest`` : contrat du manifeste révision 2 (clés requises,
  bornes de split exclusives, politiques, références) ;
- ``load_ab_sidecar`` : compte, unicité et SHA-256 du sidecar de chaque variante ;
- ``load_ab_numeric_split`` sur ``train`` et ``validation`` (``max_rows=None``) :
  stream JSONL complet (schéma 290 features, 0 ``nan``/``Inconnu``/label leak,
  cohérence winner/output, valeurs finies), **alignement numérique complet
  JSONL ↔ parquet des 290 features** (digest SHA-256 par ligne, streaming
  borné), mapping temporel global monotone (frontière incluse), labels
  JSONL = parquet, couverture/rang ligne à ligne, et comptes de référence
  (labels + sous-groupes de couverture) par split ;
- comparaison **appariée** des deux variantes : sidecars byte-identiques et
  mappings (match_id, timestamps, labels) strictement égaux.

Limites explicites (consignées dans le rapport) : le réencodage des prompts
(``include_structured=True``) et l'isolation hors-snapshots ne sont PAS
revérifiés ici — ils relèvent de ``scripts/validate_ab_full_stream.py``
(``--manifest configs/jev_24h_20261229.json``) et des preuves de build.

Le job est enregistré via ``track_job`` ; le code de sortie est retourné
**hors** du contexte (le context manager marque ``done`` quel que soit le
``return``). Toute exception pendant le job produit un rapport ``ok=false``
puis est re-levée (job ``failed``).

Usage ::

    python scripts/validate_24h_loader_compat.py --launched-by "agent:performance"
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.feature_engineering.ab_loader import (
    VARIANTS,
    load_ab_manifest,
    load_ab_mapping,
    load_ab_numeric_split,
    load_ab_sidecar,
)
from src.utils.job_registry import track_job

DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "jev_24h_20261229.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REGISTRY_DIR = PROJECT_ROOT / "runs"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_report(numeric) -> dict:
    """Extrait les preuves d'un appel load_ab_numeric_split plein."""
    quality = dict(numeric.quality)
    return {
        "n_rows": int(numeric.X.shape[0]),
        "n_features": int(numeric.X.shape[1]),
        "quality": quality,
        "full_numeric_alignment_verified": bool(
            quality.get("full_numeric_alignment_verified")
        ),
        "mapping_verified": bool(quality.get("mapping_verified")),
        "coverage_mapping_verified": bool(quality.get("coverage_mapping_verified")),
        "reference_counts_verified": bool(quality.get("reference_counts_verified")),
        "reference_counts": quality.get("reference_counts"),
    }


def run_full_validation(
    manifest_path: Path,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict:
    """Exécute toute la validation loader et retourne le rapport.

    Les exceptions des loaders propagent à l'appelant (``main``), qui écrit
    alors un rapport ``ok=false`` avant de re-lever (job ``failed``).
    """
    report: dict = {
        "ok": False,
        "scope": "full_loader_validation_24h_pair",
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "started_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "variants": {},
        "pair": {},
        "limits": [
            "prompt_reencoding_include_structured_non verifie ici (voir validate_ab_full_stream.py)",
            "isolation hors-snapshots grace/strict non revérifiée ici (preuves de build + verify_ab_isolation.py)",
            "verify_sha256=False sur les passes après la première par variante (hashes déjà prouvés)",
        ],
    }
    manifest = load_ab_manifest(manifest_path)
    report["dataset_id"] = manifest["dataset_id"]
    report["row_count"] = manifest["row_count"]
    report["split"] = manifest["split"]

    mappings = {}
    for variant in VARIANTS:
        # Première passe avec re-vérification des SHA (JSONL + sidecar + parquet).
        ids = load_ab_sidecar(
            variant,
            manifest_path=manifest_path,
            data_dir=data_dir,
            verify_sha256=verify_sha256,
        )
        variant_report: dict = {"sidecar_rows": len(ids), "splits": {}}
        first = True
        for split in ("train", "validation"):
            numeric = load_ab_numeric_split(
                variant,
                split,
                feature_set="main",
                manifest_path=manifest_path,
                data_dir=data_dir,
                verify_sha256=verify_sha256 and first,
                include_mapping=True,
            )
            first = False
            variant_report["splits"][split] = _split_report(numeric)
        # Mapping complet pour la comparaison appariée (colonnes légères).
        mappings[variant] = load_ab_mapping(
            variant,
            "all",
            manifest_path=manifest_path,
            data_dir=data_dir,
            verify_sha256=False,
        )
        variant_report["mapping_all_rows"] = len(mappings[variant].match_ids)
        report["variants"][variant] = variant_report

    # --- Comparaison appariée grace24h vs strict ---
    grace_ids = load_ab_sidecar(
        "grace24h", manifest_path=manifest_path, data_dir=data_dir, verify_sha256=False
    )
    strict_ids = load_ab_sidecar(
        "strict", manifest_path=manifest_path, data_dir=data_dir, verify_sha256=False
    )
    meta_g = manifest["variants"]["grace24h"]
    meta_s = manifest["variants"]["strict"]
    root = data_dir or DEFAULT_DATA_DIR
    sidecar_sha_equal = _sha256_file(root / meta_g["sidecar"]) == _sha256_file(
        root / meta_s["sidecar"]
    )
    g, s = mappings["grace24h"], mappings["strict"]
    pair = {
        "sidecar_ids_identical": grace_ids == strict_ids,
        "sidecar_files_sha256_identical": bool(sidecar_sha_equal),
        "match_ids_identical": bool(np.array_equal(g.match_ids, s.match_ids)),
        "timestamps_identical": bool(np.array_equal(g.timestamps, s.timestamps)),
        "labels_identical": bool(np.array_equal(g.y, s.y)),
    }
    report["pair"] = pair

    flags = []
    for variant in VARIANTS:
        for split in ("train", "validation"):
            split_report = report["variants"][variant]["splits"][split]
            flags.append(split_report["full_numeric_alignment_verified"])
            flags.append(split_report["mapping_verified"])
            flags.append(split_report["coverage_mapping_verified"])
            flags.append(split_report["reference_counts_verified"])
    flags.extend(pair.values())
    report["ok"] = bool(all(flags))
    report["full_loader_validation"] = report["ok"]
    report["finished_at_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--launched-by", default="manuel")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args(argv)

    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    report_path = args.report_out or (
        args.registry_dir / f"validate_24h_loader_compat-{stamp}_report.json"
    )
    try:
        revision = json.loads(args.manifest.read_text(encoding="utf-8")).get(
            "revision", "?"
        )
    except (OSError, json.JSONDecodeError):
        revision = "?"
    exit_code = 1
    with track_job(
        script="validate_24h_loader_compat",
        objective=(
            f"Validation full-stream loader du pair 24h (manifeste revision {revision})"
        ),
        launched_by=args.launched_by,
        registry_dir=args.registry_dir,
    ) as job:
        job.set_progress(0.05, "Chargement du manifeste et des sidecars")
        try:
            report = run_full_validation(
                args.manifest, args.data_dir, verify_sha256=True
            )
        except Exception as exc:  # rapport d'échec dans tous les cas
            report = {
                "ok": False,
                "scope": "full_loader_validation_24h_pair",
                "manifest_path": str(args.manifest),
                "error": f"{type(exc).__name__}: {exc}",
                "full_loader_validation": False,
                "finished_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            job.set_progress(1.0, f"ECHEC: {type(exc).__name__}: {exc}")
            raise
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        job.set_progress(
            1.0,
            f"Validation loader terminee : ok={report['ok']} rapport={report_path.name}",
        )
        exit_code = 0 if report["ok"] else 1
    print(f"REPORT={report_path}")
    print(f"FULL_LOADER_VALIDATION={'OK' if exit_code == 0 else 'FAIL'}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
