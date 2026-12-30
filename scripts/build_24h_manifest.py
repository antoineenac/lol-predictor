"""Génère le manifeste A/B-compatible du pair dataset 24 h (révision courante).

Le pair 24 h contient deux variantes sur exactement les mêmes ``match_id`` :
``grace24h`` (développement, fuite LP ±20-30 acceptée) et ``strict``
(confirmation, snapshots strictement pré-match). Les sidecars des deux
variantes sont byte-identiques (même SHA-256), ce qui prouve l'appariement
des IDs.

**Reclassement (révision 4, décision utilisateur 30/12)** : les deux builds
ayant tourné sur le raw live à ~15 h d'écart, une dérive d'inputs est prouvée
(151 colonnes hors snapshots différentes, 47,1 % des lignes) — les deux
variantes sont des **datasets indépendants non comparables A/B**. Seule la
variante ``strict`` constitue le dataset 24 h de référence ; ``grace24h`` est
conservée pour référence. Le bloc ``ab_status`` du manifeste le documente.

Le manifeste produit satisfait le contrat de
:func:`src.feature_engineering.ab_loader.validate_ab_manifest` :
- toutes les clés top-level requises ;
- bornes de split **exclusives** (``end`` exclus) comme ``_split_bounds`` ;
- ``blue``/``red`` par split recalculés depuis le parquet ;
- ``coverage_reference`` pour les deux variantes (depuis les scans JSONL) ;
- métadonnées parquet (lignes/colonnes) lues depuis les fichiers réels.

Usage ::

    python scripts/build_24h_manifest.py

Le script échoue bruyamment (assert) si un artefact divergent : nombres de
lignes JSONL/sidecar, unicité des IDs, SHA des sidecars différents, métadonnées
parquet inattendues ou comptes de labels divergents.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pyarrow.parquet as pq

from src.feature_engineering.ab_loader import (
    SUBGROUP_NAMES,
    iter_ab_examples,
    load_ab_manifest,
    load_ab_mapping,
    load_ab_numeric_split,
    load_ab_sidecar,
)

DATA = PROJECT_ROOT / "data" / "processed"
MANIFEST = PROJECT_ROOT / "configs" / "jev_24h_20261229.json"
AB_MANIFEST = PROJECT_ROOT / "configs" / "jev_ab_20261229.json"

GRACE_JSONL = "jev_dataset_24h_20261229.jsonl"
GRACE_SIDECAR = "jev_dataset_24h_20261229.match_ids.txt"
GRACE_PARQUET = "match_features_full_24h.parquet"
STRICT_JSONL = "jev_dataset_24h_strict_20261230.jsonl"
STRICT_SIDECAR = "jev_dataset_24h_strict_20261230.match_ids.txt"
STRICT_PARQUET = "match_features_full_24h_strict.parquet"
GRACE_STATS = "jev_dataset_24h_20261229-coverage_stats.json"
STRICT_STATS = "jev_dataset_24h_strict_20261230-coverage_stats.json"

ROW_COUNT = 51_969
PARQUET_COLUMNS = 310
EXPECTED_LABELS = (
    21_869,
    22_305,
    3_938,
    3_857,
)  # blue_train, red_train, blue_val, red_val
PREVIOUS_MANIFEST_SHA256 = (
    "de63fc51535cf4254c76bf475010a4b6c4b4e0ae0add3f56b10f421c27a7250f"
)


def sha256_file(path: Path) -> str:
    """SHA-256 d'un fichier, lu par blocs."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_artifacts() -> tuple[dict[str, tuple[int, int]], list[str]]:
    """Vérifie comptages, unicité, sidecars identiques et métadonnées parquet."""
    for name in (GRACE_JSONL, STRICT_JSONL):
        with open(DATA / name, encoding="utf-8") as handle:
            n = sum(1 for _ in handle)
        assert n == ROW_COUNT, (name, n)
    ids: list[str] | None = None
    for name in (GRACE_SIDECAR, STRICT_SIDECAR):
        lines = (DATA / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == ROW_COUNT and len(set(lines)) == ROW_COUNT, name
        if ids is None:
            ids = lines
        else:
            assert lines == ids, "sidecars grace/strict divergents"
    assert sha256_file(DATA / GRACE_SIDECAR) == sha256_file(DATA / STRICT_SIDECAR)
    meta: dict[str, tuple[int, int]] = {}
    for name in (GRACE_PARQUET, STRICT_PARQUET):
        pf = pq.ParquetFile(DATA / name)
        meta[name] = (pf.metadata.num_rows, len(pf.schema_arrow.names))
        assert meta[name][1] == PARQUET_COLUMNS, (name, meta[name])
        assert meta[name][0] >= ROW_COUNT, (name, meta[name])
    assert ids is not None
    return meta, ids


def _label_counts(ids: list[str]) -> tuple[int, int, int, int]:
    """blue/red par split recalculés depuis le parquet grâce (indépendant du JSONL)."""
    n = len(ids)
    n_val = max(1, int(n * 0.15))
    cut = n - n_val
    frame = pq.read_table(
        DATA / GRACE_PARQUET, columns=["match_id", "blue_win"]
    ).to_pandas()
    frame = frame.set_index("match_id").loc[ids]
    y = frame["blue_win"].to_numpy().astype(np.int64)
    blue_train, blue_val = int(y[:cut].sum()), int(y[cut:].sum())
    counts = (blue_train, cut - blue_train, blue_val, n_val - blue_val)
    assert counts == EXPECTED_LABELS, counts
    return counts


def build_manifest() -> dict:
    """Assemble le manifeste révision 2 depuis les artefacts réels."""
    meta, ids = _check_artifacts()
    blue_train, red_train, blue_val, red_val = _label_counts(ids)
    n = len(ids)
    n_val = max(1, int(n * 0.15))
    cut = n - n_val

    ab = json.loads(AB_MANIFEST.read_text(encoding="utf-8"))
    grace_stats = json.loads((DATA / GRACE_STATS).read_text(encoding="utf-8"))
    strict_stats = json.loads((DATA / STRICT_STATS).read_text(encoding="utf-8"))
    for stats in (grace_stats, strict_stats):
        for part in ("train", "validation"):
            assert set(stats["subgroups"][part]) == set(SUBGROUP_NAMES)

    cov_defs = ab.get("coverage_definitions")
    if cov_defs and any(
        s in json.dumps(cov_defs) for s in ("348988", "jev_dataset_ab")
    ):
        cov_defs = None

    manifest = {
        "manifest_version": 1,
        "revision": 4,
        "dataset_id": "jev_24h_20261229",
        "description": (
            "Pair 24h soloQ (queue 420) : memes 51 969 match_id dans les deux variantes, "
            "collectes en mode --max-match-age-hours 24 (matchs joues il y a <= 24 h au moment "
            "de la collecte, ere >= 2026-12-27). grace24h = developpement (grâce 24 h "
            "apres la FIN du match, fuite LP +/-20-30 acceptee) ; strict = confirmation "
            "(snapshots strictement pre-debut). Sidecars byte-identiques (meme SHA-256). "
            "RECLASSEMENT (decision utilisateur 30/12, revision 4) : datasets INDEPENDANTS "
            "non comparables A/B — derive d'inputs prouvee entre les builds (voir ab_status) ; "
            "seule la variante strict est le dataset 24h de reference."
        ),
        "revision_history": [
            {
                "revision": 1,
                "note": (
                    "Manifeste initial grace seul, bornes de split inclusives — INCOMPATIBLE "
                    "ab_loader (countercheck JEV 29/12 : LOADER_COMPATIBLE=False). Ne pas utiliser."
                ),
                "manifest_sha256": PREVIOUS_MANIFEST_SHA256,
            },
            {
                "revision": 2,
                "note": (
                    "Manifeste A/B-compatible : toutes les cles requises, bornes EXCLUSIVES "
                    "(train [0,44174), validation [44174,51969)), deux variantes grace24h+strict, "
                    "blue/red par split, coverage_reference des deux variantes."
                ),
            },
            {
                "revision": 3,
                "note": (
                    "Correction de vocabulaire (revue JEV) : la grâce 24 h court après la FIN "
                    "du match (seuil = début + durée + 24 h, post_match_grace_ms), pas après "
                    "le début — accepted_leakage et description corrigés. Aucun changement "
                    "d'artefacts, de split ou de références."
                ),
            },
            {
                "revision": 4,
                "note": (
                    "Reclassement (decision utilisateur 30/12) : les deux variantes sont des "
                    "datasets INDEPENDANTS non comparables A/B (derive d'inputs prouvee entre "
                    "les builds, voir bloc ab_status). Seule la variante strict constitue le "
                    "dataset 24h de reference ; rebuilds 24h futurs strict-only. Artefacts, "
                    "split et references inchanges."
                ),
            },
        ],
        "row_count": n,
        "top_level_keys": list(ab["top_level_keys"]),
        "split": {
            "method": "temporal_positional",
            "shuffle": False,
            "formula": (
                "n_val = max(1, int(n * 0.15)) ; train = [0, n - n_val) ; "
                "validation = [n - n_val, n) — bornes EXCLUSIVES (end exclus), "
                "comme ab_loader._split_bounds"
            ),
            "train": {
                "start": 0,
                "end": cut,
                "count": cut,
                "blue": blue_train,
                "red": red_train,
            },
            "validation": {
                "start": cut,
                "end": n,
                "count": n_val,
                "blue": blue_val,
                "red": red_val,
            },
        },
        "features": ab["features"],
        "sidecar": {
            "row_count": n,
            "unique_ids": n,
            "sha256": sha256_file(DATA / GRACE_SIDECAR),
        },
        "variants": {
            "grace24h": {
                "jsonl": GRACE_JSONL,
                "jsonl_sha256": sha256_file(DATA / GRACE_JSONL),
                "sidecar": GRACE_SIDECAR,
                "parquet": GRACE_PARQUET,
                "parquet_sha256": sha256_file(DATA / GRACE_PARQUET),
                "parquet_rows": meta[GRACE_PARQUET][0],
                "parquet_columns": meta[GRACE_PARQUET][1],
                "snapshot_policy": "pre_match_plus_24h_grace",
                "usage": "development",
                "accepted_leakage": (
                    "Snapshots joueurs fetches jusqu'a 24 h apres la FIN du match "
                    "(seuil = debut + duree + 24 h, cf. temporal_contexts.py "
                    "post_match_grace_ms) : fuite LP +/-20-30 explicitement acceptee "
                    "pour le developpement. Ne jamais presenter cette variante comme "
                    "strict pre-match."
                ),
            },
            "strict": {
                "jsonl": STRICT_JSONL,
                "jsonl_sha256": sha256_file(DATA / STRICT_JSONL),
                "sidecar": STRICT_SIDECAR,
                "parquet": STRICT_PARQUET,
                "parquet_sha256": sha256_file(DATA / STRICT_PARQUET),
                "parquet_rows": meta[STRICT_PARQUET][0],
                "parquet_columns": meta[STRICT_PARQUET][1],
                "snapshot_policy": "strict_pre_match",
                "usage": "confirmation",
                "accepted_leakage": (
                    "Aucune : snapshots strictement anterieurs au debut du match "
                    "(politique strict_pre_match, snapshot_grace_hours=None)."
                ),
            },
        },
        "coverage_reference": {
            "grace24h": {
                p: grace_stats["subgroups"][p] for p in ("train", "validation")
            },
            "strict": {
                p: strict_stats["subgroups"][p] for p in ("train", "validation")
            },
        },
        "ab_status": {
            "controlled_ab": False,
            "status": (
                "datasets independants non comparables A/B (decision utilisateur 30/12, "
                "revision 4)"
            ),
            "reason": (
                "Derive d'inputs prouvee entre les deux builds (raw live a ~15 h d'ecart, "
                "lag de collecte p50 ~9 h / max ~24,5 h) : 151 colonnes hors snapshots "
                "differentes, 24 458/51 969 lignes (47,1 %) touchees, dont 100 % des matchs "
                "du 29/12, 22,2 % du 28/12, 2,4 % du 27/12. verify_ab_isolation.py exit 1. "
                "Diagnostic : data/processed/ab_24h_isolation_diagnostic.json SHA-256 "
                "b9a32ecb7f2a1aab4843259106fdb1253e3827ce7f403aef0c10e8813b976c19."
            ),
            "reference_variant": "strict",
            "usage_policy": (
                "Seule la variante strict constitue le dataset 24h de reference (rebuilds "
                "24h futurs strict-only, qui se complete au fur et a mesure de la collecte). "
                "grace24h est conservee pour reference/reproductibilite et ne doit pas etre "
                "comparee metrique a metrique avec strict. Les champs usage/snapshot_policy "
                "du contrat ab_loader sont conserves pour compatibilite loader uniquement."
            ),
        },
        "required_mapping_columns": list(ab["required_mapping_columns"]),
        "coverage_columns": list(ab["coverage_columns"]),
        "provenance": {
            "manifest_generated_at_utc": datetime.datetime.now(
                datetime.UTC
            ).isoformat(),
            "population": (
                "Matchs soloQ collectes en mode 24 h glissant (ere mtime >= 2026-12-27, age a la "
                "collecte <= 26 h), periode de jeu 2026-12-27T15:34:54Z -> 2026-12-29T19:44:30Z, "
                "patch unique 16.24, 14 regions."
            ),
            "pairing": (
                "Sidecars grace/strict byte-identiques (cmp exit 0 + SHA-256 identique) ; "
                "restrict fail-fast 51969/427611 exact au build strict."
            ),
            "grace_build": {
                "job_id": "feature_engineering-build_dataset_24h-20261229-200857-f5b133",
                "exit_proof": "runs/feature_engineering-build_dataset_24h-20261229-200857-f5b133_exit_proof.json",
                "log": "data/processed/build_24h_20261229.log",
                "stats": f"data/processed/{GRACE_STATS}",
            },
            "strict_build": {
                "job_id": "feature_engineering-build_dataset_24h-20261230-111528-461adb",
                "exit_proof": "runs/feature_engineering-build_dataset_24h-20261230-111528-461adb_exit_proof.json",
                "log": "data/processed/build_24h_strict_20261230.log",
                "stats": f"data/processed/{STRICT_STATS}",
                "command": (
                    "scripts/build_dataset_24h.py --strict-snapshots --sidecar-path "
                    "data/processed/jev_dataset_24h_20261229.restrict.match_ids.txt"
                ),
            },
            "builder_script": "scripts/build_dataset_24h.py (commit 328eb02) + scripts/build_jev_dataset.py",
            "features_identity": (
                "Liste des 290 features identique au manifeste A/B configs/jev_ab_20261229.json "
                "(verifiee sur les deux variantes par les scans de coverage)."
            ),
        },
        "notes": (
            "Split temporel positionnel sans shuffle, monotonie verifiee par ab_loader sur "
            "l'univers complet avant decoupage (frontiere 44174 incluse). grace24h=development, "
            "strict=confirmation ; metriques par sous-groupes de couverture obligatoires. Ce "
            "manifeste remplace la revision 1 (incompatible ab_loader). Depuis la revision 4 : "
            "pair reclassé en datasets INDEPENDANTS non comparables A/B (voir ab_status) — ne "
            "pas comparer grace24h et strict metrique a metrique ; dataset 24h de reference = "
            "strict uniquement."
        ),
    }
    if cov_defs:
        manifest["coverage_definitions"] = cov_defs
    return manifest


def smoke_validate(manifest_path: Path) -> None:
    """Smoke tests loader sur les deux variantes (8 lignes par split)."""
    manifest = load_ab_manifest(manifest_path)
    n = manifest["row_count"]
    cut = manifest["split"]["train"]["end"]
    for variant in ("grace24h", "strict"):
        ids = load_ab_sidecar(variant, manifest_path=manifest_path, verify_sha256=True)
        assert len(ids) == n
        train_ex = list(
            iter_ab_examples(variant, "train", manifest_path=manifest_path, max_rows=8)
        )
        assert len(train_ex) == 8 and train_ex[0].row_index == 0
        assert train_ex[0].match_id == ids[0]
        val_ex = list(
            iter_ab_examples(
                variant,
                "validation",
                manifest_path=manifest_path,
                verify_sha256=False,
                max_rows=8,
            )
        )
        assert len(val_ex) == 8 and val_ex[0].row_index == cut
        assert val_ex[0].match_id == ids[cut]
        mapping = load_ab_mapping(
            variant, "all", manifest_path=manifest_path, verify_sha256=True, max_rows=8
        )
        assert len(mapping.match_ids) == 8 and mapping.reference_verified is False
        numeric = load_ab_numeric_split(
            variant,
            "all",
            feature_set="main",
            manifest_path=manifest_path,
            verify_sha256=False,
            max_rows=8,
        )
        assert numeric.X.shape == (8, manifest["features"]["main_count"])
        assert numeric.quality["alignment_scope"] == "coverage_rank_labels_only_smoke"
        print(
            f"SMOKE OK {variant:9s} sidecar={len(ids)} train[0]={train_ex[0].match_id} "
            f"val[{cut}]={val_ex[0].match_id} X={numeric.X.shape}"
        )


def main() -> int:
    """Écrit le manifeste, le valide avec ab_loader et joue les smoke tests."""
    manifest = build_manifest()
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"manifeste revision {manifest['revision']} ecrit : {MANIFEST}")
    print(f"MANIFEST_SHA256={sha256_file(MANIFEST)}")
    load_ab_manifest(MANIFEST)
    print("load_ab_manifest: OK")
    smoke_validate(MANIFEST)
    print("LOADER_COMPATIBLE_SMOKE=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
