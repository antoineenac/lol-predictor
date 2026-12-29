"""Certification full-stream des datasets A/B — PRÉPARÉ, NE PAS LANCER sans feu vert.

Généralisation de ``scripts/validate_ab_full_alignment_sample.py`` (échantillon
borné) aux **348 988 lignes des DEUX variantes**, en réutilisant les chemins
déjà testés de ``src/feature_engineering/ab_loader.py`` :

1. Re-hash SHA-256 des artefacts sources contre le manifeste **avant** le run
   (helper public tracké ``scripts/ab_validation_common.verify_source_hashes``).
2. ``load_ab_numeric_split(..., include_mapping=True, max_rows=None)`` :
   streaming JSONL validé (schéma, labels, finitude, contamination), mapping
   sidecar/parquet (timestamps monotones sur l'univers complet y compris la
   frontière train/validation, labels JSONL ``winner`` == parquet ``blue_win``,
   couverture/rang ligne à ligne), comptes de référence (labels + sous-groupes
   de couverture) et **alignement numérique complet des 290 features**
   JSONL ↔ parquet par empreintes streaming borné (32 octets/ligne, batches
   parquet de 4096 lignes).
3. Généralisation bornée de ``_verify_prompt_reencoding`` : chaque prompt JSONL
   est réencodé depuis le parquet avec
   ``format_training_example(include_structured=True)`` et comparé **octet par
   octet** (égalité de chaînes). Mémoire bornée : un passe binaire recording les
   offsets de lignes (8 octets/ligne), puis une passe parquet unique par batches
   de 4096 lignes avec accès aléatoire à la ligne JSONL correspondante
   (seek + readline + json.loads). Seule une ligne de prompt est en mémoire à
   la fois. La validation de schéma de chaque ligne JSONL est déjà assurée par
   le passage ``load_ab_numeric_split`` (même fichier, mêmes lignes).
4. **Contrôle A/B apparié** (exécuté **avant** les passes de prompts, pour
   échouer tôt) : sidecars comparés octet par octet, puis IDs, timestamps et
   labels comparés ligne à ligne entre ``grace24h`` et ``strict``. Les colonnes
   de couverture/rang ne sont **volontairement pas** comparées entre variantes :
   ce sont précisément le traitement A/B (colonnes snapshot-derived, divergence
   attendue, preuve d'isolation externe).

Le rapport ne porte ``full_dataset_validated=true`` que si la conjonction
complète passe : streaming JSONL **ET** alignement numérique **ET** prompts
**ET** mapping A/B apparié **ET** hashes sources vérifiés, sur toutes les lignes
des deux variantes. En mode complet, la vérification SHA est **obligatoire**
(``--skip-sha-verify`` n'est accepté qu'avec ``--smoke-rows``). En mode
``--smoke-rows N``, le scope reste ``smoke_only_not_certification`` et
``full_dataset_validated`` reste ``false``.

**Rapports d'échec** : toute exception survenant **pendant le job** (y compris
inattendue, ex. ``RuntimeError`` d'un encodeur) écrit un rapport ``ok=false``
avec le message d'erreur et les flags de certification à ``false``, puis est
re-levée (le registre marque le job ``failed``). Les erreurs survenant **avant
le démarrage du job** (arguments CLI invalides, manifeste illisible,
``ValueError`` « mode complet sans SHA ») ne peuvent produire **ni entrée de
job ni rapport** : elles échouent avant l'ouverture du registre. Les
interruptions (``KeyboardInterrupt``/``SystemExit``) propagent sans rapport,
mais le registre marque quand même le job ``failed``.

**Statut : préparé à la demande de la session JEV, en attente du feu vert
utilisateur pour les baselines. Ne pas lancer en l'état.**

Usage (après feu vert) :
    python scripts/validate_ab_full_stream.py --launched-by "agent:<session>"
    python scripts/validate_ab_full_stream.py --smoke-rows 32   # smoke rapide
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pyarrow.parquet as pq

from scripts.ab_validation_common import VARIANTS, verify_source_hashes
from src.feature_engineering.ab_loader import (
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_PATH,
    AbIntegrityError,
    load_ab_manifest,
    load_ab_numeric_split,
    load_ab_sidecar,
)
from src.feature_engineering.encoder import format_training_example
from src.utils.job_registry import track_job

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROLES = ("top", "jungle", "middle", "bottom", "utility")
TEXT_COLUMNS = [
    "match_id",
    "game_creation_timestamp",
    "blue_win",
    "patch_version",
    *[f"{side}_{role}_champion_name" for side in ("blue", "red") for role in ROLES],
]


def _require(condition: bool, message: str) -> None:
    """Lève AbIntegrityError si la condition est fausse."""
    if not condition:
        raise AbIntegrityError(message)


def _first_diff(expected: str, actual: str) -> int:
    """Index du premier caractère divergent (position en caractères, pas en octets)."""
    for index, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            return index
    return min(len(expected), len(actual))


def _line_offsets(
    jsonl_path: Path, expected_rows: int, allow_extra: bool
) -> np.ndarray:
    """Offsets binaires de début de chaque ligne du JSONL (passe séquentielle)."""
    offsets = np.empty(expected_rows, dtype=np.int64)
    with jsonl_path.open("rb") as handle:
        for index in range(expected_rows):
            offsets[index] = handle.tell()
            if not handle.readline():
                raise AbIntegrityError(
                    f"JSONL {jsonl_path.name} tronqué à la ligne {index}"
                )
        if not allow_extra and handle.readline():
            raise AbIntegrityError(
                f"JSONL {jsonl_path.name} contient des lignes au-delà du compte attendu"
            )
    return offsets


def _verify_prompts_full_stream(
    variant: str,
    meta: dict[str, Any],
    manifest: dict[str, Any],
    data_dir: Path,
    ids: list[str],
    expected_rows: int,
) -> None:
    """Réencode chaque prompt depuis le parquet et le compare octet par octet.

    Passe parquet unique par batches de 4096 lignes ; pour chaque ligne cible,
    la ligne JSONL correspondante est relue par seek sur son offset (mémoire
    bornée : une ligne de prompt à la fois). Lève AbIntegrityError à la première
    divergence (prompt, output ou winner), aux doublons ou aux IDs manquants.
    """
    numeric_names = list(manifest["features"]["numeric"])
    columns = list(dict.fromkeys([*TEXT_COLUMNS, *numeric_names]))
    jsonl_path = data_dir / meta["jsonl"]
    offsets = _line_offsets(
        jsonl_path, expected_rows, allow_extra=expected_rows < len(ids)
    )
    positions = {match_id: index for index, match_id in enumerate(ids[:expected_rows])}
    seen = np.zeros(expected_rows, dtype=bool)

    with pq.ParquetFile(data_dir / meta["parquet"]) as parquet_file:
        _require(
            parquet_file.metadata.num_rows == meta["parquet_rows"],
            f"Parquet {variant} : nombre de lignes divergent du manifeste",
        )
        with jsonl_path.open("rb") as handle:
            for batch in parquet_file.iter_batches(batch_size=4096, columns=columns):
                frame = batch.to_pandas()
                batch_positions = frame["match_id"].map(positions)
                selected_mask = batch_positions.notna().to_numpy()
                if not bool(np.any(selected_mask)):
                    continue
                selected = frame.loc[selected_mask]
                selected_positions = batch_positions.loc[selected_mask].to_numpy(
                    dtype=np.int64
                )
                for row_offset, position in enumerate(selected_positions):
                    position = int(position)
                    _require(
                        not bool(seen[position]),
                        f"Prompt {variant} : match_id dupliqué {ids[position]}",
                    )
                    handle.seek(int(offsets[position]))
                    actual = json.loads(handle.readline().decode("utf-8"))
                    row = selected.iloc[row_offset].to_dict()
                    expected = format_training_example(row, include_structured=True)
                    if expected["input"] != actual["input"]:
                        raise AbIntegrityError(
                            f"Prompt réencodé divergent {variant} à row_index={position}, "
                            f"match_id={ids[position]} : premier caractère différent à "
                            f"l'index {_first_diff(expected['input'], actual['input'])}"
                        )
                    if (
                        expected["output"] != actual["output"]
                        or expected["winner"] != actual["winner"]
                    ):
                        raise AbIntegrityError(
                            f"Label réencodé divergent {variant} à row_index={position}, "
                            f"match_id={ids[position]}"
                        )
                    seen[position] = True
                if bool(np.all(seen)):
                    break
    _require(
        bool(np.all(seen)),
        f"Prompts parquet manquants pour {variant} : {int(np.count_nonzero(~seen))}",
    )


def _verify_paired_ab(
    paired: dict[str, dict[str, Any]],
    sidecar_bytes: dict[str, bytes],
) -> dict[str, bool]:
    """Contrôle A/B apparié : sidecars octet par octet, IDs, timestamps, labels.

    Les colonnes de couverture/rang ne sont volontairement pas comparées :
    ce sont le traitement A/B (divergence attendue entre grace24h et strict).

    Raises:
        AbIntegrityError: À la première divergence entre les deux variantes.
    """
    grace, strict = paired["grace24h"], paired["strict"]
    checks: dict[str, bool] = {}
    checks["sidecars_byte_identical"] = (
        sidecar_bytes["grace24h"] == sidecar_bytes["strict"]
    )
    _require(
        checks["sidecars_byte_identical"],
        "Contrôle A/B apparié : sidecars grace24h/strict non identiques octet par octet",
    )
    for field, label in (
        ("match_ids", "IDs"),
        ("timestamps", "timestamps"),
        ("y", "labels"),
    ):
        left, right = grace[field], strict[field]
        if left is None or right is None:
            _require(
                left is None and right is None,
                f"Contrôle A/B apparié : présence divergente sur {label}",
            )
            checks[f"{field}_identical"] = True
            continue
        identical = bool(np.array_equal(left, right))
        checks[f"{field}_identical"] = identical
        _require(
            identical,
            f"Contrôle A/B apparié : {label} divergents entre grace24h et strict",
        )
    return checks


def run_validation(
    manifest_path: Path,
    data_dir: Path,
    *,
    smoke_rows: int | None = None,
    verify_sha256: bool = True,
    rehash_upfront: bool | None = None,
    launched_by: str = "manuel",
    registry_dir: Path | None = None,
) -> dict[str, Any]:
    """Exécute la certification full-stream et retourne le rapport.

    Args:
        manifest_path: Manifeste versionné A/B.
        data_dir: Dossier des artefacts (JSONL, sidecars, parquets).
        smoke_rows: Si fourni, limite chaque variante aux N premières lignes
            (smoke test ; ``full_dataset_validated`` reste False).
        verify_sha256: Vérifie les SHA des artefacts contre le manifeste.
            **Obligatoire en mode complet** (ValueError sinon).
        rehash_upfront: Re-hash les sources avant le run (défaut : True en mode
            complet avec vérification SHA, False sinon). Si False, les loaders
            vérifient les SHA à la lecture.
        launched_by: Origine du lancement pour le registre de jobs.
        registry_dir: Répertoire du registre de jobs (défaut : <projet>/runs).

    Returns:
        Le rapport de certification (aussi écrit dans <registry>/<job_id>_report.json,
        y compris en cas d'échec pendant le job : ``ok=false``, message d'erreur et
        flags de certification à ``false``, pour toute exception y compris
        inattendue). Les erreurs avant le démarrage du job (manifeste illisible,
        ValueError mode complet sans SHA) ne produisent ni job ni rapport.

    Raises:
        ValueError: Mode complet sans vérification SHA (avant le démarrage du job).
        AbIntegrityError: À la première divergence détectée.
        Exception: Toute erreur inattendue pendant le job, après écriture du
            rapport d'échec.
    """
    full_mode = smoke_rows is None
    if full_mode and not verify_sha256:
        raise ValueError(
            "Le mode complet exige la vérification SHA-256 des sources "
            "(verify_sha256=True) ; --skip-sha-verify est réservé au smoke test"
        )
    manifest = load_ab_manifest(manifest_path)
    if rehash_upfront is None:
        rehash_upfront = verify_sha256 and full_mode
    loader_verify_sha = verify_sha256 and not rehash_upfront
    row_count = int(manifest["row_count"])
    expected_rows = row_count if full_mode else min(int(smoke_rows), row_count)
    report_dir = (
        Path(registry_dir) if registry_dir is not None else PROJECT_ROOT / "runs"
    )

    report: dict[str, Any] = {
        "ok": False,
        "error": None,
        "scope": (
            "full_dataset_certification"
            if full_mode
            else "smoke_only_not_certification"
        ),
        "full_dataset_validated": False,
        "full_jsonl_stream_validated": False,
        "full_numeric_alignment_validated": False,
        "full_prompts_validated": False,
        "full_ab_mapping_validated": False,
        "source_hashes_verified": bool(verify_sha256),
        "smoke_rows": smoke_rows,
        "source_sha256_rehashed_upfront": bool(rehash_upfront),
        "source_sha256": {},
        "manifest_dataset_id": manifest["dataset_id"],
        "row_count": row_count,
        "split": manifest["split"],
        "variants": {},
        "pair_checks": None,
        "method_notes": [
            (
                "Alignement numérique 290 features via le streaming borné testé de "
                "ab_loader.load_ab_numeric_split (empreintes 32 octets/ligne, batches 4096)."
            ),
            (
                "Prompts réencodés avec format_training_example(include_structured=True) "
                "depuis le parquet et comparés octet par octet (égalité de chaînes, index "
                "du premier caractère divergent en cas d'échec), mémoire bornée par "
                "offsets de lignes + lectures seek."
            ),
            (
                "Validation de schéma/labels/finitude de chaque ligne JSONL assurée par "
                "le streaming iter_ab_examples interne à load_ab_numeric_split."
            ),
            (
                "Contrôle A/B apparié : sidecars octet par octet + IDs/timestamps/labels "
                "ligne à ligne ; les colonnes couverture/rang ne sont PAS comparées entre "
                "variantes (traitement A/B, divergence attendue)."
            ),
            (
                "full_dataset_validated = full_jsonl_stream AND full_numeric_alignment "
                "AND full_prompts AND full_ab_mapping AND source_hashes_verified."
            ),
        ],
    }

    with track_job(
        script="feature_engineering.validate_ab_full_stream",
        objective=(
            "Certification full-stream A/B : alignement 290 features + prompts "
            "octet par octet + contrôle apparié sur toutes les lignes des deux variantes"
            if full_mode
            else f"Smoke test full-stream A/B sur {expected_rows} lignes/variante"
        ),
        launched_by=launched_by,
        registry_dir=registry_dir,
    ) as job:
        report_path = report_dir / f"{job.job_id}_report.json"
        try:
            if rehash_upfront:
                job.set_progress(0.05, "Re-hash SHA-256 des artefacts sources")
                report["source_sha256"] = verify_source_hashes(manifest, data_dir)

            paired: dict[str, dict[str, Any]] = {}
            for index, variant in enumerate(VARIANTS):
                base = 0.10 + 0.25 * index
                meta = manifest["variants"][variant]
                job.set_progress(base, f"Alignement numérique + mapping {variant}")
                data = load_ab_numeric_split(
                    variant,
                    "all",
                    feature_set="main",
                    dtype=np.float32,
                    manifest_path=manifest_path,
                    data_dir=data_dir,
                    verify_sha256=loader_verify_sha,
                    max_rows=smoke_rows,
                    include_mapping=True,
                )
                quality = data.quality
                _require(
                    data.X.shape == (expected_rows, len(manifest["features"]["main"])),
                    f"Forme X inattendue {variant} : {data.X.shape}",
                )
                _require(
                    bool(np.all(np.isfinite(data.X))),
                    f"Matrice X non finie pour {variant}",
                )
                _require(
                    bool(quality["mapping_verified"])
                    and bool(quality["coverage_mapping_verified"]),
                    f"Mapping non vérifié pour {variant}",
                )
                if full_mode:
                    _require(
                        bool(quality["full_numeric_alignment_verified"]),
                        f"Alignement numérique complet non activé pour {variant}",
                    )
                    _require(
                        bool(quality["reference_counts_verified"]),
                        f"Comptes de référence non vérifiés pour {variant}",
                    )

                train_end = int(manifest["split"]["train"]["end"])
                timestamps = data.timestamps
                boundary = None
                if timestamps is not None and train_end < len(timestamps):
                    boundary = [
                        int(timestamps[train_end - 1]),
                        int(timestamps[train_end]),
                    ]
                    _require(
                        boundary[0] <= boundary[1],
                        f"Frontière train/validation non monotone pour {variant}",
                    )
                y = data.y
                paired[variant] = {
                    "match_ids": data.match_ids.copy(),
                    "timestamps": None if timestamps is None else timestamps.copy(),
                    "y": y.copy(),
                }
                report["variants"][variant] = {
                    "rows_validated": int(quality["n_rows"]),
                    "numeric_features_compared_per_row": len(
                        manifest["features"]["numeric"]
                    ),
                    "full_numeric_alignment_verified": bool(
                        quality["full_numeric_alignment_verified"]
                    ),
                    "alignment_scope": quality["alignment_scope"],
                    "mapping_verified": bool(quality["mapping_verified"]),
                    "coverage_mapping_verified": bool(
                        quality["coverage_mapping_verified"]
                    ),
                    "reference_counts_verified": bool(
                        quality["reference_counts_verified"]
                    ),
                    "labels_train_blue": int(y[:train_end].sum()),
                    "labels_validation_blue": int(y[train_end:].sum()),
                    "boundary_timestamps": boundary,
                    "first_match_id": str(data.match_ids[0]),
                    "last_match_id": str(data.match_ids[-1]),
                    "parquet_rows": int(meta["parquet_rows"]),
                    "parquet_columns": int(meta["parquet_columns"]),
                }
                del data
                print(
                    f"{variant}: alignement numérique OK ({expected_rows} lignes x "
                    f"{len(manifest['features']['numeric'])} features)",
                    flush=True,
                )

            job.set_progress(
                0.60, "Contrôle A/B apparié (sidecars, IDs, timestamps, labels)"
            )
            sidecar_bytes = {
                variant: (
                    data_dir / manifest["variants"][variant]["sidecar"]
                ).read_bytes()
                for variant in VARIANTS
            }
            report["pair_checks"] = _verify_paired_ab(paired, sidecar_bytes)

            # Les passes de prompts (coûteuses) ne démarrent qu'après le
            # contrôle apparié : une divergence A/B échoue ainsi tôt.
            for index, variant in enumerate(VARIANTS):
                job.set_progress(
                    0.65 + 0.15 * index,
                    f"Réencodage prompts octet par octet {variant}",
                )
                meta = manifest["variants"][variant]
                ids = load_ab_sidecar(
                    variant,
                    manifest_path=manifest_path,
                    data_dir=data_dir,
                    verify_sha256=loader_verify_sha,
                )
                _verify_prompts_full_stream(
                    variant, meta, manifest, data_dir, ids, expected_rows
                )
                report["variants"][variant][
                    "prompts_reencoded_compared"
                ] = expected_rows
                report["variants"][variant][
                    "prompt_compare_method"
                ] = "byte_exact_string_equality_include_structured_bounded_memory"
                report["variants"][variant]["prompt_include_structured"] = True
                print(
                    f"{variant}: prompts OK ({expected_rows} prompts exacts "
                    "octet par octet)",
                    flush=True,
                )

            if full_mode:
                report["full_jsonl_stream_validated"] = True
                report["full_numeric_alignment_validated"] = all(
                    report["variants"][v]["full_numeric_alignment_verified"]
                    for v in VARIANTS
                )
                report["full_prompts_validated"] = True
                report["full_ab_mapping_validated"] = True
                report["full_dataset_validated"] = bool(
                    report["full_jsonl_stream_validated"]
                    and report["full_numeric_alignment_validated"]
                    and report["full_prompts_validated"]
                    and report["full_ab_mapping_validated"]
                    and report["source_hashes_verified"]
                )
            report["ok"] = True
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            mode_label = "Certification" if full_mode else "Smoke"
            job.set_progress(1.0, f"{mode_label} OK — {report_path.name}")
            print(f"REPORT: {report_path}", flush=True)
        except Exception as exc:
            # Filet de sécurité : TOUTE exception pendant le job (y compris
            # inattendue, ex. RuntimeError d'un encodeur) produit un rapport
            # d'échec avec les flags de certification à false, puis est
            # re-levée pour que track_job marque le job failed.
            # KeyboardInterrupt/SystemExit (BaseException) propagent sans
            # rapport ; le registre marque quand même le job failed.
            report["ok"] = False
            report["error"] = f"{type(exc).__name__}: {exc}"
            for flag in (
                "full_dataset_validated",
                "full_jsonl_stream_validated",
                "full_numeric_alignment_validated",
                "full_prompts_validated",
                "full_ab_mapping_validated",
            ):
                report[flag] = False
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"REPORT: {report_path}", flush=True)
            raise
    return report


def parse_args() -> argparse.Namespace:
    """Parse les paramètres de la certification full-stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--launched-by", default="manuel")
    parser.add_argument("--registry-dir", type=Path, default=None)
    parser.add_argument(
        "--smoke-rows",
        type=int,
        default=None,
        help="Smoke test sur les N premières lignes par variante (pas de certification)",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Force la vérification SHA même en mode smoke",
    )
    parser.add_argument(
        "--skip-sha-verify",
        action="store_true",
        help="Désactive la vérification SHA (smoke test uniquement, avec --smoke-rows)",
    )
    parser.add_argument(
        "--no-rehash-upfront",
        action="store_true",
        help="Ne pas re-hasher les sources avant le run (les loaders vérifient à la lecture)",
    )
    args = parser.parse_args()
    if args.smoke_rows is not None and args.smoke_rows <= 0:
        parser.error("--smoke-rows doit être strictement positif")
    if args.skip_sha_verify and args.smoke_rows is None:
        parser.error(
            "--skip-sha-verify n'est accepté qu'avec --smoke-rows (smoke test)"
        )
    return args


def main() -> int:
    """Point d'entrée CLI : exit 0 si la certification passe, 1 sinon."""
    args = parse_args()
    smoke = args.smoke_rows is not None
    verify_sha256 = not args.skip_sha_verify and (not smoke or args.verify_sha256)
    rehash_upfront = False if args.no_rehash_upfront else None
    try:
        report = run_validation(
            args.manifest,
            args.data_dir,
            smoke_rows=args.smoke_rows,
            verify_sha256=verify_sha256,
            rehash_upfront=rehash_upfront,
            launched_by=args.launched_by,
            registry_dir=args.registry_dir,
        )
    except (AbIntegrityError, ValueError) as exc:
        print(f"ECHEC CERTIFICATION: {exc}", flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 — frontière CLI : convertir toute
        # erreur inattendue en exit 1 (le rapport d'échec a déjà été écrit
        # dans run_validation ; ici on ne fait qu'afficher et retourner le code)
        print(f"ECHEC INATTENDU: {type(exc).__name__}: {exc}", flush=True)
        return 1
    if report["full_dataset_validated"]:
        print(
            "VERDICT: FULL DATASET CERTIFIE (2 variantes, toutes lignes, tous prompts, "
            "controle A/B apparie, hashes verifies)",
            flush=True,
        )
    else:
        print("VERDICT: SMOKE OK — PAS UNE CERTIFICATION FULL DATASET", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
