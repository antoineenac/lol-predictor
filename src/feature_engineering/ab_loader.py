"""Loaders versionnés pour le couple A/B JEV figé du 2026-12-29.

Le couple contient deux politiques de snapshots sur exactement les mêmes
``match_id`` : ``grace24h`` pour le développement (fuite LP ±20-30 acceptée)
et ``strict`` pour la confirmation. Ce module n'entraîne aucun modèle.

Trois accès complémentaires sont fournis :
- :func:`iter_ab_examples` streame les prompts JSONL associés au sidecar ;
- :func:`load_ab_mapping` joint sidecar et parquet (timestamps, labels, couverture)
  et vérifie la monotonie temporelle globale avant de découper un split ;
- :func:`load_ab_numeric_split` construit une matrice numérique et les
  sous-groupes de couverture. Sur un split complet avec mapping, les 290 valeurs
  de chaque ligne JSONL sont comparées à celles du parquet ; un smoke ``max_rows``
  se limite aux labels et à la couverture/rang et le déclare dans ``quality``.

Par défaut, les SHA-256 des artefacts sont revérifiés avant lecture. Le flag
``verify_sha256=False`` est réservé aux cas où cette intégrité vient d'être
prouvée ailleurs ; il est enregistré dans les métadonnées de retour.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "configs" / "jev_ab_20261229.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MANIFEST_VERSION = 1
VARIANTS = ("grace24h", "strict")
SPLITS = ("all", "train", "validation")
TOP_LEVEL_KEYS = frozenset({"input", "numeric_features", "output", "winner"})
MAPPING_COLUMNS = ("match_id", "game_creation_timestamp", "blue_win")
COVERAGE_COLUMNS = (
    "blue_pre_match_coverage",
    "red_pre_match_coverage",
    "diff_pre_match_coverage",
    "blue_rank_score_mean",
    "red_rank_score_mean",
    "diff_rank_score_mean",
)
COVERAGE_EXCLUSION_COLUMNS = frozenset(
    {
        "blue_pre_match_coverage",
        "red_pre_match_coverage",
        "diff_pre_match_coverage",
    }
)
SUBGROUP_NAMES = (
    "any_real_rank",
    "both_coverage_positive",
    "both_coverage_ge_0_8",
    "both_coverage_eq_1",
    "coverage_missing",
)

NAN_PROMPT_RE = re.compile(r"\bnan\b", re.IGNORECASE)
UNKNOWN_PROMPT_RE = re.compile(r"\bInconnu\b")
LABEL_LEAK_PROMPT_RE = re.compile(
    r"\b(?:winner|blue_win|red_win)\b\s*(?::|=|\bis\b)\s*[\"']?(?:blue|red)\b"
    r"|[\"'](?:winner|blue_win|red_win)[\"']\s*:\s*[\"'](?:blue|red)[\"']",
    re.IGNORECASE,
)
SHA256_RE = re.compile(r"[0-9a-f]{64}")
FORBIDDEN_EXACT_FEATURES = frozenset(
    {"match_id", "game_creation_timestamp", "blue_win", "red_win", "winner"}
)
FORBIDDEN_FEATURE_SUBSTRINGS = (
    "roles_filled",
    "unique_champions",
    "__",
    "kill",
    "death",
    "assist",
    "duration",
    "item",
    "gold",
    "vision",
    "ward",
    "damage",
    "tower",
    "inhib",
    "baron",
    "dragon",
    "result",
)


class AbLoaderError(ValueError):
    """Erreur de contrat du manifeste ou des loaders A/B."""


class AbIntegrityError(AbLoaderError):
    """Divergence d'intégrité, de schéma, de mapping ou de référence."""


@dataclass(frozen=True)
class AbExample:
    """Un exemple JSONL associé positionnellement à son ``match_id`` sidecar."""

    row_index: int
    match_id: str
    prompt: str
    winner: str
    y: int
    output: dict[str, float]
    numeric_features: dict[str, float]


@dataclass
class AbMappingSplit:
    """Mapping parquet d'un split, dans l'ordre temporel du sidecar."""

    variant: str
    split: str
    row_index: np.ndarray
    match_ids: np.ndarray
    timestamps: np.ndarray
    y: np.ndarray
    coverage: dict[str, np.ndarray]
    sha256_verified: bool
    reference_verified: bool


@dataclass
class AbNumericSplit:
    """Matrice numérique et métadonnées d'alignement d'un split A/B."""

    variant: str
    split: str
    snapshot_policy: str
    usage: str
    feature_set: str
    X: np.ndarray
    y: np.ndarray
    row_index: np.ndarray
    match_ids: np.ndarray
    timestamps: np.ndarray | None
    feature_names: list[str]
    coverage: dict[str, np.ndarray]
    subgroups: dict[str, np.ndarray]
    quality: dict[str, Any]


def _expect(
    condition: bool, message: str, error: type[AbLoaderError] = AbLoaderError
) -> None:
    if not condition:
        raise error(message)


def _is_int(value: Any) -> bool:
    """True pour un entier JSON, en excluant explicitement les booléens."""
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"Constante JSON non standard interdite : {value}")


def _require_keys(obj: Any, keys: set[str], context: str) -> None:
    _expect(isinstance(obj, dict), f"{context} doit être un objet JSON")
    missing = sorted(keys - set(obj))
    _expect(not missing, f"{context} : clés manquantes {missing}")


def _string_list(value: Any, context: str) -> list[str]:
    _expect(isinstance(value, list), f"{context} doit être une liste")
    _expect(
        all(isinstance(item, str) and item for item in value),
        f"{context} doit contenir uniquement des chaînes non vides",
    )
    return list(value)


def _sorted_unique(values: list[str], context: str) -> None:
    _expect(
        all("\n" not in value and "\r" not in value for value in values),
        f"{context} contient un saut de ligne, canonicalisation SHA ambiguë",
    )
    _expect(values == sorted(values), f"{context} doit être triée lexicalement")
    _expect(len(values) == len(set(values)), f"{context} contient des doublons")


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def feature_list_sha256(feature_names: Sequence[str]) -> str:
    """Hash stable d'une liste ordonnée de features, sans newline final.

    Args:
        feature_names: Noms dans leur ordre canonique.

    Returns:
        SHA-256 hexadécimal de ``"\\n".join(feature_names)`` en UTF-8.
    """
    return hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Calcule le SHA-256 d'un fichier par chunks de 1 Mio.

    Args:
        path: Fichier à lire en binaire.

    Returns:
        Empreinte SHA-256 hexadécimale.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file_sha256(path: Path, expected: str, label: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise AbIntegrityError(
            f"SHA-256 {label} divergent pour {path} : attendu {expected}, obtenu {actual}"
        )


def validate_ab_manifest(manifest: Mapping[str, Any]) -> None:
    """Valide la structure, les politiques et les comptes d'un manifeste A/B.

    Args:
        manifest: Manifeste déjà parsé.

    Raises:
        AbLoaderError: Si le contrat de version, de split ou de features est rompu.
        AbIntegrityError: Si les hashes de listes ou comptes de référence sont incohérents.
    """
    _require_keys(
        manifest,
        {
            "manifest_version",
            "dataset_id",
            "row_count",
            "top_level_keys",
            "split",
            "features",
            "sidecar",
            "variants",
            "coverage_reference",
            "required_mapping_columns",
            "coverage_columns",
        },
        "manifeste",
    )
    _expect(
        _is_int(manifest["manifest_version"])
        and manifest["manifest_version"] == MANIFEST_VERSION,
        "Version de manifeste invalide",
    )
    _expect(
        isinstance(manifest["dataset_id"], str) and bool(manifest["dataset_id"]),
        "dataset_id invalide",
    )
    row_count = manifest["row_count"]
    _expect(_is_int(row_count) and row_count > 0, "row_count invalide")
    _expect(set(manifest["top_level_keys"]) == TOP_LEVEL_KEYS, "Clés JSONL inattendues")

    features = manifest["features"]
    _require_keys(
        features,
        {
            "numeric_count",
            "numeric",
            "numeric_sha256",
            "main_count",
            "main",
            "main_sha256",
            "boolean_count",
            "boolean_features",
            "boolean_sha256",
            "identifier_count",
            "identifiers",
            "coverage_count",
            "coverage",
        },
        "features",
    )
    numeric = _string_list(features["numeric"], "features.numeric")
    main = _string_list(features["main"], "features.main")
    boolean_features = _string_list(
        features["boolean_features"], "features.boolean_features"
    )
    identifiers = _string_list(features["identifiers"], "features.identifiers")
    coverage_excluded = _string_list(features["coverage"], "features.coverage")
    for name, values in (
        ("features.numeric", numeric),
        ("features.main", main),
        ("features.boolean_features", boolean_features),
        ("features.identifiers", identifiers),
        ("features.coverage", coverage_excluded),
    ):
        _sorted_unique(values, name)
    for key, values in (
        ("numeric_count", numeric),
        ("main_count", main),
        ("boolean_count", boolean_features),
        ("identifier_count", identifiers),
        ("coverage_count", coverage_excluded),
    ):
        _expect(
            _is_int(features[key]) and features[key] == len(values),
            f"{key} divergent ou non entier",
        )
    _expect(
        features["numeric_sha256"] == feature_list_sha256(numeric),
        "SHA de features.numeric divergent",
        AbIntegrityError,
    )
    _expect(
        features["main_sha256"] == feature_list_sha256(main),
        "SHA de features.main divergent",
        AbIntegrityError,
    )
    _expect(
        features["boolean_sha256"] == feature_list_sha256(boolean_features),
        "SHA de features.boolean_features divergent",
        AbIntegrityError,
    )
    _expect(
        set(main) <= set(numeric), "features.main n'est pas un sous-ensemble de numeric"
    )
    _expect(
        set(boolean_features) <= set(numeric),
        "features.boolean_features n'est pas un sous-ensemble de numeric",
    )
    excluded = set(identifiers) | set(coverage_excluded)
    _expect(
        set(numeric) - set(main) == excluded and set(main).isdisjoint(excluded),
        "main doit être exactement numeric - identifiers - coverage",
        AbIntegrityError,
    )
    _expect(
        set(coverage_excluded) == COVERAGE_EXCLUSION_COLUMNS,
        "Les trois colonnes de couverture exclues sont inattendues",
    )
    coverage_columns = _string_list(manifest["coverage_columns"], "coverage_columns")
    _expect(
        set(coverage_columns) == set(COVERAGE_COLUMNS), "coverage_columns inattendues"
    )
    _expect(
        set(COVERAGE_COLUMNS) <= set(numeric),
        "Colonnes de couverture absentes de numeric",
    )
    _expect(
        set(manifest["required_mapping_columns"]) == set(MAPPING_COLUMNS),
        "required_mapping_columns inattendues",
    )

    for name in numeric:
        lower_name = name.lower()
        _expect(
            lower_name not in FORBIDDEN_EXACT_FEATURES, f"Feature interdite : {name}"
        )
        _expect(
            not any(part in lower_name for part in FORBIDDEN_FEATURE_SUBSTRINGS),
            f"Feature de missingness/post-match interdite : {name}",
        )
    for name in main:
        lower_name = name.lower()
        _expect(
            "champion_id" not in lower_name and "queue_id" not in lower_name,
            f"Identifiant technique présent dans main : {name}",
        )
        _expect(
            "pre_match_coverage" not in lower_name,
            f"Couverture présente dans main : {name}",
        )

    split = manifest["split"]
    _require_keys(split, {"method", "shuffle", "train", "validation"}, "split")
    _expect(
        split["method"] == "temporal_positional",
        "Le split doit être temporel positionnel",
    )
    _expect(split["shuffle"] is False, "Le shuffle du split A/B est interdit")
    parts: dict[str, dict[str, Any]] = {}
    for name in ("train", "validation"):
        part = split[name]
        _require_keys(part, {"start", "end", "count", "blue", "red"}, f"split.{name}")
        start, end, count = part["start"], part["end"], part["count"]
        _expect(
            all(_is_int(value) for value in (start, end, count)),
            f"split.{name} : bornes entières requises",
        )
        _expect(
            0 <= start < end and end - start == count,
            f"split.{name} : bornes invalides",
        )
        blue, red = part["blue"], part["red"]
        _expect(
            all(_is_int(value) and value >= 0 for value in (blue, red)),
            f"split.{name} : labels invalides",
        )
        _expect(
            blue + red == count, f"split.{name} : blue + red != count", AbIntegrityError
        )
        parts[name] = part
    _expect(parts["train"]["start"] == 0, "Le train doit commencer à l'indice 0")
    _expect(
        parts["validation"]["start"] == parts["train"]["end"],
        "Train et validation doivent être contigus",
    )
    _expect(
        parts["validation"]["end"] == row_count, "La validation doit finir à row_count"
    )

    sidecar = manifest["sidecar"]
    _require_keys(sidecar, {"row_count", "unique_ids", "sha256"}, "sidecar")
    _expect(
        _is_int(sidecar["row_count"]) and sidecar["row_count"] == row_count,
        "sidecar.row_count divergent ou non entier",
    )
    _expect(
        _is_int(sidecar["unique_ids"]) and sidecar["unique_ids"] == row_count,
        "sidecar.unique_ids divergent ou non entier",
    )
    _expect(_valid_sha256(sidecar["sha256"]), "sidecar.sha256 invalide")

    variants = manifest["variants"]
    _expect(
        isinstance(variants, dict) and set(variants) == set(VARIANTS),
        "Variantes A/B invalides",
    )
    expected_policies = {
        "grace24h": ("pre_match_plus_24h_grace", "development"),
        "strict": ("strict_pre_match", "confirmation"),
    }
    for variant, (policy, usage) in expected_policies.items():
        meta = variants[variant]
        _require_keys(
            meta,
            {
                "jsonl",
                "jsonl_sha256",
                "sidecar",
                "parquet",
                "parquet_sha256",
                "parquet_rows",
                "parquet_columns",
                "snapshot_policy",
                "usage",
                "accepted_leakage",
            },
            f"variants.{variant}",
        )
        for key in ("jsonl", "sidecar", "parquet"):
            filename = meta[key]
            _expect(
                isinstance(filename, str)
                and filename
                and not Path(filename).is_absolute()
                and Path(filename).name == filename,
                f"variants.{variant}.{key} doit être un nom de fichier relatif simple",
            )
        _expect(_valid_sha256(meta["jsonl_sha256"]), f"SHA JSONL invalide : {variant}")
        _expect(
            _valid_sha256(meta["parquet_sha256"]), f"SHA parquet invalide : {variant}"
        )
        _expect(
            meta["snapshot_policy"] == policy,
            f"Politique snapshot interdite : {variant}",
        )
        _expect(meta["usage"] == usage, f"Usage invalide pour {variant}")
        _expect(
            isinstance(meta["accepted_leakage"], str)
            and bool(meta["accepted_leakage"]),
            f"accepted_leakage doit être documenté pour {variant}",
        )
        _expect(
            _is_int(meta["parquet_rows"]) and meta["parquet_rows"] >= row_count,
            f"parquet_rows invalide pour {variant}",
        )
        _expect(
            _is_int(meta["parquet_columns"]) and meta["parquet_columns"] > 0,
            f"parquet_columns invalide pour {variant}",
        )

    reference = manifest["coverage_reference"]
    _expect(
        isinstance(reference, dict) and set(reference) == set(VARIANTS),
        "Références A/B invalides",
    )
    for variant in VARIANTS:
        _expect(
            set(reference[variant]) == {"train", "validation"},
            "Splits de référence invalides",
        )
        for split_name in ("train", "validation"):
            counts = reference[variant][split_name]
            _expect(
                set(counts) == set(SUBGROUP_NAMES),
                "Sous-groupes de référence invalides",
            )
            part_count = parts[split_name]["count"]
            for subgroup, count in counts.items():
                _expect(
                    _is_int(count) and 0 <= count <= part_count,
                    f"Compte de référence invalide : {variant}/{split_name}/{subgroup}",
                )


def load_ab_manifest(path: Path | None = None) -> dict[str, Any]:
    """Charge et valide un manifeste A/B JSON.

    Args:
        path: Chemin du manifeste ; défaut : manifeste A/B versionné du projet.

    Returns:
        Manifeste validé.

    Raises:
        AbLoaderError: Si le JSON ou son contrat est invalide.
    """
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise AbLoaderError(f"Manifeste illisible {manifest_path} : {exc}") from exc
    validate_ab_manifest(manifest)
    return manifest


def _variant_meta(manifest: Mapping[str, Any], variant: str) -> dict[str, Any]:
    _expect(variant in VARIANTS, f"Variante inconnue {variant!r} ; attendu {VARIANTS}")
    return manifest["variants"][variant]


def _split_bounds(
    manifest: Mapping[str, Any],
    split: str,
    max_rows: int | None = None,
) -> tuple[int, int]:
    _expect(split in SPLITS, f"Split inconnu {split!r} ; attendu {SPLITS}")
    if split == "all":
        start, end = 0, manifest["row_count"]
    else:
        start, end = manifest["split"][split]["start"], manifest["split"][split]["end"]
    if max_rows is not None:
        _expect(
            isinstance(max_rows, int)
            and not isinstance(max_rows, bool)
            and max_rows > 0,
            "max_rows doit être un entier strictement positif (smoke test uniquement)",
        )
        end = min(end, start + max_rows)
    return start, end


def _data_path(data_dir: Path | None, filename: str) -> Path:
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    relative = Path(filename)
    _expect(
        not relative.is_absolute() and relative.name == filename,
        f"Chemin de données non canonical : {filename}",
    )
    return root / relative


def _load_sidecar(
    manifest: Mapping[str, Any],
    variant: str,
    data_dir: Path | None,
    verify_sha256: bool,
) -> list[str]:
    meta = _variant_meta(manifest, variant)
    path = _data_path(data_dir, meta["sidecar"])
    if verify_sha256:
        _verify_file_sha256(path, manifest["sidecar"]["sha256"], f"sidecar {variant}")
    ids = path.read_text(encoding="utf-8").splitlines()
    expected = manifest["row_count"]
    _expect(
        len(ids) == expected,
        f"Sidecar {variant} : {len(ids)} lignes au lieu de {expected}",
    )
    _expect(all(ids), f"Sidecar {variant} : match_id vide")
    _expect(len(set(ids)) == expected, f"Sidecar {variant} : match_id dupliqués")
    return ids


def load_ab_sidecar(
    variant: str,
    *,
    manifest_path: Path | None = None,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
) -> list[str]:
    """Charge le sidecar complet d'une variante et vérifie compte/unicité/SHA.

    Args:
        variant: ``grace24h`` ou ``strict``.
        manifest_path: Manifeste à utiliser.
        data_dir: Dossier contenant les artefacts.
        verify_sha256: Recalcule le SHA-256 du sidecar si True.

    Returns:
        Les ``row_count`` IDs dans l'ordre temporel du JSONL.
    """
    manifest = load_ab_manifest(manifest_path)
    return _load_sidecar(manifest, variant, data_dir, verify_sha256)


def _parse_example(
    line: str,
    row_index: int,
    manifest: Mapping[str, Any],
) -> tuple[str, str, int, dict[str, float], dict[str, float]]:
    try:
        example = json.loads(line, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AbIntegrityError(f"JSON invalide à la ligne {row_index} : {exc}") from exc
    _expect(
        isinstance(example, dict),
        f"Ligne {row_index} : exemple non objet",
        AbIntegrityError,
    )
    _expect(
        set(example) == TOP_LEVEL_KEYS,
        f"Ligne {row_index} : clés top-level {sorted(example)} inattendues",
        AbIntegrityError,
    )
    prompt = example["input"]
    _expect(
        isinstance(prompt, str) and bool(prompt),
        f"Ligne {row_index} : prompt vide ou non textuel",
        AbIntegrityError,
    )
    _expect(
        not NAN_PROMPT_RE.search(prompt),
        f"Ligne {row_index} : prompt contaminé par 'nan'",
        AbIntegrityError,
    )
    _expect(
        not UNKNOWN_PROMPT_RE.search(prompt),
        f"Ligne {row_index} : prompt contient 'Inconnu'",
        AbIntegrityError,
    )
    _expect(
        not LABEL_LEAK_PROMPT_RE.search(prompt),
        f"Ligne {row_index} : label explicite détecté dans le prompt",
        AbIntegrityError,
    )

    numeric = example["numeric_features"]
    _expect(
        isinstance(numeric, dict),
        f"Ligne {row_index} : numeric_features non objet",
        AbIntegrityError,
    )
    expected_names = manifest["features"]["numeric"]
    _expect(
        len(numeric) == len(expected_names) and set(numeric) == set(expected_names),
        f"Ligne {row_index} : schéma des {len(expected_names)} features divergent",
        AbIntegrityError,
    )
    cleaned: dict[str, float] = {}
    boolean_names = set(manifest["features"]["boolean_features"])
    for name in expected_names:
        value = numeric[name]
        if name in boolean_names:
            _expect(
                isinstance(value, bool),
                f"Ligne {row_index} : feature booléenne attendue pour {name}",
                AbIntegrityError,
            )
            cleaned[name] = float(int(value))
        else:
            _expect(
                isinstance(value, (int, float)) and not isinstance(value, bool),
                f"Ligne {row_index} : feature non numérique {name}",
                AbIntegrityError,
            )
            cleaned[name] = float(value)
        _expect(
            math.isfinite(cleaned[name]),
            f"Ligne {row_index} : feature non finie {name}",
            AbIntegrityError,
        )

    winner = example["winner"]
    _expect(
        winner in ("blue", "red"),
        f"Ligne {row_index} : winner invalide",
        AbIntegrityError,
    )
    output = example["output"]
    _expect(
        isinstance(output, dict) and set(output) == {"blue_win", "red_win"},
        f"Ligne {row_index} : output invalide",
        AbIntegrityError,
    )
    cleaned_output: dict[str, float] = {}
    for key in ("blue_win", "red_win"):
        value = output[key]
        _expect(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"Ligne {row_index} : output.{key} non numérique",
            AbIntegrityError,
        )
        cleaned_output[key] = float(value)
    expected_output = (
        {"blue_win": 1.0, "red_win": 0.0}
        if winner == "blue"
        else {
            "blue_win": 0.0,
            "red_win": 1.0,
        }
    )
    _expect(
        cleaned_output == expected_output,
        f"Ligne {row_index} : incohérence winner/output",
        AbIntegrityError,
    )
    y = 1 if winner == "blue" else 0
    return prompt, winner, y, cleaned_output, cleaned


def iter_ab_examples(
    variant: str,
    split: str = "all",
    *,
    manifest_path: Path | None = None,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
    max_rows: int | None = None,
) -> Iterator[AbExample]:
    """Streame les exemples d'un split sans charger les prompts en mémoire.

    Args:
        variant: ``grace24h`` ou ``strict``.
        split: ``all``, ``train`` ou ``validation`` ; jamais aléatoire.
        manifest_path: Manifeste versionné à utiliser.
        data_dir: Dossier des artefacts.
        verify_sha256: Vérifie les SHA JSONL et sidecar avant streaming si True.
        max_rows: Limite explicite pour un smoke test ; désactive les contrôles
            de comptes de référence dans les loaders appelants.

    Yields:
        Exemples avec indice global, ``match_id``, prompt, label et features.

    Raises:
        AbIntegrityError: En cas de hash, schéma, label, prompt ou mapping invalide.
    """
    manifest = load_ab_manifest(manifest_path)
    start, end = _split_bounds(manifest, split, max_rows)
    ids = _load_sidecar(manifest, variant, data_dir, verify_sha256)
    meta = _variant_meta(manifest, variant)
    jsonl_path = _data_path(data_dir, meta["jsonl"])
    if verify_sha256:
        _verify_file_sha256(jsonl_path, meta["jsonl_sha256"], f"JSONL {variant}")

    yielded = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if row_index >= end:
                _expect(
                    end != manifest["row_count"] or max_rows is not None,
                    f"Le JSONL contient une ligne {row_index} au-delà de row_count",
                    AbIntegrityError,
                )
                break
            _expect(bool(line.strip()), f"Ligne {row_index} vide", AbIntegrityError)
            if row_index < start:
                continue
            prompt, winner, y, output, numeric = _parse_example(
                line, row_index, manifest
            )
            yielded += 1
            yield AbExample(
                row_index=row_index,
                match_id=ids[row_index],
                prompt=prompt,
                winner=winner,
                y=y,
                output=output,
                numeric_features=numeric,
            )
    _expect(
        yielded == end - start,
        f"JSONL {variant}/{split} tronqué : {yielded} lignes lues au lieu de {end - start}",
        AbIntegrityError,
    )


def _read_parquet_selected(
    manifest: Mapping[str, Any],
    variant: str,
    ids: Sequence[str],
    columns: Sequence[str],
    data_dir: Path | None,
    verify_sha256: bool,
) -> Any:
    """Lit des colonnes parquet et les replace dans l'ordre exact du sidecar."""
    import pyarrow.parquet as pq

    meta = _variant_meta(manifest, variant)
    path = _data_path(data_dir, meta["parquet"])
    if verify_sha256:
        _verify_file_sha256(path, meta["parquet_sha256"], f"parquet {variant}")
    parquet_file = pq.ParquetFile(path)
    _expect(
        parquet_file.metadata.num_rows == meta["parquet_rows"],
        f"Parquet {variant} : nombre de lignes divergent",
        AbIntegrityError,
    )
    _expect(
        len(parquet_file.schema_arrow.names) == meta["parquet_columns"],
        f"Parquet {variant} : nombre de colonnes divergent",
        AbIntegrityError,
    )
    required = list(dict.fromkeys(["match_id", *columns]))
    missing_columns = sorted(set(required) - set(parquet_file.schema_arrow.names))
    _expect(
        not missing_columns, f"Parquet {variant} : colonnes absentes {missing_columns}"
    )
    frame = parquet_file.read(columns=required).to_pandas()
    selected = frame.loc[frame["match_id"].isin(set(ids))]
    duplicate_count = int(selected["match_id"].duplicated().sum())
    missing_count = len(set(ids) - set(selected["match_id"]))
    _expect(
        len(selected) == len(ids) and duplicate_count == 0 and missing_count == 0,
        (
            f"Mapping parquet {variant} invalide : sélection {len(selected)}/{len(ids)}, "
            f"doublons {duplicate_count}, IDs manquants {missing_count}"
        ),
        AbIntegrityError,
    )
    return (
        selected.set_index("match_id", drop=False).loc[list(ids)].reset_index(drop=True)
    )


def _frame_timestamps(frame: Any, context: str) -> np.ndarray:
    raw = frame["game_creation_timestamp"].to_numpy()
    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise AbIntegrityError(f"{context} : timestamps non numériques") from exc
    _expect(
        np.all(np.isfinite(numeric)),
        f"{context} : timestamps non finis",
        AbIntegrityError,
    )
    _expect(np.all(numeric == np.floor(numeric)), f"{context} : timestamps non entiers")
    timestamps = numeric.astype(np.int64)
    _expect(
        len(timestamps) < 2 or bool(np.all(timestamps[1:] >= timestamps[:-1])),
        f"{context} : timestamps non monotones dans l'ordre sidecar",
        AbIntegrityError,
    )
    return timestamps


def _frame_labels(frame: Any, context: str) -> np.ndarray:
    raw = frame["blue_win"].to_numpy()
    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise AbIntegrityError(f"{context} : labels non numériques") from exc
    _expect(
        np.all(np.isfinite(numeric)) and np.all((numeric == 0) | (numeric == 1)),
        f"{context} : blue_win doit être binaire",
        AbIntegrityError,
    )
    return numeric.astype(np.int8)


def _expected_label_counts(manifest: Mapping[str, Any], split: str) -> tuple[int, int]:
    if split == "all":
        train = manifest["split"]["train"]
        validation = manifest["split"]["validation"]
        return train["blue"] + validation["blue"], train["red"] + validation["red"]
    part = manifest["split"][split]
    return part["blue"], part["red"]


def _check_label_reference(
    manifest: Mapping[str, Any], split: str, y: np.ndarray
) -> None:
    expected_blue, expected_red = _expected_label_counts(manifest, split)
    actual_blue = int(y.sum())
    actual_red = int(len(y) - actual_blue)
    _expect(
        (actual_blue, actual_red) == (expected_blue, expected_red),
        (
            f"Labels {split} divergents : attendu blue/red="
            f"{(expected_blue, expected_red)}, obtenu {(actual_blue, actual_red)}"
        ),
        AbIntegrityError,
    )


def load_ab_mapping(
    variant: str,
    split: str = "all",
    *,
    manifest_path: Path | None = None,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
    max_rows: int | None = None,
) -> AbMappingSplit:
    """Joint sidecar et parquet, puis découpe le split demandé.

    La monotonie est contrôlée sur l'univers complet avant le découpage, y compris
    à la frontière train/validation. Les six colonnes de couverture/rang sont
    retournées pour permettre une comparaison ligne à ligne avec le JSONL.

    Args:
        variant: ``grace24h`` ou ``strict``.
        split: ``all``, ``train`` ou ``validation``.
        manifest_path: Manifeste versionné.
        data_dir: Dossier des artefacts.
        verify_sha256: Vérifie les SHA sidecar et parquet si True.
        max_rows: Limite de smoke test ; les comptes de labels ne sont alors pas comparés.

    Returns:
        Mapping dans l'ordre exact du sidecar, avec indices globaux, timestamps,
        labels et couverture/rang. ``reference_verified`` reste distinct du smoke.
    """
    manifest = load_ab_manifest(manifest_path)
    start, end = _split_bounds(manifest, split, max_rows)
    ids = _load_sidecar(manifest, variant, data_dir, verify_sha256)
    selected_ids = ids[start:end]
    columns = list(
        dict.fromkeys([*manifest["required_mapping_columns"], *COVERAGE_COLUMNS])
    )
    # Lire l'univers sidecar complet avant de découper : la monotonie globale,
    # y compris la frontière train/validation, est ainsi vérifiée pour tout split.
    frame = _read_parquet_selected(
        manifest,
        variant,
        ids,
        columns,
        data_dir,
        verify_sha256,
    )
    all_timestamps = _frame_timestamps(frame, f"{variant}/all")
    all_y = _frame_labels(frame, f"{variant}/all")
    all_coverage = {
        name: frame[name].to_numpy(dtype=np.float64) for name in COVERAGE_COLUMNS
    }
    timestamps = all_timestamps[start:end].copy()
    y = all_y[start:end].copy()
    coverage = {name: values[start:end].copy() for name, values in all_coverage.items()}
    reference_verified = max_rows is None
    if reference_verified:
        _check_label_reference(manifest, split, y)
    return AbMappingSplit(
        variant=variant,
        split=split,
        row_index=np.arange(start, end, dtype=np.int64),
        match_ids=np.asarray(selected_ids, dtype=str),
        timestamps=timestamps,
        y=y,
        coverage=coverage,
        sha256_verified=bool(verify_sha256),
        reference_verified=reference_verified,
    )


def build_coverage_subgroups(
    coverage: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Construit les masques obligatoires d'évaluation par couverture.

    Args:
        coverage: Tableaux bruts pour les six clés ``COVERAGE_COLUMNS``.

    Returns:
        Masques booléens ``any_real_rank`` (rangs finis et max > 0),
        ``both_coverage_positive``, ``both_coverage_ge_0_8``,
        ``both_coverage_eq_1`` et ``coverage_missing`` (au moins une des six
        colonnes couverture/rang non finie). Un NaN de rang n'est jamais converti
        silencieusement en absence de rang réel.
    """
    _expect(set(coverage) == set(COVERAGE_COLUMNS), "Clés de couverture incomplètes")
    arrays = {
        name: np.asarray(coverage[name], dtype=np.float64) for name in COVERAGE_COLUMNS
    }
    shapes = {array.shape for array in arrays.values()}
    _expect(
        len(shapes) == 1 and len(next(iter(shapes))) == 1, "Couverture non vectorielle"
    )
    blue_cov = arrays["blue_pre_match_coverage"]
    red_cov = arrays["red_pre_match_coverage"]
    diff_cov = arrays["diff_pre_match_coverage"]
    blue_rank = arrays["blue_rank_score_mean"]
    red_rank = arrays["red_rank_score_mean"]
    diff_rank = arrays["diff_rank_score_mean"]
    coverage_finite = (
        np.isfinite(blue_cov) & np.isfinite(red_cov) & np.isfinite(diff_cov)
    )
    rank_finite = (
        np.isfinite(blue_rank) & np.isfinite(red_rank) & np.isfinite(diff_rank)
    )
    safe_blue_rank = np.where(np.isfinite(blue_rank), blue_rank, 0.0)
    safe_red_rank = np.where(np.isfinite(red_rank), red_rank, 0.0)
    return {
        "any_real_rank": rank_finite & (np.maximum(safe_blue_rank, safe_red_rank) > 0),
        "both_coverage_positive": (blue_cov > 0) & (red_cov > 0),
        "both_coverage_ge_0_8": (blue_cov >= 0.8) & (red_cov >= 0.8),
        "both_coverage_eq_1": (blue_cov == 1.0) & (red_cov == 1.0),
        "coverage_missing": ~(coverage_finite & rank_finite),
    }


def _coverage_counts(subgroups: Mapping[str, np.ndarray]) -> dict[str, int]:
    return {name: int(np.count_nonzero(subgroups[name])) for name in SUBGROUP_NAMES}


def _expected_coverage_counts(
    manifest: Mapping[str, Any],
    variant: str,
    split: str,
) -> dict[str, int]:
    if split != "all":
        return dict(manifest["coverage_reference"][variant][split])
    train = manifest["coverage_reference"][variant]["train"]
    validation = manifest["coverage_reference"][variant]["validation"]
    return {name: train[name] + validation[name] for name in SUBGROUP_NAMES}


def _check_coverage_reference(
    manifest: Mapping[str, Any],
    variant: str,
    split: str,
    subgroups: Mapping[str, np.ndarray],
) -> dict[str, int]:
    actual = _coverage_counts(subgroups)
    expected = _expected_coverage_counts(manifest, variant, split)
    _expect(
        actual == expected,
        f"Couverture {variant}/{split} divergente : attendu {expected}, obtenu {actual}",
        AbIntegrityError,
    )
    return actual


def validate_ab_parquet_reference(
    variant: str,
    *,
    manifest_path: Path | None = None,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Revalide labels, timestamps et couvertures de référence depuis le parquet.

    Cette validation ne parse pas le JSONL. Elle lit uniquement les colonnes de
    mapping/couverture et replace les lignes dans l'ordre du sidecar.

    Args:
        variant: ``grace24h`` ou ``strict``.
        manifest_path: Manifeste versionné.
        data_dir: Dossier des artefacts.
        verify_sha256: Vérifie les SHA sidecar et parquet si True.

    Returns:
        Rapport de comptes par split, après comparaison exacte au manifeste.
    """
    manifest = load_ab_manifest(manifest_path)
    ids = _load_sidecar(manifest, variant, data_dir, verify_sha256)
    columns = list(
        dict.fromkeys([*manifest["required_mapping_columns"], *COVERAGE_COLUMNS])
    )
    frame = _read_parquet_selected(
        manifest, variant, ids, columns, data_dir, verify_sha256
    )
    _frame_timestamps(frame, f"{variant}/all")
    y = _frame_labels(frame, f"{variant}/all")
    report: dict[str, Any] = {
        "variant": variant,
        "ok": True,
        "rows": len(ids),
        "sha256_verified": bool(verify_sha256),
        "timestamps_monotonic": True,
        "splits": {},
    }
    for split in ("train", "validation"):
        start, end = _split_bounds(manifest, split)
        part = frame.iloc[start:end]
        split_y = y[start:end]
        _check_label_reference(manifest, split, split_y)
        coverage = {
            name: part[name].to_numpy(dtype=np.float64) for name in COVERAGE_COLUMNS
        }
        subgroups = build_coverage_subgroups(coverage)
        counts = _check_coverage_reference(manifest, variant, split, subgroups)
        report["splits"][split] = {
            "n": end - start,
            "blue": int(split_y.sum()),
            "red": int(len(split_y) - int(split_y.sum())),
            "coverage": counts,
        }
    return report


def _verify_full_numeric_alignment(
    manifest: Mapping[str, Any],
    variant: str,
    selected_ids: Sequence[str],
    actual_digests: np.ndarray,
    global_start: int,
    data_dir: Path | None,
    verify_sha256: bool,
) -> None:
    """Compare les empreintes des 290 valeurs JSONL/parquet en streaming borné.

    Chaque ligne est hashée en float64 dans l'ordre canonique des features. Le
    parquet est lu par batches de 4096 lignes et les empreintes sont replacées
    par ``match_id`` dans l'ordre du sidecar : les valeurs comparées sont donc
    indépendantes des IDs, et deux lignes JSONL permutées à label identique sont
    détectées. Mémoire bornée : 32 octets par ligne des deux côtés + un batch.
    """
    import pyarrow.parquet as pq

    feature_names = list(manifest["features"]["numeric"])
    _expect(
        actual_digests.shape == (len(selected_ids), 32),
        f"Alignement numérique complet {variant} : forme de digests invalide",
        AbIntegrityError,
    )
    meta = _variant_meta(manifest, variant)
    path = _data_path(data_dir, meta["parquet"])
    if verify_sha256:
        _verify_file_sha256(path, meta["parquet_sha256"], f"parquet {variant}")
    parquet_file = pq.ParquetFile(path)
    _expect(
        parquet_file.metadata.num_rows == meta["parquet_rows"],
        f"Parquet {variant} : nombre de lignes divergent",
        AbIntegrityError,
    )
    _expect(
        len(parquet_file.schema_arrow.names) == meta["parquet_columns"],
        f"Parquet {variant} : nombre de colonnes divergent",
        AbIntegrityError,
    )
    required = ["match_id", *feature_names]
    missing_columns = sorted(set(required) - set(parquet_file.schema_arrow.names))
    _expect(
        not missing_columns, f"Parquet {variant} : colonnes absentes {missing_columns}"
    )

    positions = {match_id: index for index, match_id in enumerate(selected_ids)}
    expected_digests = np.empty_like(actual_digests)
    seen = np.zeros(len(selected_ids), dtype=bool)
    for batch in parquet_file.iter_batches(batch_size=4096, columns=required):
        frame = batch.to_pandas()
        batch_positions = frame["match_id"].map(positions)
        selected_mask = batch_positions.notna().to_numpy()
        if not bool(np.any(selected_mask)):
            continue
        selected = frame.loc[selected_mask]
        selected_positions = batch_positions.loc[selected_mask].to_numpy(dtype=np.int64)
        values = selected[feature_names].to_numpy(dtype=np.float64)
        _expect(
            bool(np.all(np.isfinite(values))),
            f"Alignement numérique complet {variant} : valeur parquet non finie",
            AbIntegrityError,
        )
        values[values == 0.0] = 0.0  # normalise -0.0 avant le hash
        values = np.ascontiguousarray(values, dtype=np.float64)
        for row, position in enumerate(selected_positions):
            _expect(
                not bool(seen[position]),
                f"Alignement numérique complet {variant} : match_id dupliqué "
                f"{selected_ids[position]}",
                AbIntegrityError,
            )
            digest = hashlib.sha256(values[row].tobytes()).digest()
            expected_digests[position] = np.frombuffer(digest, dtype=np.uint8)
            seen[position] = True

    _expect(
        bool(np.all(seen)),
        f"Alignement numérique complet {variant} : "
        f"{int(np.count_nonzero(~seen))} match_ids parquet manquants",
        AbIntegrityError,
    )
    chunk_size = 4096
    for chunk_start in range(0, len(actual_digests), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(actual_digests))
        different = (
            actual_digests[chunk_start:chunk_end]
            != expected_digests[chunk_start:chunk_end]
        )
        if bool(np.all(~different)):
            continue
        row = int(np.argwhere(different)[0][0])
        position = chunk_start + row
        raise AbIntegrityError(
            f"Alignement numérique complet {variant} divergent à "
            f"row_index={global_start + position}, "
            f"match_id={selected_ids[position]} : digest JSONL="
            f"{actual_digests[position].tobytes().hex()[:16]}, digest parquet="
            f"{expected_digests[position].tobytes().hex()[:16]}"
        )


def load_ab_numeric_split(
    variant: str,
    split: str = "all",
    *,
    feature_set: str = "main",
    dtype: Any = np.float32,
    manifest_path: Path | None = None,
    data_dir: Path | None = None,
    verify_sha256: bool = True,
    max_rows: int | None = None,
    include_mapping: bool = True,
) -> AbNumericSplit:
    """Charge une matrice numérique avec labels, mapping et sous-groupes.

    Args:
        variant: ``grace24h`` ou ``strict``.
        split: ``all``, ``train`` ou ``validation``.
        feature_set: ``main`` (défaut, identifiants/couverture exclus) ou ``all``
            (diagnostic uniquement, 290 colonnes sur le manifeste réel).
        dtype: ``numpy.float32`` ou ``numpy.float64`` pour ``X``.
        manifest_path: Manifeste versionné.
        data_dir: Dossier des artefacts.
        verify_sha256: Vérifie les artefacts avant lecture si True.
        max_rows: Smoke test uniquement ; désactive les références de comptes et
            limite l'alignement aux labels + couverture/rang.
        include_mapping: Si True, vérifie le mapping temporel global, les labels et
            la couverture/rang ligne à ligne. Sur un split complet (``max_rows=None``),
            compare aussi les 290 valeurs numériques JSONL/parquet de chaque ligne.
            Les drapeaux ``coverage_mapping_verified``,
            ``full_numeric_alignment_verified`` et ``alignment_scope`` distinguent
            ces niveaux de preuve.

    Returns:
        Matrice ``X``, label ``y`` (1=blue), indices globaux, IDs, timestamps,
        couvertures brutes, masques et qualité détaillée des contrôles. L'alignement
        complet streame le parquet par batches de 4096 lignes et ne conserve que
        32 octets de digest par ligne ; ``X`` reste évidemment matérialisé en RAM.

    Raises:
        AbIntegrityError: Si une intégrité, un alignement ou un compte référence échoue.
    """
    manifest = load_ab_manifest(manifest_path)
    meta = _variant_meta(manifest, variant)
    _expect(feature_set in ("main", "all"), "feature_set doit être 'main' ou 'all'")
    feature_names = list(
        manifest["features"][feature_set if feature_set == "main" else "numeric"]
    )
    numpy_dtype = np.dtype(dtype)
    _expect(
        numpy_dtype in (np.dtype(np.float32), np.dtype(np.float64)),
        "dtype doit être numpy.float32 ou numpy.float64",
    )
    start, end = _split_bounds(manifest, split, max_rows)
    n_rows = end - start
    numeric_names = list(manifest["features"]["numeric"])
    numeric_positions = {name: index for index, name in enumerate(numeric_names)}
    feature_indices = [numeric_positions[name] for name in feature_names]
    full_alignment_required = include_mapping and max_rows is None
    alignment_digests = (
        np.empty((n_rows, 32), dtype=np.uint8) if full_alignment_required else None
    )
    X = np.empty((n_rows, len(feature_names)), dtype=numpy_dtype)
    coverage = {name: np.empty(n_rows, dtype=np.float64) for name in COVERAGE_COLUMNS}
    match_ids: list[str] = []
    labels: list[int] = []

    examples = iter_ab_examples(
        variant,
        split,
        manifest_path=manifest_path,
        data_dir=data_dir,
        verify_sha256=verify_sha256,
        max_rows=max_rows,
    )
    for index, example in enumerate(examples):
        _expect(
            index < n_rows, "Trop d'exemples pour le split demandé", AbIntegrityError
        )
        _expect(
            example.row_index == start + index,
            "row_index non contigu",
            AbIntegrityError,
        )
        row_values = np.asarray(
            [example.numeric_features[name] for name in numeric_names],
            dtype=np.float64,
        )
        row_values[row_values == 0.0] = 0.0  # normalise -0.0 avant le hash
        selected_values = row_values[feature_indices]
        if numpy_dtype == np.dtype(np.float32):
            _expect(
                bool(np.all(np.abs(selected_values) <= np.finfo(np.float32).max)),
                f"Valeur hors plage float32 à row_index={example.row_index}",
                AbIntegrityError,
            )
        X[index] = selected_values.astype(numpy_dtype, copy=False)
        if alignment_digests is not None:
            digest = hashlib.sha256(np.ascontiguousarray(row_values).tobytes()).digest()
            alignment_digests[index] = np.frombuffer(digest, dtype=np.uint8)
        for name in COVERAGE_COLUMNS:
            coverage[name][index] = example.numeric_features[name]
        match_ids.append(example.match_id)
        labels.append(example.y)
    _expect(len(labels) == n_rows, "Matrice numérique tronquée", AbIntegrityError)

    y = np.asarray(labels, dtype=np.int8)
    row_index = np.arange(start, end, dtype=np.int64)
    match_id_array = np.asarray(match_ids, dtype=str)
    _expect(
        bool(np.all(np.isfinite(X))),
        "Matrice X contenant une valeur non finie après conversion",
        AbIntegrityError,
    )
    full_alignment_verified = False
    if alignment_digests is not None:
        _verify_full_numeric_alignment(
            manifest,
            variant,
            match_ids,
            alignment_digests,
            start,
            data_dir,
            verify_sha256,
        )
        full_alignment_verified = True
    timestamps: np.ndarray | None = None
    mapping_verified = False
    coverage_mapping_verified = False
    if include_mapping:
        mapping = load_ab_mapping(
            variant,
            split,
            manifest_path=manifest_path,
            data_dir=data_dir,
            verify_sha256=verify_sha256,
            max_rows=max_rows,
        )
        _expect(
            np.array_equal(row_index, mapping.row_index),
            "row_index JSONL/parquet divergent",
        )
        _expect(
            np.array_equal(match_id_array, mapping.match_ids),
            "match_id JSONL/parquet divergents",
            AbIntegrityError,
        )
        _expect(
            np.array_equal(y, mapping.y),
            "Labels JSONL winner et parquet blue_win divergents",
            AbIntegrityError,
        )
        for name in COVERAGE_COLUMNS:
            _expect(
                np.array_equal(coverage[name], mapping.coverage[name]),
                f"Couverture/rang {name} JSONL et parquet divergents ligne à ligne",
                AbIntegrityError,
            )
        timestamps = mapping.timestamps
        mapping_verified = True
        coverage_mapping_verified = True

    subgroups = build_coverage_subgroups(coverage)
    reference_verified = max_rows is None
    reference_counts: dict[str, int] | None = None
    if reference_verified:
        _check_label_reference(manifest, split, y)
        reference_counts = _check_coverage_reference(
            manifest, variant, split, subgroups
        )

    return AbNumericSplit(
        variant=variant,
        split=split,
        snapshot_policy=meta["snapshot_policy"],
        usage=meta["usage"],
        feature_set=feature_set,
        X=X,
        y=y,
        row_index=row_index,
        match_ids=match_id_array,
        timestamps=timestamps,
        feature_names=feature_names,
        coverage=coverage,
        subgroups=subgroups,
        quality={
            "n_rows": n_rows,
            "n_features": len(feature_names),
            "sha256_verified": bool(verify_sha256),
            "mapping_verified": mapping_verified,
            "coverage_mapping_verified": coverage_mapping_verified,
            "full_numeric_alignment_verified": full_alignment_verified,
            "alignment_scope": (
                "all_290_features"
                if full_alignment_verified
                else (
                    "coverage_rank_labels_only_smoke"
                    if coverage_mapping_verified
                    else "none"
                )
            ),
            "reference_counts_verified": reference_verified,
            "reference_counts": reference_counts,
            "max_rows": max_rows,
            "smoke_test": max_rows is not None,
        },
    )


__all__ = [
    "COVERAGE_COLUMNS",
    "DEFAULT_MANIFEST_PATH",
    "SUBGROUP_NAMES",
    "VARIANTS",
    "AbExample",
    "AbIntegrityError",
    "AbLoaderError",
    "AbMappingSplit",
    "AbNumericSplit",
    "build_coverage_subgroups",
    "feature_list_sha256",
    "iter_ab_examples",
    "load_ab_manifest",
    "load_ab_mapping",
    "load_ab_numeric_split",
    "load_ab_sidecar",
    "sha256_file",
    "validate_ab_manifest",
    "validate_ab_parquet_reference",
]
