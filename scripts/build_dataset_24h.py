"""Construit le dataset JEV « mode 24 h » : uniquement les matchs collectés
depuis le passage en collecte recent-only ET frais à la collecte.

Définition opérationnelle de « données mode 24 h » (décision utilisateur 29/12) :
- **ère mode 24 h** : fichier JSON collecté (mtime) à partir du
  ``--mode-since`` (défaut 2026-12-27, date du passage en recent-only) ;
- **frais à la collecte** : âge = mtime − gameCreation ≤ ``--age-max-hours``
  (défaut 26 h = filtre API 24 h + marge de traitement). Ce critère exclut
  proprement les matchs « backfill » collectés pendant l'ère (relaunchs sans
  le flag --max-match-age-hours, ex. fenêtre du 28/12 18-19 h avec des matchs
  vieux de 302 jours) — vérifié empiriquement : p50 ≈ 11 h, max ≈ 24,9 h sur
  25 h d'observation continue.

Population **accumulative** : chaque rebuild re-scanne les nouveaux fichiers
(cache incrémental) et régénère le sidecar — le dataset « se complète au fur
et à mesure » au fil de la collecte.

Variantes (paire A/B appariée, méthodologie figée du projet) :
- défaut : **grâce 24 h** (pre_match + snapshot fetché jusqu'à 24 h après la
  FIN du match ; fuite LP ±20-30 acceptée) — suffixe ``_24h`` ;
- ``--strict-snapshots`` : **strict pré-début** (zéro fuite LP) — suffixe
  ``_24h_strict``. Pour garantir l'appariement, passer
  ``--sidecar-path <sidecar de la variante grâce>`` : le sidecar n'est pas
  régénéré et l'export est restreint à EXACTEMENT la même population.
  Workflow de rebuild apparié : build grâce (régénère le sidecar à jour),
  puis build strict avec ``--sidecar-path`` pointant sur ce sidecar.

Étapes (dans un seul job tracké) :
1. Pipeline de features sur ``data/raw`` live (suffixe de la variante) — sauté
   si ``--skip-pipeline`` (réexport depuis le parquet existant).
2. Sidecar = population filtrée du parquet (mêmes filtres que
   ``build_jev_dataset`` : soloQ 420, rôles complets 5/5, contextes complets
   10/10) ∩ candidats mode-24h, triée temporellement — sauf si
   ``--sidecar-path`` est fourni (réutilisation pour appariement).
3. Export via ``build_jev_dataset(skip_pipeline=True, restrict_to_match_ids=…)``
   — l'alignement JSONL/sidecar est garanti par construction par le builder
   (même boucle d'export), et le restrict fail-fast vérifie les comptes.

Usage :
    python scripts/build_dataset_24h.py --launched-by "agent:performance"
    python scripts/build_dataset_24h.py --strict-snapshots \
        --sidecar-path data/processed/jev_dataset_24h_20261229.restrict.match_ids.txt
    python scripts/build_dataset_24h.py --skip-pipeline   # réexport seul
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.build_jev_dataset import (
    MIN_CONTEXTS_PER_MATCH,
    SOLOQ_QUEUE_ID,
    build_jev_dataset,
    filter_complete_roles,
)
from src.feature_engineering.context_io import load_player_contexts
from src.feature_engineering.pipeline import DATA_PROCESSED, DATA_RAW, run_pipeline
from src.utils.job_registry import track_job

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

RE_GAMECREATION = re.compile(r'"gameCreation":\s*(\d+)')
PREFIX_BYTES = 8192  # gameCreation est en tête de « info » dans le JSON Riot
GRACE_HOURS_DEFAULT = 24.0


def _parse_mode_since(value: str) -> float:
    """Convertit « AAAA-MM-JJ » (heure locale) en timestamp epoch."""
    return datetime.strptime(value, "%Y-%m-%d").timestamp()


def resolve_outputs(
    args: argparse.Namespace, today: str
) -> tuple[str, str, float | None]:
    """Résout (suffixe parquet, nom de sortie, grâce heures) selon la variante.

    Défauts : grâce 24 h → suffixe ``_24h``, sortie ``jev_dataset_24h_<date>.jsonl`` ;
    strict → suffixe ``_24h_strict``, sortie ``jev_dataset_24h_strict_<date>.jsonl``,
    grâce ``None`` (pré-début strict). Les options explicites priment.
    """
    strict = bool(getattr(args, "strict_snapshots", False))
    suffix = args.suffix or ("_24h_strict" if strict else "_24h")
    if args.output_name:
        output_name = args.output_name
    else:
        stem = "jev_dataset_24h_strict" if strict else "jev_dataset_24h"
        output_name = f"{stem}_{today}.jsonl"
    grace_hours = None if strict else GRACE_HOURS_DEFAULT
    return suffix, output_name, grace_hours


def _read_game_creation_ms(path: Path) -> int | None:
    """Lit gameCreation (ms) dans le JSON Riot — préfixe d'abord, plein fichier en repli."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(PREFIX_BYTES)
        m = RE_GAMECREATION.search(head)
        if m is None:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                m = RE_GAMECREATION.search(f.read())
        return int(m.group(1)) if m else None
    except OSError:
        return None


def scan_candidates(
    matches_dir: Path,
    mode_since_ts: float,
    age_max_h: float,
    cache_path: Path,
) -> dict[str, int]:
    """Scanne les matchs de l'ère mode-24h et retourne {match_id: gameCreation_ms}.

    Critères : mtime ≥ mode_since ET âge à la collecte (mtime − gameCreation)
    ≤ age_max_h. Cache incrémental : seuls les fichiers absents du cache ou
    au mtime modifié sont re-parsés (les JSON de match ne sont jamais réécrits).
    """
    cache: dict[str, tuple[int, float]] = {}  # match_id -> (gameCreation_ms, mtime)
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                cache[parts[0]] = (int(parts[1]), float(parts[2]))

    candidates: dict[str, int] = {}
    scanned = 0
    with os.scandir(matches_dir) as it:
        for entry in it:
            if not entry.name.endswith(".json"):
                continue
            match_id = entry.name[: -len(".json")]
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            if mtime < mode_since_ts:
                continue
            cached = cache.get(match_id)
            if cached is not None and cached[1] == mtime:
                gc_ms, _ = cached
            else:
                gc_ms = _read_game_creation_ms(Path(entry.path))
                if gc_ms is None:
                    continue
                scanned += 1
                cache[match_id] = (gc_ms, mtime)
            age_h = (mtime - gc_ms / 1000.0) / 3600.0
            if 0 <= age_h <= age_max_h:
                candidates[match_id] = gc_ms

    # Réécrit le cache (fusionné) pour les prochains rebuilds incrémentaux.
    cache_path.write_text(
        "".join(f"{mid}\t{gc}\t{mt}\n" for mid, (gc, mt) in sorted(cache.items())),
        encoding="utf-8",
    )
    print(
        f"candidats mode-24h : {len(candidates):,} (fichiers parsés : {scanned:,})",
        flush=True,
    )
    return candidates


def select_sidecar_rows(
    dataset: pd.DataFrame, candidate_ids: set[str], complete_context_ids: set[str]
) -> pd.DataFrame:
    """Filtres qualité du builder + intersection candidats + tri temporel."""
    out = dataset[dataset["queue_id"] == SOLOQ_QUEUE_ID]
    out = filter_complete_roles(out)
    out = out[out["match_id"].isin(complete_context_ids)]
    ids = set(out["match_id"]) & candidate_ids
    return out[out["match_id"].isin(ids)].sort_values("game_creation_timestamp")


def build_sidecar(
    parquet_path: Path,
    candidates: dict[str, int],
    raw_dir: Path,
    out_path: Path,
) -> int:
    """Construit le sidecar temporel depuis le parquet filtré ∩ candidats."""
    dataset = pd.read_parquet(parquet_path)
    contexts = load_player_contexts(raw_dir / "players")
    counts = contexts["match_id"].value_counts()
    complete_context_ids = set(counts[counts >= MIN_CONTEXTS_PER_MATCH].index)
    side = select_sidecar_rows(dataset, set(candidates), complete_context_ids)
    out_path.write_text("\n".join(side["match_id"].tolist()) + "\n", encoding="utf-8")
    return len(side)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Réexport depuis le parquet de la variante",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Nom du JSONL de sortie (défaut selon variante)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
        help="Suffixe des parquets (défaut : _24h ou _24h_strict)",
    )
    parser.add_argument(
        "--age-max-hours",
        type=float,
        default=26.0,
        help="Âge max à la collecte (défaut 26 h)",
    )
    parser.add_argument(
        "--mode-since",
        type=str,
        default="2026-12-27",
        help="Début de l'ère mode 24h (AAAA-MM-JJ)",
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW)
    parser.add_argument(
        "--strict-snapshots",
        action="store_true",
        help="Variante strict pré-début (zéro fuite LP) : suffixe _24h_strict, grâce None",
    )
    parser.add_argument(
        "--sidecar-path",
        type=Path,
        default=None,
        help="Réutilise ce sidecar comme restriction (appariement A/B) au lieu de le régénérer",
    )
    parser.add_argument("--launched-by", type=str, default="agent:performance")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mode_since_ts = _parse_mode_since(args.mode_since)
    today = datetime.now().strftime("%Y%m%d")
    suffix, output_name, grace_hours = resolve_outputs(args, today)
    strict = grace_hours is None
    parquet_path = DATA_PROCESSED / f"match_features_full{suffix}.parquet"
    cache_path = DATA_PROCESSED / "jev_24h_scan_cache.tsv"
    variant_label = (
        "strict pré-début (zéro fuite LP)"
        if strict
        else "grâce 24 h (LP ±20-30 acceptée)"
    )

    try:
        with track_job(
            script="feature_engineering.build_dataset_24h",
            objective=(
                f"Dataset JEV mode 24h [{variant_label}] : pipeline suffixe {suffix} + "
                f"sidecar (ère {args.mode_since}, âge≤{args.age_max_hours}h) + export restreint"
                + (" (sidecar apparié réutilisé)" if args.sidecar_path else "")
            ),
            launched_by=args.launched_by,
        ) as job:
            # 1. Pipeline de features sur le raw live (long).
            if not args.skip_pipeline:
                job.set_progress(
                    0.05, f"Pipeline de features sur data/raw (suffixe {suffix})…"
                )
                run_pipeline(
                    raw_dir=args.raw_dir,
                    output_dir=DATA_PROCESSED,
                    snapshot_policy="pre_match",
                    snapshot_grace_hours=grace_hours,
                    output_suffix=suffix,
                    progress_callback=lambda p, m: job.set_progress(0.05 + p * 0.6, m),
                )
            else:
                job.set_progress(
                    0.65, "Pipeline sauté — réexport depuis le parquet existant"
                )

            # 2./3. Sidecar : réutilisé (appariement) ou régénéré (scan + filtres).
            if args.sidecar_path is not None:
                sidecar_path = args.sidecar_path
                if not sidecar_path.exists():
                    raise FileNotFoundError(
                        f"sidecar apparié introuvable : {sidecar_path}"
                    )
                with open(sidecar_path, encoding="utf-8") as f:
                    n_sidecar = sum(1 for _ in f)
                job.set_progress(
                    0.80, f"Sidecar apparié réutilisé : {sidecar_path.name}"
                )
                print(
                    f"sidecar apparié réutilisé : {n_sidecar:,} match_ids → {sidecar_path.name}",
                    flush=True,
                )
            else:
                job.set_progress(0.70, "Scan des candidats mode 24h…")
                candidates = scan_candidates(
                    args.raw_dir / "matches",
                    mode_since_ts,
                    args.age_max_hours,
                    cache_path,
                )
                job.set_progress(
                    0.80, "Construction du sidecar (filtres qualité ∩ candidats)…"
                )
                generated = (
                    DATA_PROCESSED / f"{Path(output_name).stem}.restrict.match_ids.txt"
                )
                n_sidecar = build_sidecar(
                    parquet_path, candidates, args.raw_dir, generated
                )
                sidecar_path = generated
                print(
                    f"sidecar : {n_sidecar:,} match_ids → {sidecar_path.name}",
                    flush=True,
                )
            if n_sidecar == 0:
                raise ValueError("sidecar vide — build avorté")

            # 4. Export restreint via le builder (alignement garanti par construction).
            job.set_progress(0.90, f"Export de {n_sidecar:,} exemples…")
            out = build_jev_dataset(
                skip_pipeline=True,
                output_name=output_name,
                job=job,
                snapshot_grace_hours=grace_hours,
                parquet_suffix=suffix,
                restrict_to_match_ids=str(sidecar_path),
                raw_dir=args.raw_dir,
            )
            job.set_progress(1.0, f"Dataset 24h construit : {out.name}")
            print(f"DATASET_24H_OK: {out}", flush=True)
    except Exception as exc:  # noqa: BLE001 — frontière CLI : exit 1 + message
        # Sortie HORS du with : le CM a déjà marqué le job failed sur l'exception.
        print(f"ECHEC BUILD 24H: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
