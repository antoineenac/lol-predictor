"""Pipeline mensuel de dumps Arctic Shift jusqu'à la cible de tokens corpus.

Orchestre, mois par mois (plus récents d'abord) :
1. téléchargement BitTorrent du dump du mois (``fetch_dump``) ;
2. filtrage RS (posts) puis RC (commentaires) avec le pré-filtre regex validé
   (``filter_dump``) — dédup cross-source via les index ``.seen`` partagés ;
3. comptage tokens réel du corpus (``count_tokens``) ;
4. suppression du dump du mois (espace disque) une fois les deux filtres
   terminés et validés (checkpoints ``done``) ;
5. arrêt dès que la cible de tokens est atteinte.

Reprise sur incident : un dump partiellement téléchargé reprend automatiquement
(libtorrent re-vérifie les pièces) ; un mois déjà filtré (checkpoints ``done``)
est sauté ; le corpus n'est jamais dupliqué (dédup ``.seen``).

Usage:
    python -m src.data_collection.dump_pipeline --target 100000000 \
        --from-month 2026-10 --max-months 6
    python -m src.data_collection.dump_pipeline --target 100000000 \
        --months 2026-10 2026-09 --keep-dumps
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from src.data_collection.count_tokens import count_corpus
from src.data_collection.fetch_dump import DUMP_DIR, KNOWN_DUMPS, download_dump
from src.data_collection.filter_dump import (
    _checkpoint_path_for,
    _load_checkpoint,
    filter_dump_file,
    find_month_files,
)
from src.utils.job_registry import track_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_TARGET = 100_000_000


def month_sequence(from_month: str, max_months: int) -> list[str]:
    """Génère la séquence de mois en remontant depuis ``from_month``.

    Ne garde que les mois présents dans KNOWN_DUMPS (disponibles au
    téléchargement), du plus récent au plus ancien.
    """
    year, month = int(from_month[:4]), int(from_month[5:7])
    sequence: list[str] = []
    while len(sequence) < max_months:
        key = f"{year:04d}-{month:02d}"
        if key in KNOWN_DUMPS:
            sequence.append(key)
        month -= 1
        if month == 0:
            month = 12
            year -= 1
        if year < 2024:
            break
    return sequence


def month_fully_filtered(month: str, dump_dir: Path = DUMP_DIR) -> bool:
    """True si les deux fichiers .zst du mois ont un checkpoint ``done``."""
    try:
        files = find_month_files(month, dump_dir)
    except FileNotFoundError:
        return False
    if not files:
        return False
    for f in files:
        state = _load_checkpoint(_checkpoint_path_for(f))
        if not state.get("done"):
            return False
    return True


def run_pipeline(
    target: int = DEFAULT_TARGET,
    months: list[str] | None = None,
    from_month: str = "2026-10",
    max_months: int = 6,
    dump_dir: Path = DUMP_DIR,
    keep_dumps: bool = False,
    prefilter: bool = True,
    job=None,
) -> dict:
    """Exécute le pipeline mois par mois jusqu'à la cible de tokens.

    Returns:
        Dict de synthèse : mois traités, tokens finaux, cible atteinte.
    """
    if months is None:
        months = month_sequence(from_month, max_months)
    logger.info(f"Mois planifiés (récents d'abord): {months}")

    # État initial du corpus
    corpus = count_corpus()
    total_tokens = corpus["total_tokens"]
    logger.info(f"Corpus initial: {total_tokens:,} tokens (cible {target:,})")
    if total_tokens >= target:
        logger.info("Cible déjà atteinte — rien à faire")
        return {"months_done": [], "total_tokens": total_tokens, "target_reached": True}

    months_done: list[str] = []
    for i, month in enumerate(months):
        logger.info(f"\n{'#' * 60}\n# MOIS {month} ({i + 1}/{len(months)})\n{'#' * 60}")
        if job is not None:
            job.set_progress(i / len(months), f"mois {month} — préparation")

        # 0) Déjà filtré ? (reprise après incident)
        if month_fully_filtered(month, dump_dir):
            logger.info(f"Mois {month} déjà filtré — saut (comptage seulement)")
        else:
            # 1) Téléchargement
            logger.info(f"=== {month}: téléchargement BitTorrent ===")
            download_dump(month, output_dir=dump_dir, rs_first=True, job=job)

            # 2) Filtrage RS puis RC (pré-filtre validé)
            files = find_month_files(month, dump_dir)
            # RS (posts) d'abord : petit, yield rapide ; RC ensuite : gros volume
            files.sort(key=lambda f: f.stat().st_size)
            for f in files:
                logger.info(f"=== {month}: filtrage {f.name} ===")
                filter_dump_file(f, prefilter=prefilter, job=job)

            # Validation avant suppression
            if not month_fully_filtered(month, dump_dir):
                raise RuntimeError(
                    f"Mois {month}: filtres terminés mais checkpoints non « done » — "
                    "dump conservé pour inspection"
                )

        # 3) Comptage tokens réel
        corpus = count_corpus()
        total_tokens = corpus["total_tokens"]
        pct = total_tokens / target * 100
        logger.info(f"=== Corpus après {month}: {total_tokens:,} tokens ({pct:.1f}% de {target:,}) ===")
        months_done.append(month)
        if job is not None:
            job.set_progress(
                (i + 1) / len(months),
                f"{month} filtré — corpus {total_tokens:,} tokens ({pct:.1f}%)",
            )

        # 4) Ménage disque (dump filtré et validé)
        if not keep_dumps:
            month_dir = dump_dir / month
            if month_dir.exists():
                freed = sum(f.stat().st_size for f in month_dir.rglob("*") if f.is_file())
                shutil.rmtree(month_dir)
                logger.info(f"Dump {month} supprimé ({freed / 1e9:.1f} Go libérés)")

        # 5) Cible atteinte ?
        if total_tokens >= target:
            logger.info(f"\n🎯 CIBLE ATTEINTE: {total_tokens:,} tokens ≥ {target:,}")
            return {"months_done": months_done, "total_tokens": total_tokens, "target_reached": True}

    logger.info(f"\nMois épuisés. Corpus final: {total_tokens:,} tokens "
                f"({total_tokens / target * 100:.1f}% de la cible)")
    return {"months_done": months_done, "total_tokens": total_tokens, "target_reached": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline dumps mensuels jusqu'à la cible tokens")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET, help="Cible de tokens")
    parser.add_argument("--months", type=str, nargs="+", default=None, help="Mois explicites")
    parser.add_argument("--from-month", type=str, default="2026-10", help="Mois de départ (récent)")
    parser.add_argument("--max-months", type=int, default=6, help="Nb max de mois à traiter")
    parser.add_argument("--dump-dir", type=str, default=str(DUMP_DIR), help="Dossier des dumps")
    parser.add_argument("--keep-dumps", action="store_true", help="Ne pas supprimer les dumps filtrés")
    parser.add_argument("--no-prefilter", action="store_true", help="Désactiver le pré-filtre regex")
    args = parser.parse_args()

    months = args.months if args.months else None
    with track_job(
        script="data_collection.dump_pipeline",
        objective=f"Pipeline dumps jusqu'à {args.target:,} tokens "
        f"(départ {args.from_month}, max {args.max_months} mois)",
    ) as job:
        result = run_pipeline(
            target=args.target,
            months=months,
            from_month=args.from_month,
            max_months=args.max_months,
            dump_dir=Path(args.dump_dir),
            keep_dumps=args.keep_dumps,
            prefilter=not args.no_prefilter,
            job=job,
        )
        logger.info(f"Synthèse: {result}")


if __name__ == "__main__":
    main()
