"""Lance la chaîne collecte + enrichissement en déclarant le job au registre.

Conformément à AGENTS.md (section « Registre de jobs — OBLIGATOIRE »), tout
script long doit apparaître dans la page « Scripts » du dashboard. Ce lanceur
enveloppe les deux étapes dans ``track_job`` (heartbeat automatique 10 s) :

1. ``src.data_collection.collect_fast`` — collecte de matchs (reprend sur
   checkpoint, données dans ``data/raw/matches/``)
2. ``src.data_collection.enrich_players`` — enrichissement joueurs (store
   SQLite incrémental) + génération des contextes en parquet

Usage:
    python scripts/launch_collection_chain.py
    python scripts/launch_collection_chain.py --max-matches 50000 --skip-enrich
    python scripts/launch_collection_chain.py --skip-collect  # enrich seul
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.job_registry import track_job  # noqa: E402

VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def run_stage(cmd: list[str], job, progress: float, message: str) -> None:
    """Exécute une étape en héritant de stdout/stderr, met à jour le job."""
    job.set_progress(progress, message)
    ret = subprocess.run(cmd, cwd=str(PROJECT_ROOT)).returncode
    if ret != 0:
        raise RuntimeError(f"Étape échouée (code {ret}) : {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-matches", type=int, default=100000, help="Objectif de matchs")
    parser.add_argument("--seed-riot-ids", type=str, default="Quoicoubol#EUW")
    parser.add_argument(
        "--seed-file", type=str, default="", help="Fichier de seeds PUUIDs pour la collecte"
    )
    parser.add_argument("--queues", type=str, default="400,420,430,440")
    parser.add_argument("--skip-collect", action="store_true", help="Saute la collecte")
    parser.add_argument("--skip-enrich", action="store_true", help="Saute l'enrichissement")
    parser.add_argument("--launched-by", type=str, default="agent:performance")
    parser.add_argument(
        "--enrich-queues",
        type=str,
        default="",
        help="Files ciblées pour l'enrichissement (ex: 420)",
    )
    parser.add_argument(
        "--min-rank", type=str, default="", help="Tier min des 2 équipes pour générer (ex: MASTER)"
    )
    parser.add_argument(
        "--ranks-only", action="store_true", help="Enrichissement : rangs seuls (diagnostic)"
    )
    args = parser.parse_args()

    with track_job(
        script="data_collection.collect_fast+enrich_players",
        objective=(
            f"Collecte de matchs (objectif {args.max_matches}, files {args.queues}) "
            "puis enrichissement du contexte joueur"
        ),
        launched_by=args.launched_by,
    ) as job:
        if not args.skip_collect:
            collect_cmd = [str(VENV_PYTHON), "-u", "-m", "src.data_collection.collect_fast"]
            if args.seed_file:
                collect_cmd += ["--seed-file", args.seed_file]
            if args.seed_riot_ids:
                collect_cmd += ["--seed-riot-ids", args.seed_riot_ids]
            collect_cmd += [
                "--queues",
                args.queues,
                "--max-matches",
                str(args.max_matches),
                "--matches-per-summoner",
                "100",
                "--batch-size",
                "10",
                "--max-concurrent",
                "15",
            ]
            run_stage(collect_cmd, job, 0.05, "Étape 1/2 : collecte de matchs en cours")

        if not args.skip_enrich:
            enrich_cmd = [
                str(VENV_PYTHON),
                "-u",
                "-m",
                "src.data_collection.enrich_players",
                "--batch-size",
                "30",
                "--max-concurrent",
                "10",
                "--output-format",
                "parquet",
            ]
            if args.enrich_queues:
                enrich_cmd += ["--queues", args.enrich_queues]
            if args.min_rank:
                enrich_cmd += ["--min-rank", args.min_rank]
            if args.ranks_only:
                enrich_cmd += ["--ranks-only"]
            run_stage(
                enrich_cmd,
                job,
                0.6,
                "Étape 2/2 : enrichissement joueurs en cours",
            )

        job.set_progress(1.0, "Chaîne collecte + enrichissement terminée")


if __name__ == "__main__":
    main()
