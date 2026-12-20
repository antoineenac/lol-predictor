"""Affichage de progression épuré pour collecte et entraînement.

Wrappe une commande et affiche les infos clés en temps réel :
- Collecte : matchs/min, total, ETA, joueurs en cache
- Entraînement : step/total, loss, epoch, ETA, GPU%

Usage:
    python progress_display.py collect [--max-matches N]
    python progress_display.py train [--resume] [--epochs N] [--max-steps N]
    python progress_display.py enrich
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def clear_screen():
    """Clear the console screen (Windows + Unix)."""
    import os

    os.system("cls" if os.name == "nt" else "clear")


def format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.0f}min"
    else:
        h = seconds / 3600
        return f"{h:.1f}h"


def get_gpu_usage() -> str:
    """Get GPU usage via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(",")
            if len(parts) >= 3:
                util = parts[0].strip()
                used = int(parts[1].strip()) / 1024
                total = int(parts[2].strip()) / 1024
                return f"{util}% | {used:.1f}/{total:.1f} Go"
    except Exception:
        pass
    return "N/A"


def read_checkpoint() -> dict:
    """Read the fast collection checkpoint."""
    ckpt = PROJECT_ROOT / "data" / "raw" / "checkpoint_fast.json"
    if ckpt.exists():
        try:
            with open(ckpt) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def read_enrichment_cache() -> int:
    """Read the number of cached players (SQLite store, fallback legacy JSON)."""
    import sqlite3

    db = PROJECT_ROOT / "data" / "raw" / "enrichment.db"
    if db.exists():
        try:
            conn = sqlite3.connect(str(db), timeout=10)
            n = conn.execute("SELECT COUNT(*) FROM ranks").fetchone()[0]
            conn.close()
            return n
        except Exception:
            pass
    cache = PROJECT_ROOT / "data" / "raw" / "enrichment_cache.json"
    if cache.exists():
        try:
            with open(cache) as f:
                d = json.load(f)
            return len(d.get("ranks", {}))
        except Exception:
            pass
    return 0


def count_files(subdir: str) -> int:
    """Count files in a data subdirectory."""
    d = PROJECT_ROOT / "data" / "raw" / subdir
    if d.exists():
        return len(list(d.glob("*.json")))
    return 0


def run_collect(args):
    """Run data collection with clean progress display.

    Lit le checkpoint directement au lieu de parser stdout (plus fiable
    sur Windows où l'encodage console pose problème).
    """
    cmd = [
        str(VENV_PYTHON),
        "-u",
        "-m",
        "src.data_collection.collect_fast",
        "--seed-riot-ids",
        "Quoicoubol#EUW",
        "--queues",
        "400,420,430,440",
        "--max-matches",
        str(args.max_matches or 100000),
        "--matches-per-summoner",
        "100",
        "--batch-size",
        "10",
        "--max-concurrent",
        "15",
    ]

    print("=" * 60)
    print("  COLLECTE LoL — Progression en temps réel")
    print("=" * 60)
    print()

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    start_time = time.time()
    last_total = 0
    match_history = []  # (timestamp, total) pour calcul de vitesse

    try:
        while proc.poll() is None:
            time.sleep(2)  # Refresh every 2 seconds

            ckpt = read_checkpoint()
            total = ckpt.get("total_matches", 0)
            queue_size = len(ckpt.get("summoner_queue", []))
            cache_size = read_enrichment_cache()

            now = time.time()
            match_history.append((now, total))
            # Keep only last 60 seconds
            match_history = [(t, n) for t, n in match_history if now - t < 60]

            # Calculate rate from history
            if len(match_history) > 1:
                oldest_t, oldest_n = match_history[0]
                time_span = now - oldest_t
                matches_delta = total - oldest_n
                rate_per_min = (matches_delta / time_span * 60) if time_span > 0 else 0
            else:
                rate_per_min = 0

            elapsed = now - start_time

            clear_screen()
            print("=" * 60)
            print("  COLLECTE LoL — Progression")
            print("=" * 60)
            print()
            print(f"  Matchs collectés : {total:,}")
            print(f"  Vitesse          : {rate_per_min:.0f} matchs/min")
            print(f"  Temps écoulé     : {format_duration(elapsed)}")
            print(f"  Summoners en file: {queue_size:,}")
            print(f"  Joueurs en cache : {cache_size:,}")
            print(f"  GPU              : {get_gpu_usage()}")
            print()
            print(f"  Fichiers match   : {count_files('matches'):,}")
            print(f"  Fichiers players : {count_files('players'):,}")
            print()
            print("  ─" * 30)
            print("  Ctrl+C pour arrêter (checkpoint sauvegardé)")

    except KeyboardInterrupt:
        print("\n\nArrêt demandé...")
        proc.terminate()
        proc.wait(timeout=10)
        print("Checkpoint sauvegardé. Relance pour reprendre.")

    final = read_checkpoint()
    print(f"\nCollecte terminée. Total: {final.get('total_matches', 0):,} matchs")


def run_train(args):
    """Run fine-tuning with clean progress display."""
    cmd = [
        str(VENV_PYTHON),
        "-m",
        "src.models.jev.finetune",
        "--model",
        "Qwen/Qwen2.5-3B-Instruct",
        "--data",
        str(PROJECT_ROOT / "data" / "processed" / "jev_dataset.jsonl"),
        "--output-dir",
        str(PROJECT_ROOT / "models" / (args.output or "jev-v2")),
        "--epochs",
        str(args.epochs or 3),
        "--batch-size",
        "1",
        "--gradient-accumulation",
        "4",
        "--max-length",
        "512",
        "--kl-weight",
        "0.1",
        "--learning-rate",
        "2e-4",
    ]
    if args.resume:
        cmd.append("--resume")
    if args.max_steps:
        cmd.extend(["--max-steps", str(args.max_steps)])

    print("=" * 60)
    print("  ENTRAÎNEMENT JEV — Progression en temps réel")
    print("=" * 60)
    print()

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    start_time = time.time()
    step_pattern = re.compile(r"epoch (\d+) step (\d+) \| loss=([\d.]+)")
    epoch_pattern = re.compile(r"Epoch (\d+) terminée.*val_logloss=([\d.]+) val_acc=([\d.]+)")

    # Estimate total steps from dataset size

    dataset_path = PROJECT_ROOT / "data" / "processed" / "jev_dataset.jsonl"
    n_examples = 0
    if dataset_path.exists():
        with open(dataset_path) as f:
            n_examples = sum(1 for _ in f)
    n_train = int(n_examples * 0.85)
    steps_per_epoch = n_train // 4  # batch_size=1, grad_accum=4
    total_steps = args.max_steps or (steps_per_epoch * (args.epochs or 3))

    current_step = 0
    current_epoch = 0
    current_loss = 0.0
    step_times = []
    epoch_results = []

    try:
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break

            if line:
                # Parse step lines
                m = step_pattern.search(line)
                if m:
                    current_epoch = int(m.group(1))
                    current_step = int(m.group(2))
                    current_loss = float(m.group(3))
                    now = time.time()
                    step_times.append(now)
                    step_times = [t for t in step_times if now - t < 120]

                    if len(step_times) > 1:
                        rate = (len(step_times) - 1) / (step_times[-1] - step_times[0])
                        remaining_steps = total_steps - current_step
                        eta_seconds = remaining_steps / rate if rate > 0 else 0
                    else:
                        rate = 0
                        eta_seconds = 0

                    elapsed = now - start_time
                    progress = min(100, current_step / total_steps * 100)
                    bar_len = 40
                    filled = int(bar_len * progress / 100)
                    bar = "█" * filled + "░" * (bar_len - filled)

                    clear_screen()
                    print("=" * 60)
                    print("  ENTRAÎNEMENT JEV — Progression")
                    print("=" * 60)
                    print()
                    print(f"  Epoch {current_epoch} | Step {current_step:,} / ~{total_steps:,}")
                    print(f"  [{bar}] {progress:.0f}%")
                    print()
                    print(f"  Loss     : {current_loss:.4f}")
                    print(f"  Vitesse  : {rate * 60:.0f} steps/min")
                    print(f"  ETA      : {format_duration(eta_seconds)}")
                    print(f"  Écoulé   : {format_duration(elapsed)}")
                    print(f"  GPU      : {get_gpu_usage()}")
                    print()
                    if epoch_results:
                        print("  ─" * 30)
                        print("  Résultats par epoch :")
                        for ep, vll, vacc in epoch_results:
                            print(f"    Epoch {ep}: val_logloss={vll:.4f} val_acc={vacc:.3f}")
                        print()
                    print("  ─" * 30)
                    print("  Ctrl+C pour arrêter (checkpoint auto tous les 500 steps)")

                # Parse epoch completion
                m = epoch_pattern.search(line)
                if m:
                    ep = int(m.group(1))
                    vll = float(m.group(2))
                    vacc = float(m.group(3))
                    epoch_results.append((ep, vll, vacc))

            if proc.poll() is not None:
                break

    except KeyboardInterrupt:
        print("\n\nArrêt demandé...")
        proc.terminate()
        proc.wait(timeout=10)
        print("Checkpoint sauvegardé. Utilise --resume pour reprendre.")

    # Final report
    report_path = PROJECT_ROOT / "models" / (args.output or "jev-v2") / "training_report.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        print("\n" + "=" * 60)
        print("  ENTRAÎNEMENT TERMINÉ")
        print("=" * 60)
        print(f"\n  Best val log loss : {report.get('best_val_log_loss', 'N/A'):.4f}")
        for h in report.get("history", []):
            print(
                f"  Epoch {h['epoch']}: train_loss={h['train_loss']:.4f} "
                f"val_logloss={h['val_log_loss']:.4f} val_acc={h['val_accuracy']:.3f}"
            )


def run_enrich(args):
    """Run enrichment with clean progress display."""
    cmd = [
        str(VENV_PYTHON),
        "-m",
        "src.data_collection.enrich_players",
        "--batch-size",
        "30",
        "--max-concurrent",
        "10",
    ]

    print("=" * 60)
    print("  ENRICHISSEMENT — Progression")
    print("=" * 60)
    print()

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    start_time = time.time()
    cache_pattern = re.compile(r"Cache sauvegardé \((\d+) rangs")

    try:
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break

            if line:
                m = cache_pattern.search(line)
                if m:
                    cache_size = int(m.group(1))
                    elapsed = time.time() - start_time

                    clear_screen()
                    print("=" * 60)
                    print("  ENRICHISSEMENT — Progression")
                    print("=" * 60)
                    print()
                    print(f"  Joueurs en cache : {cache_size:,}")
                    print(f"  Temps écoulé     : {format_duration(elapsed)}")
                    print(f"  Fichiers players : {count_files('players'):,}")
                    print(f"  GPU              : {get_gpu_usage()}")
                    print()
                    print("  Ctrl+C pour arrêter (cache disque persistant)")

            if proc.poll() is not None:
                break

    except KeyboardInterrupt:
        print("\n\nArrêt demandé...")
        proc.terminate()
        proc.wait(timeout=10)

    final_cache = read_enrichment_cache()
    print(f"\nEnrichissement terminé. {final_cache:,} joueurs en cache.")


def main():
    parser = argparse.ArgumentParser(description="Affichage progression épuré")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Collect
    p_collect = subparsers.add_parser("collect", help="Lancer la collecte")
    p_collect.add_argument("--max-matches", type=int, default=None)

    # Train
    p_train = subparsers.add_parser("train", help="Lancer l'entraînement")
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--output", type=str, default="jev-v2")

    # Enrich
    p_enrich = subparsers.add_parser("enrich", help="Lancer l'enrichissement")

    args = parser.parse_args()

    if args.command == "collect":
        run_collect(args)
    elif args.command == "train":
        run_train(args)
    elif args.command == "enrich":
        run_enrich(args)


if __name__ == "__main__":
    main()
