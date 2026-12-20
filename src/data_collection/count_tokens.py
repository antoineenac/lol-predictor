"""Comptage réel des tokens du corpus texte avec le tokenizer Qwen2.5.

Remplace l'approximation « bytes / 4 » utilisée jusqu'ici (qui surestimait
ou sous-estimait selon les fichiers). Utilise le tokenizer du modèle cible
pour une mesure fidèle de ce que le DAPT verra réellement.

Usage:
    python -m src.data_collection.count_tokens
    python -m src.data_collection.count_tokens --approx  # fallback bytes/4 sans réseau
    python -m src.data_collection.count_tokens --json stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data_collection.corpus import DOC_DELIM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEXT_DIR = PROJECT_ROOT / "data" / "text"
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def count_file_tokens(path: Path, tokenizer) -> int:
    """Compte les tokens d'un fichier texte avec le tokenizer fourni."""
    total = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line == DOC_DELIM:
                continue
            total += len(tokenizer.encode(line, add_special_tokens=False))
    return total


def count_corpus(
    text_dir: Path = TEXT_DIR,
    model_name: str = DEFAULT_MODEL,
    approx: bool = False,
) -> dict:
    """Compte les tokens de chaque fichier .txt du corpus.

    Args:
        text_dir: Dossier contenant les fichiers .txt.
        model_name: Modèle HF dont on utilise le tokenizer.
        approx: Si True, utilise l'approximation bytes/4 (sans réseau).

    Returns:
        Dict avec les stats par fichier et le total.
    """
    text_dir = Path(text_dir)
    files = sorted(text_dir.glob("*.txt"))
    if not files:
        raise ValueError(f"Aucun fichier .txt dans {text_dir}")

    tokenizer = None
    if not approx:
        try:
            from transformers import AutoTokenizer

            logger.info(f"Chargement du tokenizer {model_name}...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            logger.warning(f"Tokenizer indisponible ({e}) → bascule en approximation bytes/4")
            approx = True

    stats = {}
    total_tokens = 0
    total_bytes = 0
    for f in files:
        size = f.stat().st_size
        total_bytes += size
        if approx:
            tokens = size // 4
        else:
            tokens = count_file_tokens(f, tokenizer)
        stats[f.name] = {"bytes": size, "tokens": tokens}
        total_tokens += tokens
        logger.info(f"  {f.name}: {size / 1e6:.2f} MB → {tokens:,} tokens")

    result = {
        "model_tokenizer": None if approx else model_name,
        "approx": approx,
        "files": stats,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
    }
    logger.info(f"TOTAL: {total_bytes / 1e6:.1f} MB → {total_tokens:,} tokens")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Comptage tokens du corpus LoL")
    parser.add_argument("--text-dir", type=str, default=str(TEXT_DIR))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--approx", action="store_true", help="Approximation bytes/4 (sans réseau)")
    parser.add_argument("--json", type=str, default=None, help="Exporter les stats en JSON")
    args = parser.parse_args()

    result = count_corpus(Path(args.text_dir), model_name=args.model, approx=args.approx)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"Stats exportées dans {args.json}")

    total = result["total_tokens"]
    logger.info(f"Progression vers la cible 100M : {total / 100_000_000 * 100:.1f}%")


if __name__ == "__main__":
    main()
