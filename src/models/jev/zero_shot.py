"""Évaluation ZERO-SHOT (training-free) du modèle de base en tant que JEV.

Aucune entraînement : on lit directement les log-probabilités que le LLM
assigne aux tokens verbaliseurs " blue" / " red" et on normalise. C'est la
baseline "gratuite" du paper LLM-as-Jev — elle donne une première mesure
de ce que le modèle sait déjà avant tout fine-tuning.

Usage (sur PC fixe avec GPU) :
    python -m src.models.jev.zero_shot \
        --model Qwen/Qwen2.5-3B-Instruct \
        --data data/processed/jev_dataset.jsonl \
        --limit 200
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

try:
    from .evaluate import evaluate_jev_model
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.models.jev.evaluate import evaluate_jev_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation zero-shot JEV (training-free)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Modèle HuggingFace de base")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "jev_dataset.jsonl"), help="Dataset JSONL JEV")
    parser.add_argument("--limit", type=int, default=None, help="Limiter le nombre d'exemples (test rapide)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperatura de distillation")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    import os
    # Disable HF kernels hub (requires triton, unavailable on Windows)
    os.environ.setdefault("HF_HUB_DISABLE_KERNELS", "1")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Chargement du modèle de base {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Load on CPU first, then move to device (avoids kernels hub / triton on Windows)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
        device_map=None,
    )
    model = model.to(args.device)

    evaluate_jev_model(
        model,
        tokenizer,
        jsonl_path=Path(args.data),
        model_name=f"JEV zero-shot ({args.model})",
        batch_size=args.batch_size,
        max_length=args.max_length,
        temperature=args.temperature,
        limit=args.limit,
        device=args.device,
    )


if __name__ == "__main__":
    main()
