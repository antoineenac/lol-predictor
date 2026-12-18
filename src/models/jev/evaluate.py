"""Inférence et évaluation du modèle JEV.

predict_decision_probs() est le point central : pour chaque prompt, elle
calcule la distribution de décision [P(blue), P(red)] en lisant les
log-probabilités des tokens verbaliseurs. Utilisée par :
- zero_shot.py : modèle de base SANS entraînement (training-free)
- evaluate.py : modèle fine-tuné (base + adaptateurs LoRA)
- finetune.py : validation pendant l'entraînement

L'évaluation utilise les métriques partagées (src/evaluation/metrics.py),
les mêmes que la baseline XGBoost → comparaison à armes égales.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:
    from ...evaluation.metrics import evaluate_predictions
    from .dataset import DEFAULT_VERBALIZERS, find_verbalizer_tokens
    from .jev_loss import decision_probs
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.evaluation.metrics import evaluate_predictions
    from src.models.jev.dataset import DEFAULT_VERBALIZERS, find_verbalizer_tokens
    from src.models.jev.jev_loss import decision_probs

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


@torch.no_grad()
def predict_decision_probs(
    model,
    tokenizer,
    prompts: list[str],
    option_token_ids: list[int],
    batch_size: int = 8,
    max_length: int = 1024,
    temperature: float = 1.0,
    device: str = "cuda",
) -> np.ndarray:
    """Calcule les probabilités de décision [P(blue), P(red)] pour des prompts.

    Args:
        model: Modèle (base ou fine-tuné), déjà sur le device.
        tokenizer: Tokenizer associé.
        prompts: Liste de prompts texte.
        option_token_ids: IDs des tokens verbaliseurs [blue, red].
        batch_size: Taille des batchs d'inférence.
        max_length: Longueur max des prompts (troncature).
        temperature: Temperatura de distillation.
        device: Device de calcul.

    Returns:
        Array (n_prompts, 2) des probabilités de décision.
    """
    model.eval()
    all_probs = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]
        encoding = tokenizer(
            batch_prompts,
            max_length=max_length,
            truncation=True,
            padding=True,  # Padding à droite OK ici : on gather la bonne position
            return_tensors="pt",
        ).to(device)

        outputs = model(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
        )
        # Position du dernier VRAI token de chaque séquence (padding à droite)
        seq_lengths = encoding["attention_mask"].sum(dim=1) - 1
        batch_idx = torch.arange(len(batch_prompts), device=device)
        next_token_logits = outputs.logits[batch_idx, seq_lengths, :]

        probs = decision_probs(next_token_logits, option_token_ids, temperature)
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)


def load_jev_examples(jsonl_path: Path, limit: Optional[int] = None) -> tuple[list[str], np.ndarray]:
    """Charge les prompts et labels depuis un JSONL JEV."""
    prompts, labels = [], []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            prompts.append(ex["input"])
            labels.append(1 if ex.get("winner", "blue") == "blue" else 0)
            if limit and len(prompts) >= limit:
                break
    return prompts, np.array(labels)


def evaluate_jev_model(
    model,
    tokenizer,
    jsonl_path: Path,
    model_name: str = "JEV",
    batch_size: int = 8,
    max_length: int = 1024,
    temperature: float = 1.0,
    limit: Optional[int] = None,
    device: str = "cuda",
    verbalizers: dict[str, str] = DEFAULT_VERBALIZERS,
) -> dict:
    """Évalue un modèle JEV sur un dataset JSONL avec les métriques partagées.

    Returns:
        Dict avec le rapport d'évaluation et les probabilités prédites.
    """
    verbalizer_tokens = find_verbalizer_tokens(tokenizer, verbalizers)
    option_token_ids = [verbalizer_tokens["blue"], verbalizer_tokens["red"]]

    prompts, labels = load_jev_examples(jsonl_path, limit=limit)
    logger.info(f"Évaluation de {model_name} sur {len(prompts)} exemples...")

    probs = predict_decision_probs(
        model, tokenizer, prompts, option_token_ids,
        batch_size=batch_size, max_length=max_length,
        temperature=temperature, device=device,
    )
    y_proba = probs[:, 0]  # P(blue win)

    report = evaluate_predictions(labels, y_proba, model_name=model_name)
    print("\n" + report.summary())
    print(f"\nECE : {report.ece:.4f}")  # type: ignore[attr-defined]

    return {
        "report": report,
        "y_proba": y_proba,
        "labels": labels,
        "probs": probs,
    }
