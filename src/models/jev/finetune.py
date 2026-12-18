"""Fine-tuning JEV : QLoRA sur un LLM de base avec la loss JEV.

Pipeline :
1. Charge le modèle de base QUANTIFIÉ en 4-bit (QLoRA) → tient dans ~6 Go VRAM
   pour un 3B, ~10 Go pour un 7B.
2. Ajoute des adaptateurs LoRA (seuls eux s'entraînent, ~1-5% des poids).
3. Entraîne avec la loss JEV : listwise sur les options + pénalité KL
   optionnelle vers le modèle de base.
4. Évalue périodiquement sur un split de validation temporel.
5. Sauvegarde les adaptateurs + un rapport.

Astuce VRAM pour la pénalité KL : plutôt que de charger DEUX modèles
(base + fine-tuné), on utilise le MÊME modèle quantifié en désactivant
temporairement les adaptateurs LoRA (disable_adapter_layers) pour obtenir
les logits de référence. Économise plusieurs Go de VRAM.

Usage (PC fixe, GPU NVIDIA) :
    python -m src.models.jev.finetune \
        --model Qwen/Qwen2.5-3B-Instruct \
        --data data/processed/jev_dataset.jsonl \
        --epochs 3 --batch-size 4 --kl-weight 0.1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

try:
    from .dataset import JevDataset, jev_collate_fn, DEFAULT_VERBALIZERS, find_verbalizer_tokens
    from .jev_loss import JevLossComputer, decision_probs
    from ...evaluation.metrics import evaluate_predictions
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.models.jev.dataset import JevDataset, jev_collate_fn, DEFAULT_VERBALIZERS, find_verbalizer_tokens
    from src.models.jev.jev_loss import JevLossComputer, decision_probs
    from src.evaluation.metrics import evaluate_predictions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def load_model_qlora(model_name: str, lora_config: dict, device: str = "cuda"):
    """Charge le modèle de base en 4-bit + adaptateurs LoRA."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    logger.info(f"Chargement de {model_name} en 4-bit (QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Padding à GAUCHE pour que logits[:, -1] soit le dernier vrai token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=device,
        trust_remote_code=False,
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("lora_alpha", 32),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        target_modules=lora_config.get(
            "target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, tokenizer


@torch.no_grad()
def validate(model, tokenizer, dataset, option_token_ids, device, batch_size=8, max_batches=20):
    """Évalue le modèle sur le dataset de validation. Retourne (log_loss, accuracy)."""
    from .evaluate import predict_decision_probs

    prompts = [dataset.examples[i]["input"] for i in range(len(dataset))]
    labels = np.array([
        1 if dataset.examples[i].get("winner", "blue") == "blue" else 0
        for i in range(len(dataset))
    ])
    if max_batches and len(prompts) > max_batches * batch_size:
        prompts = prompts[:max_batches * batch_size]
        labels = labels[:max_batches * batch_size]

    probs = predict_decision_probs(
        model, tokenizer, prompts, option_token_ids,
        batch_size=batch_size, device=device,
    )
    y_proba = np.clip(probs[:, 0], 1e-7, 1 - 1e-7)
    report = evaluate_predictions(labels, y_proba, model_name="validation")
    return report.log_loss, report.accuracy


def finetune(
    model_name: str,
    data_path: Path,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation: int = 4,
    learning_rate: float = 2e-4,
    kl_weight: float = 0.1,
    temperature: float = 1.0,
    max_length: int = 1024,
    val_ratio: float = 0.15,
    lora_config: dict | None = None,
    device: str = "cuda",
    max_steps: int | None = None,
) -> dict:
    """Boucle de fine-tuning JEV complète."""
    lora_config = lora_config or {}
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_qlora(model_name, lora_config, device)

    # Dataset + split temporel (le JSONL est déjà ordonné par match croissant)
    full_dataset = JevDataset(data_path, tokenizer, max_length=max_length)
    n = len(full_dataset)
    n_val = max(1, int(n * val_ratio))
    train_dataset = Subset(full_dataset, range(0, n - n_val))
    val_dataset = Subset(full_dataset, range(n - n_val, n))
    logger.info(f"Dataset : {n} exemples → {len(train_dataset)} train / {len(val_dataset)} val")

    option_token_ids = full_dataset.option_token_ids
    loss_computer = JevLossComputer(
        option_token_ids=option_token_ids,
        kl_weight=kl_weight,
        temperature=temperature,
    )

    collate = lambda batch: jev_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = math.ceil(len(train_loader) / gradient_accumulation) * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    logger.info(
        f"Entraînement : {epochs} epochs, batch={batch_size}x{gradient_accumulation}, "
        f"lr={learning_rate}, kl_weight={kl_weight}, steps≈{total_steps}"
    )

    history = []
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)

            # Logits de référence (modèle de base) pour la KL : on désactive
            # temporairement les adaptateurs LoRA sur le MÊME modèle quantifié.
            reference_log_probs = None
            if kl_weight > 0:
                with torch.no_grad():
                    with model.disable_adapter_layers():
                        ref_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        from .jev_loss import option_log_probs
                        reference_log_probs = option_log_probs(
                            ref_outputs.logits[:, -1, :], option_token_ids
                        )

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            next_token_logits = outputs.logits[:, -1, :]

            from .jev_loss import jev_loss
            loss, metrics = jev_loss(
                next_token_logits,
                option_token_ids,
                targets,
                reference_log_probs=reference_log_probs,
                kl_weight=kl_weight,
                temperature=temperature,
            )
            (loss / gradient_accumulation).backward()
            epoch_loss += loss.item()

            if (step + 1) % gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    logger.info(
                        f"epoch {epoch} step {global_step} | "
                        f"loss={metrics['total']:.4f} (listwise={metrics['listwise']:.4f}"
                        + (f", kl={metrics.get('kl', 0):.4f}" if kl_weight > 0 else "")
                        + f") lr={scheduler.get_last_lr()[0]:.2e}"
                    )

                if max_steps and global_step >= max_steps:
                    break

        avg_loss = epoch_loss / max(1, len(train_loader))
        val_loss, val_acc = validate(
            model, tokenizer, val_dataset, option_token_ids, device
        )
        logger.info(
            f"Epoch {epoch} terminée : train_loss={avg_loss:.4f} | "
            f"val_logloss={val_loss:.4f} val_acc={val_acc:.3f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_log_loss": val_loss,
            "val_accuracy": val_acc,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(output_dir / "best_adapter")
            tokenizer.save_pretrained(output_dir / "best_adapter")
            logger.info(f"  → Meilleur modèle sauvegardé (val_logloss={val_loss:.4f})")

        if max_steps and global_step >= max_steps:
            break

    # Sauvegarde finale + rapport
    model.save_pretrained(output_dir / "final_adapter")
    tokenizer.save_pretrained(output_dir / "final_adapter")

    report = {
        "model_name": model_name,
        "data": str(data_path),
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "learning_rate": learning_rate,
        "kl_weight": kl_weight,
        "temperature": temperature,
        "lora_config": lora_config,
        "history": history,
        "best_val_log_loss": best_val_loss,
    }
    with open(output_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Terminé. Adaptateurs et rapport dans {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning JEV (QLoRA)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "jev_dataset.jsonl"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "models" / "jev-finetuned"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--kl-weight", type=float, default=0.1, help="0 pour désactiver la pénalité KL")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=None, help="Limiter les steps (test rapide)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    finetune(
        model_name=args.model,
        data_path=Path(args.data),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        kl_weight=args.kl_weight,
        temperature=args.temperature,
        max_length=args.max_length,
        val_ratio=args.val_ratio,
        lora_config={"r": args.lora_r, "lora_alpha": args.lora_alpha},
        device=args.device,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
