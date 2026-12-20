"""DAPT — Domain-Adaptive Pretraining sur texte League of Legends.

Continued pretraining (causal LM) du modèle de base sur du texte LoL :
- Guides champions, lore, conseils (Data Dragon)
- Matchs esports avec picks/bans (dataset HF)
- Descriptions d'items

Objectif : le modèle assimile le vocabulaire et les concepts du domaine LoL
avant le fine-tuning JEV sur les matchs.

Usage:
    python -m src.models.jev.dapt --epochs 1 --batch-size 2 --max-steps 500
    python -m src.models.jev.dapt --resume  # reprendre
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from array import array
from pathlib import Path

# Disable HF kernels hub (triton unavailable on Windows)
os.environ.setdefault("HF_HUB_DISABLE_KERNELS", "1")

import torch
from torch.utils.data import DataLoader, Dataset

from src.data_collection.corpus import split_corpus_docs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TEXT_DIR = PROJECT_ROOT / "data" / "text"


# ---------------------------------------------------------------------------
# Dataset de texte LoL
# ---------------------------------------------------------------------------

class LoLTextDataset(Dataset):
    """Dataset de textes LoL pour continued pretraining (causal LM) avec packing.

    Les documents (séparés par des lignes vides dans les fichiers .txt) sont
    tokenisés, concaténés avec le token EOS entre chaque, puis découpés en
    chunks de ``max_length`` tokens. Aucun contenu n'est tronqué ni perdu —
    contrairement à l'ancienne version qui tronquait chaque ligne à
    ``max_length`` (une page wiki entière tenait sur une ligne → l'essentiel
    du contenu n'était jamais vu).

    Les ids sont stockés dans un ``array('i')`` compact (~4 octets/token) pour
    pouvoir packer 100M+ tokens sans exploser la RAM.
    """

    def __init__(self, text_files: list[Path], tokenizer, max_length: int = 512, min_doc_chars: int = 50):
        self.tokenizer = tokenizer
        self.max_length = max_length
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        ids = array("i")
        num_docs = 0
        for filepath in text_files:
            if not filepath.exists():
                logger.warning(f"Fichier absent: {filepath}")
                continue
            logger.info(f"Chargement de {filepath.name}...")
            content = filepath.read_text(encoding="utf-8", errors="ignore")
            # Documents séparés par le délimiteur <<<DOC>>> (format actuel)
            # ou par lignes vides (format legacy) — voir corpus.split_corpus_docs
            docs = split_corpus_docs(content)
            for doc in docs:
                if len(doc) < min_doc_chars:
                    continue
                encoded = tokenizer.encode(doc, add_special_tokens=False)
                if not encoded:
                    continue
                ids.extend(encoded)
                ids.append(eos_id)
                num_docs += 1
                if num_docs % 10000 == 0:
                    logger.info(f"  {num_docs:,} docs tokenisés ({len(ids):,} tokens)...")

        self.num_docs = num_docs
        self.total_tokens = len(ids)
        self._ids = ids
        # On garde le dernier chunk partiel (meilleur que de jeter des tokens)
        self.num_chunks = math.ceil(self.total_tokens / max_length) if self.total_tokens else 0
        logger.info(
            f"Total: {num_docs:,} documents, {self.total_tokens:,} tokens "
            f"→ {self.num_chunks:,} chunks de {max_length}"
        )

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.max_length
        chunk = self._ids[start : start + self.max_length]
        input_ids = torch.tensor(list(chunk), dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones(len(chunk), dtype=torch.long),
            "labels": input_ids.clone(),  # Causal LM: labels = input_ids
        }


def collate_fn(batch: list[dict], pad_token_id: int = 0) -> dict:
    """Collate avec padding à droite (standard pour causal LM)."""
    max_len = max(item["input_ids"].shape[0] for item in batch)

    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        ids = item["input_ids"]
        mask = item["attention_mask"]
        lbl = item["labels"]
        pad_len = max_len - ids.shape[0]
        if pad_len > 0:
            ids = torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
            # -100 = ignored in cross-entropy loss
            lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.long)])
        input_ids.append(ids)
        attention_mask.append(mask)
        labels.append(lbl)

    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


# ---------------------------------------------------------------------------
# DAPT training loop
# ---------------------------------------------------------------------------

def load_model_for_dapt(model_name: str, lora_config: dict, device: str = "cuda"):
    """Charge le modèle de base en float16 + LoRA pour le DAPT."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    logger.info(f"Chargement de {model_name} en float16 + LoRA (DAPT)...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=None,
        trust_remote_code=False,
    )
    model = model.to(device)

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


def save_dapt_checkpoint(output_dir: Path, model, tokenizer, optimizer, scheduler,
                          epoch: int, global_step: int, history: list) -> None:
    """Sauvegarde un checkpoint DAPT."""
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "adapter")
    tokenizer.save_pretrained(ckpt_dir / "adapter")
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "history": history,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
    }
    torch.save(state, ckpt_dir / "training_state.pt")
    logger.info(f"Checkpoint DAPT sauvegardé: epoch={epoch}, step={global_step}")


def dapt(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    text_dir: Path = TEXT_DIR,
    output_dir: Path = PROJECT_ROOT / "models" / "dapt-lol",
    epochs: int = 1,
    batch_size: int = 2,
    gradient_accumulation: int = 4,
    learning_rate: float = 1e-4,
    max_length: int = 512,
    max_steps: int | None = None,
    device: str = "cuda",
    resume: bool = False,
    checkpoint_every: int = 500,
    lora_config: dict | None = None,
) -> dict:
    """Boucle de DAPT : continued pretraining sur texte LoL."""
    lora_config = lora_config or {}
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_for_dapt(model_name, lora_config, device)

    # Collect text files
    text_files = sorted(text_dir.glob("*.txt"))
    if not text_files:
        raise ValueError(f"Aucun fichier texte dans {text_dir}")
    logger.info(f"Fichiers texte: {[f.name for f in text_files]}")

    dataset = LoLTextDataset(text_files, tokenizer, max_length=max_length)
    collate = lambda b: collate_fn(b, pad_token_id=tokenizer.pad_token_id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = math.ceil(len(loader) / gradient_accumulation) * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    start_epoch = 0
    global_step = 0
    history = []

    if resume:
        ckpt_path = output_dir / "checkpoint" / "training_state.pt"
        if ckpt_path.exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, output_dir / "checkpoint" / "adapter", is_trainable=True)
            model = model.to(device)
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(state["optimizer_state"])
            scheduler.load_state_dict(state["scheduler_state"])
            start_epoch = state["epoch"]
            global_step = state["global_step"]
            history = state["history"]
            for _ in range(global_step):
                scheduler.step()
            logger.info(f"Reprise DAPT: epoch={start_epoch}, step={global_step}")

    logger.info(
        f"DAPT: {epochs} epochs, batch={batch_size}x{gradient_accumulation}, "
        f"lr={learning_rate}, steps≈{total_steps}, docs={dataset.num_docs:,}, "
        f"chunks={len(dataset):,}"
    )

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            (loss / gradient_accumulation).backward()
            epoch_loss += loss.item()
            num_batches += 1

            if (step + 1) % gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    logger.info(
                        f"epoch {epoch} step {global_step} | "
                        f"loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                    )

                if checkpoint_every > 0 and global_step % checkpoint_every == 0:
                    save_dapt_checkpoint(output_dir, model, tokenizer, optimizer,
                                         scheduler, epoch, global_step, history)

                if max_steps and global_step >= max_steps:
                    break

        avg_loss = epoch_loss / max(1, num_batches)
        logger.info(f"Epoch {epoch} terminée : train_loss={avg_loss:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_loss})

        save_dapt_checkpoint(output_dir, model, tokenizer, optimizer,
                             scheduler, epoch + 1, global_step, history)

        if max_steps and global_step >= max_steps:
            break

    # Final save
    model.save_pretrained(output_dir / "final_adapter")
    tokenizer.save_pretrained(output_dir / "final_adapter")

    import json
    report = {
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "num_documents": dataset.num_docs,
        "total_tokens": dataset.total_tokens,
        "num_chunks": len(dataset),
        "history": history,
        "lora_config": lora_config,
    }
    with open(output_dir / "dapt_report.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"DAPT terminé. Adaptateurs dans {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DAPT sur texte LoL")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--text-dir", type=str, default=str(TEXT_DIR))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "models" / "dapt-lol"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    dapt(
        model_name=args.model,
        text_dir=Path(args.text_dir),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_steps=args.max_steps,
        device=args.device,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        lora_config={"r": args.lora_r, "lora_alpha": args.lora_alpha},
    )


if __name__ == "__main__":
    main()
