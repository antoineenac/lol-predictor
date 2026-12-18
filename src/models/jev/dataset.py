"""Dataset PyTorch pour le fine-tuning JEV.

Charge les exemples JSONL produits par feature_engineering/encoder.py et
les prépare pour l'entraînement :
- tokenization des prompts
- cibles one-hot [P(blue), P(red)] depuis le champ "output"
- recherche des tokens "verbaliseurs" (ceux qui représentent les options
  "blue"/"red" dans le vocabulaire du tokenizer)

Le point délicat : les verbaliseurs. On veut que le modèle apprenne à
assigner sa probabilité de prochain token aux options. On utilise des
tokens avec espace préalable (" blue", " red") car le modèle les rencontrera
en position de début de réponse.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Verbaliseurs par défaut : les options de décision avec espace 선행.
# L'espace est important : en début de réponse, le token est " blue" et non "blue".
DEFAULT_VERBALIZERS = {"blue": " blue", "red": " red"}


def find_verbalizer_tokens(
    tokenizer,
    verbalizers: dict[str, str] = DEFAULT_VERBALIZERS,
) -> dict[str, int]:
    """Trouve les IDs de tokens des verbaliseurs dans le vocabulaire.

    Args:
        tokenizer: Tokenizer HuggingFace.
        verbalizers: Mapping option -> texte du verbaliseur (ex: " blue").

    Returns:
        Mapping option -> token ID.

    Raises:
        ValueError: Si un verbaliseur n'est pas un token unique ou est introuvable.
    """
    result = {}
    for option, text in verbalizers.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Verbaliseur {text!r} pour l'option {option!r} produit {len(ids)} tokens "
                f"({ids}) au lieu d'1. Choisis un autre verbaliseur ou un autre tokenizer."
            )
        result[option] = ids[0]
        logger.debug(f"Verbaliseur {option!r} = {text!r} -> token {ids[0]}")
    return result


class JevDataset(Dataset):
    """Dataset des exemples de matchs pour le fine-tuning JEV.

    Chaque exemple fournit :
    - input_ids / attention_mask : le prompt tokenizé
    - targets : distribution cible [P(blue), P(red)] (one-hot ou soft)
    - winner : index de l'option gagnante (0 = blue, 1 = red)
    """

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer,
        max_length: int = 1024,
        verbalizers: dict[str, str] = DEFAULT_VERBALIZERS,
        limit: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Ordre fixe des options : index 0 = blue, index 1 = red
        self.options = ["blue", "red"]
        self.verbalizer_tokens = find_verbalizer_tokens(tokenizer, verbalizers)
        self.option_token_ids = [self.verbalizer_tokens[o] for o in self.options]

        # Charge les exemples
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))
        if limit:
            self.examples = self.examples[:limit]
        logger.info(f"JevDataset : {len(self.examples)} exemples chargés depuis {jsonl_path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        example = self.examples[idx]
        prompt = example["input"]

        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        # Cible : distribution sur les options depuis "output"
        output = example["output"]
        targets = torch.tensor(
            [float(output.get("blue_win", 0.0)), float(output.get("red_win", 0.0))],
            dtype=torch.float32,
        )
        # Normalise au cas où la cible ne somme pas exactement à 1
        targets = targets / targets.sum().clamp(min=1e-8)

        winner = 0 if example.get("winner", "blue") == "blue" else 1

        return {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "targets": targets,
            "winner": winner,
        }


def jev_collate_fn(batch: list[dict], pad_token_id: int = 0) -> dict:
    """Collate fonction : padding à GAUCHE (convention decoder-only).

    Le padding à gauche garantit que le dernier token de chaque séquence est
    le dernier VRAI token du prompt — ainsi logits[:, -1, :] lit bien la
    distribution du prochain token après le prompt, quelle que soit la
    longueur de la séquence. C'est essentiel pour la loss JEV.
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)

    input_ids = []
    attention_mask = []
    for item in batch:
        ids = item["input_ids"]
        mask = item["attention_mask"]
        pad_len = max_len - ids.shape[0]
        if pad_len > 0:
            ids = torch.cat([torch.full((pad_len,), pad_token_id, dtype=torch.long), ids])
            mask = torch.cat([torch.zeros(pad_len, dtype=torch.long), mask])
        input_ids.append(ids)
        attention_mask.append(mask)

    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "targets": torch.stack([item["targets"] for item in batch]),
        "winners": torch.tensor([item["winner"] for item in batch], dtype=torch.long),
    }
