# Guide Phase 4 — Fine-tuning JEV sur PC fixe

> Tout le code est prêt et testé (82 tests). Ce guide liste les commandes à
> exécuter sur ton PC fixe (RTX 4070 Super 12 Go + 32 Go RAM) dans l'ordre.

## Prérequis

1. **Driver NVIDIA récent** + **CUDA Toolkit 12.x** (voir [SETUP.md](../SETUP.md))
2. Environnement installé : `.\scripts\setup.ps1`
3. Dépendances Phase 4 supplémentaires :

```powershell
.\.venv\Scripts\Activate.ps1
pip install bitsandbytes peft accelerate transformers datasets
```

> `bitsandbytes` est requis pour la quantization 4-bit (QLoRA). Sous Windows,
> si l'installation standard pose problème, utilise `pip install bitsandbytes`
> puis vérifie : `python -c "import bitsandbytes; print(bitsandbytes.__version__)"`.

4. Vérifie que PyTorch voit ton GPU :

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Attendu : True NVIDIA GeForce RTX 4070 Super
```

## Étape 0 — Collecter les données (prérequis)

Le fine-tuning a besoin de **quelques milliers de matchs**. Lance la collecte
en tâche de fond (elle supporte la reprise sur incident via checkpoint) :

```powershell
# Exemple : 2000 matchs ranked soloQ en explorant récursivement les joueurs
python -m src.data_collection.collect_matches `
    --seed-riot-ids "TonPseudo#TAG" `
    --max-matches 2000 --matches-per-summoner 20 --queue 420
```

> Ton compte ne jouant que des Normal Draft, commence par `--queue 400` ou
> ajoute des seeds de joueurs ranked (hauts elos EUW) pour du ranked soloQ.

## Étape 1 — Feature engineering + export dataset JEV

```powershell
# Pipeline features → dataset parquet
python -m src.feature_engineering.pipeline

# Export du dataset JSONL pour le JEV (option B : texte + bloc structuré)
python -c "
import pandas as pd
from pathlib import Path
from src.feature_engineering.encoder import export_jev_dataset
full = pd.read_parquet('data/processed/match_features_full.parquet')
count = export_jev_dataset(full, Path('data/processed/jev_dataset.jsonl'), include_structured=True)
print(f'{count} exemples exportes')
"
```

## Étape 2 — Baseline XGBoost (référence)

```powershell
python -m src.models.baseline.train
# Note l'accuracy / log loss / Brier : ce sont les chiffres à battre.
```

## Étape 3 — JEV zero-shot (training-free, sans entraînement)

Première mesure de ce que le LLM sait déjà, **sans aucun fine-tuning** :

```powershell
python -m src.models.jev.zero_shot `
    --model Qwen/Qwen2.5-3B-Instruct `
    --data data/processed/jev_dataset.jsonl `
    --limit 300 `
    --batch-size 8
```

> Au premier lancement, le modèle (~6 Go) est téléchargé depuis HuggingFace.
> Compte quelques minutes. Si le verbaliseur " blue"/" red" n'est pas un token
> unique pour ce tokenizer, une erreur explicite te le dira — on ajustera.

## Étape 4 — Fine-tuning QLoRA

```powershell
python -m src.models.jev.finetune `
    --model Qwen/Qwen2.5-3B-Instruct `
    --data data/processed/jev_dataset.jsonl `
    --output-dir models/jev-finetuned `
    --epochs 3 `
    --batch-size 4 `
    --gradient-accumulation 4 `
    --learning-rate 2e-4 `
    --kl-weight 0.1
```

**Paramètres clés et leurs effets :**

| Paramètre | Défaut | Effet |
|-----------|--------|-------|
| `--kl-weight` | 0.1 | Pénalité KL vers le modèle de base. 0 = libre, plus haut = reste proche du base (calibrage préservé) |
| `--temperature` | 1.0 | >1 adoucit les probabilités (calibrage), <1 les durcit |
| `--lora-r` | 16 | Rang LoRA. Plus haut = plus de capacité, plus de VRAM |
| `--batch-size` × `--gradient-accumulation` | 4×4 | Batch effectif 16. Augmente si tu as de la marge VRAM |
| `--epochs` | 3 | Surveille la val_log_loss : si elle remonte, tu overfits |

**VRAM attendue** : ~6-8 Go pour un 3B en QLoRA avec batch 4. Ta 4070 Super
(12 Go) est confortable. Si OOM : réduis `--batch-size` à 2 ou `--max-length` à 512.

Le script sauvegarder le **meilleur adaptateur** (selon val_log_loss) dans
`models/jev-finetuned/best_adapter/` + un `training_report.json` avec l'historique.

## Étape 5 — Évaluation du modèle fine-tuné

```powershell
python -c "
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from src.models.jev.evaluate import evaluate_jev_model

base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-3B-Instruct', torch_dtype=torch.float16, device_map='cuda')
model = PeftModel.from_pretrained(base, 'models/jev-finetuned/best_adapter')
tokenizer = AutoTokenizer.from_pretrained('models/jev-finetuned/best_adapter')
tokenizer.padding_side = 'left'

evaluate_jev_model(model, tokenizer, Path('data/processed/jev_dataset.jsonl'), model_name='JEV fine-tuné', limit=300)
"
```

Compare avec la baseline XGBoost et le zero-shot : **mêmes métriques**
(accuracy, log loss, Brier, ECE) grâce au module partagé `evaluation/metrics.py`.

## Dépannage

| Symptôme | Cause probable | Solution |
|----------|----------------|----------|
| `CUDA out of memory` | Batch trop grand | `--batch-size 2`, `--max-length 512` |
| `bitsandbytes` ne s'installe pas | Version Windows | Voir issue GitHub bitsandbytes, ou utilise LoRA 16-bit sans quantization (plus de VRAM) |
| Verbaliseur multi-tokens | Tokenizer différent | Change de verbaliseur ou de modèle ; l'erreur liste les tokens produits |
| val_log_loss stagne/remonte | Overfit ou LR trop haut | Réduis `--epochs`, `--learning-rate 1e-4`, augmente `--kl-weight` |
| Loss NaN | LR trop haut / bf16 | Réduis le LR, vérifie `torch.cuda.is_bf16_supported()` |

## Pour aller plus loin (expérimentations)

- **A/B testing option A vs B** : régénère le JSONL avec `include_structured=False` et compare.
- **Modèle 7B** : `--model Qwen/Qwen2.5-7B-Instruct` en QLoRA (tiendra dans tes 12 Go avec batch réduit).
- **Température de calibrage** : entraîne avec `--temperature 1.0` puis evaluate avec différentes températures pour trouver le meilleur ECE (temperature scaling).
- **Cibles soft** : remplace le one-hot par du label smoothing dans le dataset pour améliorer le calibrage.
