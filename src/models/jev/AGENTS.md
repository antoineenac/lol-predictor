# AGENTS.md — src/models/jev/

> En complément du `AGENTS.md` racine. Spécificités du fine-tuning JEV.

## Règles impératives de ce module

- **Padding à GAUCHE uniquement** (`jev_collate_fn`, `tokenizer.padding_side="left"`).
  La loss lit `logits[:, -1, :]` : avec du padding à droite elle lirait un token
  de padding. Ne jamais "simplifier" ça.
- **Verbaliseurs** : `" blue"` / `" red"` (avec espace). `find_verbalizer_tokens`
  vérifie qu'ils font 1 token ; si une erreur est levée, changer de verbaliseur
  ou de modèle, ne pas contourner la validation.
- **Loss JEV** (`jev_loss.py`) : fonctions pures sur tenseurs. Toute modification
  de la math DOIT s'accompagner de tests dans `tests/test_jev.py`, y compris le
  test de descente de gradient.
- **KL de référence** : obtenue via `model.disable_adapter_layers()` sur le même
  modèle quantifié. Ne pas charger un second modèle en mémoire (VRAM).
- **GPU requis** pour `finetune.py` / `zero_shot.py`. Sur machine sans GPU,
  se limiter à vérifier la syntaxe (`py_compile`) et lancer les tests CPU.

## Conventions

- Les probabilités de décision sont TOUJOURS `[P(blue), P(red)]`, index 0 = blue.
- L'évaluation passe par `evaluate_jev_model()` qui utilise les métriques
  partagées `src/evaluation/metrics.py` — ne pas réinventer de métriques ici.
- Après fine-tuning, sauvegarder adaptateurs + `training_report.json`.

## Fichiers

- `jev_loss.py` : math de la loss (listwise + KL) — le cœur, modifier avec prudence.
- `dataset.py` : JSONL → tenseurs, verbaliseurs, collate.
- `finetune.py` : boucle QLoRA. `zero_shot.py` : baseline training-free.
- `evaluate.py` : inférence partagée + évaluation.
