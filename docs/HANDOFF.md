# Passation — Reprendre le projet sur une nouvelle machine/session

> Ce fichier permet à une nouvelle session (ou un autre PC) de reprendre le
> projet sans avoir l'historique de conversation. Dernière mise à jour : Phase 4
> outillée, 82/82 tests verts, collecte API validée en live.

## Le projet en 30 secondes

Prédire l'issue de matchs League of Legends avec un **modèle de décision JEV**
(LLM fine-tuné qui sort directement `[P(blue), P(red)]` calibré), comparé à une
baseline XGBoost. Repo public : `github.com/antoineenac/lol-predictor`.

## État d'avancement

| Phase | État | Preuve |
|-------|------|--------|
| 0 — Fondations | ✅ | Structure, docs, conventions |
| 1 — Collecte API Riot | ✅ **validée en live** | 3 vrais matchs collectés + enrichissement rang/mastery |
| 2 — Feature engineering | ✅ | 216 features, anti-leakage testé, matchups inclus |
| 3 — Baseline XGBoost | ✅ | accuracy 0.700 (synthétique), métriques partagées |
| 4 — JEV (QLoRA) | 🟡 **code prêt, à exécuter sur GPU** | loss testée sur CPU (descente de gradient), scripts compilent |

**82/82 tests passent** : `pytest tests/`.

## Par où commencer sur le PC fixe

1. **Installer** : suivre [SETUP.md](../SETUP.md) puis `.\scripts\setup.ps1`,
   ajouter `pip install bitsandbytes peft accelerate`.
2. **Clé API Riot** : en régénérer une sur developer.riotgames.com (l'ancienne
   a été exposée dans une conversation) et la mettre dans `.env`.
3. **Collecter des données** (quelques milliers de matchs) :
   `python -m src.data_collection.collect_matches --seed-riot-ids "Pseudo#TAG" --max-matches 2000`
   - Note : résoudre un pseudo passe par **Account-V1** (`get_puuid_by_riot_id`),
     l'endpoint Summoner by-name est restreint (403) pour les nouvelles apps.
4. **Suivre [docs/jev_guide.md](jev_guide.md)** pas à pas : features → export
   JSONL → baseline XGBoost → zero-shot JEV → fine-tuning QLoRA → évaluation.

## Décisions de conception déjà prises (ne pas re-discuter)

- **Lancement de scripts** : registre de jobs **obligatoire**
  (`src/utils/job_registry.py`, `track_job` ou `--launched-by`) — tout script
  long se déclare dans `runs/` pour la page « Scripts » du dashboard.
- **Modèle** : Qwen2.5-3B-Instruct en **QLoRA 4-bit** (upgrade 7B possible).
- **Entrée JEV** : **option B** = prompt texte + bloc JSON de features
  structurées (différentielles + matchups). Flag `include_structured` pour A/B tester.
- **Loss JEV** : listwise sur les tokens verbaliseurs `" blue"`/`" red"` +
  pénalité KL vers le modèle de base (obtenue en désactivant les adaptateurs
  LoRA sur le même modèle quantifié — astuce VRAM).
- **Padding à gauche** obligatoire pour que `logits[:, -1]` lise le dernier
  vrai token du prompt.
- **Anti-leakage** : toutes les features historiques sont calculées sur les
  matchs strictement antérieurs ; split temporel pour train/test.
- **Métriques partagées** (`src/evaluation/metrics.py`) pour comparer
  XGBoost et JEV à armes égales (accuracy, log loss, Brier, AUC, ECE).

## Pièges connus

- `.gitignore` : `/models/` est ancré à la racine pour ne PAS ignorer `src/models/`.
- Riot a retiré des champs des réponses API (privacy) : les schemas Pydantic
  les ont en optionnel — ne pas les remettre en requis.
- Le rate limiter retient le ratio le plus strict des headers Riot, borné à 20 req/s.
- Données synthétiques de test dans `data/synthetic/` (régénérer avec
  `scripts/generate_synthetic_data.py`) — ne pas les confondre avec les vraies
  données dans `data/raw/`.

## Structure du code

```
src/
├── data_collection/    # Client API Riot + collecte (Phase 1)
├── feature_engineering/# Features + pipeline + encoder JEV (Phase 2)
├── models/
│   ├── baseline/       # XGBoost (Phase 3)
│   └── jev/            # Loss, dataset, zero-shot, finetune, evaluate (Phase 4)
└── evaluation/         # Métriques partagées
tests/                  # 82 tests (pytest tests/)
docs/jev_guide.md       # Commandes Phase 4 pas à pas
```
