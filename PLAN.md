# Plan Détaillé — LoL Match Predictor

> Feuille de route du projet, phase par phase. Mis à jour au fil de l'avancement.

---

## Phase 0 — Fondations & Setup

**Objectif** : Poser les bases saines du projet (structure, conventions, environnement).

| Tâche | Status | Notes |
|-------|--------|-------|
| Structure de dossiers | ✅ | Créée |
| README.md | ✅ | |
| PLAN.md | ✅ | Ce fichier |
| CONVENTIONS.md | ⬜ | Conventions de code |
| .gitignore | ⬜ | Python + data + models |
| SETUP.md | ⬜ | Guide installation PC fixe |
| RIOT_API.md | ⬜ | Guide clé API |
| Script d'installation | ⬜ | `scripts/setup.ps1` |
| Init Git | ⬜ | Sur PC fixe |

**Livrable** : Repo propre, documenté, prêt à recevoir du code.

---

## Phase 1 — Acquisition des Données

**Objectif** : Collecter un dataset de matchs LoL via l'API Riot.

### 1.1 Clé API Riot
- [ ] Créer un compte sur [developer.riotgames.com](https://developer.riotgames.com)
- [ ] Générer une clé API de développement
- [ ] Stocker la clé dans `.env` (jamais commitée)

### 1.2 Endpoints à utiliser

| Endpoint | Version | Usage | Rate Limit (dev) |
|----------|---------|-------|------------------|
| `/lol/match/v5/matches/{matchId}` | v5 | Détails complet d'un match | 20 req/s |
| `/lol/match/v5/matches/by-puuid/{puuid}/ids` | v5 | Liste des matchs d'un joueur | 20 req/s |
| `/lol/summoner/v4/summoners/by-puuid/{puuid}` | v4 | Infos summoner | 20 req/s |
| `/lol/league/v4/entries/by-puuid/{puuid}` | v4 | Rang/elo (soloQ, flex) | 20 req/s |
| `/lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}` | v4 | Mastery par champion | 20 req/s |

### 1.3 Stratégie de collecte

**Approche recommandée** : Partir de summoners connus (hauts elos EUW/EUNE/NA) et explorer leurs matchs récursivement.

```
Seed summoners (ex: top 100 challenger EUW)
  → Pour chaque summoner, récupérer ses 20 derniers matchs ranked soloQ
  → Pour chaque match, extraire les 10 participants
  → Pour chaque participant, récupérer son rang + mastery champions
  → Stocker tout en JSON brut dans data/raw/
```

### 1.4 Script de collecte
- [ ] `src/data_collection/riot_client.py` — Client API avec rate limiting
- [ ] `src/data_collection/collect_matches.py` — Script principal
- [ ] Gestion des erreurs (429, 403, 404)
- [ ] Reprise sur incident (checkpoint)

### 1.5 Stockage
- **Court terme** : JSON brut dans `data/raw/` + DuckDB pour requêtes
- **Long terme** : PostgreSQL si le volume augmente

**Livrable** : 1 000 – 10 000 matchs collectés avec features joueurs.

---

## Phase 2 — Feature Engineering

**Objectif** : Transformer les données brutes en features exploitables.

### 2.1 Features Champions

| Feature | Description | Source |
|---------|-------------|--------|
| `champion_id` | ID du champion (one-hot ou embedding) | Match data |
| `team_composition` | Rôles présents (top/jg/mid/adc/support) | Match data |
| `synergy_score` | Score de synergie entre champions de l'équipe | Calculé |
| `counter_score` | Score de counter vs équipe adverse | Calculé |
| `champion_winrate` | Win rate global du champion (patch courant) | Data Dragon / externe |
| `champion_pickrate` | Pick rate du champion | Data Dragon / externe |

### 2.2 Features Joueurs

| Feature | Description | Source |
|---------|-------------|--------|
| `summoner_level` | Niveau du compte | Summoner-V4 |
| `rank_tier` | Rang (Iron → Challenger) encodé ordinal | League-V4 |
| `rank_division` | Division (IV → I) | League-V4 |
| `league_points` | LP dans la division | League-V4 |
| `champion_mastery_level` | Niveau de mastery sur le champion joué | Champion-Mastery-V4 |
| `champion_mastery_points` | Points de mastery | Champion-Mastery-V4 |
| `historical_kda` | KDA moyen sur les N derniers matchs | Calculé |
| `historical_winrate` | Win rate sur les N derniers matchs | Calculé |
| `role_experience` | Nombre de matchs sur ce rôle | Calculé |

### 2.3 Features Contextuelles

| Feature | Description |
|---------|-------------|
| `patch_version` | Version du patch (ex: 14.1) |
| `game_mode` | Ranked SoloQ, Flex, ARAM, etc. |
| `map_side` | Blue side / Red side |
| `game_duration` | Durée (minutes) — *attention: leakage si utilisé tel quel* |

### 2.4 Encodage pour JEV

Le modèle JEV attend du **texte structuré** en entrée. Deux approches :

**Approche A — Prompt textuel** :
```
Match ranked soloQ patch 14.1.
Blue team: 
  Top: Player1 (Gold II, 50 LP, mastery 7 on Gnar, KDA 2.1)
  Jungle: Player2 (Silver I, 20 LP, mastery 5 on Lee Sin, KDA 2.8)
  ...
Red team:
  Top: Player3 (Gold IV, 80 LP, mastery 6 on Ornn, KDA 1.9)
  ...
Which team wins?
```

**Approche B — Embeddings + features** :
- Encoder les features tabulaires en embeddings
- Concaténer avec les embeddings du LLM
- Fine-tuner la tête de classification

**Livrable** : Dataset `processed/matches_features.parquet` + format JEV prêt.

---

## Phase 3 — Baseline Classique

**Objectif** : Établir une référence de performance avec des modèles tabulaires classiques.

### 3.1 Modèles à tester

| Modèle | Librairie | Pourquoi |
|--------|-----------|----------|
| Régression logistique | scikit-learn | Baseline simple, interprétable |
| Random Forest | scikit-learn | Robustesse, feature importance |
| **XGBoost** | xgboost | État de l'art tabulaire |
| **LightGBM** | lightgbm | Rapide, efficace |
| CatBoost | catboost | Gère bien le catégoriel |

### 3.2 Évaluation

| Métrique | Usage |
|----------|-------|
| **Accuracy** | % de bonnes prédictions |
| **Log Loss** | Pénalise les prédictions confiantes et fausses |
| **Brier Score** | Qualité de la calibration probabiliste |
| **AUC-ROC** | Capacité de discrimination |
| **Calibration curve** | Les probabilités prédite sont-elles fiables ? |

### 3.3 Validation
- Split temporel : train sur les matchs avant date X, test après
- Cross-validation stratifiée par patch
- Attention au **leakage** : ne pas utiliser d infos connues après le début du match

**Livrable** : Baseline XGBoost avec ~60-65% accuracy (objectif initial).

---

## Phase 4 — Modèle JEV (Fine-tuning LLM)

**Objectif** : Fine-tuner un LLM pour qu'il agisse comme un modèle de décision JEV.

### 4.1 Choix du modèle de base

| Modèle | Taille | VRAM (LoRA) | Notes |
|--------|--------|-------------|-------|
| **Qwen2.5-1.5B** | 1.5B | ~4 GB | Excellent rapport taille/performance |
| **Qwen2.5-3B** | 3B | ~8 GB | Plus puissant |
| **Phi-3-mini** | 3.8B | ~8 GB | Très capable |
| **Llama-3.2-3B** | 3B | ~8 GB | Écosystème large |
| **Mistral-7B** | 7B | ~16 GB | Si GPU conséquent |

**Recommandation** : Commencer avec **Qwen2.5-3B** ou **Phi-3-mini** (bon compromis).

### 4.2 Approche JEV — Théorie

D'après le paper [LLM-as-Jev](https://arxiv.org/abs/2610.02076), un LLM peut être adapté en modèle de décision de deux façons :

**A. Training-free** (zero-shot) :
- Utiliser les log-probabilités des tokens de sortie
- Ex: `P("Blue") / (P("Blue") + P("Red"))`
- Pas de fine-tuning, juste du prompt engineering

**B. Fine-tuning** (notre approche) :
- Objectif de perte **listwise** : optimiser directement la distribution de probabilités
- Pénalité **KL** pour rester proche du modèle de base
- Le modèle apprend à sortir des probabilités **calibrées**

### 4.3 Format d'entraînement

```json
{
  "input": "Match ranked soloQ patch 14.1. Blue team: [...], Red team: [...]",
  "output": {"blue_win": 0.65, "red_win": 0.35},
  "winner": "blue"
}
```

### 4.4 Fine-tuning avec PEFT/LoRA

```python
# Pseudo-code
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
)

# Loss custom : listwise + KL penalty
# (à implémenter selon le paper JEV)
```

### 4.5 Étapes

- [ ] Préparer le dataset au format instruction/response
- [ ] Implémenter la loss JEV (listwise + KL)
- [ ] Fine-tuner avec LoRA sur GPU
- [ ] Évaluer la calibration (Brier score, reliability diagrams)
- [ ] Comparer avec le training-free (zero-shot)

**Livrable** : Modèle JEV fine-tuné, comparé à la baseline.

---

## Phase 5 — Évaluation & Comparaison

**Objectif** : Mesurer l'apport du JEV vs baseline, analyser, itérer.

### 5.1 Comparaison quantitative

| Modèle | Accuracy | Log Loss | Brier Score | AUC-ROC | Temps inférence |
|--------|----------|----------|-------------|---------|-----------------|
| XGBoost | ? | ? | ? | ? | ~1ms |
| LightGBM | ? | ? | ? | ? | ~1ms |
| JEV (zero-shot) | ? | ? | ? | ? | ~500ms |
| JEV (fine-tuné) | ? | ? | ? | ? | ~500ms |

### 5.2 Analyse qualitative

- [ ] Quelles features le JEV utilise-t-il ? (attention visualization)
- [ ] Le JEV capture-t-il des patterns non-linéaires que XGBoost rate ?
- [ ] La calibration est-elle meilleure ?
- [ ] Comportement sur les matchs "serrés" (proches de 50/50)

### 5.3 Interprétabilité

- [ ] SHAP values pour la baseline
- [ ] Analysis des embeddings pour le JEV
- [ ] Matrice de confusion par type de match (stomp vs close game)

### 5.4 Itérations possibles

- [ ] Ajouter plus de features (items, sorts, runes)
- [ ] Essayer un modèle de base plus grand
- [ ] Ajouter des données temporelles (séries de matchs)
- [ ] Prédire d'autres issues (first blood, dragon, etc.)

**Livrable** : Rapport comparatif + modèle final évaluée.

---

## Phase 6 — Bonus (si le temps et l'envie)

- [ ] **API de prédiction** : FastAPI qui sert le modèle
- [ ] **Dashboard** : Streamlit/Gradio pour visualiser les prédictions
- [ ] **Backtesting** : Simuler des paris sur matchs historiques
- [ ] **Live predictions** : Prédire en temps réel pendant le champion select
- [ ] **Multi-jeux** : Étendre à d'autres jeux (Valorant, Dota 2)

---

## Risks & Mitigations

| Risque | Impact | Mitigation |
|--------|--------|------------|
| Rate limiting API Riot | Collecte lente | Cache, reprises, plusieurs clés |
| Leakage de features | Sur-estimation des perf | Split temporel strict, revue des features |
| GPU insuffisant | Fine-tuning impossible | LoRA + quantization (QLoRA), modèle plus petit |
| Calibration pauvre | Probabilités non fiables | Loss dédiée, temperature scaling |
| Overfitting | Perf en prod dégradée | Regularization, early stopping, plus de data |

---

## Ressources

### Papers & Articles
- [LLM-as-Jev: LLMs Are Already Jev-Style Decision Models](https://arxiv.org/abs/2610.02076)
- [Jev vs LLMs — Towards Data Science](https://towardsdatascience.com/jev-vs-llms-when-ai-moves-from-generation-to-decision-making/)

### Documentation
- [Riot Games Developer Portal](https://developer.riotgames.com/)
- [Riot API Endpoints](https://developer.riotgames.com/apis)
- [Data Dragon (assets champions)](https://developer.riotgames.com/docs/lol#data-dragon)

### Outils
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [PEFT (LoRA)](https://huggingface.co/docs/peft)
- [TRL (fine-tuning)](https://huggingface.co/docs/trl)

---

*Dernière mise à jour : Phase 0 en cours*
