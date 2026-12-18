# LoL Match Predictor

> Prédiction de l'issue de matchs League of Legends par fine-tuning d'un modèle de décision type **JEV** (LLM-derived decision model).

## 🎯 Objectif

Fine-tuner localement un modèle de décision (type JEV — *Joint Embedding Vector / Decision Model*) capable de prédire quelle équipe remportera un match de League of Legends, basé sur :

- **Champions** : composition, synergies, counters, win rates
- **Joueurs** : elo/rank, expérience sur le champion (mastery), KDA historique
- **Contexte** : patch, rôle, côté de la map (blue/red side)

## 🧠 Pourquoi JEV ?

Les modèles **JEV** (Decision Models) sont une nouvelle classe de modèles dérivés des LLM qui, au lieu de générer du texte libre, retournent directement une **distribution de probabilités calibrée sur des options prédéfinies**.

Pour notre cas d'usage :
- **Entrée** : features du match (champions, joueurs, contexte)
- **Sortie** : `[P(blue_win), P(red_win)]` — directement exploitable, pas de parsing nécessaire

**Références** :
- [LLM-as-Jev paper (arXiv)](https://arxiv.org/abs/2610.02076)
- [Jev (AI model) — Wikipedia](https://en.wikipedia.org/wiki/Jev_(AI_model))

## 📁 Structure du projet

```
lol-predictor/
├── data/
│   ├── raw/              # Données brutes de l'API Riot (JSON)
│   ├── processed/        # Datasets nettoyés et feature-engineered
│   └── external/         # Données externes (champions.json, etc.)
├── src/
│   ├── data_collection/  # Scripts de collecte API Riot
│   ├── feature_engineering/  # Construction des features
│   ├── models/
│   │   ├── baseline/     # XGBoost / LightGBM (référence)
│   │   └── jev/          # Fine-tuning du modèle JEV
│   └── evaluation/       # Métriques, calibration, comparaison
├── notebooks/            # Exploration, analyses (Jupyter)
├── tests/                # Tests unitaires
├── configs/              # Configurations (Hydra/YAML)
├── scripts/              # Scripts utilitaires (install, etc.)
├── docs/                 # Documentation détaillée
├── models/               # Modèles sauvegardés (gitignored)
├── PLAN.md               # Plan détaillé du projet
├── SETUP.md              # Guide d'installation
└── RIOT_API.md           # Guide d'obtention de la clé API Riot
```

## 🚀 Quick Start (PC fixe)

```bash
# 1. Cloner le repo
# 2. Installer l'environnement (voir SETUP.md)
# 3. Configurer la clé API Riot (voir RIOT_API.md)
# 4. Collecter les données
python src/data_collection/collect_matches.py
# 5. Entraîner la baseline
python src/models/baseline/train_xgboost.py
# 6. Fine-tuner le JEV
python src/models/jev/finetune.py
```

## 📚 Documentation

| Fichier | Description |
|---------|-------------|
| [PLAN.md](PLAN.md) | Plan détaillé par phases |
| [SETUP.md](SETUP.md) | Installation environnement (PC fixe) |
| [RIOT_API.md](RIOT_API.md) | Obtenir et configurer la clé API Riot |
| [CONVENTIONS.md](CONVENTIONS.md) | Conventions de code et de nommage |

## 🎓 Objectifs pédagogiques

1. **Comprendre les modèles de décision** (JEV vs LLM classique vs baseline tabulaire)
2. **Apprendre à "vibe coder"** un projet ML de bout en bout
3. **Se divertir** ⚔️

---

*Projet personnel — Data Science & Machine Learning*
