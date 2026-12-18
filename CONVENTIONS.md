# Conventions de Code — LoL Match Predictor

> Conventions à suivre pour garder un code propre et cohérent.

## 🐍 Python

### Style
- **Formateur** : `black` (line length = 100)
- **Linter** : `ruff` 
- **Type hints** : obligatoires sur les fonctions publiques
- **Docstrings** : style Google

```python
def collect_match(match_id: str, region: str = "EUW1") -> dict:
    """Récupère les détails d'un match via l'API Riot.
    
    Args:
        match_id: Identifiant unique du match (ex: "EUW1_1234567890")
        region: Région du serveur (défaut: EUW1)
        
    Returns:
        Dictionnaire contenant les données brutes du match.
        
    Raises:
        RiotAPIError: Si l'API retourne une erreur.
    """
    ...
```

### Nommage
| Type | Convention | Exemple |
|------|-----------|---------|
| Fichiers | `snake_case.py` | `collect_matches.py` |
| Classes | `PascalCase` | `RiotAPIClient` |
| Fonctions | `snake_case` | `get_match_details()` |
| Variables | `snake_case` | `match_data` |
| Constantes | `UPPER_SNAKE_CASE` | `API_BASE_URL` |
| Privé | `_leading_underscore` | `_internal_helper()` |

### Structure des fichiers
```python
# 1. Imports standard library
import os
from pathlib import Path

# 2. Imports tiers
import pandas as pd
from pydantic import BaseModel

# 3. Imports locaux
from src.data_collection.riot_client import RiotAPIClient

# 4. Constantes
DEFAULT_REGION = "EUW1"

# 5. Classes / fonctions
...
```

## 📁 Structure des fichiers

### Data Collection
```
src/data_collection/
├── __init__.py
├── riot_client.py      # Client API basse niveau (rate limiting, retry)
├── collect_matches.py  # Script principal de collecte
├── schemas.py          # Modèles Pydantic pour validation
└── utils.py            # Helpers (logging, checkpoint)
```

### Feature Engineering
```
src/feature_engineering/
├── __init__.py
├── champion_features.py   # Features liées aux champions
├── player_features.py     # Features liées aux joueurs
├── contextual_features.py # Features contextuelles (patch, side, etc.)
├── encoder.py             # Encodage pour JEV (texte ou embeddings)
└── pipeline.py            # Pipeline complet de transformation
```

### Models
```
src/models/
├── baseline/
│   ├── __init__.py
│   ├── train.py           # Script d'entraînement
│   ├── xgboost_model.py   # Implémentation XGBoost
│   └── evaluate.py        # Évaluation
└── jev/
    ├── __init__.py
    ├── finetune.py        # Script de fine-tuning
    ├── jev_loss.py        # Loss custom (listwise + KL)
    ├── dataset.py         # Dataset PyTorch pour JEV
    └── evaluate.py        # Évaluation + calibration
```

## 🔑 Configuration & Secrets

### Variables d'environnement
Fichier `.env` (jamais commité) :
```bash
RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
RIOT_REGION=EUW1
DEFAULT_PLATFORM=euw1
```

Chargement dans le code :
```python
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("RIOT_API_KEY")
```

### Fichiers de config (Hydra/YAML)
```
configs/
├── config.yaml           # Config principale
├── data/
│   └── collection.yaml   # Config collecte
├── models/
│   ├── xgboost.yaml      # Hyperparamètres baseline
│   └── jev.yaml          # Hyperparamètres JEV
└── eval/
    └── metrics.yaml      # Métriques à calculer
```

## 🧪 Tests

- **Framework** : `pytest`
- **Coverage** : viser > 80% sur la logique métier
- **Nommer** : `test_<fonction>_<scenario>.py`

```python
# tests/test_riot_client.py
def test_get_match_success(mock_api_response):
    """Vérifie que get_match retourne les données attendues."""
    ...

def test_get_match_rate_limit_retry(mock_429_then_200):
    """Vérifie que le client retry après un 429."""
    ...
```

## 📝 Git

### Branches
- `main` : stable, prêt à démo
- `dev` : intégration continue
- `feature/<nom>` : nouvelles fonctionnalités
- `exp/<nom>` : expérimentations (peut être désordonné)

### Commits
Format : `<type>(<scope>): <description>`

Types : `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `exp`

Exemples :
```
feat(data): add match collection script with rate limiting
fix(api): handle 429 rate limit with exponential backoff
docs(plan): update phase 2 feature list
exp(jev): try Qwen2.5-3B with listwise loss
```

### Messages de commit
- En **anglais** pour le code
- Court et descriptif (max 72 caractères pour le titre)
- Utiliser le corps pour expliquer le "pourquoi"

## 📊 Notebooks

- Nommer : `<phase>_<description>.ipynb`
- Ex: `phase2_feature_exploration.ipynb`
- **Toujours** redémarrer le kernel et tout exécuter avant de commit
- Les notebooks sont pour l'**exploration**, pas pour la logique métier
- La logique réutilisable va dans `src/`

## 📦 Dépendances

- Fichier `requirements.txt` pour les deps de base
- Fichier `requirements-dev.txt` pour le dev (tests, linters)
- **Pinner** les versions critiques : `torch==2.1.0` et non `torch>=2.0`

---

*Ces conventions peuvent évoluer — toute modification doit être discutée.*
