# Guide d'Installation — PC Fixe

> Instructions pour configurer l'environnement de développement sur le PC fixe.

---

## Prérequis

- **OS** : Windows 10/11 (ou Linux Ubuntu 22.04+)
- **GPU** : NVIDIA avec ≥ 8 Go VRAM (pour le fine-tuning LoRA)
- **RAM** : ≥ 16 Go recommandés
- **Stockage** : ≥ 50 Go libres (datasets + modèles)

---

## Étape 1 — Installer Git

### Windows
1. Télécharge [Git for Windows](https://git-scm.com/download/win)
2. Installe avec les options par défaut
3. Vérifie :
```powershell
git --version
```

### Configuration initiale
```powershell
git config --global user.name "Ton Nom"
git config --global user.email "ton@email.com"
git config --global init.defaultBranch main
```

---

## Étape 2 — Installer Python

### Windows
1. Télécharge **Python 3.11** depuis [python.org](https://www.python.org/downloads/)
   - ⚠️ Coche **"Add Python to PATH"** pendant l'installation !
2. Vérifie :
```powershell
python --version
pip --version
```

### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip
```

---

## Étape 3 — Installer CUDA (pour GPU NVIDIA)

### Windows
1. Vérifie ta version de driver NVIDIA :
```powershell
nvidia-smi
```
2. Télécharge **CUDA Toolkit 12.1** depuis [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)
3. Installe avec les options par défaut

### Vérification
```powershell
nvcc --version
nvidia-smi
```

---

## Étape 4 — Cloner le projet

```powershell
# Naviguer vers ton dossier de projets
cd C:\chemin\vers\tes\projets

# Cloner (remplace par l'URL de ton repo)
git clone <url-du-repo> lol-predictor
cd lol-predictor
```

---

## Étape 5 — Créer l'environnement virtuel

```powershell
# Créer le venv
python -m venv .venv

# Activer (PowerShell)
.\.venv\Scripts\Activate.ps1

# Si erreur de policy, autoriser les scripts :
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Vérifier
python --version  # Doit afficher le chemin dans .venv
```

---

## Étape 6 — Installer les dépendances

### Option A — Script automatique (recommandé)
```powershell
.\scripts\setup.ps1
```

### Option B — Manuel
```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Dépendances de base
pip install -r requirements.txt

# Dépendances dev (tests, linters)
pip install -r requirements-dev.txt
```

### Dépendances principales (référence)

**requirements.txt** :
```
# Data
pandas>=2.0.0
numpy>=1.24.0
duckdb>=0.9.0
pyarrow>=14.0.0

# API & HTTP
requests>=2.31.0
python-dotenv>=1.0.0
tenacity>=8.2.0

# ML classique
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.1.0

# Deep Learning (adapter selon CUDA)
torch>=2.1.0
transformers>=4.36.0
peft>=0.7.0
trl>=0.7.0
accelerate>=0.25.0
datasets>=2.15.0

# Évaluation
mlflow>=2.9.0
matplotlib>=3.8.0
seaborn>=0.13.0

# Config
hypothesis>=6.92.0
pydantic>=2.5.0
pyyaml>=6.0.0
```

**requirements-dev.txt** :
```
# Tests
pytest>=7.4.0
pytest-cov>=4.1.0
pytest-mock>=3.12.0

# Linting & format
black>=23.12.0
ruff>=0.1.8
mypy>=1.7.0

# Notebooks
jupyter>=1.0.0
ipykernel>=6.27.0
```

---

## Étape 7 — Installer PyTorch avec CUDA

La version de PyTorch dépend de ta version CUDA. Vérifie avec `nvidia-smi` :

### CUDA 12.1
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### CUDA 11.8
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### CPU uniquement (pas de GPU NVIDIA)
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Vérification
```powershell
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## Étape 8 — Configurer la clé API Riot

1. Suis le guide [RIOT_API.md](RIOT_API.md) pour obtenir ta clé
2. Crée le fichier `.env` à la racine :
```powershell
@"
RIOT_API_KEY=RGAPI-ta-cle-ici
RIOT_REGION=EUW1
RIOT_PLATFORM=euw1
"@ | Out-File -FilePath .env -Encoding UTF8
```

---

## Étape 9 — Vérifier l'installation

```powershell
# Activer le venv si pas déjà fait
.\.venv\Scripts\Activate.ps1

# Lancer les tests
pytest tests/ -v

# Vérifier les imports critiques
python -c "import torch; import transformers; import xgboost; import pandas; print('✅ Tous les imports OK')"
```

---

## Dépannage

### Erreur "ExecutionPolicy" (PowerShell)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Erreur CUDA out of memory
- Réduire la taille du batch dans les configs
- Utiliser QLoRA (quantization 4-bit) au lieu de LoRA
- Prendre un modèle plus petit (1.5B au lieu de 3B)

### Erreur "Python not found"
- Réinstaller Python en cochant "Add to PATH"
- Ou ajouter manuellement au PATH : `C:\Users\<toi>\AppData\Local\Programs\Python\Python311`

### Conflit de versions de packages
```powershell
# Recréer le venv from scratch
deactivate
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Prochaines étapes

Une fois l'installation terminée :

1. ✅ Vérifier que tout fonctionne (`pytest tests/`)
2. 📥 Collecter les premières données : `python src/data_collection/collect_matches.py`
3. 🔧 Feature engineering : `python src/feature_engineering/pipeline.py`
4. 📊 Entraîner la baseline : `python src/models/baseline/train.py`
5. 🧠 Fine-tuner le JEV : `python src/models/jev/finetune.py`

---

*Besoin d'aide ? Ouvre une issue sur le repo.*
