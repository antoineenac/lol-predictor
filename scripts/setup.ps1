# setup.ps1 — Script d'installation automatique pour LoL Match Predictor
# Usage : .\scripts\setup.ps1

param(
    [switch]$SkipGPU = $false,
    [string]$CudaVersion = "cu121"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  LoL Match Predictor — Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# --- Vérifications préliminaires ---
Write-Host "[1/7] Vérification des prérequis..." -ForegroundColor Yellow

# Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  ✅ Python trouvé : $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "  ❌ Python non trouvé. Installe Python 3.11+ depuis python.org" -ForegroundColor Red
    exit 1
}

# Git
try {
    $gitVersion = git --version 2>&1
    Write-Host "  ✅ Git trouvé : $gitVersion" -ForegroundColor Green
} catch {
    Write-Host "  ⚠️  Git non trouvé (optionnel pour l'instant)" -ForegroundColor Yellow
}

# --- Création du venv ---
Write-Host ""
Write-Host "[2/7] Création de l'environnement virtuel..." -ForegroundColor Yellow

$VenvPath = Join-Path $ProjectRoot ".venv"
if (Test-Path $VenvPath) {
    Write-Host "  ⚠️  .venv existe déjà, suppression..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvPath
}

python -m venv $VenvPath
Write-Host "  ✅ Environnement créé dans .venv" -ForegroundColor Green

# --- Activation ---
Write-Host ""
Write-Host "[3/7] Activation de l'environnement..." -ForegroundColor Yellow

$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"
& $ActivateScript
Write-Host "  ✅ Environnement activé" -ForegroundColor Green

# --- Upgrade pip ---
Write-Host ""
Write-Host "[4/7] Mise à jour de pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet
Write-Host "  ✅ pip mis à jour" -ForegroundColor Green

# --- Installation PyTorch ---
Write-Host ""
Write-Host "[5/7] Installation de PyTorch..." -ForegroundColor Yellow

if ($SkipGPU) {
    Write-Host "  Mode CPU uniquement" -ForegroundColor Yellow
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
} else {
    Write-Host "  Mode GPU (CUDA $CudaVersion)" -ForegroundColor Yellow
    pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$CudaVersion" --quiet
}

# Vérification CUDA
python -c "import torch; print(f'  CUDA available: {torch.cuda.is_available()}')"
Write-Host "  ✅ PyTorch installé" -ForegroundColor Green

# --- Dépendances principales ---
Write-Host ""
Write-Host "[6/7] Installation des dépendances principales..." -ForegroundColor Yellow
pip install -r (Join-Path $ProjectRoot "requirements.txt") --quiet
Write-Host "  ✅ Dépendances principales installées" -ForegroundColor Green

# --- Dépendances dev ---
Write-Host ""
Write-Host "[7/7] Installation des dépendances dev..." -ForegroundColor Yellow
pip install -r (Join-Path $ProjectRoot "requirements-dev.txt") --quiet
Write-Host "  ✅ Dépendances dev installées" -ForegroundColor Green

# --- Vérification finale ---
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Vérification finale" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

python -c "
import sys
print(f'Python: {sys.version}')
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
import transformers
print(f'Transformers: {transformers.__version__}')
import xgboost
print(f'XGBoost: {xgboost.__version__}')
import pandas
print(f'Pandas: {pandas.__version__}')
print()
print('✅ Tous les imports critiques OK')
"

# --- Fichier .env ---
Write-Host ""
$EnvFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $EnvFile)) {
    Write-Host "Création du fichier .env template..." -ForegroundColor Yellow
    @"
# Clé API Riot Games — À REMPLIR
# Obtenir sur : https://developer.riotgames.com/
RIOT_API_KEY=RGAPI-ta-cle-ici

# Région par défaut
RIOT_REGION=EUW1
RIOT_PLATFORM=euw1

# Config MLflow (optionnel)
MLFLOW_TRACKING_URI=./mlruns
"@ | Out-File -FilePath $EnvFile -Encoding UTF8
    Write-Host "  ✅ Fichier .env créé — PENSE À AJOUTER TA CLÉ API !" -ForegroundColor Green
} else {
    Write-Host "  ℹ️  Fichier .env existe déjà" -ForegroundColor Cyan
}

# --- Résumé ---
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  ✅ Installation terminée !" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Prochaines étapes :" -ForegroundColor White
Write-Host "  1. Éditer .env et ajouter ta clé API Riot" -ForegroundColor White
Write-Host "  2. Activer le venv : .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  3. Lancer les tests : pytest tests/ -v" -ForegroundColor White
Write-Host "  4. Consulter docs/PLAN.md pour la suite" -ForegroundColor White
Write-Host ""
