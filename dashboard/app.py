"""Point d'entrée du dashboard LoL Match Predictor.

Lancement (depuis la racine du repo) :
    streamlit run dashboard/app.py

La navigation latérale permet de se déplacer entre les pages (vue d'ensemble,
données, features, modèles, comparaison). Toutes les pages partagent la
charte graphique Mistral définie dans dashboard/theme.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Rend le repo importable (dashboard.*, src.*) quelle que soit la façon
# dont Streamlit configure sys.path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="LoL Match Predictor",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("pages/01_vue_ensemble.py", title="Vue d'ensemble", icon="🏠", default=True),
    st.Page("pages/02_donnees.py", title="Données", icon="📊"),
    st.Page("pages/03_features.py", title="Features", icon="🛠️"),
    st.Page("pages/04_xgboost.py", title="Baseline XGBoost", icon="🌳"),
    st.Page("pages/05_jev.py", title="Modèle JEV", icon="🧠"),
    st.Page("pages/06_comparaison.py", title="Comparaison", icon="⚖️"),
    st.Page("pages/07_scripts.py", title="Scripts", icon="⚙️"),
    st.Page("pages/08_scraping.py", title="Scraping", icon="🕷️"),
    st.Page("pages/09_dapt.py", title="DAPT", icon="🎓"),
]

st.navigation(PAGES).run()
