"""Helper pour les pages du dashboard pas encore implémentées."""

from __future__ import annotations

import streamlit as st

from dashboard.theme import apply_theme, hero


def render_placeholder(title: str, subtitle: str, planned: list[str]) -> None:
    """Affiche une page « à venir » cohérente avec la charte Mistral.

    Args:
        title: Titre de la page.
        subtitle: Sous-titre descriptif.
        planned: Liste des contenus prévus pour cette page.
    """
    apply_theme()
    hero(title, subtitle)
    st.info("🚧 Cette page est en construction. Contenu prévu :")
    for item in planned:
        st.markdown(f"- {item}")
