"""Charte graphique inspirée de Mistral pour le dashboard du projet.

Centralise les couleurs, le CSS Streamlit et le template Plotly pour que
toutes les pages et tous les plots partagent le même style (dégradé
jaune -> orange -> rouge, typographie épurée).
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# --- Palette Mistral -------------------------------------------------------
YELLOW = "#FFD800"
ORANGE = "#FA500F"
RED = "#E10500"
DARK = "#1A1A1A"
GREY = "#4A4A4A"  # Assombri pour un contraste lisible sur fond beige/blanc
TEXT = "#2E2E2E"  # Texte courant sur cartes claires
LIGHT_GREY = "#F5F0EB"
LIGHT_BG = "#FFF9F5"
WHITE = "#FFFFFF"

#: Ordre des couleurs pour les séries Plotly (cohérence entre les pages).
COLORWAY = [ORANGE, YELLOW, RED, DARK, "#FF9E5E", "#C9C9C9"]

#: Dégradé signature Mistral, réutilisable en CSS.
GRADIENT_CSS = f"linear-gradient(90deg, {YELLOW} 0%, {ORANGE} 50%, {RED} 100%)"


def apply_theme() -> None:
    """Injecte le CSS de la charte Mistral dans la page Streamlit courante."""
    st.markdown(
        f"""
        <style>
        /* Fond général chaud + texte foncé forcé (lisibilité sur beige,
           même si le système est en thème sombre) */
        [data-testid="stAppViewContainer"] {{
            background: {LIGHT_BG};
            color: {TEXT};
        }}
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stMarkdownContainer"] {{
            color: {TEXT};
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        /* Sidebar sombre : texte forcé en blanc. Les styles emotion de
           Streamlit sont plus spécifiques que les sélecteurs simples,
           d'où des sélecteurs renforcés + !important. */
        [data-testid="stSidebar"] {{
            background: {DARK};
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a,
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a span,
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a p,
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] span {{
            color: {WHITE} !important;
        }}
        /* Item de navigation actif : surbrillance orange Mistral */
        [data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {{
            background: rgba(250, 80, 15, 0.28) !important;
            border-radius: 8px;
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a {{
            color: {YELLOW} !important;
        }}
        /* Titres bien contrastés (sélecteurs renforcés pour gagner sur les
           styles emotion de Streamlit) */
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {{
            color: {DARK};
            font-weight: 700;
        }}
        /* Code inline aux couleurs Mistral, lisible sur fond clair */
        [data-testid="stMarkdownContainer"] code {{
            color: #B34700;
            background-color: #F5EDE6;
        }}
        /* Cartes de métriques */
        [data-testid="stMetric"] {{
            background: {WHITE};
            border: 1px solid #F0E4DA;
            border-top: 4px solid {ORANGE};
            border-radius: 10px;
            padding: 12px 16px;
            box-shadow: 0 2px 6px rgba(250, 80, 15, 0.06);
        }}
        [data-testid="stMetricValue"] {{
            color: {ORANGE};
        }}
        /* Texte courant et légendes bien lisibles sur fond clair */
        [data-testid="stCaptionContainer"] {{
            color: {TEXT};
        }}
        /* Blocs d'information */
        .mistral-card {{
            background: {WHITE};
            border: 1px solid #F0E4DA;
            border-left: 5px solid {ORANGE};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }}
        .mistral-card h4 {{
            margin: 0 0 6px 0;
            color: {DARK};
        }}
        .mistral-card p {{
            margin: 0;
            color: {TEXT};
        }}
        .gradient-text {{
            background: {GRADIENT_CSS};
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
        }}
        /* Boutons aux couleurs Mistral */
        [data-testid="stButton"] button {{
            background: {GRADIENT_CSS};
            color: {WHITE};
            border: none;
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plotly_template() -> go.layout.Template:
    """Construit le template Plotly aux couleurs Mistral.

    Returns:
        Template Plotly réutilisable par toutes les figures du dashboard.
    """
    return go.layout.Template(
        layout=go.Layout(
            font={"family": "Segoe UI, sans-serif", "color": DARK},
            colorway=COLORWAY,
            paper_bgcolor=WHITE,
            plot_bgcolor=WHITE,
            title={"font": {"size": 18, "color": DARK}},
            xaxis={"gridcolor": LIGHT_GREY, "zerolinecolor": LIGHT_GREY},
            yaxis={"gridcolor": LIGHT_GREY, "zerolinecolor": LIGHT_GREY},
            margin={"l": 40, "r": 20, "t": 60, "b": 40},
        )
    )


def style_fig(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Applique la charte Mistral à une figure Plotly.

    Args:
        fig: Figure Plotly à styliser.
        title: Titre optionnel de la figure.

    Returns:
        La figure stylée (modifiée en place).
    """
    fig.update_layout(template=plotly_template())
    if title is not None:
        fig.update_layout(title=title)
    return fig


def hero(title: str, subtitle: str) -> None:
    """Affiche un bandeau d'accueil aux couleurs Mistral.

    Args:
        title: Grand titre de la page.
        subtitle: Sous-titre descriptif.
    """
    st.markdown(
        f"""
        <div style="padding: 28px 32px; border-radius: 14px; margin-bottom: 24px;
                    background: {DARK}; border-left: 8px solid {ORANGE};">
            <div style="font-size: 2.2em; font-weight: 800;
                        background: {GRADIENT_CSS};
                        -webkit-background-clip: text; background-clip: text;
                        -webkit-text-fill-color: transparent;">
                {title}
            </div>
            <div style="color: {WHITE}; font-size: 1.05em; margin-top: 8px; opacity: 0.85;">
                {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    """Affiche une carte d'information stylée Mistral.

    Args:
        title: Titre de la carte.
        body: Contenu HTML de la carte.
    """
    st.markdown(
        f"""
        <div class="mistral-card">
            <h4>{title}</h4>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
