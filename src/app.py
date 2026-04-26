"""
Module : Interface utilisateur (Streamlit)

Interface web simple permettant a l'utilisateur de soumettre une
photo de dechet et d'obtenir une recommandation de tri.

Lancement :
  streamlit run src/app.py
"""

import streamlit as st  # noqa: F401

from src.decision_engine import (  # noqa: F401
    process,
    format_result,
    CATEGORY_ICONS,
    CATEGORY_COLORS,
)


# -- Configuration de la page -----------------------------------------------
st.set_page_config(
    page_title="Assistant de tri des dechets",
    page_icon="♻️",
    layout="centered",
)

# -- En-tete ----------------------------------------------------------------
st.title("♻️ Assistant IA de tri des dechets")
st.caption("INF8790 — CNN + Reseau bayesien + Ontologie")

# -- Sidebar ----------------------------------------------------------------
st.sidebar.markdown("**Technologies utilisees :**")
st.sidebar.markdown("- 🔍 CNN (MobileNetV2)")
st.sidebar.markdown("- ⚖️ Reseau bayesien")
st.sidebar.markdown("- 📚 Ontologie RDF")
