"""
Module : Interface utilisateur (Streamlit)

Interface web simple permettant a l'utilisateur de soumettre une
photo de dechet et d'obtenir une recommandation de tri.

Lancement :
  streamlit run src/app.py
"""

import tempfile

import streamlit as st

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

# -- Zone d'upload ----------------------------------------------------------
st.markdown("### 📷 Soumettez une photo de votre dechet")

uploaded_file = st.file_uploader(
    "Choisissez une image (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Prenez en photo l'objet que vous souhaitez trier.",
)

if uploaded_file is not None:
    # Afficher l'image soumise dans la colonne de gauche
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(
            uploaded_file,
            caption="Image soumise",
            use_container_width=True,
        )

    # Sauvegarder l'image dans un fichier temporaire pour le pipeline
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=f"_{uploaded_file.name}",
    ) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

else:
    # Etat initial — aucune image soumise
    st.info("👆 Uploadez une photo pour commencer.")

    st.markdown("### Exemples d'objets reconnus")
    examples = [
        ("♻️ Canette aluminium", "recyclage"),
        ("♻️ Bouteille plastique", "recyclage"),
        ("🌱 Restes alimentaires", "compost"),
        ("🗑️ Carton graisseux", "dechet"),
        ("⚠️ Pile", "dangereux"),
    ]
    cols = st.columns(len(examples))
    for col, (name, cat) in zip(cols, examples):
        with col:
            st.markdown(f"**{name}**")
            st.caption(cat)
