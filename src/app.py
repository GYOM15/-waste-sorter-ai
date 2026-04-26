"""
Module : Interface utilisateur (Streamlit)

Interface web simple permettant a l'utilisateur de soumettre une
photo de dechet et d'obtenir une recommandation de tri.

Lancement :
  streamlit run src/app.py
"""

import os
import tempfile

import pandas as pd
import streamlit as st

from src.decision_engine import (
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

    try:
        with st.spinner("Analyse en cours..."):
            try:
                result = process(tmp_path)
            except Exception as exc:
                st.error(f"Erreur lors de l'analyse : {exc}")
                st.stop()

        # -- Affichage du resultat ---------------------------------------
        with col2:
            icon = CATEGORY_ICONS.get(result.best_category, "?")
            color = CATEGORY_COLORS.get(result.best_category, "#888780")

            if result.status == "unknown":
                st.error("Objet non reconnu")
                st.warning(result.message)

            elif result.status == "uncertain":
                st.warning(f"{icon} Resultat incertain")
                top_two = sorted(
                    result.category_probabilities.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )[:2]
                for cat, prob in top_two:
                    cat_icon = CATEGORY_ICONS.get(cat, "")
                    st.write(f"{cat_icon} **{cat}** : {prob:.0%}")
                st.info(result.message)

            else:
                # Cas confiant : bandeau colore avec la categorie
                st.markdown(
                    f"""
                    <div style='
                        background: {color}18;
                        border: 2px solid {color};
                        border-radius: 12px;
                        padding: 16px 20px;
                        text-align: center;
                    '>
                        <div style='font-size: 2.5rem;'>{icon}</div>
                        <div style='font-size: 1.4rem; font-weight: 600; color: {color};'>
                            {result.best_category.upper()}
                        </div>
                        <div style='font-size: 0.85rem; color: #888;'>
                            Confiance : {result.bayesian_confidence:.0%}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("")

                if result.advice:
                    st.info(f"💡 {result.advice}")
                if result.material:
                    st.caption(f"Matiere : {result.material}")
                if result.source:
                    st.caption(f"Source : {result.source}")

        # -- Panneau de debogage (developpement) -------------------------
        with st.expander("🔬 Details techniques"):
            df = pd.DataFrame(
                list(result.category_probabilities.items()),
                columns=["Categorie", "Probabilite"],
            ).sort_values("Probabilite", ascending=False)
            st.bar_chart(df.set_index("Categorie"))

            st.markdown("**Predictions CNN (top 5) :**")
            for cls, score in sorted(
                result.cnn_predictions.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:5]:
                st.progress(score, text=f"{cls} : {score:.1%}")

            st.markdown("**Probabilites bayesiennes :**")
            for cat, prob in sorted(
                result.category_probabilities.items(),
                key=lambda x: x[1],
                reverse=True,
            ):
                cat_icon = CATEGORY_ICONS.get(cat, "")
                st.progress(prob, text=f"{cat_icon} {cat} : {prob:.1%}")

            st.code(format_result(result))

    finally:
        # Nettoyage du fichier temporaire
        os.unlink(tmp_path)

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
