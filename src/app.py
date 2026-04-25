"""
Module : Interface utilisateur (Streamlit)
Responsable : Membre D
Technologie : Streamlit

Role :
  Interface web simple permettant a l'utilisateur de soumettre
  une photo de dechet et d'obtenir une recommandation de tri.

Lancement :
  streamlit run src/app.py

Statut actuel : SQUELETTE — a implementer par Membre D.

TODO (Membre D) :
  1. Configurer la page (titre, icone, layout) avec st.set_page_config
  2. Ajouter le file uploader (st.file_uploader, types jpg/jpeg/png)
  3. Sauvegarder l'image temporairement (tempfile.NamedTemporaryFile)
  4. Appeler decision_engine.process(image_path)
  5. Afficher le resultat selon le status :
       - "ok"        : categorie + conseil + source (CATEGORY_COLORS)
       - "uncertain" : top 2 categories avec leurs probabilites
       - "unknown"   : message d'erreur, suggerer une autre photo
  6. Ajouter un panneau de debug (st.expander) avec les graphiques
     de probabilites bayesiennes et les scores CNN
"""

import streamlit as st  # noqa: F401

from src.decision_engine import (  # noqa: F401
    process,
    format_result,
    CATEGORY_ICONS,
    CATEGORY_COLORS,
)
