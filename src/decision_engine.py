"""
Module : Decision Engine (Moteur de decision)
Responsable : Membre D
Technologie : Integration — orchestration du pipeline complet

Role dans le pipeline :
  Orchestre les trois modules (CNN, Bayesien, Ontologie) pour produire
  une recommandation finale structuree a partir d'une image.

  Flux :
    image -> CNN -> predictions -> Bayesien -> categorie + confiance
                                             -> Ontologie -> regle + conseil
                                                           -> Reponse finale

Interface contractuelle (utilisee par app.py) :
  process(image_path: str) -> RecommendationResult

Statut actuel : SQUELETTE — signatures a implementer par Membre D.

TODO (Membre D) :
  1. Implementer process() une fois les modules A/B/C termines
  2. Implementer format_result() pour l'affichage console/debug
  3. Ajouter la gestion des erreurs (image corrompue, fichier manquant)
"""

from __future__ import annotations

from dataclasses import dataclass

from src.cnn.classifier import (  # noqa: F401
    classify_image,
    get_top_prediction,
    is_confident,
    is_uncertain,
    is_unknown,
)
from src.bayesian.network import infer_category  # noqa: F401
from src.ontology.knowledge_base import get_rule  # noqa: F401


# ==========================================================================
# CONSTANTES D'AFFICHAGE (utilisees par app.py)
# ==========================================================================
CATEGORY_ICONS: dict[str, str] = {
    "recyclage": "♻️",
    "compost":   "🌱",
    "dechet":    "🗑️",
    "dangereux": "⚠️",
}

CATEGORY_COLORS: dict[str, str] = {
    "recyclage": "#0F6E56",
    "compost":   "#639922",
    "dechet":    "#888780",
    "dangereux": "#D85A30",
}


# ==========================================================================
# STRUCTURE DE RESULTAT
# ==========================================================================
@dataclass
class RecommendationResult:
    """
    Resultat complet du pipeline pour une image soumise.
    Utilise par app.py pour l'affichage Streamlit.
    """
    # Identite de l'image
    image_path: str

    # Sortie CNN
    cnn_predictions: dict[str, float]
    top_class: str
    cnn_confidence: float

    # Sortie Bayesien
    category_probabilities: dict[str, float]
    best_category: str
    bayesian_confidence: float

    # Sortie Ontologie
    rule: dict | None           # None si l'objet est inconnu
    advice: str = ""
    material: str = ""
    source: str = ""

    # Statut global
    status: str = "ok"          # "ok" | "uncertain" | "unknown"
    message: str = ""           # Message affiche a l'utilisateur


# ==========================================================================
# PIPELINE PRINCIPAL
# ==========================================================================
def process(image_path: str) -> RecommendationResult:
    """
    Orchestre le pipeline complet : image -> recommandation de tri.

    TODO (Membre D) : enchainer classify_image -> infer_category ->
    get_rule, remplir un RecommendationResult, et determiner le status
    (ok / uncertain / unknown) selon les seuils CNN et l'ambiguite
    bayesienne.
    """
    raise NotImplementedError(
        "TODO (Membre D) : implementer process."
    )


def format_result(result: RecommendationResult) -> str:
    """
    Formate un RecommendationResult en texte lisible (debug / console).

    TODO (Membre D) : composer un texte multi-lignes avec icone, classe
    detectee, categorie finale, confiances, message, conseil et source.
    """
    raise NotImplementedError(
        "TODO (Membre D) : implementer format_result."
    )
