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

from src.cnn.classifier import (
    classify_image,
    get_top_prediction,
    is_uncertain,
    is_unknown,
)
from src.bayesian.network import infer_category
from src.ontology.knowledge_base import get_rule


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

    Enchaine les trois modules dans l'ordre :
      1. CNN -> dict des scores par classe
      2. Bayesien -> distribution sur les categories de tri
      3. Ontologie -> regle, conseil et source pour la classe top

    Le statut final ("ok" | "uncertain" | "unknown") depend des seuils
    de confiance du CNN et de l'ambiguite signalee par le bayesien.
    """
    # -- Etape 1 : Classification CNN -------------------------------------
    cnn_preds = classify_image(image_path)
    top_class, cnn_conf = get_top_prediction(cnn_preds)

    # -- Etape 2 : Inference bayesienne -----------------------------------
    bayes_result = infer_category(cnn_preds)

    # -- Etape 3 : Consultation de l'ontologie ----------------------------
    rule = get_rule(top_class)

    # -- Etape 4 : Construction du resultat -------------------------------
    result = RecommendationResult(
        image_path=image_path,
        cnn_predictions=cnn_preds,
        top_class=top_class,
        cnn_confidence=round(cnn_conf, 4),
        category_probabilities=bayes_result["probabilities"],
        best_category=bayes_result["best_category"],
        bayesian_confidence=bayes_result["confidence"],
        rule=rule,
    )

    # -- Etape 5 : Enrichissement selon le statut -------------------------
    if is_unknown(cnn_preds):
        result.status = "unknown"
        result.message = (
            "Objet non reconnu. Confiance trop faible pour une "
            "recommandation fiable. Consultez le guide de tri "
            "de votre municipalite."
        )
    elif is_uncertain(cnn_preds) or bayes_result["is_ambiguous"]:
        result.status = "uncertain"
        result.message = (
            f"Identification incertaine. Categorie probable : "
            f"{result.best_category} — verifiez visuellement."
        )
        if rule:
            result.advice = rule.get("advice", "")
            result.material = rule.get("material", "")
            result.source = rule.get("source", "")
    else:
        result.status = "ok"
        result.message = "Categorie identifiee avec confiance."
        if rule:
            result.advice = rule.get("advice", "")
            result.material = rule.get("material", "")
            result.source = rule.get("source", "")

    return result


def format_result(result: RecommendationResult) -> str:
    """
    Formate un RecommendationResult en texte lisible (debug / console).

    Compose un texte multi-lignes avec icone, classe detectee,
    categorie finale, confiances, message, conseil et source.
    """
    icon = CATEGORY_ICONS.get(result.best_category, "?")
    lines = [
        "Resultat de tri",
        "-" * 40,
        f"Objet detecte  : {result.top_class} "
        f"({result.cnn_confidence:.0%})",
        f"Categorie      : {icon} {result.best_category.upper()} "
        f"({result.bayesian_confidence:.0%})",
        f"Statut         : {result.status}",
        f"Message        : {result.message}",
    ]
    if result.advice:
        lines.append(f"Conseil        : {result.advice}")
    if result.source:
        lines.append(f"Source         : {result.source}")
    return "\n".join(lines)
