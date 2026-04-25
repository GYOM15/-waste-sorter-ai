"""
Module : Bayesian Network (Reseau bayesien)
Responsable : HOUNAKEY-AKAKPO Kokou Edem Antony
Code permanent : HOUK67320000
Technologie : Raisonnement sous incertitude — Semaine 4

Approche : Theoreme de Bayes applique manuellement avec numpy,
selon l'approche du labo 05 du cours (pas de bibliotheque externe).

Principe (identique au labo 05 — exemple medical) :
  P(categorie | objet_CNN) = P(objet_CNN | categorie) x P(categorie) / P(objet_CNN)
  ou :
    P(categorie)           = prior issu de l'ontologie (knowledge_base)
    P(objet_CNN|categorie) = vraisemblance — probabilite que le CNN detecte
                             cet objet si la vraie categorie est celle-la
    P(objet_CNN)           = evidence — probabilite marginale (denominateur
                             de Bayes)

  1. Implementer _build_likelihood_table() — table P(objet|categorie)
  2. Implementer _compute_bayes() — theoreme de Bayes complet
  3. Implementer infer_category() — orchestration + detection d'ambiguite
"""

from __future__ import annotations

import numpy as np

from src.ontology.knowledge_base import (  # noqa: F401
    get_categories,
    get_prior_probabilities,
    get_rule,
)


# ==========================================================================
# INTERFACE PUBLIQUE — utilisee par decision_engine.py
# ==========================================================================
def infer_category(cnn_predictions: dict[str, float]) -> dict:
    """
    Inference bayesienne : P(categorie | predictions CNN).

    Retourne {probabilities, best_category, confidence, is_ambiguous}.
    is_ambiguous = True si confidence < 0.60.
    """
    categories = get_categories()
    known_classes = list(cnn_predictions.keys())

    if not categories:
        return {
            "probabilities": {},
            "best_category": None,
            "confidence": 0.0,
            "is_ambiguous": True,
        }

    if not known_classes:
        uniform_probability = 1.0 / len(categories)
        probabilities = {
            category: uniform_probability for category in categories
        }
    else:
        likelihood_table = _build_likelihood_table(categories, known_classes)
        probabilities = _compute_bayes(
            cnn_predictions,
            likelihood_table,
            categories,
            known_classes,
        )

    best_category = max(probabilities, key=probabilities.get)
    confidence = probabilities[best_category]

    return {
        "probabilities": probabilities,
        "best_category": best_category,
        "confidence": round(confidence, 4),
        "is_ambiguous": confidence < 0.60,
    }


# ==========================================================================
# HELPERS PRIVES — Construction de la vraisemblance et application de Bayes
# ==========================================================================
def _build_likelihood_table(
    categories: list[str],
    known_classes: list[str],
) -> np.ndarray:
    """
    Construit la table P(objet_CNN | categorie) (style labo 05 partie B).

    TODO (Membre B) : matrice (n_classes x n_cats) initialisee a 0.05,
    valeur haute (0.80) sur la categorie de chaque objet connu (via
    get_rule), puis normalisation par colonne.
    """
    raise NotImplementedError(
        "TODO (Membre B) : implementer _build_likelihood_table."
    )


def _compute_bayes(
    cnn_predictions: dict[str, float],
    likelihood_table: np.ndarray,
    categories: list[str],
    known_classes: list[str],
) -> dict[str, float]:
    """
    Applique le theoreme de Bayes (numpy pur, style labo 05).

    TODO (Membre B) : prior uniforme, vraisemblance depuis likelihood_
    table[i], evidence via np.dot, posterior = (likelihood * prior) /
    evidence.
    """
    raise NotImplementedError(
        "TODO (Membre B) : implementer _compute_bayes."
    )
