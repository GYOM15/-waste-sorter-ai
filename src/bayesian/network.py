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

    likelihood_table = _build_likelihood_table(
        categories,
        known_classes,
    )

    probs = _compute_bayes(
        cnn_predictions,
        likelihood_table,
        categories,
        known_classes,
    )

    best_category = max(probs, key=probs.get)
    confidence = probs[best_category]

    return {
        "probabilities": probs,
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
    Construit la table P(objet_CNN | categorie) style labo 05 partie B.

    La matrice est initialisee avec un bruit de base de 0.05.
    Une valeur haute de 0.80 est placee sur la categorie de chaque
    objet connu via get_rule, puis chaque colonne est normalisee.
    """
    n_classes = len(known_classes)
    n_categories = len(categories)

    table = np.full((n_classes, n_categories), 0.05)

    for i, cls in enumerate(known_classes):
        rule = get_rule(cls)

        if rule:
            category = rule["category"]

            if category in categories:
                j = categories.index(category)
                table[i][j] = 0.80

    column_sums = table.sum(axis=0, keepdims=True)
    column_sums[column_sums == 0] = 1.0

    table = table / column_sums

    return table


def _compute_bayes(
    cnn_predictions: dict[str, float],
    likelihood_table: np.ndarray,
    categories: list[str],
    known_classes: list[str],
) -> dict[str, float]:
    """
    Applique le theoreme de Bayes avec numpy.

    Le prior est uniforme. La vraisemblance vient de likelihood_table[i],
    l'evidence est calculee avec np.dot, puis le posterior est calcule
    avec (likelihood * prior) / evidence.
    """
    if not cnn_predictions:
        prior = np.ones(len(categories)) / len(categories)

        return {
            cat: float(prior[j])
            for j, cat in enumerate(categories)
        }

    top_class = max(cnn_predictions, key=cnn_predictions.get)

    if top_class in known_classes:
        i = known_classes.index(top_class)
    else:
        i = 0

    prior = np.ones(len(categories)) / len(categories)

    p_positive_if_category = likelihood_table[i]
    p_positive = np.dot(p_positive_if_category, prior)
    posterior = (p_positive_if_category * prior) / p_positive

    return {
        cat: float(posterior[j])
        for j, cat in enumerate(categories)
    }
