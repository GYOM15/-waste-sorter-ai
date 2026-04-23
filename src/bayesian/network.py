"""
Module : Bayesian Network (Reseau bayesien)
Responsable : Membre B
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

Interface contractuelle (NE PAS MODIFIER la signature des fonctions publiques) :
  infer_category(cnn_predictions: dict[str, float]) -> dict

Statut actuel : SQUELETTE — signatures a implementer par Membre B.

TODO (Membre B) :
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

    Applique le theoreme de Bayes pour convertir les scores du CNN
    (par objet) en probabilites par categorie de tri.

    Args:
        cnn_predictions : sortie de classify_image() — {classe: score}
                          les scores doivent sommer a ~1.0

    Returns:
        dict avec cles :
          "probabilities"  : dict[str, float] — {categorie: probabilite}
          "best_category"  : str   — categorie la plus probable
          "confidence"     : float — probabilite de la categorie choisie
          "is_ambiguous"   : bool  — True si confiance < 0.60

    TODO (Membre B) :
      1. Recuperer les 4 categories via get_categories()
      2. Construire la table de vraisemblance avec _build_likelihood_table()
      3. Calculer le posterior avec _compute_bayes()
      4. Identifier best_category et confidence
      5. Marquer is_ambiguous si confidence < 0.60
    """
    raise NotImplementedError(
        "TODO (Membre B) : implementer infer_category."
    )


# ==========================================================================
# HELPERS PRIVES — Construction de la vraisemblance et application de Bayes
# ==========================================================================
def _build_likelihood_table(
    categories: list[str],
    known_classes: list[str],
) -> np.ndarray:
    """
    Construit la table P(objet_CNN | categorie) avec numpy.

    Reference directe au labo 05 (partie B) :
      Comme p_positive_if_disease = P(test+ | malade),
      ici on construit P(CNN detecte classe i | vraie categorie = j).

    Etapes suggerees :
      1. Initialiser une matrice (n_classes x n_categories) avec un
         bruit de base, ex : table = np.full((n_classes, n_cats), 0.05)
      2. Pour chaque objet connu dans l'ontologie, placer une valeur
         haute (ex 0.80) sur la colonne de sa categorie (via get_rule)
      3. Normaliser chaque colonne pour que sum(table[:, j]) == 1.0

    Args:
        categories     : les 4 categories (recyclage, compost, dechet,
                         dangereux)
        known_classes  : liste des classes CNN predites

    Returns:
        np.ndarray de forme (n_classes, n_categories)

    TODO (Membre B) : construire la table de vraisemblance.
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

    Formule (partie B du labo 05) :
      p_disease_given_positive = (p_positive_if_disease * p_disease)
                                 / p_positif

    Adaptee a notre contexte :
      P(categorie | objet) = P(objet | categorie) * P(categorie)
                             / P(objet)

    Etapes suggerees :
      1. Prior uniforme : np.ones(len(categories)) / len(categories)
      2. Identifier la classe dominante du CNN et son index i
      3. Vraisemblance : likelihood_table[i]  # P(objet | categorie)
      4. Evidence : np.dot(likelihood, prior)  # P(objet)
      5. Posterior : (likelihood * prior) / evidence
      6. Retourner {cat: float(posterior[j]) for j, cat in ...}

    Args:
        cnn_predictions  : sortie du CNN — {classe: score}
        likelihood_table : matrice P(objet|categorie)
        categories       : liste des 4 categories
        known_classes    : liste des classes CNN

    Returns:
        dict[str, float] — {categorie: probabilite_posterior}

    TODO (Membre B) : appliquer le theoreme de Bayes.
    """
    raise NotImplementedError(
        "TODO (Membre B) : implementer _compute_bayes."
    )
