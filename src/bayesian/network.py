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
