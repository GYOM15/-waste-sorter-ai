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
