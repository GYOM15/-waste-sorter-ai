"""
Tests — src/decision_engine.py (tests d'integration)
Responsable : Membre D

TODO (Membre D) : ecrire les tests d'integration couvrant :
  - process : pipeline complet sans exception, retourne un
    RecommendationResult avec tous les champs renseignes
  - process : status correct selon les seuils ("ok" / "uncertain" /
    "unknown")
  - process : best_category dans les 4 categories valides
  - process : coherence des champs (top_class dans cnn_predictions,
    bayesian_confidence == probabilites[best_category], etc.)
  - format_result : retourne une string non vide contenant la categorie
  - CATEGORY_ICONS : couvre les 4 categories
"""
