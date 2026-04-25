"""
Tests — src/bayesian/network.py
Responsable des tests : HOUNAKEY-AKAKPO Kokou Edem Antony

Verifie que l'inference bayesienne respecte
l'interface contractuelle et produit des resultats coherents.
"""

import pytest

from src.bayesian.network import infer_category
from src.ontology.knowledge_base import get_categories


VALID_CATEGORIES = set(get_categories())


# -- Fixtures : donnees de test ----------------------------------------------
@pytest.fixture
def high_confidence_preds():
    """Predictions CNN avec haute confiance pour une canette."""
    return {
        "canette_aluminium": 0.87,
        "bouteille_plastique": 0.08,
        "verre_bouteille": 0.05,
    }


@pytest.fixture
def ambiguous_preds():
    """Predictions CNN ambigues avec deux classes proches."""
    return {
        "carton_propre": 0.45,
        "carton_graisseux": 0.38,
        "tetra_pak": 0.17,
    }


@pytest.fixture
def dangerous_preds():
    """Predictions CNN avec objet dangereux dominant."""
    return {
        "pile": 0.80,
        "capsule_cafe": 0.12,
        "sac_plastique": 0.08,
    }


@pytest.fixture
def uniform_preds():
    """Predictions uniformes pour un cas limite."""
    classes = [
        "canette_aluminium",
        "bouteille_plastique",
        "carton_propre",
        "verre_bouteille",
    ]

    return {class_name: 0.25 for class_name in classes}


class TestInferCategoryStructure:
    """Tests de structure du resultat de infer_category()."""

    def test_returns_dict(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert isinstance(result, dict)

    def test_has_required_keys(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)
        required_keys = {
            "probabilities",
            "best_category",
            "confidence",
            "is_ambiguous",
        }
        missing = required_keys - set(result.keys())

        assert not missing, f"Cles manquantes : {missing}"

    def test_probabilities_is_dict(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert isinstance(result["probabilities"], dict)

    def test_best_category_is_string(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert isinstance(result["best_category"], str)

    def test_confidence_is_float(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert isinstance(result["confidence"], float)

    def test_is_ambiguous_is_bool(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert isinstance(result["is_ambiguous"], bool)