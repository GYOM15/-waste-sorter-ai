"""
Tests — src/bayesian/network.py
Responsable des tests : HOUNAKEY-AKAKPO Kokou Edem Antony (HOUK67320000)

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


class TestInferCategoryProbabilities:
    """Tests sur les probabilites retournees."""

    def test_probs_cover_all_categories(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        for category in VALID_CATEGORIES:
            assert category in result["probabilities"], (
                f"Categorie '{category}' manquante"
            )

    def test_probs_between_0_and_1(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        for category, probability in result["probabilities"].items():
            assert 0.0 <= probability <= 1.0, (
                f"P({category}) = {probability} hors [0, 1]"
            )

    def test_probs_sum_to_1(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)
        total = sum(result["probabilities"].values())

        assert abs(total - 1.0) < 0.02, (
            f"Somme des probabilites = {total}"
        )

    def test_best_category_matches_max_prob(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)
        expected_best = max(
            result["probabilities"],
            key=result["probabilities"].get,
        )

        assert result["best_category"] == expected_best

    def test_confidence_matches_best_prob(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)
        expected_confidence = result["probabilities"][
            result["best_category"]
        ]

        assert abs(result["confidence"] - expected_confidence) < 0.001

    def test_best_category_is_valid(self, high_confidence_preds):
        result = infer_category(high_confidence_preds)

        assert result["best_category"] in VALID_CATEGORIES


class TestInferCategorySemantics:
    """Tests semantiques : le reseau produit des resultats coherents."""

    def test_canette_leads_to_recyclage(self, high_confidence_preds):
        """Une canette avec haute confiance doit mener au recyclage."""
        result = infer_category(high_confidence_preds)

        assert result["best_category"] == "recyclage", (
            "Une canette doit mener a recyclage, "
            f"got '{result['best_category']}'"
        )

    def test_pile_leads_to_dangereux(self, dangerous_preds):
        """Une pile avec haute confiance doit mener a dangereux."""
        result = infer_category(dangerous_preds)

        assert result["best_category"] == "dangereux", (
            "Une pile doit mener a dangereux, "
            f"got '{result['best_category']}'"
        )

    def test_ambiguous_triggers_low_confidence(self, ambiguous_preds):
        """Des predictions ambigues doivent garder une confiance limitee."""
        result = infer_category(ambiguous_preds)

        assert result["confidence"] < 1.0, (
            "Confiance doit etre < 1.0 sur cas ambigu"
        )

    def test_uniform_preds_returns_valid_result(self, uniform_preds):
        """Des predictions uniformes ne doivent pas lever d'exception."""
        result = infer_category(uniform_preds)

        assert result["best_category"] in VALID_CATEGORIES

    def test_high_confidence_not_ambiguous(self, high_confidence_preds):
        """Des predictions haute confiance ne doivent pas etre ambigues."""
        result = infer_category(high_confidence_preds)

        assert not result["is_ambiguous"], (
            "Predictions haute confiance ne doivent pas etre ambigues"
        )
