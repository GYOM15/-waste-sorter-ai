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