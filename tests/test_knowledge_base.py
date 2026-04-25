"""
Tests — knowledge_base.py

Vérifie que l'ontologie est bien structurée et que
les interfaces contractuelles sont respectées.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from ontology.knowledge_base import (
    get_rule,
    get_all_classes,
    get_prior_probabilities,
    get_categories,
    category_exists,
)


EXPECTED_CATEGORIES = {"recyclage", "compost", "dechet", "dangereux"}
REQUIRED_RULE_KEYS = {"material", "category", "advice", "source"}


class TestGetRule:
    """Tests de get_rule()."""

    def test_known_class_returns_dict(self):
        """Un objet connu doit retourner un dict."""
        rule = get_rule("canette_aluminium")
        assert rule is not None, "canette_aluminium doit être dans l'ontologie"
        assert isinstance(rule, dict)

    def test_unknown_class_returns_none(self):
        """Un objet inconnu doit retourner None."""
        rule = get_rule("objet_inexistant_xyz")
        assert rule is None

    def test_rule_has_required_keys(self):
        """Chaque règle doit avoir les clés : material, category, advice, source."""
        classes = get_all_classes()
        for cls in classes:
            rule = get_rule(cls)
            assert rule is not None, f"get_rule('{cls}') ne doit pas être None"
            missing = REQUIRED_RULE_KEYS - set(rule.keys())
            assert not missing, f"Règle de '{cls}' manque les clés : {missing}"

    def test_rule_category_is_valid(self):
        """La catégorie dans chaque règle doit être l'une des 4 catégories valides."""
        for cls in get_all_classes():
            rule = get_rule(cls)
            assert rule["category"] in EXPECTED_CATEGORIES, (
                f"Catégorie '{rule['category']}' de '{cls}' invalide. "
                f"Valeurs acceptées : {EXPECTED_CATEGORIES}"
            )

    def test_rule_values_are_non_empty_strings(self):
        """Toutes les valeurs de règle doivent être des strings non vides."""
        for cls in get_all_classes():
            rule = get_rule(cls)
            for key in REQUIRED_RULE_KEYS:
                val = rule.get(key, "")
                assert isinstance(val, str) and len(val) > 0, (
                    f"Règle de '{cls}' → clé '{key}' est vide ou non-string"
                )

    def test_pile_is_dangerous(self):
        """La pile doit être catégorisée comme dangereuse."""
        rule = get_rule("pile")
        assert rule is not None, "pile doit être dans l'ontologie"
        assert rule["category"] == "dangereux"

    def test_reste_alimentaire_is_compost(self):
        """Les restes alimentaires doivent aller au compost."""
        rule = get_rule("reste_alimentaire")
        assert rule is not None
        assert rule["category"] == "compost"


class TestGetAllClasses:
    """Tests de get_all_classes()."""

    def test_returns_list(self):
        assert isinstance(get_all_classes(), list)

    def test_not_empty(self):
        assert len(get_all_classes()) > 0

    def test_all_elements_are_strings(self):
        for cls in get_all_classes():
            assert isinstance(cls, str)

    def test_minimum_10_classes(self):
        """L'ontologie doit contenir au moins 10 objets (MVP = 15-20)."""
        assert len(get_all_classes()) >= 10, (
            f"Seulement {len(get_all_classes())} classes — minimum 10 pour le MVP"
        )


class TestGetPriorProbabilities:
    """Tests de get_prior_probabilities()."""

    def test_returns_dict(self):
        priors = get_prior_probabilities("canette_aluminium")
        assert isinstance(priors, dict)

    def test_covers_all_categories(self):
        """Les priors doivent couvrir les 4 catégories."""
        priors = get_prior_probabilities("canette_aluminium")
        for cat in EXPECTED_CATEGORIES:
            assert cat in priors, f"Catégorie '{cat}' manquante dans les priors"

    def test_values_between_0_and_1(self):
        for cls in get_all_classes():
            priors = get_prior_probabilities(cls)
            for cat, prob in priors.items():
                assert 0.0 <= prob <= 1.0, (
                    f"Prior de '{cls}' → '{cat}' = {prob} hors [0,1]"
                )

    def test_priors_sum_to_1(self):
        """Les priors doivent sommer à 1.0 (±0.01 pour les erreurs float)."""
        for cls in get_all_classes():
            priors = get_prior_probabilities(cls)
            total = sum(priors.values())
            assert abs(total - 1.0) < 0.01, (
                f"Priors de '{cls}' somment à {total}, attendu 1.0"
            )

    def test_unknown_class_returns_default(self):
        """Une classe inconnue doit retourner des priors par défaut (non None)."""
        priors = get_prior_probabilities("classe_inconnue_xyz")
        assert priors is not None
        assert isinstance(priors, dict)
        assert len(priors) > 0


class TestGetCategories:
    """Tests de get_categories()."""

    def test_returns_4_categories(self):
        cats = get_categories()
        assert len(cats) == 4, f"Doit avoir 4 catégories, got {len(cats)}"

    def test_contains_expected_categories(self):
        cats = set(get_categories())
        assert cats == EXPECTED_CATEGORIES

    def test_category_exists_valid(self):
        for cat in EXPECTED_CATEGORIES:
            assert category_exists(cat)

    def test_category_exists_invalid(self):
        assert not category_exists("poubelle_violette")
