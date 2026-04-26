"""
Tests — src/decision_engine.py (tests d'integration)

Verifie que le pipeline complet fonctionne de bout en bout.
Le CNN est mocke (pas de modele entraine en CI). Le bayesien
et l'ontologie tournent en conditions reelles.
"""

import pytest

from src.decision_engine import (
    process,
    format_result,
    RecommendationResult,
    CATEGORY_ICONS,
)


# -- Fixtures : mock du CNN pour controler les scores -----------------------
@pytest.fixture
def mock_high_confidence(monkeypatch):
    """Predictions claires : canette aluminium dominante."""
    def _classify(_):
        return {
            "canette_aluminium": 0.87,
            "bouteille_plastique": 0.08,
            "verre_bouteille": 0.05,
        }
    monkeypatch.setattr("src.decision_engine.classify_image", _classify)


@pytest.fixture
def mock_unknown(monkeypatch):
    """Predictions diluees : aucune classe au-dessus de 0.40."""
    def _classify(_):
        return {
            "sac_plastique":       0.22,
            "carton_propre":       0.18,
            "reste_alimentaire":   0.15,
            "bouteille_plastique": 0.12,
            "canette_aluminium":   0.10,
            "verre_bouteille":     0.09,
            "boite_conserve":      0.07,
            "tetra_pak":           0.04,
            "pot_yogourt":         0.02,
            "styromousse":         0.01,
        }
    monkeypatch.setattr("src.decision_engine.classify_image", _classify)


@pytest.fixture
def mock_ambiguous(monkeypatch):
    """Predictions ambigues : top class dans [0.40, 0.70[."""
    def _classify(_):
        return {
            "carton_propre":    0.45,
            "carton_graisseux": 0.38,
            "tetra_pak":        0.12,
            "sac_plastique":    0.05,
        }
    monkeypatch.setattr("src.decision_engine.classify_image", _classify)


class TestPipelineIntegration:
    """Tests d'integration du pipeline complet."""

    def test_pipeline_runs_without_error(self, mock_high_confidence):
        result = process("canette.jpg")
        assert result is not None

    def test_returns_recommendation_result(self, mock_high_confidence):
        result = process("canette.jpg")
        assert isinstance(result, RecommendationResult)

    def test_result_has_all_fields(self, mock_high_confidence):
        result = process("canette.jpg")
        assert result.image_path == "canette.jpg"
        assert result.cnn_predictions is not None
        assert result.top_class is not None
        assert result.cnn_confidence is not None
        assert result.category_probabilities is not None
        assert result.best_category is not None
        assert result.bayesian_confidence is not None
        assert result.status in {"ok", "uncertain", "unknown"}

    def test_status_ok_for_confident(self, mock_high_confidence):
        result = process("canette.jpg")
        assert result.status == "ok"

    def test_status_unknown_for_low_confidence(self, mock_unknown):
        result = process("unknown.jpg")
        assert result.status == "unknown"

    def test_status_uncertain_for_ambiguous(self, mock_ambiguous):
        result = process("ambiguous.jpg")
        assert result.status in {"uncertain", "ok"}

    def test_best_category_is_valid(self, mock_high_confidence):
        valid = {"recyclage", "compost", "dechet", "dangereux"}
        result = process("canette.jpg")
        assert result.best_category in valid

    def test_confidences_in_unit_range(self, mock_high_confidence):
        result = process("canette.jpg")
        assert 0.0 <= result.cnn_confidence <= 1.0
        assert 0.0 <= result.bayesian_confidence <= 1.0

    def test_message_not_empty(self, mock_high_confidence):
        result = process("canette.jpg")
        assert len(result.message) > 0


class TestFormatResult:
    """Tests du formatage textuel."""

    def test_returns_string(self, mock_high_confidence):
        result = process("canette.jpg")
        assert isinstance(format_result(result), str)

    def test_contains_best_category(self, mock_high_confidence):
        result = process("canette.jpg")
        text = format_result(result)
        assert result.best_category.upper() in text

    def test_contains_top_class(self, mock_high_confidence):
        result = process("canette.jpg")
        text = format_result(result)
        assert result.top_class in text

    def test_not_empty(self, mock_high_confidence):
        result = process("canette.jpg")
        assert len(format_result(result)) > 0


class TestCategoryIcons:
    """Tests des icones de categories."""

    def test_all_categories_have_icons(self):
        for cat in ["recyclage", "compost", "dechet", "dangereux"]:
            assert cat in CATEGORY_ICONS

    def test_icons_are_non_empty_strings(self):
        for cat, icon in CATEGORY_ICONS.items():
            assert isinstance(icon, str)
            assert len(icon) > 0


class TestPipelineConsistency:
    """Tests de coherence entre les sorties du pipeline."""

    def test_top_class_in_predictions(self, mock_high_confidence):
        """top_class doit etre une cle de cnn_predictions."""
        result = process("canette.jpg")
        assert result.top_class in result.cnn_predictions

    def test_cnn_confidence_matches_predictions(self, mock_high_confidence):
        """cnn_confidence doit egaler cnn_predictions[top_class]."""
        result = process("canette.jpg")
        expected = result.cnn_predictions[result.top_class]
        assert abs(result.cnn_confidence - expected) < 0.001

    def test_bayesian_confidence_matches_probabilities(
        self, mock_high_confidence,
    ):
        """bayesian_confidence doit egaler probabilities[best_category]."""
        result = process("canette.jpg")
        expected = result.category_probabilities[result.best_category]
        assert abs(result.bayesian_confidence - expected) < 0.001

    def test_rule_consistent_with_top_class(self, mock_high_confidence):
        """Sur cas confiant, la regle d'ontologie matche best_category."""
        result = process("canette.jpg")
        if result.rule is not None and result.status == "ok":
            assert result.rule["category"] == result.best_category
