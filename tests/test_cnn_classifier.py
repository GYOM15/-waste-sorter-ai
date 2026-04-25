"""
Tests — src/cnn/classifier.py

TODO (Membre A) : ecrire les tests unitaires couvrant :
  - classify_image (structure du dict retourne, somme a ~1.0, cles string)
  - get_top_prediction (tuple, score max)
  - is_confident / is_uncertain / is_unknown (mutuellement exclusifs,
    alignes avec les seuils THRESHOLD_CONFIDENT / THRESHOLD_UNCERTAIN)
  - KNOWN_CLASSES (non vide, strings)
"""

import pytest
from pathlib import Path

from src.cnn.classifier import (
    get_top_prediction,
    is_confident,
    is_uncertain,
    is_unknown,
    KNOWN_CLASSES,
    THRESHOLD_CONFIDENT,
    THRESHOLD_UNCERTAIN,
    IMG_SIZE,
)

class TestKnownClasses:
    """Tests de la liste de classes connues."""

    def test_known_classes_not_empty(self):
        """La liste de classes ne doit pas etre vide."""
        assert len(KNOWN_CLASSES) > 0

    def test_known_classes_are_strings(self):
        """Chaque classe doit etre une chaine de caracteres."""
        for cls in KNOWN_CLASSES:
            assert isinstance(cls, str)

class TestConfig:
    """Tests des constantes de configuration."""

    def test_img_size(self):
        """IMG_SIZE doit etre (224, 224) — standard MobileNetV2."""
        assert IMG_SIZE == (224, 224)

    def test_threshold_order(self):
        """THRESHOLD_UNCERTAIN doit etre inferieur a THRESHOLD_CONFIDENT."""
        assert THRESHOLD_UNCERTAIN < THRESHOLD_CONFIDENT

    def test_thresholds_in_unit_interval(self):
        """Les deux seuils doivent etre entre 0 et 1."""
        assert 0.0 < THRESHOLD_UNCERTAIN < 1.0
        assert 0.0 < THRESHOLD_CONFIDENT < 1.0

class TestGetTopPrediction:
    """Tests de get_top_prediction()."""

    def test_returns_tuple(self):
        """La fonction doit retourner un tuple de 2 elements."""
        preds = {"pile": 0.89, "canette_aluminium": 0.11}
        result = get_top_prediction(preds)
        assert isinstance(result, tuple) and len(result) == 2

    def test_top_has_highest_score(self):
        """Le score retourne doit etre le maximum du dict."""
        preds = {"pile": 0.89, "canette_aluminium": 0.11}
        _, top_score = get_top_prediction(preds)
        assert top_score == max(preds.values())

    def test_top_class_is_string(self):
        """La classe retournee doit etre une chaine de caracteres."""
        preds = {"pile": 0.89, "canette_aluminium": 0.11}
        top_class, _ = get_top_prediction(preds)
        assert isinstance(top_class, str)

    def test_top_class_is_key_of_predictions(self):
        """La classe top doit exister dans le dict de predictions."""
        preds = {"pile": 0.89, "canette_aluminium": 0.11}
        top_class, _ = get_top_prediction(preds)
        assert top_class in preds

class TestIsConfident:
    """Tests de is_confident()."""

    def test_high_score_is_confident(self):
        """Un score au dessus du seuil doit etre confident."""
        preds = {"pile": 0.90, "canette_aluminium": 0.10}
        assert is_confident(preds)

    def test_score_at_threshold_is_confident(self):
        """Un score exactement egal au seuil doit etre confident."""
        preds = {"pile": THRESHOLD_CONFIDENT,
                 "canette_aluminium": round(1.0 - THRESHOLD_CONFIDENT, 4)}
        assert is_confident(preds)

    def test_low_score_is_not_confident(self):
        """Un score en dessous du seuil ne doit pas etre confident."""
        preds = {"pile": 0.50, "canette_aluminium": 0.50}
        assert not is_confident(preds)

class TestIsUncertain:
    """Tests de is_uncertain()."""

    def test_middle_score_is_uncertain(self):
        """Un score entre les deux seuils doit etre uncertain."""
        preds = {"pile": 0.55, "canette_aluminium": 0.45}
        assert is_uncertain(preds)

    def test_score_at_uncertain_threshold_is_uncertain(self):
        """Un score exactement egal a THRESHOLD_UNCERTAIN doit etre uncertain."""
        preds = {"pile": THRESHOLD_UNCERTAIN,
                 "canette_aluminium": round(1.0 - THRESHOLD_UNCERTAIN, 4)}
        assert is_uncertain(preds)

    def test_high_score_is_not_uncertain(self):
        """Un score confident ne doit pas etre uncertain."""
        preds = {"pile": 0.90, "canette_aluminium": 0.10}
        assert not is_uncertain(preds)

    def test_low_score_is_not_uncertain(self):
        """Un score trop bas ne doit pas etre uncertain."""
        preds = {"pile": 0.20, "canette_aluminium": 0.80}
        assert not is_uncertain(preds)

class TestIsUnknown:
    """Tests de is_unknown()."""

    def test_low_score_is_unknown(self):
        """Un score en dessous du seuil doit etre unknown."""
        preds = {"pile": 0.35, "canette_aluminium": 0.30,
                 "carton_propre": 0.20, "reste_alimentaire": 0.15}
        assert is_unknown(preds)

    def test_high_score_is_not_unknown(self):
        """Un score confident ne doit pas etre unknown."""
        preds = {"pile": 0.90, "canette_aluminium": 0.10}
        assert not is_unknown(preds)

    def test_flags_are_mutually_exclusive(self):
        """Un seul flag doit etre True a la fois."""
        for preds in [
            {"pile": 0.90, "canette_aluminium": 0.10},
            {"pile": 0.55, "canette_aluminium": 0.45},
            {"pile": 0.20, "canette_aluminium": 0.80},
        ]:
            flags = [is_confident(preds), is_uncertain(preds), is_unknown(preds)]
            assert sum(flags) == 1, f"Exactement 1 flag doit etre True, got {flags}"

# Ces tests necessitent torch ET le modele entraine.
# Ils sont sautes automatiquement en CI ou torch n'est pas installe.
_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "model" / "waste_classifier.pt"
)


def _torch_and_model_available() -> bool:
    """Verifie que torch et le modele sont tous les deux disponibles."""
    try:
        import torch  # noqa: F401
        return _MODEL_PATH.exists()
    except ImportError:
        return False


_model_available = pytest.mark.skipif(
    not _torch_and_model_available(),
    reason="torch ou modele entraine non disponible"
)


class TestClassifyImageReal:
    """Tests de classify_image() avec le vrai modele."""

    @_model_available
    def test_returns_dict(self):
        """classify_image doit retourner un dictionnaire."""
        import os
        from src.cnn.classifier import classify_image
        test_img = "data/train_ready/pile/" + os.listdir("data/train_ready/pile")[0]
        result = classify_image(test_img)
        assert isinstance(result, dict)

    @_model_available
    def test_scores_sum_to_approx_1(self):
        """Les scores doivent sommer a approximativement 1.0."""
        import os
        from src.cnn.classifier import classify_image
        test_img = "data/train_ready/pile/" + os.listdir("data/train_ready/pile")[0]
        result = classify_image(test_img)
        assert abs(sum(result.values()) - 1.0) < 0.01

    @_model_available
    def test_pile_predicted_correctly(self):
        """Une image de pile doit etre classifiee comme pile."""
        import os
        from src.cnn.classifier import classify_image, get_top_prediction
        test_img = "data/train_ready/pile/" + os.listdir("data/train_ready/pile")[0]
        preds = classify_image(test_img)
        top_class, _ = get_top_prediction(preds)
        assert top_class == "pile"