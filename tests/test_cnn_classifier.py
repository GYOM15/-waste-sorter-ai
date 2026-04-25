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