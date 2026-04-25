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

