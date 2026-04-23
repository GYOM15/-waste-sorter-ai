"""
Module : CNN Classifier
Responsable : Membre A
Technologie : Reseau de neurones convolutif (CNN) — Semaine 7

Approche : Transfer learning avec MobileNetV2,
selon l'approche du labo 07B.

Interface contractuelle (NE PAS MODIFIER la signature des fonctions publiques) :
  classify_image(image_path: str) -> dict[str, float]

Statut actuel : SQUELETTE — signatures a implementer par Membre A.

TODO (Membre A) :
  1. Implementer _load_model()       — charger le modele fine-tune
  2. Implementer _preprocess_image() — normaliser l'image pour MobileNetV2
  3. Implementer _run_inference()    — executer model.predict() et retourner les scores
  4. Entrainer le modele avec train.py, sauvegarder dans data/model/
"""

from __future__ import annotations

import json
from pathlib import Path

# -- Chemins ---------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent.parent
_CLASSES_PATH = _ROOT / "data" / "classes.json"
_MODEL_DIR = _ROOT / "data" / "model"


def _load_config() -> dict:
    """Charge la config CNN depuis data/classes.json."""
    with open(_CLASSES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# -- Configuration ---------------------------------------------------------
_CONFIG = _load_config()
KNOWN_CLASSES: list[str] = _CONFIG["classes"]
THRESHOLD_CONFIDENT: float = _CONFIG.get("threshold_confident", 0.70)
THRESHOLD_UNCERTAIN: float = _CONFIG.get("threshold_uncertain", 0.40)
IMG_SIZE: tuple = (224, 224)   # taille standard MobileNetV2


# ==========================================================================
# INTERFACE PUBLIQUE — utilisee par decision_engine.py
# ==========================================================================
def classify_image(image_path: str) -> dict[str, float]:
    """
    Classifie une image et retourne les scores de confiance par classe.

    TODO (Membre A) : orchestrer _load_model, _preprocess_image et
    _run_inference. Retourner un dict {classe: score} trie desc,
    scores sommant a ~1.0.
    """
    raise NotImplementedError(
        "TODO (Membre A) : implementer classify_image."
    )


def get_top_prediction(predictions: dict[str, float]) -> tuple[str, float]:
    """Retourne la classe la plus probable et son score."""
    top_class = max(predictions, key=predictions.get)
    return top_class, predictions[top_class]


def is_confident(predictions: dict[str, float]) -> bool:
    """True si la confiance max est >= THRESHOLD_CONFIDENT (0.70)."""
    _, score = get_top_prediction(predictions)
    return score >= THRESHOLD_CONFIDENT


def is_uncertain(predictions: dict[str, float]) -> bool:
    """True si la confiance max est dans [0.40, 0.70[."""
    _, score = get_top_prediction(predictions)
    return THRESHOLD_UNCERTAIN <= score < THRESHOLD_CONFIDENT


def is_unknown(predictions: dict[str, float]) -> bool:
    """True si la confiance max est < THRESHOLD_UNCERTAIN (0.40)."""
    _, score = get_top_prediction(predictions)
    return score < THRESHOLD_UNCERTAIN
