"""
Module : CNN Classifier
Technologie : Reseau de neurones convolutif (CNN) — Semaine 7

Approche : Transfer learning avec MobileNetV2,
selon l'approche du labo 07B.

Interface contractuelle (NE PAS MODIFIER la signature des fonctions publiques) :
  classify_image(image_path: str) -> dict[str, float]

Statut actuel : SQUELETTE — signatures a implementer par Membre A.

TODO  :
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

    Orchestre les trois etapes dans l'ordre :
      1. Charger le modele entraine
      2. Preparer l'image pour MobileNetV2
      3. Faire tourner le modele et retourner les scores

    Args:
        image_path : chemin vers l'image (jpg, png...)

    Returns:
        dict[str, float] — ex: {"pile": 0.89, ...}
        Trie par score decroissant. Scores somment a ~1.0.
    """
    model        = _load_model()
    preprocessed = _preprocess_image(image_path)
    return _run_inference(model, preprocessed)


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


# ==========================================================================
# HELPERS PRIVES — Chargement du modele et inference
# ==========================================================================
def _load_model():
    """
    Charge le modele entraine depuis data/model/waste_classifier.pt.

    Le fichier contient les poids du modele et la liste des classes.
    On reconstruit la meme architecture qu'a l'entrainement,
    puis on charge les poids sauvegardes dedans.
    On met le modele en mode evaluation pour desactiver le dropout.
    """
    import torch
    import torchvision.models as tv_models

    checkpoint = torch.load(
        str(_MODEL_DIR / "waste_classifier.pt"),
        map_location="cpu"
    )
    n_classes = len(checkpoint["our_classes"])

    # On recrée la meme architecture que dans train.py
    model = tv_models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, n_classes)
    model.load_state_dict(checkpoint["model_state"])

    # Mode evaluation : desactive le dropout, important pour l'inference
    model.eval()
    return model


def _preprocess_image(image_path: str):
    """
    Prepare l'image pour qu'elle soit compatible avec MobileNetV2.

    MobileNetV2 attend des images de taille 224x224, avec des valeurs
    normalisees selon les statistiques d'ImageNet. On ajoute aussi
    une dimension batch car le modele traite des lots d'images.
    """
    import torch
    from torchvision import transforms
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # On charge l'image et on la convertit en RGB
    # pour eviter les problemes avec les images en niveaux de gris
    img = Image.open(image_path).convert("RGB")

    # unsqueeze(0) ajoute la dimension batch : (3,224,224) -> (1,3,224,224)
    return transform(img).unsqueeze(0)

def _run_inference(model, preprocessed_image) -> dict[str, float]:
    """
    Fait tourner le modele sur l'image et retourne les scores par classe.

    On utilise softmax pour convertir les scores bruts en probabilites.
    Le resultat est trie du score le plus haut au plus bas pour
    faciliter la lecture par les autres modules du pipeline.
    """
    import torch

    # On recupere la liste des classes depuis le checkpoint
    # pour etre sur que l'ordre correspond bien aux scores
    checkpoint = torch.load(
        str(_MODEL_DIR / "waste_classifier.pt"),
        map_location="cpu"
    )
    model_classes = checkpoint["our_classes"]

    # Pas besoin de calculer les gradients en inference
    with torch.no_grad():
        outputs = model(preprocessed_image)
        scores  = torch.softmax(outputs, dim=1)[0].numpy()

    result = {cls: float(scores[i]) for i, cls in enumerate(model_classes)}
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))
