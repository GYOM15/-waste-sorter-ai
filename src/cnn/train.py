"""
Script d'entrainement du CNN — Membre A

Entraine MobileNetV2 par transfer learning sur le dataset de
classification des dechets (style labo 07B).

Usage :
  python -m src.cnn.train

TODO (Membre A) :
  1. Telecharger le dataset Kaggle Garbage Classification
     https://www.kaggle.com/datasets/mostafaabla/garbage-classification
  2. Placer les images dans data/train_ready/<classe>/
  3. Implementer train() : charger les images, fine-tuner MobileNetV2,
     sauvegarder le modele dans data/model/
"""

from pathlib import Path

# -- Classes du projet (doivent correspondre aux sous-dossiers de train_ready/)
OUR_CLASSES = sorted([
    "bouteille_plastique", "canette_aluminium", "carton_graisseux",
    "carton_propre", "journal_magazine", "pile",
    "reste_alimentaire", "verre_bouteille", "verre_brise",
])

TRAIN_DIR = Path("data/train_ready")
MODEL_DIR = Path("data/model")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10


def train():
    """
    Entraine le CNN et sauvegarde le modele dans MODEL_DIR.

    TODO (Membre A) : implementer en suivant le labo 07B (Keras+JAX)
    ou PyTorch — resize/normalize, split train/val, MobileNetV2 pre-
    entraine, geler les poids, remplacer la tete, Adam + CrossEntropy,
    fit sur EPOCHS epochs, sauvegarder le modele.
    """
    raise NotImplementedError(
        "TODO (Membre A) : implementer l'entrainement du CNN."
    )


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train()
