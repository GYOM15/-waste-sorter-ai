"""
Script d'entrainement du CNN 

Entraine MobileNetV2 par transfer learning sur le dataset de
classification des dechets (style labo 07B).

Usage :
  python -m src.cnn.train

Etapes :
  1. Telecharger le dataset Kaggle Garbage Classification
     https://www.kaggle.com/datasets/mostafaabla/garbage-classification
  2. Placer les images dans data/train_ready/<classe>/
  3. Implementer train() : charger les images, fine-tuner MobileNetV2,
     sauvegarder le modele dans data/model/
"""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

# Le dataset Kaggle a ses propres noms de classes, pas les notres.
# On fait correspondre chaque nom Kaggle au nom qu'on utilise
# dans le projet. Certaines classes Kaggle sont regroupees
# (ex. brown-glass et green-glass donnent verre_bouteille).
CLASS_MAPPING = {
    "battery":     "pile",
    "brown-glass": "verre_bouteille",
    "green-glass": "verre_bouteille",
    "white-glass": "verre_brise",
    "metal":       "canette_aluminium",
    "plastic":     "bouteille_plastique",
    "cardboard":   "carton_propre",
    "paper":       "journal_magazine",
    "biological":  "reste_alimentaire",
    "trash":       "carton_graisseux",
}

# On enleve les doublons et on trie — ca donne nos 9 classes finales.
# C'est un sous-ensemble des 20 classes du projet, limite par
# ce que le dataset Kaggle couvre.
OUR_CLASSES = sorted(set(CLASS_MAPPING.values()))

# Dossiers utilisés pendant l'entrainement
DATA_DIR  = Path("data/garbage_classification")  # images Kaggle telechargees
TRAIN_DIR = Path("data/train_ready")             # images triees par classe
MODEL_DIR = Path("data/model")                   # ou on sauvegarde le modele

# Ces valeurs sont les memes que dans le labo 07B.
# On garde 10 epochs pour eviter le surapprentissage
# sur un dataset de cette taille.
IMG_SIZE   = 224    # taille attendue par MobileNetV2
BATCH_SIZE = 32     # nombre d'images traitees en meme temps
EPOCHS     = 10     # nombre de passages complets sur le dataset
LR         = 0.001  # vitesse d'apprentissage (Adam optimizer)

def _reorganize_images():
    """
    Copie les images du dataset Kaggle dans nos dossiers par classe.

    Kaggle range ses images dans des dossiers avec ses propres noms.
    On les recopie dans data/train_ready/ avec nos noms de classes.
    Si data/train_ready/ existe deja, on ne fait rien.
    """
    if TRAIN_DIR.exists():
        print("Les images sont deja organisees, on passe cette etape.")
        return

    print("Organisation des images en cours...")
    for kaggle_class, our_class in CLASS_MAPPING.items():
        src = DATA_DIR / kaggle_class
        dst = TRAIN_DIR / our_class
        dst.mkdir(parents=True, exist_ok=True)

        if not src.exists():
            print(f"  Dossier Kaggle introuvable : {src}, on passe.")
            continue

        # On copie chaque image dans le bon dossier
        import shutil
        for img in src.iterdir():
            if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
                shutil.copy(img, dst / img.name)

    print("Organisation terminee.")
    
def train():
    """
    Lance l'entrainement complet en 5 etapes dans l'ordre :
      1. Copier les images Kaggle dans des dossiers par classe
      2. Creer les DataLoaders train et validation (80/20)
      3. Charger MobileNetV2 et adapter sa derniere couche
      4. Lancer la boucle d'entrainement sur EPOCHS epochs
      5. Sauvegarder le modele entraine dans data/model/
    """
    raise NotImplementedError(
        "Sera implemente etape par etape dans les commits suivants."
    )


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train()