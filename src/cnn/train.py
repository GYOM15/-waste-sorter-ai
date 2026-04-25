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
