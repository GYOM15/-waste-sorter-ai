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

def _save_checkpoint(model, classes):
    """
    Sauvegarde le modele entraine dans data/model/.

    On sauvegarde aussi la liste des classes dans le meme fichier.
    classifier.py en a besoin pour associer
    chaque score a son nom de classe au moment de l'inference.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "our_classes": OUR_CLASSES,
    }
    path = MODEL_DIR / "waste_classifier.pt"
    torch.save(checkpoint, str(path))
    print(f"Modele sauvegarde dans {path}")

def _run_training(model, device, train_loader, val_loader):
    """
    Lance la boucle d'entrainement sur EPOCHS epochs.

    A chaque epoch on fait deux choses :
      - On entraine sur les images de train et on ajuste les poids
      - On evalue sur les images de validation sans toucher aux poids
    Ca permet de voir si le modele apprend vraiment ou s'il memorise.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        # -- Phase entrainement --
        model.train()
        total, correct, loss_sum = 0, 0, 0.0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            correct  += (outputs.argmax(1) == y).sum().item()
            total    += y.size(0)

        # -- Phase validation --
        model.eval()
        val_correct, val_total = 0, 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                val_correct += (model(X).argmax(1) == y).sum().item()
                val_total   += y.size(0)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"loss: {loss_sum / len(train_loader):.3f} | "
            f"acc: {correct / total:.2%} | "
            f"val_acc: {val_correct / val_total:.2%}"
        )

def _build_model(n_classes: int):
    """
    Charge MobileNetV2 pre-entraine et adapte sa derniere couche.

    On garde tous les poids existants tels quels — le modele sait
    deja reconnaitre des formes, textures et couleurs grace a
    son entrainement sur ImageNet. On remplace juste la derniere
    couche pour qu'elle retourne nos classes a nous.

    C'est le principe du transfer learning : on reutilise le travail
    deja fait, on n'entraine que ce qui est nouveau.
    """
    # On utilise le GPU Apple Silicon si disponible, sinon le CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device utilise : {device}")

    # Chargement de MobileNetV2 avec ses poids pre-entraines
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    # On remplace uniquement la derniere couche de classification
    # pour qu'elle retourne n_classes scores au lieu de 1000
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)

    return model.to(device), device

def _build_dataloaders():
    """
    Charge les images et les prepare pour l'entrainement.

    On divise automatiquement en 80% train et 20% validation.
    Les images d'entrainement ont des transformations aleatoires
    pour que le modele apprenne mieux (rotation, miroir).
    Les images de validation sont juste redimensionnees et normalisees.
    """
    # Transformations pour les images d'entrainement
    # Le retournement aleatoire aide le modele a mieux generaliser
    transform_train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # Transformations pour la validation — pas d'aleatoire ici
    transform_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # Chargement du dataset depuis les dossiers
    full_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform_train)
    n_val   = int(0.2 * len(full_dataset))
    n_train = len(full_dataset) - n_val

    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val]
    )

    # On applique les transformations de validation au sous-ensemble val
    val_ds.dataset.transform = transform_val

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=BATCH_SIZE
    )

    print(f"Images train : {n_train} | Images val : {n_val}")
    print(f"Classes detectees : {full_dataset.classes}")

    return train_loader, val_loader, full_dataset.classes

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
    _reorganize_images()
    train_loader, val_loader, classes = _build_dataloaders()
    model, device = _build_model(len(classes))
    _run_training(model, device, train_loader, val_loader)
    _save_checkpoint(model, classes)


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train()