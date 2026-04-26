"""
Entraine MobileNetV2 par transfer learning sur le dataset de
classification des dechets.

Usage :
  python -m src.cnn.train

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
    Lance l'entrainement complet
    """
    _reorganize_images()
    train_loader, val_loader, classes = _build_dataloaders()
    model, device = _build_model(len(classes))
    _run_training(model, device, train_loader, val_loader)
    _save_checkpoint(model, classes)


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train()