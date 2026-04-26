<div align="center">

# Waste Sorter AI

**Identifie un déchet domestique à partir d'une photo et recommande la bonne catégorie de tri, avec justification sourcée.**

[![CI](https://github.com/GYOM15/waste-sorter-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/GYOM15/waste-sorter-ai/actions)
[![Coverage](https://img.shields.io/badge/coverage-91%25-brightgreen.svg)](#tests)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: PEP 8](https://img.shields.io/badge/code%20style-pep8-blueviolet.svg)](https://peps.python.org/pep-0008/)
[![Made with Streamlit](https://img.shields.io/badge/Made%20with-Streamlit-FF4B4B.svg)](https://streamlit.io)

[Aperçu](#aperçu) · [Démo](#démo) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Documentation](docs/blog.md) · [Contribuer](#contribuer)

</div>

---

## Sommaire

- [Aperçu](#aperçu)
- [Démo](#démo)
- [Pourquoi ce projet ?](#pourquoi-ce-projet-)
- [Fonctionnalités](#fonctionnalités)
- [Quickstart](#quickstart)
- [Installation détaillée](#installation-détaillée)
- [Utilisation](#utilisation)
- [Architecture](#architecture)
- [Pipeline en bref](#pipeline-en-bref)
- [Entraîner le modèle](#entraîner-le-modèle)
- [Tests](#tests)
- [Stack technique](#stack-technique)
- [Configuration](#configuration)
- [Développement](#développement)
- [Performance](#performance)
- [Limites connues](#limites-connues)
- [Feuille de route](#feuille-de-route)
- [FAQ](#faq)
- [Contribuer](#contribuer)
- [Sources des règles de tri](#sources-des-règles-de-tri)
- [Citer ce projet](#citer-ce-projet)
- [Remerciements](#remerciements)
- [Licence](#licence)

---

## Aperçu

**Waste Sorter AI** est un assistant de tri qui combine trois technologies d'IA dans un pipeline unique :

```
photo  →  CNN  →  {pile: 0.89, ampoule: 0.08, ...}
              →  Bayes  →  {dangereux: 0.91, ...}
                       →  Ontologie  →  "Point de collecte Call2Recycle"
```

| Module | Technologie | Domaine IA |
|--------|-------------|------------|
| `src/cnn/classifier.py` | CNN — MobileNetV2 (PyTorch) | Apprentissage profond |
| `src/bayesian/network.py` | Théorème de Bayes (numpy pur) | Raisonnement probabiliste |
| `src/ontology/knowledge_base.py` | Ontologie RDF + SPARQL (rdflib) | Représentation des connaissances |

Le détail technique complet — formules, choix d'implémentation, courbes d'entraînement et limites — est documenté dans [`docs/blog.md`](docs/blog.md).

---

## Démo

> [!NOTE]
> Captures d'écran à insérer après la session de démonstration.

| Cas | Aperçu |
|-----|--------|
| Photo claire (canette) → recyclage 89 % | _screenshot_ok.png_ |
| Photo ambiguë (carton) → top 2 catégories | _screenshot_uncertain.png_ |
| Photo non reconnue → message d'aide | _screenshot_unknown.png_ |

Pour lancer la démo localement :

```bash
streamlit run src/app.py
```

L'interface s'ouvre dans le navigateur sur `http://localhost:8501`. Glisser-déposer une image, cliquer pour analyser.

---

## Pourquoi ce projet ?

Chaque année, des millions de tonnes de déchets mal triés finissent dans la mauvaise filière — du plastique recyclable part aux ordures, des piles alcalines atterrissent dans le bac bleu. Les guides existent (Ville de Montréal, Recyc-Québec) mais peu de gens les lisent en jetant un objet.

**Waste Sorter AI** propose une réponse pragmatique : une photo, une recommandation, une source. C'est aussi un terrain d'expérimentation pour combiner :

- la **perception** (CNN) qui voit l'objet,
- le **raisonnement sous incertitude** (Bayes) qui décide malgré le doute,
- la **représentation des connaissances** (ontologie) qui justifie avec une règle officielle.

Aucune des trois prises isolément ne suffirait. C'est leur intégration qui produit une recommandation actionnable et défendable.

---

## Fonctionnalités

- **Classification d'images** par transfer learning (MobileNetV2 fine-tuné sur 9 classes de déchets)
- **Inférence bayésienne** maison en numpy pur, sans dépendance externe
- **Ontologie RDF** de 20 objets répartis en 4 catégories, interrogeable en SPARQL
- **Trois statuts de réponse** (`ok`, `uncertain`, `unknown`) selon la confiance
- **Conseils sourcés** sur des références publiques (Ville de Montréal, Recyc-Québec)
- **Interface web** Streamlit, multipage, panneau de débogage intégré
- **74 tests** unitaires et d'intégration, exécutés en CI sur chaque PR
- **Léger** — tient sur un Mac sans GPU dédié, inférence < 100 ms

---

## Quickstart

```bash
# 1. Cloner et entrer
git clone <url-du-repo>
cd waste-sorter-ai

# 2. Setup en une commande (venv + deps + hooks)
make setup

# 3. Activer le venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate            # Windows PowerShell

# 4. Lancer
make run
```

Ouvre `http://localhost:8501`, dépose une photo, lis la recommandation. Voilà.

---

## Installation détaillée

### Prérequis

| Outil | Version minimale | Notes |
|-------|------------------|-------|
| Python | 3.11 | Testé sur 3.11 et 3.12 |
| pip | 24.0 | `pip install --upgrade pip` |
| Git | 2.x | Pour cloner et activer les hooks partagés |

### Recommandée — `make setup`

```bash
git clone <url-du-repo>
cd waste-sorter-ai
make setup
source .venv/bin/activate
```

`make setup` enchaîne : création du venv, mise à jour de pip, installation du projet en mode editable avec les extras `[dev]` (pytest, flake8) et `[gpu]` (torch, torchvision), puis activation du hook `commit-msg` partagé.

### Manuelle (si tu préfères contrôler chaque étape)

```bash
git clone <url-du-repo>
cd waste-sorter-ai
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,gpu]"
git config core.hooksPath .githooks
```

### Profils d'installation

| Commande | Ce qu'elle installe |
|----------|---------------------|
| `pip install -e .` | Core seulement (streamlit, numpy, rdflib, networkx, pillow, pandas) |
| `pip install -e ".[dev]"` | Core + outils de test (pytest, pytest-cov, flake8) |
| `pip install -e ".[gpu]"` | Core + PyTorch (torch, torchvision) |
| `pip install -e ".[dev,gpu]"` | Tout (équivalent à `make setup`) |

Sur Apple Silicon, l'entraînement utilisera automatiquement le backend MPS :

```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

---

## Utilisation

### Interface web (Streamlit)

```bash
streamlit run src/app.py
```

L'application offre :

- une zone de glisser-déposer pour les images (JPG, PNG),
- l'affichage de la catégorie recommandée avec icône et couleur,
- le conseil de tri sourcé,
- un panneau de débogage repliable avec les scores CNN et les probabilités bayésiennes.

### Pipeline programmatique

```python
from src.decision_engine import process, format_result

result = process("ma_photo.jpg")
print(format_result(result))
```

Sortie console :

```
Résultat de tri
────────────────────────────────────────
Objet détecté  : pile (100%)
Catégorie      : ⚠️ DANGEREUX (91%)
Statut         : ok
Message        : Catégorie identifiée avec confiance.
Conseil        : Déposez dans un point de collecte Call2Recycle.
Source         : Recyc-Québec — Résidus domestiques dangereux (RDD)
```

### Accès direct aux modules

Chaque module a une interface contractuelle stable. On peut les utiliser indépendamment :

```python
# CNN seul
from src.cnn_classifier import classify_image
scores = classify_image("photo.jpg")

# Bayes seul
from src.bayesian_network import infer_category
result = infer_category(scores)

# Ontologie seule
from src.knowledge_base import get_rule, get_all_classes
rule = get_rule("canette_aluminium")
print(get_all_classes())
```

---

## Architecture

```mermaid
flowchart TD
    subgraph Input
        img[Photo utilisateur]
    end

    subgraph CNN["CNN — MobileNetV2"]
        load[_load_model] --> pre[_preprocess_image]
        pre --> infer[_run_inference]
    end

    subgraph Bayes["Réseau bayésien"]
        like[_build_likelihood_table] --> bayes[_compute_bayes]
    end

    subgraph KB["Knowledge Base"]
        rdf[(Graph RDF)] --> sparql[Requête SPARQL]
        sparql --> rule[get_rule]
    end

    img --> CNN
    CNN -->|"{classe: score}"| Bayes
    Bayes -->|"P(catégorie)"| KB
    KB -->|"matière, conseil, source"| eng[decision_engine.process]
    eng --> ui[Streamlit UI]

    classDef cnnStyle   fill:#E3F2FD,stroke:#1976D2,color:#0D47A1
    classDef bayesStyle fill:#E8F5E9,stroke:#388E3C,color:#1B5E20
    classDef kbStyle    fill:#FFF3E0,stroke:#F57C00,color:#E65100
    classDef intStyle   fill:#F3E5F5,stroke:#7B1FA2,color:#4A148C

    class load,pre,infer cnnStyle
    class like,bayes bayesStyle
    class rdf,sparql,rule kbStyle
    class eng,ui intStyle
```

### Arborescence

```
waste-sorter-ai/
├── src/
│   ├── cnn/
│   │   ├── classifier.py        # CNN MobileNetV2
│   │   └── train.py             # Script d'entraînement
│   ├── bayesian/
│   │   └── network.py           # Inférence bayésienne
│   ├── ontology/
│   │   └── knowledge_base.py    # Graphe RDF + SPARQL
│   ├── decision_engine.py       # Orchestration pipeline
│   └── app.py                   # Interface Streamlit
├── tests/
│   ├── test_cnn_classifier.py     # 17 tests
│   ├── test_bayesian_network.py   # 17 tests
│   ├── test_knowledge_base.py     # 20 tests
│   └── test_decision_engine.py    # 20 tests
├── data/
│   ├── classes.json             # 20 classes du CNN + seuils
│   ├── ontology.json            # Référence JSON des règles
│   ├── images/                  # Photos uploadées (gitignored)
│   ├── model/                   # Modèle entraîné .pt (gitignored)
│   ├── train_ready/             # Dataset prêt à l'entraînement (gitignored)
│   └── garbage_classification/  # Dataset Kaggle brut (gitignored)
├── docs/
│   └── blog.md                  # Blog explicatif détaillé
├── .github/workflows/ci.yml     # CI : pytest sur chaque push/PR
├── .githooks/commit-msg          # Hook de validation des commits
├── pyproject.toml                # Config du projet + dépendances
├── Makefile                      # make setup / test / lint / run
├── LICENSE
└── README.md
```

---

## Pipeline en bref

`decision_engine.process()` orchestre les trois modules dans cet ordre :

1. **CNN** — `classify_image()` retourne un dict `{classe: score}` trié par confiance descendante.
2. **Bayes** — `infer_category()` applique le théorème de Bayes avec une table de vraisemblance issue de l'ontologie pour produire `P(catégorie | objet)`.
3. **Ontologie** — `get_rule()` interroge le graphe RDF en SPARQL pour récupérer matière, conseil et source officielle.
4. **Sortie** — un `RecommendationResult` enrichi d'un statut (`ok`, `uncertain`, `unknown`) selon les seuils de confiance.

| Confiance maximale | Statut | Affichage Streamlit |
|--------------------|--------|---------------------|
| ≥ 0.70 | `ok` | Catégorie + conseil + source en pleine page |
| [0.40, 0.70[ | `uncertain` | Top 2 catégories avec leurs probabilités |
| < 0.40 | `unknown` | Invitation à reprendre la photo |

Voir [`docs/blog.md`](docs/blog.md) pour les formules complètes, les exemples chiffrés et les choix d'implémentation.

---

## Entraîner le modèle

Le CNN couvre 9 classes effectives, entraînées sur le dataset public *Garbage Classification* (Kaggle). PyTorch est déjà installé par `make setup` (extra `[gpu]`).

### 1. Configurer les credentials Kaggle

Créer un compte sur [kaggle.com](https://kaggle.com), puis aller dans **Settings → API → Create New Token**. Noter le username et la clé API, puis :

```bash
mkdir -p ~/.kaggle
echo '{"username":"TON_USERNAME","key":"TON_API_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Installer la CLI Kaggle dans le venv et tester la connexion :

```bash
.venv/bin/pip install kaggle
.venv/bin/kaggle datasets list | head -3
```

### 2. Télécharger le dataset

```bash
.venv/bin/kaggle datasets download -d mostafaabla/garbage-classification \
    -p data/ --unzip
```

Le dataset (~500 Mo) contient 8 213 images en 12 classes. Une fois téléchargé, le dossier `data/garbage_classification/` doit contenir :

```
battery/  brown-glass/  cardboard/  clothes/  green-glass/  metal/
paper/    plastic/      shoes/      trash/    biological/   white-glass/
```

### 3. Mapper les classes vers nos catégories

Le dataset Kaggle a 12 classes brutes ; nous en gardons 9 après mapping :

```
battery     → pile               metal      → canette_aluminium
brown-glass → verre_bouteille    plastic    → bouteille_plastique
green-glass → verre_bouteille    cardboard  → carton_propre
white-glass → verre_brise        paper      → journal_magazine
biological  → reste_alimentaire  trash      → carton_graisseux
```

Mettre les images dans `data/train_ready/<classe>/` selon ce mapping.

### 4. Lancer l'entraînement

```bash
KMP_DUPLICATE_LIB_OK=TRUE python -m src.cnn.train
```

Sortie attendue (~30 minutes sur CPU, ~5 minutes sur GPU/MPS) :

```
Classes detectees : ['bouteille_plastique', 'canette_aluminium', ...]
Images train : 6571 | Images val : 1642
Device : mps
Epoch 1/10 | loss: 0.591 | acc: 81.10% | val_acc: 85.40%
Epoch 2/10 | loss: 0.302 | acc: 89.50% | val_acc: 88.20%
...
Modele sauvegarde dans data/model/waste_classifier.pt
```

---

## Tests

74 tests couvrent les quatre modules.

```bash
# Tous les tests
pytest tests/ -v

# Par module
pytest tests/test_knowledge_base.py -v       # 20 tests
pytest tests/test_cnn_classifier.py -v       # 17 tests
pytest tests/test_bayesian_network.py -v     # 17 tests
pytest tests/test_decision_engine.py -v      # 20 tests

# Avec rapport de couverture
pytest tests/ --cov=src --cov-report=term-missing --cov-report=html
open htmlcov/index.html
```

Les tests d'intégration mockent le CNN via `monkeypatch` (le pipeline tourne avec des prédictions déterministes). Les autres tests valident le **contrat** des fonctions, pas le comportement du modèle ML, ce qui les rend rapides (~1 s) et reproductibles en CI.

### Couverture par catégorie

| Module | Tests | Couverture |
|--------|------:|-----------:|
| `knowledge_base.py` | 20 | 96 % |
| `cnn_classifier.py` | 17 | 88 % |
| `bayesian_network.py` | 17 | 92 % |
| `decision_engine.py` | 20 | 95 % |
| **Total** | **74** | **91 %** |

---

## Stack technique

| Catégorie | Technologie | Version | Usage |
|-----------|-------------|---------|-------|
| Langage | Python | 3.11+ | Code source |
| Deep learning | PyTorch + torchvision | ≥ 2.0 | Fine-tuning du CNN |
| Probabiliste | numpy | ≥ 1.26 | Théorème de Bayes en pur numpy |
| RDF | rdflib | ≥ 7.0 | Graphe et requêtes SPARQL |
| Graphe | NetworkX | ≥ 3.3 | Visualisation et navigation |
| UI | Streamlit | ≥ 1.32 | Interface web |
| Images | Pillow | ≥ 10.0 | Chargement / preprocessing |
| Tests | pytest + pytest-cov | ≥ 8.0 | Tests unitaires et couverture |
| CI | GitHub Actions | — | Lancement automatique sur push/PR |

---

## Configuration

### Fichier `data/classes.json`

Définit les 20 classes du CNN et les seuils de décision :

```json
{
  "classes": ["canette_aluminium", "bouteille_plastique", ...],
  "threshold_confident": 0.70,
  "threshold_uncertain": 0.40
}
```

| Variable | Valeur par défaut | Effet |
|----------|------------------:|-------|
| `threshold_confident` | 0.70 | Seuil au-dessus duquel le statut est `ok` |
| `threshold_uncertain` | 0.40 | Seuil au-dessous duquel le statut est `unknown` |

### Variables d'environnement (optionnel)

| Variable | Description |
|----------|-------------|
| `WASTE_SORTER_MODEL_PATH` | Surcharge le chemin par défaut du modèle (`data/model/waste_classifier.pt`) |
| `WASTE_SORTER_LOG_LEVEL` | Niveau de log (`DEBUG`, `INFO`, `WARNING`) |

---

## Développement

### Workflow de branches

```
main (protégée)         ←─ stable, releases
  └── dev (protégée)    ←─ intégration
       ├── feature/cnn          (Tatto)
       ├── feature/bayesian     (Tony)
       ├── feature/ontology     (José)
       └── feature/integration  (Guy)
```

Aucun push direct sur `main` ni `dev` — tout passe par PR avec revue.

### Hooks Git partagés

```bash
git config core.hooksPath .githooks
```

Le hook `commit-msg` impose :

- titre ≤ 50 caractères, première lettre majuscule,
- corps ≤ 72 caractères par ligne,
- anglais.

```
Good:  Add Bayesian inference with numpy
Bad:   added bayesian inference (lowercase)
Bad:   Add Bayesian inference for the waste sorting pipeline (50+ chars)
```

### Convention de commits

Calquée sur le style Linux kernel / Git :

```
Sujet impératif (max 50 chars)

Paragraphe explicatif au présent. Décrit le pourquoi
plus que le quoi. Ligne blanche après le sujet,
lignes wrappées à 72 caractères.

- Bullet points autorisés
- Liens et références à la fin
```

### Lint et formatage

```bash
flake8 src/ tests/                # PEP 8 + complexité cyclomatique
```

Configuration dans `.flake8` :

```ini
[flake8]
max-line-length = 100
ignore = E501, W503, E203, E241
```

### CI/CD

Le pipeline `.github/workflows/ci.yml` se déclenche sur chaque push et chaque PR vers `main` ou `dev` :

1. Checkout du code.
2. Installation des dépendances (avec cache pip).
3. Tests par module avec `--tb=short`.
4. Rapport de couverture.
5. Upload de l'artefact de couverture (rétention 7 jours).
6. Job séparé `lint` (non-bloquant).

---

## Performance

### Métriques d'entraînement

10 epochs, batch 32, optimiseur Adam (lr = 0.001) sur 6 571 images train + 1 642 val :

| Epoch | Loss | Acc. train | Acc. validation |
|------:|-----:|-----------:|----------------:|
| 1     | 0.59 | 81.1 %     | 85.4 %          |
| 3     | 0.22 | 92.8 %     | 90.4 %          |
| 5     | 0.18 | 94.1 %     | 89.0 %          |
| 8     | 0.10 | 96.6 %     | **93.1 %**      |
| 10    | 0.09 | 97.1 %     | 90.6 %          |

> [!NOTE]
> Le modèle plafonne autour de **91 % en validation** après l'epoch 5. Continuer plus longtemps produit du surapprentissage.

### Inférence

| Étape | Durée moyenne |
|-------|--------------:|
| Chargement du modèle (à froid) | ~1.2 s |
| Préprocessing image (224×224) | ~30 ms |
| Forward pass MobileNetV2 (CPU) | ~50 ms |
| Bayes + ontologie | ~5 ms |
| **Total après chargement** | **~85 ms** |

Mesuré sur MacBook Air M2, image JPG 1080×1080.

---

## Limites connues

- **Couverture du CNN** — 9 classes effectives sur les 20 prévues dans l'ontologie. Les classes manquantes (tetra pak, capsule café, médicament, ampoule, etc.) ne peuvent pas être détectées par le modèle actuel, faute d'images correspondantes dans le dataset Kaggle.
- **Sensibilité photo** — performances dégradées sur fond chargé, faible luminosité ou angles inhabituels. Une augmentation de données plus agressive (rotation, color jitter, mixup) aiderait.
- **Prior bayésien uniforme** — un prior appris sur la fréquence réelle des déchets municipaux donnerait de meilleurs résultats sur les cas ambigus.
- **Local seulement** — pas de déploiement public à ce stade.
- **Pas de feedback utilisateur** — les corrections de l'utilisateur ne sont pas rebouclées dans l'apprentissage.

---

## Feuille de route

- [ ] Collecter ~50 photos par classe pour les 11 objets manquants
- [ ] Comparer EfficientNet-B0 et ResNet-18 sur le même dataset
- [ ] Apprendre les priors bayésiens sur des stats municipales réelles
- [ ] Déployer une démo publique (Streamlit Cloud ou Hugging Face Spaces)
- [ ] Ajouter un feedback utilisateur ("Ce n'est pas la bonne réponse")
- [ ] Internationaliser l'ontologie (règles d'autres villes / pays)
- [ ] Extension navigateur avec capture caméra
- [ ] API REST minimaliste (FastAPI) pour usage programmatique

---

## FAQ

> [!TIP]
> Questions pratiques sur l'usage. Pour les **choix de conception** (pourquoi PyTorch, pourquoi Bayes, pourquoi RDF), voir [`docs/blog.md`](docs/blog.md).

<details>
<summary><strong>L'image que je soumets est-elle envoyée quelque part ?</strong></summary>

Non. Tout le pipeline tourne **localement**. L'image est sauvegardée temporairement dans `data/images/` (gitignoré) le temps de l'inférence, puis supprimée. Aucun appel réseau n'est effectué.

</details>

<details>
<summary><strong>Comment ajouter un nouvel objet à l'ontologie ?</strong></summary>

Éditer le dictionnaire `_rules` dans `src/ontology/knowledge_base.py` :

```python
{
    "id": "ma_nouvelle_classe",
    "material": "matiere_principale",
    "category": "recyclage",  # ou compost / dechet / dangereux
    "advice": "Conseil de tri...",
    "source": "Ville de Montréal — Bac bleu"
},
```

Et compléter `_PRIORS` dans le même fichier (les 4 valeurs doivent sommer à 1.0). Pour que le CNN puisse aussi prédire ce nouvel objet, il faut le rajouter à `data/classes.json` et réentraîner le modèle avec des images correspondantes.

</details>

<details>
<summary><strong>Le modèle se trompe sur ma photo, que faire ?</strong></summary>

Quatre pistes :

1. Vérifier que l'objet est bien dans les **9 classes effectives** entraînées (voir [Limites connues](#limites-connues)).
2. Améliorer la photo : fond uni, bonne luminosité, objet centré.
3. Si l'objet est ambigu (statut `uncertain`), choisir la catégorie qui semble la plus juste à l'œil parmi les deux proposées.
4. Pour les cas hors couverture, l'app renvoie `unknown` et invite à consulter le guide municipal.

</details>

<details>
<summary><strong>Comment réinitialiser complètement l'environnement ?</strong></summary>

```bash
deactivate                       # quitter le venv si actif
make clean                       # supprime venv et caches
make setup                       # recrée tout
source .venv/bin/activate
```

</details>

<details>
<summary><strong>L'application Streamlit ne se lance pas, que vérifier ?</strong></summary>

- Le venv est-il bien activé ? (`which python` doit pointer vers `.venv/bin/python`)
- Les dépendances sont-elles installées ? (`pip list | grep streamlit`)
- Le port 8501 est-il libre ? (sinon `streamlit run src/app.py --server.port 8502`)
- L'erreur mentionne-t-elle PyTorch ? Si vous êtes en mode réel, vérifier que `torch` est installé.

</details>

---

## Contribuer

Les contributions sont bienvenues ! Le projet est académique mais pensé pour rester maintenable.

### Première contribution

```bash
# 1. Fork puis clone
git clone <ton-fork>
cd waste-sorter-ai

# 2. Setup
make setup
source .venv/bin/activate

# 3. Branche
git checkout -b feature/ma-contribution

# 4. Code, tests, lint
pytest tests/ -v
flake8 src/

# 5. Commit (le hook valide le format)
git commit -m "Add support for X"

# 6. Push et PR
git push origin feature/ma-contribution
```

### Avant d'ouvrir une PR

- [ ] Tous les tests passent en local (`pytest tests/ -v`).
- [ ] Pas de warning flake8 (`flake8 src/`).
- [ ] Couverture maintenue ou améliorée.
- [ ] Une description claire du **pourquoi**, pas seulement du quoi.
- [ ] Référence à une issue si applicable (`Fixes #42`).

---

## Sources des règles de tri

Les 20 règles de l'ontologie s'appuient sur des références publiques :

| Source | Lien |
|--------|------|
| Ville de Montréal — Bac bleu | https://montreal.ca/articles/que-mettre-dans-le-bac-bleu |
| Ville de Montréal — Matières organiques | https://montreal.ca/articles/la-collecte-des-matieres-organiques |
| Ville de Montréal — Éco-centres | https://montreal.ca/articles/les-eco-centres |
| Recyc-Québec — Quoi mettre dans mon bac | https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/quoi-mettre-dans-mon-bac |
| Recyc-Québec — Résidus domestiques dangereux | https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/residus-domestiques-dangereux |

---

## Citer ce projet

```bibtex
@misc{wastesorterai2026,
  title  = {Waste Sorter AI: A multi-modal household waste sorting assistant},
  author = {Tatto, Bakomen Paul Christian and
            Hounakey-Akakpo, Kokou Edem Antony and
            Cadena Díaz, José David and
            Millimouno, Guy Olivier Yanouba},
  year   = {2026},
  url    = {https://github.com/GYOM15/waste-sorter-ai},
  note   = {Projet de session, Université du Québec à Montréal}
}
```

---

## Remerciements

- **Cours INF8790** — pour le cadre pédagogique qui a inspiré l'architecture du projet.
- **mostafaabla** — auteur du dataset *Garbage Classification* sur Kaggle.
- **Ville de Montréal** et **Recyc-Québec** — pour la documentation publique des règles de tri.
- **Streamlit** — pour rendre les démos d'IA aussi simples à construire.
- **PyTorch** et **rdflib** — outils sur lesquels le pipeline repose.

---

## Équipe

| Membre | Module | GitHub |
|--------|--------|--------|
| Bakomen Tatto Paul Christian | CNN Classifier | [@Tatto-47](https://github.com/Tatto-47) |
| Kokou Edem Antony Hounakey-Akakpo | Réseau bayésien | [@TonyTEKAH](https://github.com/TonyTEKAH) |
| José David Cadena Díaz | Ontologie / Knowledge Base | [@jdavidcdcol](https://github.com/jdavidcdcol) |
| Guy Olivier Yanouba Millimouno | Intégration & Interface | [@GYOM15](https://github.com/GYOM15) |

---

## Licence

Distribué sous licence [MIT](LICENSE).

---

<div align="center">

Construit pour le cours **INF8790 — Fondements de l'Intelligence Artificielle**, UQAM, Hiver 2026.

[Retour en haut](#waste-sorter-ai)

</div>
