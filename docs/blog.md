# Waste Sorter AI — combiner trois IA pour bien jeter

> INF8790 — Fondements de l'Intelligence Artificielle | UQAM | Avril 2026

Trois technologies vues en cours, un seul pipeline, une question concrète à laquelle répondre : *cet objet, il va dans quel bac ?*

Ce billet documente comment nous avons assemblé un **CNN**, un **réseau bayésien** et une **ontologie RDF** pour répondre à cette question à partir d'une photo, ce qu'on a appris en chemin, et ce qu'on ferait différemment si on devait recommencer.

---

## Sommaire

- [En une minute](#en-une-minute)
- [Le problème, sans détour](#le-problème-sans-détour)
- [Pourquoi ces trois technologies ?](#pourquoi-ces-trois-technologies-)
- [Architecture](#architecture)
- [1 · Ontologie RDF — donner du sens aux étiquettes](#1--ontologie-rdf--donner-du-sens-aux-étiquettes)
- [2 · Réseau bayésien — décider sous incertitude](#2--réseau-bayésien--décider-sous-incertitude)
- [3 · CNN — reconnaître l'objet](#3--cnn--reconnaître-lobjet)
- [4 · Pipeline et interface](#4--pipeline-et-interface)
- [Côté ingénierie — tests et CI](#côté-ingénierie--tests-et-ci)
- [Ce qui a marché, ce qui n'a pas marché](#ce-qui-a-marché-ce-qui-na-pas-marché)
- [Lessons learned](#lessons-learned)
- [Pour aller plus loin](#pour-aller-plus-loin)
- [Reproduire les résultats](#reproduire-les-résultats)
- [Crédits et références](#crédits-et-références)

---

## En une minute

Le système prend une photo, identifie l'objet avec un CNN, en déduit la catégorie de tri avec un raisonnement bayésien, puis va chercher le conseil correspondant dans une ontologie sourcée auprès de la Ville de Montréal et de Recyc-Québec.

```
photo  →  CNN  →  {pile: 0.89, ampoule: 0.08, ...}
              →  Bayes  →  {dangereux: 0.91, ...}
                       →  Ontologie  →  "Point de collecte Call2Recycle"
```

Sortie finale (mode réel, photo `battery4.jpg`) :

| Champ | Valeur |
|-------|--------|
| Objet détecté | `pile` (100 %) |
| Catégorie | ⚠️ **DANGEREUX** (91 %) |
| Conseil | Déposez dans un point de collecte Call2Recycle |
| Source | Recyc-Québec — Résidus domestiques dangereux |

74 tests, 91 % de couverture, 91 % d'accuracy validation, 9 classes effectives sur 20 prévues, ~85 ms d'inférence après chargement. Tout le code tient dans 5 fichiers Python.

---

## Le problème, sans détour

Le tri des déchets domestiques au Québec a trois caractéristiques pénibles pour l'utilisateur :

1. **Les règles dépendent de la municipalité.** À Montréal, le tetra pak va au recyclage. Dans certaines villes voisines, non.
2. **Elles sont contre-intuitives.** Le carton souillé de gras n'est pas recyclable, alors que le carton propre l'est. Une capsule de café en aluminium n'est pas recyclable comme une canette en aluminium.
3. **Personne ne lit le guide.** Les pictogrammes sur les bacs sont génériques. Le PDF municipal fait 40 pages.

Les conséquences sont mesurables : selon Recyc-Québec, environ 25 % des matières mises au bac bleu finissent rejetées au centre de tri, soit parce qu'elles sont contaminées, soit parce qu'elles n'auraient jamais dû y être.

Un assistant capable de répondre **« cet objet, dans quel bac ? »** en moins de cinq secondes, à partir d'une simple photo, lèverait une grande partie du frottement. C'est l'objectif que nous nous sommes fixé pour ce projet.

---

## Pourquoi ces trois technologies ?

Le projet impose de combiner **trois technologies issues de trois cours différents**. Mais cette contrainte académique recoupe une nécessité technique : aucune des trois prises isolément ne suffit.

| Sans | Conséquence |
|------|-------------|
| Sans CNN | Impossible de partir d'une photo. Il faudrait que l'utilisateur tape le nom de l'objet, ce qui annule l'intérêt. |
| Sans Bayes | Le CNN renverrait une classe top-1 brute, sans pouvoir exprimer son incertitude ni intégrer le savoir métier (catégories ≠ classes). |
| Sans ontologie | On aurait des étiquettes (`canette_aluminium`) sans pouvoir les justifier ni donner de conseil. La recommandation serait creuse. |

Chaque module joue un rôle distinct dans la chaîne de raisonnement :

- **CNN — Perception.** « Qu'est-ce que je vois ? »
- **Bayes — Décision.** « Compte tenu de ce que je vois et de ce que je sais, dans quelle catégorie cet objet appartient-il ? »
- **Ontologie — Justification.** « Selon la règle officielle, voici ce qu'il faut en faire. »

C'est exactement la division classique en IA entre *perception*, *raisonnement* et *connaissance déclarative*. Le projet illustre comment ces trois briques se complètent.

---

## Architecture

```mermaid
flowchart TD
    img[Photo utilisateur]

    subgraph Module_A["CNN — Tatto"]
        load[_load_model] --> pre[_preprocess_image]
        pre --> infer[_run_inference]
    end

    subgraph Module_B["Réseau bayésien — Tony"]
        like[_build_likelihood_table] --> bayes[_compute_bayes]
    end

    subgraph Module_C["Knowledge Base — José"]
        rdf[(Graph RDF<br/>20 objets)] --> sparql[Requête SPARQL]
        sparql --> rule[get_rule]
    end

    subgraph Module_D["Decision Engine + UI — Guy"]
        eng[process]
        eng --> ui[Streamlit]
    end

    img --> Module_A
    Module_A -->|"{classe: score}"| Module_B
    Module_B -->|"P(catégorie)"| Module_C
    Module_C -->|"matière, conseil, source"| Module_D

    classDef cnnStyle   fill:#E3F2FD,stroke:#1976D2,color:#0D47A1
    classDef bayesStyle fill:#E8F5E9,stroke:#388E3C,color:#1B5E20
    classDef kbStyle    fill:#FFF3E0,stroke:#F57C00,color:#E65100
    classDef intStyle   fill:#F3E5F5,stroke:#7B1FA2,color:#4A148C

    class load,pre,infer cnnStyle
    class like,bayes bayesStyle
    class rdf,sparql,rule kbStyle
    class eng,ui intStyle
```

Trois briques indépendantes, une interface contractuelle stable entre elles. Chaque module peut être développé, testé et remplacé sans toucher aux autres. La répartition reflète aussi les compétences des quatre membres de l'équipe.

| Module | Domaine IA | Bibliothèque | Rôle |
|--------|-------|--------------|------|
| `cnn/classifier.py` | Apprentissage profond | PyTorch + torchvision | Identifier l'objet visuel |
| `bayesian/network.py` | Raisonnement probabiliste | numpy | Décider la catégorie |
| `ontology/knowledge_base.py` | Représentation des connaissances | rdflib + NetworkX | Fournir la règle de tri |
| `decision_engine.py` | — | (orchestration) | Coller les morceaux |
| `app.py` | — | Streamlit | Interface utilisateur |

---

## 1 · Ontologie RDF — donner du sens aux étiquettes

> *Quand le CNN dit « canette », la machine ne sait pas encore quoi en faire.*

Le rôle de l'ontologie est de transformer une étiquette brute en savoir actionnable : matière, catégorie de tri, conseil concret, source officielle. C'est la couche qui empêche le système d'être une boîte noire.

### Pourquoi RDF ?

Trois alternatives ont été considérées :

| Approche | Avantage | Inconvénient |
|----------|----------|--------------|
| Dict Python statique | Plus simple, zéro dépendance | Pas de requêtes complexes, pas réutilisable hors Python |
| Base SQL | Requêtes puissantes, mature | Schéma rigide, mauvais pour les relations sémantiques |
| **RDF + SPARQL** | Modélisation sémantique riche, requêtes déclaratives | Courbe d'apprentissage |

Nous avons choisi RDF parce que **c'est l'approche de référence pour la représentation des connaissances**, et parce que la nature des données (objets reliés à des matières, des catégories, des sources) cadre naturellement avec un modèle en triplets sujet-prédicat-objet.

### Le modèle de données

Chaque déchet est un nœud relié à quatre propriétés :

```python
EX = Namespace("http://uqam.ca/inf8790/waste#")

g.add((EX.canette_aluminium, RDF.type,        EX.WasteObject))
g.add((EX.canette_aluminium, EX.hasCategory,  Literal("recyclage")))
g.add((EX.canette_aluminium, EX.hasMaterial,  Literal("aluminium")))
g.add((EX.canette_aluminium, EX.hasAdvice,    Literal("Rincez avant…")))
g.add((EX.canette_aluminium, EX.hasSource,    Literal("Ville de Montréal — Bac bleu")))
```

Cinq triplets par objet, vingt objets, soit cent triplets au total. C'est minuscule à l'échelle du web sémantique, mais déjà suffisant pour démontrer la mécanique.

### Couverture

20 objets répartis sur 4 catégories, sourcés sur des références publiques :

<details>
<summary><strong>Liste complète des 20 objets</strong> (cliquer pour déplier)</summary>

| Catégorie | Objets |
|-----------|--------|
| ♻️ Recyclage (9) | canette aluminium, bouteille plastique, verre bouteille, carton propre, tetra pak, boîte conserve, pot yogourt, journal/magazine, bouteille plastique dur |
| 🌱 Compost (2) | restes alimentaires, papier essuie-tout |
| 🗑️ Déchet (5) | carton graisseux, sac plastique, styromousse, capsule café, verre brisé |
| ⚠️ Dangereux (4) | pile, ampoule, médicament, huile de cuisine |

</details>

### Comment on interroge le graphe

Une seule requête SPARQL récupère la règle complète d'un objet :

```python
query = """
SELECT ?category ?material ?advice ?source
WHERE {
    ?obj a ex:WasteObject ;
         ex:hasCategory ?category ;
         ex:hasMaterial ?material ;
         ex:hasAdvice   ?advice ;
         ex:hasSource   ?source .
    FILTER(STRENDS(STR(?obj), $class_id))
}
"""
results = _RDF_GRAPH.query(query, initBindings={"class_id": Literal(class_name)})
```

Le `FILTER(STRENDS(...))` permet de retrouver l'objet par son identifiant CNN (la dernière partie de l'URI), sans avoir à manipuler les URIs complets côté appelant.

### L'extension est triviale

Ajouter un nouvel objet à l'ontologie demande cinq lignes, sans toucher au code applicatif :

```python
{
    "id": "tetra_pak_grand_format",
    "material": "carton_composite",
    "category": "recyclage",
    "advice": "Aplatissez avant de mettre au bac bleu.",
    "source": "Ville de Montréal — Bac bleu"
},
```

C'est l'avantage central de l'approche déclarative : **les règles métier vivent en données, pas en code**. Un employé municipal pourrait éditer le fichier directement sans connaître Python.

### Et NetworkX dans tout ça ?

Le même graphe est aussi exposé en `nx.DiGraph`, ce qui permet de raisonner *structurellement* — par exemple, lister tous les objets d'une catégorie, ou trouver les nœuds racines :

```python
g = get_networkx_graph()
recyclables = nx.descendants(g, "recyclage")   # tous les objets du bac bleu
racines     = [n for n in g.nodes() if g.in_degree(n) == 0]
```

Cette double représentation (RDF pour les requêtes, NetworkX pour la topologie) coûte zéro — la conversion est faite une fois au démarrage et tient dans une fonction de 20 lignes.

---

## 2 · Réseau bayésien — décider sous incertitude

> *Le CNN dit « canette à 62 %, boîte conserve à 31 % ». Quel bac ?*

### Pourquoi pas juste prendre le top-1 du CNN ?

Pour deux raisons fondamentales :

1. **Une étiquette n'est pas une catégorie.** Une boîte de conserve et une canette aluminium sont visuellement proches, mais leurs catégories peuvent diverger selon les municipalités. Le réseau bayésien permet d'agréger plusieurs étiquettes vers leur catégorie commune.
2. **Le top-1 ne sait pas dire « je ne sais pas ».** Le CNN renverra toujours une classe avec un score, même quand l'image est floue ou montre un objet hors-domaine. Un raisonnement bayésien explicite la confiance et déclenche le statut `uncertain` ou `unknown` aux bons seuils.

### La formule

Identique à l'exemple médical classique du raisonnement bayésien, transposée au tri :

$$
P(\text{catégorie} \mid \text{objet}) = \frac{P(\text{objet} \mid \text{catégorie}) \cdot P(\text{catégorie})}{P(\text{objet})}
$$

Trois ingrédients :

| Terme | Source | Rôle |
|-------|--------|------|
| $P(\text{catégorie})$ | prior uniforme (0.25 par catégorie) | Notre ignorance initiale |
| $P(\text{objet} \mid \text{catégorie})$ | table de vraisemblance issue de l'ontologie | Le savoir métier |
| $P(\text{objet})$ | $\sum_c P(\text{objet} \mid c) \cdot P(c)$ | Normalisation (loi des probabilités totales) |

### La table de vraisemblance

Construction en deux lignes, en numpy pur :

```python
table = np.full((n_classes, n_categories), 0.05)   # bruit de base
for i, cls in enumerate(known_classes):
    rule = get_rule(cls)
    if rule:
        j = categories.index(rule["category"])
        table[i][j] = 0.80                          # haute vraisemblance
table = table / table.sum(axis=0, keepdims=True)    # normalisation par colonne
```

L'idée : si l'ontologie sait que `canette_aluminium` appartient à `recyclage`, alors *voir une canette* est très probable étant donnée la catégorie `recyclage` (0.80), et peu probable pour les trois autres catégories (0.05 chacune).

Les valeurs **0.80 et 0.05** ne sortent pas de nulle part — elles reflètent l'idée qu'on est *sûrs à 80 %* que l'ontologie est juste, et qu'on garde *5 % de bruit* pour les cas de confusion (par exemple, une boîte en métal qui pourrait être à la fois canette et conserve).

### Un exemple chiffré

<details>
<summary><strong>Détail du calcul pour une canette aluminium</strong> (cliquer pour déplier)</summary>

```
Prior uniforme        : P(c) = 0.25 pour les 4 catégories
Vraisemblance         : P(canette | recyclage) = 0.80
                        P(canette | autres)    = 0.05  (× 3)
Évidence              : P(canette) = 0.80·0.25 + 0.05·0.25·3 = 0.2375
Posterior recyclage   : (0.80 × 0.25) / 0.2375 ≈ 0.842
Posterior autres      : (0.05 × 0.25) / 0.2375 ≈ 0.053  (× 3)
```

Le réseau bayésien transforme un prior uniforme et une étiquette CNN en une distribution claire : `recyclage` à 84 %, les autres à 5 %.

</details>

### Détection d'ambiguïté

Si la confiance posterior est inférieure à **0.60**, le résultat est marqué `is_ambiguous = True`, et l'interface affiche les deux meilleures catégories au lieu d'une seule. Mieux vaut avouer l'incertitude que se tromper avec assurance.

### Une généralisation de la formule classique

L'exemple médical canonique applique Bayes sur **une seule observation** (le résultat du test). Dans notre cas, le CNN ne renvoie pas une seule classe mais une **distribution** sur plusieurs classes simultanément (pile à 0.62, ampoule à 0.31, autre à 0.07). Plutôt que d'ignorer toutes les classes sauf la dominante, nous appliquons la **marginalisation bayésienne** :

$$
P(\text{cat} \mid \text{image}) =
\sum_{\text{classe}} P(\text{cat} \mid \text{classe})
\cdot P(\text{classe} \mid \text{image})
$$

où $P(\text{classe} \mid \text{image})$ est exactement le score retourné par le CNN. Cette formulation **utilise toute la sortie du CNN**, ce qui rend l'inférence plus robuste sur les cas ambigus — par exemple deux objets de catégorie identique dont les scores se renforcent mutuellement, ou deux objets de catégorie différente dont la combinaison signale l'incertitude.

C'est mathématiquement équivalent à la marginalisation discrète sur les classes, et c'est cohérent avec l'esprit du raisonnement bayésien : intégrer toute l'information disponible plutôt que se restreindre arbitrairement.

### Pourquoi un prior uniforme ?

Idéalement, le prior $P(\text{catégorie})$ devrait refléter la fréquence réelle des déchets domestiques. Au Québec, la composition typique d'un sac de déchets est approximativement :

- ~50 % matières organiques (compost),
- ~25 % matières recyclables,
- ~22 % déchets ultimes,
- ~3 % résidus dangereux.

Avec ce prior, une canette ambiguë (CNN à 50 % canette, 40 % boîte) tomberait clairement dans le recyclage. Avec un prior uniforme, elle reste ambiguë.

Nous avons préféré le prior uniforme parce que :

1. C'est l'approche standard pour un raisonnement bayésien sans information sur la fréquence des observations.
2. Les statistiques municipales varient. Un prior appris localement (à Montréal) ne marcherait pas tel quel à Québec.
3. C'est une zone d'amélioration future, listée dans la feuille de route.

---

## 3 · CNN — reconnaître l'objet

> *Le premier maillon : transformer des pixels en étiquette.*

### Choix du modèle : MobileNetV2

| Critère | Pourquoi MobileNetV2 |
|---------|----------------------|
| 3.4 M paramètres | Tient sur un Mac sans GPU dédié |
| Pré-entraîné sur ImageNet | Le fine-tuning converge en quelques epochs |
| Entrée 224 × 224 | Compatible avec les pipelines de transfer learning standard |
| Largement utilisé | Beaucoup de tutoriels, beaucoup d'aide en cas de bug |

Nous avons brièvement considéré **EfficientNet-B0** (~5.3 M params, meilleur sur ImageNet) et **ResNet-18** (~11.7 M params, classique), mais MobileNetV2 a gagné à l'arbitrage temps-de-démo / qualité.

### Dataset : Garbage Classification (Kaggle)

8 213 images, 12 classes d'origine. Comme nos étiquettes ne correspondent pas exactement, nous avons défini un mapping :

```
battery     → pile               metal      → canette_aluminium
brown-glass → verre_bouteille    plastic    → bouteille_plastique
green-glass → verre_bouteille    cardboard  → carton_propre
white-glass → verre_brise        paper      → journal_magazine
biological  → reste_alimentaire  trash      → carton_graisseux
```

Après mapping et nettoyage : **9 classes effectives**, **6 571 images** train, **1 642 images** validation.

> [!WARNING]
> **Choix discutable assumé :** mapper `trash` (Kaggle) → `carton_graisseux` (notre ontologie) est une approximation. Le dossier `trash` contient en réalité des objets variés (plastiques sales, cartons gras, autres). Le modèle apprend à reconnaître « déchet ultime visuel » plutôt que spécifiquement le carton souillé.

### Préprocessing

```python
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

Les valeurs de normalisation (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) sont les statistiques d'ImageNet. C'est obligatoire pour profiter du pré-entraînement.

### Fine-tuning (PyTorch + MobileNetV2)

```python
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.last_channel, len(OUR_CLASSES))

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    train_one_epoch(model, train_loader, optimizer, criterion)
    val_acc = evaluate(model, val_loader)
```

Une seule ligne change vraiment quelque chose : `model.classifier[1] = nn.Linear(...)`. C'est elle qui remplace la tête de classification ImageNet (1000 classes) par notre tête à 9 classes. Le reste du réseau reste figé pour la première phase, ce qui rend l'apprentissage très rapide.

### Résultats d'entraînement

| Epoch | Loss | Acc. train | Acc. validation |
|------:|-----:|-----------:|----------------:|
| 1     | 0.59 | 81.1 %     | 85.4 %          |
| 3     | 0.22 | 92.8 %     | 90.4 %          |
| 5     | 0.18 | 94.1 %     | 89.0 %          |
| 8     | 0.10 | 96.6 %     | **93.1 %**      |
| 10    | 0.09 | 97.1 %     | 90.6 %          |

> [!IMPORTANT]
> Le modèle plafonne autour de **91 % en validation** après l'epoch 5. Continuer plus longtemps marque un début de surapprentissage (l'accuracy train continue de monter, la val redescend légèrement).

### Trois seuils, trois comportements

La sortie du CNN n'est pas utilisée brute — elle passe par trois seuils qui pilotent l'expérience utilisateur :

| Confiance maximale | Statut | Comportement de l'interface |
|--------------------|--------|-----------------------------|
| ≥ 0.70 | `ok` | Affiche la catégorie + conseil + source |
| [0.40, 0.70[ | `uncertain` | Affiche les 2 catégories les plus probables |
| < 0.40 | `unknown` | Invite l'utilisateur à reprendre la photo |

Ces seuils sont configurables dans `data/classes.json` :

```json
{
  "threshold_confident": 0.70,
  "threshold_uncertain": 0.40
}
```

Les valeurs ont été calibrées empiriquement sur quelques dizaines de photos de test. Il est probable qu'un seuil légèrement plus bas (0.65) augmenterait le rappel sans trop dégrader la précision.

### Un cas concret

```
Image       : battery4.jpg (photo d'une pile alcaline AA)
CNN         : pile → 100%
Bayésien    : dangereux → 89% de confiance
Conseil     : Déposez dans un point de collecte Call2Recycle
              (épiceries, bibliothèques)
Source      : Recyc-Québec — Résidus domestiques dangereux (RDD)
```

Une photo nette, fond uni, résultat sans ambiguïté. Le système montre tout son potentiel quand l'image est de bonne qualité. Sur une photo prise à l'arrache, fond chargé, mauvais éclairage, le statut bascule souvent en `uncertain` ou `unknown` — ce qui est **le bon comportement**, mieux vaut admettre le doute.

---

## 4 · Pipeline et interface

### `decision_engine.process()` — 50 lignes qui collent tout

```python
def process(image_path: str) -> RecommendationResult:
    # 1. CNN
    cnn_preds = classify_image(image_path)
    top_class, cnn_conf = get_top_prediction(cnn_preds)

    # 2. Bayes
    bayes_result = infer_category(cnn_preds)

    # 3. Ontologie
    rule = get_rule(top_class)

    # 4. Construction du résultat + statut (ok / uncertain / unknown)
    return RecommendationResult(...)
```

C'est un orchestrateur, pas un cerveau. Il ne contient aucune logique métier — il appelle les trois modules dans l'ordre, lit leurs sorties, et applique les trois seuils. La séparation est volontaire : si demain le CNN devient un transformer ou si Bayes devient un MCMC, `process` n'a pas à changer.

### Streamlit — trois écrans, trois scénarios

L'interface gère trois cas qui couvrent à elle seules tout le spectre des entrées :

<details>
<summary><strong>Cas confiant</strong> (confiance ≥ 70 %)</summary>

Bandeau coloré centré (vert recyclage, vert clair compost, gris déchet, orange dangereux), conseil concret, source citée. C'est le cas le plus fréquent en démonstration.

```python
st.markdown(f"""
    <div style='background: {color}18; border: 2px solid {color};
                border-radius: 12px; padding: 16px;'>
        <div style='font-size: 2.5rem;'>{icon}</div>
        <div style='font-size: 1.4rem; color: {color};'>
            {result.best_category.upper()}
        </div>
        <div style='font-size: 0.85rem; color: #888;'>
            Confiance : {result.bayesian_confidence:.0%}
        </div>
    </div>
""", unsafe_allow_html=True)
```

</details>

<details>
<summary><strong>Cas incertain</strong> (40 % – 70 %)</summary>

Affichage des **deux catégories les plus probables** avec leurs pourcentages. L'utilisateur lit, regarde l'objet, tranche.

```python
sorted_cats = sorted(result.category_probabilities.items(),
                     key=lambda x: x[1], reverse=True)[:2]
for cat, prob in sorted_cats:
    icon = CATEGORY_ICONS.get(cat, "")
    st.write(f"{icon} **{cat}** : {prob:.0%}")
```

Le système ne ment pas sur ses limites — c'est une décision éthique autant qu'ergonomique.

</details>

<details>
<summary><strong>Cas inconnu</strong> (< 40 %)</summary>

Message d'erreur amical : *Objet non reconnu. Confiance trop faible pour une recommandation fiable. Consultez le guide de tri de votre municipalité.* Aucune recommandation hasardeuse n'est faite.

</details>

### Panneau de débogage

Un `st.expander` reploie sous chaque résultat un panneau technique avec :

- les top-5 prédictions CNN,
- les probabilités bayésiennes par catégorie en bar chart,
- la sortie textuelle de `format_result(result)`.

Très utile pour expliquer le pipeline en démo, et pour calibrer les seuils.

---

## Côté ingénierie — tests et CI

L'aspect IA du projet est important, mais ce qui le rend **livrable** c'est l'ingénierie autour. Voici comment on s'y est pris.

### 74 tests, exécutés en moins d'une seconde

| Module | Tests | Stratégie |
|--------|------:|-----------|
| `test_knowledge_base.py` | 20 | Couvre `get_rule`, `get_all_classes`, `get_prior_probabilities`, structure des règles, somme des priors. |
| `test_cnn_classifier.py` | 17 | Vérifie l'interface contractuelle (signatures, types, plages de valeurs). Pas de modèle réel. |
| `test_bayesian_network.py` | 17 | Sémantique du résultat (canette → recyclage, pile → dangereux), normalisation, ambiguïté. |
| `test_decision_engine.py` | 20 | Tests d'intégration bout-en-bout sur les 3 statuts. |
| **Total** | **74** | **~1 s** |

Les tests d'intégration mockent le CNN via `monkeypatch` (le pipeline reçoit des prédictions déterministes). Les autres modules tournent en conditions réelles. C'est un **choix volontaire** :

- Les tests valident le contrat des fonctions, pas la qualité du modèle.
- Ils tournent en CI sans GPU, sans dépendance ML lourde, sans réseau.
- Un test ML qui dépend de PyTorch et d'un fichier `.pt` de 14 MB serait fragile et lent.

Quelques tests CNN avec le vrai modèle existent (`TestClassifyImageReal`) mais sont gardés par un `pytest.mark.skipif` qui les désactive si torch ou le checkpoint sont absents — ils tournent uniquement sur les machines équipées.

### CI GitHub Actions

Le workflow `.github/workflows/ci.yml` se déclenche sur chaque push et chaque PR vers `main` ou `dev`. Il fait :

1. **Checkout** du code.
2. **Setup Python 3.11** avec cache pip.
3. **Install** des dépendances (`pip install -r requirements.txt`).
4. **Tests par module** avec `pytest --tb=short` (4 jobs nommés explicitement, plus lisible dans l'UI GitHub).
5. **Coverage report** (non-bloquant) avec `--cov=src --cov-report=term-missing --cov-report=xml`.
6. **Upload** de l'artefact coverage (rétention 7 jours).
7. Job parallèle `lint` (flake8, non-bloquant — n'empêche pas le merge si le style est imparfait).

Les protections de branches (`main` et `dev`) imposent :

- pas de push direct,
- au moins une review du CODEOWNERS,
- les status checks CI doivent passer,
- pas de force-push, pas de suppression.

### Hooks Git partagés

Le hook `commit-msg` dans `.githooks/` est versionné et activé par chaque membre via `git config core.hooksPath .githooks`. Il valide :

- titre ≤ 50 caractères,
- titre commence par une majuscule,
- corps ≤ 72 caractères par ligne.

Avec quatre développeurs en parallèle, c'est l'outil qui a le mieux unifié l'historique sans réunion ni rappel à l'ordre.

---

## Ce qui a marché, ce qui n'a pas marché

### Ce qui a bien marché

- **Découpage clair des responsabilités.** Quatre modules, quatre membres, quatre interfaces contractuelles documentées dès le premier jour. Aucun blocage entre les modules pendant les trois semaines de développement.
- **Squelette + stubs dès le premier jour.** Chaque membre a livré une signature avec `raise NotImplementedError`, ce qui a permis aux autres modules de se compiler et au CI de tourner avant la moindre implémentation.
- **Le hook de commit.** Cinq lignes de bash qui ont sauvé une dizaine de PRs avec des messages mal formatés.
- **Transfer learning en moins d'une heure.** MobileNetV2 + Adam + 10 epochs = 91 % en validation. Pas eu à inventer d'architecture.
- **L'ontologie déclarative.** Ajouter, modifier ou retirer une règle ne demande aucun changement de code. Très satisfaisant en termes de séparation données / logique.

### Ce qui a moins marché

- **9 classes sur 20.** Le dataset Kaggle ne couvre pas les 11 autres objets de l'ontologie (tetra pak, capsule café, médicament, ampoule…). Le pipeline est plus large que le modèle. Une collecte manuelle d'environ 500 photos compléterait l'écart.
- **Robustesse photo.** Le modèle réagit mal aux fonds chargés, à la faible lumière, aux objets coupés. C'est typique d'un dataset propre comme Garbage Classification. Une augmentation plus agressive (color jitter, blur, rotation) lors du fine-tuning aiderait.
- **Le mapping `trash` → `carton_graisseux`.** Approximation grossière qui fait apprendre au modèle « déchet visuel hétérogène » plutôt que spécifiquement le carton souillé. À refaire avec un dataset dédié.
- **Le prior uniforme.** Mathématiquement propre, mais sous-optimal. En production, on voudrait apprendre les priors sur des stats municipales.
- **Les seuils 0.40 / 0.70 calibrés à la main.** Ça marche, mais une calibration sur une vraie courbe ROC donnerait des seuils plus défendables.

### Ce qu'on a appris à ses dépens

- **Sauvegarder le mapping de classes avec le modèle.** On a perdu trois heures parce que `model.classifier[1]` avait été ré-instancié sans préserver l'ordre des classes lors du chargement. Désormais on sauvegarde `{"model_state": ..., "our_classes": [...]}`.
- **Normalisation par colonne dans la table de vraisemblance.** Notre première version normalisait chaque colonne, ce qui faisait collapser le signal quand toutes les classes top du CNN étaient dans la même catégorie (ex: trois recyclables). Le fix : marginaliser sur toutes les classes du CNN au lieu de prendre uniquement la dominante.
- **Streamlit n'aime pas les emojis dans `st.markdown` sous `unsafe_allow_html`.** Quelques heures perdues à comprendre pourquoi le rendu était cassé.

---

## Lessons learned

Trois prises de recul après le projet :

### 1. La complémentarité IA / ingénierie

Un CNN à 91 % d'accuracy ne donne pas un produit fini. Le bayes et l'ontologie sont des couches d'**ingénierie** au-dessus du modèle qui transforment une étiquette en recommandation actionnable. Sans ces couches, on aurait une démo de classification ; avec elles, on a un assistant.

### 2. Contrats > implémentations

Une fonction définie comme `def foo() -> dict | None: raise NotImplementedError(...)` est suffisante pour que le reste du pipeline se compile, que le CI tourne, et que les autres membres construisent dessus. Les implémentations arrivent ensuite, sans casser personne. Définir l'interface avant le code, c'est ce qui a permis à quatre développeurs de travailler en parallèle dès le premier jour.

### 3. Petites règles, grosse différence

Les hooks de commit, la convention des branches, le format du dataclass — chaque règle prise individuellement est triviale. L'effet cumulé sur la qualité de l'historique Git, la lisibilité des PRs et la confiance dans le code est énorme.

---

## Pour aller plus loin

### Améliorations identifiées

| Priorité | Tâche | Effort estimé |
|---------:|-------|---------------|
| Haute | Collecter ~500 photos pour les 11 classes manquantes | 2-3 semaines |
| Haute | Augmentation de données plus agressive (color jitter, mixup) | 1 jour |
| Moyenne | Apprendre les priors bayésiens sur stats municipales | 1 semaine |
| Moyenne | Comparer EfficientNet-B0 et ResNet-18 sur le même split | 2 jours |
| Moyenne | Calibrer les seuils sur courbe ROC | 1 jour |
| Basse | Déployer une démo publique (Streamlit Cloud) | 2 heures |
| Basse | Internationaliser l'ontologie (autres villes) | 1 semaine |
| Basse | Ajouter un feedback utilisateur | 3 jours |

### Pistes plus expérimentales

- **Apprentissage actif.** L'utilisateur signale les erreurs ; le système réentraîne périodiquement sur les corrections.
- **Approche multi-modale.** Combiner image + texte (l'utilisateur peut taper « bouteille ») pour les cas ambigus.
- **Capture caméra en direct.** Extension navigateur ou app mobile pour scanner sans uploader manuellement.

### Lectures recommandées

- Howard, A.G. et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* arXiv:1704.04861
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems.* Morgan Kaufmann.
- W3C (2014). *RDF 1.1 Concepts and Abstract Syntax.* https://www.w3.org/TR/rdf11-concepts/
- DuCharme, B. (2013). *Learning SPARQL.* O'Reilly Media.

---

## Reproduire les résultats

> [!TIP]
> Sans modèle entraîné localement, l'interface peut quand même se lancer mais les vraies prédictions échoueront. Les tests, eux, tournent sans dépendance ML — voir ci-dessous.

```bash
# 1. Cloner et installer
git clone <repo>
cd waste-sorter-ai
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Tests (74 cas, ~1 s)
pytest tests/ -v

# 3. Lancer l'interface
streamlit run src/app.py
```

Pour réentraîner le CNN à partir de zéro :

```bash
# Télécharger le dataset Kaggle
kaggle datasets download -d mostafaabla/garbage-classification
unzip garbage-classification.zip -d data/garbage_classification/

# Mapper vers data/train_ready/<classe>/ selon le mapping documenté

# Entraîner
python -m src.cnn.train
# → data/model/waste_classifier.pt
```

---

## Crédits et références

### Équipe

| Membre | Module |
|--------|--------|
| Bakomen Tatto Paul Christian | CNN Classifier |
| Kokou Edem Antony Hounakey-Akakpo | Réseau bayésien |
| José David Cadena Díaz | Ontologie / Knowledge Base |
| Guy Olivier Yanouba Millimouno | Intégration & Interface |

Projet de session pour **INF8790 — Fondements de l'Intelligence Artificielle**, UQAM, Hiver 2026.

### Sources des règles de tri

- [Ville de Montréal — Que mettre dans le bac bleu](https://montreal.ca/articles/que-mettre-dans-le-bac-bleu)
- [Ville de Montréal — Collecte des matières organiques](https://montreal.ca/articles/la-collecte-des-matieres-organiques)
- [Ville de Montréal — Éco-centres](https://montreal.ca/articles/les-eco-centres)
- [Recyc-Québec — Quoi mettre dans mon bac](https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/quoi-mettre-dans-mon-bac)
- [Recyc-Québec — Résidus domestiques dangereux](https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/residus-domestiques-dangereux)

### Données

- [Garbage Classification — Kaggle (mostafaabla)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) — 8 213 images, 12 classes, licence CC0.

### Outils

- [PyTorch](https://pytorch.org) — fine-tuning CNN
- [rdflib](https://rdflib.readthedocs.io) — graphe RDF + SPARQL
- [NetworkX](https://networkx.org) — graphe orienté
- [numpy](https://numpy.org) — calcul bayésien
- [Streamlit](https://streamlit.io) — interface
- [pytest](https://docs.pytest.org) — tests

Distribué sous licence MIT.

---

<div align="center">

*Si ce billet vous a été utile, le code est sur GitHub et les contributions sont bienvenues.*

[Retour en haut](#waste-sorter-ai--combiner-trois-ia-pour-bien-jeter)

</div>
