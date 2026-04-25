"""
Module : Knowledge Base (Ontologie des dechets)
Responsable : Membre C
Technologie : Representation des connaissances — Semaine 3

Approche : rdflib (Graph RDF + requetes SPARQL) et NetworkX (DiGraph),
selon l'approche du labo 03 du cours.

Reference labo 03 :
  - rdflib : Graph, Literal, RDF, URIRef, Namespace, FOAF
  - NetworkX : DiGraph, descendants, in_degree
  - Requetes SPARQL pour acceder aux donnees

Le graphe RDF encode :
  Objet -> hasMaterial -> Matiere
  Objet -> hasCategory -> Categorie
  Objet -> hasAdvice   -> Conseil
  Objet -> hasSource   -> Source

Interface contractuelle (NE PAS MODIFIER la signature des fonctions publiques) :
  get_rule(class_name: str) -> dict | None
  get_all_classes() -> list[str]
  get_prior_probabilities(class_name: str) -> dict[str, float]
  get_categories() -> list[str]

Statut actuel : SQUELETTE — signatures a implementer par Membre C.

TODO (Membre C) :
  1. Implementer _build_rdf_graph() avec les 20 objets sources
     (voir data/ontology.json pour la liste de reference)
  2. Implementer _build_networkx_graph() pour la visualisation
  3. Definir _MOCK_PRIORS : priors bayesiens par objet
     (4 valeurs par objet, somme = 1.0)
  4. Implementer les fonctions de l'API publique
  5. Verifier les sources (Ville de Montreal / Recyc-Quebec)

Sources officielles :
  - Ville de Montreal — Bac bleu :
      https://montreal.ca/articles/que-mettre-dans-le-bac-bleu
  - Ville de Montreal — Matieres organiques :
      https://montreal.ca/articles/la-collecte-des-matieres-organiques
  - Ville de Montreal — Eco-centres :
      https://montreal.ca/articles/les-eco-centres
  - Recyc-Quebec — Quoi mettre dans le bac :
      https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/quoi-mettre-dans-mon-bac
  - Recyc-Quebec — Residus domestiques dangereux :
      https://www.recyc-quebec.gouv.qc.ca/citoyens/mieux-gerer-mes-matieres/residus-domestiques-dangereux
"""

from __future__ import annotations
import sys
from pathlib import Path

# -- Bibliotheques du labo 03 -----------------------------------------------
import networkx as nx
from rdflib import Graph, Literal, RDF, Namespace  # noqa: F401
from rdflib.namespace import FOAF  # noqa: F401

# -- Namespace local (identique au labo 03 — Data Fabric) -------------------
EX = Namespace("http://uqam.ca/inf8790/waste#")

# -- Categories de tri valides ----------------------------------------------
VALID_CATEGORIES = ["recyclage", "compost", "dechet", "dangereux"]


# ==========================================================================
# INTERFACE PUBLIQUE
# ==========================================================================
def get_rule(class_name: str) -> dict | None:
    """
    Requête SPARQL sur le graphe RDF pour récupérer la règle d'un objet.
    Style labo 03 — Data Fabric.

    TODO (Membre C) :
      - Ajouter tous les objets dans _build_rdf_graph()
      - La requête SPARQL est déjà correcte, pas besoin de la modifier

    Args:
        class_name : identifiant CNN (ex: "canette_aluminium")

    Returns:
        dict{material, category, advice, source} ou None si inconnu
    """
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
    results = list(_RDF_GRAPH.query(
        query,
        initNs={"ex": EX},
        initBindings={"class_id": Literal(class_name)}
    ))

    if not results:
        return None

    row = results[0]
    return {
        "category": str(row.category),
        "material": str(row.material),
        "advice":   str(row.advice),
        "source":   str(row.source),
    }


def get_all_classes() -> list[str]:
    """
    Requête SPARQL pour lister tous les objets connus.

    TODO (Membre C) :
      - S'assurer que chaque classe ici correspond à une classe CNN
        dans data/classes.json

    Returns:
        list[str] — identifiants des objets (ex: ["canette_aluminium", ...])
    """
    query = """
    SELECT ?obj
    WHERE { ?obj a ex:WasteObject . }
    """
    return [
        str(row.obj).split("#")[-1]
        for row in _RDF_GRAPH.query(query, initNs={"ex": EX})
    ]


def get_prior_probabilities(class_name: str) -> dict[str, float]:
    """
    Probabilités a priori P(catégorie | objet) pour le réseau bayésien.

    TODO (Membre C) :
      - Compléter _MOCK_PRIORS pour tous les objets ajoutés
      - Méthode : encoder la règle principale à 0.90+ et distribuer
        le reste sur les autres catégories
      - Vérifier que chaque entrée somme à 1.0

    Args:
        class_name : identifiant CNN

    Returns:
        dict[str, float] — {catégorie: probabilité}, somme = 1.0
    """
    return _MOCK_PRIORS.get(class_name, _DEFAULT_PRIOR)


def get_categories() -> list[str]:
    """Retourne les 4 categories de tri valides."""
    return VALID_CATEGORIES.copy()


def category_exists(category: str) -> bool:
    """Verifie qu'une categorie est valide."""
    return category in VALID_CATEGORIES


def get_networkx_graph() -> nx.DiGraph:
    """
    Retourne le graphe NetworkX (pour visualisation / blog).

    Exemple d'utilisation (style labo 03) :
      g = get_networkx_graph()
      descendants_recyclage = nx.descendants(g, "recyclage")
      racines = [n for n in g.nodes() if g.in_degree(n) == 0]
    """
    return _NX_GRAPH


def reload() -> None:
    """Recharge les graphes RDF et NetworkX (utile en développement)."""
    global _RDF_GRAPH, _NX_GRAPH
    _RDF_GRAPH = _build_rdf_graph()
    _NX_GRAPH  = _build_networkx_graph(_RDF_GRAPH)


# ══════════════════════════════════════════════════════════════════════════════
# CONSTRUCTION DU GRAPHE RDF (style labo 03 — Data Fabric)
# Ce graphe est construit en mémoire au démarrage.
# Membre C doit compléter les triplets RDF avec les 20 objets finaux.
# ══════════════════════════════════════════════════════════════════════════════
def _build_rdf_graph() -> Graph:
    """
    Construit le graphe RDF des règles de tri.

    Basé sur le style du labo 03 (Data Fabric) :
      g = Graph()
      EX = Namespace("http://uqam.ca/inf8790/waste#")
      g.add((sujet, prédicat, objet))

    TODO (Membre C) :
      - Compléter avec les 20 objets finaux
      - Vérifier les sources (Ville de Montréal / Recyc-Québec)
      - Ajouter les triplets manquants pour chaque objet

    Retourne : rdflib.Graph peuplé
    """
    g = Graph()
    g.bind("ex", EX)
    g.bind("foaf", FOAF)

    # ── Règles de tri — 20 objets sourcés ────────────────────────────────────
    # Format des triplets RDF :
    #   (EX.nom_objet, EX.hasCategory, Literal("catégorie"))
    #   (EX.nom_objet, EX.hasMaterial, Literal("matière"))
    #   (EX.nom_objet, EX.hasAdvice,   Literal("conseil"))
    #   (EX.nom_objet, EX.hasSource,   Literal("source"))

    _rules = [
        # ── Recyclage (bac bleu) ─────────────────────────────────────────────
        {
            "id": "canette_aluminium",
            "material": "aluminium",
            "category": "recyclage",
            "advice": "Rincez rapidement avant de déposer dans le bac bleu.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "bouteille_plastique",
            "material": "plastique_PET",
            "category": "recyclage",
            "advice": "Videz et rincez. Le bouchon peut rester sur la bouteille.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "verre_bouteille",
            "material": "verre",
            "category": "recyclage",
            "advice": "Rincez. Ne mettez pas de bouchon métallique à l'intérieur.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "carton_propre",
            "material": "carton",
            "category": "recyclage",
            "advice": "Aplatissez le carton. Assurez-vous qu'il soit sec et propre.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "tetra_pak",
            "material": "carton_composite",
            "category": "recyclage",
            "advice": "Rincez et aplatissez. Accepté dans le bac bleu à Montréal.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "boite_conserve",
            "material": "acier",
            "category": "recyclage",
            "advice": "Rincez la boîte. Le couvercle peut rester attaché.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "pot_yogourt",
            "material": "plastique_PP",
            "category": "recyclage",
            "advice": "Rincez le pot. Le couvercle en aluminium est aussi recyclable.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "journal_magazine",
            "material": "papier",
            "category": "recyclage",
            "advice": "Déposez à plat dans le bac bleu. Pas besoin de retirer les agrafes.",
            "source": "Ville de Montréal — Bac bleu"
        },
        {
            "id": "bouteille_plastique_dur",
            "material": "plastique_HDPE",
            "category": "recyclage",
            "advice": "Rincez et écrasez si possible pour économiser de l'espace.",
            "source": "Ville de Montréal — Bac bleu"
        },
        # ── Compost (bac brun) ───────────────────────────────────────────────
        {
            "id": "reste_alimentaire",
            "material": "organique",
            "category": "compost",
            "advice": "Déposez dans le bac brun. Peut être emballé dans du papier journal.",
            "source": "Ville de Montréal — Collecte matières organiques"
        },
        {
            "id": "papier_essuietout",
            "material": "papier_organique",
            "category": "compost",
            "advice": "Papier essuie-tout usagé accepté dans le bac brun.",
            "source": "Ville de Montréal — Collecte matières organiques"
        },
        # ── Déchet (bac noir / ordures) ──────────────────────────────────────
        {
            "id": "carton_graisseux",
            "material": "carton_contamine",
            "category": "dechet",
            "advice": "Le carton souillé de gras n'est pas recyclable. Ordures ménagères.",
            "source": "Recyc-Québec — Quoi mettre dans le bac"
        },
        {
            "id": "sac_plastique",
            "material": "plastique_film",
            "category": "dechet",
            "advice": "Ne pas mettre dans le bac bleu. Certaines épiceries ont des collectes.",
            "source": "Recyc-Québec — Quoi mettre dans le bac"
        },
        {
            "id": "styromousse",
            "material": "polystyrene",
            "category": "dechet",
            "advice": "Non recyclable en bac bleu. Réduire son utilisation à la source.",
            "source": "Recyc-Québec — Quoi mettre dans le bac"
        },
        {
            "id": "capsule_cafe",
            "material": "aluminium_composite",
            "category": "dechet",
            "advice": "Non recyclable en bac standard. Cherchez un programme de reprise fabricant.",
            "source": "Recyc-Québec — Quoi mettre dans le bac"
        },
        {
            "id": "verre_brise",
            "material": "verre_brise",
            "category": "dechet",
            "advice": "Emballez dans du papier journal et mettez aux ordures. Dangereux en bac bleu.",
            "source": "Recyc-Québec — Quoi mettre dans le bac"
        },
        # ── Dangereux (RDD / éco-centre) ─────────────────────────────────────
        {
            "id": "pile",
            "material": "pile_alcaline",
            "category": "dangereux",
            "advice": "Déposez dans un point de collecte Call2Recycle (épiceries, bibliothèques).",
            "source": "Recyc-Québec — Résidus domestiques dangereux (RDD)"
        },
        {
            "id": "ampoule",
            "material": "verre_mercure",
            "category": "dangereux",
            "advice": "Déposez à l'éco-centre ou dans un point de collecte SARCAN.",
            "source": "Recyc-Québec — Résidus domestiques dangereux (RDD)"
        },
        {
            "id": "medicament",
            "material": "pharmaceutique",
            "category": "dangereux",
            "advice": "Retournez à la pharmacie. Programme de récupération des médicaments.",
            "source": "Recyc-Québec — Résidus domestiques dangereux (RDD)"
        },
        {
            "id": "huile_cuisine",
            "material": "huile_vegetale_usagee",
            "category": "dangereux",
            "advice": "Apportez à l'éco-centre de votre arrondissement (Montréal).",
            "source": "Ville de Montréal — Éco-centres"
        },
    ]

    for rule in _rules:
        obj_uri = EX[rule["id"]]
        g.add((obj_uri, RDF.type, EX.WasteObject))
        g.add((obj_uri, EX.hasCategory, Literal(rule["category"])))
        g.add((obj_uri, EX.hasMaterial, Literal(rule["material"])))
        g.add((obj_uri, EX.hasAdvice,   Literal(rule["advice"])))
        g.add((obj_uri, EX.hasSource,   Literal(rule["source"])))

    return g


def _build_networkx_graph(rdf_graph: Graph) -> nx.DiGraph:
    """
    Construit un graphe NetworkX depuis le graphe RDF.
    Style labo 03 : nx.DiGraph() avec add_nodes_from et add_edge.

    Permet de :
      - Visualiser les relations entre objets et catégories
      - Trouver les descendants d'une catégorie
      - Identifier les nœuds racines (ancêtres ultimes, in_degree == 0)

    TODO (Membre C) :
      - Enrichir ce graphe pour la visualisation dans le blog
      - Exemple du labo 03 :
          graphe.add_edge("canette_aluminium", "recyclage", relation="appartient_à")
          ancetres = [n for n in graphe.nodes() if graphe.in_degree(n) == 0]
    """
    graphe = nx.DiGraph()

    query = """
    SELECT ?objet ?categorie ?matiere
    WHERE {
        ?objet a ex:WasteObject ;
               ex:hasCategory ?categorie ;
               ex:hasMaterial ?matiere .
    }
    """
    for row in rdf_graph.query(query, initNs={"ex": EX}):
        obj_id = str(row.objet).split("#")[-1]
        cat    = str(row.categorie)
        mat    = str(row.matiere)
        graphe.add_node(obj_id, type="object")
        graphe.add_node(cat,    type="category")
        graphe.add_node(mat,    type="material")
        graphe.add_edge(obj_id, cat, relation="appartient_a")
        graphe.add_edge(obj_id, mat, relation="compose_de")

    return graphe

# ── Initialisation au démarrage ───────────────────────────────────────────────
_RDF_GRAPH: Graph      = _build_rdf_graph()
_NX_GRAPH:  nx.DiGraph = _build_networkx_graph(_RDF_GRAPH)


# ══════════════════════════════════════════════════════════════════════════════
# MOCK — Probabilités a priori
# Membre C doit compléter pour les objets ajoutés
# ══════════════════════════════════════════════════════════════════════════════
_MOCK_PRIORS: dict[str, dict[str, float]] = {
    "canette_aluminium":   {"recyclage": 0.92, "dechet": 0.05, "compost": 0.01, "dangereux": 0.02},
    "bouteille_plastique": {"recyclage": 0.88, "dechet": 0.10, "compost": 0.01, "dangereux": 0.01},
    "verre_bouteille":     {"recyclage": 0.90, "dechet": 0.08, "compost": 0.01, "dangereux": 0.01},
    "carton_propre":       {"recyclage": 0.85, "dechet": 0.12, "compost": 0.02, "dangereux": 0.01},
    "tetra_pak":           {"recyclage": 0.80, "dechet": 0.16, "compost": 0.02, "dangereux": 0.02},
    "boite_conserve":      {"recyclage": 0.91, "dechet": 0.07, "compost": 0.01, "dangereux": 0.01},
    "pot_yogourt":         {"recyclage": 0.86, "dechet": 0.12, "compost": 0.01, "dangereux": 0.01},
    "journal_magazine":    {"recyclage": 0.93, "dechet": 0.05, "compost": 0.01, "dangereux": 0.01},
    "bouteille_plastique_dur": {"recyclage": 0.87, "dechet": 0.10, "compost": 0.02, "dangereux": 0.01},
    "reste_alimentaire":   {"recyclage": 0.02, "dechet": 0.10, "compost": 0.87, "dangereux": 0.01},
    "papier_essuietout":   {"recyclage": 0.03, "dechet": 0.10, "compost": 0.86, "dangereux": 0.01},
    "carton_graisseux":    {"recyclage": 0.10, "dechet": 0.85, "compost": 0.04, "dangereux": 0.01},
    "sac_plastique":       {"recyclage": 0.10, "dechet": 0.87, "compost": 0.02, "dangereux": 0.01},
    "styromousse":         {"recyclage": 0.05, "dechet": 0.92, "compost": 0.02, "dangereux": 0.01},
    "capsule_cafe":        {"recyclage": 0.15, "dechet": 0.80, "compost": 0.02, "dangereux": 0.03},
    "verre_brise":         {"recyclage": 0.05, "dechet": 0.92, "compost": 0.02, "dangereux": 0.01},
    "pile":                {"recyclage": 0.02, "dechet": 0.08, "compost": 0.00, "dangereux": 0.90},
    "ampoule":             {"recyclage": 0.02, "dechet": 0.15, "compost": 0.00, "dangereux": 0.83},
    "medicament":          {"recyclage": 0.01, "dechet": 0.09, "compost": 0.00, "dangereux": 0.90},
    "huile_cuisine":       {"recyclage": 0.01, "dechet": 0.15, "compost": 0.00, "dangereux": 0.84},
}

_DEFAULT_PRIOR: dict[str, float] = {
    "recyclage": 0.40, "dechet": 0.40, "compost": 0.10, "dangereux": 0.10
}