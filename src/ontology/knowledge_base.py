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

# -- Bibliotheques du labo 03 -----------------------------------------------
import networkx as nx
from rdflib import Graph, Literal, RDF, Namespace
from rdflib.namespace import FOAF

# -- Namespace local (identique au labo 03 — Data Fabric) -------------------
EX = Namespace("http://uqam.ca/inf8790/waste#")

# -- Categories de tri valides ----------------------------------------------
VALID_CATEGORIES = ["recyclage", "compost", "dechet", "dangereux"]


# ==========================================================================
# INTERFACE PUBLIQUE
# ==========================================================================
def get_rule(class_name: str) -> dict | None:
    """
    Retourne la regle de tri associee a un objet.

    Args:
        class_name : identifiant CNN (ex: "canette_aluminium")

    Returns:
        dict{material, category, advice, source} ou None si inconnu

    TODO (Membre C) : executer une requete SPARQL sur le graphe RDF
    pour recuperer les 4 proprietes de l'objet.
    """
    raise NotImplementedError("TODO (Membre C) : implementer get_rule.")


def get_all_classes() -> list[str]:
    """
    Liste tous les identifiants d'objets connus dans l'ontologie.

    Returns:
        list[str] — ex: ["canette_aluminium", "bouteille_plastique", ...]

    TODO (Membre C) : executer une requete SPARQL pour lister
    tous les sujets de type ex:WasteObject.
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer get_all_classes."
    )


def get_prior_probabilities(class_name: str) -> dict[str, float]:
    """
    Probabilites a priori P(categorie | objet) pour le reseau bayesien.

    Args:
        class_name : identifiant CNN

    Returns:
        dict[str, float] — {categorie: probabilite}, somme = 1.0

    TODO (Membre C) : retourner les priors du dict _MOCK_PRIORS
    (a definir), ou un prior par defaut si la classe est inconnue.
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer get_prior_probabilities."
    )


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

    TODO (Membre C) : retourner le graphe construit par
    _build_networkx_graph().
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer get_networkx_graph."
    )


def reload() -> None:
    """
    Recharge les graphes RDF et NetworkX depuis zero.

    Utile en developpement quand on modifie les regles de tri
    et qu'on veut rafraichir sans redemarrer l'interpreteur.

    TODO (Membre C) : reconstruire _RDF_GRAPH et _NX_GRAPH.
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer reload."
    )


# ==========================================================================
# HELPERS PRIVES — Construction du graphe RDF et NetworkX
# ==========================================================================
def _build_rdf_graph() -> Graph:
    """
    Construit le graphe RDF des regles de tri.

    Style labo 03 (Data Fabric) — pour chaque objet, ajouter les 4 triplets :
      (EX.nom_objet, RDF.type,        EX.WasteObject)
      (EX.nom_objet, EX.hasCategory,  Literal("categorie"))
      (EX.nom_objet, EX.hasMaterial,  Literal("matiere"))
      (EX.nom_objet, EX.hasAdvice,    Literal("conseil"))
      (EX.nom_objet, EX.hasSource,    Literal("source"))

    TODO (Membre C) :
      1. Lire data/ontology.json (reference des 20 regles)
      2. Pour chaque objet, ajouter les triplets au Graph
      3. Verifier que chaque source correspond a une URL officielle

    Returns:
        rdflib.Graph peuple avec les 20 objets
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer _build_rdf_graph."
    )


def _build_networkx_graph(rdf_graph: Graph) -> nx.DiGraph:
    """
    Construit un DiGraph NetworkX a partir du graphe RDF.

    Style labo 03 — chaque objet devient un noeud relie a sa categorie
    et a sa matiere par des aretes typees :
      graphe.add_edge(obj, categorie, relation="appartient_a")
      graphe.add_edge(obj, matiere,   relation="compose_de")

    TODO (Membre C) :
      1. Executer une requete SPARQL sur rdf_graph pour recuperer
         (?objet, ?categorie, ?matiere)
      2. Ajouter noeuds et aretes dans le DiGraph
      3. Typer les noeuds (type="object" | "category" | "material")

    Args:
        rdf_graph : le graphe RDF peuple par _build_rdf_graph()

    Returns:
        networkx.DiGraph pret pour la visualisation
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer _build_networkx_graph."
    )
