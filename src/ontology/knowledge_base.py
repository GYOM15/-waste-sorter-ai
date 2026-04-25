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


# ==========================================================================
# HELPERS PRIVES — Construction du graphe RDF et NetworkX
# ==========================================================================
def _build_rdf_graph() -> Graph:
    """
    Construit le graphe RDF des 20 regles de tri (style labo 03).

    TODO (Membre C) : lire data/ontology.json et ajouter les 4 triplets
    (hasCategory, hasMaterial, hasAdvice, hasSource) pour chaque objet.
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer _build_rdf_graph."
    )


def _build_networkx_graph(rdf_graph: Graph) -> nx.DiGraph:
    """
    Construit un DiGraph NetworkX a partir du graphe RDF (style labo 03).

    TODO (Membre C) : requete SPARQL (objet, categorie, matiere), ajouter
    noeuds et aretes typees ("appartient_a", "compose_de").
    """
    raise NotImplementedError(
        "TODO (Membre C) : implementer _build_networkx_graph."
    )
