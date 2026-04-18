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
