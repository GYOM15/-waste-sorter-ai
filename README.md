# ♻️ Waste Sorter AI

**AI-powered waste sorting assistant** — identifies a household waste item from a photo and recommends the proper sorting category with a sourced justification.

> Projet de session — INF8790 Fondements de l'Intelligence Artificielle | UQAM | Hiver 2026

---

## Overview

Three AI technologies collaborate in a single pipeline:

| Technology | Purpose | Course |
|------------|---------|--------|
| CNN (MobileNetV2) | Identify the object in the photo | Semaine 7 |
| Bayesian network (numpy) | Compute the most likely category | Semaine 4 |
| RDF ontology (rdflib + SPARQL) | Provide sorting rules and advice | Semaine 3 |

> 🚧 **Work in progress** — skeleton being built incrementally.
> Modules will be implemented by team members as they land.

## Quickstart

```bash
git clone <url>
cd waste-sorter-ai
make setup
source .venv/bin/activate
```

`make setup` creates the virtualenv, installs all dev dependencies and activates the shared git hooks in one shot.

## Useful commands

```bash
make setup      # First-time setup (venv + deps + hooks)
make test       # Run pytest
make lint       # Run flake8
make run        # Launch the Streamlit app
make clean      # Remove venv and caches
```

## Commit conventions

A shared git hook (`.githooks/commit-msg`) enforces these rules:

- **Title**: max 50 chars, starts with an uppercase letter
- **Body**: max 72 chars per line
- **Language**: English

```
Good:  Add Bayesian inference with numpy
Bad:   added bayesian inference with numpy (lowercase)
Bad:   Add Bayesian inference with numpy for waste sorting pipeline (too long)
```

## Branching

- `main` — stable, protected
- `dev` — integration, protected
- `feature/xxx` — feature branches, merged into `dev` via PR

All PRs require review from the project lead before merging.

## Team

<!-- TODO: replace with real names and GitHub handles -->

| Member | Module | GitHub |
|--------|--------|--------|
| Prenom Nom | CNN Classifier | [@github](https://github.com/github) |
| Prenom Nom | Bayesian Network | [@github](https://github.com/github) |
| Prenom Nom | Ontology / Knowledge Base | [@github](https://github.com/github) |
| Prenom Nom | Integration & Interface | [@github](https://github.com/github) |

## License

Distributed under the [MIT](LICENSE) license.
