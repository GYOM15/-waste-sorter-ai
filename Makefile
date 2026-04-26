.PHONY: setup install hooks test lint clean run

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

setup: $(VENV) install hooks
	@echo ""
	@echo "Setup complete. Activate the venv with:"
	@echo "  source $(VENV)/bin/activate"

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

install: $(VENV)
	$(PIP) install -e ".[dev,gpu]"

hooks:
	git config core.hooksPath .githooks
	@echo "Git hooks activated (.githooks/)"

test:
	$(VENV)/bin/pytest tests/ -v

lint:
	$(VENV)/bin/flake8 src/

run:
	$(VENV)/bin/streamlit run src/app.py

clean:
	rm -rf $(VENV) .pytest_cache __pycache__ */__pycache__ */*/__pycache__
	find . -name "*.pyc" -delete
	find . -name ".DS_Store" -delete
