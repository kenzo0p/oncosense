# Use the project virtualenv if it exists, otherwise whatever python3 is on PATH.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help install lint format test check train-clinical api app clean

help:
	@echo "make install  - install package + dev tools into the active Python"
	@echo "make lint     - ruff lint + format check (no changes)"
	@echo "make format   - auto-fix lint issues and reformat"
	@echo "make test     - run pytest"
	@echo "make check    - lint + test"
	@echo "make train-clinical - train + evaluate the Stage 1 clinical model"
	@echo "make api      - run the FastAPI server (uvicorn, reload)"
	@echo "make app      - run the Streamlit app"
	@echo "make clean    - remove caches"

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

test:
	$(PYTHON) -m pytest

check: lint test

train-clinical:
	$(PYTHON) -m lungrisk.clinical.train --config configs/clinical.yaml

api:
	$(PYTHON) -m uvicorn api.main:app --reload

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path "./.venv/*" -exec rm -rf {} +
