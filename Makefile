# Use the project virtualenv if it exists, otherwise whatever python3 is on PATH.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# Stage 1 config: the synthetic development cohort by default; e.g. a copy of
# configs/clinical_nlst.yaml for real data (make train-clinical CLINICAL_CONFIG=...).
CLINICAL_CONFIG ?= configs/clinical.yaml

.PHONY: help install lint format test check split synthetic-clinical train-clinical preprocess-ct train-ct train-fusion explain explain-tabular explain-ct api app clean

help:
	@echo "make install  - install package + dev tools into the active Python"
	@echo "make lint     - ruff lint + format check (no changes)"
	@echo "make format   - auto-fix lint issues and reformat"
	@echo "make test     - run pytest"
	@echo "make check    - lint + test"
	@echo "make synthetic-clinical - write the synthetic Stage 1 cohort (pipeline testing only)"
	@echo "make split          - create / extend the train/test patient split file(s)"
	@echo "make train-clinical - train + evaluate the Stage 1 models against PLCOm2012"
	@echo "make preprocess-ct  - lung-mask, crop, window, resize and cache CT volumes"
	@echo "make train-ct       - train + evaluate the Stage 2 CT model on the cache"
	@echo "make train-fusion   - train + evaluate the Stage 3 fusion model on Stage 1 + 2 predictions"
	@echo "make explain-tabular - Stage 4: SHAP for the clinical and fusion models"
	@echo "make explain-ct     - Stage 4: Grad-CAM saliency maps for the CT model"
	@echo "make explain        - both (separate processes: torch and xgboost never mix)"
	@echo "make api      - serve the trained runs in configs/serving.yaml (FastAPI, reload)"
	@echo "make app      - run the Streamlit app (a client of make api)"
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

split:
	$(PYTHON) -m lungrisk.common.cohort_split --config $(CLINICAL_CONFIG) --config configs/ct.yaml

synthetic-clinical:
	$(PYTHON) -m lungrisk.clinical.synthetic --config $(CLINICAL_CONFIG)

train-clinical:
	$(PYTHON) -m lungrisk.clinical.train --config $(CLINICAL_CONFIG)

preprocess-ct:
	$(PYTHON) -m lungrisk.ct.cohort --config configs/ct.yaml

train-ct:
	$(PYTHON) -m lungrisk.ct.train --config configs/ct.yaml

train-fusion:
	$(PYTHON) -m lungrisk.fusion.train --config configs/fusion.yaml

explain-tabular:
	$(PYTHON) -m lungrisk.explain.tabular --config configs/explain.yaml

explain-ct:
	$(PYTHON) -m lungrisk.explain.saliency --config configs/explain.yaml

explain: explain-tabular explain-ct

api:
	$(PYTHON) -m uvicorn api.main:app --reload --reload-dir api --reload-dir src

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path "./.venv/*" -exec rm -rf {} +
