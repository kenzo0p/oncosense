# Use the project virtualenv if it exists, otherwise whatever python3 is on PATH.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# Stage 1 config: the synthetic development cohort by default; e.g. a copy of
# configs/clinical_nlst.yaml for real data (make train-clinical CLINICAL_CONFIG=...).
CLINICAL_CONFIG ?= configs/clinical.yaml
# CT preprocessing: parallel processes; input / output folders for preprocess-ct-folder.
CT_WORKERS ?= 1
CT_INPUT ?= data/raw/luna16
CT_OUTPUT ?= data/processed/ct_cache

.PHONY: help install lint format test check split synthetic-clinical train-clinical preprocess-ct preprocess-ct-folder patches train-ct train-nodules train-nodules-2d train-fusion train-fusion-nodules luna25-clinical explain explain-tabular explain-ct explain-nodules report api app docker demo demo-api demo-clean web-install web web-api-types web-check web-e2e clean

help:
	@echo "make install  - install package + dev tools into the active Python"
	@echo "make lint     - ruff lint + format check (no changes)"
	@echo "make format   - auto-fix lint issues and reformat"
	@echo "make test     - run pytest"
	@echo "make check    - lint + test"
	@echo "make synthetic-clinical - write the synthetic Stage 1 cohort (pipeline testing only)"
	@echo "make split          - create / extend the train/test patient split file(s)"
	@echo "make train-clinical - train + evaluate the Stage 1 models against PLCOm2012"
	@echo "make preprocess-ct  - lung-mask, crop, window, resize and cache the Stage 2 CT scans"
	@echo "make preprocess-ct-folder CT_INPUT=... CT_OUTPUT=... - the same for any folder of scans"
	@echo "make patches        - LUNA25 / LUNA16 nodule patches, patient splits, class counts"
	@echo "make train-ct       - train + evaluate the Stage 2 CT model on the cache"
	@echo "make train-nodules  - Stage 2: 3D ResNet-18 nodule malignancy on the LUNA25 patches"
	@echo "make train-nodules-2d - Stage 2: 2D ImageNet ResNet-18 baseline on 3 slices per patch"
	@echo "make train-fusion   - train + evaluate the Stage 3 fusion model on Stage 1 + 2 predictions"
	@echo "make luna25-clinical - LUNA25 age / sex table for Stage 1 (CLINICAL_CONFIG=configs/clinical_luna25.yaml)"
	@echo "make train-fusion-nodules - Stage 3: LUNA25 clinical risk + CT nodule score, recalibrated"
	@echo "make explain-tabular - Stage 4: SHAP for the clinical and fusion models"
	@echo "make explain-ct     - Stage 4: Grad-CAM saliency maps for the CT model"
	@echo "make explain-nodules - Stage 4: Grad-CAM for the 3D nodule model, with a sanity check"
	@echo "make explain        - all three (separate processes: torch and xgboost never mix)"
	@echo "make report   - regenerate the report tables and figures in reports/ from saved runs"
	@echo "make api      - serve the trained runs in configs/serving.yaml (FastAPI, reload)"
	@echo "make app      - run the Streamlit app (a client of make api)"
	@echo "make docker   - build and run the API (:8000) and the dashboard (:3000) with docker compose"
	@echo "make demo      - SYNTHETIC demo: made-up patients and scans, Stages 1-3 (data/demo/)"
	@echo "make demo-api  - serve the demo runs (configs/serving_demo.yaml); then make app"
	@echo "make demo-clean - remove the demo (data/demo/)"
	@echo "make web-install - install the Next.js dashboard (web/, needs Node.js)"
	@echo "make web      - run the dashboard on http://localhost:3000 (client of make api)"
	@echo "make web-api-types - regenerate web/lib/api/schema.ts from the running API"
	@echo "make web-check - dashboard lint, format, typecheck, tests and build"
	@echo "make web-e2e  - Playwright: assessment form to dashboard, on the synthetic demo (make demo first)"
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
	$(PYTHON) -m lungrisk.common.cohort_split --config $(CLINICAL_CONFIG) --config configs/ct.yaml \
		--config configs/nodules.yaml

synthetic-clinical:
	$(PYTHON) -m lungrisk.clinical.synthetic --config $(CLINICAL_CONFIG)

train-clinical:
	$(PYTHON) -m lungrisk.clinical.train --config $(CLINICAL_CONFIG)

preprocess-ct:
	$(PYTHON) -m lungrisk.ct.cohort --config configs/ct.yaml --workers $(CT_WORKERS)

preprocess-ct-folder:
	$(PYTHON) -m lungrisk.ct.preprocess --config configs/ct.yaml --input $(CT_INPUT) \
		--output $(CT_OUTPUT) --workers $(CT_WORKERS)

# Nodule patches: patient table, then the shared split takes in new patients (existing
# ones never move), then splits.json, the patches and the class counts per split.
patches:
	$(PYTHON) -m lungrisk.ct.dataset --config configs/nodules.yaml --tables-only
	$(MAKE) split
	$(PYTHON) -m lungrisk.ct.dataset --config configs/nodules.yaml --workers $(CT_WORKERS)

train-ct:
	$(PYTHON) -m lungrisk.ct.train --config configs/ct.yaml

# Nodule malignancy on the patches of `make patches`; runs logged to reports/stage2_runs.csv.
train-nodules:
	$(PYTHON) -m lungrisk.ct.train --config configs/stage2_nodules.yaml

train-nodules-2d:
	$(PYTHON) -m lungrisk.ct.train --config configs/stage2_nodules_2d.yaml

train-fusion:
	$(PYTHON) -m lungrisk.fusion.train --config configs/fusion.yaml

# LUNA25 clinical fields (age, sex) for Stage 1; then make train-clinical with
# CLINICAL_CONFIG=configs/clinical_luna25.yaml, and make train-fusion-nodules.
luna25-clinical:
	$(PYTHON) -m lungrisk.fusion.luna25 --config configs/clinical_luna25.yaml

train-fusion-nodules:
	$(PYTHON) -m lungrisk.fusion.train --config configs/fusion_nodules.yaml

explain-tabular:
	$(PYTHON) -m lungrisk.explain.tabular --config configs/explain.yaml

explain-ct:
	$(PYTHON) -m lungrisk.explain.saliency --config configs/explain.yaml

explain-nodules:
	$(PYTHON) -m lungrisk.explain.nodules --config configs/explain.yaml

explain: explain-tabular explain-ct explain-nodules

report:
	$(PYTHON) scripts/make_report_figures.py --config configs/report.yaml

api:
	$(PYTHON) -m uvicorn api.main:app --reload --reload-dir api --reload-dir src

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py --server.maxUploadSize=1024

docker:
	docker compose up --build

# SYNTHETIC demo (src/lungrisk/demo.py): made-up patients, nodule patches and example scans,
# then Stages 1, 2 and 3 on them, each in its own process (torch and xgboost never share
# one). Everything goes to data/demo/ (gitignored), never reports/. Results mean nothing.
demo:
	$(PYTHON) -m lungrisk.demo --config configs/demo.yaml
	$(PYTHON) -m lungrisk.clinical.train --config configs/demo_clinical.yaml
	$(PYTHON) -m lungrisk.ct.train --config configs/demo_nodules.yaml
	$(PYTHON) -m lungrisk.fusion.train --config configs/demo_fusion.yaml

demo-api:
	LUNGRISK_SERVING_CONFIG=configs/serving_demo.yaml $(PYTHON) -m uvicorn api.main:app

demo-clean:
	rm -rf data/demo

# Next.js dashboard (web/): a client of the API's /api endpoints, run with npm.
web-install:
	npm --prefix web ci

web:
	npm --prefix web run dev

web-api-types:
	npm --prefix web run gen:api

web-check:
	npm --prefix web run lint
	npm --prefix web run format:check
	npm --prefix web run typecheck
	npm --prefix web test
	npm --prefix web run build

# Starts its own demo API (:8101, fresh database in data/demo/e2e) and dashboard (:3101).
web-e2e:
	npm --prefix web run e2e

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path "./.venv/*" -exec rm -rf {} +
