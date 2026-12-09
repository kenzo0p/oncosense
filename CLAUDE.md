# CLAUDE.md

BE project: **Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk
Assessment**. Current scope: the **lung cancer** module, package `lungrisk` (`src/lungrisk/`).

Pipeline: Stage 1 `clinical/` (tabular risk model) → Stage 2 `ct/` (CT imaging model) →
Stage 3 `fusion/` (clinical + CT) → Stage 4 `explain/` (SHAP, saliency). Shared code is in
`common/`. Public datasets (LUNA16, LUNA25, NLST; paths in `datasets:` of
`configs/base.yaml`): tables in `common/datasets.py`, scans in `ct/io.py`, audit in
`notebooks/01_data_audit.ipynb`. Serving: `serving/` (served runs), `api/` (FastAPI; `/api/...` for the Next.js dashboard
in `api/dashboard.py`, SQLite via SQLModel in `api/db.py`, `.env` settings in
`api/settings.py`), `app/` (Streamlit, an API client only), `web/` (Next.js 16
dashboard, an API client only; see `web/README.md`), `Dockerfile` +
`docker-compose.yml`. Report: `report.py` (aggregates of saved
runs into `reports/`, `scripts/make_report_figures.py`). Settings: `configs/*.yaml`
(`configs/serving.yaml` for the API, `configs/report.yaml` for the report).

## Rules (non-negotiable)

1. **Patient-level splits only.** A patient never appears in both train and test (or train
   and validation, or two CV folds' validation sets).
   - **Train/test comes from the one shared split file** (`split.file`, made by `make split`;
     `lungrisk.common.cohort_split.load_split` + `apply_split`). Every stage, and Stage 3
     fusion, uses it, so no stage tests on a patient another stage trained on. Never
     re-split train/test inside a stage, and never delete/regenerate the split file after
     any model has been evaluated on the test set. `make split` only adds new patients.
   - Inside the training patients, use `patient_train_test_split` / `patient_kfold` for
     validation and CV; never a row-level `train_test_split` or `KFold`. Any new split
     code must call `assert_no_patient_overlap`.
   - Fit scalers, imputers, feature selection and thresholds on training patients only.
2. **Report AUC with 95% bootstrap CI, Brier score and a calibration plot for every model,
   not accuracy alone.** Use `run.evaluate_binary(split, y_true, y_prob, groups=patient_ids)`
   (from `lungrisk.common.tracking`), which writes all three. Pass `groups` whenever there is
   more than one row per patient so the bootstrap resamples patients. Accuracy, sensitivity,
   etc. may be added, never reported alone.
3. **Fix random seeds; save configs and metrics to `reports/` for every run.** Every config
   has an integer `seed` (`load_config` rejects one without it). Start every training or
   evaluation script with `run = start_run(cfg)`: it seeds Python/NumPy/PyTorch and writes
   `reports/runs/<timestamp>_<name>/{config.yaml, env.json, metrics.json, run.log, figures/}`.
   Also pass `seed` / `random_state` explicitly to library calls.
4. **Never commit data or weights.** `data/`, medical images (`*.dcm`, `*.nii*`, `*.mhd`, ...)
   and model files (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.joblib`, `*.pkl`, ...) are
   gitignored; do not force-add them. Do not commit per-patient predictions or notebook
   outputs that show patient data.
   **Never invent medical coefficients, thresholds or constants.** Every one needs a comment
   citing its source (authors, title, journal, year, DOI/PMID), as in
   `clinical/transforms.py` (`CIGARETTES_PER_PACK`). If no source is known, leave the value
   `null` in config and raise until it is set (see `preprocess.hu_window` in `configs/ct.yaml`).
5. **Write pytest tests for every data transform** (anything that changes features,
   labels, images, or joins tables): normal cases, edge cases (NaN, empty, bad input), and
   that inputs are not mutated. Tests use synthetic data only; never read `data/` in tests.

## Commands

```bash
make lint      # ruff check + ruff format --check
make format    # auto-fix and reformat
make test      # pytest
make check     # lint + test (run before every commit)
make synthetic-clinical  # synthetic Stage 1 cohort (pipeline testing only; needs PLCOm2012)
make split           # create / extend the shared train/test patient split (run first)
make train-clinical  # Stage 1: 3 models vs PLCOm2012, writes reports/stage1_metrics.csv
                     # (CLINICAL_CONFIG=configs/<copy of clinical_nlst.yaml> for real data)
make preprocess-ct   # Stage 2: cache lung-masked, windowed, resized volumes
make preprocess-ct-folder  # any scan folder: CT_INPUT=... CT_OUTPUT=... (CT_WORKERS=4)
make patches         # LUNA25 / LUNA16 nodule patches, splits.json, class counts per split
make train-ct        # Stage 2: train/val/test, writes reports/runs/...
make train-nodules   # Stage 2 nodules: 3D ResNet-18 on LUNA25 patches (+ reports/stage2_runs.csv)
make train-nodules-2d  # 2D ImageNet ResNet-18 baseline on 3 slices per patch
make luna25-clinical  # LUNA25 age/sex table for Stage 1 (configs/clinical_luna25.yaml)
make train-fusion    # Stage 3: stack Stage 1 + 2 predictions, writes reports/runs/...
make train-fusion-nodules  # Stage 3 on LUNA25 clinical risk + nodule score, recalibrated
                     # (needs fusion.horizon_years; writes reports/stage3_nodules_metrics.csv)
make explain         # Stage 4: SHAP (clinical, fusion) + Grad-CAM (CT, nodules), 3 processes
make explain-nodules # Grad-CAM for the 3D nodule model + randomised-weights check
make report    # scripts/make_report_figures.py: tables + figures in reports/ from saved runs
make api       # uvicorn api.main:app --reload (serves configs/serving.yaml runs)
make app       # streamlit run app/streamlit_app.py (client of the API)
make docker    # docker compose up --build: API :8000 + dashboard :3000 (data/models/reports
               # mounted read-only; Streamlit only with --profile streamlit)
make demo      # SYNTHETIC demo: made-up patients/scans, Stages 1-3, all in data/demo/
make demo-api  # serve the demo (configs/serving_demo.yaml: notice on every answer)
make demo-clean  # rm -rf data/demo
make web       # Next.js dashboard on :3000 (make web-install first; client of make api)
make web-api-types  # regenerate web/lib/api/schema.ts after changing the API
make web-check # dashboard lint + format + typecheck + vitest + build
make web-e2e   # Playwright e2e on the synthetic demo (make demo; own servers, data/demo/e2e)
```

The Makefile uses `.venv/bin/python` when it exists. Python 3.11 only.

## Conventions

- Library code goes in `src/lungrisk/`; notebooks only explore. Move anything reused into
  the package with tests.
- Logging: `from lungrisk.common.log import get_logger` (module is `log`, not `logging`).
- World (mm) ↔ voxel conversion only through `lungrisk.common.coordinates` (origin, spacing
  and direction; index order (x, y, z), NumPy arrays (z, y, x)); never hand-roll it.
- LUNA16 has no patient IDs (map `seriesuid` to its LIDC-IDRI patient first) and LUNA25
  comes from NLST (reconcile with any NLST download): both before any patient-level
  split. LUNA16 `class` is nodule vs not, not malignancy.
- Keep heavy imports (`torch`, `lungmask`, `shap`, `monai`) inside functions so
  `import lungrisk` stays fast.
- Prefer `np.random.default_rng(seed)` over global NumPy random state.
- **Never use torch and xgboost in the same process.** On macOS they load two different
  OpenMP runtimes and whichever runs second segfaults. Tabular code (clinical, fusion on
  saved CT scores, SHAP in `explain/tabular.py`) must not import torch; CT code (including
  Grad-CAM in `explain/saliency.py` and `explain/nodules.py`) must not import xgboost or
  shap; hand results between them through files (e.g. `data/processed/predictions/`).
  The API process is tabular:
  each CT model (whole-scan, nodules) is served from a spawned worker
  (`serving/ct_service.py` starts `serving/ct_worker.py`); never import `ct_worker`,
  `lungrisk.ct.*` or `lungrisk.explain.nodules` / `saliency` in the API.
  `tests/test_openmp_processes.py` enforces this.
- The synthetic demo (`lungrisk/demo.py`, `configs/demo*.yaml`, `serving_demo.yaml`)
  writes only to `data/demo/` (runs included), never `reports/`; its results are never
  reported, and its models are never described as trained on a real dataset.
- Research prototype: UI and API text must say it is not for clinical use
  (`lungrisk.serving.common.DISCLAIMER`, in every API response). Never log request
  values, uploaded scans or upload file names.
- Per-patient explanations (SHAP values, saliency maps, overlays of scans) go to
  `paths.explanations_dir` (gitignored), never `reports/`; reports hold aggregates only.
  The API's database (patients under pseudonymous codes, assessments) lives in
  `paths.api_dir` (gitignored); API errors are `{detail, code}` (`api/errors.py`).
- `serving.risk_bands` cut-offs are medical thresholds: `null` in `configs/serving.yaml`
  until set with a cited `source` (the demo's placeholders are labelled arbitrary).
  Explanation text says "associated with higher predicted risk", never "causes"
  (`lungrisk.explain.wording`).
