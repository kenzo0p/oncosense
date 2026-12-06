# CLAUDE.md

BE project: **Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk
Assessment**. Current scope: the **lung cancer** module, package `lungrisk` (`src/lungrisk/`).

Pipeline: Stage 1 `clinical/` (tabular risk model) → Stage 2 `ct/` (CT imaging model) →
Stage 3 `fusion/` (clinical + CT) → Stage 4 `explain/` (SHAP, saliency). Shared code is in
`common/`. Serving: `api/` (FastAPI), `app/` (Streamlit). Settings: `configs/*.yaml`.

## Rules (non-negotiable)

1. **Patient-level splits only.** A patient never appears in both train and test (or train
   and validation, or two CV folds' validation sets). Split with
   `lungrisk.common.splits.patient_train_test_split` / `patient_kfold`, never a row-level
   `train_test_split` or `KFold`. Any new split code must call `assert_no_patient_overlap`.
   Fit scalers, imputers, feature selection and thresholds on the training patients only.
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
make train-clinical  # Stage 1: CV + held-out test, writes reports/runs/...
make preprocess-ct   # Stage 2: cache lung-masked, windowed, resized volumes
make train-ct        # Stage 2: train/val/test, writes reports/runs/...
make api       # uvicorn api.main:app --reload
make app       # streamlit run app/streamlit_app.py
```

The Makefile uses `.venv/bin/python` when it exists. Python 3.11 only.

## Conventions

- Library code goes in `src/lungrisk/`; notebooks only explore. Move anything reused into
  the package with tests.
- Logging: `from lungrisk.common.log import get_logger` (module is `log`, not `logging`).
- Keep heavy imports (`torch`, `lungmask`, `shap`, `monai`) inside functions so
  `import lungrisk` stays fast.
- Prefer `np.random.default_rng(seed)` over global NumPy random state.
- **Never use torch and xgboost in the same process.** On macOS they load two different
  OpenMP runtimes and whichever runs second segfaults. Tabular code (clinical, fusion on
  saved CT scores, SHAP) must not import torch; CT code must not import xgboost; hand
  results between them through files (e.g. `data/processed/predictions/`).
  `tests/test_openmp_processes.py` enforces this.
- Research prototype: UI and API text must say it is not for clinical use.
