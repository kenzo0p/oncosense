# Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk Assessment

BE project. This repository starts with the **lung cancer** module (`lungrisk`).

> Research prototype for an academic project. Not a medical device; not for clinical use.

## Pipeline

| Stage | Package | What it does |
|---|---|---|
| 1 | `lungrisk.clinical` | Tabular risk model from clinical data (age, smoking history, ...) |
| 2 | `lungrisk.ct` | CT pipeline: load (SimpleITK), lung mask (lungmask), preprocess, 3D model (MONAI/PyTorch) |
| 3 | `lungrisk.fusion` | Late fusion: stack the clinical and CT predictions per patient |
| 4 | `lungrisk.explain` | Explanations: SHAP for the clinical and fusion models, Grad-CAM for CT |
| - | `lungrisk.common` | Config, logging, metrics, seeds, patient-level splits, run tracking |

## Layout

```
data/            raw/ and processed/ (gitignored: never committed)
src/lungrisk/    the package (clinical, ct, fusion, explain, common)
api/             FastAPI service (serves the trained runs)
app/             Streamlit app (a client of the API)
configs/         YAML configs; stage configs `extends: base.yaml`
notebooks/       exploration only
tests/           pytest (synthetic data only)
reports/         per-run outputs (runs/<timestamp>_<name>/) and figures/
```

## Setup

Python 3.11 is required.

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install -e ".[dev]"
```

Or with pip:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

On macOS, XGBoost needs OpenMP at runtime: `brew install libomp`.

On macOS, torch and XGBoost load different OpenMP runtimes and crash if used in the same
process, so the tabular and CT stages run as separate commands. In notebooks, don't use
both in one kernel.

## Usage

```bash
make lint    # ruff
make test    # pytest
make check   # both
make api     # FastAPI on http://127.0.0.1:8000/docs (see Serving)
make app     # Streamlit app on http://localhost:8501, talks to the API
```

A training script follows this pattern:

```python
from lungrisk.common.cohort_split import apply_split, load_split
from lungrisk.common.config import load_config
from lungrisk.common.tracking import start_run

cfg = load_config("configs/clinical.yaml")
split = load_split(cfg["split"]["file"], patient_col="patient_id")  # made by `make split`
train, test = apply_split(df, split, patient_col="patient_id")
with start_run(cfg) as run:  # seeds RNGs; saves config.yaml and env.json to reports/runs/...
    # ... fit on train ...
    run.evaluate_binary("test", test["label"], p_test, groups=test["patient_id"])
    # -> metrics.json (AUC + 95% bootstrap CI, Brier) and figures/calibration_test.png
```

## Shared patient split

Every stage takes its train/test patients from one file, `data/processed/splits.csv`, so
no stage is tested on a patient another stage trained on (which would leak into Stage 3
fusion). Create it after the cohort tables are in place, before any training:

```bash
make split
```

It reads every cohort table the stage configs point at (`data.clinical_path`,
`data.ct_manifest`), and on the first run makes a stratified split of all patients
(`split.test_size`, `seed`). Running it again only assigns patients that are new;
nobody already assigned ever moves. Training refuses to run on patients missing from the
file. Delete the file to re-split only while no model has been evaluated on test.

## Stage 1: clinical model

`lungrisk.clinical` trains a tabular risk model from one row per patient.

1. Put the table at `data/raw/clinical.csv` (or `.parquet`) with a patient ID column, a 0/1
   label column and the feature columns.
2. List the feature columns in `configs/clinical.yaml` (`features.numeric`,
   `features.categorical`; optionally `pack_years_from` to derive pack-years).
3. `make split` (once; again after adding patients), then `make train-clinical`

What it does: takes train/test from the shared split, runs patient-grouped
5-fold CV inside train (`cv_oof` metrics, for model choices), refits on all training
patients and scores the test patients once (`test` metrics). Preprocessing (median
imputation with missing indicators, scaling, one-hot) is fitted inside each fold.
Models: `logistic_regression` (default) or `xgboost`. Outputs:

- `reports/runs/<timestamp>_clinical_baseline/`: `metrics.json` (AUC + 95% CI, Brier),
  `figures/calibration_{cv_oof,test}.png`, `config.yaml`, `artifacts.json`, `run.log`
- `models/<same run name>/model.joblib` (gitignored)
- `data/processed/predictions/<same run name>_clinical.csv` (gitignored): out-of-fold
  probabilities for the training patients and test probabilities, the Stage 3 input

## Stage 2: CT model

`lungrisk.ct` trains a 3D CNN (MONAI ResNet-10/18 or DenseNet-121) that maps one CT scan
per patient to a lung cancer probability.

1. Create `data/raw/ct_manifest.csv`: one row per patient with the patient ID, a 0/1 label
   and `ct_path` (a scan file or a folder holding one DICOM series).
2. Set `preprocess.hu_window` in `configs/ct.yaml` from a published protocol, and cite it.
   Preprocessing refuses to run until it is set.
3. `make preprocess-ct` (once per preprocessing setting): lung mask with lungmask
   (downloads its weights on first use), resample, crop to the lungs, window, pad to a
   cube and resize. Volumes are cached in `data/processed/ct/`; failed scans are listed in
   `failures.csv` there.
4. `make split` (if the CT manifest added patients), then `make train-ct`: train/test from
   the shared split, validation patients carved out of the training patients,
   training with early stopping on validation loss, then one evaluation on the test
   patients. Training refuses a cache made with different preprocessing settings.
   For Stage 3, set `train.cv_folds` (e.g. 5) first: K-fold CV over the training patients
   gives every training patient an out-of-fold CT prediction (`cv_oof` metrics), at the
   cost of K extra trainings. The final model and its test results are the same either way.

Outputs: `reports/runs/<timestamp>_ct_baseline/` (`metrics.json` with AUC + 95% CI and
Brier for `val`, `test` and with CV `cv_oof`, calibration plots, `history.json`,
`artifacts.json`), `models/<run>/model.pt` and per-patient probabilities in
`data/processed/predictions/<run>_ct.csv` (both gitignored).

## Stage 3: fusion model

`lungrisk.fusion` combines the two stages per patient by stacking (late fusion): a
logistic regression on `logit(prob)` of the clinical and the CT prediction.

1. Train Stage 1 and Stage 2 on the shared split (Stage 2 with `train.cv_folds`).
2. `make train-fusion`. `fusion.inputs` in `configs/fusion.yaml` picks each stage's
   prediction file: `latest` (newest run) or a path to pin one.

Every stage writes the same per-patient file format (`lungrisk.common.predictions`):
`patient_id, split, label, prob`, where `split` is `oof` (a training patient, predicted by
a model not fitted on them) or `test`. Fusion checks each file against the shared split
and refuses one made with a different split. It uses the patients present in both files,
fits only on `oof` rows and evaluates once on `test` rows. Without `train.cv_folds`,
Stage 2 has `oof` rows only for its validation patients, so fusion fits on few patients
(it logs a warning).

Outputs: `reports/runs/<timestamp>_fusion_baseline/`. `metrics.json` holds AUC + 95% CI
and Brier for the fusion (`cv_oof`: meta-model CV inside the training patients; `test`)
and for each input alone on the same patients (`*_clinical_only`, `*_ct_only`), with
calibration plots for each. `auc_difference` holds the paired bootstrap 95% CI of
AUC(fusion) - AUC(input); a CI that excludes 0 means fusion differs from that input.
`artifacts.json` records the input files used and the coefficients. Also
`models/<run>/fusion.joblib` and `data/processed/predictions/<run>_fusion.csv`
(gitignored).

## Stage 4: explanations

`lungrisk.explain` explains trained runs; it trains nothing. `configs/explain.yaml` picks
the run of each stage (`latest` or a run folder name). Each reloaded model must
reproduce its run's saved test predictions, so the explanations belong to the model
that was evaluated.

- `make explain-tabular`: SHAP values (in log-odds) for the clinical model (linear SHAP
  for logistic regression, interventional TreeSHAP for XGBoost) and the fusion model.
  The reference is a seeded sample of the run's training patients; the explained
  patients are its test patients. Missing indicators and one-hot columns are summed
  back to their clinical feature. Per patient, `base_value + sum(SHAP) = logit(prob)`
  (checked on every run).
- `make explain-ct`: Grad-CAM maps for the CT model's test patients at
  `explain.ct.target_layer`. They are coarse (an 8^3 grid for resnet `layer4` on 128^3
  volumes) and show where the model looked, not a lesion outline. A model-randomisation
  sanity check (Adebayo et al., NeurIPS 2018) compares each map with one from the same
  network with random weights; a median Spearman correlation near 1 means the maps do
  not reflect what the model learned.
- `make explain`: both, in separate processes.

Outputs: `reports/runs/<timestamp>_explain_tabular/` (`importance.json`: mean |SHAP| per
feature; `figures/importance_*.png`) and `reports/runs/<timestamp>_explain_ct/`
(`explanations.json`: settings, counts, sanity-check summary). These are aggregates only.
Per-patient SHAP tables, summary plots, saliency maps and scan overlays go to
`data/processed/explanations/<run>/` (gitignored). Explanations describe the model,
not what causes cancer.

## Serving: API and app

`make api` serves the trained runs named in `configs/serving.yaml` (`latest` of each
stage by default; or a run folder name; or `null` to leave a stage out). `make app`
starts the Streamlit app, a thin client of the API (`LUNGRISK_API_URL`, default
http://127.0.0.1:8000): it loads no model itself. Another settings file:
`LUNGRISK_SERVING_CONFIG=path/to.yaml make api`.

| Endpoint | |
|---|---|
| `GET /health` | each stage: available, run, or the reason it is not served |
| `GET /models` | each served run: inputs, test AUC (95% CI) and Brier, verification status |
| `GET /models/{stage}/calibration` | the run's test-set calibration plot (PNG) |
| `POST /predict/clinical` | `{"features": {...}, "explain": true}`: the run's raw input columns; `null` = unknown |
| `POST /predict/ct` | multipart `file`: `.nii`, `.nii.gz`, `.nrrd`, `.mha`, or a `.zip` of one DICOM series |
| `POST /predict/fusion` | `{"probabilities": {"clinical": p, "ct": p}}`, from the two endpoints above |

- Inputs go through the same code as in training (pack-years, category handling,
  imputation; for CT, `preprocess_scan` with the run's saved settings). At start each
  model must reproduce its run's saved test predictions when the run's data is present
  (clinical table, the fusion inputs' prediction files, the CT cache); otherwise it is
  served as `verified: false` (and the tabular models without explanations).
- Clinical and fusion answers include SHAP values (log-odds) against a seeded sample of
  the run's training patients, as in Stage 4.
- Fusion is only served when the clinical and CT runs being served are the ones it was
  trained on; `/health` says which run to set otherwise.
- The API process never imports torch: the CT model runs in a separate worker process
  (see the OpenMP note in Setup). A scan that exceeds `serving.ct.timeout_s` has its
  worker restarted. With `preprocess.lung_mask: true`, lungmask downloads its weights on
  the worker's first start.
- Uploads are written to a temporary folder that is deleted after scoring; file names,
  values and scans are not logged or stored. Use de-identified research data only.
- Every response carries the "not for clinical use" disclaimer.

## Data

Put datasets under `data/raw/` and write derived files to `data/processed/`. Nothing in
`data/` is committed. Record each dataset's source, version and licence/data-use terms
here once chosen.

## Project rules

See [CLAUDE.md](CLAUDE.md): patient-level splits, AUC with 95% CI + Brier + calibration,
fixed seeds with saved configs/metrics, no data or weights in git, cited medical
constants, and tests for every data transform.
