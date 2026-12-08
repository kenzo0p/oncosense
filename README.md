# Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk Assessment

BE project. This repository starts with the **lung cancer** module (`lungrisk`).

> Research prototype for an academic project. Not a medical device; not for clinical use.

## Pipeline

| Stage | Package | What it does |
|---|---|---|
| 1 | `lungrisk.clinical` | Tabular risk model from clinical data (age, smoking history, ...) |
| 2 | `lungrisk.ct` | CT pipeline: load (SimpleITK), lung mask (lungmask, threshold fallback), preprocess and cache, 3D model (MONAI/PyTorch) |
| 3 | `lungrisk.fusion` | Late fusion: stack the clinical and CT predictions per patient |
| 4 | `lungrisk.explain` | Explanations: SHAP for the clinical and fusion models, Grad-CAM for CT |
| - | `lungrisk.common` | Config, logging, metrics, seeds, patient-level splits, run tracking |

## Layout

```
data/            raw/ and processed/ (gitignored: never committed)
src/lungrisk/    the package (clinical, ct, fusion, explain, common)
api/             FastAPI service (serves the trained runs)
app/             Streamlit app (a client of the API)
web/             Next.js dashboard (a client of the API's /api endpoints)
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
make docker  # both in containers (docker compose up --build)
make report  # regenerate the report tables and figures in reports/ (see Report)
make demo    # SYNTHETIC demo of every stage, no real data needed (see Synthetic demo)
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
`data.ct_manifest`, and `data.nodule_patients`: the patients of the nodule patches), and
on the first run makes a stratified split of all patients
(`split.test_size`, 15%, `seed`). Configs that name another `split.file` get their own
file (the synthetic Stage 1 cohort uses `data/processed/splits_synthetic.csv`).
Running it again only assigns patients that are new; nobody already assigned ever moves.
Training refuses to run on patients missing from the file. Delete the file to re-split
only while no model has been evaluated on test.

## Stage 1: clinical model

`lungrisk.clinical` trains three tabular risk models (logistic regression, XGBoost, an
MLP) and compares them with PLCOm2012 on the same patients.

### Input schema

Every Stage 1 table is mapped to one schema (`clinical/features.py`): `age`, `sex`,
`race_ethnicity`, `education` (levels 1-6), `bmi`, `copd`, `personal_cancer_history`,
`family_history_lung_cancer`, `smoking_status` (never / former / current),
`cigarettes_per_day`, `smoking_duration` (years smoked), `years_since_quitting` (0 for
current smokers). `pack_years` is derived from cigarettes per day x years smoked.

Checks: codings (categories, 0/1 flags, levels) and logic (no negative values, smoking
history consistent with status and age) always apply. `schema.ranges` in the config
gives the allowed range of each numeric field. Every bound needs a cited source; a `null`
bound stops training until it is set. `schema.out_of_range` either raises or drops the
failing rows (the count is logged). The API applies the same checks to requests.

### Data source (config only)

`data.source` in the config picks the table:

- `synthetic`: the development cohort below, already in schema names.
- `table`: any CSV / Parquet file. `data.columns` maps schema fields (and the ID / label
  columns) to the table's column names. `data.values` recodes coded values, e.g.
  `sex: {1: male, 2: female}`. `data.derive` can compute `bmi` from weight and height
  (imperial or metric) and `years_since_quitting` from the age at quitting.

`configs/clinical_nlst.yaml` is the template for NLST: fill in the column names and
codes from the NLST data dictionary, then run every command with
`CLINICAL_CONFIG=configs/clinical_nlst.yaml`. No code changes are needed.

### Synthetic development cohort

```bash
make synthetic-clinical   # 20 000 people -> data/processed/synthetic/clinical_synthetic.csv
```

**For pipeline testing only:** these people do not exist, and results on them only show
that the code runs. Each field is drawn independently from the baseline counts of the
National Lung Screening Trial: Aberle DR et al., *J Natl Cancer Inst* 2010;102(23):1771-1779,
doi:10.1093/jnci/djq434. Every count is cited in `configs/synthetic_cohort.yaml`. The
outcome is drawn from the PLCOm2012 probability, so the cohort needs the coefficients
first. An existing file is never overwritten without `--force`. Synthetic patients use
their own split file, `data/processed/splits_synthetic.csv`, so they never mix with real
patients.

### PLCOm2012

`clinical/plco.py` implements the model of Tammemägi MC et al., *Selection criteria for
lung-cancer screening*, N Engl J Med 2013;368(8):728-736, doi:10.1056/NEJMoa1211776.
The coefficients and centring constants are **not** in the code. Paste them from the
paper into `configs/plcom2012.yaml`; until then every value is `null` and anything that
needs the model stops with a list of the missing values. Also paste one worked example
(`worked_example`): `tests/test_clinical_plco.py::test_worked_example_from_the_paper`
checks it and is skipped until it is filled in. PLCOm2012 is defined for ever-smokers
only: never smokers, missing inputs or a group without a coefficient get no
probability, and the comparison table counts them in `n_not_applicable`.

### Training and evaluation

```bash
make synthetic-clinical   # once (synthetic source only)
make split                # once; again after adding patients
make train-clinical       # CLINICAL_CONFIG=... for another config
```

1. The test patients (15%) come from the shared split file. Validation patients (15% of
   all patients) are taken from the training patients, stratified by label, which gives
   70 / 15 / 15. All splits are by patient.
2. Each model in `models:` is fitted on the training patients. Class imbalance is
   handled with balanced class weights (`class_weight: balanced`). Nothing is resampled,
   and the validation and test patients are never touched.
3. Class weights inflate the predicted risk. With `recalibrate: sigmoid`, each model also
   gets a Platt-recalibrated copy (`<model>_recalibrated`), fitted on the validation
   patients.
4. Every model, every recalibrated copy and PLCOm2012 is evaluated on the validation and
   test patients. Metrics: AUC with a 1 000-sample patient bootstrap 95% CI, Brier score,
   a calibration plot (10 bins), and the calibration slope and intercept (Van Calster B
   et al., *BMC Med* 2019;17:230, doi:10.1186/s12916-019-1466-7).
5. The primary model goes to Stage 3, the API and SHAP. `primary_model: auto` picks the
   best validation AUC among logistic regression and XGBoost (the models Stage 4 can
   explain), recalibrated if `recalibrate` is set. Stage 3 gets out-of-fold predictions
   from patient-grouped K-fold CV over the training and validation patients.

Outputs:

- `reports/stage1_metrics.csv`: one row per model and split (n, positives, AUC + CI,
  Brier, calibration slope / intercept; the `primary` column marks the primary model).
  A copy is in the run folder.
- `reports/runs/<timestamp>_clinical_stage1/`: `metrics.json` (`<split>_<model>`, plus
  `cv_oof` / `test` for the primary model), `figures/calibration_<split>_<model>.png`,
  `config.yaml`, `artifacts.json` and `run.log`.
- `models/<run>/model.joblib` (the primary) and `<model>.joblib` for the others
  (gitignored).
- `data/processed/predictions/<run>_clinical.csv` (gitignored): the Stage 3 input.
  Stage 3 must use a Stage 1 run on the same split file as the CT run, so a synthetic
  run cannot be fused with real CT predictions.

Before training on the synthetic or a real cohort, set `schema.ranges.bmi` in
`configs/clinical.yaml` (no sourced range is set yet).

## Stage 2: CT model

`lungrisk.ct` trains a 3D CNN (MONAI ResNet-10/18 or DenseNet-121) that maps one CT scan
per patient to a lung cancer probability.

1. Create `data/raw/ct_manifest.csv`: one row per patient with the patient ID, a 0/1 label
   and `ct_path` (a scan file or a folder holding one DICOM series).
2. `preprocess.hu_window` in `configs/ct.yaml` is [-1000, 400], the project owner's
   setting (2026-12-06). No published protocol is cited for it yet: add one there
   (CLAUDE.md rule 4) before reporting results.
3. `make preprocess-ct` (once per preprocessing setting; `CT_WORKERS=4` for 4 processes):
   the pipeline of "CT preprocessing" below on every manifest scan, cached in
   `data/processed/ct/` (`manifest.csv` points at the network inputs). Failed scans are
   listed in `failures.csv` there; re-running skips the scans already cached.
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

### CT preprocessing

`lungrisk.ct.preprocess`, settings in `preprocess` of `configs/ct.yaml`. Per scan:

1. **De-identification.** All image metadata (DICOM tags, `.mha` / `.nrrd` header keys) is
   dropped first; only voxels, origin, spacing and direction go on. For DICOM input the
   identifying patient attributes of the header (name, ID, birth date, accession number,
   ...; DICOM PS3.15 Annex E) are also checked against the sidecar and the file names, and
   the scan is refused if one of them appears. Cache file names are a hash of the scan's
   path.
2. **Lung mask** on the original grid with lungmask, model R231 (Hofmanninger et al., Eur
   Radiol Exp 2020; downloads its weights on first use). If lungmask cannot be loaded,
   fails or finds no lung, the threshold + connected-components fallback runs
   (`lung_mask_fallback: threshold`; after Hu et al., IEEE TMI 2001; `ct/segment.py`).
   The fallback keeps the trachea and main bronchi and can take in bowel gas that touches
   the lungs. The sidecar records which method made each mask, and why the fallback ran.
3. **Resample** to 1 × 1 × 1 mm (`target_spacing_mm`): linear for the image, nearest
   neighbour for the mask.
4. **Crop** to the lung bounding box plus 10 mm on every side (`crop_margin_mm`).
5. **Window**: clip to `hu_window` and scale to [0, 1].
6. **Network input**: pad to a cube and resize to `output_shape`.

For any folder of scans (`.mhd`, `.mha`, `.nii(.gz)`, `.nrrd`, or one DICOM series per
sub-folder):

```bash
make preprocess-ct-folder CT_INPUT=data/raw/luna16 CT_OUTPUT=data/processed/ct_cache CT_WORKERS=4
```

Scans already cached with the same settings are skipped, so an interrupted run resumes
(`python -m lungrisk.ct.preprocess ... --force` redoes them, `--limit N` takes the first N).
Under `CT_OUTPUT`: `scans/<key>.npy` (the cropped volume, float16 by `cache_dtype`),
`<key>_mask.npy`, `<key>_input.npy` (network input) and `<key>.json`, the sidecar: geometry
(origin, spacing, direction, size) of the original scan, of the resampled grid and of the
cropped volume, the crop offset, the HU window, the segmentation method and the
network-input padding. `index.csv` maps scan IDs (file names) to keys and `failures.csv`
lists failed scans with the error. Keys are hashes of absolute paths: moving the data
re-processes it. Disk use is roughly 40 to 80 MB per LUNA16 scan (an estimate; it depends
on the lung size), so check free space before a full run.

Coordinates map both ways through the sidecar (world mm, cached volume, original scan,
network input), with `lungrisk.common.coordinates.ImageGeometry`:

```python
from lungrisk.ct.cache import CachedScan

scan = CachedScan.load("data/processed/ct_cache", key)
idx = scan.world_to_index([x_mm, y_mm, z_mm])  # e.g. a LUNA16 nodule centre -> (x, y, z)
scan.index_to_original(idx), scan.index_to_network(idx), scan.index_to_world(idx)
```

`notebooks/02_ct_preprocessing.ipynb` shows three cached scans with the lung mask
outlined (axial, coronal, sagittal, and the network input) and, with
`LUNGRISK_CT_ANNOTATIONS=<annotations.csv>`, maps their LUNA16 nodules into the cached
volumes. `tests/test_ct_preprocessing_notebook.py` runs it on synthetic phantoms. Its
figures show scans: clear all outputs before committing.

### Nodule patches (LUNA25 malignancy, LUNA16 candidates)

`lungrisk.ct.dataset`, settings in `configs/nodules.yaml`. For a nodule-level malignancy
model (LUNA25, `label` 1 = malignant) and a later false-positive filter (LUNA16
`candidates_V2.csv`, nodule vs not):

```bash
make patches   # patient table -> make split -> splits.json, patches, class counts
```

- **Patches**: 64 x 64 x 64 mm at 1 mm, resampled from the original scans around each
  LUNA25 annotation and each kept LUNA16 candidate, aligned with the patient axes,
  windowed like the CT pipeline (`patches.hu_window`, same caveat as above) and saved as
  `data/processed/patches/patches/<patch_id>.npy` (float16, about 0.5 MB each). All
  class-1 candidates are kept; class-0 candidates are a seeded sample of
  `luna16_negatives_per_scan` (10) per scan, as `candidates_V2.csv` has about 750 000.
  They come from the original scans because the lung crop of the CT cache cuts through
  the surroundings of nodules near the chest wall.
- **Patients**: LUNA16 has no patient IDs, so `patches.luna16_patient_map` must map every
  `seriesuid` to its LIDC-IDRI patient (for example the `metadata.csv` of a TCIA
  LIDC-IDRI download; check the column names). Without it, set `patches.luna16: false`.
  LUNA25 `PatientID` is used as is. LUNA25 comes from NLST, so check that these IDs match
  the NLST IDs of any NLST clinical data before both are in the split. If the two tables
  give a patient different labels, `make split` refuses until that is resolved.
- **Splits**: by patient, never by nodule. Train/test come from the shared split (the
  patients join it through `data.nodule_patients`); validation is 15% of the training
  patients (`split.val_size`), stratified on dataset and label. The result is
  `data/processed/splits.json` (`train`, `val`, `test` patient IDs, gitignored); loading
  it checks that no patient is in two splits and that it agrees with the shared split.
- **Class counts** per dataset and split (patients, patches, label 0 / 1) are printed and
  saved to `reports/runs/<timestamp>_nodule_patches/metrics.json`. Patches that could not
  be made (missing scan, centre outside the scan) are in `patch_failures.csv`.

Datasets for training (MONAI transforms; torch and MONAI are imported on first use):

```python
from lungrisk.common.config import load_config
from lungrisk.ct.dataset import nodule_datasets

cfg = load_config("configs/nodules.yaml")
data = nodule_datasets(cfg, "luna25")  # {"train", "val", "test"}, 3D
data2d = nodule_datasets(cfg, "luna25", dims=2)  # 3 central orthogonal slices
item = data["train"][0]  # {"image": (1, 48, 48, 48), "label", "patient"}
```

Training items get random flips (z, y, x), random 90-degree rotations (axial plane by
default, `augment.rotate90_planes`), an intensity shift of up to +-0.05 (then clipped to
[0, 1]) and a random 48^3 crop; val and test the centre crop. The 2D version takes the
axial, coronal and sagittal slices through the patch centre (to within 0.5 mm) after the
same flips, rotations and shift, then crops them to 48 x 48 (3 channels). Augmentation is
seeded by (seed, epoch, index): call `set_epoch` each epoch. Use `item["patient"]` as
`groups` in `run.evaluate_binary`, since a patient can have several nodules.

### Nodule malignancy model (LUNA25 patches)

`lungrisk.ct.train.train_nodule_model` with the patch networks of `lungrisk.ct.models`:

```bash
make train-nodules     # 3D ResNet-18 (MONAI), configs/stage2_nodules.yaml
make train-nodules-2d  # 2D ImageNet ResNet-18 on the 3 central slices, configs/stage2_nodules_2d.yaml
```

Both train on the LUNA25 patches of `make patches` with the patients of `splits.json`:
the training patients to fit, the validation patients for early stopping and the
threshold, the test patients once at the end.

- **Loss** (`train.loss`): `weighted_bce` (positive weight = benign / malignant training
  patches), `focal` (Lin et al., ICCV 2017, doi:10.1109/ICCV.2017.324: gamma 2, alpha
  0.25) or `bce`. Both reweightings shift the predicted probabilities: check the
  calibration plots (no recalibration step yet).
- **Optimisation**: AdamW, linear warm-up then cosine decay per step, mixed precision
  (float16 autocast and gradient scaling) on CUDA only, early stopping on the validation
  AUC per nodule (`train.early_stopping_patience`); the best epoch is reloaded.
- **2D baseline**: torchvision's ImageNet ResNet-18 weights (downloaded to the torch cache
  on first use) with their normalisation; the 48 x 48 slices are resized to
  `model.input_size` (112). `model.pretrained: false` trains it from scratch.
- **Evaluation** on val and test, per nodule (the bootstrap resamples patients) and per
  patient (score = highest nodule probability; label = any malignant nodule). Each gets
  Stage 1's metrics (AUC + 95% CI, Brier, calibration plot, slope and intercept) plus
  the sensitivity at 90% specificity (`evaluation.specificity`) with a bootstrap CI. On
  test also the sensitivity and specificity at the threshold chosen on val.

Outputs: the run folder (`metrics.json`, `stage2_metrics.csv`, calibration plots,
`history.json`, `artifacts.json`), `models/<run>/model.pt`, per-patient scores in
`data/processed/predictions/<run>_ctnodule.csv` (val rows as `oof`, then `test`) and
per-patch scores in `<run>_ctnodule_patches.csv` (all gitignored), and one row per run
in `reports/stage2_runs.csv` (settings and metrics only, no patient IDs). Stage 3 still
reads the whole-scan model's `<run>_ct.csv`.

**Kaggle / Colab**: `notebooks/03_stage2_kaggle_colab.ipynb` clones the repo (set
`LUNGRISK_REPO_URL`; a private repo needs a `GITHUB_TOKEN` secret), finds the data (a
private Kaggle dataset, a Google Drive folder or a zip on Drive holding `patches/`,
`splits.json` and `splits.csv`), trains both configs on the GPU and saves the weights,
metrics and `stage2_runs.csv` to one output folder. Add the new rows of that
`stage2_runs.csv` to the repo's `reports/stage2_runs.csv`.

## Stage 3: fusion model

`lungrisk.fusion` combines the stages per patient by stacking (late fusion): a logistic
regression on `logit(prob)` of the clinical risk and the CT score, fitted only on
patients that have both.

| Config | Clinical input | CT input | Command |
|---|---|---|---|
| `configs/fusion_nodules.yaml` | Stage 1 on LUNA25 age and sex (`clinical_luna25`) | nodule model, per-patient max (`nodule_resnet3d`) | `make train-fusion-nodules` |
| `configs/fusion.yaml` | Stage 1 (`latest`) | whole-scan CT model (`latest`) | `make train-fusion` |

Full NLST clinical data will replace the LUNA25 fields later (`configs/clinical_nlst.yaml`).

**LUNA25 clinical risk.** Run after `make patches`:

```bash
make luna25-clinical   # data/processed/luna25_clinical.csv: patient_id, label, age, sex
make train-clinical CLINICAL_CONFIG=configs/clinical_luna25.yaml
make train-nodules
make train-fusion-nodules
```

The patients and labels come from the nodule patient table, so the clinical and CT inputs
share both; age is `Age_at_StudyDate` at the patient's first study, sex is `Gender`.
LUNA25 documents no `Gender` codes: `make luna25-clinical` prints the codes it found;
map them in `data.values.sex` of `configs/clinical_luna25.yaml` (training stops on any
unmapped code). Ages outside the NLST range (55-74, Aberle et al. 2010) are dropped.

**Inputs.** Every stage writes the same per-patient file (`lungrisk.common.predictions`):
`patient_id, split, label, prob`, where `split` is `oof` (a training patient, predicted by
a model not fitted on them) or `test`. `fusion.inputs` picks each stage's file: `latest`
(newest run of that stage), `latest:<run_name>` (newest run with that `run_name`) or a
path. Fusion checks each file against the shared split and refuses one made with another
split. It fits only on `oof` rows and evaluates once on `test` rows. The nodule model has
`oof` rows only for its validation patients, so the nodule fusion fits on those; a
whole-scan model without `train.cv_folds` has the same limit (fusion logs a warning).

**Recalibration** (`fusion.calibration`; on in `fusion_nodules.yaml`, off in
`fusion.yaml`). The `oof` patients are split by patient into stacker-fitting patients
and held-out validation patients (`val_size`). The stacker is fitted on the first. On
the validation patients it is recalibrated with Platt scaling and with isotonic
regression, and the method with the lowest Brier score wins. Isotonic regression always
has the lowest Brier on the points it was fitted on, so each method is scored
out-of-fold (`cv_folds`-fold CV over the validation patients); the winner is then
refitted on all of them.

**Horizons.** The model returns `{years: probability}` (`lungrisk.fusion.horizons.
FusionRiskModel`; planned NLST outcomes: 1, 3 and 6 years). For now a run fits one horizon,
the follow-up window of its label, which `fusion.horizon_years` must state. It has no
default: the LUNA25 `label` (malignant nodule) has no documented window, so training
stops until it is set.

**Outputs.** `reports/runs/<timestamp>_<run_name>/`:

- `stage3_metrics.csv` (copied to `evaluation.comparison_csv`): clinical only vs CT only
  vs fused (and fused before recalibration) on the same patients, on the validation and
  test splits (CV and test without recalibration): AUC with 95% bootstrap CI, Brier,
  calibration slope and intercept, and AUC(fused) - AUC(input) with its paired bootstrap
  95% CI. A CI that excludes 0 means fusion differs from that input.
- `figures/calibration_comparison_<split>.png`: the models' calibration curves overlaid,
  plus one calibration plot per model and split.
- `metrics.json`: the same metrics (`cv_oof`: stacker CV in its fitting patients; `val`;
  `test`; `*_clinical_only`, `*_ct_only`, `*_fusion_uncalibrated`) and `auc_difference`.
- `artifacts.json`: input files, stacker coefficients, the recalibration choice with each
  method's cross-validated Brier, `horizon_years` and `horizons`
  (`FusionRiskModel.load(run_dir)`).

Also `models/<run>/fusion.joblib` and `data/processed/predictions/<run>_fusion.csv`
(gitignored).

## Stage 4: explanations

`lungrisk.explain` explains trained runs; it trains nothing. `configs/explain.yaml` picks
the run of each stage (`latest` or a run folder name). Each reloaded model must
reproduce its run's saved test predictions, so the explanations belong to the model
that was evaluated.

Every output says what an explanation is: a feature value or image region
"associated with higher predicted risk" (or lower), never a cause
(`lungrisk.explain.wording`, checked by the tests).

- `make explain-tabular`: SHAP values (in log-odds) for the clinical model (linear SHAP
  for logistic regression, `shap.TreeExplainer` interventional TreeSHAP for XGBoost; a
  Platt-recalibrated model's values are scaled by its slope) and the fusion model (if it
  is isotonic-recalibrated, a step map that is not additive, the values explain the
  stacker's log-odds before that map). `explain.clinical_model` picks the Stage 1 model:
  `xgboost` in `configs/explain.yaml` (TreeSHAP even when the primary model is the
  logistic regression; its reload is checked against the run's saved test AUC and
  Brier) or `primary`.
  The reference is a seeded sample of the run's training patients; the explained
  patients are its test patients. Missing indicators and one-hot columns are summed
  back to their clinical feature. Per patient, `base_value + sum(SHAP) = logit(prob)`
  (checked on every run). Figures: a global summary (one dot per patient and feature)
  and a waterfall per patient (`explain.waterfall_max_patients`, default the first 20
  test patients): from the reference average, each feature's contribution in red
  (associated with higher predicted risk) or blue (lower), to the patient's log-odds.
- `make explain-ct`: Grad-CAM maps for the whole-scan CT model's test patients at
  `explain.ct.target_layer`. They are coarse (an 8^3 grid for resnet `layer4` on 128^3
  volumes) and show where the model looked, not a lesion outline. A model-randomisation
  sanity check (Adebayo et al., NeurIPS 2018) compares each map with one from the same
  network with random weights; a median Spearman correlation near 1 means the maps do
  not reflect what the model learned.
- `make explain-nodules`: Grad-CAM for the 3D nodule model (`explain.nodule_run`) on its
  test patches, at `explain.nodule.target_layer` (`layer4`, the last convolutional block:
  a 3^3 grid on the 48^3 patches, upsampled). One figure per patch: the axial, coronal
  and sagittal slices through the patch centre (the nodule), without and with the map.
  Sanity check: the same Grad-CAM with every weight re-initialised, with the same figure
  per patch. A patch's heatmap counts as changed if the Spearman correlation of the two
  maps is below `explain.nodule.sanity_max_spearman` (0.5, a project setting: the paper
  gives no cut-off); the check passes if most heatmaps changed, and warns otherwise.
- `make explain`: all three, in separate processes.

Outputs: `reports/runs/<timestamp>_explain_tabular/` (`importance.json`: mean |SHAP| per
feature; `figures/importance_*.png`), `reports/runs/<timestamp>_explain_ct/` and
`reports/runs/<timestamp>_explain_nodules/` (`explanations.json`: settings, counts,
sanity-check summary; for nodules also `figures/gradcam_sanity_spearman.png`, the
histogram of correlations). These are aggregates only. Per-patient SHAP tables, summary
plots, waterfalls, saliency maps and scan overlays (both nodule figures per patch:
`figures/gradcam_<i>.png`, `figures/gradcam_random_<i>.png`) go to
`data/processed/explanations/<run>/` (gitignored). Explanations describe the model, not
the patient's biology.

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
| `POST /predict/clinical` | `{"features": {...}, "explain": true, "top_k": 5, "figure": true}` -> the model's risk, PLCOm2012's risk, the top SHAP factors in words, a waterfall PNG (base64) |
| `POST /predict/ct` | multipart `files` (a `.mhd` with its `.raw`, a `.zip` of one DICOM series, or one `.nii` / `.nii.gz` / `.nrrd` / `.mha`) and `nodules` (JSON `[{"x": .., "y": .., "z": ..}]`, world mm) -> each nodule's malignancy score and Grad-CAM PNG, and the patient score (the highest) |
| `POST /predict/ct/scan` | multipart `files` (as above) -> the whole-scan CT model's probability |
| `POST /predict/fusion` | `{"probabilities": {"clinical": p, "ct": p}}` (or `ctnodule`), from the endpoints above |

`features` are the run's raw input columns (`GET /models`: `inputs`), `null` = unknown,
plus, optionally, the PLCOm2012 inputs the model does not take (`reference_inputs`).
Invalid requests answer 422 with `errors`, one line per problem
(`features.age: must be a number, text or null, not list`).

- Inputs go through the same code as in training (pack-years, category handling,
  imputation; for CT, `preprocess_scan` with the run's saved settings). At start each
  model must reproduce its run's saved test predictions when the run's data is present
  (clinical table, the fusion inputs' prediction files, the CT cache); otherwise it is
  served as `verified: false` (and the tabular models without explanations).
- Clinical and fusion answers include SHAP values (log-odds) against a seeded sample of
  the run's training patients, as in Stage 4. An isotonic-recalibrated fusion model is
  served without them (`/models` says so). The clinical answer also lists the `top_k`
  factors ("age = 70: associated with higher predicted risk") and a waterfall figure.
- PLCOm2012's 6-year risk comes from the coefficients the clinical run was compared with
  (its `plcom2012.config`). It is `null` with a `note` when they are not pasted yet, for
  never smokers, or when an input is unknown; nothing is filled in.
- Nodules: there is no nodule detector, so the request gives the nodule centres in world
  mm (as in the LUNA16 / LUNA25 annotations; at most `serving.ctnodule.max_nodules`).
  Each nodule's patch is cut exactly as `make patches` did (the settings saved next to
  the run's patches) and scored; Grad-CAM (`serving.ctnodule.target_layer`) shows three
  orthogonal slices through the nodule. At start the model must reproduce its run's saved
  test patch probabilities when the patch files are there.
- Fusion is only served when the clinical and CT runs being served are the ones it was
  trained on; `/health` says which run to set otherwise.
- The API process never imports torch: each CT model (whole-scan, nodules) runs in its
  own worker process (see the OpenMP note in Setup). A scan that exceeds `serving.ct.timeout_s` has its
  worker restarted. With `preprocess.lung_mask: true`, lungmask downloads its weights on
  the worker's first start.
- Uploads are written to a temporary folder that is deleted after scoring; file names,
  values and scans are not logged or stored. Use de-identified research data only.
- Every response carries the "not for clinical use" disclaimer.

The app has two tabs, *Patient details* and *CT scan*, under the banner "Research
decision-support prototype, not for clinical use"; each result is a card with its
figures (waterfall, Grad-CAM per nodule) and the run's test AUC, Brier score and
calibration plot. A combined card below the tabs uses the fusion model when it is served.

### Dashboard API (`/api`)

The same process serves `/api/...` for a separate dashboard (e.g. Next.js on
http://localhost:3000, allowed by CORS). It keeps patients, assessments and CT jobs in
SQLite (`paths.api_dir`, default `data/api/lungrisk.db`, gitignored). Deployment settings
come from the environment or `.env` (copy `.env.example`): `LUNGRISK_SERVING_CONFIG`,
`LUNGRISK_DATABASE_URL`, `LUNGRISK_CT_JOBS_DIR`, `LUNGRISK_CORS_ORIGINS`. The full
schema is at http://127.0.0.1:8000/openapi.json.

| Endpoint | |
|---|---|
| `POST /api/predict/clinical` | `{"patient": {"code": "PT-001"} or {"id": 1}, "features": {...}, "ct_job_id": null}` -> the saved assessment: clinical risk, PLCOm2012 risk, CT score and fused risk (with a finished CT job), risk band, model version; and the top 8 SHAP values `[{feature, value, shap, ...}]` |
| `POST /api/ct/upload` | multipart `files` (as `/predict/ct`), `patient_code` or `patient_id`, and optionally `nodules` (JSON `[{"x", "y", "z", "diameter_mm"}]`, world mm) -> a job id (202); scored in the background by the nodule model (with `nodules`) or the whole-scan model (without) |
| `GET /api/ct/jobs/{id}` | status (`queued` / `running` / `done` / `failed`), progress 0-1, error; when done: `nodules` `[{id, x, y, z, diameter_mm, malignancy_prob}]` and `patient_ct_score` |
| `GET /api/ct/jobs/{id}/slices?nodule=1&plane=axial` | every slice of the nodule's patch (base64 grey PNG) and the matching Grad-CAM heatmaps (RGBA PNG, same size, alpha = the map) |
| `GET /api/patients`, `GET /api/patients/{id}` | patients with their latest assessment; one patient with all assessments and CT jobs |
| `GET /api/assessments?limit&offset&risk_band&patient_id` | assessments, newest first |
| `GET /api/assessments/{id}` | one assessment as `POST /api/predict/clinical` answered it: its notes, SHAP values and the band cut-offs are stored with it (an older database gets the new column at start-up) |
| `GET /api/stats?weeks=12` | counts per risk band, assessments per week, mean risks, CT jobs per status |
| `GET /api/model/metrics` | each served run's saved test AUC (95% CI), Brier score, ROC points and calibration points (binned as its calibration plot) |

- Errors always look like `{"detail": "...", "code": "ct_job_not_done", "disclaimer": "..."}`;
  invalid requests (`code: validation_error`) also list `errors`, one line per problem.
- Patients are stored under a pseudonymous `code` (letters, digits, `-`, `_`; no spaces,
  so not a name) with age and sex. Use study codes only, never names or record numbers.
- Risk bands use `serving.risk_bands` (`low_below`, `high_from`, `source`). They are
  medical thresholds, so `configs/serving.yaml` leaves them `null` until cut-offs with a
  cited source are set; until then `risk_band` is `null` with `risk_band_note`. The demo
  config has arbitrary placeholder bands, labelled as such.
- There is no nodule detector and no measurement: nodule centres (and the diameter, if
  the reader measured one) come with the upload. The uploaded scan is deleted when its job
  ends; each nodule's patch and Grad-CAM map are kept in `paths.explanations_dir`
  (`api_ct_jobs/`, gitignored) for `/slices`. A job left unfinished by a restart is marked
  failed.
- The fused risk is only given when the served fusion run was trained on the exact
  clinical and CT runs that produced the scores; otherwise `warnings` says why.

### Dashboard (`web/`)

A Next.js dashboard for the `/api` endpoints: overview, new assessment, CT analysis
(upload, job progress, nodule table and a slice viewer with the Grad-CAM overlay),
patients, model performance (AUC with 95% CI, Brier score, ROC and calibration) and
about. It is a client of the API only: no model or patient data lives in `web/`.

```bash
make web-install          # npm ci (Node.js 22.12 or later)
make api                  # or make demo-api, in another terminal
make web                  # http://localhost:3000
```

- The API address is `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`; copy
  `web/.env.example` to `web/.env.local`). The API must allow the dashboard's origin
  (`LUNGRISK_CORS_ORIGINS`, default `http://localhost:3000`; `127.0.0.1:3000` is a
  different origin).
- `web/lib/api/schema.ts` is generated from the API's OpenAPI document: after changing
  the API, run `make web-api-types` with the API running and commit the result.
- Every page shows "Research decision-support prototype, not for clinical use" and the
  API's serving notice (e.g. the synthetic demo). Risk bands appear only when the API
  serves cited cut-offs; each band is shown with its label, an icon and the probability,
  never colour alone.
- `make web-check` runs ESLint, Prettier, the TypeScript check, Vitest and the
  production build.

### Docker

`make docker` (`docker compose up --build`) runs the API (http://127.0.0.1:8000/docs) and
the app (http://127.0.0.1:8501) from one image (`Dockerfile`, Python 3.11, CPU torch).
`configs/`, `data/`, `models/` and `reports/` are mounted read-only, never copied into the
image (`.dockerignore`); lungmask weights go to a cache volume, and the dashboard's
database and CT job files to the `api-state` volume. Both ports listen on this machine
only.

### Synthetic demo

To show the API and app working without any real data:

```bash
make demo       # made-up patients, nodule patches and example scans; Stages 1-3 (~5 min CPU)
make demo-api   # serve the demo runs (configs/serving_demo.yaml)
make app        # http://localhost:8501
make demo-clean # remove the demo (data/demo/)
```

`lungrisk.demo` makes 360 made-up patients (`DEMO0001`...), a clinical table with three
generic features (`demo_marker_a`, `demo_marker_b`, `demo_group`; arbitrary effects, no
clinical meaning), 1-2 synthetic nodule patches per patient (`dataset: synthetic`, cut as
`make patches` cuts them) and two chest-like example scans to upload,
`data/demo/scans/demo_scan_{1,2}.mhd` + `.raw`, with their nodule coordinates in
`data/demo/scans/README.txt`. Then the clinical models, the 3D nodule model and the
fusion model are trained on them with the usual trainers (`configs/demo_*.yaml`) and the
demo's own patient split. Everything, runs included, goes to `data/demo/` (gitignored),
never `reports/`, so `make report` and `configs/serving.yaml` never see it. The API adds
`serving.notice` ("SYNTHETIC DEMO: ...") to every answer and the app shows it on every
page. The demo's numbers show that the software runs and nothing else: never report them,
and never describe these models as trained on LUNA16, LUNA25 or NLST.

## Report

`make report` (`scripts/make_report_figures.py --config configs/report.yaml`) regenerates
the mid-term report's tables and figures from finished runs: `reports/tables/`
(`model_summary.csv` / `.md` with every test AUC + 95% CI and Brier score, the runs'
comparison tables, fusion AUC differences, all nodule runs, mean |SHAP| per feature),
`reports/figures/` (`auc_summary.png`, and each reported run's own figures under
`<stage>/<run>/`) and `reports/report_manifest.json` (source runs, files). It reads
aggregates only (metrics.json, comparison tables, run figures) and evaluates nothing.
`report.runs` picks the run of each stage (`latest`, `latest:<run_name>`, a run folder,
`null`, or a list). Files from an earlier report that are no longer produced are removed.

## Data

Put datasets under `data/raw/` and write derived files to `data/processed/`. Nothing in
`data/` is committed. Record each dataset's source, version and licence/data-use terms
here once chosen.

### Public CT datasets

Paths are under `datasets:` in `configs/base.yaml`. Tables load with
`lungrisk.common.datasets`, scans with `lungrisk.ct.io`.

| Dataset | Expected layout under `data/raw/` | Loaders |
|---|---|---|
| [LUNA16](https://luna16.grand-challenge.org/Data/) (Setio et al., *Med Image Anal* 2017, [doi:10.1016/j.media.2017.06.015](https://doi.org/10.1016/j.media.2017.06.015)) | `luna16/subset0..9/<seriesuid>.mhd` + `.raw`, `luna16/annotations.csv`, `luna16/candidates_V2.csv` | `load_luna16_annotations`, `load_luna16_candidates`; `scan_index(root, suffixes=(".mhd",))` + `load_scan` |
| LUNA25 public training data ([CSV, Zenodo 14673658](https://zenodo.org/records/14673658), CC BY-NC 4.0; [images, Zenodo 14223624](https://zenodo.org/records/14223624), CC BY 4.0) | `luna25/LUNA25_Public_Training_Development_Data.csv`, `luna25/luna25_images/<SeriesInstanceUID>.<ext>` | `load_luna25_table`; `scan_index` + `load_scan` |
| NLST from TCIA (for later) | `nlst/<PatientID>/<study>/<series>/*.dcm` | `read_dicom_series`, `dicom_series_info`, `find_dicom_folders` |

`read_geometry` reads a scan's origin, spacing, direction and size from its header
without loading voxels.

**World and voxel coordinates.** LUNA16 nodule and candidate centres are world
coordinates in mm. `lungrisk.common.coordinates` converts them with the scan's origin,
spacing and direction (ITK convention: `world = origin + direction @ (spacing * index)`):

```python
from lungrisk.common.coordinates import add_voxel_coordinates, to_array_index
from lungrisk.ct.io import read_geometry

geometry = read_geometry(index[seriesuid])  # header only
ijk = geometry.world_to_voxel([x_mm, y_mm, z_mm])  # continuous (x, y, z) index
array[tuple(to_array_index(ijk))]  # NumPy arrays are (z, y, x)
located = add_voxel_coordinates(annotations, geometries, series_col="seriesuid")
```

**Before using these datasets for training:**

- **LUNA16 has no patient IDs**, only `seriesuid`; one patient can have several scans.
  Map each series to its LIDC-IDRI patient before any patient-level split.
- **LUNA16 `candidates_V2.csv` `class` is nodule (1) vs not a nodule (0)**, not malignancy.
  LUNA16 has no malignancy labels.
- **LUNA25 is drawn from NLST.** If NLST from TCIA is added too, the same patients can
  appear in both, so reconcile patient IDs before splitting.
- **LUNA25 has no data dictionary.** `label` 1 = malignant is inferred from the record's
  counts (2120 patients, 4069 scans, 555 malignant and 5608 benign nodules), and
  `CoordX/Y/Z` are assumed to be world mm. The audit notebook checks both on the real
  file. The scan file format is not documented; `.mha`, `.mhd`, `.nii(.gz)` and `.nrrd`
  are accepted. The pre-cut nodule blocks (`.npy` with pickled metadata) are not loaded.
- `.mhd` headers store voxel spacing, not the DICOM slice thickness. For DICOM,
  `dicom_series_info` gives both: SliceThickness from the header and the spacing between
  slice positions.

### Data audit

`notebooks/01_data_audit.ipynb` reports, for each dataset it finds: number of scans and
patients, slice thickness and spacing histograms, nodule size distribution (LUNA16
`diameter_mm`; LUNA25 has no size column), label balance (LUNA25 malignancy label;
LUNA16 nodule vs not), the LUNA25 column schema, missing values, and whether the
annotated coordinates fall inside their scans. Figures go to `reports/figures/audit_*.png`
(aggregates only) and the numbers to `reports/runs/<timestamp>_data_audit/metrics.json`.
Settings: `configs/data_audit.yaml`; another file with `LUNGRISK_AUDIT_CONFIG=path`.

```bash
.venv/bin/python -m pip install -e ".[notebooks]"   # JupyterLab
.venv/bin/jupyter lab notebooks/01_data_audit.ipynb
```

`tests/test_data_audit_notebook.py` runs the notebook's cells on a synthetic LUNA16 /
LUNA25 / NLST tree, so keep it runnable. Clear all outputs before committing.

## Project rules

See [CLAUDE.md](CLAUDE.md): patient-level splits, AUC with 95% CI + Brier + calibration,
fixed seeds with saved configs/metrics, no data or weights in git, cited medical
constants, and tests for every data transform.
