# Notebooks

Exploration only; anything reusable moves into `src/lungrisk/` with tests.

- Name notebooks `NN_initials_topic.ipynb`, e.g. `01_ab_clinical_eda.ipynb`.
- **Clear all outputs before committing.** Outputs can contain patient-level data,
  which must never be committed.
- Load settings with `lungrisk.common.config.load_config` and start runs with
  `lungrisk.common.tracking.start_run`, the same as scripts.

Notebooks here:

- `01_data_audit.ipynb`: audit of the LUNA16 / LUNA25 / NLST files under `data/raw/`
  (see the README, "Data audit"). `tests/test_data_audit_notebook.py` runs its cells on
  synthetic data, so a broken cell fails `make test`.
- `02_ct_preprocessing.ipynb`: three scans of a CT cache (`make preprocess-ct-folder`)
  with their lung masks outlined, the sidecars, and coordinate mapping (LUNA16 nodules
  with `LUNGRISK_CT_ANNOTATIONS`). Cache folder: `LUNGRISK_CT_CACHE`. Its figures show
  scans. `tests/test_ct_preprocessing_notebook.py` runs it on synthetic phantoms.
- `03_stage2_kaggle_colab.ipynb`: trains the Stage 2 nodule models (3D ResNet-18 and the
  2D ImageNet baseline) on a Kaggle or Colab GPU: clones the repo, finds the uploaded
  patches, trains, saves weights and metrics. `tests/test_stage2_notebook.py` runs it on
  synthetic patches.

Jupyter is not in the base install: `.venv/bin/python -m pip install -e ".[notebooks]"`.
