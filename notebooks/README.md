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

Jupyter is not in the base install: `.venv/bin/python -m pip install -e ".[notebooks]"`.
