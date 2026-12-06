# Notebooks

Exploration only; anything reusable moves into `src/lungrisk/` with tests.

- Name notebooks `NN_initials_topic.ipynb`, e.g. `01_ab_clinical_eda.ipynb`.
- **Clear all outputs before committing.** Outputs can contain patient-level data,
  which must never be committed.
- Load settings with `lungrisk.common.config.load_config` and start runs with
  `lungrisk.common.tracking.start_run`, the same as scripts.
