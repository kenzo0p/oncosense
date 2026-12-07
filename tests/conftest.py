"""Shared fixtures. All data here is synthetic; tests never read data/."""

from __future__ import annotations

import os
import sys

# The test suite is the one place where torch (CT tests) and xgboost (clinical tests) share
# a process. On macOS they load two different OpenMP runtimes, which segfaults unless
# OpenMP is single-threaded. Must run before either library is imported. Project code
# keeps them in separate processes instead (see CLAUDE.md, test_openmp_processes.py).
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cohort() -> pd.DataFrame:
    """200 synthetic patients, 1-3 rows each, patient-level label with ~25% positives."""
    rng = np.random.default_rng(0)
    n_patients = 200
    ids = np.array([f"P{i:04d}" for i in range(n_patients)])
    labels = (rng.random(n_patients) < 0.25).astype(int)
    rows_per_patient = rng.integers(1, 4, size=n_patients)
    df = pd.DataFrame(
        {
            "patient_id": np.repeat(ids, rows_per_patient),
            "label": np.repeat(labels, rows_per_patient),
        }
    )
    df["feature"] = rng.normal(size=len(df)) + df["label"]
    return df


@pytest.fixture
def scores() -> tuple[np.ndarray, np.ndarray]:
    """Labels and moderately informative probabilities (AUC well above 0.5)."""
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.3).astype(int)
    logits = 1.5 * y + rng.normal(size=400) - 0.5
    return y, 1 / (1 + np.exp(-logits))


@pytest.fixture
def clinical_df() -> pd.DataFrame:
    return make_clinical_df()


def make_clinical_df() -> pd.DataFrame:
    """Synthetic one-row-per-patient clinical table for pipeline tests.

    Column names are deliberately generic: the effect sizes are arbitrary and carry no
    medical meaning. ``num_signal`` drives the label; ``num_noise`` does not.
    """
    rng = np.random.default_rng(42)
    n = 300
    signal = rng.normal(size=n)
    logits = 1.5 * signal - 1.0
    df = pd.DataFrame(
        {
            "patient_id": [f"S{i:04d}" for i in range(n)],
            "label": (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int),
            "num_signal": signal,
            "num_noise": rng.normal(size=n),
            "cat_a": rng.choice(["x", "y", "z"], size=n),
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "num_noise"] = np.nan  # some missingness
    df.loc[rng.choice(n, 10, replace=False), "cat_a"] = np.nan
    return df


def write_split(path, frame: pd.DataFrame, *, test_size: float = 0.25, seed: int = 7):
    """Write a shared patient split for ``frame`` (patient_id / label) to ``path``."""
    from lungrisk.common.cohort_split import assign_split

    table = assign_split(
        frame[["patient_id", "label"]].drop_duplicates(),
        patient_col="patient_id",
        label_col="label",
        test_size=test_size,
        seed=seed,
    )
    table.to_csv(path, index=False)
    return path


@pytest.fixture
def clinical_cfg(tmp_path, clinical_df) -> dict:
    """Minimal Stage 1 config writing runs/models into tmp_path, with a shared split."""
    split_file = write_split(tmp_path / "splits.csv", clinical_df)
    return {
        "seed": 7,
        "run_name": "clinical_test",
        "paths": {
            "reports_dir": str(tmp_path / "reports"),
            "models_dir": str(tmp_path / "models"),
            "predictions_dir": str(tmp_path / "predictions"),
        },
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "val_size": 0.2, "stratify": True},
        "cv": {"n_splits": 3},
        "evaluation": {"n_bootstrap": 200, "ci_level": 0.95, "calibration_bins": 5},
        "features": {"numeric": ["num_signal", "num_noise"], "categorical": ["cat_a"]},
        "preprocess": {"missing_indicator": True},
        "model": {"type": "logistic_regression", "params": {}},
    }


# --- Stage 1 with the schema fields and a stand-in for PLCOm2012 ------------------------

# ARBITRARY coefficients in the PLCOm2012 term forms, chosen so expected values are easy to
# compute by hand. NOT the published PLCOm2012 values; no medical meaning. The published
# ones go only in configs/plcom2012.yaml (pasted from the paper).
FAKE_PLCOM2012 = {
    "intercept": -2.0,
    "terms": {
        "age": {"form": "centred", "coefficient": 0.1, "centre": 60},
        "race_ethnicity": {
            "form": "category",
            "coefficients": {
                "white": 0.0,
                "black": 0.5,
                "hispanic": -0.3,
                "asian": -0.4,
                "american_indian_alaska_native": 0.2,
                "native_hawaiian_pacific_islander": 0.3,
            },
        },
        "education": {"form": "centred", "coefficient": -0.2, "centre": 4},
        "bmi": {"form": "centred", "coefficient": -0.1, "centre": 25},
        "copd": {"form": "indicator", "coefficient": 0.3},
        "personal_cancer_history": {"form": "indicator", "coefficient": 0.4},
        "family_history_lung_cancer": {"form": "indicator", "coefficient": 0.6},
        "smoking_status": {"form": "category", "coefficients": {"current": 0.7, "former": 0.0}},
        "cigarettes_per_day": {
            "form": "power",
            "coefficient": -1.0,
            "scale": 10,
            "exponent": -1,
            "centre": 0.5,
        },
        "smoking_duration": {"form": "centred", "coefficient": 0.02, "centre": 40},
        "years_since_quitting": {"form": "centred", "coefficient": -0.05, "centre": 10},
    },
}

# Arbitrary test bounds for every numeric schema field; not clinical limits.
TEST_SCHEMA_RANGES = {
    "age": [40, 90],
    "bmi": [10, 70],
    "cigarettes_per_day": [1, 300],
    "smoking_duration": [1, 80],
    "years_since_quitting": [0, 40],
}


def write_fake_plcom2012(path) -> str:
    import yaml

    path.write_text(yaml.safe_dump(FAKE_PLCOM2012, sort_keys=False), encoding="utf-8")
    return str(path)


def synthetic_marginals() -> dict:
    """The repository's NLST marginals (configs/synthetic_cohort.yaml; not data/)."""
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "synthetic_cohort.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_schema_cohort(n: int = 800, *, seed: int = 11) -> pd.DataFrame:
    """Synthetic people in schema fields, outcomes from the FAKE PLCOm2012 stand-in.

    The intercept (-3, arbitrary) gives about 1 positive in 6: imbalanced, yet enough
    positives in a small cohort for stable tests.
    """
    from lungrisk.clinical.plco import PLCOm2012
    from lungrisk.clinical.synthetic import generate_cohort

    model = PLCOm2012.from_config({**FAKE_PLCOM2012, "intercept": -3.0})
    return generate_cohort(synthetic_marginals(), model, n=n, seed=seed)


def stage1_cfg(root, cohort: pd.DataFrame, *, models=None, **overrides) -> dict:
    """Schema-based Stage 1 config (three models, PLCOm2012 stand-in) writing under root."""
    split_file = write_split(root / "splits.csv", cohort, test_size=0.15)
    cfg = {
        "seed": 7,
        "run_name": "clinical_stage1_test",
        "paths": {
            "reports_dir": str(root / "reports"),
            "models_dir": str(root / "models"),
            "predictions_dir": str(root / "predictions"),
        },
        "data": {"patient_col": "patient_id", "label_col": "label", "source": "table"},
        "split": {"file": str(split_file), "test_size": 0.15, "val_size": 0.15, "stratify": True},
        "schema": {"ranges": TEST_SCHEMA_RANGES, "out_of_range": "raise"},
        "cv": {"n_splits": 3},
        "evaluation": {
            "n_bootstrap": 100,
            "ci_level": 0.95,
            "calibration_bins": 10,
            "comparison_csv": str(root / "reports" / "stage1_metrics.csv"),
        },
        "features": {
            "numeric": [
                "age",
                "education",
                "bmi",
                "copd",
                "cigarettes_per_day",
                "smoking_duration",
                "years_since_quitting",
                "pack_years",
            ],
            "categorical": ["sex", "race_ethnicity", "smoking_status"],
            "pack_years_from": {
                "cigarettes_per_day": "cigarettes_per_day",
                "years_smoked": "smoking_duration",
            },
        },
        "preprocess": {"missing_indicator": True},
        "models": models
        or {
            "logistic_regression": {"params": {}},
            "xgboost": {"params": {"n_estimators": 30, "max_depth": 2}},
            "mlp": {"params": {"hidden_layer_sizes": [8], "max_iter": 1000}},
        },
        "class_weight": "balanced",
        "recalibrate": "sigmoid",
        "primary_model": "auto",
        "plcom2012": {"config": write_fake_plcom2012(root / "plcom2012.yaml")},
    }
    cfg.update(overrides)
    return cfg


def train_tabular_stages(
    root,
    clinical_df: pd.DataFrame,
    *,
    model_type="logistic_regression",
    fusion_calibration: dict | None = None,
):
    """Stage 1 on ``clinical_df``, a synthetic Stage 2 prediction file, then Stage 3
    (recalibrated with ``fusion_calibration``, ``fusion.calibration`` of the config).

    Returns ``(explain_cfg, results)`` with every output under ``root``.
    """
    from lungrisk.clinical.train import train_clinical
    from lungrisk.fusion.train import train_fusion

    split_file = write_split(root / "splits.csv", clinical_df)
    paths = {
        "reports_dir": str(root / "reports"),
        "models_dir": str(root / "models"),
        "predictions_dir": str(root / "predictions"),
        "explanations_dir": str(root / "explanations"),
    }
    common = {
        "seed": 7,
        "paths": paths,
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "val_size": 0.2, "stratify": True},
        "evaluation": {"n_bootstrap": 50, "ci_level": 0.95, "calibration_bins": 5},
        "cv": {"n_splits": 3},
    }
    params = {"n_estimators": 30} if model_type == "xgboost" else {}
    clinical_path = root / "clinical.csv"
    clinical_df.to_csv(clinical_path, index=False)
    clinical = train_clinical(
        {
            **common,
            "run_name": "clinical_test",
            "data": {**common["data"], "clinical_path": str(clinical_path)},
            "features": {"numeric": ["num_signal", "num_noise"], "categorical": ["cat_a"]},
            "preprocess": {"missing_indicator": True},
            "model": {"type": model_type, "params": params},
        }
    )
    # Synthetic Stage 2 output on the same split (a CT model is not needed here).
    split = pd.read_csv(split_file, dtype={"patient_id": str}).set_index("patient_id")
    rng = np.random.default_rng(3)
    y = clinical_df["label"].to_numpy()
    ct_path = root / "predictions" / "20261201-000000_ct_synthetic_ct.csv"
    pd.DataFrame(
        {
            "patient_id": clinical_df["patient_id"],
            "split": np.where(
                split.loc[clinical_df["patient_id"], "split"] == "train", "oof", "test"
            ),
            "label": y,
            "prob": 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=len(y))))),
        }
    ).to_csv(ct_path, index=False)
    fusion = train_fusion(
        {
            **common,
            "run_name": "fusion_test",
            "fusion": {
                "strategy": "late",
                "horizon_years": 1,
                "inputs": {"clinical": str(clinical.predictions_path), "ct": str(ct_path)},
                "calibration": fusion_calibration,
            },
            "model": {"type": "logistic_regression", "params": {}},
        }
    )
    explain_cfg = {
        **common,
        "run_name": "explain_test",
        "explain": {
            "clinical_run": "latest",
            "fusion_run": "latest",
            "tabular_models": ["clinical", "fusion"],
            "background_size": 100,
        },
    }
    return explain_cfg, {"clinical": clinical, "fusion": fusion}


# --- all three stages trained end to end (serving tests) ------------------------------

SCAN_SHAPE = (24, 24, 24)  # z, y, x of the synthetic raw scans
SCAN_SPACING = (1.5, 1.5, 1.5)
# Arbitrary settings for synthetic scans only; not a recommendation for real data.
SERVING_PCFG = {
    "hu_window": [-1000, 400],
    "target_spacing_mm": [1.5, 1.5, 1.5],
    "lung_mask": False,  # no lungmask download in tests
    "keep_aspect": True,
    "output_shape": [32, 32, 32],
}


def make_scan_array(label: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic HU-like (z, y, x) int16 volume; positives carry a bright cube."""
    arr = rng.normal(-700, 60, SCAN_SHAPE)
    if label:
        arr[4:12, 4:12, 4:12] += 900
    return arr.astype(np.int16)


def write_scan(path, arr: np.ndarray, spacing=SCAN_SPACING):
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    sitk.WriteImage(img, str(path))
    return path


def write_dicom_series(
    image,
    folder,
    *,
    series_uid: str = "1.2.826.0.1.3680043.2.1125.1.2",
    thickness: float | None = None,
    extra_tags: dict | None = None,
) -> list:
    """Write a 3D SimpleITK image as a DICOM series, one CT slice per file, positioned
    along z. Synthetic UIDs and no patient tags unless ``extra_tags`` (``{"0010|0010":
    ...}``, made-up values only) adds them. ``thickness`` sets SliceThickness (default:
    the z spacing). Several series may share ``folder``."""
    import SimpleITK as sitk

    folder.mkdir(parents=True, exist_ok=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    thickness = image.GetSpacing()[2] if thickness is None else thickness
    stem = series_uid.replace(".", "_")
    paths = []
    for i in range(image.GetDepth()):
        sl = image[:, :, i]
        position = image.TransformIndexToPhysicalPoint((0, 0, i))
        for tag, value in {
            "0008|0060": "CT",
            "0020|000d": "1.2.826.0.1.3680043.2.1125.1.1",
            "0020|000e": series_uid,
            "0008|0018": f"{series_uid}.{i + 1}",
            "0020|0013": str(i + 1),
            "0020|0037": "1\\0\\0\\0\\1\\0",
            "0020|0032": "\\".join(f"{c:g}" for c in position),
            "0018|0050": f"{thickness:g}",
            **(extra_tags or {}),
        }.items():
            sl.SetMetaData(tag, value)
        paths.append(folder / f"{stem}_{i:04d}.dcm")
        writer.SetFileName(str(paths[-1]))
        writer.Execute(sl)
    return paths


def train_serving_stages(root, n: int = 60):
    """Stage 1 (XGBoost), Stage 2 (CT model trained on raw synthetic scans) and Stage 3,
    all on the same ``n`` patients and shared split.

    Returns ``(serving_cfg, info)``; ``info`` holds the train results, the clinical
    table and each patient's raw scan path.
    """
    from lungrisk.clinical.train import train_clinical
    from lungrisk.ct.cohort import preprocess_cohort
    from lungrisk.ct.train import train_ct
    from lungrisk.fusion.train import train_fusion

    clinical_df = make_clinical_df().head(n).reset_index(drop=True)
    split_file = write_split(root / "splits.csv", clinical_df)
    common = {
        "seed": 7,
        "paths": {
            "reports_dir": str(root / "reports"),
            "models_dir": str(root / "models"),
            "predictions_dir": str(root / "predictions"),
            "explanations_dir": str(root / "explanations"),
        },
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "val_size": 0.2, "stratify": True},
        "evaluation": {"n_bootstrap": 50, "ci_level": 0.95, "calibration_bins": 5},
        "cv": {"n_splits": 3},
    }
    clinical_path = root / "clinical.csv"
    clinical_df.to_csv(clinical_path, index=False)
    clinical = train_clinical(
        {
            **common,
            "run_name": "clinical_test",
            "data": {**common["data"], "clinical_path": str(clinical_path)},
            "features": {"numeric": ["num_signal", "num_noise"], "categorical": ["cat_a"]},
            "preprocess": {"missing_indicator": True},
            "model": {"type": "xgboost", "params": {"n_estimators": 30}},
        }
    )

    rng = np.random.default_rng(5)
    scan_dir = root / "raw" / "scans"
    scan_dir.mkdir(parents=True)
    scans, rows = {}, []
    for pid, y in zip(clinical_df["patient_id"], clinical_df["label"], strict=True):
        scans[pid] = write_scan(scan_dir / f"{pid}.nii.gz", make_scan_array(int(y), rng))
        rows.append({"patient_id": pid, "label": int(y), "ct_path": f"scans/{pid}.nii.gz"})
    pd.DataFrame(rows).to_csv(root / "raw" / "ct_manifest.csv", index=False)
    ct_cfg = {
        **common,
        "run_name": "ct_test",
        "data": {
            **common["data"],
            "ct_manifest": str(root / "raw" / "ct_manifest.csv"),
            "path_col": "ct_path",
            "processed_dir": str(root / "processed_ct"),
        },
        "preprocess": dict(SERVING_PCFG),
        "augment": {},
        "model": {"architecture": "resnet10", "params": {}},
        "train": {
            "val_size": 0.25,
            "cv_folds": 3,  # out-of-fold CT predictions for every training patient
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "early_stopping_patience": 2,
            "num_workers": 0,
            "device": "cpu",
        },
    }
    preprocess_cohort(ct_cfg)
    ct = train_ct(ct_cfg)
    fusion = train_fusion(
        {
            **common,
            "run_name": "fusion_test",
            "fusion": {
                "strategy": "late",
                "horizon_years": 1,
                "inputs": {
                    "clinical": str(clinical.predictions_path),
                    "ct": str(ct.predictions_path),
                },
            },
            "model": {"type": "logistic_regression", "params": {}},
        }
    )
    serving_cfg = {
        **common,
        "run_name": "serving_test",
        "serving": {
            "clinical_run": "latest",
            "ct_run": "latest",
            "ctnodule_run": None,  # the nodule model: tests/test_serving_nodules.py
            "fusion_run": "latest",
            "explain": True,
            "background_size": 50,
            "ct": {
                "device": "cpu",
                "max_upload_mb": 1,
                "timeout_s": 120,
                "start_timeout_s": 180,
                "verify_patients": 3,
            },
        },
    }
    info = {
        "clinical": clinical,
        "ct": ct,
        "fusion": fusion,
        "clinical_df": clinical_df,
        "scans": scans,
    }
    return serving_cfg, info


@pytest.fixture(scope="session")
def served_stages(tmp_path_factory):
    """All three stages trained once per test session (see train_serving_stages)."""
    return train_serving_stages(tmp_path_factory.mktemp("served"))


def request_features(row: pd.Series, names) -> dict:
    """A clinical table row as an API request: NaN -> None (unknown)."""
    out = {}
    for name in names:
        value = row[name]
        if pd.isna(value):
            out[name] = None
        else:
            out[name] = value.item() if isinstance(value, np.generic) else value
    return out


# --- synthetic chest phantom (CT preprocessing tests) ----------------------------------

# Arbitrary phantom intensities, chosen only to look CT-like; no clinical meaning.
PHANTOM_HU = {"outside": -1000, "padding": -2000, "body": 40, "lung": -850, "nodule": 60}


def make_chest_phantom(
    *,
    size_xyz=(64, 56, 36),
    spacing=(0.8, 0.9, 2.5),
    origin=(-25.0, -20.0, -60.0),
    direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    nodule_index_xyz=(20, 28, 18),
    seed=0,
):
    """A synthetic CT-like image: a body cylinder with two lungs, air around it, padding
    outside a circular field of view, small vessels in the lungs and one bright nodule.

    Returns ``(image, info)``; ``info`` has the true lung mask (z, y, x), the nodule's
    world centre and its original voxel index (x, y, z).
    """
    import SimpleITK as sitk

    rng = np.random.default_rng(seed)
    nx, ny, nz = size_xyz
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (nx - 1) / 2, (ny - 1) / 2
    arr = np.full((nz, ny, nx), PHANTOM_HU["outside"], dtype=np.float32)
    fov = ((x - cx) / (nx / 2)) ** 2 + ((y - cy) / (ny / 2)) ** 2 > 1.0
    arr[fov] = PHANTOM_HU["padding"]
    body = ((x - cx) / (0.42 * nx)) ** 2 + ((y - cy) / (0.40 * ny)) ** 2 <= 1.0
    arr[body] = PHANTOM_HU["body"]
    lungs = np.zeros(arr.shape, dtype=bool)
    for side in (-1, 1):
        lx = cx + side * 0.18 * nx
        lungs |= (
            ((x - lx) / (0.13 * nx)) ** 2
            + ((y - cy) / (0.27 * ny)) ** 2
            + ((z - (nz - 1) / 2) / (0.36 * nz)) ** 2
        ) <= 1.0
    arr[lungs] = PHANTOM_HU["lung"]
    vessels = lungs & (rng.random(arr.shape) < 0.01)
    arr[vessels] = PHANTOM_HU["body"]
    ix, iy, iz = nodule_index_xyz
    nodule = (x - ix) ** 2 + (y - iy) ** 2 + ((z - iz) * spacing[2] / spacing[0]) ** 2 <= 9
    arr[nodule] = PHANTOM_HU["nodule"]
    arr += rng.normal(0, 5, arr.shape).astype(np.float32)

    image = sitk.GetImageFromArray(np.rint(arr).astype(np.int16))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    world = image.TransformContinuousIndexToPhysicalPoint([float(v) for v in nodule_index_xyz])
    return image, {
        "lungs": lungs,
        "nodule_world": np.asarray(world),
        "nodule_index": nodule_index_xyz,
    }


def lungs_segmenter(image):
    """Stands in for lungmask on phantoms: lung-like HU (below -500) inside the body."""
    import SimpleITK as sitk
    from scipy import ndimage

    arr = sitk.GetArrayFromImage(image)
    labels, _ = ndimage.label(arr < -500)
    border = np.unique(
        np.concatenate([labels[:, [0, -1], :].ravel(), labels[:, :, [0, -1]].ravel()])
    )
    return (~np.isin(labels, border) & (labels > 0)).astype(np.uint8)


# --- synthetic nodule patches (Stage 2 nodule model) -------------------------------------

PATCH_SIDE = 20  # voxels of the synthetic patches (real ones: 64)
PATCH_CROP = 16  # augment.crop for them (real: 48)


def make_patch(label: int, rng: np.random.Generator, side: int = PATCH_SIDE) -> np.ndarray:
    """A [0, 1] patch with a blob at the centre: larger and brighter when ``label`` is 1."""
    z, y, x = np.indices((side,) * 3) - (side - 1) / 2
    radius = (4.5 if label else 2.5) + rng.normal(0, 0.4)
    blob = (z**2 + y**2 + x**2 <= radius**2) * (0.75 if label else 0.55)
    noise = rng.normal(0.12, 0.04, size=blob.shape)
    return np.clip(blob + noise, 0, 1).astype(np.float16)


def synthetic_patient(i: int) -> str:
    return f"SYNPT{i:03d}"  # made up; distinctive, so tests can look for leaks


def make_patch_tree(root, *, n_per_label=(10, 8), seed: int = 0, luna16: bool = True) -> dict:
    """``make patches`` output for synthetic patients: patches/<patch_id>.npy, patches.csv,
    splits.json and the shared split file. Per label: 2 test, 2 val, the rest train
    patients; each has 1-3 LUNA25 nodules (a malignant patient: one malignant nodule).
    With ``luna16``, one LUNA16 candidate per patient too (must be ignored for luna25).
    Returns a full nodule training config (3D, CPU, 1 epoch, no pretrained weights)."""
    from pathlib import Path

    from lungrisk.ct.dataset import (
        PATCH_TABLE,
        PATCHES_SUBDIR,
        TASKS,
        patch_columns,
        patch_id,
        write_splits,
    )

    root = Path(root)
    rng = np.random.default_rng(seed)
    folder = root / "processed" / "patches"
    (folder / PATCHES_SUBDIR).mkdir(parents=True, exist_ok=True)
    rows, splits = [], {"train": [], "val": [], "test": []}
    pid = 0
    for label, n in enumerate(n_per_label):
        for k in range(n):
            patient = synthetic_patient(pid)
            pid += 1
            splits["test" if k < 2 else "val" if k < 4 else "train"].append(patient)
            series = f"1.2.840.99.{pid}"  # made up
            for j in range(int(rng.integers(1, 4))):
                y = int(label == 1 and j == 0)
                rows.append(
                    ("luna25", patient, series, (10.0 * j, 0.0, 0.0), y, make_patch(y, rng))
                )
            if luna16:
                rows.append(("luna16", patient, series, (0.0, 50.0, 0.0), 1, make_patch(1, rng)))
    records = []
    for dataset, patient, series, centre, y, patch in rows:
        pid_ = patch_id(dataset, series, centre)
        np.save(folder / PATCHES_SUBDIR / f"{pid_}.npy", patch)
        records.append((pid_, dataset, TASKS[dataset], patient, series, *centre, y))
    table = pd.DataFrame(records, columns=patch_columns("patient_id"))
    table.to_csv(folder / PATCH_TABLE, index=False)
    splits = {name: sorted(ids) for name, ids in splits.items()}
    write_splits(root / "processed" / "splits.json", splits)
    shared = pd.DataFrame(
        [(p, "test" if name == "test" else "train") for name, ids in splits.items() for p in ids],
        columns=["patient_id", "split"],
    )
    shared.to_csv(root / "processed" / "splits.csv", index=False)
    return {
        "seed": 3,
        "task": "nodule_malignancy",
        "run_name": "nodule_test",
        "paths": {
            "reports_dir": str(root / "reports"),
            "models_dir": str(root / "models"),
            "predictions_dir": str(root / "processed" / "predictions"),
        },
        "data": {
            "patient_col": "patient_id",
            "label_col": "label",
            "patches_dir": str(folder),
            "splits_json": str(root / "processed" / "splits.json"),
        },
        "split": {"file": str(root / "processed" / "splits.csv")},
        "augment": {
            "crop": PATCH_CROP,
            "flip_axes": [0, 1, 2],
            "flip_prob": 0.5,
            "rotate90_planes": [[1, 2]],
            "rotate90_prob": 0.5,
            "intensity_shift": 0.05,
            "intensity_prob": 0.5,
        },
        "model": {"architecture": "resnet18_3d"},
        "train": {
            "dataset": "luna25",
            "loss": "weighted_bce",
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "epochs": 1,
            "batch_size": 8,
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "warmup_epochs": 0,
            "min_lr_ratio": 0.0,
            "amp": True,
            "early_stopping_patience": 3,
            "num_workers": 0,
            "device": "cpu",
        },
        "evaluation": {
            "n_bootstrap": 50,
            "ci_level": 0.95,
            "calibration_bins": 5,
            "specificity": 0.9,
            "runs_csv": str(root / "reports" / "stage2_runs.csv"),
        },
    }
