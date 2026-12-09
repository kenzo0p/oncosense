"""Nodule patches: LUNA25 malignancy and LUNA16 candidates, patient-level splits, and
3D / 2D datasets with MONAI augmentation.

Settings: ``configs/nodules.yaml``. ``make patches`` runs the steps below; the MONAI
datasets are made by :func:`nodule_datasets`.

1. **Patch tables.** One row per patch: LUNA25 (``task: malignancy``, ``label`` 1 =
   malignant; one row per nodule annotation per scan) and LUNA16 ``candidates_V2.csv``
   (``task: nodule``, ``label`` = ``class``, 1 = nodule, 0 = not a nodule; for a later
   false-positive filter). All class-1 candidates are kept; class-0 candidates are a
   seeded sample of ``luna16_negatives_per_scan`` per scan (there are about 750 000;
   ``null`` keeps all). LUNA16 has no patient IDs: each ``seriesuid`` is mapped to its
   LIDC-IDRI patient with ``luna16_patient_map`` (e.g. the TCIA metadata of the LIDC-IDRI
   download). LUNA25 ``PatientID`` is used as is; it comes from NLST, so check it against
   the NLST IDs of any NLST data before combining the two.
2. **Patient table** ``data.nodule_patients`` (``patient_col``, ``label_col`` = has any
   positive patch, ``dataset``): ``make split`` reads it, so these patients get a place in
   the one shared train/test split (``split.file``; CLAUDE.md rule 1).
3. **Splits.** Train/test comes from the shared split; validation patients are a seeded,
   stratified share (``split.val_size``) of the training patients. Every patient is in
   exactly one of train / val / test, whatever dataset or nodule it has: the split unit
   is the patient, never the nodule. Saved to ``data.splits_json``.
4. **Patches**, ``size_mm`` per side at ``spacing_mm`` (64 x 64 x 64 voxels of 1 mm), are
   resampled from the original scans (linear), centred on the nodule / candidate, on a
   grid aligned with the patient axes (x, y, z), whatever the scan's direction. The centre
   lies midway between the two middle voxels (index (size - 1) / 2), so flips and 90-degree
   rotations keep it in place. Outside the scan: air (-1000 HU). HU clipped to
   ``hu_window`` and scaled to [0, 1]; saved as ``<patches_dir>/patches/<patch_id>.npy``
   ((z, y, x), ``dtype``). ``patch_id`` is a hash of dataset, series and centre, so file
   names hold no ID. Patches come from the original scans, not the lung-cropped cache of
   ``lungrisk.ct.preprocess``, because a patch around a nodule near the pleura reaches
   past that crop. Image metadata is dropped before anything else
   (:func:`lungrisk.ct.deid.strip_metadata`).
5. **Class counts** per dataset and split are printed and saved to the run's metrics.

The synthetic demo (``lungrisk.demo``, ``make demo``) writes made-up patches in this
format with ``dataset: synthetic`` (``task: malignancy``).

Outputs under ``data.patches_dir`` (gitignored): ``patches.csv`` (extracted patches, with
patient IDs), ``patch_failures.csv``, ``settings.yaml``. Tests in
``tests/test_ct_dataset.py``.

Heavy imports (torch, MONAI) are inside functions; this module never imports xgboost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from lungrisk.common.cohort_split import SPLIT_COL, TEST, TRAIN, load_split
from lungrisk.common.config import load_config
from lungrisk.common.coordinates import ImageGeometry
from lungrisk.common.datasets import (
    LUNA16_COORD_COLS,
    LUNA16_SERIES_COL,
    LUNA25_COORD_COLS,
    LUNA25_LABEL_COL,
    LUNA25_PATIENT_COL,
    LUNA25_SERIES_COL,
    load_luna16_candidates,
    load_luna25_table,
)
from lungrisk.common.log import get_logger
from lungrisk.common.splits import assert_no_patient_overlap, patient_train_test_split
from lungrisk.common.tables import patient_ids_as_text
from lungrisk.ct.deid import strip_metadata
from lungrisk.ct.io import read_ct, scan_index
from lungrisk.ct.preprocess import HU_AIR, window_and_scale

logger = get_logger(__name__)

LUNA25, LUNA16 = "luna25", "luna16"
# Made-up nodule patches of the synthetic demo (lungrisk.demo), in the LUNA25 format.
SYNTHETIC = "synthetic"
# NoduleMNIST3D (LIDC-IDRI nodules from MedMNIST, lungrisk.ct.nodulemnist): its own cohort,
# nodule-level split (no patient IDs in the file).
NODULEMNIST = "nodulemnist3d"
DATASETS = (LUNA25, LUNA16, SYNTHETIC, NODULEMNIST)
TASKS = {LUNA25: "malignancy", LUNA16: "nodule", SYNTHETIC: "malignancy", NODULEMNIST: "malignancy"}
LABEL_NAMES = {
    LUNA25: ("benign", "malignant"),
    LUNA16: ("non-nodule", "nodule"),
    SYNTHETIC: ("benign", "malignant"),
    NODULEMNIST: ("benign", "malignant"),
}
VAL = "val"
SPLITS = (TRAIN, VAL, TEST)
SPLITS_FORMAT = "lungrisk-patient-splits"
SPLITS_VERSION = 1
PATCHES_SUBDIR = "patches"
PATCH_TABLE = "patches.csv"
FAILURES_FILE = "patch_failures.csv"
SETTINGS_FILE = "settings.yaml"
COORD_COLS = ("x_mm", "y_mm", "z_mm")
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
PATCH_DTYPES = ("float16", "float32")
OK_STATUSES = ("extracted", "cached")


def patch_columns(patient_col: str) -> list[str]:
    return ["patch_id", "dataset", "task", patient_col, "series_uid", *COORD_COLS, "label"]


# --- patch tables ---------------------------------------------------------------------


def patch_id(dataset: str, series_uid: str, centre_xyz: Sequence[float]) -> str:
    """Stable file name of a patch: a hash of where it is, holding no ID itself."""
    x, y, z = (float(v) for v in centre_xyz)
    return hashlib.sha256(f"{dataset}|{series_uid}|{x:.3f}|{y:.3f}|{z:.3f}".encode()).hexdigest()[
        :16
    ]


def _finish(rows: pd.DataFrame, dataset: str, patient_col: str) -> pd.DataFrame:
    rows = rows.assign(dataset=dataset, task=TASKS[dataset])
    rows[patient_col] = patient_ids_as_text(rows[patient_col])
    rows["patch_id"] = [
        patch_id(dataset, s, c)
        for s, c in zip(rows["series_uid"], rows[list(COORD_COLS)].to_numpy(), strict=True)
    ]
    rows = rows[patch_columns(patient_col)].astype({"label": int})
    # The same point annotated twice is one patch; it must not carry two labels.
    n_labels = rows.groupby("patch_id")["label"].nunique()
    if (n_labels > 1).any():
        raise ValueError(
            f"{dataset}: {int((n_labels > 1).sum())} location(s) are annotated with both labels"
        )
    return rows.drop_duplicates("patch_id").sort_values("patch_id").reset_index(drop=True)


def luna25_patches(table: pd.DataFrame, *, patient_col: str) -> pd.DataFrame:
    """One patch per LUNA25 annotation row (a nodule in one scan); label 1 = malignant."""
    rows = pd.DataFrame(
        {
            patient_col: table[LUNA25_PATIENT_COL],
            "series_uid": table[LUNA25_SERIES_COL],
            **{
                c: table[src].astype(float)
                for c, src in zip(COORD_COLS, LUNA25_COORD_COLS, strict=True)
            },
            "label": table[LUNA25_LABEL_COL],
        }
    )
    return _finish(rows, LUNA25, patient_col)


def load_series_patient_map(path: str | Path, *, series_col: str, patient_col: str) -> dict:
    """``{series UID: patient ID}`` from a table such as the TCIA metadata of LIDC-IDRI."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"LUNA16 needs the LIDC-IDRI patient of each series ({path} not found). "
            "Set patches.luna16_patient_map to a table of series UID -> patient ID, "
            "or patches.luna16: false"
        )
    table = pd.read_csv(path, dtype=str)
    missing = [c for c in (series_col, patient_col) if c not in table.columns]
    if missing:
        raise KeyError(f"{path.name}: columns missing {missing}; found {list(table.columns)}")
    table = table[[series_col, patient_col]].dropna().drop_duplicates()
    if table[series_col].duplicated().any():
        raise ValueError(f"{path.name}: a series UID is listed under two patients")
    return dict(zip(table[series_col].str.strip(), table[patient_col].str.strip(), strict=True))


def _series_seed(seed: int, series_uid: str) -> list[int]:
    return [seed, int(hashlib.sha256(series_uid.encode()).hexdigest()[:8], 16)]


def sample_candidates(
    candidates: pd.DataFrame, *, negatives_per_scan: int | None, seed: int
) -> pd.DataFrame:
    """All class-1 candidates and up to ``negatives_per_scan`` class-0 candidates per scan.

    Seeded per scan from (seed, series UID), and independent of the row order.
    """
    if negatives_per_scan is not None and negatives_per_scan < 0:
        raise ValueError("patches.luna16_negatives_per_scan must be >= 0 or null")
    order = [LUNA16_SERIES_COL, *LUNA16_COORD_COLS]
    cand = candidates.sort_values(order, kind="mergesort").reset_index(drop=True)
    if negatives_per_scan is None:
        return cand
    keep = cand["class"] == 1
    negatives = cand[cand["class"] == 0]
    for series, idx in negatives.groupby(LUNA16_SERIES_COL).groups.items():
        rng = np.random.default_rng(_series_seed(seed, str(series)))
        chosen = rng.choice(np.asarray(idx), size=min(negatives_per_scan, len(idx)), replace=False)
        keep.loc[chosen] = True
    return cand[keep].reset_index(drop=True)


def luna16_patches(
    candidates: pd.DataFrame,
    series_to_patient: Mapping[str, str],
    *,
    patient_col: str,
    negatives_per_scan: int | None,
    seed: int,
) -> pd.DataFrame:
    """Patches of LUNA16 candidates (label = class: 1 nodule, 0 not), with patient IDs."""
    cand = sample_candidates(candidates, negatives_per_scan=negatives_per_scan, seed=seed)
    patients = cand[LUNA16_SERIES_COL].map(series_to_patient)
    if patients.isna().any():
        n = cand.loc[patients.isna(), LUNA16_SERIES_COL].nunique()
        raise ValueError(
            f"{n} LUNA16 series have no patient in luna16_patient_map; every series needs "
            "its LIDC-IDRI patient before a patient-level split"
        )
    rows = pd.DataFrame(
        {
            patient_col: patients,
            "series_uid": cand[LUNA16_SERIES_COL],
            **{c: cand[src] for c, src in zip(COORD_COLS, LUNA16_COORD_COLS, strict=True)},
            "label": cand["class"],
        }
    )
    return _finish(rows, LUNA16, patient_col)


def patient_table(patches: pd.DataFrame, *, patient_col: str, label_col: str) -> pd.DataFrame:
    """One row per patient: ``label_col`` = 1 if any of their patches is positive, and the
    dataset(s) they come from. The source ``make split`` reads (``data.nodule_patients``)."""
    if patches.empty:
        raise ValueError("No patches: nothing to split")
    table = patches.groupby(patient_col, as_index=False).agg(
        **{label_col: ("label", "max")}, dataset=("dataset", lambda d: "+".join(sorted(set(d))))
    )
    return table.astype({patient_col: object, label_col: int})


def build_patch_table(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Patch rows of every enabled dataset (``patches.luna25`` / ``patches.luna16``)."""
    pcfg, sources = cfg["patches"], cfg["datasets"]
    patient_col = cfg["data"]["patient_col"]
    parts = []
    if pcfg.get(LUNA25, True):
        table = load_luna25_table(sources[LUNA25]["csv"])
        parts.append(luna25_patches(table, patient_col=patient_col))
    if pcfg.get(LUNA16, True):
        pmap = pcfg["luna16_patient_map"]
        parts.append(
            luna16_patches(
                load_luna16_candidates(sources[LUNA16]["candidates"]),
                load_series_patient_map(
                    pmap["path"], series_col=pmap["series_col"], patient_col=pmap["patient_col"]
                ),
                patient_col=patient_col,
                negatives_per_scan=pcfg.get("luna16_negatives_per_scan"),
                seed=int(cfg["seed"]),
            )
        )
    if not parts:
        raise ValueError("Enable at least one of patches.luna25 / patches.luna16")
    return pd.concat(parts, ignore_index=True)


# --- splits ---------------------------------------------------------------------------


def build_splits(
    patients: pd.DataFrame,
    shared: pd.DataFrame,
    *,
    patient_col: str,
    label_col: str,
    val_size: float,
    seed: int,
) -> dict[str, list[str]]:
    """``{train, val, test: [patient IDs]}``: train/test from the shared split, val a
    seeded share of the training patients (stratified on dataset and label when every
    stratum has enough patients). Raises if a patient is missing from the shared split."""
    if not 0 < val_size < 1:
        raise ValueError("split.val_size must be between 0 and 1")
    patients = patients.assign(**{patient_col: patient_ids_as_text(patients[patient_col])})
    if patients[patient_col].duplicated().any():
        raise ValueError("The patient table must list each patient once")
    lookup = dict(zip(patient_ids_as_text(shared[patient_col]), shared[SPLIT_COL], strict=True))
    assigned = patients[patient_col].map(lookup)
    if assigned.isna().any():
        raise ValueError(
            f"{int(assigned.isna().sum())} patient(s) are not in the shared split file; run "
            "`make split` (it reads data.nodule_patients) and then this step again"
        )
    train, test = patients[assigned == TRAIN], patients[assigned == TEST]
    if len(train) < 2:
        raise ValueError("Fewer than 2 training patients: no validation split possible")
    strata = train["dataset"].astype(str) + ":" + train[label_col].astype(str)
    n_val = math.ceil(val_size * len(train))
    stratify = (
        strata.value_counts().min() >= 2 and min(n_val, len(train) - n_val) >= strata.nunique()
    )
    if not stratify:
        logger.warning("Validation split not stratified: too few patients per dataset and label")
    fit, val = patient_train_test_split(
        train.assign(_stratum=strata),
        patient_col=patient_col,
        test_size=val_size,
        seed=seed,
        label_col="_stratum" if stratify else None,
    )
    assert_no_patient_overlap(fit, val, test, patient_col=patient_col)
    return {
        name: sorted(df[patient_col]) for name, df in zip(SPLITS, (fit, val, test), strict=True)
    }


def write_splits(path: str | Path, splits: Mapping[str, list[str]], **info: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format": SPLITS_FORMAT, "version": SPLITS_VERSION, **info, "patients": dict(splits)}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_splits(path: str | Path, *, patient_col: str = "patient_id") -> dict[str, list[str]]:
    """``{train, val, test: [patient IDs]}`` from ``splits.json``, after checking that no
    patient is in two of them."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No patient splits at {path}; run `make patches`")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != SPLITS_FORMAT or set(doc.get("patients", {})) != set(SPLITS):
        raise ValueError(f"{path} is not a {SPLITS_FORMAT} file with {list(SPLITS)}")
    splits = {name: [str(p) for p in doc["patients"][name]] for name in SPLITS}
    assert_no_patient_overlap(
        *(pd.DataFrame({patient_col: ids}) for ids in splits.values()), patient_col=patient_col
    )
    return splits


def check_against_shared_split(
    splits: Mapping[str, list[str]], shared: pd.DataFrame, *, patient_col: str
) -> None:
    """Raise unless train + val patients are training patients of the shared split and
    test patients are its test patients (e.g. a stale splits.json)."""
    lookup = dict(zip(patient_ids_as_text(shared[patient_col]), shared[SPLIT_COL], strict=True))
    for name, ids in splits.items():
        expected = TEST if name == TEST else TRAIN
        wrong = [p for p in ids if lookup.get(p) != expected]
        if wrong:
            raise ValueError(
                f"{len(wrong)} {name} patient(s) of splits.json are not {expected} patients "
                "of the shared split; run `make patches` again"
            )


def attach_splits(
    patches: pd.DataFrame, splits: Mapping[str, list[str]], *, patient_col: str
) -> pd.DataFrame:
    """``patches`` with a ``split`` column; raises if a patch's patient has no split."""
    lookup = {p: name for name, ids in splits.items() for p in ids}
    split = patient_ids_as_text(patches[patient_col]).map(lookup)
    if split.isna().any():
        raise ValueError(
            f"{int(split.isna().sum())} patch(es) belong to patients without a split; run "
            "`make patches` again"
        )
    return patches.assign(**{SPLIT_COL: split})


def class_counts(patches: pd.DataFrame, *, patient_col: str) -> pd.DataFrame:
    """Patients, patches, and patches with label 0 / 1 (``label_0``, ``label_1``; names in
    :data:`LABEL_NAMES`) for each dataset and split. Aggregates only."""
    rows = []
    for dataset in [d for d in DATASETS if d in set(patches["dataset"])]:
        for name in SPLITS:
            part = patches[(patches["dataset"] == dataset) & (patches[SPLIT_COL] == name)]
            rows.append(
                {
                    "dataset": dataset,
                    "split": name,
                    "patients": int(part[patient_col].nunique()),
                    "patches": len(part),
                    "label_0": int((part["label"] == 0).sum()),
                    "label_1": int((part["label"] == 1).sum()),
                }
            )
    return pd.DataFrame(rows)


def named_class_counts(counts: pd.DataFrame) -> dict[str, dict[str, dict[str, int]]]:
    """``{dataset: {split: {patients, patches, <label 0 name>, <label 1 name>}}}``."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for row in counts.to_dict(orient="records"):
        neg, pos = LABEL_NAMES[row["dataset"]]
        out.setdefault(row["dataset"], {})[row["split"]] = {
            "patients": int(row["patients"]),
            "patches": int(row["patches"]),
            neg: int(row["label_0"]),
            pos: int(row["label_1"]),
        }
    return out


def format_class_counts(counts: pd.DataFrame) -> str:
    blocks = []
    for dataset, by_split in named_class_counts(counts).items():
        table = pd.DataFrame.from_dict(by_split, orient="index")
        blocks.append(f"{dataset} ({TASKS[dataset]}):\n{table.to_string()}")
    return "\n\n".join(blocks)


# --- patch extraction -----------------------------------------------------------------


def patch_geometry(centre_xyz: Sequence[float], *, size: int, spacing: float) -> ImageGeometry:
    """Grid of a ``size``^3 patch, ``spacing`` mm, aligned with the patient axes, whose
    centre (index (size - 1) / 2 on every axis) is ``centre_xyz`` (world mm)."""
    if size < 1 or spacing <= 0:
        raise ValueError("Patch size and spacing must be positive")
    origin = np.asarray(centre_xyz, dtype=float) - (size - 1) / 2 * spacing
    return ImageGeometry(
        origin=tuple(float(v) for v in origin),
        spacing=(float(spacing),) * 3,
        direction=IDENTITY,
        size=(int(size),) * 3,
    )


def extract_patch(
    image: sitk.Image,
    centre_xyz: Sequence[float],
    *,
    size: int,
    spacing: float,
    hu_window: Sequence[float],
) -> np.ndarray:
    """A (z, y, x) float32 patch in [0, 1] around ``centre_xyz`` (world mm): linear
    resampling of ``image`` (HU) onto :func:`patch_geometry`, air outside the scan, then the
    HU window. ``image`` is not modified."""
    if image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D CT image, got {image.GetDimension()}D")
    geometry = patch_geometry(centre_xyz, size=size, spacing=spacing)
    reference = sitk.Image([size] * 3, sitk.sitkFloat32)
    reference.SetOrigin(geometry.origin)
    reference.SetSpacing(geometry.spacing)
    reference.SetDirection(geometry.direction)
    resampled = sitk.Resample(
        image, reference, sitk.Transform(), sitk.sitkLinear, HU_AIR, sitk.sitkFloat32
    )
    return window_and_scale(sitk.GetArrayFromImage(resampled), *hu_window)


def patch_settings(pcfg: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that change a patch's voxels (saved next to the patches)."""
    size_mm, spacing = float(pcfg["size_mm"]), float(pcfg["spacing_mm"])
    size = size_mm / spacing if spacing > 0 else 0.0
    if size < 1 or abs(size - round(size)) > 1e-9:
        raise ValueError("patches.size_mm must be a positive whole multiple of spacing_mm")
    hu_window = pcfg.get("hu_window")
    if hu_window is None or len(hu_window) != 2 or None in hu_window:
        raise ValueError("Set patches.hu_window (two HU values, with a cited source)")
    if not float(hu_window[0]) < float(hu_window[1]):
        raise ValueError("patches.hu_window must be [low, high] with low < high")
    if pcfg.get("dtype", "float16") not in PATCH_DTYPES:
        raise ValueError(f"patches.dtype must be one of {PATCH_DTYPES}")
    return {
        "size": round(size),
        "spacing_mm": spacing,
        "hu_window": [float(v) for v in hu_window],
        "dtype": pcfg.get("dtype", "float16"),
    }


def _save_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _extract_scan(
    path: str, items: list[tuple[str, tuple[float, float, float]]], folder: str, settings: dict
) -> list[dict[str, Any]]:
    """Read one scan and write the patches ``items`` = [(patch_id, centre)] (a worker)."""
    try:
        image, _ = strip_metadata(read_ct(path))
        geometry = ImageGeometry.from_image(image)
    except Exception as exc:  # report the scan as failed; keep going with the others
        error = f"{type(exc).__name__}: {exc}"
        return [{"patch_id": pid, "status": "failed", "error": error} for pid, _ in items]
    results = []
    for pid, centre in items:
        if not bool(geometry.contains(geometry.world_to_voxel(centre))):
            results.append({"patch_id": pid, "status": "outside_scan", "error": None})
            continue
        try:
            patch = extract_patch(
                image,
                centre,
                size=settings["size"],
                spacing=settings["spacing_mm"],
                hu_window=settings["hu_window"],
            )
            _save_atomic(Path(folder) / f"{pid}.npy", patch.astype(settings["dtype"]))
            results.append({"patch_id": pid, "status": "extracted", "error": None})
        except Exception as exc:
            results.append(
                {"patch_id": pid, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            )
    return results


def scan_paths(cfg: Mapping[str, Any], datasets: Iterable[str]) -> dict[str, dict[str, Path]]:
    """``{dataset: {series UID: scan file}}`` of the datasets' scan folders."""
    sources = cfg["datasets"]
    folders = {LUNA25: sources[LUNA25]["images_dir"], LUNA16: sources[LUNA16]["scans_dir"]}
    out = {}
    for dataset in datasets:
        folder = Path(folders[dataset])
        out[dataset] = scan_index(folder) if folder.is_dir() else {}
        if not out[dataset]:
            logger.warning("%s: no scans found under %s", dataset, folder)
    return out


def extract_patches(
    patches: pd.DataFrame,
    scans: Mapping[str, Mapping[str, Path]],
    out_dir: str | Path,
    pcfg: Mapping[str, Any],
    *,
    workers: int = 1,
    force: bool = False,
) -> pd.DataFrame:
    """Write the patch of every row of ``patches`` that is not there yet.

    Returns ``[patch_id, status, error]``: status ``extracted``, ``cached`` (file already
    there, made with the same settings), ``missing_scan``, ``outside_scan`` (centre not
    inside its scan) or ``failed``. Patches made with other settings are refused unless
    ``force``, which re-extracts everything.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    settings = patch_settings(pcfg)
    out = Path(out_dir)
    folder = out / PATCHES_SUBDIR
    settings_file = out / SETTINGS_FILE
    if settings_file.is_file() and not force:
        saved = yaml.safe_load(settings_file.read_text(encoding="utf-8"))
        if saved != settings:
            raise ValueError(
                f"Patches in {out} were made with other settings {saved}; use --force to "
                "re-extract them all, or another data.patches_dir"
            )
    folder.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(yaml.safe_dump(settings, sort_keys=True), encoding="utf-8")

    results: list[dict[str, Any]] = []
    jobs: dict[tuple[str, str], list] = {}
    for row in patches.itertuples(index=False):
        if not force and (folder / f"{row.patch_id}.npy").is_file():
            results.append({"patch_id": row.patch_id, "status": "cached", "error": None})
            continue
        path = scans.get(row.dataset, {}).get(row.series_uid)
        if path is None:
            results.append({"patch_id": row.patch_id, "status": "missing_scan", "error": None})
            continue
        centre = (row.x_mm, row.y_mm, row.z_mm)
        jobs.setdefault((row.dataset, str(path)), []).append((row.patch_id, centre))
    logger.info(
        "%d patch(es) to extract from %d scan(s); %d already there",
        sum(len(v) for v in jobs.values()),
        len(jobs),
        sum(r["status"] == "cached" for r in results),
    )
    if workers == 1:
        for (_, path), items in jobs.items():
            results += _extract_scan(path, items, str(folder), settings)
    elif jobs:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            futures = [
                pool.submit(_extract_scan, path, items, str(folder), settings)
                for (_, path), items in jobs.items()
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                results += future.result()
                if done % 50 == 0:
                    logger.info("%d / %d scans done", done, len(futures))
    return pd.DataFrame(results, columns=["patch_id", "status", "error"])


# --- datasets (torch / MONAI imported lazily) -----------------------------------------


def clip_unit(x: Any) -> Any:
    """Clip to [0, 1] (NumPy arrays and torch tensors)."""
    return x.clip(0.0, 1.0)


def central_slices(x: Any) -> Any:
    """(1, n, n, n) patch -> (3, n, n): the axial, coronal and sagittal slices through the
    middle of the cube (index n // 2, at most half a voxel from the patch centre)."""
    if x.ndim != 4 or x.shape[0] != 1 or len(set(x.shape[1:])) != 1:
        raise ValueError(f"Expected a (1, n, n, n) patch, got shape {tuple(x.shape)}")
    c = x.shape[1] // 2
    views = [x[0, c, :, :], x[0, :, c, :], x[0, :, :, c]]
    if isinstance(x, np.ndarray):
        return np.stack(views)
    import torch

    return torch.stack(views)


def make_patch_transform(acfg: Mapping[str, Any], *, train: bool, dims: int = 3) -> Any:
    """MONAI ``Compose`` on ``{"image": (1, z, y, x) array}``.

    Training: random flips (each of ``flip_axes``, ``flip_prob``), random 90-degree
    rotations (each plane of ``rotate90_planes``, ``rotate90_prob``), an intensity shift
    U(-s, s) (``intensity_shift``, ``intensity_prob``) then clipping to [0, 1], and a random
    ``crop``^dims crop. Evaluation: the centre crop only. ``dims=2``: the three central
    orthogonal slices are taken before cropping (3 channels, ``crop`` x ``crop``).
    """
    from monai.transforms import (
        CenterSpatialCropd,
        Compose,
        Lambdad,
        RandFlipd,
        RandRotate90d,
        RandShiftIntensityd,
        RandSpatialCropd,
    )

    if dims not in (2, 3):
        raise ValueError("dims must be 2 or 3")
    crop = int(acfg["crop"])
    if crop < 1:
        raise ValueError("augment.crop must be >= 1")
    flip_axes = [int(a) for a in acfg.get("flip_axes", (0, 1, 2))]
    planes = [tuple(int(a) for a in p) for p in acfg.get("rotate90_planes", ((1, 2),))]
    shift = float(acfg.get("intensity_shift", 0.0))
    probs = {k: float(acfg.get(k, 0.5)) for k in ("flip_prob", "rotate90_prob", "intensity_prob")}
    if any(a not in (0, 1, 2) for a in flip_axes) or any(
        len(p) != 2 or p[0] == p[1] or set(p) - {0, 1, 2} for p in planes
    ):
        raise ValueError("augment axes must be 0 (z), 1 (y) or 2 (x); planes two different axes")
    if shift < 0 or any(not 0 <= p <= 1 for p in probs.values()):
        raise ValueError("augment.intensity_shift must be >= 0 and probabilities in [0, 1]")

    steps: list[Any] = []
    if train:
        steps += [RandFlipd("image", prob=probs["flip_prob"], spatial_axis=a) for a in flip_axes]
        steps += [
            RandRotate90d("image", prob=probs["rotate90_prob"], max_k=3, spatial_axes=p)
            for p in planes
        ]
        if shift > 0:
            steps += [
                RandShiftIntensityd("image", offsets=shift, prob=probs["intensity_prob"]),
                Lambdad("image", func=clip_unit),
            ]
    if dims == 2:
        steps.append(Lambdad("image", func=central_slices))
    roi = (crop,) * dims
    steps.append(
        RandSpatialCropd("image", roi_size=roi, random_size=False)
        if train
        else CenterSpatialCropd("image", roi_size=roi)
    )
    return Compose(steps)


class NodulePatchDataset:
    """Map-style dataset of nodule patches (works with torch and MONAI DataLoaders).

    Item: ``{"image": float32 tensor (1, c, c, c) or, with dims=2, (3, c, c), "label":
    float32 tensor, "patient": patient ID}``, ``c = augment.crop``. Augmentation is seeded
    by ``(seed, epoch, index)``, so it is reproducible whatever the number of DataLoader
    workers; call :meth:`set_epoch` each epoch. Patch files are read, never written.
    """

    def __init__(
        self,
        files: Sequence[str | Path],
        labels: Sequence[int],
        patients: Sequence[str],
        *,
        transform: Any = None,
        seed: int = 0,
    ) -> None:
        if not len(files) == len(labels) == len(patients):
            raise ValueError("files, labels and patients must have the same length")
        self.files = [Path(f) for f in files]
        self.labels = [int(y) for y in labels]
        self.patients = [str(p) for p in patients]
        self.transform = transform
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        patch = np.load(self.files[index]).astype(np.float32)
        if patch.ndim != 3:
            raise ValueError(f"Patch {index} is not 3D (shape {patch.shape})")
        data = {"image": patch[None]}
        if self.transform is not None:
            if hasattr(self.transform, "set_random_state"):
                rng = np.random.default_rng([self.seed, self.epoch, index])
                self.transform.set_random_state(seed=int(rng.integers(2**31 - 1)))
            data = self.transform(data)
        image = torch.as_tensor(np.asarray(data["image"]), dtype=torch.float32)
        return {
            "image": image.contiguous(),
            "label": torch.tensor(float(self.labels[index])),
            "patient": self.patients[index],
        }


def load_patch_table(cfg: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(cfg["data"]["patches_dir"]) / PATCH_TABLE
    if not path.is_file():
        raise FileNotFoundError(f"No patch table at {path}; run `make patches`")
    # IDs as text: a hex patch_id can be all digits, and must keep its leading zeros.
    text = {cfg["data"]["patient_col"]: str, "series_uid": str, "patch_id": str}
    return pd.read_csv(path, dtype=text)


def nodule_datasets(
    cfg: Mapping[str, Any], dataset: str = LUNA25, *, dims: int = 3
) -> dict[str, NodulePatchDataset]:
    """``{train, val, test: NodulePatchDataset}`` for ``dataset`` (``luna25`` malignancy,
    ``luna16`` nodule vs not, or the demo's ``synthetic``), from ``make patches`` output.
    Training gets the random augmentation, val / test the centre crop. ``dims=2``: three
    central orthogonal slices (the 2D CNN baseline)."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    patient_col = cfg["data"]["patient_col"]
    splits = load_splits(cfg["data"]["splits_json"], patient_col=patient_col)
    check_against_shared_split(
        splits, load_split(cfg["split"]["file"], patient_col=patient_col), patient_col=patient_col
    )
    patches = load_patch_table(cfg)
    patches = attach_splits(patches[patches["dataset"] == dataset], splits, patient_col=patient_col)
    folder = Path(cfg["data"]["patches_dir"]) / PATCHES_SUBDIR
    out = {}
    for name in SPLITS:
        part = patches[patches[SPLIT_COL] == name]
        out[name] = NodulePatchDataset(
            [folder / f"{p}.npy" for p in part["patch_id"]],
            part["label"].tolist(),
            part[patient_col].tolist(),
            transform=make_patch_transform(cfg["augment"], train=name == TRAIN, dims=dims),
            seed=int(cfg["seed"]),
        )
    return out


# --- CLI ------------------------------------------------------------------------------


def write_patient_table(cfg: Mapping[str, Any], patches: pd.DataFrame) -> Path:
    data = cfg["data"]
    path = Path(data["nodule_patients"])
    path.parent.mkdir(parents=True, exist_ok=True)
    table = patient_table(patches, patient_col=data["patient_col"], label_col=data["label_col"])
    table.to_csv(path, index=False)
    return path


def build(cfg: dict[str, Any], *, workers: int = 1, force: bool = False) -> pd.DataFrame:
    """Patch tables, splits.json, patches; returns the class counts per dataset and split."""
    from lungrisk.common.tracking import start_run

    data = cfg["data"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    patch_settings(cfg["patches"])  # fail before reading any scan
    with start_run(cfg) as run:  # seeds; saves config + environment to reports/runs/
        patches = build_patch_table(cfg)
        write_patient_table(cfg, patches)
        patients = patient_table(patches, patient_col=patient_col, label_col=label_col)
        shared = load_split(cfg["split"]["file"], patient_col=patient_col)
        splits = build_splits(
            patients,
            shared,
            patient_col=patient_col,
            label_col=label_col,
            val_size=float(cfg["split"]["val_size"]),
            seed=int(cfg["seed"]),
        )
        write_splits(
            data["splits_json"],
            splits,
            shared_split_file=str(cfg["split"]["file"]),
            seed=int(cfg["seed"]),
            val_size=float(cfg["split"]["val_size"]),
        )

        out = Path(data["patches_dir"])
        datasets = sorted(set(patches["dataset"]))
        status = extract_patches(
            patches, scan_paths(cfg, datasets), out, cfg["patches"], workers=workers, force=force
        )
        merged = patches.merge(status, on="patch_id", how="left", validate="one_to_one")
        ok = merged["status"].isin(OK_STATUSES)
        merged.loc[ok, patch_columns(patient_col)].to_csv(out / PATCH_TABLE, index=False)
        merged.loc[~ok, ["patch_id", "dataset", "series_uid", "status", "error"]].to_csv(
            out / FAILURES_FILE, index=False
        )
        extracted = attach_splits(merged[ok], splits, patient_col=patient_col)
        counts = class_counts(extracted, patient_col=patient_col)
        run.save_metrics(
            {
                "patch_status": merged["status"].value_counts().to_dict(),
                "class_counts": named_class_counts(counts),
            }
        )
        return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Nodule patches (LUNA25 malignancy, LUNA16 candidates) and patient splits."
    )
    parser.add_argument("--config", default="configs/nodules.yaml")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (scans)")
    parser.add_argument("--force", action="store_true", help="re-extract every patch")
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="only write the patient table that `make split` reads (data.nodule_patients)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.tables_only:
        patches = build_patch_table(cfg)
        path = write_patient_table(cfg, patches)
        print(
            f"{len(patches)} patches of {patches[cfg['data']['patient_col']].nunique()} patients; "
            f"patient table: {path}"
        )
        return
    counts = build(cfg, workers=args.workers, force=args.force)
    print("Class counts per split (patches extracted):\n")
    print(format_class_counts(counts))
    failures = Path(cfg["data"]["patches_dir"]) / FAILURES_FILE
    n_failed = len(pd.read_csv(failures)) if failures.is_file() else 0
    if n_failed:
        print(f"\n{n_failed} patch(es) not extracted; see {failures}")


if __name__ == "__main__":
    main()
