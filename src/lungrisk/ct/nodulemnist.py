"""NoduleMNIST3D as nodule patches for the Stage 2 trainer (``lungrisk.ct.train``).

    python -m lungrisk.ct.nodulemnist --config configs/nodulemnist3d.yaml
    python -m lungrisk.ct.train --config configs/nodulemnist3d.yaml

Source: Yang J, Shi R, Wei D, et al. MedMNIST v2 - A large-scale lightweight benchmark
for 2D and 3D biomedical image classification. Sci Data. 2023;10:41.
doi:10.1038/s41597-022-01721-8. File ``nodulemnist3d_64.npz`` of MedMNIST+ (Zenodo
doi:10.5281/zenodo.10519652, CC BY 4.0), built from LIDC-IDRI (Armato SG III, et al.
Med Phys. 2011;38(2):915-931. doi:10.1118/1.3528204).

* Volumes: 64^3 uint8, MedMNIST's own crop around each nodule at 1 mm spacing. Its
  intensity window is MedMNIST's, not ``patches.hu_window``; here only scaled to [0, 1].
* Labels: MedMNIST's (1 = malignant, 0 = benign; LIDC malignancy rating 3 left out by
  MedMNIST). Used as given.
* Splits: MedMNIST's train / val / test.

**Limitation (CLAUDE.md rule 1).** The file has no patient IDs, so whether a LIDC patient
has nodules in two of MedMNIST's splits cannot be checked. Each nodule is therefore its
own pseudo-patient here (``NMN-<split>-<index>``), the overlap checks pass trivially, and
every run records ``data.caveat``; report its numbers as "nodule-level split, patient
overlap not checked". This is a separate cohort (LIDC-IDRI, other patients than LUNA25 /
NLST): its own split files under ``data.patches_dir``, never the shared
``data/processed/splits.csv``, and never fused with the LUNA25 clinical risk.

Tests in ``tests/test_ct_nodulemnist.py``; synthetic arrays only.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lungrisk.common.cohort_split import SPLIT_COL, TEST, TRAIN
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.splits import assert_no_patient_overlap
from lungrisk.ct.dataset import (
    NODULEMNIST,
    PATCH_TABLE,
    PATCHES_SUBDIR,
    SETTINGS_FILE,
    SPLITS,
    TASKS,
    VAL,
    patch_columns,
    patch_id,
    write_splits,
)

logger = get_logger(__name__)

# npz keys of each MedMNIST split
NPZ_KEYS = {s: (f"{s}_images", f"{s}_labels") for s in SPLITS}
PATIENTS_FILE = "patients.csv"


def to_patch(volume: np.ndarray) -> np.ndarray:
    """A MedMNIST uint8 volume as a float16 patch in [0, 1] (a new array)."""
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")
    if volume.dtype != np.uint8:
        raise TypeError(f"Expected uint8 MedMNIST voxels, got {volume.dtype}")
    return (volume.astype(np.float32) / 255.0).astype(np.float16)


def _labels(labels: np.ndarray, split: str) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError(f"{split} labels: expected shape (n,) or (n, 1), got {y.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{split} labels must be 0/1")
    return y.astype(int)


def nodule_table(labels: Mapping[str, np.ndarray], *, patient_col: str) -> pd.DataFrame:
    """One row per nodule: the patch table columns (``patch_columns``) plus ``split``.

    ``labels``: ``{train, val, test: 0/1 labels}``. Each nodule is its own pseudo-patient
    (see the module docstring). The inputs are not modified.
    """
    missing = [s for s in SPLITS if s not in labels]
    if missing:
        raise KeyError(f"labels missing splits {missing}")
    rows = []
    for split in SPLITS:
        for i, y in enumerate(_labels(labels[split], split)):
            key = f"NMN-{split}-{i:05d}"
            rows.append(
                (
                    patch_id(NODULEMNIST, key, (0.0, 0.0, 0.0)),
                    NODULEMNIST,
                    TASKS[NODULEMNIST],
                    key,
                    key,
                    np.nan,
                    np.nan,
                    np.nan,
                    int(y),
                    split,
                )
            )
    table = pd.DataFrame(rows, columns=[*patch_columns(patient_col), SPLIT_COL])
    if table.empty:
        raise ValueError("No nodules in any split")
    return table


def splits_of(table: pd.DataFrame, *, patient_col: str) -> dict[str, list[str]]:
    """``{train, val, test: [pseudo-patient IDs]}`` from :func:`nodule_table`."""
    out = {s: sorted(table.loc[table[SPLIT_COL] == s, patient_col]) for s in SPLITS}
    assert_no_patient_overlap(
        *(pd.DataFrame({patient_col: out[s]}) for s in SPLITS), patient_col=patient_col
    )
    return out


def shared_split_table(table: pd.DataFrame, *, patient_col: str) -> pd.DataFrame:
    """The cohort's own train/test split file: val patients count as train (as in the
    shared split, where validation is taken from the training patients)."""
    split = table[SPLIT_COL].map({TRAIN: TRAIN, VAL: TRAIN, TEST: TEST})
    return pd.DataFrame({patient_col: table[patient_col], SPLIT_COL: split})


def load_npz(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{split: (images, labels)}`` from a MedMNIST npz, after checking the keys and that
    images and labels have the same length."""
    with np.load(path) as npz:
        missing = [k for keys in NPZ_KEYS.values() for k in keys if k not in npz.files]
        if missing:
            raise KeyError(f"{path}: keys missing {missing}; found {npz.files}")
        out = {s: (npz[i], npz[y]) for s, (i, y) in NPZ_KEYS.items()}
    for s, (images, labels) in out.items():
        if len(images) != len(labels):
            raise ValueError(f"{s}: {len(images)} images but {len(labels)} labels")
    return out


def write_cohort(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Patches, patch table, patient table, split file and splits.json; returns the
    class counts per split."""
    patient_col, data = cfg["data"]["patient_col"], cfg["data"]
    arrays = load_npz(cfg["nodulemnist3d"]["npz"])
    table = nodule_table({s: y for s, (_, y) in arrays.items()}, patient_col=patient_col)
    out = Path(data["patches_dir"])
    folder = out / PATCHES_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        images = arrays[split][0]
        ids = table.loc[table[SPLIT_COL] == split, "patch_id"].tolist()
        for pid, volume in zip(ids, images, strict=True):
            np.save(folder / f"{pid}.npy", to_patch(volume))
    table[patch_columns(patient_col)].to_csv(out / PATCH_TABLE, index=False)
    (out / SETTINGS_FILE).write_text(
        yaml.safe_dump(
            {
                "source": "nodulemnist3d_64.npz (MedMNIST+, doi:10.5281/zenodo.10519652)",
                "size_mm": 64,
                "spacing_mm": 1.0,
                "intensity": "MedMNIST uint8 / 255 (window not documented in the file)",
                "dtype": "float16",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    table[[patient_col, "label"]].assign(dataset=NODULEMNIST).to_csv(
        Path(data["nodule_patients"]), index=False
    )
    split_file = Path(cfg["split"]["file"])
    split_file.parent.mkdir(parents=True, exist_ok=True)
    shared_split_table(table, patient_col=patient_col).to_csv(split_file, index=False)
    write_splits(
        data["splits_json"],
        splits_of(table, patient_col=patient_col),
        dataset=NODULEMNIST,
        patient_level=False,
        caveat=data["caveat"],
    )
    return table.groupby([SPLIT_COL, "label"]).size().unstack(fill_value=0).reindex(SPLITS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NoduleMNIST3D as Stage 2 nodule patches.")
    parser.add_argument("--config", default="configs/nodulemnist3d.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    counts = write_cohort(cfg)
    print("Nodules per split (0 = benign, 1 = malignant):\n")
    print(counts.to_string())
    print(f"\nPatches in {cfg['data']['patches_dir']}. {cfg['data']['caveat']}")


if __name__ == "__main__":
    main()
