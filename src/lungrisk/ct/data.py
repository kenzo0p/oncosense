"""Stage 2 training data: cached volumes from ``make preprocess-ct`` plus labels.

Tests in ``tests/test_ct_data.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from lungrisk.common.tables import read_table
from lungrisk.common.validation import check_patient_table
from lungrisk.ct.cohort import PROCESSED_MANIFEST, SETTINGS_FILE, VOLUME_COL

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]

# Settings that do not change the cached volumes (safe to differ from the cache).
_NON_VOLUME_SETTINGS = {"force_cpu"}


def _comparable(pcfg: dict[str, Any]) -> dict[str, Any]:
    roundtrip = yaml.safe_load(yaml.safe_dump(pcfg))  # tuples -> lists, etc.
    return {k: v for k, v in roundtrip.items() if k not in _NON_VOLUME_SETTINGS}


def load_processed_manifest(cfg: dict[str, Any]) -> pd.DataFrame:
    """Processed manifest, after checking the cache matches ``cfg['preprocess']``."""
    data = cfg["data"]
    out_dir = Path(data["processed_dir"])
    manifest_path, settings_path = out_dir / PROCESSED_MANIFEST, out_dir / SETTINGS_FILE
    if not manifest_path.is_file() or not settings_path.is_file():
        raise FileNotFoundError(f"No preprocessed CT cache in {out_dir}; run `make preprocess-ct`")

    cached = _comparable(yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {})
    wanted = _comparable(cfg["preprocess"])
    if cached != wanted:
        changed = sorted(k for k in cached.keys() | wanted.keys() if cached.get(k) != wanted.get(k))
        raise ValueError(
            f"Cached CT volumes were made with different preprocess settings {changed}; "
            "re-run `make preprocess-ct`"
        )

    manifest = read_table(manifest_path, patient_col=data["patient_col"])
    check_patient_table(
        manifest,
        patient_col=data["patient_col"],
        label_col=data["label_col"],
        table="processed CT manifest",
    )
    missing = [p for p in manifest[VOLUME_COL] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cached volume(s) missing, e.g. {missing[0]}")
    return manifest


def make_augment(acfg: dict[str, Any] | None) -> Augment | None:
    """Build a train-time augmentation from the ``augment`` config, or None if disabled.

    ``flip_axes``: axes of the (z, y, x) volume to flip, each with ``flip_prob``.
    ``intensity_shift``: add U(-s, s) to all voxels, then clip to [0, 1].
    """
    acfg = acfg or {}
    flip_axes = [int(a) for a in acfg.get("flip_axes") or []]
    flip_prob = float(acfg.get("flip_prob", 0.5))
    shift = float(acfg.get("intensity_shift", 0.0))
    if any(a not in (0, 1, 2) for a in flip_axes):
        raise ValueError("augment.flip_axes values must be 0, 1 or 2")
    if not 0.0 <= flip_prob <= 1.0:
        raise ValueError("augment.flip_prob must be in [0, 1]")
    if shift < 0:
        raise ValueError("augment.intensity_shift must be >= 0")
    if not flip_axes and shift == 0:
        return None

    def augment(volume: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = volume
        for axis in flip_axes:
            if rng.random() < flip_prob:
                out = np.flip(out, axis=axis)
        if shift > 0:
            out = np.clip(out + rng.uniform(-shift, shift), 0.0, 1.0)
        return np.ascontiguousarray(out, dtype=np.float32)

    return augment


class CTVolumeDataset(Dataset):
    """Yields ``(volume[1, z, y, x] float32 tensor, label float32 tensor)``.

    Augmentation randomness is seeded by ``(seed, epoch, index)``, so it is reproducible
    regardless of DataLoader worker count. Call :meth:`set_epoch` each epoch.
    """

    def __init__(
        self,
        volume_paths: Sequence[str | Path],
        labels: Sequence[int],
        *,
        augment: Augment | None = None,
        seed: int = 0,
    ) -> None:
        if len(volume_paths) != len(labels):
            raise ValueError("volume_paths and labels must have the same length")
        self.paths = [Path(p) for p in volume_paths]
        self.labels = [float(y) for y in labels]
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        volume = np.load(self.paths[idx]).astype(np.float32, copy=False)
        if volume.ndim != 3:
            raise ValueError(f"{self.paths[idx]} is not a 3D volume (shape {volume.shape})")
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            volume = self.augment(volume, rng)
        tensor = torch.from_numpy(np.ascontiguousarray(volume))[None]
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)
