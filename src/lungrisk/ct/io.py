"""Read CT volumes with SimpleITK.

Supports a single file (``.mhd``, ``.nii.gz``, ``.nrrd``, ...) or a folder holding one
DICOM series. Images stay as ``SimpleITK.Image`` so spacing/origin/direction are kept;
convert with :func:`to_array` only when you need raw voxels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk


def read_ct(path: str | Path) -> sitk.Image:
    """Read a CT volume from a file or a single-series DICOM folder."""
    path = Path(path)
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(path))
        if not series_ids:
            raise FileNotFoundError(f"No DICOM series found in {path}")
        if len(series_ids) > 1:
            raise ValueError(
                f"{path} holds {len(series_ids)} DICOM series; pass a folder with exactly one"
            )
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path), series_ids[0]))
        return reader.Execute()
    if not path.is_file():
        raise FileNotFoundError(path)
    return sitk.ReadImage(str(path))


def to_array(image: sitk.Image) -> np.ndarray:
    """Voxel array in SimpleITK's (z, y, x) order. A copy, safe to modify."""
    return sitk.GetArrayFromImage(image)
