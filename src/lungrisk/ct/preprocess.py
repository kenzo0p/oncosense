"""CT preprocessing transforms. Each one has tests in ``tests/test_ct_preprocess.py``.

The HU window is deliberately not hard-coded: take it from ``configs/ct.yaml`` and cite
the preprocessing protocol it comes from there (CLAUDE.md rule).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import SimpleITK as sitk

# Air is -1000 HU by definition: HU = 1000 * (mu - mu_water) / (mu_water - mu_air), so
# water = 0 and air = -1000. Source: Bushberg JT, Seibert JA, Leidholdt EM, Boone JM.
# The Essential Physics of Medical Imaging. 3rd ed. Lippincott Williams & Wilkins; 2012
# (Computed Tomography chapter). Used to fill voxels resampled from outside the scan.
HU_AIR = -1000.0

_INTERPOLATORS = {
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
    "nearest": sitk.sitkNearestNeighbor,  # use for label masks
}


def window_and_scale(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip intensities to ``[hu_min, hu_max]`` and rescale linearly to ``[0, 1]`` float32."""
    if hu_min is None or hu_max is None:
        raise ValueError("hu_min and hu_max are required; set preprocess.hu_window in config")
    if not hu_min < hu_max:
        raise ValueError(f"hu_min ({hu_min}) must be < hu_max ({hu_max})")
    clipped = np.clip(np.asarray(volume, dtype=np.float32), hu_min, hu_max)
    return (clipped - hu_min) / np.float32(hu_max - hu_min)


def resample_to_spacing(
    image: sitk.Image,
    spacing: Sequence[float],
    *,
    interpolator: str = "linear",
    default_value: float = HU_AIR,
) -> sitk.Image:
    """Resample ``image`` to ``spacing`` (mm, in x, y, z order), keeping its physical extent.

    Use ``interpolator="nearest"`` and ``default_value=0`` for label masks.
    """
    if len(spacing) != image.GetDimension():
        raise ValueError(f"spacing needs {image.GetDimension()} values, got {len(spacing)}")
    if any(s <= 0 for s in spacing):
        raise ValueError("spacing values must be positive")
    if interpolator not in _INTERPOLATORS:
        raise ValueError(f"interpolator must be one of {sorted(_INTERPOLATORS)}")

    old_size = np.array(image.GetSize())
    old_spacing = np.array(image.GetSpacing())
    new_spacing = np.array(spacing, dtype=float)
    new_size = np.maximum(np.round(old_size * old_spacing / new_spacing), 1).astype(int)

    return sitk.Resample(
        image,
        [int(s) for s in new_size],
        sitk.Transform(),
        _INTERPOLATORS[interpolator],
        image.GetOrigin(),
        [float(s) for s in new_spacing],
        image.GetDirection(),
        float(default_value),
        image.GetPixelID(),
    )
