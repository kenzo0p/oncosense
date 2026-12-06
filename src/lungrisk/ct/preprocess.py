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


def mask_bbox(mask: np.ndarray, margin: int = 0) -> tuple[slice, ...]:
    """Slices of the bounding box of non-zero ``mask`` voxels, grown by ``margin`` voxels
    on every side and clipped to the array."""
    if margin < 0:
        raise ValueError("margin must be >= 0")
    nonzero = np.nonzero(mask)
    if len(nonzero[0]) == 0:
        raise ValueError("mask is empty (no lung voxels found)")
    return tuple(
        slice(max(int(idx.min()) - margin, 0), min(int(idx.max()) + margin + 1, size))
        for idx, size in zip(nonzero, mask.shape, strict=True)
    )


def crop_to_mask(
    volume: np.ndarray, mask: np.ndarray, *, margin: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Crop ``volume`` and ``mask`` to the mask's bounding box (+ ``margin`` voxels)."""
    if volume.shape != mask.shape:
        raise ValueError(f"volume {volume.shape} and mask {mask.shape} shapes differ")
    box = mask_bbox(mask, margin)
    return volume[box].copy(), mask[box].copy()


def fill_outside_mask(volume: np.ndarray, mask: np.ndarray, value: float) -> np.ndarray:
    """Copy of ``volume`` with every voxel outside ``mask`` set to ``value``."""
    if volume.shape != mask.shape:
        raise ValueError(f"volume {volume.shape} and mask {mask.shape} shapes differ")
    return np.where(mask.astype(bool), volume, np.asarray(value, dtype=volume.dtype))


def pad_to_cube(volume: np.ndarray, value: float) -> np.ndarray:
    """Pad every axis (centred; odd remainder at the end) to the longest axis length."""
    side = max(volume.shape)
    pad = [((side - n) // 2, side - n - (side - n) // 2) for n in volume.shape]
    return np.pad(volume, pad, mode="constant", constant_values=value)


def resize_volume(volume: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Resize a 3D volume to exactly ``shape`` (z, y, x); returns float32.

    Pure downsampling uses area averaging (anti-aliased); otherwise trilinear.
    """
    import torch
    import torch.nn.functional as F

    if volume.ndim != 3 or len(shape) != 3:
        raise ValueError("resize_volume expects a 3D volume and a 3-value shape")
    if any(int(s) < 1 for s in shape):
        raise ValueError("target shape values must be >= 1")
    size = tuple(int(s) for s in shape)
    x = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None]
    if all(t <= s for t, s in zip(size, volume.shape, strict=True)):
        out = F.interpolate(x, size=size, mode="area")
    else:
        out = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
    return out[0, 0].numpy()
