"""Slices of a nodule patch and its Grad-CAM map as PNG images (``/api/ct/jobs/.../slices``).

A patch is the (z, y, x) volume the nodule model scored (values in [0, 1] after the HU
window); its Grad-CAM map has the same shape, scaled to [0, 1]. Slices are taken along
one plane (axial: z, coronal: y, sagittal: x) and drawn as in
``lungrisk.explain.nodules.patch_cam_figure`` (``origin="lower"``: the first row of the
array at the bottom). Each heatmap PNG has the slice's size and an alpha channel equal
to the map, so it can be laid over its slice as it is.

Per-patient images: returned to the caller, never written under reports/. Only numpy,
Pillow and matplotlib's colour maps (no pyplot). Tests in
``tests/test_serving_slices.py``.
"""

from __future__ import annotations

import io

import numpy as np

PLANES = ("axial", "coronal", "sagittal")
HEATMAP_CMAP = "inferno"  # as patch_cam_figure
MAX_SCALE = 8


def plane_slices(volume: np.ndarray, plane: str) -> np.ndarray:
    """``(n, rows, cols)`` slices of a (z, y, x) volume along ``plane``, rows flipped so
    the first array row is at the bottom of the image. ``volume`` is not modified."""
    volume = np.asarray(volume)
    if volume.ndim != 3 or 0 in volume.shape:
        raise ValueError(f"Expected a non-empty 3-D (z, y, x) volume, got shape {volume.shape}")
    if plane == "axial":
        stack = volume  # (z, y, x)
    elif plane == "coronal":
        stack = np.moveaxis(volume, 1, 0)  # (y, z, x)
    elif plane == "sagittal":
        stack = np.moveaxis(volume, 2, 0)  # (x, z, y)
    else:
        raise ValueError(f"plane must be one of {PLANES}, not {plane!r}")
    return np.ascontiguousarray(stack[:, ::-1, :])


def _unit(image: np.ndarray) -> np.ndarray:
    """Values clipped to [0, 1], NaN and inf as 0 (float32 copy)."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or 0 in image.shape:
        raise ValueError(f"Expected a non-empty 2-D image, got shape {image.shape}")
    return np.clip(np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)


def _png(pixels: np.ndarray, scale: int) -> bytes:
    from PIL import Image

    if not isinstance(scale, int) or isinstance(scale, bool) or not 1 <= scale <= MAX_SCALE:
        raise ValueError(f"scale must be an integer from 1 to {MAX_SCALE}")
    image = Image.fromarray(pixels)
    if scale > 1:
        image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def gray_png(image: np.ndarray, *, scale: int = 1) -> bytes:
    """A [0, 1] slice as an 8-bit grey PNG, each pixel ``scale`` x ``scale``."""
    return _png(np.round(_unit(image) * 255).astype(np.uint8), scale)


def heatmap_png(heat: np.ndarray, *, scale: int = 1) -> bytes:
    """A [0, 1] map as an RGBA PNG: colour from ``inferno``, alpha = the map."""
    from matplotlib import colormaps

    values = _unit(heat)
    rgba = colormaps[HEATMAP_CMAP](values)  # floats in [0, 1], shape (rows, cols, 4)
    rgba[..., 3] = values
    return _png(np.round(rgba * 255).astype(np.uint8), scale)


def slice_pngs(
    patch: np.ndarray, cam: np.ndarray, plane: str, *, scale: int = 1
) -> tuple[list[bytes], list[bytes]]:
    """Every slice of ``patch`` along ``plane`` and the matching Grad-CAM heatmap."""
    patch, cam = np.asarray(patch), np.asarray(cam)
    if patch.shape != cam.shape:
        raise ValueError(f"patch {patch.shape} and map {cam.shape} must have the same shape")
    images, heats = plane_slices(patch, plane), plane_slices(cam, plane)
    return (
        [gray_png(s, scale=scale) for s in images],
        [heatmap_png(h, scale=scale) for h in heats],
    )
