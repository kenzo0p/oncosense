"""World (mm) <-> voxel coordinates of a CT image, from its origin, spacing and direction.

ITK / SimpleITK convention (also used by ``.mhd``, ``.mha``, NIfTI read through ITK, and
LUNA16's world coordinates):

    world = origin + direction @ (spacing * index)
    index = (direction^-1 @ (world - origin)) / spacing

``index`` is in (x, y, z) order, continuous (voxel centres are whole numbers).
NumPy arrays from ``SimpleITK.GetArrayFromImage`` are indexed (z, y, x): use
:func:`to_array_index` before indexing an array.

No SimpleITK import at module level; :meth:`ImageGeometry.from_image` takes an image.
Tests in ``tests/test_coordinates.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ImageGeometry:
    """Where an image's voxels are in world space (all in (x, y, z) order)."""

    origin: tuple[float, float, float]  # world position (mm) of voxel index (0, 0, 0)
    spacing: tuple[float, float, float]  # mm between voxel centres
    direction: tuple[float, ...]  # 3x3 direction cosines, row-major (9 values)
    size: tuple[int, int, int] | None = None  # voxels along x, y, z

    def __post_init__(self) -> None:
        _check_geometry(self.origin, self.spacing, self.direction)
        if self.size is not None and (len(self.size) != 3 or min(self.size) < 1):
            raise ValueError(f"size must be 3 positive integers, got {self.size}")

    @classmethod
    def from_image(cls, image: Any) -> ImageGeometry:
        """Geometry of a 3D ``SimpleITK.Image`` (or an ``ImageFileReader`` after
        ``ReadImageInformation()``)."""
        if image.GetDimension() != 3:
            raise ValueError(f"Expected a 3D image, got {image.GetDimension()}D")
        return cls(
            origin=tuple(float(v) for v in image.GetOrigin()),
            spacing=tuple(float(v) for v in image.GetSpacing()),
            direction=tuple(float(v) for v in image.GetDirection()),
            size=tuple(int(v) for v in image.GetSize()),
        )

    def world_to_voxel(self, points: ArrayLike) -> np.ndarray:
        return world_to_voxel(points, self.origin, self.spacing, self.direction)

    def voxel_to_world(self, index: ArrayLike) -> np.ndarray:
        return voxel_to_world(index, self.origin, self.spacing, self.direction)

    def contains(self, index: ArrayLike) -> np.ndarray:
        """Whether continuous (x, y, z) indices fall inside the volume.

        A voxel covers its centre +- 0.5, so the volume spans -0.5 .. size - 0.5.
        """
        if self.size is None:
            raise ValueError("Geometry has no size; read it from the image header")
        idx = _as_points(index)
        upper = np.asarray(self.size, dtype=float) - 0.5
        inside = np.all((idx >= -0.5) & (idx < upper), axis=-1)
        return inside


def _direction_matrix(direction: Sequence[float] | np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    if d.shape == (9,):
        d = d.reshape(3, 3)
    if d.shape != (3, 3):
        raise ValueError(f"direction must have 9 values (3x3), got shape {d.shape}")
    return d


def _check_geometry(origin: Any, spacing: Any, direction: Any) -> tuple[np.ndarray, ...]:
    o = np.asarray(origin, dtype=float)
    s = np.asarray(spacing, dtype=float)
    d = _direction_matrix(direction)
    if o.shape != (3,) or s.shape != (3,):
        raise ValueError(f"origin and spacing need 3 values, got {o.shape} and {s.shape}")
    if not (np.isfinite(o).all() and np.isfinite(s).all() and np.isfinite(d).all()):
        raise ValueError("origin, spacing and direction must be finite")
    if (s <= 0).any():
        raise ValueError(f"spacing must be positive, got {tuple(s)}")
    if abs(np.linalg.det(d)) < 1e-6:
        raise ValueError("direction matrix is singular")
    return o, s, d


def _as_points(points: ArrayLike) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if p.shape[-1:] != (3,) or p.ndim not in (1, 2):
        raise ValueError(f"Expected (3,) or (n, 3) coordinates, got shape {p.shape}")
    return p


def world_to_voxel(
    points: ArrayLike, origin: ArrayLike, spacing: ArrayLike, direction: ArrayLike
) -> np.ndarray:
    """World (x, y, z) mm -> continuous voxel index (x, y, z); (3,) or (n, 3).

    Returns a new array; inputs are not modified. Round to the nearest voxel with
    ``np.rint`` (``.astype(int)`` would truncate towards zero).
    """
    o, s, d = _check_geometry(origin, spacing, direction)
    p = _as_points(points)
    # Solve d @ (s * idx) = p - o for every point (row vectors).
    return np.linalg.solve(d, (p - o).T).T / s


def voxel_to_world(
    index: ArrayLike, origin: ArrayLike, spacing: ArrayLike, direction: ArrayLike
) -> np.ndarray:
    """Continuous voxel index (x, y, z) -> world (x, y, z) mm; (3,) or (n, 3)."""
    o, s, d = _check_geometry(origin, spacing, direction)
    idx = _as_points(index)
    return o + (d @ (idx * s).T).T


def to_array_index(index_xyz: ArrayLike) -> np.ndarray:
    """Nearest whole voxel, reordered (x, y, z) -> (z, y, x) for NumPy arrays."""
    idx = _as_points(index_xyz)
    return np.rint(idx[..., ::-1]).astype(int)


VOXEL_COLS = ("voxel_x", "voxel_y", "voxel_z")
INSIDE_COL = "inside_scan"


def add_voxel_coordinates(
    df: pd.DataFrame,
    geometries: Mapping[str, ImageGeometry],
    *,
    series_col: str,
    coord_cols: Sequence[str] = ("coordX", "coordY", "coordZ"),
) -> pd.DataFrame:
    """Copy of ``df`` with each row's world coordinates converted in its own scan.

    Adds ``voxel_x/y/z`` (continuous index) and ``inside_scan`` (nullable boolean: NA
    when the row's scan is not in ``geometries``). ``df`` is not modified.
    """
    missing = [c for c in (series_col, *coord_cols) if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing: {missing}")
    if len(coord_cols) != 3:
        raise ValueError("coord_cols must name the x, y and z columns")
    out = df.copy()
    voxels = np.full((len(df), 3), np.nan)
    inside = pd.array([pd.NA] * len(df), dtype="boolean")
    coords = df[list(coord_cols)].to_numpy(dtype=float)
    series = df[series_col].to_numpy()
    for uid in pd.unique(series):
        geometry = geometries.get(uid)
        if geometry is None:
            continue
        rows = np.flatnonzero(series == uid)
        voxels[rows] = geometry.world_to_voxel(coords[rows])
        if geometry.size is not None:
            inside[rows] = geometry.contains(voxels[rows])
    for i, col in enumerate(VOXEL_COLS):
        out[col] = voxels[:, i]
    out[INSIDE_COL] = inside
    return out
