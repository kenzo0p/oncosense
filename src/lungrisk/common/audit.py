"""Aggregate summaries and figures for the data audit (``notebooks/01_data_audit.ipynb``).

Everything here returns or plots aggregates (counts, distributions); nothing lists
patients. Plots use matplotlib's object-oriented API (no pyplot), so they work headless.
Tests in ``tests/test_audit.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from lungrisk.common.coordinates import ImageGeometry

GEOMETRY_COLS = ("spacing_x", "spacing_y", "spacing_z", "size_x", "size_y", "size_z")


def geometry_frame(geometries: Mapping[str, ImageGeometry]) -> pd.DataFrame:
    """One row per scan: spacing (mm) and size (voxels) along x, y, z, z extent (mm),
    and whether the direction is the identity (axis-aligned, no flips)."""
    rows = []
    for scan_id, g in geometries.items():
        size = g.size or (np.nan, np.nan, np.nan)
        rows.append(
            {
                "scan": scan_id,
                "spacing_x": g.spacing[0],
                "spacing_y": g.spacing[1],
                "spacing_z": g.spacing[2],
                "size_x": size[0],
                "size_y": size[1],
                "size_z": size[2],
                "extent_z_mm": g.spacing[2] * size[2],
                "identity_direction": bool(np.allclose(g.direction, np.eye(3).ravel())),
            }
        )
    columns = ["scan", *GEOMETRY_COLS, "extent_z_mm", "identity_direction"]
    return pd.DataFrame(rows, columns=columns)


def describe(values: ArrayLike) -> dict[str, float | int]:
    """n, missing, mean, std, min, quartiles and max of numeric values (JSON-ready)."""
    s = pd.Series(np.asarray(values, dtype=float))
    present = s.dropna()
    out: dict[str, float | int] = {"n": len(present), "n_missing": int(s.isna().sum())}
    if len(present):
        stats = present.describe(percentiles=[0.25, 0.5, 0.75])
        for key in ("mean", "std", "min", "25%", "50%", "75%", "max"):
            value = stats[key]
            out[key] = None if pd.isna(value) else float(value)
    return out


def class_balance(values: pd.Series, *, name: str = "class") -> pd.DataFrame:
    """Count and fraction per value; missing values are counted as ``"missing"``."""
    filled = values.astype(object).where(values.notna(), "missing")
    counts = filled.value_counts(sort=False).sort_index(key=lambda idx: idx.map(str))
    out = pd.DataFrame({name: counts.index, "count": counts.to_numpy(dtype=int)})
    out["fraction"] = out["count"] / max(len(values), 1)
    return out


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage per column (all columns, largest first)."""
    n = len(df)
    out = pd.DataFrame(
        {
            "column": df.columns,
            "n_missing": [int(df[c].isna().sum()) for c in df.columns],
        }
    )
    out["pct_missing"] = 100 * out["n_missing"] / n if n else 0.0
    return out.sort_values(["n_missing", "column"], ascending=[False, True]).reset_index(drop=True)


def _save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path


def plot_histogram(
    values: ArrayLike,
    path: str | Path,
    *,
    title: str,
    xlabel: str,
    bins: int | ArrayLike = 30,
) -> Path:
    """Histogram of the non-missing values, saved as PNG. Raises if there are none."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError(f"No values to plot for {title!r}")
    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot()
    ax.hist(v, bins=bins, color="#4C72B0", edgecolor="white")
    ax.set_title(f"{title} (n = {v.size})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    return _save(fig, path)


def plot_histograms(
    columns: Mapping[str, ArrayLike], path: str | Path, *, title: str, xlabel: str, bins: int = 30
) -> Path:
    """Side-by-side histograms (e.g. spacing along x, y and z), saved as one PNG."""
    data = {k: np.asarray(v, dtype=float) for k, v in columns.items()}
    data = {k: v[np.isfinite(v)] for k, v in data.items()}
    if not data or all(v.size == 0 for v in data.values()):
        raise ValueError(f"No values to plot for {title!r}")
    fig = Figure(figsize=(4 * len(data), 3.5))
    for i, (label, v) in enumerate(data.items(), start=1):
        ax = fig.add_subplot(1, len(data), i)
        if v.size:
            ax.hist(v, bins=bins, color="#4C72B0", edgecolor="white")
        ax.set_title(f"{label} (n = {v.size})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
    fig.suptitle(title)
    return _save(fig, path)


def plot_counts(
    counts: Mapping[Any, int] | pd.Series, path: str | Path, *, title: str, xlabel: str
) -> Path:
    """Bar chart of counts per category, each bar labelled with its count."""
    s = pd.Series(counts)
    if s.empty:
        raise ValueError(f"No counts to plot for {title!r}")
    fig = Figure(figsize=(max(4, 0.6 * len(s) + 2), 4))
    ax = fig.add_subplot()
    bars = ax.bar([str(k) for k in s.index], s.to_numpy(), color="#4C72B0")
    ax.bar_label(bars)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    return _save(fig, path)
