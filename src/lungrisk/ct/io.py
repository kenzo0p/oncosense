"""Read CT volumes with SimpleITK.

Supports a single file (``.mhd``/``.raw``, ``.mha``, ``.nii.gz``, ``.nrrd``, ...) or a
folder of DICOM files. Images stay as ``SimpleITK.Image`` so spacing/origin/direction
are kept; convert with :func:`to_array` only when you need raw voxels.

Datasets (tables: ``lungrisk.common.datasets``):

* LUNA16: ``subset0`` ... ``subset9`` folders of ``<seriesuid>.mhd`` (+ ``.raw``);
  ``scan_index(root, suffixes=(".mhd",))`` maps each seriesuid to its file.
* LUNA25: one file per scan, looked up by ``SeriesInstanceUID`` with :func:`scan_index`
  (the file format is not documented; ``.mha`` and the other formats here are accepted).
* NLST from TCIA: ``<patient>/<study>/<series>/*.dcm``; :func:`read_dicom_series` reads one
  series and :func:`dicom_series_info` its slice thickness and spacing from the headers.

Header-only reads (:func:`read_geometry`) give origin, spacing, direction and size
without loading voxels. Tests in ``tests/test_ct_io.py``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from lungrisk.common.coordinates import ImageGeometry

SCAN_SUFFIXES = (".mha", ".mhd", ".nii.gz", ".nii", ".nrrd")
TAG_SLICE_THICKNESS = "0018|0050"
TAG_PIXEL_SPACING = "0028|0030"
TAG_IMAGE_POSITION = "0020|0032"
TAG_IMAGE_ORIENTATION = "0020|0037"


def read_ct(path: str | Path) -> sitk.Image:
    """Read a CT volume from a file or a folder holding exactly one DICOM series."""
    path = Path(path)
    if path.is_dir():
        return read_dicom_series(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return sitk.ReadImage(str(path))


def to_array(image: sitk.Image) -> np.ndarray:
    """Voxel array in SimpleITK's (z, y, x) order. A copy, safe to modify."""
    return sitk.GetArrayFromImage(image)


# --- scan files of a dataset ---------------------------------------------------------


def scan_stem(path: str | Path) -> str:
    """File name without its scan suffix (``a.nii.gz`` -> ``a``, ``1.2.3.mhd`` -> ``1.2.3``)."""
    name = Path(path).name
    for suffix in SCAN_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def scan_index(root: str | Path, *, suffixes: Iterable[str] = SCAN_SUFFIXES) -> dict[str, Path]:
    """Map each scan's ID (its file name without suffix) to its file, searching ``root``
    and all sub-folders. Raises if two files share an ID (e.g. the same LUNA16 series in
    two subsets), so a scan is never silently picked from the wrong place."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Scan folder {root} not found")
    wanted = tuple(s.lower() for s in suffixes)
    index: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not path.name.lower().endswith(wanted):
            continue
        key = scan_stem(path)
        if key in index:
            raise ValueError(f"Scan {key!r} found twice: {index[key]} and {path}")
        index[key] = path
    return index


def load_scan(index: dict[str, Path], scan_id: str) -> sitk.Image:
    """Read the scan ``scan_id`` (a LUNA16 seriesuid / LUNA25 SeriesInstanceUID)."""
    path = index.get(scan_id)
    if path is None:
        raise KeyError(f"No scan file for {scan_id!r} ({len(index)} scans indexed)")
    return read_ct(path)


def read_geometry(path: str | Path) -> ImageGeometry:
    """Origin, spacing, direction and size from a scan file's header (voxels not read)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return ImageGeometry.from_image(reader)


def read_geometries(
    index: dict[str, Path], *, limit: int | None = None
) -> tuple[dict[str, ImageGeometry], dict[str, str]]:
    """Header geometry of every indexed scan (the first ``limit`` IDs, sorted, if given).

    Returns ``(geometries, failures)``; ``failures`` maps an ID to its error message.
    """
    geometries, failures = {}, {}
    for scan_id in sorted(index)[:limit]:
        try:
            geometries[scan_id] = read_geometry(index[scan_id])
        except Exception as exc:  # unreadable header: recorded, not fatal
            failures[scan_id] = f"{type(exc).__name__}: {exc}"
    return geometries, failures


# --- DICOM series (NLST from TCIA) ---------------------------------------------------


def dicom_series(folder: str | Path) -> dict[str, list[str]]:
    """Series in ``folder`` (not its sub-folders): ``{SeriesInstanceUID: sorted files}``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"DICOM folder {folder} not found")
    reader = sitk.ImageSeriesReader()
    return {
        uid: list(reader.GetGDCMSeriesFileNames(str(folder), uid))
        for uid in reader.GetGDCMSeriesIDs(str(folder))
    }


def _pick_series(folder: Path, series_uid: str | None) -> tuple[str, list[str]]:
    series = dicom_series(folder)
    if not series:
        raise FileNotFoundError(f"No DICOM series found in {folder}")
    if series_uid is None:
        if len(series) > 1:
            raise ValueError(
                f"{folder} holds {len(series)} DICOM series; pass series_uid (one of "
                f"{sorted(series)}) or a folder with exactly one"
            )
        series_uid = next(iter(series))
    if series_uid not in series:
        raise KeyError(f"Series {series_uid!r} not in {folder}")
    return series_uid, series[series_uid]


def read_dicom_series(folder: str | Path, series_uid: str | None = None) -> sitk.Image:
    """Read one DICOM series into a 3D image (slices ordered by position, as GDCM sorts)."""
    _, files = _pick_series(Path(folder), series_uid)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    return reader.Execute()


def _header(path: str) -> sitk.ImageFileReader:
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.LoadPrivateTagsOff()
    reader.ReadImageInformation()
    return reader


def _floats(reader: sitk.ImageFileReader, tag: str) -> list[float] | None:
    if not reader.HasMetaDataKey(tag):
        return None
    try:
        return [float(v) for v in reader.GetMetaData(tag).strip().split("\\") if v.strip()]
    except ValueError:
        return None


def dicom_series_info(folder: str | Path, series_uid: str | None = None) -> dict[str, Any]:
    """Technical facts of one series from its file headers (no voxels, no patient tags).

    ``slice_thickness_mm`` is the DICOM SliceThickness tag (0018,0050);
    ``slice_spacing_mm`` is the median distance between consecutive slice positions
    along the slice normal (they differ for overlapping reconstructions).
    """
    uid, files = _pick_series(Path(folder), series_uid)
    headers = [_header(f) for f in files]
    first = headers[0]
    thickness = _floats(first, TAG_SLICE_THICKNESS)
    pixel = _floats(first, TAG_PIXEL_SPACING)
    spacing = None
    orientation = _floats(first, TAG_IMAGE_ORIENTATION)
    positions = [_floats(h, TAG_IMAGE_POSITION) for h in headers]
    if orientation and len(orientation) == 6 and all(p and len(p) == 3 for p in positions):
        normal = np.cross(orientation[:3], orientation[3:])
        along = np.sort(np.asarray(positions, dtype=float) @ normal)
        if len(along) > 1:
            spacing = float(np.median(np.diff(along)))
    return {
        "series_uid": uid,
        "n_slices": len(files),
        "slice_thickness_mm": thickness[0] if thickness else None,
        "slice_spacing_mm": spacing,
        "pixel_spacing_mm": pixel[:2] if pixel else None,
    }


def find_dicom_folders(root: str | Path, *, limit: int | None = None) -> Iterator[Path]:
    """Folders under ``root`` holding ``.dcm`` files (TCIA layout: one series each)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"DICOM root {root} not found")
    found = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if any(f.lower().endswith(".dcm") for f in filenames):
            yield Path(dirpath)
            found += 1
            if limit is not None and found >= limit:
                return
