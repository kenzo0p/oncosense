# =========================================================================================
# SYNTHETIC DEMO DATA. Every patient, feature, nodule and scan made here is made up.
# Models trained on it only show that the software runs end to end: their numbers say
# nothing about real patients and must never be reported as a clinical or scientific
# finding, nor described as trained on LUNA16, LUNA25 or NLST.
# =========================================================================================
"""Synthetic demo of the whole pipeline, for showing the app without real data.

    make demo        # this module, then Stages 1, 2 and 3 on its output (4 processes)
    make demo-api    # serve the demo runs (configs/serving_demo.yaml), with a notice
    make app         # the dashboard; every page says SYNTHETIC DEMO
    make demo-clean  # remove everything the demo made (data/demo/)

``python -m lungrisk.demo --config configs/demo.yaml`` writes under ``demo.dir``
(``data/demo/``, gitignored):

* ``clinical.csv``: one row per made-up patient (``DEMO0001``...): ``label`` and three
  features with generic names (:data:`FEATURES`). Their effects are arbitrary and stand
  for no clinical variable.
* ``splits.csv``: the demo's own shared train/test split (patient level, stratified on
  the label), never the real cohort's ``data/processed/splits.csv``.
* ``patches/``: 1-2 nodule patches per patient in the ``make patches`` format
  (``dataset: synthetic``), ``settings.yaml`` (from ``patches`` in the config) and
  ``splits.json`` (train / val / test patients; test = the shared test patients). A
  patient with label 1 has exactly one label-1 nodule. Each patch is cut with
  :func:`lungrisk.ct.dataset.extract_patch` from a small synthetic block at a random
  scan-like spacing, as the API cuts patches from an uploaded scan.
* ``scans/``: chest-like scans to upload in the app (``.mhd`` + ``.raw``),
  ``nodule_centres.csv`` (the world coordinates, mm, to type in) and ``README.txt``.
* ``demo_settings.yaml``, written last: running again with the same settings does nothing;
  with other settings it refuses (``make demo-clean`` first).

The demo's runs, models and predictions also go under ``demo.dir`` (``paths`` in
``configs/demo.yaml``), so ``make report`` and ``configs/serving.yaml`` never see them.
This module needs neither torch nor xgboost. Tests: ``tests/test_demo.py``.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from lungrisk.common.cohort_split import assign_split
from lungrisk.common.config import load_config
from lungrisk.common.coordinates import ImageGeometry
from lungrisk.common.log import get_logger
from lungrisk.common.splits import assert_no_patient_overlap
from lungrisk.common.tracking import start_run
from lungrisk.ct.dataset import (
    IDENTITY,
    PATCH_TABLE,
    PATCHES_SUBDIR,
    SETTINGS_FILE,
    SYNTHETIC,
    TASKS,
    build_splits,
    check_against_shared_split,
    extract_patch,
    patch_columns,
    patch_id,
    patch_settings,
    write_splits,
)

logger = get_logger(__name__)

NOTICE = (
    "SYNTHETIC DEMO: the models were trained on made-up patients and scans (make demo). "
    "Their numbers only show that the software runs; they mean nothing for any person."
)
PATIENT_COL, LABEL_COL = "patient_id", "label"
PATIENT_PREFIX = "DEMO"
FEATURES = {"numeric": ["demo_marker_a", "demo_marker_b"], "categorical": ["demo_group"]}
GROUPS = ("group_1", "group_2", "group_3")
# Arbitrary effects of the label on the made-up features (no medical meaning): marker a
# shifts by 1.2 SD, marker b by 0.5 SD; label-1 patients lean towards group_3.
MARKER_SHIFT = {"demo_marker_a": 1.2, "demo_marker_b": 0.5}
GROUP_P = {0: (0.40, 0.35, 0.25), 1: (0.25, 0.35, 0.40)}

# Arbitrary intensities (HU) for the synthetic images, chosen only to look CT-like (as the
# phantom in tests/conftest.py); no clinical meaning.
HU = {"air": -1000.0, "body": 40.0, "lung": -850.0, "vessel": -100.0}
NOISE_HU = 20.0  # SD of the added noise
VESSEL_RADIUS_MM = (0.8, 1.8)
# Synthetic nodules: label 1 is drawn larger and denser than label 0, with some overlap,
# so the demo model has something to learn. Arbitrary; not a description of real nodules.
NODULE_LOOK = {
    0: {"radius_mm": (2.0, 5.0), "hu": (-450.0, -50.0)},
    1: {"radius_mm": (4.0, 8.0), "hu": (-150.0, 80.0)},
}
# Voxel spacing (mm) of each synthetic block a training patch is cut from, drawn per patch
# so the model sees patches resampled from different scan spacings, as uploads are.
BLOCK_SPACING_MM = {"xy": (0.6, 0.9), "z": (1.0, 2.0)}
NODULE_OFFSET_MM = 1.5  # annotations are not exactly at a nodule's centre

# The phantom chest of the example scans, in world mm (centred on (0, 0, 0)).
BODY_SEMI_AXES_MM = (140.0, 105.0)  # x, y; the body is a cylinder along z
LUNG_CENTRES_MM = ((-65.0, -5.0, 0.0), (65.0, -5.0, 0.0))
LUNG_SEMI_AXES_MM = (50.0, 75.0, 105.0)
VESSELS_PER_LUNG = 150
# The example scans and their nodules (centre x, y, z mm; radius mm; HU; how it is drawn
# relative to the demo's classes). Centres lie inside a lung.
SCANS = {
    "demo_scan_1": [
        ((-70.0, -20.0, 30.0), 7.0, 20.0, "drawn like label 1: large, dense"),
        ((60.0, 25.0, -40.0), 3.0, -300.0, "drawn like label 0: small, faint"),
    ],
    "demo_scan_2": [
        ((-55.0, 30.0, -50.0), 4.5, -120.0, "drawn between the two classes"),
        ((75.0, 10.0, 20.0), 2.5, -350.0, "drawn like label 0: small, faint"),
    ],
}
SCAN_FILES = "nodule_centres.csv"
SETTINGS_NAME = "demo_settings.yaml"


# --- made-up patients ------------------------------------------------------------------


def demo_patients(n: int, positive_rate: float, *, seed: int) -> pd.DataFrame:
    """``n`` made-up patients (``patient_id``, ``label``) in random order, of whom
    ``round(n * positive_rate)`` have label 1."""
    if int(n) != n or n < 10:
        raise ValueError("demo.n_patients must be a whole number of at least 10")
    if not 0 < positive_rate < 1:
        raise ValueError("demo.positive_rate must be between 0 and 1")
    n = int(n)
    n_pos = round(n * positive_rate)
    if min(n_pos, n - n_pos) < 2:
        raise ValueError("demo.positive_rate leaves fewer than 2 patients in a class")
    labels = np.zeros(n, dtype=int)
    labels[:n_pos] = 1
    np.random.default_rng(seed).shuffle(labels)
    ids = [f"{PATIENT_PREFIX}{i:04d}" for i in range(1, n + 1)]
    return pd.DataFrame({PATIENT_COL: ids, LABEL_COL: labels})


def _check_patients(patients: pd.DataFrame) -> np.ndarray:
    missing = {PATIENT_COL, LABEL_COL} - set(patients.columns)
    if missing:
        raise ValueError(f"The patient table needs the columns {sorted(missing)}")
    if patients.empty:
        raise ValueError("The patient table is empty")
    if patients[PATIENT_COL].duplicated().any():
        raise ValueError("The patient table must list each patient once")
    labels = patients[LABEL_COL]
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Patient labels must be 0 or 1")
    return labels.to_numpy(dtype=int)


def demo_clinical(patients: pd.DataFrame, *, seed: int, missing_rate: float = 0.05) -> pd.DataFrame:
    """One row per patient: ``patient_id``, ``label`` and the made-up :data:`FEATURES`
    (effects in :data:`MARKER_SHIFT`, :data:`GROUP_P`); in each feature a random share
    ``missing_rate`` is missing. ``patients`` is not modified."""
    y = _check_patients(patients)
    if not 0 <= missing_rate < 1:
        raise ValueError("demo.missing_rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    n = len(y)
    out = patients[[PATIENT_COL, LABEL_COL]].reset_index(drop=True).copy()
    for name, shift in MARKER_SHIFT.items():
        out[name] = np.round(rng.normal(shift * y, 1.0), 2)
    draws = {k: rng.choice(GROUPS, size=n, p=p) for k, p in GROUP_P.items()}
    out["demo_group"] = np.where(y == 1, draws[1], draws[0]).astype(object)
    for name in [*FEATURES["numeric"], *FEATURES["categorical"]]:
        out.loc[rng.random(n) < missing_rate, name] = np.nan
    return out


def demo_nodules(
    patients: pd.DataFrame, *, per_patient: Sequence[int] = (1, 2), seed: int
) -> pd.DataFrame:
    """The made-up nodules: ``patient_id``, ``series_uid`` (one made-up scan per patient),
    ``x_mm``, ``y_mm``, ``z_mm``, ``label``, ``radius_mm``, ``hu``. Each patient has
    ``per_patient`` [low, high] nodules; a label-1 patient's first one has label 1, every
    other one label 0. Size and density come from :data:`NODULE_LOOK`."""
    y = _check_patients(patients)
    lo, hi = (int(v) for v in per_patient)
    if not 1 <= lo <= hi:
        raise ValueError("demo.nodules_per_patient must be [low, high] with 1 <= low <= high")
    rng = np.random.default_rng(seed)
    rows = []
    for i, (pid, label) in enumerate(zip(patients[PATIENT_COL], y, strict=True)):
        series = f"demo.series.{i + 1:04d}"  # made up
        for j in range(int(rng.integers(lo, hi + 1))):
            nodule_label = int(label == 1 and j == 0)
            look = NODULE_LOOK[nodule_label]
            x, y_mm, z = rng.uniform((-110, -70, -90), (110, 70, 90))
            rows.append(
                {
                    PATIENT_COL: pid,
                    "series_uid": series,
                    "x_mm": round(float(x), 1),
                    "y_mm": round(float(y_mm), 1),
                    "z_mm": round(float(z), 1),
                    LABEL_COL: nodule_label,
                    "radius_mm": round(float(rng.uniform(*look["radius_mm"])), 2),
                    "hu": round(float(rng.uniform(*look["hu"])), 1),
                }
            )
    return pd.DataFrame(rows)


# --- synthetic images ------------------------------------------------------------------


def _axis_world(geometry: ImageGeometry, axis: int) -> np.ndarray:
    """World coordinate (mm) of each voxel centre along ``axis`` (0 = x) of an
    axis-aligned geometry, through lungrisk.common.coordinates."""
    index = np.zeros((geometry.size[axis], 3))
    index[:, axis] = np.arange(geometry.size[axis])
    return geometry.voxel_to_world(index)[:, axis]


def _check_axis_aligned(geometry: ImageGeometry) -> None:
    if geometry.size is None:
        raise ValueError("The geometry needs a size")
    if not np.allclose(geometry.direction, IDENTITY):
        raise ValueError("Synthetic images are drawn on axis-aligned grids only")


def add_spheres(
    volume_hu: np.ndarray,
    geometry: ImageGeometry,
    spheres: Iterable[tuple[Sequence[float], float, float]],
) -> np.ndarray:
    """``volume_hu`` ((z, y, x), the voxels of ``geometry``) with each sphere
    ``(centre_xyz_mm, radius_mm, hu)`` drawn in; its edge is blended over about one voxel
    (partial volume). Returns a new float32 array; ``volume_hu`` is not modified."""
    _check_axis_aligned(geometry)
    out = np.array(volume_hu, dtype=np.float32, copy=True)
    if out.shape != tuple(reversed(geometry.size)):
        raise ValueError(f"Volume shape {out.shape} does not match the geometry {geometry.size}")
    axes = [_axis_world(geometry, a) for a in range(3)]  # x, y, z
    voxel_mm = float(np.mean(geometry.spacing))
    for centre, radius, hu in spheres:
        centre = np.asarray(centre, dtype=float)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            raise ValueError(f"A sphere centre must be 3 finite numbers, got {centre}")
        if not radius > 0 or not np.isfinite(hu):
            raise ValueError("A sphere needs a positive radius and a finite HU value")
        reach = radius + voxel_mm
        near = [np.flatnonzero(np.abs(w - c) <= reach) for w, c in zip(axes, centre, strict=True)]
        if any(len(n) == 0 for n in near):
            continue  # entirely outside the volume
        (x0, x1), (y0, y1), (z0, z1) = ((n[0], n[-1] + 1) for n in near)
        dx = axes[0][x0:x1] - centre[0]
        dy = axes[1][y0:y1] - centre[1]
        dz = axes[2][z0:z1] - centre[2]
        dist = np.sqrt(dz[:, None, None] ** 2 + dy[None, :, None] ** 2 + dx[None, None, :] ** 2)
        frac = np.clip((radius - dist) / voxel_mm + 0.5, 0.0, 1.0).astype(np.float32)
        block = out[z0:z1, y0:y1, x0:x1]
        out[z0:z1, y0:y1, x0:x1] = block * (1 - frac) + np.float32(hu) * frac
    return out


def _ct_image(volume_hu: np.ndarray, geometry: ImageGeometry) -> sitk.Image:
    image = sitk.GetImageFromArray(np.clip(np.rint(volume_hu), -32768, 32767).astype(np.int16))
    image.SetOrigin(geometry.origin)
    image.SetSpacing(geometry.spacing)
    image.SetDirection(geometry.direction)
    return image


def _centred_geometry(size_xyz: Sequence[int], spacing: Sequence[float]) -> ImageGeometry:
    size = tuple(int(v) for v in size_xyz)
    spacing = tuple(float(v) for v in spacing)
    origin = tuple(-(n - 1) / 2 * s for n, s in zip(size, spacing, strict=True))
    return ImageGeometry(origin=origin, spacing=spacing, direction=IDENTITY, size=size)


def _vessels(
    rng: np.random.Generator,
    n: int,
    low: Sequence[float],
    high: Sequence[float],
    *,
    avoid: Sequence[float] | None = None,
    clearance: float = 0.0,
) -> list[tuple[np.ndarray, float, float]]:
    """``n`` vessel-like spots uniform in the box [low, high], at least ``clearance`` mm
    from ``avoid``."""
    out = []
    while len(out) < n:
        centre = rng.uniform(low, high)
        if avoid is not None and np.linalg.norm(centre - np.asarray(avoid)) < clearance:
            continue
        out.append((centre, float(rng.uniform(*VESSEL_RADIUS_MM)), HU["vessel"]))
    return out


def nodule_patch(
    radius_mm: float, hu: float, settings: Mapping[str, Any], *, rng: np.random.Generator
) -> np.ndarray:
    """A training patch, as ``make patches`` cuts it with ``settings`` (``size``,
    ``spacing_mm``, ``hu_window``, ``dtype``): a synthetic lung block at a random spacing
    (:data:`BLOCK_SPACING_MM`) with the nodule near its centre and a few vessel-like spots,
    cut around (0, 0, 0) with :func:`lungrisk.ct.dataset.extract_patch`."""
    size, step = int(settings["size"]), float(settings["spacing_mm"])
    extent = size * step + 8.0  # mm, so the patch never reaches the block's edge
    spacing = (
        *rng.uniform(*BLOCK_SPACING_MM["xy"], size=1).repeat(2),
        rng.uniform(*BLOCK_SPACING_MM["z"]),
    )
    geometry = _centred_geometry([math.ceil(extent / s) for s in spacing], spacing)
    offset = rng.uniform(-NODULE_OFFSET_MM, NODULE_OFFSET_MM, size=3)
    half = extent / 2 - 3.0
    spheres = [
        (offset, float(radius_mm), float(hu)),
        *_vessels(
            rng,
            int(rng.integers(2, 6)),
            (-half,) * 3,
            (half,) * 3,
            avoid=offset,
            clearance=float(radius_mm) + 4.0,
        ),
    ]
    volume = np.full(tuple(reversed(geometry.size)), HU["lung"], dtype=np.float32)
    volume = add_spheres(volume, geometry, spheres)
    volume += rng.normal(0.0, NOISE_HU, volume.shape).astype(np.float32)
    patch = extract_patch(
        _ct_image(volume, geometry),
        (0.0, 0.0, 0.0),
        size=size,
        spacing=step,
        hu_window=settings["hu_window"],
    )
    return patch.astype(settings.get("dtype", "float16"))


def in_lung(centre_xyz: Sequence[float], margin_mm: float = 0.0) -> bool:
    """Whether a world point lies in one of the phantom's lungs, ``margin_mm`` inside."""
    point = np.asarray(centre_xyz, dtype=float)
    semi = np.asarray(LUNG_SEMI_AXES_MM) - margin_mm
    return any(float(np.sum(((point - np.asarray(c)) / semi) ** 2)) <= 1.0 for c in LUNG_CENTRES_MM)


def demo_scan(
    nodules: Sequence[tuple[Sequence[float], float, float]],
    *,
    size_xyz: Sequence[int] = (256, 208, 120),
    spacing_mm: Sequence[float] = (1.2, 1.2, 2.0),
    seed: int = 0,
) -> sitk.Image:
    """A chest-like synthetic CT (int16 HU, axis-aligned, centred on world (0, 0, 0)): air,
    a body cylinder, two lungs with vessel-like spots, and each nodule
    ``(centre_xyz_mm, radius_mm, hu)``, whose centre must lie in a lung (:func:`in_lung`).
    """
    geometry = _centred_geometry(size_xyz, spacing_mm)
    extent = np.asarray(geometry.size) * np.asarray(geometry.spacing) / 2
    needed = np.asarray([BODY_SEMI_AXES_MM[0], BODY_SEMI_AXES_MM[1], LUNG_SEMI_AXES_MM[2]])
    if (extent < needed).any():
        raise ValueError(
            f"The scan ({2 * extent} mm) must hold the phantom chest ({2 * needed} mm)"
        )
    for centre, radius, _hu in nodules:
        if not in_lung(centre, margin_mm=float(radius)):
            raise ValueError(f"Nodule centre {tuple(centre)} is not inside a lung")
    rng = np.random.default_rng(seed)
    x, y, z = (_axis_world(geometry, a) for a in range(3))
    zz, yy, xx = z[:, None, None], y[None, :, None], x[None, None, :]
    volume = np.full(tuple(reversed(geometry.size)), HU["air"], dtype=np.float32)
    bx, by = BODY_SEMI_AXES_MM
    body = (xx / bx) ** 2 + (yy / by) ** 2 <= 1.0
    volume[np.broadcast_to(body, volume.shape)] = HU["body"]
    spots = []
    sx, sy, sz = LUNG_SEMI_AXES_MM
    for cx, cy, cz in LUNG_CENTRES_MM:
        lung = ((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2 + ((zz - cz) / sz) ** 2 <= 1.0
        volume[lung] = HU["lung"]
        placed = 0
        while placed < VESSELS_PER_LUNG:
            (spot,) = _vessels(rng, 1, (cx - sx, cy - sy, cz - sz), (cx + sx, cy + sy, cz + sz))
            near_nodule = any(
                np.linalg.norm(spot[0] - np.asarray(c)) < r + 4.0 for c, r, _ in nodules
            )
            if in_lung(spot[0], margin_mm=3.0) and not near_nodule:
                spots.append(spot)
                placed += 1
    volume = add_spheres(volume, geometry, [*spots, *nodules])
    volume += rng.normal(0.0, NOISE_HU, volume.shape).astype(np.float32)
    return _ct_image(volume, geometry)


# --- the demo data ---------------------------------------------------------------------


@dataclass(frozen=True)
class DemoData:
    dir: Path
    n_patients: int
    n_positive: int
    n_patches: int
    scans: list[Path]
    built: bool  # False: it already existed with the same settings


def _settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that change the demo data (saved in demo_settings.yaml)."""
    d = cfg["demo"]
    data = cfg["data"]
    if (data["patient_col"], data["label_col"]) != (PATIENT_COL, LABEL_COL):
        raise ValueError(f"The demo uses data.patient_col {PATIENT_COL!r}, label_col {LABEL_COL!r}")
    scan = d.get("scan") or {}
    return {
        "seed": int(cfg["seed"]),
        "n_patients": int(d["n_patients"]),
        "positive_rate": float(d["positive_rate"]),
        "missing_rate": float(d.get("missing_rate", 0.05)),
        "nodules_per_patient": [int(v) for v in d.get("nodules_per_patient", (1, 2))],
        "test_size": float(cfg["split"]["test_size"]),
        "val_size": float(cfg["split"]["val_size"]),
        "patches": patch_settings(cfg["patches"]),
        "scan": {
            "size_xyz": [int(v) for v in scan.get("size_xyz", (256, 208, 120))],
            "spacing_mm": [float(v) for v in scan.get("spacing_mm", (1.2, 1.2, 2.0))],
        },
    }


def _outputs(cfg: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(cfg["demo"]["dir"])
    paths = {
        "clinical": Path(cfg["data"]["clinical_path"]),
        "split": Path(cfg["split"]["file"]),
        "patches": Path(cfg["data"]["patches_dir"]),
        "splits_json": Path(cfg["data"]["splits_json"]),
        "scans": root / "scans",
        "settings": root / SETTINGS_NAME,
    }
    for name, path in paths.items():
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"The demo's {name} output {path} must be inside demo.dir {root}")
    return paths


def _readme(rows: pd.DataFrame) -> str:
    lines = [
        "SYNTHETIC DEMO SCANS: made up by lungrisk.demo; no real person, no real nodule.",
        "",
        "In the app (make demo-api, then make app): CT scan tab, upload BOTH files of a",
        "scan (the .mhd header and its .raw data), add one row per nodule with the",
        "coordinates below (world mm), then press 'Score nodules'.",
        "",
    ]
    for scan, part in rows.groupby("scan", sort=True):
        lines.append(f"{scan}.mhd + {scan}.raw")
        for r in part.itertuples():
            lines.append(
                f"  nodule {r.nodule}: x_mm {r.x_mm}, y_mm {r.y_mm}, z_mm {r.z_mm}  ({r.look})"
            )
        lines.append("")
    lines.append(NOTICE)
    return "\n".join(lines) + "\n"


def write_scans(folder: Path, settings: Mapping[str, Any], *, seed: int) -> list[Path]:
    """The example scans of :data:`SCANS` (``.mhd`` + ``.raw``), ``nodule_centres.csv`` and
    ``README.txt`` in ``folder``; returns the ``.mhd`` paths."""
    folder.mkdir(parents=True, exist_ok=True)
    paths, rows = [], []
    for k, (name, nodules) in enumerate(SCANS.items()):
        image = demo_scan(
            [(c, r, hu) for c, r, hu, _ in nodules],
            size_xyz=settings["size_xyz"],
            spacing_mm=settings["spacing_mm"],
            seed=seed + k,
        )
        path = folder / f"{name}.mhd"
        sitk.WriteImage(image, str(path))  # writes <name>.raw next to it
        paths.append(path)
        for i, (centre, _r, _hu, look) in enumerate(nodules, start=1):
            x, y, z = centre
            rows.append({"scan": name, "nodule": i, "x_mm": x, "y_mm": y, "z_mm": z, "look": look})
    table = pd.DataFrame(rows)
    table.to_csv(folder / SCAN_FILES, index=False)
    (folder / "README.txt").write_text(_readme(table), encoding="utf-8")
    return paths


def build_demo(cfg: Mapping[str, Any]) -> DemoData:
    """Write the demo data of ``cfg`` (see the module docstring)."""
    settings = _settings(cfg)
    out = _outputs(cfg)
    root = Path(cfg["demo"]["dir"])
    if out["settings"].is_file():
        saved = yaml.safe_load(out["settings"].read_text(encoding="utf-8"))
        if saved != settings:
            raise ValueError(
                f"The demo in {root} was built with other settings; `make demo-clean` removes "
                "it (data and runs) before building it again"
            )
        logger.info("The demo data in %s is already built with these settings", root)
        patches = pd.read_csv(out["patches"] / PATCH_TABLE)
        clinical = pd.read_csv(out["clinical"])
        return DemoData(
            root,
            len(clinical),
            int(clinical[LABEL_COL].sum()),
            len(patches),
            sorted(out["scans"].glob("*.mhd")),
            built=False,
        )
    leftovers = [p for k, p in out.items() if k != "settings" and p.exists()]
    if leftovers:
        raise FileExistsError(
            f"{leftovers[0]} exists but the demo was not finished; `make demo-clean` first"
        )

    seed = settings["seed"]
    patients = demo_patients(settings["n_patients"], settings["positive_rate"], seed=seed)
    clinical = demo_clinical(patients, seed=seed + 1, missing_rate=settings["missing_rate"])
    nodules = demo_nodules(patients, per_patient=settings["nodules_per_patient"], seed=seed + 2)
    pset = settings["patches"]

    with start_run(dict(cfg)) as run:
        out["clinical"].parent.mkdir(parents=True, exist_ok=True)
        clinical.to_csv(out["clinical"], index=False)

        shared = assign_split(
            patients,
            patient_col=PATIENT_COL,
            label_col=LABEL_COL,
            test_size=settings["test_size"],
            seed=seed,
        )
        out["split"].parent.mkdir(parents=True, exist_ok=True)
        shared.to_csv(out["split"], index=False)

        folder = out["patches"] / PATCHES_SUBDIR
        folder.mkdir(parents=True, exist_ok=True)
        records = []
        for k, r in enumerate(nodules.itertuples(index=False)):
            centre = (r.x_mm, r.y_mm, r.z_mm)
            pid = patch_id(SYNTHETIC, r.series_uid, centre)
            patch = nodule_patch(r.radius_mm, r.hu, pset, rng=np.random.default_rng([seed, k]))
            np.save(folder / f"{pid}.npy", patch)
            records.append(
                (pid, SYNTHETIC, TASKS[SYNTHETIC], r.patient_id, r.series_uid, *centre, r.label)
            )
        table = pd.DataFrame(records, columns=patch_columns(PATIENT_COL))
        table.to_csv(out["patches"] / PATCH_TABLE, index=False)
        (out["patches"] / SETTINGS_FILE).write_text(
            yaml.safe_dump(pset, sort_keys=True), encoding="utf-8"
        )

        splits = build_splits(
            patients.assign(dataset=SYNTHETIC),
            shared,
            patient_col=PATIENT_COL,
            label_col=LABEL_COL,
            val_size=settings["val_size"],
            seed=seed,
        )
        check_against_shared_split(splits, shared, patient_col=PATIENT_COL)
        assert_no_patient_overlap(
            *(pd.DataFrame({PATIENT_COL: ids}) for ids in splits.values()),
            patient_col=PATIENT_COL,
        )
        write_splits(out["splits_json"], splits, dataset=SYNTHETIC)

        scans = write_scans(out["scans"], settings["scan"], seed=seed + 3)

        counts = {
            name: {
                "patients": len(ids),
                "positive_patients": int(patients.set_index(PATIENT_COL).loc[ids, LABEL_COL].sum()),
            }
            for name, ids in splits.items()
        }
        run.save_metrics(
            {
                "synthetic": True,
                "patients": len(patients),
                "positive_patients": int(patients[LABEL_COL].sum()),
                "patches": len(table),
                "positive_patches": int(table[LABEL_COL].sum()),
                "splits": counts,
            }
        )
    out["settings"].write_text(yaml.safe_dump(settings, sort_keys=True), encoding="utf-8")
    return DemoData(
        root,
        len(patients),
        int(patients[LABEL_COL].sum()),
        len(table),
        scans,
        built=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/demo.yaml")
    args = parser.parse_args(argv)
    result = build_demo(load_config(args.config))
    print(NOTICE)
    state = "Built" if result.built else "Already built"
    print(
        f"{state}: {result.n_patients} made-up patients ({result.n_positive} with label 1), "
        f"{result.n_patches} nodule patches, in {result.dir}"
    )
    for path in result.scans:
        print(f"Example scan: {path} (+ {path.with_suffix('.raw').name})")
    print(f"Nodule coordinates to type in the app: {result.dir / 'scans' / 'README.txt'}")


if __name__ == "__main__":
    main()
