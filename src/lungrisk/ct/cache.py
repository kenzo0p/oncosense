"""On-disk cache of preprocessed CT scans: ``.npy`` arrays plus a JSON sidecar per scan.

Layout, under an output folder (``data.processed_dir`` or the CLI's ``--output``)::

    scans/<key>.npy         the cropped volume: (z, y, x), HU window scaled to [0, 1],
                            on the resampled grid (``preprocess.cache_dtype``)
    scans/<key>_mask.npy    the lung mask on the same grid, uint8 (1 = lung)
    scans/<key>_input.npy   the network input: float32, ``preprocess.output_shape``
    scans/<key>.json        the sidecar (below); written last, so a scan only counts as
                            cached when all of its files are complete
    preprocess.yaml         the settings of the last run; failures.csv; index.csv

``<key>`` is a hash of the scan's absolute path (:func:`cache_key`), so file names hold
no patient identifier. A scan is skipped when its sidecar exists, its files are there
and it was made with the same volume settings (``settings_sha256``).

Sidecar: geometry of the original scan, of the resampled grid and of the cached volume
(``origin``, ``spacing``, ``direction``, ``size``, all in (x, y, z) order, as ITK),
the crop offset in resampled voxels, the HU window, which segmentation made the mask,
how the network input was padded and resized, and what de-identification removed.

:class:`CachedScan` maps points with it. World (mm) <-> voxel conversions go through
:class:`lungrisk.common.coordinates.ImageGeometry`; e.g. a LUNA16 nodule centre
(``coordX/Y/Z``, world mm) -> ``scan.world_to_index(...)`` -> a continuous (x, y, z) index
into the cached volume (round with :func:`lungrisk.common.coordinates.to_array_index`
before indexing the (z, y, x) array). Tests in ``tests/test_ct_cache.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from numpy.typing import ArrayLike

from lungrisk.common.coordinates import ImageGeometry
from lungrisk.ct.deid import check_no_identifiers

if TYPE_CHECKING:
    from lungrisk.ct.preprocess import PreprocessedScan

SIDECAR_FORMAT = "lungrisk-ct-scan"
SIDECAR_VERSION = 1
SCANS_DIR = "scans"
SETTINGS_FILE = "preprocess.yaml"
FAILURES_FILE = "failures.csv"
INDEX_FILE = "index.csv"
CACHE_DTYPES = ("float16", "float32")

# Settings that do not change the cached arrays (safe to differ from the cache).
NON_VOLUME_SETTINGS = frozenset({"force_cpu"})


def volume_settings(pcfg: Mapping[str, Any]) -> dict[str, Any]:
    """The ``preprocess`` settings that determine the cached arrays (YAML-normalised)."""
    roundtrip = yaml.safe_load(yaml.safe_dump(dict(pcfg))) or {}  # tuples -> lists, etc.
    return {k: v for k, v in roundtrip.items() if k not in NON_VOLUME_SETTINGS}


def settings_digest(pcfg: Mapping[str, Any]) -> str:
    text = json.dumps(volume_settings(pcfg), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(path: str | Path) -> str:
    """Stable file-name key of a scan: first 16 hex digits of SHA-256 of its absolute
    path. Moving the data changes the keys (the scans are then processed again)."""
    resolved = str(Path(path).expanduser().resolve())
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def geometry_to_dict(geometry: ImageGeometry) -> dict[str, list]:
    return {
        "origin": list(geometry.origin),
        "spacing": list(geometry.spacing),
        "direction": list(geometry.direction),
        "size": None if geometry.size is None else list(geometry.size),
    }


def geometry_from_dict(d: Mapping[str, Any]) -> ImageGeometry:
    return ImageGeometry(
        origin=tuple(float(v) for v in d["origin"]),
        spacing=tuple(float(v) for v in d["spacing"]),
        direction=tuple(float(v) for v in d["direction"]),
        size=None if d.get("size") is None else tuple(int(v) for v in d["size"]),
    )


def _file_names(key: str, *, with_mask: bool) -> dict[str, str | None]:
    return {
        "volume": f"{key}.npy",
        "lung_mask": f"{key}_mask.npy" if with_mask else None,
        "network_input": f"{key}_input.npy",
    }


def sidecar_path(out_dir: str | Path, key: str) -> Path:
    return Path(out_dir) / SCANS_DIR / f"{key}.json"


def _save_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def write_scan_cache(
    out_dir: str | Path,
    key: str,
    scan: PreprocessedScan,
    *,
    settings_sha256: str,
    dtype: str,
    identifiers: Mapping[str, str] | None = None,
) -> Path:
    """Write one scan's arrays and sidecar; returns the sidecar path.

    The sidecar text and file names are checked against ``identifiers`` (the scan's
    DICOM patient attributes, :func:`lungrisk.ct.deid.source_identifiers`) before
    anything is written. The old sidecar is removed first, so an interrupted write
    leaves the scan uncached rather than half-updated.
    """
    if dtype not in CACHE_DTYPES:
        raise ValueError(f"cache dtype must be one of {CACHE_DTYPES}, got {dtype!r}")
    folder = Path(out_dir) / SCANS_DIR
    names = _file_names(key, with_mask=scan.mask is not None)
    sidecar = {
        "format": SIDECAR_FORMAT,
        "version": SIDECAR_VERSION,
        "key": key,
        "settings_sha256": settings_sha256,
        "files": names,
        "array_axes": "z, y, x",
        "geometry_axes": "x, y, z",
        **scan.meta,
        "volume": {**scan.meta["volume"], "dtype": dtype},
    }
    text = json.dumps(sidecar, indent=2)
    check_no_identifiers([text, *(n for n in names.values() if n)], dict(identifiers or {}))

    folder.mkdir(parents=True, exist_ok=True)
    path = sidecar_path(out_dir, key)
    path.unlink(missing_ok=True)
    _save_atomic(folder / names["volume"], scan.volume.astype(dtype))
    if scan.mask is not None:
        _save_atomic(folder / names["lung_mask"], scan.mask.astype(np.uint8))
    else:
        (folder / f"{key}_mask.npy").unlink(missing_ok=True)
    _save_atomic(folder / names["network_input"], scan.network_input.astype(np.float32))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_sidecar(path: str | Path) -> dict[str, Any]:
    sidecar = json.loads(Path(path).read_text(encoding="utf-8"))
    if sidecar.get("format") != SIDECAR_FORMAT:
        raise ValueError(f"{path} is not a {SIDECAR_FORMAT} sidecar")
    if sidecar.get("version") != SIDECAR_VERSION:
        raise ValueError(f"{path}: sidecar version {sidecar.get('version')} is not supported")
    return sidecar


def is_cached(out_dir: str | Path, key: str, settings_sha256: str) -> bool:
    """Whether the scan ``key`` is fully cached with these settings."""
    path = sidecar_path(out_dir, key)
    try:
        sidecar = read_sidecar(path)
    except (OSError, ValueError):
        return False
    if sidecar.get("settings_sha256") != settings_sha256:
        return False
    files = [f for f in (sidecar.get("files") or {}).values() if f]
    return bool(files) and all((path.parent / f).is_file() for f in files)


def _points(values: ArrayLike) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    if p.shape[-1:] != (3,) or p.ndim not in (1, 2):
        raise ValueError(f"Expected (3,) or (n, 3) indices, got shape {p.shape}")
    return p


@dataclass(frozen=True)
class CachedScan:
    """One cached scan: its arrays and the coordinate mappings of its sidecar.

    Indices are continuous voxel indices in (x, y, z) order (voxel centres are whole
    numbers); world points are (x, y, z) mm in the scan's patient coordinate system.
    """

    sidecar: dict[str, Any]
    folder: Path

    @classmethod
    def load(cls, out_dir: str | Path, key: str) -> CachedScan:
        path = sidecar_path(out_dir, key)
        if not path.is_file():
            raise FileNotFoundError(f"Scan {key} is not cached in {out_dir}")
        return cls(read_sidecar(path), path.parent)

    @property
    def key(self) -> str:
        return self.sidecar["key"]

    @property
    def geometry(self) -> ImageGeometry:
        """Geometry of the cached volume (and mask)."""
        return geometry_from_dict(self.sidecar["volume"])

    @property
    def original_geometry(self) -> ImageGeometry:
        return geometry_from_dict(self.sidecar["original"])

    @property
    def crop_offset(self) -> tuple[int, int, int]:
        """(x, y, z) index on the resampled grid of the cached volume's first voxel."""
        return tuple(int(v) for v in self.sidecar["crop"]["offset_xyz"])

    def _load(self, name: str) -> np.ndarray | None:
        file = self.sidecar["files"].get(name)
        return None if file is None else np.load(self.folder / file)

    def volume(self) -> np.ndarray:
        """The cropped volume as float32 (z, y, x), values in [0, 1]."""
        return self._load("volume").astype(np.float32)

    def lung_mask(self) -> np.ndarray | None:
        return self._load("lung_mask")

    def network_input(self) -> np.ndarray:
        return self._load("network_input")

    # --- world <-> cached volume (through ImageGeometry) ---------------------------

    def world_to_index(self, points: ArrayLike) -> np.ndarray:
        return self.geometry.world_to_voxel(points)

    def index_to_world(self, index: ArrayLike) -> np.ndarray:
        return self.geometry.voxel_to_world(index)

    def original_to_index(self, index: ArrayLike) -> np.ndarray:
        """Index in the original scan -> index in the cached volume."""
        return self.world_to_index(self.original_geometry.voxel_to_world(index))

    def index_to_original(self, index: ArrayLike) -> np.ndarray:
        return self.original_geometry.world_to_voxel(self.index_to_world(index))

    # --- cached volume <-> network input (pad to cube, then resize) ---------------

    def _network(self) -> tuple[np.ndarray, np.ndarray]:
        net = self.sidecar["network_input"]
        pad = np.asarray(net["pad_before_zyx"], dtype=float)[::-1]
        scale = (
            np.asarray(net["shape_zyx"], dtype=float) / np.asarray(net["padded_shape_zyx"], float)
        )[::-1]
        return pad, scale

    def index_to_network(self, index: ArrayLike) -> np.ndarray:
        """Cached-volume index -> network-input index (voxel centres, as resized)."""
        pad, scale = self._network()
        return (_points(index) + pad + 0.5) * scale - 0.5

    def network_to_index(self, index: ArrayLike) -> np.ndarray:
        pad, scale = self._network()
        return (_points(index) + 0.5) / scale - 0.5 - pad


def cached_scans(out_dir: str | Path, keys: Iterable[str]) -> list[CachedScan]:
    return [CachedScan.load(out_dir, k) for k in keys]
