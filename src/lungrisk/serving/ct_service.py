"""Serve the Stage 2 CT models from the API process without loading torch there.

Each model (the whole-scan model, :class:`CTModel`; the nodule model, :class:`NoduleModel`)
runs in its own worker process started with ``spawn`` (a fresh interpreter, so nothing
the API process has loaded, such as xgboost, is inherited): see
:mod:`lungrisk.serving.ct_worker` and the OpenMP rule in CLAUDE.md. Requests are passed
to it one at a time. A scan that takes longer than the timeout gets its worker killed;
the next request starts a new one.

Uploads (:func:`save_uploads`): one scan file (``.nii``, ``.nii.gz``, ``.nrrd``, ``.mha``),
a ``.mhd`` header with its ``.raw`` data file, or a ``.zip`` holding one DICOM series.
Each upload goes to a new temporary folder that is deleted after the prediction;
uploaded file names are only used for their extension, never stored or logged. Tests in
``tests/test_serving_ct.py`` and ``tests/test_serving_nodules.py``.
"""

from __future__ import annotations

import multiprocessing as mp
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import yaml

from lungrisk.common.log import get_logger
from lungrisk.common.predictions import PROB_COL, SPLIT_COL, TEST
from lungrisk.explain.runs import StageRun
from lungrisk.serving.common import NODULE_STAGE, Prediction, run_metrics

logger = get_logger(__name__)

UPLOAD_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha", ".zip")  # .zip: one DICOM series
MHD_SUFFIX = ".mhd"  # MetaImage header, uploaded with its data file
MHD_DATA_SUFFIXES = (".raw", ".zraw")
MHD_HEADER_MAX = 1 << 16  # bytes; a MetaImage header is a few lines of text
ONE_SCAN = (
    "Upload one scan: a single file (.nii, .nii.gz, .nrrd, .mha), a .mhd header together "
    "with its .raw data file, or a .zip of one DICOM series"
)
# As in Stage 2: a nodule run's patient score is its highest nodule probability
# (lungrisk.ct.train.patient_scores).
PATIENT_SCORE = "highest nodule probability"
NODULE_TASK = "nodule_malignancy"  # lungrisk.ct.train.NODULE_TASK (not imported: torch)
PATCH_SETTINGS_FILE = "settings.yaml"  # lungrisk.ct.dataset.SETTINGS_FILE
PATCHES_SUBDIR = "patches"  # lungrisk.ct.dataset.PATCHES_SUBDIR
CT_METRICS = ("test", "val", "cv_oof")
# A nodule run is evaluated per patient (highest nodule) and per nodule (Stage 2).
NODULE_METRICS = ("test_patient", "test_nodule")
# As in Stage 4 Grad-CAM: the reloaded model must reproduce the run's saved test
# probabilities; float32 3D convolutions differ slightly between devices / thread counts.
PROB_TOLERANCE = 1e-4
_CHUNK = 1 << 20


class UploadError(ValueError):
    """A rejected upload; ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class WorkerError(RuntimeError):
    """The worker answered with an error; ``kind`` is ``"scan"`` or ``"internal"``."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


# --- uploads -------------------------------------------------------------------------


def upload_suffix(filename: str | None) -> str:
    """The accepted file type of a one-file upload, from its name; raises :class:`UploadError`."""
    name = (filename or "").lower()
    for suffix in UPLOAD_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    if name.endswith((MHD_SUFFIX, *MHD_DATA_SUFFIXES)):
        raise UploadError(f"{ONE_SCAN}: a .mhd and its .raw go together", 422)
    raise UploadError(
        f"Unsupported file type; upload one of {', '.join(UPLOAD_SUFFIXES)}, or .mhd + .raw",
        415,
    )


def _copy_limited(src: BinaryIO, dst: BinaryIO, limit: int, done: int = 0) -> int:
    """Copy ``src`` to ``dst`` in chunks; raise once more than ``limit`` bytes in total."""
    while chunk := src.read(_CHUNK):
        done += len(chunk)
        if done > limit:
            raise UploadError(f"Upload is larger than the limit of {limit / 2**20:.0f} MB", 413)
        dst.write(chunk)
    return done


def _skip_entry(info: zipfile.ZipInfo) -> bool:
    name = info.filename.replace("\\", "/")
    base = name.rsplit("/", 1)[-1]
    return info.is_dir() or name.startswith("__MACOSX/") or base.startswith(".") or not base


def save_upload(
    fileobj: BinaryIO,
    filename: str | None,
    dest_dir: str | Path,
    *,
    max_bytes: int,
    max_files: int = 5000,
) -> Path:
    """Write an uploaded scan into the empty folder ``dest_dir``; return the path to read.

    A scan file is stored as ``scan<suffix>``. A ``.zip`` is unpacked into ``series/``
    under numbered names: names and folders inside the archive are ignored (no path from
    the archive is ever used), hidden and ``__MACOSX`` entries are skipped, and the
    unpacked files may hold at most ``max_files`` files and ``max_bytes`` in total
    (counted while unpacking, not taken from the archive's headers).
    """
    suffix = upload_suffix(filename)
    dest_dir = Path(dest_dir)
    if suffix != ".zip":
        path = dest_dir / f"scan{suffix}"
        with path.open("wb") as out:
            _copy_limited(fileobj, out, max_bytes)
        return path

    archive, series = dest_dir / "upload.zip", dest_dir / "series"
    with archive.open("wb") as out:
        _copy_limited(fileobj, out, max_bytes)
    series.mkdir()
    n_files = total = 0
    try:
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if _skip_entry(info):
                    continue
                n_files += 1
                if n_files > max_files:
                    raise UploadError(f"The .zip holds more than {max_files} files", 413)
                with zf.open(info) as src, (series / f"{n_files:06d}.dcm").open("wb") as dst:
                    total = _copy_limited(src, dst, max_bytes, total)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        # RuntimeError: encrypted entry; NotImplementedError: unsupported compression
        raise UploadError(f"Could not unpack the .zip ({type(exc).__name__})", 422) from exc
    finally:
        archive.unlink(missing_ok=True)
    if n_files == 0:
        raise UploadError("The .zip holds no files", 422)
    return series


def metaimage_header(fileobj: BinaryIO, data_name: str) -> bytes:
    """A ``.mhd`` header with its ``ElementDataFile`` pointed at ``data_name``.

    The data file named in an upload is never used (nor any path): the header is rewritten
    to the file the server stores. Data inside the header (``LOCAL``; upload such a scan
    as .mha) and multi-file data (``LIST``, file patterns) are refused.
    """
    raw = fileobj.read(MHD_HEADER_MAX + 1)
    if len(raw) > MHD_HEADER_MAX:
        raise UploadError("The .mhd file is not a MetaImage header (too large)", 422)
    try:
        lines = raw.decode("ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise UploadError("The .mhd file is not a MetaImage header (not text)", 422) from exc
    keys = [line.split("=", 1)[0].strip() for line in lines]
    if "ElementDataFile" not in keys:
        raise UploadError("The .mhd header has no ElementDataFile line", 422)
    i = keys.index("ElementDataFile")
    value = lines[i].split("=", 1)[1].strip() if "=" in lines[i] else ""
    if value.upper() == "LOCAL":
        raise UploadError("Scans with the data inside the .mhd: upload them as .mha", 422)
    if not value or value.upper() == "LIST" or "%" in value:  # a list or a file pattern
        raise UploadError("MetaImage data split over several files is not supported", 422)
    lines[i] = f"ElementDataFile = {data_name}"
    return ("\n".join(lines[: i + 1]) + "\n").encode("ascii")


def save_uploads(
    uploads: Sequence[tuple[BinaryIO, str | None]],
    dest_dir: str | Path,
    *,
    max_bytes: int,
    max_files: int = 5000,
) -> Path:
    """Write an uploaded scan (``[(file object, file name)]``) into the empty folder
    ``dest_dir``; return the path to read.

    One file: as :func:`save_upload`. Two files: a ``.mhd`` header and its ``.raw`` /
    ``.zraw`` data, stored as ``scan.mhd`` + ``scan.raw`` (:func:`metaimage_header`); at
    most ``max_bytes`` together.
    """
    if len(uploads) == 1:
        fileobj, filename = uploads[0]
        return save_upload(fileobj, filename, dest_dir, max_bytes=max_bytes, max_files=max_files)
    if len(uploads) != 2:
        raise UploadError(ONE_SCAN, 422)
    names = [(name or "").lower() for _, name in uploads]
    headers = [i for i, n in enumerate(names) if n.endswith(MHD_SUFFIX)]
    data = [i for i, n in enumerate(names) if n.endswith(MHD_DATA_SUFFIXES)]
    if len(headers) != 1 or len(data) != 1:
        raise UploadError(f"{ONE_SCAN} (two files must be a .mhd and its .raw)", 422)
    dest_dir = Path(dest_dir)
    header = metaimage_header(uploads[headers[0]][0], "scan.raw")
    if len(header) > max_bytes:
        raise UploadError(f"Upload is larger than the limit of {max_bytes / 2**20:.0f} MB", 413)
    (dest_dir / "scan.mhd").write_bytes(header)
    with (dest_dir / "scan.raw").open("wb") as out:
        _copy_limited(uploads[data[0]][0], out, max_bytes, len(header))
    return dest_dir / "scan.mhd"


# --- worker process ------------------------------------------------------------------


def _worker_main(conn: Any, init_kwargs: dict[str, Any]) -> None:
    # Runs in the spawned child: the only place ct_worker (and so torch) is imported.
    from lungrisk.serving import ct_worker

    ct_worker.serve(conn, init_kwargs)


class CTWorker:
    """One spawned worker process holding the CT model; calls are serialised."""

    def __init__(self, init_kwargs: dict[str, Any], *, start_timeout: float) -> None:
        self._init_kwargs = init_kwargs
        self._start_timeout = start_timeout
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._proc: Any = None
        self._conn: Any = None
        self.info: dict[str, Any] = {}
        with self._lock:
            self._start()

    def _start(self) -> None:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_worker_main,
            args=(child, self._init_kwargs),
            name="lungrisk-ct-worker",
            daemon=True,  # never outlives the API process
        )
        proc.start()
        child.close()
        self._proc, self._conn = proc, parent
        try:
            self.info = self._receive(self._start_timeout)
        except BaseException:
            self._stop()
            raise
        logger.info("CT worker started (pid %s, %s)", proc.pid, self.info)

    def _receive(self, timeout: float, on_progress: Callable[[float], None] | None = None) -> Any:
        """The worker's answer within ``timeout`` seconds in all; ``("progress", f)``
        messages before it go to ``on_progress``."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._conn.poll(remaining):
                self._stop()
                raise TimeoutError(f"The CT worker did not answer within {timeout:g} s")
            try:
                reply = self._conn.recv()
            except (EOFError, OSError) as exc:
                self._stop()
                raise WorkerError("internal", "The CT worker stopped unexpectedly") from exc
            if reply[0] == "progress":
                if on_progress is not None:
                    try:
                        on_progress(float(reply[1]))
                    except Exception as exc:  # a progress report must not fail the call
                        logger.warning("Progress callback failed: %s", type(exc).__name__)
                continue
            if reply[0] == "ok":
                return reply[1]
            raise WorkerError(reply[1], reply[2])

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def call(
        self,
        command: str,
        *args: Any,
        timeout: float,
        on_progress: Callable[[float], None] | None = None,
    ) -> Any:
        """Run ``command`` in the worker (starting a new one if needed) and return its result.

        On timeout the worker is killed (it may be stuck on that input) and
        :class:`TimeoutError` raised; the next call starts a fresh one. ``on_progress``
        gets the fractions a progress-reporting command sends (ct_worker.PROGRESS_COMMANDS).
        """
        with self._lock:
            if not self.alive:
                self._stop()
                self._start()
            self._conn.send((command, args))
            return self._receive(timeout, on_progress)

    def _stop(self) -> None:
        proc, conn = self._proc, self._conn
        self._proc = self._conn = None
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        if conn is not None:
            conn.close()

    def close(self) -> None:
        """Ask the worker to exit, then make sure it has."""
        with self._lock:
            if self._conn is not None and self.alive:
                try:
                    self._conn.send(None)
                    self._proc.join(5)
                except (OSError, ValueError):
                    pass
            self._stop()


# --- the served model ----------------------------------------------------------------


class CTModel:
    """A Stage 2 run, served from a :class:`CTWorker`."""

    stage = "ct"

    def __init__(
        self,
        run: StageRun,
        *,
        device: str = "auto",
        max_upload_bytes: int,
        timeout_s: float = 600,
        start_timeout_s: float = 300,
        verify_patients: int = 4,
    ) -> None:
        self.run = run
        cfg = run.config
        self.patient_col = cfg["data"]["patient_col"]
        self.preprocess = dict(cfg["preprocess"])
        self.architecture = (cfg.get("model") or {}).get("architecture")
        self.max_upload_bytes = int(max_upload_bytes)
        self.timeout_s = float(timeout_s)
        if self.max_upload_bytes < 1 or self.timeout_s <= 0:
            raise ValueError("serving.ct.max_upload_mb and timeout_s must be positive")
        self.worker = CTWorker(
            {
                "model_cfg": cfg["model"],
                "preprocess_cfg": self.preprocess,
                "weights_path": str(run.model_path),
                "device": device,
                "seed": int(cfg["seed"]),
            },
            start_timeout=start_timeout_s,
        )
        self.verified, self.note = False, None
        try:
            self._verify(int(verify_patients))
        except BaseException:
            self.worker.close()
            raise

    def _verify(self, n: int) -> None:
        """Reproduce the run's saved probabilities for its first ``n`` test patients."""
        if n < 1:
            self.note = "verification switched off (serving.ct.verify_patients < 1)"
            return
        preds = self.run.predictions
        test = preds[preds[SPLIT_COL] == TEST].sort_values(self.patient_col).head(n)
        result = self.worker.call(
            "cached_probabilities",
            self.run.config,
            test[self.patient_col].tolist(),
            timeout=self.timeout_s,
        )
        if "unavailable" in result:
            self.note = result["unavailable"]
            logger.warning("CT run %s served without verification: %s", self.run.name, self.note)
            return
        worst = float(
            np.max(np.abs(np.asarray(result["probabilities"]) - test[PROB_COL].to_numpy()))
        )
        if worst > PROB_TOLERANCE:
            raise ValueError(
                f"The CT model of run {self.run.name!r} does not reproduce its saved test "
                f"predictions (max difference {worst:.2g}): the cache or model changed since"
            )
        self.verified = True

    def predict_upload(self, uploads: Sequence[tuple[BinaryIO, str | None]]) -> Prediction:
        """Score one uploaded scan (see :func:`save_uploads` for accepted uploads)."""
        if len(uploads) == 1:
            upload_suffix(uploads[0][1])  # refuse a wrong type before copying anything
        with tempfile.TemporaryDirectory(prefix="lungrisk-ct-") as tmp:
            path = save_uploads(uploads, tmp, max_bytes=self.max_upload_bytes)
            result = self.worker.call("predict_scan", str(path), timeout=self.timeout_s)
        return Prediction(probability=float(result["probability"]))

    def analyse_path(
        self, path: str | Path, *, on_progress: Callable[[float], None] | None = None
    ) -> dict[str, Any]:
        """The probability of a scan already saved by :func:`save_uploads` (CT jobs of
        the API); ``on_progress`` gets 1.0 when it is done (one step)."""
        result = self.worker.call("predict_scan", str(path), timeout=self.timeout_s)
        if on_progress is not None:
            on_progress(1.0)
        return {"probability": float(result["probability"])}

    def info(self) -> dict[str, Any]:
        p = self.preprocess
        return {
            "stage": self.stage,
            "run": self.run.name,
            "architecture": self.architecture,
            "device": self.worker.info.get("device"),
            "verified": self.verified,
            "explanations": False,
            "note": self.note,
            "upload": upload_info(self.max_upload_bytes),
            "preprocess": {
                "lung_mask": p.get("lung_mask", True),
                "lung_mask_method": p.get("lung_mask_method", "lungmask"),
                "lung_mask_fallback": p.get("lung_mask_fallback"),
                "hu_window": p.get("hu_window"),
                "target_spacing_mm": p.get("target_spacing_mm"),
                "output_shape": p.get("output_shape"),
            },
            "metrics": run_metrics(self.run, CT_METRICS),
        }

    def close(self) -> None:
        self.worker.close()


def upload_info(max_upload_bytes: int) -> dict[str, Any]:
    return {
        "formats": [*UPLOAD_SUFFIXES, f"{MHD_SUFFIX} + {MHD_DATA_SUFFIXES[0]}"],
        "max_upload_mb": round(max_upload_bytes / 2**20, 2),
        "zip": "one DICOM series",
    }


class NoduleModel:
    """A Stage 2 nodule malignancy run (3D), served from a :class:`CTWorker`.

    A request gives a scan and nodule centres in world coordinates (mm, x y z, as in the
    LUNA16 / LUNA25 annotations): there is no nodule detector in this project. Each nodule
    is scored as a patch cut exactly as for training; the patient score is the highest
    nodule probability, as in the run's evaluation.
    """

    stage = NODULE_STAGE
    calibration_figure = "calibration_test_patient.png"  # per patient, as Stage 2 reports

    def __init__(
        self,
        run: StageRun,
        *,
        device: str = "auto",
        max_upload_bytes: int,
        timeout_s: float = 600,
        start_timeout_s: float = 300,
        verify_patches: int = 8,
        max_nodules: int = 10,
        target_layer: str = "layer4",
    ) -> None:
        self.run = run
        cfg, artifacts = run.config, run.artifacts
        if artifacts.get("task") != NODULE_TASK:
            raise ValueError(f"Run {run.name!r} is not a nodule malignancy run")
        if int(artifacts.get("dims") or 3) != 3:
            raise ValueError(f"Run {run.name!r} is the 2D baseline; serve the 3D nodule model")
        self.max_upload_bytes = int(max_upload_bytes)
        self.timeout_s = float(timeout_s)
        self.max_nodules = int(max_nodules)
        if self.max_upload_bytes < 1 or self.timeout_s <= 0 or self.max_nodules < 1:
            raise ValueError("serving max_upload_mb, timeout_s and max_nodules must be positive")
        self.patches_dir = Path(cfg["data"]["patches_dir"])
        settings_file = self.patches_dir / PATCH_SETTINGS_FILE
        if not settings_file.is_file():
            raise FileNotFoundError(
                f"Patch settings {settings_file} not found: the API cuts patches exactly as "
                "`make patches` did for this run, so it needs them"
            )
        self.patch_settings = yaml.safe_load(settings_file.read_text(encoding="utf-8"))
        self.target_layer = str(target_layer)
        self.architecture = (cfg.get("model") or {}).get("architecture")
        self.worker = CTWorker(
            {
                "kind": "nodule",
                "model_cfg": cfg["model"],
                "augment_cfg": cfg["augment"],
                "patch_settings": self.patch_settings,
                "weights_path": str(run.model_path),
                "device": device,
                "seed": int(cfg["seed"]),
                "target_layer": self.target_layer,
            },
            start_timeout=start_timeout_s,
        )
        self.verified, self.note = False, None
        try:
            self._verify(int(verify_patches))
        except BaseException:
            self.worker.close()
            raise

    def _verify(self, n: int) -> None:
        """Reproduce the run's saved probabilities for its first ``n`` test patches."""
        if n < 1:
            self.note = "verification switched off (serving.ctnodule.verify_patches < 1)"
            return
        path = Path(self.run.artifacts.get("patch_predictions_path") or "")
        if not path.is_file():
            self.note = "the run's patch predictions are not available"
            return
        patches = pd.read_csv(path, dtype={"patch_id": str})
        test = patches[patches[SPLIT_COL] == TEST].sort_values("patch_id").head(n)
        files = [self.patches_dir / PATCHES_SUBDIR / f"{p}.npy" for p in test["patch_id"]]
        if test.empty or not all(f.is_file() for f in files):
            self.note = "the run's test patch files are not available"
            logger.warning("Nodule run %s served without verification", self.run.name)
            return
        result = self.worker.call(
            "verify_patches",
            [str(f) for f in files],
            test[PROB_COL].astype(float).tolist(),
            bool(self.run.artifacts.get("amp")),
            timeout=self.timeout_s,
        )
        if result["max_difference"] > result["tolerance"]:
            raise ValueError(
                f"The nodule model of run {self.run.name!r} does not reproduce its saved test "
                f"patch predictions (max difference {result['max_difference']:.2g}): the "
                "patches or model changed since"
            )
        self.verified = True

    def predict_upload(
        self,
        uploads: Sequence[tuple[BinaryIO, str | None]],
        centres: Sequence[Sequence[float]],
    ) -> Prediction:
        """Score the nodules at ``centres`` (world mm) of one uploaded scan.

        ``details["nodules"]``: per nodule its centre, probability and Grad-CAM PNG.
        """
        if not 1 <= len(centres) <= self.max_nodules:
            raise UploadError(f"Give 1 to {self.max_nodules} nodule centres", 422)
        if len(uploads) == 1:
            upload_suffix(uploads[0][1])  # refuse a wrong type before copying anything
        points = [[float(v) for v in c] for c in centres]
        with tempfile.TemporaryDirectory(prefix="lungrisk-ct-") as tmp:
            path = save_uploads(uploads, tmp, max_bytes=self.max_upload_bytes)
            result = self.worker.call("predict_nodules", str(path), points, timeout=self.timeout_s)
        nodules = [
            {"index": i + 1, "centre_mm": c, "probability": n["probability"], "png": n["png"]}
            for i, (c, n) in enumerate(zip(points, result["nodules"], strict=True))
        ]
        out = Prediction(probability=max(n["probability"] for n in nodules))
        out.details.update(nodules=nodules, patient_score=PATIENT_SCORE)
        return out

    def analyse_path(
        self,
        path: str | Path,
        centres: Sequence[Sequence[float]],
        *,
        on_progress: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Score the nodules at ``centres`` (world mm) of a scan already saved by
        :func:`save_uploads` (CT jobs of the API), one at a time with progress.

        ``nodules``: per nodule its probability, the patch the model saw and its Grad-CAM
        map in [0, 1] ((c, c, c) float16 arrays); ``probability``: the patient score.
        """
        if not 1 <= len(centres) <= self.max_nodules:
            raise UploadError(f"Give 1 to {self.max_nodules} nodule centres", 422)
        points = [[float(v) for v in c] for c in centres]
        result = self.worker.call(
            "analyse_nodules", str(path), points, timeout=self.timeout_s, on_progress=on_progress
        )
        nodules = [
            {"probability": n["probability"], "patch": n["patch"], "cam": n["cam"]}
            for n in result["nodules"]
        ]
        return {
            "nodules": nodules,
            "probability": max(n["probability"] for n in nodules),
            "patient_score": PATIENT_SCORE,
            "feature_map_grid": result["feature_map_grid"],
        }

    def info(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "run": self.run.name,
            "architecture": self.architecture,
            "device": self.worker.info.get("device"),
            "verified": self.verified,
            "explanations": True,
            "note": self.note,
            "upload": upload_info(self.max_upload_bytes),
            "nodules": {
                "max_nodules": self.max_nodules,
                "coordinates": "world mm (x, y, z), as in the LUNA16 / LUNA25 annotations",
                "patient_score": PATIENT_SCORE,
            },
            "patches": {
                "size_voxels": self.patch_settings.get("size"),
                "spacing_mm": self.patch_settings.get("spacing_mm"),
                "hu_window": self.patch_settings.get("hu_window"),
            },
            "grad_cam": {
                "target_layer": self.target_layer,
                "feature_map_grid": self.worker.info.get("feature_map_grid"),
            },
            "metrics": run_metrics(self.run, NODULE_METRICS),
        }

    def close(self) -> None:
        self.worker.close()
