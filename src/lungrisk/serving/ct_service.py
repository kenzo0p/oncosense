"""Serve the Stage 2 CT model from the API process without loading torch there.

The model runs in one worker process started with ``spawn`` (a fresh interpreter, so
nothing the API process has loaded, such as xgboost, is inherited): see
:mod:`lungrisk.serving.ct_worker` and the OpenMP rule in CLAUDE.md. Requests are passed
to it one at a time. A scan that takes longer than the timeout gets its worker killed;
the next request starts a new one.

Uploads: one scan file (``.nii``, ``.nii.gz``, ``.nrrd``, ``.mha``) or a ``.zip`` holding
one DICOM series. Each upload goes to a new temporary folder that is deleted after the
prediction; the uploaded file name is only used for its extension, never stored or
logged. Tests in ``tests/test_serving_ct.py``.
"""

from __future__ import annotations

import multiprocessing as mp
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from lungrisk.common.log import get_logger
from lungrisk.common.predictions import PROB_COL, SPLIT_COL, TEST
from lungrisk.explain.runs import StageRun
from lungrisk.serving.common import Prediction, run_metrics

logger = get_logger(__name__)

UPLOAD_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha", ".zip")  # .zip: one DICOM series
CT_METRICS = ("test", "val", "cv_oof")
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
    """The accepted file type of an upload, from its name; raises :class:`UploadError`."""
    name = (filename or "").lower()
    for suffix in UPLOAD_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    raise UploadError(f"Unsupported file type; upload one of {', '.join(UPLOAD_SUFFIXES)}", 415)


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

    def _receive(self, timeout: float) -> Any:
        if not self._conn.poll(timeout):
            self._stop()
            raise TimeoutError(f"The CT worker did not answer within {timeout:g} s")
        try:
            reply = self._conn.recv()
        except (EOFError, OSError) as exc:
            self._stop()
            raise WorkerError("internal", "The CT worker stopped unexpectedly") from exc
        if reply[0] == "ok":
            return reply[1]
        raise WorkerError(reply[1], reply[2])

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def call(self, command: str, *args: Any, timeout: float) -> Any:
        """Run ``command`` in the worker (starting a new one if needed) and return its result.

        On timeout the worker is killed (it may be stuck on that input) and
        :class:`TimeoutError` raised; the next call starts a fresh one.
        """
        with self._lock:
            if not self.alive:
                self._stop()
                self._start()
            self._conn.send((command, args))
            return self._receive(timeout)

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

    def predict_upload(self, fileobj: BinaryIO, filename: str | None) -> Prediction:
        """Score one uploaded scan (see :func:`save_upload` for accepted uploads)."""
        upload_suffix(filename)  # refuse a wrong type before copying anything
        with tempfile.TemporaryDirectory(prefix="lungrisk-ct-") as tmp:
            path = save_upload(fileobj, filename, tmp, max_bytes=self.max_upload_bytes)
            result = self.worker.call("predict_scan", str(path), timeout=self.timeout_s)
        return Prediction(probability=float(result["probability"]))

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
            "upload": {
                "formats": list(UPLOAD_SUFFIXES),
                "max_upload_mb": round(self.max_upload_bytes / 2**20, 2),
                "zip": "one DICOM series",
            },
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
