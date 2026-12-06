"""Serving the Stage 2 CT model from a worker process (synthetic scans only)."""

import io
import multiprocessing as mp
import zipfile
from dataclasses import replace

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import write_scan

from lungrisk.explain.runs import resolve_stage_run
from lungrisk.serving.ct_service import (
    PROB_TOLERANCE,
    CTModel,
    UploadError,
    WorkerError,
    save_upload,
    upload_suffix,
)

MB = 1 << 20

# --- uploads (no worker) --------------------------------------------------------------


def test_upload_suffix():
    assert upload_suffix("a.nii.gz") == ".nii.gz"
    assert upload_suffix("A.NII.GZ") == ".nii.gz"
    assert upload_suffix("scan.v2.mha") == ".mha"
    for bad in ("a.png", "a.gz", "nii", "", None, "a.dcm"):
        with pytest.raises(UploadError) as exc:
            upload_suffix(bad)
        assert exc.value.status == 415


def test_save_upload_single_file(tmp_path):
    path = save_upload(io.BytesIO(b"abc"), "patient name.nii.gz", tmp_path, max_bytes=10)
    assert path == tmp_path / "scan.nii.gz"  # the uploaded name is never used
    assert path.read_bytes() == b"abc"
    with pytest.raises(UploadError) as exc:
        save_upload(io.BytesIO(b"x" * 11), "a.nrrd", tmp_path, max_bytes=10)
    assert exc.value.status == 413


def make_zip(entries) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    buf.seek(0)
    return buf


def test_save_upload_zip_ignores_names_and_paths_in_the_archive(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    archive = make_zip(
        [
            ("../../evil.dcm", b"1"),
            ("/abs/path.dcm", b"2"),
            ("study/series/IM0003", b"3"),
            ("study/", b""),
            ("__MACOSX/study/._IM0003", b"junk"),
            ("study/.DS_Store", b"junk"),
        ]
    )
    series = save_upload(archive, "upload.zip", dest, max_bytes=MB)
    assert series == dest / "series"
    assert sorted(p.name for p in series.iterdir()) == ["000001.dcm", "000002.dcm", "000003.dcm"]
    assert [p.read_bytes() for p in sorted(series.iterdir())] == [b"1", b"2", b"3"]
    assert sorted(p.name for p in dest.iterdir()) == ["series"]  # archive removed
    assert not (tmp_path / "evil.dcm").exists()


@pytest.mark.parametrize(
    ("entries", "kwargs", "status", "match"),
    [
        ([("a", b"1"), ("b", b"2"), ("c", b"3")], {"max_files": 2}, 413, "more than 2"),
        # Small archive that unpacks past the limit (counted while unpacking).
        ([("a", b"\0" * (2 * MB))], {}, 413, "larger than"),
        ([("study/", b""), (".hidden", b"x")], {}, 422, "no files"),
    ],
)
def test_save_upload_zip_limits(tmp_path, entries, kwargs, status, match):
    archive = make_zip(entries)
    assert len(archive.getvalue()) < MB
    with pytest.raises(UploadError, match=match) as exc:
        save_upload(archive, "a.zip", tmp_path, max_bytes=MB, **kwargs)
    assert exc.value.status == status


def test_save_upload_rejects_a_broken_zip(tmp_path):
    with pytest.raises(UploadError, match="unpack") as exc:
        save_upload(io.BytesIO(b"not a zip"), "a.zip", tmp_path, max_bytes=MB)
    assert exc.value.status == 422


# --- the worker process ---------------------------------------------------------------


def ct_model(run, **kwargs) -> CTModel:
    settings = {"device": "cpu", "max_upload_bytes": MB, "timeout_s": 120}
    return CTModel(run, start_timeout_s=180, verify_patients=3, **{**settings, **kwargs})


@pytest.fixture(scope="module")
def served_ct(served_stages):
    cfg, info = served_stages
    run = resolve_stage_run(cfg, "ct", section="serving")
    model = ct_model(run)
    yield model, run, info
    model.close()
    assert not model.worker.alive


def test_worker_reproduces_the_runs_test_predictions_from_raw_scans(served_ct):
    model, run, info = served_ct
    assert model.verified and model.note is None
    test = run.predictions.query("split == 'test'").head(4)
    for pid, saved in zip(test["patient_id"], test["prob"], strict=True):
        with open(info["scans"][pid], "rb") as f:
            pred = model.predict_upload(f, "scan.nii.gz")
        assert pred.probability == pytest.approx(saved, abs=PROB_TOLERANCE)


def write_dicom_series(image: sitk.Image, folder) -> list:
    """One CT slice per file, positioned along z (synthetic UIDs)."""
    folder.mkdir()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    uid = "1.2.826.0.1.3680043.2.1125.1"
    paths = []
    for i in range(image.GetDepth()):
        sl = image[:, :, i]
        for tag, value in {
            "0008|0060": "CT",
            "0020|000d": uid + ".1",
            "0020|000e": uid + ".2",
            "0008|0018": f"{uid}.3.{i}",
            "0020|0013": str(i + 1),
            "0020|0037": "1\\0\\0\\0\\1\\0",
            "0020|0032": "\\".join(
                f"{c:g}" for c in image.TransformIndexToPhysicalPoint((0, 0, i))
            ),
            "0018|0050": f"{image.GetSpacing()[2]:g}",
        }.items():
            sl.SetMetaData(tag, value)
        paths.append(folder / f"IM{i:04d}.dcm")
        writer.SetFileName(str(paths[-1]))
        writer.Execute(sl)
    return paths


def test_dicom_zip_upload_scores_like_the_same_scan_as_nifti(served_ct, tmp_path):
    model, run, info = served_ct
    pid = run.predictions.query("split == 'test'")["patient_id"].iloc[0]
    image = sitk.ReadImage(str(info["scans"][pid]))
    files = write_dicom_series(image, tmp_path / "series")
    archive = make_zip([(f"patient/series/{p.stem}", p.read_bytes()) for p in reversed(files)])
    with open(info["scans"][pid], "rb") as f:
        nifti = model.predict_upload(f, "scan.nii.gz").probability
    assert model.predict_upload(archive, "scan.zip").probability == pytest.approx(
        nifti, abs=PROB_TOLERANCE
    )


def test_unreadable_or_wrong_uploads_are_scan_errors(served_ct, tmp_path):
    model, _, _ = served_ct
    with pytest.raises(WorkerError, match="Could not read") as exc:
        model.predict_upload(io.BytesIO(b"junk"), "x.nii.gz")
    assert exc.value.kind == "scan"
    flat = write_scan(tmp_path / "flat.nrrd", np.zeros((16, 16), dtype=np.int16), (1.0, 1.0))
    with pytest.raises(WorkerError, match="3D") as exc, open(flat, "rb") as f:
        model.predict_upload(f, "flat.nrrd")
    assert exc.value.kind == "scan"
    with pytest.raises(UploadError):
        model.predict_upload(io.BytesIO(b"x"), "x.png")
    assert model.worker.alive  # a bad upload does not take the worker down


def test_worker_loads_torch_but_never_xgboost_or_shap(served_ct):
    model, _, _ = served_ct
    modules = model.worker.call("loaded_modules", timeout=30)
    assert "torch" in modules
    assert "xgboost" not in modules and "shap" not in modules


def test_timeout_kills_the_worker_and_the_next_call_starts_a_new_one(served_ct):
    model, _, _ = served_ct
    pid = model.worker.pid
    with pytest.raises(TimeoutError):
        model.worker.call("sleep", 60, timeout=0.5)
    assert not model.worker.alive
    assert "torch" in model.worker.call("loaded_modules", timeout=30)
    assert model.worker.alive and model.worker.pid != pid


def test_a_run_the_worker_does_not_reproduce_is_refused(served_ct):
    _, run, _ = served_ct
    preds = run.predictions.copy()
    test = preds["split"] == "test"
    preds.loc[test, "prob"] = (preds.loc[test, "prob"] + 0.01).clip(upper=1)
    before = len(mp.active_children())
    with pytest.raises(ValueError, match="does not reproduce"):
        ct_model(replace(run, predictions=preds))
    assert len(mp.active_children()) == before  # its worker was stopped


def test_without_the_cache_the_model_is_served_unverified(served_ct, tmp_path):
    _, run, info = served_ct
    data = {**run.config["data"], "processed_dir": str(tmp_path / "gone")}
    model = ct_model(replace(run, config={**run.config, "data": data}))
    try:
        assert not model.verified and "cache" in model.note
        pid = run.predictions.query("split == 'test'")["patient_id"].iloc[0]
        with open(info["scans"][pid], "rb") as f:
            assert 0 <= model.predict_upload(f, "a.nii.gz").probability <= 1
        assert model.info()["verified"] is False
    finally:
        model.close()
    assert not model.worker.alive
