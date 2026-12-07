"""Serving the Stage 2 CT model from a worker process (synthetic scans only)."""

import io
import multiprocessing as mp
import zipfile
from dataclasses import replace

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import write_dicom_series, write_scan

from lungrisk.explain.runs import resolve_stage_run
from lungrisk.serving.ct_service import (
    PROB_TOLERANCE,
    CTModel,
    UploadError,
    WorkerError,
    metaimage_header,
    save_upload,
    save_uploads,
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
    for half in ("a.mhd", "a.raw", "A.ZRAW"):  # one half of a MetaImage pair
        with pytest.raises(UploadError, match="go together") as exc:
            upload_suffix(half)
        assert exc.value.status == 422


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


HEADER = (
    "ObjectType = Image\nNDims = 3\nDimSize = 2 2 2\nElementType = MET_SHORT\n"
    "ElementDataFile = ../../etc/Jane Doe 1970.raw\n"
)


def test_metaimage_header_points_at_the_stored_data_file():
    out = metaimage_header(io.BytesIO(HEADER.encode()), "scan.raw").decode()
    assert out.splitlines()[-1] == "ElementDataFile = scan.raw"
    assert "Jane Doe" not in out and ".." not in out
    assert out.splitlines()[:4] == HEADER.splitlines()[:4]


@pytest.mark.parametrize(
    ("header", "match"),
    [
        (b"ObjectType = Image\nNDims = 3\n", "no ElementDataFile"),
        (b"NDims = 3\nElementDataFile = LOCAL\n", "upload them as .mha"),
        (b"NDims = 3\nElementDataFile = LIST\n", "several files"),
        (b"NDims = 3\nElementDataFile = slice%03d.raw 1 10 1\n", "several files"),
        (b"NDims = 3\nElementDataFile =\n", "several files"),
        ("NDims = 3\nElementDataFile = \u00e9.raw\n".encode(), "not text"),
        (b"x" * ((1 << 16) + 1), "too large"),
    ],
)
def test_metaimage_header_errors(header, match):
    with pytest.raises(UploadError, match=match) as exc:
        metaimage_header(io.BytesIO(header), "scan.raw")
    assert exc.value.status == 422


def test_save_uploads_metaimage_pair(tmp_path):
    raw = bytes(range(16))
    header = HEADER.encode()
    path = save_uploads(
        [(io.BytesIO(raw), "Jane Doe.RAW"), (io.BytesIO(header), "Jane Doe.mhd")],
        tmp_path,
        max_bytes=MB,
    )
    assert path == tmp_path / "scan.mhd"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scan.mhd", "scan.raw"]
    assert (tmp_path / "scan.raw").read_bytes() == raw
    (tmp_path / "small").mkdir()
    with pytest.raises(UploadError, match="larger than") as exc:  # header + data counted
        save_uploads(
            [(io.BytesIO(header), "a.mhd"), (io.BytesIO(raw), "a.zraw")],
            tmp_path / "small",
            max_bytes=len(metaimage_header(io.BytesIO(header), "scan.raw")) + len(raw) - 1,
        )
    assert exc.value.status == 413


@pytest.mark.parametrize(
    "names",
    [["a.mhd", "b.mhd"], ["a.raw", "b.raw"], ["a.nii", "a.raw"], ["a.mhd", "a.raw", "a.nii"], []],
)
def test_save_uploads_refuses_other_file_sets(tmp_path, names):
    with pytest.raises(UploadError, match="Upload one scan") as exc:
        save_uploads([(io.BytesIO(b"x"), n) for n in names], tmp_path, max_bytes=MB)
    assert exc.value.status == 422


def test_save_uploads_single_file_is_save_upload(tmp_path):
    path = save_uploads([(io.BytesIO(b"abc"), "x.nii.gz")], tmp_path, max_bytes=MB)
    assert path == tmp_path / "scan.nii.gz" and path.read_bytes() == b"abc"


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
            pred = model.predict_upload([(f, "scan.nii.gz")])
        assert pred.probability == pytest.approx(saved, abs=PROB_TOLERANCE)


def test_dicom_zip_upload_scores_like_the_same_scan_as_nifti(served_ct, tmp_path):
    model, run, info = served_ct
    pid = run.predictions.query("split == 'test'")["patient_id"].iloc[0]
    image = sitk.ReadImage(str(info["scans"][pid]))
    files = write_dicom_series(image, tmp_path / "series")
    archive = make_zip([(f"patient/series/{p.stem}", p.read_bytes()) for p in reversed(files)])
    with open(info["scans"][pid], "rb") as f:
        nifti = model.predict_upload([(f, "scan.nii.gz")]).probability
    assert model.predict_upload([(archive, "scan.zip")]).probability == pytest.approx(
        nifti, abs=PROB_TOLERANCE
    )


def test_mhd_raw_upload_scores_like_the_same_scan_as_nifti(served_ct, tmp_path):
    model, run, info = served_ct
    pid = run.predictions.query("split == 'test'")["patient_id"].iloc[0]
    sitk.WriteImage(sitk.ReadImage(str(info["scans"][pid])), str(tmp_path / "x.mhd"))
    with open(info["scans"][pid], "rb") as f:
        nifti = model.predict_upload([(f, "scan.nii.gz")]).probability
    with open(tmp_path / "x.mhd", "rb") as h, open(tmp_path / "x.raw", "rb") as d:
        mhd = model.predict_upload([(h, "renamed.mhd"), (d, "other.raw")]).probability
    assert mhd == pytest.approx(nifti, abs=PROB_TOLERANCE)


def test_unreadable_or_wrong_uploads_are_scan_errors(served_ct, tmp_path):
    model, _, _ = served_ct
    with pytest.raises(WorkerError, match="Could not read") as exc:
        model.predict_upload([(io.BytesIO(b"junk"), "x.nii.gz")])
    assert exc.value.kind == "scan"
    flat = write_scan(tmp_path / "flat.nrrd", np.zeros((16, 16), dtype=np.int16), (1.0, 1.0))
    with pytest.raises(WorkerError, match="3D") as exc, open(flat, "rb") as f:
        model.predict_upload([(f, "flat.nrrd")])
    assert exc.value.kind == "scan"
    with pytest.raises(UploadError):
        model.predict_upload([(io.BytesIO(b"x"), "x.png")])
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


def test_progress_messages_reach_the_caller_before_the_answer(served_ct):
    model, _, _ = served_ct
    seen = []
    assert (
        model.worker.call("sleep_with_progress", 0.2, 4, timeout=30, on_progress=seen.append) == 4
    )
    assert seen == [0.25, 0.5, 0.75, 1.0]
    assert model.worker.call("sleep_with_progress", 0.0, 2, timeout=30) == 2  # no callback


def test_a_failing_progress_callback_does_not_fail_the_call(served_ct):
    model, _, _ = served_ct

    def broken(fraction):
        raise RuntimeError("callback broke")

    assert model.worker.call("sleep_with_progress", 0.0, 3, timeout=30, on_progress=broken) == 3
    assert model.worker.alive


def test_the_timeout_counts_the_whole_call_not_each_progress_message(served_ct):
    model, _, _ = served_ct
    with pytest.raises(TimeoutError):  # 40 messages over 4 s; each within the timeout
        model.worker.call("sleep_with_progress", 4.0, 40, timeout=1.0, on_progress=lambda f: None)
    assert not model.worker.alive
    assert model.worker.call("sleep_with_progress", 0.0, 1, timeout=60) == 1  # a fresh worker


def test_a_saved_scan_scores_as_its_upload(served_ct, tmp_path):
    model, run, info = served_ct
    pid = run.predictions.query("split == 'test'")["patient_id"].iloc[0]
    with open(info["scans"][pid], "rb") as f:
        uploaded = model.predict_upload([(f, "scan.nii.gz")]).probability
    seen = []
    out = model.analyse_path(info["scans"][pid], on_progress=seen.append)
    assert out["probability"] == pytest.approx(uploaded, abs=PROB_TOLERANCE)
    assert seen == [1.0]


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
            assert 0 <= model.predict_upload([(f, "a.nii.gz")]).probability <= 1
        assert model.info()["verified"] is False
    finally:
        model.close()
    assert not model.worker.alive
