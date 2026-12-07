"""POST /predict/ct: nodule scores and Grad-CAM from an uploaded scan (synthetic data only).

A 3D nodule model is trained on synthetic patches (conftest.make_patch_tree) and served
alone; a synthetic HU volume with two blobs is uploaded as .mhd + .raw, .nii.gz, .mha
and a DICOM .zip, with the blob centres in world mm.
"""

import base64
import io
import json
import logging
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch
import yaml
from conftest import PATCH_SIDE, make_patch_tree, write_dicom_series
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from lungrisk.ct.dataset import PATCHES_SUBDIR, SETTINGS_FILE, extract_patch, make_patch_transform
from lungrisk.ct.models import build_patch_model
from lungrisk.ct.train import NODULE_STAGE, NODULE_TASK, train_nodule_model
from lungrisk.explain.wording import DISCLAIMER as EXPLAIN_DISCLAIMER
from lungrisk.explain.wording import GRAD_CAM_INTERPRETATION, HIGHER
from lungrisk.serving import ct_service
from lungrisk.serving.client import LungRiskClient
from lungrisk.serving.common import DISCLAIMER
from lungrisk.serving.common import NODULE_STAGE as SERVED_NODULE_STAGE

PNG = b"\x89PNG\r\n\x1a\n"
# Arbitrary settings for synthetic patches only; not a recommendation for real scans.
PATCH_SETTINGS = {"size": PATCH_SIDE, "spacing_mm": 1.0, "hu_window": [-1000.0, 400.0]}
SPACING = (1.0, 1.0, 1.5)  # x, y, z (mm)
ORIGIN = (-30.0, -40.0, -100.0)
CENTRES = [[-10.0, -15.0, -70.0], [6.0, 4.0, -55.0]]  # world mm, inside the scan
MAX_NODULES = 3


def make_scan() -> sitk.Image:
    """A 48 x 48 x 40 int16 HU volume: air-like noise and a blob at each centre."""
    rng = np.random.default_rng(2)
    arr = rng.normal(-800, 40, (40, 48, 48))
    image = sitk.GetImageFromArray(arr.astype(np.int16))
    image.SetSpacing(SPACING)
    image.SetOrigin(ORIGIN)
    zz, yy, xx = np.indices(arr.shape)
    for r, centre in zip((5.0, 3.0), CENTRES, strict=True):
        x, y, z = (np.asarray(centre) - ORIGIN) / SPACING
        dist = (((xx - x) * SPACING[0]) ** 2 + ((yy - y) * SPACING[1]) ** 2) + (
            (zz - z) * SPACING[2]
        ) ** 2
        arr[dist <= r**2] = 60
    out = sitk.GetImageFromArray(arr.astype(np.int16))
    out.CopyInformation(image)
    return out


@pytest.fixture(scope="module")
def nodule_api(tmp_path_factory):
    root = tmp_path_factory.mktemp("nodule_serving")
    cfg = make_patch_tree(root, n_per_label=(10, 8), luna16=False)
    settings = {**PATCH_SETTINGS, "dtype": "float16"}  # as make_patch_tree's patches
    (root / "processed" / "patches" / SETTINGS_FILE).write_text(yaml.safe_dump(settings))
    result = train_nodule_model(cfg)
    serving = {
        "clinical_run": None,
        "ct_run": None,
        "ctnodule_run": "latest",
        "fusion_run": None,
        "ct": {"device": "cpu", "max_upload_mb": 2, "timeout_s": 120, "start_timeout_s": 180},
        "ctnodule": {"target_layer": "layer2", "max_nodules": MAX_NODULES, "verify_patches": 4},
    }
    scans = root / "scans"
    scans.mkdir()
    image = make_scan()
    for name in ("scan.mhd", "scan.nii.gz", "scan.mha"):
        sitk.WriteImage(image, str(scans / name))
    dicom = write_dicom_series(image, scans / "dicom")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path in dicom:
            zf.write(path, f"study/{path.name}")
    (scans / "scan.zip").write_bytes(buf.getvalue())
    with TestClient(create_app({**cfg, "serving": serving})) as client:
        yield client, cfg, result, scans


def mhd_files(scans, header_name="Jane Doe.mhd", data_name="Jane Doe.raw"):
    return [
        ("files", (header_name, (scans / "scan.mhd").read_bytes())),
        ("files", (data_name, (scans / "scan.raw").read_bytes())),
    ]


def post(client, files, centres=CENTRES):
    nodules = [dict(zip("xyz", c, strict=True)) for c in centres]
    return client.post("/predict/ct", files=files, data={"nodules": json.dumps(nodules)})


def expected_probabilities(cfg, result, image, centres) -> np.ndarray:
    """The model on patches cut as `make patches` did, read back as the trainer did."""
    model = build_patch_model(cfg["model"])
    model.load_state_dict(torch.load(result.model_path, map_location="cpu", weights_only=True))
    transform = make_patch_transform(cfg["augment"], train=False, dims=3)
    xs = []
    for c in centres:
        patch = extract_patch(
            image,
            c,
            size=PATCH_SETTINGS["size"],
            spacing=PATCH_SETTINGS["spacing_mm"],
            hu_window=PATCH_SETTINGS["hu_window"],
        )
        patch = patch.astype(np.float16).astype(np.float32)
        xs.append(torch.as_tensor(np.asarray(transform({"image": patch[None]})["image"])))
    with torch.no_grad():
        return torch.sigmoid(model.eval()(torch.stack(xs)).reshape(-1)).numpy()


def test_constants_shared_with_the_ct_package():
    assert SERVED_NODULE_STAGE == NODULE_STAGE
    assert ct_service.NODULE_TASK == NODULE_TASK
    assert ct_service.PATCH_SETTINGS_FILE == SETTINGS_FILE
    assert ct_service.PATCHES_SUBDIR == PATCHES_SUBDIR


def test_the_nodule_model_is_described_and_verified(nodule_api):
    client, _, result, _ = nodule_api
    info = client.get("/models").json()["models"]["ctnodule"]
    assert info["available"] and info["verified"] is True and info["note"] is None
    assert info["run"] == result.run_dir.name
    assert info["grad_cam"]["target_layer"] == "layer2"
    assert len(info["grad_cam"]["feature_map_grid"]) == 3
    assert info["nodules"]["max_nodules"] == MAX_NODULES
    assert ".mhd + .raw" in info["upload"]["formats"]
    assert {"auc", "auc_ci_low", "auc_ci_high", "brier"} <= set(info["metrics"]["test_patient"])
    r = client.get("/models/ctnodule/calibration")
    assert r.status_code == 200 and r.content.startswith(PNG)


def test_mhd_raw_upload_scores_each_nodule_as_its_training_patch(nodule_api):
    client, cfg, result, scans = nodule_api
    r = post(client, mhd_files(scans))
    assert r.status_code == 200, r.text
    body = r.json()
    expected = expected_probabilities(cfg, result, make_scan(), CENTRES)
    probs = [n["probability"] for n in body["nodules"]]
    assert probs == pytest.approx(expected, abs=1e-5)
    assert body["probability"] == max(probs)  # the patient score, as in Stage 2
    assert body["patient_score"] == "highest nodule probability"
    assert [n["index"] for n in body["nodules"]] == [1, 2]
    assert [n["centre_mm"] for n in body["nodules"]] == CENTRES
    for n in body["nodules"]:
        assert base64.b64decode(n["gradcam_png"]).startswith(PNG)
    assert body["interpretation"] == GRAD_CAM_INTERPRETATION and HIGHER in body["interpretation"]
    assert body["stage"] == "ctnodule" and body["run"] == result.run_dir.name
    assert body["verified"] is True and body["target_layer"] == "layer2"
    assert body["disclaimer"] == DISCLAIMER and EXPLAIN_DISCLAIMER


@pytest.mark.parametrize("name", ["scan.nii.gz", "scan.mha", "scan.zip"])
def test_every_scan_format_gives_the_same_scores(nodule_api, name):
    client, _, _, scans = nodule_api
    reference = [n["probability"] for n in post(client, mhd_files(scans)).json()["nodules"]]
    r = post(client, [("files", (name, (scans / name).read_bytes()))])
    assert r.status_code == 200, r.text
    assert [n["probability"] for n in r.json()["nodules"]] == pytest.approx(reference, abs=1e-5)


def test_the_client_sends_files_and_nodule_centres(nodule_api):
    client, _, _, scans = nodule_api

    class Session:
        def request(self, method, url, *, timeout=None, **kwargs):
            return client.request(method, url, **kwargs)

    api = LungRiskClient("http://testserver", session=Session())
    files = [(f"a.{ext}", (scans / f"scan.{ext}").read_bytes()) for ext in ("mhd", "raw")]
    out = api.predict_ct(files, [{"x": c[0], "y": c[1], "z": c[2]} for c in CENTRES])
    assert len(out["nodules"]) == 2


@pytest.mark.parametrize(
    ("nodules", "error"),
    [
        ("[]", "nodules: Give at least one"),
        ("not json", "nodules: Invalid JSON"),
        ('[{"x": 1, "y": 2}]', "nodules.0.z: Field required"),
        ('[{"x": 1, "y": 2, "z": 3, "r": 4}]', "nodules.0.r: Extra inputs are not permitted"),
        ('[{"x": "1", "y": 2, "z": 3}]', "nodules.0.x: Input should be a valid number"),
        ('[{"x": 1e400, "y": 2, "z": 3}]', "nodules.0.x: Input should be a finite number"),
        ('{"x": 1, "y": 2, "z": 3}', "nodules: Input should be a valid array"),
    ],
)
def test_nodule_centre_errors_are_422_in_words(nodule_api, nodules, error):
    client, _, _, scans = nodule_api
    r = client.post("/predict/ct", files=mhd_files(scans), data={"nodules": nodules})
    assert r.status_code == 422
    assert any(e.startswith(error) for e in r.json()["errors"]), r.json()["errors"]
    assert r.json()["disclaimer"] == DISCLAIMER


def test_too_many_or_no_nodule_centres(nodule_api):
    client, _, _, scans = nodule_api
    r = post(client, mhd_files(scans), CENTRES * 2)
    assert r.status_code == 422 and f"Give 1 to {MAX_NODULES}" in r.json()["detail"]
    r = client.post("/predict/ct", files=mhd_files(scans))
    assert r.status_code == 422 and "nodules: Field required" in r.json()["errors"]


def test_a_centre_outside_the_scan_is_422_with_the_scans_extent(nodule_api):
    client, _, _, scans = nodule_api
    r = post(client, mhd_files(scans), [CENTRES[0], [500.0, 0.0, 0.0]])
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail.startswith("Nodule 2 is outside the scan")
    assert "x -30.5 to 17.5" in detail and "z -100.8 to -40.8" in detail


HEADER = b"NDims = 3\nElementDataFile = a.raw\n"
LOCAL = b"NDims = 3\nElementDataFile = LOCAL\n"


@pytest.mark.parametrize(
    ("files", "status", "match"),
    [
        ([("files", ("a.mhd", HEADER))], 422, "go together"),
        ([("files", ("a.raw", b"x")), ("files", ("b.raw", b"y"))], 422, "Upload one scan"),
        ([("files", ("a.png", b"x"))], 415, "Unsupported file type"),
        ([("files", ("a.mhd", LOCAL)), ("files", ("a.raw", b""))], 422, "as .mha"),
        ([("files", ("a.mhd", HEADER)), ("files", ("a.raw", b"x"))], 422, "Could not read"),
    ],
)
def test_upload_errors(nodule_api, files, status, match):
    client, _, _, _ = nodule_api
    r = post(client, files)
    assert r.status_code == status and match in r.json()["detail"], r.text


def test_names_and_coordinates_are_not_logged(nodule_api, caplog):
    client, _, _, scans = nodule_api
    with caplog.at_level(logging.DEBUG):
        post(client, mhd_files(scans), [[-10.123456, -15.0, -70.0]])
        post(client, mhd_files(scans, "Jane Doe.mhd", "Jane Doe.raw"), [[999.0, 0.0, 0.0]])
    assert "Jane Doe" not in caplog.text and "10.123456" not in caplog.text


def test_the_worker_loads_torch_but_never_xgboost_or_shap(nodule_api):
    client, _, _, _ = nodule_api
    modules = client.app.state.models.get("ctnodule").worker.call("loaded_modules", timeout=60)
    assert "torch" in modules and "xgboost" not in modules and "shap" not in modules


def test_whole_scan_endpoint_is_503_when_only_nodules_are_served(nodule_api):
    client, _, _, scans = nodule_api
    r = client.post("/predict/ct/scan", files=mhd_files(scans))
    assert r.status_code == 503 and "serving.ct_run is null" in r.json()["detail"]


# --- loading checks (the served model's run) ------------------------------------------


def nodule_model(run, **kwargs):
    settings = {"device": "cpu", "max_upload_bytes": 1 << 20, "timeout_s": 120}
    settings |= {"start_timeout_s": 180, "target_layer": "layer2", "verify_patches": 4}
    return ct_service.NoduleModel(run, **{**settings, **kwargs})


def served_run(nodule_api):
    client, _, _, _ = nodule_api
    return client.app.state.models.get("ctnodule").run


def test_a_model_that_does_not_reproduce_its_patches_is_refused(nodule_api, tmp_path):
    run = served_run(nodule_api)
    patches = pd.read_csv(run.artifacts["patch_predictions_path"], dtype={"patch_id": str})
    patches["prob"] = (patches["prob"] + 0.05).clip(upper=1)
    tampered = tmp_path / "patches.csv"
    patches.to_csv(tampered, index=False)
    artifacts = {**run.artifacts, "patch_predictions_path": str(tampered)}
    with pytest.raises(ValueError, match="does not reproduce"):
        nodule_model(replace(run, artifacts=artifacts))


def test_without_its_patches_the_model_is_served_unverified(nodule_api, tmp_path):
    run = served_run(nodule_api)
    folder = tmp_path / "patches"
    folder.mkdir()
    (folder / SETTINGS_FILE).write_text(yaml.safe_dump({**PATCH_SETTINGS, "dtype": "float16"}))
    data = {**run.config["data"], "patches_dir": str(folder)}
    model = nodule_model(replace(run, config={**run.config, "data": data}))
    try:
        assert not model.verified and "patch files" in model.note
    finally:
        model.close()


def test_runs_it_cannot_serve_are_refused_before_starting_a_worker(nodule_api, tmp_path):
    run = served_run(nodule_api)
    with pytest.raises(ValueError, match="not a nodule malignancy run"):
        nodule_model(replace(run, artifacts={**run.artifacts, "task": "nodule"}))
    with pytest.raises(ValueError, match="2D baseline"):
        nodule_model(replace(run, artifacts={**run.artifacts, "dims": 2}))
    data = {**run.config["data"], "patches_dir": str(tmp_path)}
    with pytest.raises(FileNotFoundError, match="Patch settings"):
        nodule_model(replace(run, config={**run.config, "data": data}))


# --- /api CT jobs on the real nodule model -------------------------------------------


def upload_job(client, files, centres=CENTRES, code="NODULE-1"):
    nodules = [dict(zip("xyz", c, strict=True)) for c in centres]
    data = {"patient_code": code, "nodules": json.dumps(nodules)}
    return client.post("/api/ct/upload", files=files, data=data)


def test_a_ct_job_scores_each_nodule_as_the_direct_endpoint(nodule_api):
    client, cfg, result, scans = nodule_api
    r = upload_job(client, mhd_files(scans))
    assert r.status_code == 202, r.text
    job = client.get(r.json()["status_url"]).json()
    assert job["status"] == "done" and job["progress"] == 1, job
    direct = [n["probability"] for n in post(client, mhd_files(scans)).json()["nodules"]]
    expected = expected_probabilities(cfg, result, make_scan(), CENTRES)
    probs = [n["malignancy_prob"] for n in job["nodules"]]
    assert probs == pytest.approx(direct, abs=1e-5)
    assert probs == pytest.approx(expected, abs=1e-5)
    assert job["patient_ct_score"] == pytest.approx(max(probs))
    assert [[n["x"], n["y"], n["z"]] for n in job["nodules"]] == CENTRES
    assert job["run"] == result.run_dir.name and job["stage"] == "ctnodule"


@pytest.mark.parametrize("plane", ["axial", "coronal", "sagittal"])
def test_ct_job_slices_are_the_patch_the_model_saw(nodule_api, plane):
    client, cfg, _, scans = nodule_api
    url = upload_job(client, mhd_files(scans)).json()["status_url"]
    body = client.get(f"{url}/slices", params={"nodule": 1, "plane": plane, "scale": 2}).json()
    crop = cfg["augment"]["crop"]
    assert body["n_slices"] == crop and body["centre_index"] == crop // 2
    assert (body["width"], body["height"]) == (2 * crop, 2 * crop)
    assert body["voxel_mm"] == PATCH_SETTINGS["spacing_mm"]
    centre = body["slices"][body["centre_index"]]
    gray = np.asarray(Image.open(io.BytesIO(base64.b64decode(centre))))
    assert gray.shape == (2 * crop, 2 * crop)
    middle = gray[crop - 2 : crop + 2, crop - 2 : crop + 2]
    assert middle.mean() > gray[:4, :4].mean()  # the blob is brighter than the air around
    alphas = [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(h))))[..., 3].max()
        for h in body["heatmaps"]
    ]
    assert max(alphas) == 255  # the Grad-CAM map is scaled to a maximum of 1


def test_the_job_reports_progress_from_the_worker(nodule_api, tmp_path):
    client, _, _, scans = nodule_api
    model = client.app.state.models.get("ctnodule")
    seen = []
    out = model.analyse_path(scans / "scan.mha", CENTRES, on_progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) == 2 + len(CENTRES)
    assert out["probability"] == max(n["probability"] for n in out["nodules"])
    assert out["feature_map_grid"] == model.worker.info["feature_map_grid"]
    assert all(n["patch"].dtype == np.float16 for n in out["nodules"])
    assert all(n["cam"].min() >= 0 and n["cam"].max() <= 1 for n in out["nodules"])


def test_a_ct_job_with_a_centre_outside_the_scan_fails_with_the_reason(nodule_api):
    client, _, _, scans = nodule_api
    url = upload_job(client, mhd_files(scans), [[999.0, 0.0, 0.0]]).json()["status_url"]
    job = client.get(url).json()
    assert job["status"] == "failed" and job["error"].startswith("Nodule 1 is outside the scan")
    assert client.app.state.models.get("ctnodule").worker.alive
