import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

from lungrisk.ct.cohort import (
    FAILURES_FILE,
    PROCESSED_MANIFEST,
    SETTINGS_FILE,
    check_preprocess_config,
    preprocess_cohort,
)
from lungrisk.ct.preprocess import preprocess_scan

# Arbitrary window for synthetic test scans only; not a recommendation for real data.
TEST_WINDOW = [-1000, 400]
LUNG_HU, BODY_HU = -800, 0


def fake_segmenter(image):
    """Stands in for lungmask: everything below -500 HU is 'lung'."""
    return (sitk.GetArrayFromImage(image) < -500).astype(np.uint8)


def make_scan(lung_box=(slice(10, 30), slice(10, 40), slice(15, 45))):
    arr = np.full((40, 50, 90), BODY_HU, dtype=np.int16)  # (z, y, x)
    arr[lung_box] = LUNG_HU
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.8, 0.8, 1.5))
    return img


def pcfg(**overrides):
    base = {
        "hu_window": TEST_WINDOW,
        "target_spacing_mm": [1.5, 1.5, 1.5],
        "lung_mask": True,
        "crop_margin_vox": 1,
        "mask_outside_lungs": False,
        "keep_aspect": True,
        "output_shape": [16, 16, 16],
    }
    return {**base, **overrides}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"hu_window": [None, None]}, "cite"),
        ({"hu_window": None}, "cite"),
        ({"hu_window": [400, -1000]}, "low < high"),
        ({"target_spacing_mm": [1, 1]}, "target_spacing_mm"),
        ({"output_shape": [16, 16]}, "output_shape"),
    ],
)
def test_check_preprocess_config_rejects(overrides, match):
    with pytest.raises(ValueError, match=match):
        check_preprocess_config(pcfg(**overrides))


def test_preprocess_scan_output_contract():
    out = preprocess_scan(make_scan(), pcfg(), segmenter=fake_segmenter)
    assert out.shape == (16, 16, 16)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_mask_outside_lungs_removes_body():
    lung_level = (LUNG_HU - TEST_WINDOW[0]) / (TEST_WINDOW[1] - TEST_WINDOW[0])
    body_level = (BODY_HU - TEST_WINDOW[0]) / (TEST_WINDOW[1] - TEST_WINDOW[0])
    plain = preprocess_scan(make_scan(), pcfg(), segmenter=fake_segmenter)
    masked = preprocess_scan(make_scan(), pcfg(mask_outside_lungs=True), segmenter=fake_segmenter)
    midpoint = (lung_level + body_level) / 2
    assert (plain > midpoint).any()  # the crop margin keeps some body voxels
    # Masked: no body-like voxel is left. (Boundary voxels can sit a little above the lung
    # level: linear resampling blends lung and body HU at the edge, i.e. partial volume.)
    assert not (masked > midpoint).any()


def test_crop_follows_the_lungs():
    """Same lungs at a different position in the scan -> same output after cropping.

    The shift must land on the 1.5 mm resampling grid, or partial-volume blending at the
    edges differs: z by 5 voxels (1.5 mm spacing), x by 30 voxels (0.8 mm -> 24 mm).
    """
    a = preprocess_scan(make_scan(), pcfg(), segmenter=fake_segmenter)
    shifted = (slice(5, 25), slice(10, 40), slice(45, 75))
    b = preprocess_scan(make_scan(shifted), pcfg(), segmenter=fake_segmenter)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_without_lung_mask_needs_no_segmenter():
    out = preprocess_scan(make_scan(), pcfg(lung_mask=False), segmenter=None)
    assert out.shape == (16, 16, 16)


@pytest.mark.parametrize(
    ("segmenter", "match"),
    [
        (None, "no segmenter"),
        (lambda img: np.zeros((2, 2, 2), dtype=np.uint8), "segmenter returned"),
        (lambda img: np.zeros(img.GetSize()[::-1], dtype=np.uint8), "empty"),
    ],
)
def test_preprocess_scan_segmenter_errors(segmenter, match):
    with pytest.raises(ValueError, match=match):
        preprocess_scan(make_scan(), pcfg(), segmenter=segmenter)


def cohort_cfg(tmp_path, manifest_rows):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(raw / "manifest.csv", index=False)
    return {
        "data": {
            "patient_col": "patient_id",
            "label_col": "label",
            "path_col": "ct_path",
            "ct_manifest": str(raw / "manifest.csv"),
            "processed_dir": str(tmp_path / "processed"),
        },
        "preprocess": pcfg(),
    }


def test_preprocess_cohort_writes_cache_and_records_failures(tmp_path):
    (tmp_path / "raw" / "scans").mkdir(parents=True)
    rows = []
    for i in range(3):
        sitk.WriteImage(make_scan(), str(tmp_path / "raw" / "scans" / f"s{i}.mha"))
        rows.append({"patient_id": f"P{i}", "label": i % 2, "ct_path": f"scans/s{i}.mha"})
    rows.append({"patient_id": "P9", "label": 0, "ct_path": "scans/missing.mha"})
    cfg = cohort_cfg(tmp_path, rows)

    processed = preprocess_cohort(cfg, segmenter=fake_segmenter)

    out = tmp_path / "processed"
    assert processed["patient_id"].tolist() == ["P0", "P1", "P2"]
    manifest = pd.read_csv(out / PROCESSED_MANIFEST)
    assert list(manifest.columns) == ["patient_id", "label", "volume_path", "key"]
    assert len(manifest) == 3 and manifest["key"].is_unique
    failures = pd.read_csv(out / FAILURES_FILE)
    assert failures["patient_id"].tolist() == ["P9"]
    assert "FileNotFoundError" in failures["error"].iloc[0]
    assert yaml.safe_load((out / SETTINGS_FILE).read_text()) == cfg["preprocess"]
    for path in processed["volume_path"]:
        assert np.load(path).shape == (16, 16, 16)


def test_preprocess_cohort_all_failed(tmp_path):
    cfg = cohort_cfg(tmp_path, [{"patient_id": "P0", "label": 1, "ct_path": "nope.mha"}])
    with pytest.raises(RuntimeError, match="All 1 scans failed"):
        preprocess_cohort(cfg, segmenter=fake_segmenter)


def test_preprocess_cohort_validates_manifest_before_work(tmp_path):
    rows = [
        {"patient_id": "P0", "label": 1, "ct_path": "a.mha"},
        {"patient_id": "P0", "label": 1, "ct_path": "b.mha"},
    ]
    with pytest.raises(ValueError, match="one row per patient"):
        preprocess_cohort(cohort_cfg(tmp_path, rows), segmenter=fake_segmenter)
    cfg = cohort_cfg(tmp_path, rows)
    cfg["preprocess"]["hu_window"] = [None, None]
    with pytest.raises(ValueError, match="cite"):
        preprocess_cohort(cfg, segmenter=fake_segmenter)


def test_missing_manifest(tmp_path):
    cfg = cohort_cfg(tmp_path, [])
    cfg["data"]["ct_manifest"] = str(tmp_path / "none.csv")
    with pytest.raises(FileNotFoundError, match="ct_manifest"):
        preprocess_cohort(cfg, segmenter=fake_segmenter)
