"""De-identification before caching (lungrisk.ct.deid and its use in the pipeline).

All patient attributes here are made up for the test."""

import json

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import make_chest_phantom, write_dicom_series

from lungrisk.ct.cache import SCANS_DIR
from lungrisk.ct.deid import (
    DeidentificationError,
    check_no_identifiers,
    source_identifiers,
    strip_metadata,
)
from lungrisk.ct.preprocess import ScanJob, preprocess_ct, run_preprocessing

FAKE_PATIENT = {
    "0010|0010": "TESTPERSON^ALEXANDRA",
    "0010|0020": "MRN-778899",
    "0010|0030": "19470315",
    "0008|0050": "ACC5566",
}
PCFG = {
    "hu_window": [-1000, 400],
    "target_spacing_mm": [1.0, 1.0, 1.0],
    "lung_mask": True,
    "lung_mask_method": "threshold",
    "crop_margin_mm": 10,
    "keep_aspect": True,
    "output_shape": [16, 16, 16],
    "cache_dtype": "float16",
}


def tagged_image():
    image, _ = make_chest_phantom()
    for tag, value in {**FAKE_PATIENT, "0008|0060": "CT", "0010|0040": "F"}.items():
        image.SetMetaData(tag, value)
    return image


def test_strip_metadata_removes_every_key_without_touching_the_input():
    image = tagged_image()
    stripped, n_patient = strip_metadata(image)
    assert stripped.GetMetaDataKeys() == ()
    assert n_patient == 4  # 0010|0010, 0010|0020, 0010|0030, 0010|0040
    assert image.GetMetaData("0010|0010") == FAKE_PATIENT["0010|0010"]  # input kept
    np.testing.assert_array_equal(sitk.GetArrayFromImage(stripped), sitk.GetArrayFromImage(image))
    assert stripped.GetSpacing() == image.GetSpacing()
    assert stripped.GetOrigin() == image.GetOrigin()


@pytest.mark.parametrize("n_keys", [1, 2, 3])
def test_strip_metadata_never_erases_from_the_input(n_keys):
    """sitk.Image(image) shares the metadata dictionary; erasing from such a copy used
    to empty the caller's image too."""
    image, _ = make_chest_phantom(size_xyz=(16, 16, 4))
    tags = dict(list({**FAKE_PATIENT, "0008|0060": "CT"}.items())[:n_keys])
    for tag, value in tags.items():
        image.SetMetaData(tag, value)
    stripped, _ = strip_metadata(image)
    assert set(image.GetMetaDataKeys()) == set(tags) and stripped.GetMetaDataKeys() == ()
    assert stripped.GetPixelID() == image.GetPixelID()
    assert stripped.GetDirection() == image.GetDirection()


def test_strip_metadata_rejects_vector_images():
    with pytest.raises(ValueError, match="single-channel"):
        strip_metadata(sitk.Image([4, 4, 4], sitk.sitkVectorFloat32, 3))


def test_preprocess_ct_strips_and_reports_the_tags():
    scan = preprocess_ct(tagged_image(), PCFG)
    assert scan.meta["deidentification"] == {"metadata_removed": True, "patient_tags_removed": 4}
    text = json.dumps(scan.meta)
    assert all(v not in text for v in FAKE_PATIENT.values())


def test_source_identifiers_reads_dicom_patient_attributes(tmp_path):
    image, _ = make_chest_phantom(size_xyz=(32, 28, 4))
    write_dicom_series(image, tmp_path / "series", extra_tags=FAKE_PATIENT)
    found = source_identifiers(tmp_path / "series")
    assert found == {
        "PatientName": "TESTPERSON^ALEXANDRA",
        "PatientID": "MRN-778899",
        "PatientBirthDate": "19470315",
        "AccessionNumber": "ACC5566",
    }
    sitk.WriteImage(image, str(tmp_path / "scan.mha"))
    assert source_identifiers(tmp_path / "scan.mha") == {}
    assert source_identifiers(tmp_path / "missing") == {}


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ('{"note": "MRN-778899"}', "PatientID"),
        ('{"name": "ALEXANDRA"}', "PatientName"),  # one part of a DICOM person name
        ("scans/19470315.npy", "PatientBirthDate"),
    ],
)
def test_check_no_identifiers_names_the_attribute_not_the_value(text, leaked):
    ids = {
        "PatientName": "TESTPERSON^ALEXANDRA",
        "PatientID": "MRN-778899",
        "PatientBirthDate": "19470315",
    }
    with pytest.raises(DeidentificationError) as exc:
        check_no_identifiers([text], ids)
    assert leaked in str(exc.value)
    assert all(v not in str(exc.value) for v in ("MRN-778899", "ALEXANDRA", "19470315"))


def test_short_values_only_match_whole_tokens():
    check_no_identifiers(['{"size": [512, 512, 120]}'], {"PatientID": "12"})
    with pytest.raises(DeidentificationError):
        check_no_identifiers(['{"id": "12"}'], {"PatientID": "12"})
    check_no_identifiers(["anything"], {})


def test_dicom_series_is_cached_without_patient_values(tmp_path):
    image, _ = make_chest_phantom()
    write_dicom_series(image, tmp_path / "in" / "series", extra_tags=FAKE_PATIENT)
    out = tmp_path / "cache"
    results = run_preprocessing([ScanJob("s1", str(tmp_path / "in" / "series"))], out, PCFG)
    assert results["status"].tolist() == ["processed"]
    files = list((out / SCANS_DIR).iterdir())
    assert {f.suffix for f in files} == {".npy", ".json"}
    text = "".join(f.read_text() for f in files if f.suffix == ".json")
    names = " ".join(f.name for f in files)
    for value in [*FAKE_PATIENT.values(), "TESTPERSON", "ALEXANDRA"]:
        assert value not in text and value not in names
    for f in files:
        if f.suffix == ".npy":
            assert np.load(f).dtype in (np.float16, np.float32, np.uint8)  # plain arrays


def test_a_leak_is_refused_and_nothing_is_written(tmp_path):
    """A patient attribute equal to text the sidecar would contain blocks the scan."""
    image, _ = make_chest_phantom()
    write_dicom_series(image, tmp_path / "in" / "series", extra_tags={"0010|0020": "threshold"})
    out = tmp_path / "cache"
    results = run_preprocessing([ScanJob("s1", str(tmp_path / "in" / "series"))], out, PCFG)
    assert results["status"].tolist() == ["failed"]
    assert "DeidentificationError" in results["error"].iloc[0]
    assert "PatientID" in results["error"].iloc[0]
    assert not (out / SCANS_DIR).exists() or not any((out / SCANS_DIR).iterdir())
