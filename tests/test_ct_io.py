"""Scan files of the public datasets: LUNA16/LUNA25 indexes and NLST DICOM series.

Synthetic images only (written to tmp_path); never reads data/.
"""

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import write_dicom_series

from lungrisk.common.coordinates import ImageGeometry
from lungrisk.ct.io import (
    dicom_series,
    dicom_series_info,
    find_dicom_folders,
    load_scan,
    read_ct,
    read_dicom_series,
    read_geometries,
    read_geometry,
    scan_index,
    scan_stem,
)

SPACING = (0.7, 0.7, 2.5)
ORIGIN = (-120.0, -80.0, 30.0)


def make_image(value: int = 0, size=(12, 10, 6)) -> sitk.Image:
    arr = np.arange(np.prod(size[::-1]), dtype=np.int16).reshape(size[::-1]) + value
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(SPACING)
    img.SetOrigin(ORIGIN)
    return img


def write(path, image=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image or make_image(), str(path))
    return path


# --- scan files ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "stem"),
    [
        ("a.nii.gz", "a"),
        ("B.NII.GZ", "B"),
        ("1.2.840.113654.mhd", "1.2.840.113654"),
        ("x.MHA", "x"),
        ("y.nrrd", "y"),
        ("notes.txt", "notes"),
    ],
)
def test_scan_stem(name, stem):
    assert scan_stem(name) == stem


def test_scan_index_searches_subfolders_and_skips_raw_files(tmp_path):
    a = write(tmp_path / "subset0" / "1.3.6.1.4.1.1.mhd")
    b = write(tmp_path / "subset1" / "1.3.6.1.4.1.2.mhd")
    c = write(tmp_path / "other" / "SCAN.mha").rename(tmp_path / "other" / "SCAN.MHA")
    (tmp_path / "subset1" / "readme.txt").write_text("not a scan")
    assert {p.suffix for p in tmp_path.rglob("*")} >= {".raw", ".txt"}  # .raw written by ITK
    assert scan_index(tmp_path) == {"1.3.6.1.4.1.1": a, "1.3.6.1.4.1.2": b, "SCAN": c}
    assert scan_index(tmp_path, suffixes=(".mhd",)) == {"1.3.6.1.4.1.1": a, "1.3.6.1.4.1.2": b}


def test_scan_index_refuses_the_same_scan_twice(tmp_path):
    write(tmp_path / "subset0" / "1.2.3.mhd")
    write(tmp_path / "subset4" / "1.2.3.mhd")
    with pytest.raises(ValueError, match="found twice"):
        scan_index(tmp_path)


def test_scan_index_of_a_missing_or_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_index(tmp_path / "nope")
    assert scan_index(tmp_path) == {}


def test_load_scan(tmp_path):
    image = make_image(value=5)
    index = {"1.2.3": write(tmp_path / "1.2.3.mha", image)}
    back = load_scan(index, "1.2.3")
    np.testing.assert_array_equal(sitk.GetArrayFromImage(back), sitk.GetArrayFromImage(image))
    with pytest.raises(KeyError, match="No scan file"):
        load_scan(index, "9.9.9")


def test_read_geometry_from_the_header(tmp_path):
    image = make_image()
    image.SetDirection((-1, 0, 0, 0, 0, 1, 0, 1, 0))
    path = write(tmp_path / "scan.mhd", image)
    assert read_geometry(path) == ImageGeometry.from_image(image)
    assert read_geometry(path).size == (12, 10, 6)
    with pytest.raises(FileNotFoundError):
        read_geometry(tmp_path / "missing.mhd")


def test_read_geometries_records_failures_and_limits(tmp_path):
    good = write(tmp_path / "a.mha")
    bad = tmp_path / "b.mha"
    bad.write_bytes(b"not an image")
    geometries, failures = read_geometries({"a": good, "b": bad})
    assert set(geometries) == {"a"} and set(failures) == {"b"}
    geometries, failures = read_geometries({"b": bad, "a": good}, limit=1)
    assert set(geometries) == {"a"} and failures == {}  # first ID in sorted order


# --- DICOM series (NLST from TCIA) ---------------------------------------------------


def test_read_dicom_series_matches_the_written_volume(tmp_path):
    image = make_image()
    write_dicom_series(image, tmp_path / "series")
    for back in (read_dicom_series(tmp_path / "series"), read_ct(tmp_path / "series")):
        assert back.GetSize() == image.GetSize()
        np.testing.assert_allclose(back.GetSpacing(), SPACING, atol=1e-4)
        np.testing.assert_allclose(back.GetOrigin(), ORIGIN, atol=1e-4)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(back), sitk.GetArrayFromImage(image))


def test_two_series_in_one_folder_need_a_series_uid(tmp_path):
    folder = tmp_path / "study"
    write_dicom_series(make_image(value=0), folder, series_uid="1.2.826.0.1.3680043.2.1125.9.1")
    write_dicom_series(make_image(value=100), folder, series_uid="1.2.826.0.1.3680043.2.1125.9.2")
    assert set(dicom_series(folder)) == {
        "1.2.826.0.1.3680043.2.1125.9.1",
        "1.2.826.0.1.3680043.2.1125.9.2",
    }
    with pytest.raises(ValueError, match="holds 2 DICOM series"):
        read_dicom_series(folder)
    second = read_dicom_series(folder, series_uid="1.2.826.0.1.3680043.2.1125.9.2")
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(second), sitk.GetArrayFromImage(make_image(value=100))
    )
    with pytest.raises(KeyError, match="not in"):
        read_dicom_series(folder, series_uid="1.2.3")


def test_dicom_folder_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        read_dicom_series(tmp_path / "nope")
    (tmp_path / "x.dcm").write_bytes(b"not dicom")
    with pytest.raises(FileNotFoundError, match="No DICOM series"):
        read_dicom_series(tmp_path)


def test_dicom_series_info_separates_thickness_from_spacing(tmp_path):
    # Overlapping reconstruction: 3 mm thick slices every 2.5 mm.
    write_dicom_series(make_image(), tmp_path / "s", thickness=3.0)
    info = dicom_series_info(tmp_path / "s")
    assert info["series_uid"] == "1.2.826.0.1.3680043.2.1125.1.2"
    assert info["n_slices"] == 6
    assert info["slice_thickness_mm"] == pytest.approx(3.0)
    assert info["slice_spacing_mm"] == pytest.approx(2.5)
    assert info["pixel_spacing_mm"] == pytest.approx([0.7, 0.7])
    assert not {"PatientID", "patient_id"} & set(info)  # technical facts only


def test_find_dicom_folders_walks_the_tcia_layout(tmp_path):
    for patient in ("P2", "P1"):
        write_dicom_series(make_image(size=(4, 4, 2)), tmp_path / patient / "study" / "series")
    (tmp_path / "P3" / "study").mkdir(parents=True)
    (tmp_path / "P3" / "study" / "notes.txt").write_text("no dicom")
    found = list(find_dicom_folders(tmp_path))
    assert [f.relative_to(tmp_path).parts[0] for f in found] == ["P1", "P2"]
    assert len(list(find_dicom_folders(tmp_path, limit=1))) == 1
    with pytest.raises(FileNotFoundError):
        list(find_dicom_folders(tmp_path / "nope"))
