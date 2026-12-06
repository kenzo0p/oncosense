import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from lungrisk.ct.io import read_ct, to_array  # noqa: E402
from lungrisk.ct.preprocess import HU_AIR, resample_to_spacing, window_and_scale  # noqa: E402


def test_window_and_scale_clips_and_rescales():
    vol = np.array([-2000, -1000, -300, 400, 3000], dtype=np.int16)
    out = window_and_scale(vol, -1000, 400)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.0, 0.0, 700 / 1400, 1.0, 1.0], rtol=1e-6)
    assert vol[0] == -2000  # input not modified


@pytest.mark.parametrize(("lo", "hi"), [(400, -1000), (0, 0), (None, 400)])
def test_window_and_scale_rejects_bad_window(lo, hi):
    with pytest.raises(ValueError):
        window_and_scale(np.zeros(3), lo, hi)


def make_image(size=(20, 10, 8), spacing=(0.5, 1.0, 2.5)):
    arr = np.full(size[::-1], -500, dtype=np.int16)  # numpy order is (z, y, x)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin((10.0, -5.0, 3.0))
    return img


def test_resample_preserves_extent_and_geometry():
    img = make_image()
    out = resample_to_spacing(img, (1.0, 1.0, 1.0))
    assert out.GetSpacing() == (1.0, 1.0, 1.0)
    assert out.GetSize() == (10, 10, 20)  # 20*0.5, 10*1.0, 8*2.5
    assert out.GetOrigin() == img.GetOrigin()
    assert out.GetDirection() == img.GetDirection()
    assert out.GetPixelID() == img.GetPixelID()
    arr = to_array(out)
    assert arr.shape == (20, 10, 10)
    assert set(np.unique(arr)) <= {-500, int(HU_AIR)}


def test_resample_mask_nearest_keeps_labels():
    labels = np.random.default_rng(0).integers(0, 3, (6, 6, 6)).astype(np.uint8)
    mask = sitk.GetImageFromArray(labels)
    mask.SetSpacing((2.0, 2.0, 2.0))
    out = resample_to_spacing(mask, (1.0, 1.0, 1.0), interpolator="nearest", default_value=0)
    assert set(np.unique(to_array(out))) <= {0, 1, 2}


def test_resample_rejects_bad_spacing():
    with pytest.raises(ValueError):
        resample_to_spacing(make_image(), (1.0, 1.0))
    with pytest.raises(ValueError):
        resample_to_spacing(make_image(), (1.0, 0.0, 1.0))


def test_read_ct_roundtrip(tmp_path):
    img = make_image()
    path = tmp_path / "scan.mha"
    sitk.WriteImage(img, str(path))
    back = read_ct(path)
    assert back.GetSpacing() == img.GetSpacing()
    np.testing.assert_array_equal(to_array(back), to_array(img))


def test_read_ct_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_ct(tmp_path / "nope.mha")
    with pytest.raises(FileNotFoundError):
        read_ct(tmp_path)  # empty folder: no DICOM series
