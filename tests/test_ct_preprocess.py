import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from lungrisk.ct.io import read_ct, to_array  # noqa: E402
from lungrisk.ct.preprocess import (  # noqa: E402
    HU_AIR,
    crop_to_mask,
    fill_outside_mask,
    mask_bbox,
    pad_to_cube,
    resample_to_spacing,
    resize_volume,
    window_and_scale,
)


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


def box_mask(shape=(10, 12, 14), box=(slice(2, 5), slice(3, 9), slice(4, 6))):
    mask = np.zeros(shape, dtype=bool)
    mask[box] = True
    return mask


def test_mask_bbox_with_margin_and_clipping():
    mask = box_mask()
    assert mask_bbox(mask) == (slice(2, 5), slice(3, 9), slice(4, 6))
    assert mask_bbox(mask, margin=1) == (slice(1, 6), slice(2, 10), slice(3, 7))
    assert mask_bbox(mask, margin=50) == (slice(0, 10), slice(0, 12), slice(0, 14))


def test_mask_bbox_rejects_empty_and_negative_margin():
    with pytest.raises(ValueError, match="empty"):
        mask_bbox(np.zeros((3, 3, 3), dtype=bool))
    with pytest.raises(ValueError, match="margin"):
        mask_bbox(box_mask(), margin=-1)


def test_crop_to_mask_returns_copies():
    mask = box_mask()
    volume = np.arange(mask.size, dtype=np.float32).reshape(mask.shape)
    cropped, cropped_mask = crop_to_mask(volume, mask, margin=1)
    assert cropped.shape == cropped_mask.shape == (5, 8, 4)
    assert cropped_mask.sum() == mask.sum()  # no lung voxel lost
    assert cropped[0, 0, 0] == volume[1, 2, 3]
    cropped[...] = -1
    assert volume.min() == 0  # original untouched
    with pytest.raises(ValueError, match="shapes differ"):
        crop_to_mask(volume, mask[:-1])


def test_fill_outside_mask():
    mask = box_mask()
    volume = np.full(mask.shape, 5.0, dtype=np.float32)
    out = fill_outside_mask(volume, mask, -1.0)
    assert out.dtype == np.float32
    assert (out[mask] == 5.0).all()
    assert (out[~mask] == -1.0).all()
    assert (volume == 5.0).all()


def test_pad_to_cube_centres_content():
    volume = np.ones((2, 4, 3), dtype=np.float32)
    out = pad_to_cube(volume, 0.0)
    assert out.shape == (4, 4, 4)
    assert out.sum() == volume.sum()
    assert out[1:3, :, 0:3].sum() == volume.sum()  # z padded 1+1, x padded 0+1 (odd at end)


@pytest.mark.parametrize("shape", [(4, 4, 4), (16, 20, 8), (7, 7, 7)])
def test_resize_volume_exact_shape_and_range(shape):
    volume = np.random.default_rng(0).random((10, 12, 14)).astype(np.float32)
    out = resize_volume(volume, shape)
    assert out.shape == shape
    assert out.dtype == np.float32
    assert volume.min() - 1e-6 <= out.min() and out.max() <= volume.max() + 1e-6


def test_resize_volume_preserves_constant_and_mean_when_downsampling():
    np.testing.assert_allclose(resize_volume(np.full((8, 8, 8), 0.25), (3, 5, 2)), 0.25)
    volume = np.random.default_rng(1).random((8, 8, 8)).astype(np.float32)
    assert resize_volume(volume, (4, 4, 4)).mean() == pytest.approx(volume.mean(), rel=1e-5)


def test_resize_volume_rejects_bad_input():
    with pytest.raises(ValueError):
        resize_volume(np.zeros((4, 4)), (2, 2, 2))
    with pytest.raises(ValueError):
        resize_volume(np.zeros((4, 4, 4)), (2, 0, 2))
