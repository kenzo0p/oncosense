"""Patch and Grad-CAM slices as PNG images (lungrisk.serving.slices); synthetic arrays."""

import io

import numpy as np
import pytest
from PIL import Image

from lungrisk.explain.nodules import orthogonal_slices
from lungrisk.serving.slices import (
    PLANES,
    gray_png,
    heatmap_png,
    plane_slices,
    slice_pngs,
)


def volume(shape=(3, 4, 5)) -> np.ndarray:
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / np.prod(shape)


def decode(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)))


@pytest.mark.parametrize(
    ("plane", "shape"), [("axial", (3, 4, 5)), ("coronal", (4, 3, 5)), ("sagittal", (5, 3, 4))]
)
def test_plane_slices_follow_the_plane_and_put_the_first_row_at_the_bottom(plane, shape):
    vol = volume()
    stack = plane_slices(vol, plane)
    assert stack.shape == shape
    centre = orthogonal_slices(vol)[plane]  # the slices of the Grad-CAM figures
    assert np.array_equal(stack[stack.shape[0] // 2], centre[::-1])


def test_plane_slices_do_not_modify_or_share_the_volume():
    vol = volume()
    snapshot = vol.copy()
    stack = plane_slices(vol, "coronal")
    stack[...] = -1
    assert np.array_equal(vol, snapshot)


@pytest.mark.parametrize(
    ("bad", "match"),
    [(np.zeros((3, 3)), "3-D"), (np.zeros((0, 3, 3)), "non-empty"), (np.zeros((2, 2, 2)), None)],
)
def test_plane_slices_errors(bad, match):
    if match is None:
        with pytest.raises(ValueError, match="plane"):
            plane_slices(bad, "oblique")
    else:
        with pytest.raises(ValueError, match=match):
            plane_slices(bad, "axial")


def test_gray_png_scales_0_1_to_0_255_and_cleans_bad_values():
    img = np.array([[0.0, 0.5, 1.0], [np.nan, -3.0, 7.0]], dtype=np.float32)
    snapshot = img.copy()
    pixels = decode(gray_png(img))
    assert pixels.tolist() == [[0, 128, 255], [0, 0, 255]]
    assert np.array_equal(img, snapshot, equal_nan=True)


def test_scale_repeats_each_pixel():
    pixels = decode(gray_png(np.array([[0.0, 1.0]]), scale=3))
    assert pixels.shape == (3, 6)
    assert (pixels[:, :3] == 0).all() and (pixels[:, 3:] == 255).all()
    for bad in (0, 9, 2.0, True):
        with pytest.raises(ValueError, match="scale"):
            gray_png(np.zeros((2, 2)), scale=bad)


def test_heatmap_png_alpha_is_the_map():
    heat = np.array([[0.0, 0.25], [1.0, np.nan]])
    rgba = decode(heatmap_png(heat))
    assert rgba.shape == (2, 2, 4)
    assert rgba[..., 3].tolist() == [[0, 64], [255, 0]]
    assert rgba[1, 0, 0] > rgba[0, 1, 0]  # inferno gets brighter towards 1


def test_images_must_be_2d_and_non_empty():
    for bad in (np.zeros(3), np.zeros((0, 2)), np.zeros((2, 2, 2))):
        with pytest.raises(ValueError, match="2-D"):
            gray_png(bad)
        with pytest.raises(ValueError, match="2-D"):
            heatmap_png(bad)


@pytest.mark.parametrize("plane", PLANES)
def test_slice_pngs_give_one_slice_and_one_heatmap_of_the_same_size_per_index(plane):
    patch, cam = volume(), volume()[::-1].copy()
    slices, heats = slice_pngs(patch, cam, plane, scale=2)
    n = plane_slices(patch, plane).shape[0]
    assert len(slices) == len(heats) == n
    for s, h in zip(slices, heats, strict=True):
        assert decode(s).shape == decode(h).shape[:2]
    with pytest.raises(ValueError, match="same shape"):
        slice_pngs(patch, cam[:, :, :2], plane)
