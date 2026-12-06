"""Threshold + connected-components lung segmentation (the lungmask fallback), on
synthetic phantoms only."""

import numpy as np
import pytest
import SimpleITK as sitk
from conftest import PHANTOM_HU, make_chest_phantom
from scipy import ndimage

from lungrisk.ct.preprocess import HU_AIR
from lungrisk.ct.segment import intermeans_threshold, threshold_lung_mask


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def test_intermeans_threshold_splits_two_classes():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-900, 30, 5000), rng.normal(30, 30, 15000)])
    before = values.copy()
    t = intermeans_threshold(values)
    assert -700 < t < -100  # between the two classes, whatever their sizes
    np.testing.assert_array_equal(values, before)
    # fixed point: the mean of the two class means
    lo, hi = values[values <= t].mean(), values[values > t].mean()
    assert t == pytest.approx((lo + hi) / 2, abs=1.0)


@pytest.mark.parametrize("values", [np.full(10, -1000.0), np.array([]), np.array([np.nan])])
def test_intermeans_threshold_needs_two_levels(values):
    with pytest.raises(ValueError):
        intermeans_threshold(values)


def test_threshold_mask_finds_the_lungs():
    image, info = make_chest_phantom()
    before = sitk.GetArrayFromImage(image).copy()
    mask = threshold_lung_mask(image, floor_hu=HU_AIR)
    assert mask.dtype == np.uint8 and mask.shape == info["lungs"].shape
    assert set(np.unique(mask)) == {0, 1}
    assert dice(mask, info["lungs"]) > 0.98
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), before)  # not modified


def test_threshold_mask_drops_outside_air_and_padding_and_fills_vessels():
    image, info = make_chest_phantom()
    arr = sitk.GetArrayFromImage(image)
    mask = threshold_lung_mask(image, floor_hu=HU_AIR).astype(bool)
    outside = arr < (PHANTOM_HU["outside"] + PHANTOM_HU["lung"]) / 2
    assert not (mask & outside).any()  # air around the body and padding are excluded
    # Bright voxels (vessels, nodule) enclosed by lung in their axial slice are filled.
    # (On the lung boundary they are not holes, so they can stay outside the mask.)
    in_plane = np.zeros((3, 3, 3), dtype=bool)
    in_plane[1] = ndimage.generate_binary_structure(2, 1)
    interior = ndimage.binary_erosion(info["lungs"], in_plane, iterations=2)
    vessels = interior & (arr > -200)
    assert vessels.sum() > 50 and mask[vessels].all()


def test_threshold_mask_with_no_lungs_is_empty():
    arr = np.full((8, 20, 20), PHANTOM_HU["outside"], dtype=np.int16)
    arr[:, 4:16, 4:16] = PHANTOM_HU["body"]  # a body with no air inside
    assert threshold_lung_mask(sitk.GetImageFromArray(arr), floor_hu=HU_AIR).sum() == 0


def test_threshold_mask_rejects_2d():
    with pytest.raises(ValueError, match="3D"):
        threshold_lung_mask(sitk.GetImageFromArray(np.zeros((5, 5), np.int16)), floor_hu=HU_AIR)
