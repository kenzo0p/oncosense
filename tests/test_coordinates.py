"""World <-> voxel conversion on synthetic images with a known origin, spacing, direction."""

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from lungrisk.common.coordinates import (
    INSIDE_COL,
    ImageGeometry,
    add_voxel_coordinates,
    to_array_index,
    voxel_to_world,
    world_to_voxel,
)

ORIGIN = (-100.0, -50.0, 20.0)
SPACING = (0.7, 0.8, 2.5)
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
# x flipped, y and z swapped: a non-trivial (but orthonormal) orientation
ROTATED = (-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)


def image(direction=IDENTITY, size=(40, 30, 20)):
    img = sitk.Image(size, sitk.sitkInt16)
    img.SetOrigin(ORIGIN)
    img.SetSpacing(SPACING)
    img.SetDirection(direction)
    return img


def test_known_answer_with_identity_direction():
    # world = origin + spacing * index: index (10, 20, 3) -> (-93, -34, 27.5)
    world = np.array([-93.0, -34.0, 27.5])
    np.testing.assert_allclose(world_to_voxel(world, ORIGIN, SPACING, IDENTITY), [10, 20, 3])
    np.testing.assert_allclose(voxel_to_world([10, 20, 3], ORIGIN, SPACING, IDENTITY), world)
    np.testing.assert_allclose(world_to_voxel(ORIGIN, ORIGIN, SPACING, IDENTITY), [0, 0, 0])


@pytest.mark.parametrize("direction", [IDENTITY, ROTATED])
def test_matches_simpleitk_for_many_points(direction):
    img = image(direction)
    rng = np.random.default_rng(0)
    index = rng.uniform(-2, 30, size=(50, 3))
    world = np.array([img.TransformContinuousIndexToPhysicalPoint(tuple(i)) for i in index])
    geometry = ImageGeometry.from_image(img)
    np.testing.assert_allclose(geometry.world_to_voxel(world), index, atol=1e-9)
    np.testing.assert_allclose(geometry.voxel_to_world(index), world, atol=1e-9)
    expected = [img.TransformPhysicalPointToContinuousIndex(tuple(p)) for p in world]
    np.testing.assert_allclose(geometry.world_to_voxel(world), expected, atol=1e-9)


@pytest.mark.parametrize("direction", [IDENTITY, ROTATED])
def test_world_point_finds_the_marked_voxel_in_the_numpy_array(direction):
    img = image(direction)
    img[7, 11, 4] = 1000  # SimpleITK indexes (x, y, z)
    world = img.TransformIndexToPhysicalPoint((7, 11, 4))
    array = sitk.GetArrayFromImage(img)  # (z, y, x)
    z, y, x = to_array_index(ImageGeometry.from_image(img).world_to_voxel(world))
    assert (z, y, x) == (4, 11, 7) and array[z, y, x] == 1000


def test_rounding_and_inside_checks():
    geometry = ImageGeometry.from_image(image(size=(4, 4, 4)))
    np.testing.assert_array_equal(to_array_index([[1.6, 0.4, 2.5]]), [[2, 0, 2]])  # rint
    inside = geometry.contains([[0, 0, 0], [-0.5, 3.4, 3.49], [-0.51, 0, 0], [0, 0, 3.5]])
    np.testing.assert_array_equal(inside, [True, True, False, False])


def test_inputs_are_not_modified():
    points = np.array([[-93.0, -34.0, 27.5]])
    before = points.copy()
    world_to_voxel(points, ORIGIN, SPACING, IDENTITY)
    voxel_to_world(points, ORIGIN, SPACING, IDENTITY)
    np.testing.assert_array_equal(points, before)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"spacing": (0.7, 0.0, 2.5)}, "positive"),
        ({"spacing": (0.7, 0.8)}, "3 values"),
        ({"origin": (np.nan, 0.0, 0.0)}, "finite"),
        ({"direction": (1.0,) * 9}, "singular"),
        ({"direction": (1.0, 0.0)}, "9 values"),
    ],
)
def test_bad_geometry_is_rejected(kwargs, match):
    args = {"origin": ORIGIN, "spacing": SPACING, "direction": IDENTITY, **kwargs}
    with pytest.raises(ValueError, match=match):
        world_to_voxel([0.0, 0.0, 0.0], **args)


def test_bad_points_are_rejected():
    with pytest.raises(ValueError, match="coordinates"):
        world_to_voxel([1.0, 2.0], ORIGIN, SPACING, IDENTITY)
    with pytest.raises(ValueError, match="2D"):
        ImageGeometry.from_image(sitk.Image((4, 4), sitk.sitkInt16))


def test_header_only_read_gives_the_same_geometry(tmp_path):
    img = image(ROTATED)
    path = tmp_path / "scan.mhd"
    sitk.WriteImage(img, str(path))
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    assert ImageGeometry.from_image(reader) == ImageGeometry.from_image(img)


def test_add_voxel_coordinates_per_scan():
    geometry = ImageGeometry.from_image(image(size=(40, 30, 20)))
    inside_point = geometry.voxel_to_world([10, 20, 3])
    outside_point = geometry.voxel_to_world([10, 20, 25])
    df = pd.DataFrame(
        {
            "seriesuid": ["a", "a", "b"],
            "coordX": [inside_point[0], outside_point[0], 0.0],
            "coordY": [inside_point[1], outside_point[1], 0.0],
            "coordZ": [inside_point[2], outside_point[2], 0.0],
        }
    )
    before = df.copy()
    out = add_voxel_coordinates(df, {"a": geometry}, series_col="seriesuid")
    pd.testing.assert_frame_equal(df, before)  # input not modified
    np.testing.assert_allclose(out.loc[0, ["voxel_x", "voxel_y", "voxel_z"]], [10, 20, 3])
    assert out[INSIDE_COL].tolist()[:2] == [True, False]
    assert pd.isna(out.loc[2, INSIDE_COL]) and np.isnan(out.loc[2, "voxel_x"])  # no scan
    with pytest.raises(KeyError, match="coordZ"):
        add_voxel_coordinates(df.drop(columns="coordZ"), {}, series_col="seriesuid")
