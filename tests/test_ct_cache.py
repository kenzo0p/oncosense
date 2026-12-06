"""Preprocessing cache: sidecar geometry, coordinate mapping, skipping cached scans, the
lungmask fallback and the parallel folder CLI. Synthetic phantoms only."""

import json
import os

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml
from conftest import lungs_segmenter, make_chest_phantom, write_dicom_series

from lungrisk.common.coordinates import ImageGeometry, to_array_index
from lungrisk.ct.cache import (
    FAILURES_FILE,
    INDEX_FILE,
    SCANS_DIR,
    CachedScan,
    cache_key,
    is_cached,
    settings_digest,
    sidecar_path,
    volume_settings,
)
from lungrisk.ct.preprocess import (
    ScanJob,
    discover_scans,
    main,
    preprocess_ct,
    run_preprocessing,
    segment_scan,
)

FLIPPED = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)  # LUNA16-like flipped x, y
PCFG = {
    "hu_window": [-1000, 400],
    "target_spacing_mm": [1.0, 1.0, 1.0],
    "lung_mask": True,
    "lung_mask_method": "threshold",
    "crop_margin_mm": 10,
    "keep_aspect": True,
    "output_shape": [24, 24, 24],
    "cache_dtype": "float16",
}
NODULE_LEVEL = (60 + 1000) / 1400  # phantom nodule HU in the [-1000, 400] window


@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    """One phantom (anisotropic, flipped axes, bigger than its lungs) through the cache."""
    root = tmp_path_factory.mktemp("cache")
    image, info = make_chest_phantom(size_xyz=(96, 84, 40), direction=FLIPPED)
    sitk.WriteImage(image, str(root / "scan.mha"))
    results = run_preprocessing([ScanJob("scan", str(root / "scan.mha"))], root / "out", PCFG)
    assert results["status"].tolist() == ["processed"], results["error"].tolist()
    scan = CachedScan.load(root / "out", results["key"].iloc[0])
    return scan, image, info, root


def test_sidecar_records_origin_spacing_and_crop_offset(cached):
    scan, image, _, _ = cached
    s = scan.sidecar
    original = ImageGeometry.from_image(image)
    assert s["original"]["origin"] == list(original.origin)
    assert s["original"]["spacing"] == list(original.spacing)
    assert s["original"]["direction"] == list(FLIPPED)
    assert s["resampled"]["spacing"] == [1.0, 1.0, 1.0]
    assert s["resampled"]["origin"] == s["original"]["origin"]
    offset = scan.crop_offset
    assert all(o > 0 for o in offset[:2])  # the phantom is wider than its lungs + 10 mm
    resampled = ImageGeometry(**{k: tuple(v) for k, v in s["resampled"].items() if k != "size"})
    np.testing.assert_allclose(s["volume"]["origin"], resampled.voxel_to_world(offset))
    assert s["volume"]["spacing"] == [1.0, 1.0, 1.0]
    assert s["crop"]["margin_vox_xyz"] == [10, 10, 10]
    assert s["volume"]["hu_window"] == [-1000.0, 400.0]
    assert s["segmentation"]["method"] == "threshold"


def test_cached_arrays_match_the_sidecar(cached):
    scan, *_ = cached
    volume, mask, net = scan.volume(), scan.lung_mask(), scan.network_input()
    assert volume.shape == tuple(scan.sidecar["volume"]["size"][::-1]) == mask.shape
    assert np.load(scan.folder / scan.sidecar["files"]["volume"]).dtype == np.float16
    assert volume.dtype == np.float32 and volume.min() >= 0 and volume.max() <= 1
    assert mask.dtype == np.uint8 and mask.sum() == scan.sidecar["segmentation"]["lung_voxels"]
    assert net.shape == (24, 24, 24) and net.dtype == np.float32
    # the margin: every lung voxel is at least 10 voxels from a cut face (unless clipped)
    zyx = np.nonzero(mask)
    for axis, size in enumerate(mask.shape):
        assert zyx[axis].min() >= min(10, scan.crop_offset[::-1][axis])
        assert size - 1 - zyx[axis].max() >= 0


def test_nodule_world_coordinate_maps_to_the_cached_voxel_and_back(cached):
    scan, _, info, _ = cached
    index = scan.world_to_index(info["nodule_world"])
    value = scan.volume()[tuple(to_array_index(index))]
    assert value == pytest.approx(NODULE_LEVEL, abs=0.02)
    np.testing.assert_allclose(scan.index_to_world(index), info["nodule_world"], atol=1e-9)
    np.testing.assert_allclose(scan.original_to_index(info["nodule_index"]), index, atol=1e-9)


def test_original_and_cached_indices_differ_by_spacing_and_offset(cached):
    """Same direction on both grids: cached = original * original_spacing - offset."""
    scan, image, _, _ = cached
    points = np.random.default_rng(0).uniform(0, 30, size=(20, 3))
    expected = points * np.asarray(image.GetSpacing()) - np.asarray(scan.crop_offset)
    np.testing.assert_allclose(scan.original_to_index(points), expected, atol=1e-9)
    np.testing.assert_allclose(scan.index_to_original(expected), points, atol=1e-9)


def test_network_input_mapping(cached):
    scan, *_ = cached
    size = np.asarray(scan.sidecar["volume"]["size"], dtype=float)
    pad = np.asarray(scan.sidecar["network_input"]["pad_before_zyx"][::-1], dtype=float)
    side = max(size)
    centre = (side - 1) / 2 - pad  # centre of the padded cube, in cached-volume indices
    np.testing.assert_allclose(scan.index_to_network(centre), [11.5, 11.5, 11.5], atol=1e-9)
    points = np.random.default_rng(1).uniform(0, 40, size=(10, 3))
    np.testing.assert_allclose(scan.network_to_index(scan.index_to_network(points)), points)
    with pytest.raises(ValueError):
        scan.index_to_network([1, 2])


def test_cache_key_and_settings_digest():
    assert cache_key("a/b.mha") == cache_key(os.path.abspath("a/b.mha"))
    assert cache_key("a/b.mha") != cache_key("a/c.mha") and len(cache_key("x")) == 16
    assert settings_digest(PCFG) == settings_digest({**PCFG, "force_cpu": True})
    assert settings_digest(PCFG) != settings_digest({**PCFG, "crop_margin_mm": 5})
    assert volume_settings({"output_shape": (1, 2, 3)}) == {"output_shape": [1, 2, 3]}


# --- skipping cached scans ------------------------------------------------------------


def write_phantoms(folder, n=2):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        image, _ = make_chest_phantom(seed=i)
        sitk.WriteImage(image, str(folder / f"scan{i}.mha"))
    return [ScanJob(f"scan{i}", str(folder / f"scan{i}.mha")) for i in range(n)]


def test_cached_scans_are_skipped_until_settings_change(tmp_path):
    jobs = write_phantoms(tmp_path / "in")
    out = tmp_path / "out"
    first = run_preprocessing(jobs, out, PCFG)
    assert first["status"].tolist() == ["processed", "processed"]
    sidecar = sidecar_path(out, first["key"].iloc[0])
    stamp = sidecar.stat().st_mtime_ns

    again = run_preprocessing(jobs, out, PCFG)
    assert again["status"].tolist() == ["cached", "cached"]
    assert again["segmentation"].tolist() == ["threshold", "threshold"]
    assert sidecar.stat().st_mtime_ns == stamp  # nothing rewritten

    assert run_preprocessing(jobs, out, PCFG, force=True)["status"].tolist() == ["processed"] * 2
    changed = {**PCFG, "crop_margin_mm": 4}
    assert run_preprocessing(jobs, out, changed)["status"].tolist() == ["processed"] * 2
    assert is_cached(out, first["key"].iloc[0], settings_digest(changed))
    assert not is_cached(out, first["key"].iloc[0], settings_digest(PCFG))


def test_an_incomplete_entry_is_processed_again(tmp_path):
    jobs = write_phantoms(tmp_path / "in", n=1)
    out = tmp_path / "out"
    key = run_preprocessing(jobs, out, PCFG)["key"].iloc[0]
    (out / SCANS_DIR / f"{key}_mask.npy").unlink()
    assert not is_cached(out, key, settings_digest(PCFG))
    assert run_preprocessing(jobs, out, PCFG)["status"].tolist() == ["processed"]
    sidecar_path(out, key).write_text("{not json")
    assert run_preprocessing(jobs, out, PCFG)["status"].tolist() == ["processed"]


def test_failures_are_recorded_and_do_not_stop_the_run(tmp_path):
    jobs = write_phantoms(tmp_path / "in", n=1)
    (tmp_path / "in" / "broken.mha").write_text("not a scan")
    jobs.append(ScanJob("broken", str(tmp_path / "in" / "broken.mha")))
    results = run_preprocessing(jobs, tmp_path / "out", PCFG)
    assert results["status"].tolist() == ["processed", "failed"]
    assert results["error"].iloc[1].startswith("RuntimeError")


def test_run_preprocessing_rejects_bad_requests(tmp_path):
    jobs = write_phantoms(tmp_path / "in", n=1)
    with pytest.raises(ValueError, match="same scan"):
        run_preprocessing(jobs * 2, tmp_path / "out", PCFG)
    with pytest.raises(ValueError, match="workers=1"):
        run_preprocessing(jobs, tmp_path / "out", PCFG, workers=2, segmenter=lungs_segmenter)
    with pytest.raises(ValueError, match="workers"):
        run_preprocessing(jobs, tmp_path / "out", PCFG, workers=0)
    with pytest.raises(ValueError, match="hu_window"):
        run_preprocessing(jobs, tmp_path / "out", {**PCFG, "hu_window": [None, None]})


# --- lungmask and its fallback ----------------------------------------------------------

LUNGMASK = {**PCFG, "lung_mask_method": "lungmask", "lung_mask_fallback": "threshold"}


def failing_segmenter(image):
    raise RuntimeError("model weights not found")


def empty_segmenter(image):
    return np.zeros(image.GetSize()[::-1], dtype=np.uint8)


def test_lungmask_result_is_used_when_it_works():
    image, info = make_chest_phantom()
    labels, how = segment_scan(image, LUNGMASK, lungs_segmenter)
    assert how == {"method": "lungmask", "model": "R231", "fallback_reason": None}
    assert (labels > 0).sum() > 0.9 * info["lungs"].sum()


@pytest.mark.parametrize(
    ("segmenter", "unavailable", "reason"),
    [
        (failing_segmenter, None, "lungmask failed (RuntimeError)"),
        (empty_segmenter, None, "lungmask found no lung voxels"),
        (None, "lungmask unavailable (ImportError)", "lungmask unavailable (ImportError)"),
    ],
)
def test_threshold_fallback(segmenter, unavailable, reason):
    image, info = make_chest_phantom()
    labels, how = segment_scan(image, LUNGMASK, segmenter, unavailable=unavailable)
    assert how["method"] == "threshold" and how["fallback_reason"] == reason
    overlap = ((labels > 0) & info["lungs"]).sum()
    assert overlap > 0.95 * info["lungs"].sum()


def test_without_fallback_lungmask_problems_fail_the_scan():
    image, _ = make_chest_phantom()
    strict = {**LUNGMASK, "lung_mask_fallback": None}
    with pytest.raises(RuntimeError, match="weights"):
        segment_scan(image, strict, failing_segmenter)
    with pytest.raises(ValueError, match="empty"):
        segment_scan(image, strict, empty_segmenter)
    with pytest.raises(ValueError, match="no segmenter"):
        segment_scan(image, strict, None)


def test_fallback_is_recorded_in_the_sidecar(tmp_path):
    jobs = write_phantoms(tmp_path / "in", n=1)
    out = tmp_path / "out"
    key = run_preprocessing(jobs, out, LUNGMASK, segmenter=failing_segmenter)["key"].iloc[0]
    seg = json.loads(sidecar_path(out, key).read_text())["segmentation"]
    assert seg["method"] == "threshold"
    assert seg["fallback_reason"] == "lungmask failed (RuntimeError)"


def test_preprocess_ct_does_not_modify_the_image():
    image, _ = make_chest_phantom()
    image.SetMetaData("0008|0060", "CT")
    before = sitk.GetArrayFromImage(image).copy()
    preprocess_ct(image, PCFG)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), before)
    assert image.GetMetaData("0008|0060") == "CT"


# --- folder discovery and the parallel CLI ----------------------------------------------


def make_folder(root):
    write_phantoms(root / "luna", n=2)
    image, _ = make_chest_phantom(seed=5)
    write_dicom_series(image, root / "nlst" / "100001" / "study" / "series")
    return root


def test_discover_scans_finds_files_and_dicom_series(tmp_path):
    root = make_folder(tmp_path / "in")
    jobs = discover_scans(root)
    assert [j.scan_id for j in jobs] == ["nlst/100001/study/series", "scan0", "scan1"]
    with pytest.raises(FileNotFoundError):
        discover_scans(tmp_path / "missing")


def test_cli_processes_a_folder_in_parallel_and_skips_cached_scans(tmp_path, capsys):
    root = make_folder(tmp_path / "in")
    cfg_path = tmp_path / "ct.yaml"
    cfg_path.write_text(yaml.safe_dump({"seed": 0, "preprocess": PCFG}))
    out = tmp_path / "cache"
    args = ["--config", str(cfg_path), "--input", str(root), "--output", str(out)]

    main([*args, "--workers", "2"])
    assert "3 processed, 0 already cached (skipped), 0 failed" in capsys.readouterr().out
    index = pd.read_csv(out / INDEX_FILE)
    assert sorted(index["scan_id"]) == ["nlst/100001/study/series", "scan0", "scan1"]
    assert pd.read_csv(out / FAILURES_FILE).empty
    assert yaml.safe_load((out / "preprocess.yaml").read_text()) == PCFG
    for key in index["key"]:
        scan = CachedScan.load(out, key)
        assert scan.network_input().shape == (24, 24, 24)

    main([*args, "--workers", "2"])
    assert "0 processed, 3 already cached (skipped)" in capsys.readouterr().out
    main([*args, "--limit", "1", "--force"])
    assert "1 processed" in capsys.readouterr().out


def test_cli_fails_when_nothing_can_be_processed(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "bad.mha").write_text("x")
    cfg_path = tmp_path / "ct.yaml"
    cfg_path.write_text(yaml.safe_dump({"seed": 0, "preprocess": PCFG}))
    args = ["--config", str(cfg_path), "--output", str(tmp_path / "out")]
    with pytest.raises(RuntimeError, match="Every scan failed"):
        main([*args, "--input", str(tmp_path / "in")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No scans"):
        main([*args, "--input", str(tmp_path / "empty")])
