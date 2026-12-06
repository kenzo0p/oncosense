import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from lungrisk.ct.data import CTVolumeDataset, load_processed_manifest, make_augment


def vol(seed=0, shape=(6, 7, 8)):
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def test_augment_disabled_returns_none():
    assert make_augment(None) is None
    assert make_augment({"flip_axes": [], "intensity_shift": 0.0}) is None


@pytest.mark.parametrize(
    "acfg", [{"flip_axes": [3]}, {"flip_axes": [0], "flip_prob": 1.5}, {"intensity_shift": -1}]
)
def test_augment_rejects_bad_config(acfg):
    with pytest.raises(ValueError):
        make_augment(acfg)


def test_flip_with_prob_one_flips_every_axis_listed():
    v = vol()
    out = make_augment({"flip_axes": [0, 2], "flip_prob": 1.0})(v, np.random.default_rng(0))
    np.testing.assert_array_equal(out, v[::-1, :, ::-1])
    assert out.flags["C_CONTIGUOUS"]
    assert out.dtype == np.float32


def test_augment_is_reproducible_and_does_not_mutate():
    v = vol()
    before = v.copy()
    aug = make_augment({"flip_axes": [0, 1, 2], "flip_prob": 0.5, "intensity_shift": 0.2})
    a = aug(v, np.random.default_rng(5))
    b = aug(v, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(v, before)
    assert a.min() >= 0.0 and a.max() <= 1.0


def write_volumes(tmp_path, n=4):
    paths = []
    for i in range(n):
        path = tmp_path / f"v{i}.npy"
        np.save(path, vol(i))
        paths.append(path)
    return paths


def test_dataset_items(tmp_path):
    ds = CTVolumeDataset(write_volumes(tmp_path), [0, 1, 0, 1])
    x, y = ds[1]
    assert len(ds) == 4
    assert x.shape == (1, 6, 7, 8) and x.dtype == torch.float32
    assert y.item() == 1.0
    np.testing.assert_array_equal(x[0].numpy(), vol(1))


def test_dataset_augmentation_seeded_by_epoch_and_index(tmp_path):
    aug = make_augment({"intensity_shift": 0.3})
    ds = CTVolumeDataset(write_volumes(tmp_path), [0, 1, 0, 1], augment=aug, seed=9)
    first = ds[0][0]
    assert torch.equal(first, ds[0][0])  # same epoch, same item -> same augmentation
    ds.set_epoch(1)
    assert not torch.equal(first, ds[0][0])  # new epoch -> new augmentation


def test_dataset_errors(tmp_path):
    with pytest.raises(ValueError, match="same length"):
        CTVolumeDataset(write_volumes(tmp_path), [0])
    np.save(tmp_path / "flat.npy", np.zeros((4, 4)))
    with pytest.raises(ValueError, match="3D"):
        CTVolumeDataset([tmp_path / "flat.npy"], [0])[0]


@pytest.fixture
def cache(tmp_path):
    pcfg = {"hu_window": [-1000, 400], "output_shape": [6, 7, 8], "force_cpu": False}
    out = tmp_path / "processed"
    out.mkdir()
    paths = write_volumes(out, n=2)
    pd.DataFrame(
        {"patient_id": ["a", "b"], "label": [0, 1], "volume_path": [str(p) for p in paths]}
    ).to_csv(out / "manifest.csv", index=False)
    (out / "preprocess.yaml").write_text(yaml.safe_dump(pcfg))
    cfg = {
        "data": {"patient_col": "patient_id", "label_col": "label", "processed_dir": str(out)},
        "preprocess": dict(pcfg),
    }
    return cfg, out


def test_load_processed_manifest_ok(cache):
    cfg, _ = cache
    assert load_processed_manifest(cfg)["patient_id"].tolist() == ["a", "b"]


def test_force_cpu_difference_is_ignored(cache):
    cfg, _ = cache
    cfg["preprocess"]["force_cpu"] = True
    assert len(load_processed_manifest(cfg)) == 2


def test_stale_cache_rejected(cache):
    cfg, _ = cache
    cfg["preprocess"]["hu_window"] = [-1200, 600]
    with pytest.raises(ValueError, match=r"\['hu_window'\].*preprocess-ct"):
        load_processed_manifest(cfg)


def test_missing_cache_or_volume(cache, tmp_path):
    cfg, out = cache
    (out / "v1.npy").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        load_processed_manifest(cfg)
    cfg["data"]["processed_dir"] = str(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="preprocess-ct"):
        load_processed_manifest(cfg)
