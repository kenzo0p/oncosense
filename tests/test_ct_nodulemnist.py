"""NoduleMNIST3D conversion (lungrisk.ct.nodulemnist); synthetic arrays only."""

import json

import numpy as np
import pandas as pd
import pytest

from lungrisk.ct import nodulemnist as nm
from lungrisk.ct.dataset import NODULEMNIST, PATCH_TABLE, PATCHES_SUBDIR, load_splits

P = "patient_id"


def test_to_patch_scales_to_unit_range_without_mutating():
    volume = np.array([[[0, 255], [51, 102]]], dtype=np.uint8)
    before = volume.copy()
    patch = nm.to_patch(volume)
    assert patch.dtype == np.float16
    np.testing.assert_allclose(patch.astype(float), volume / 255.0, atol=1e-3)
    np.testing.assert_array_equal(volume, before)


@pytest.mark.parametrize(
    "bad, error",
    [(np.zeros((2, 2), np.uint8), ValueError), (np.zeros((2, 2, 2), np.float32), TypeError)],
)
def test_to_patch_rejects_bad_volumes(bad, error):
    with pytest.raises(error):
        nm.to_patch(bad)


def labels():
    return {"train": np.array([[0], [1], [0]]), "val": np.array([1]), "test": np.array([0, 1])}


def test_nodule_table_gives_each_nodule_its_own_pseudo_patient():
    given = labels()
    copy = {k: v.copy() for k, v in given.items()}
    table = nm.nodule_table(given, patient_col=P)
    assert len(table) == 6
    assert table[P].is_unique and table["patch_id"].is_unique
    assert set(table["dataset"]) == {NODULEMNIST}
    assert table.groupby("split")["label"].sum().to_dict() == {"test": 1, "train": 1, "val": 1}
    for k in given:
        np.testing.assert_array_equal(given[k], copy[k])


@pytest.mark.parametrize(
    "bad",
    [
        {"train": np.array([0, 2]), "val": np.array([1]), "test": np.array([0])},
        {"train": np.array([[0, 1]]), "val": np.array([1]), "test": np.array([0])},
        {"train": np.array([0, np.nan]), "val": np.array([1]), "test": np.array([0])},
        {"train": np.array([0]), "val": np.array([1])},
    ],
)
def test_nodule_table_rejects_bad_labels(bad):
    with pytest.raises((ValueError, KeyError)):
        nm.nodule_table(bad, patient_col=P)


def test_nodule_table_rejects_an_empty_cohort():
    empty = {s: np.array([], dtype=int) for s in ("train", "val", "test")}
    with pytest.raises(ValueError):
        nm.nodule_table(empty, patient_col=P)


def test_val_counts_as_train_in_the_cohort_split_file():
    table = nm.nodule_table(labels(), patient_col=P)
    split = nm.shared_split_table(table, patient_col=P)
    assert split["split"].value_counts().to_dict() == {"train": 4, "test": 2}


def write_npz(path, rng, n=(4, 2, 3)):
    arrays = {}
    for split, k in zip(("train", "val", "test"), n, strict=True):
        arrays[f"{split}_images"] = rng.integers(0, 256, (k, 4, 4, 4), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(k) % 2).reshape(-1, 1)
    np.savez(path, **arrays)


def test_load_npz_checks_keys_and_lengths(tmp_path):
    rng = np.random.default_rng(0)
    good = tmp_path / "good.npz"
    write_npz(good, rng)
    assert {s: len(y) for s, (_, y) in nm.load_npz(good).items()} == {
        "train": 4,
        "val": 2,
        "test": 3,
    }
    np.savez(tmp_path / "short.npz", train_images=np.zeros((1, 2, 2, 2), np.uint8))
    with pytest.raises(KeyError):
        nm.load_npz(tmp_path / "short.npz")
    arrays = dict(np.load(good))
    arrays["test_labels"] = arrays["test_labels"][:1]
    np.savez(tmp_path / "mismatch.npz", **arrays)
    with pytest.raises(ValueError):
        nm.load_npz(tmp_path / "mismatch.npz")


def test_write_cohort_writes_patches_tables_and_splits(tmp_path):
    rng = np.random.default_rng(1)
    npz = tmp_path / "n.npz"
    write_npz(npz, rng)
    out = tmp_path / "out"
    cfg = {
        "nodulemnist3d": {"npz": str(npz)},
        "data": {
            "patient_col": P,
            "patches_dir": str(out),
            "nodule_patients": str(out / "patients.csv"),
            "splits_json": str(out / "splits.json"),
            "caveat": "nodule-level split",
        },
        "split": {"file": str(out / "splits.csv")},
    }
    counts = nm.write_cohort(cfg)
    assert counts.sum(axis=1).to_dict() == {"train": 4, "val": 2, "test": 3}
    table = pd.read_csv(out / PATCH_TABLE)
    assert len(list((out / PATCHES_SUBDIR).glob("*.npy"))) == len(table) == 9
    patch = np.load(out / PATCHES_SUBDIR / f"{table['patch_id'][0]}.npy")
    assert patch.shape == (4, 4, 4) and patch.min() >= 0 and patch.max() <= 1
    splits = load_splits(out / "splits.json", patient_col=P)
    assert {k: len(v) for k, v in splits.items()} == {"train": 4, "val": 2, "test": 3}
    doc = json.loads((out / "splits.json").read_text())
    assert doc["patient_level"] is False and doc["caveat"] == "nodule-level split"
    assert pd.read_csv(out / "splits.csv")["split"].value_counts().to_dict() == {
        "train": 6,
        "test": 3,
    }
