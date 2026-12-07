"""lungrisk.demo: the synthetic demo data (made-up patients, patches and scans)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

from lungrisk import demo
from lungrisk.common.cohort_split import load_split
from lungrisk.common.config import load_config
from lungrisk.common.coordinates import ImageGeometry
from lungrisk.ct.dataset import (
    IDENTITY,
    PATCH_TABLE,
    PATCHES_SUBDIR,
    SETTINGS_FILE,
    SYNTHETIC,
    check_against_shared_split,
    load_splits,
    patch_settings,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"size": 20, "spacing_mm": 1.0, "hu_window": [-1000.0, 400.0], "dtype": "float16"}
SMALL_SCAN = {"size_xyz": [150, 112, 56], "spacing_mm": [2.0, 2.0, 4.0]}  # 300 x 224 x 224 mm


def demo_cfg(root: Path, n: int = 40) -> dict:
    """configs/demo.yaml with every output under ``root`` and a small cohort."""
    cfg = load_config(ROOT / "configs" / "demo.yaml")
    r = str(root)
    cfg["demo"].update(dir=r, n_patients=n, scan=SMALL_SCAN)
    cfg["paths"] = {k: f"{r}/{k}" for k in cfg["paths"]}
    cfg["data"].update(
        clinical_path=f"{r}/clinical.csv",
        patches_dir=f"{r}/patches",
        splits_json=f"{r}/splits.json",
    )
    cfg["split"]["file"] = f"{r}/splits.csv"
    cfg["patches"]["size_mm"] = 20
    return cfg


# --- patients, clinical table, nodules -------------------------------------------------


def test_demo_patients_are_made_up_with_a_fixed_number_of_positives():
    a = demo.demo_patients(40, 0.3, seed=1)
    assert list(a.columns) == ["patient_id", "label"] and len(a) == 40
    assert a["label"].sum() == 12 and a["patient_id"].is_unique
    assert a["patient_id"].str.startswith("DEMO").all()
    pd.testing.assert_frame_equal(a, demo.demo_patients(40, 0.3, seed=1))
    assert not a["label"].equals(demo.demo_patients(40, 0.3, seed=2)["label"])


@pytest.mark.parametrize(
    ("n", "rate", "match"),
    [
        (5, 0.3, "at least 10"),
        (10.5, 0.3, "whole number"),
        (40, 0.0, "between"),
        (40, 1.0, "between"),
        (10, 0.1, "fewer than 2"),
    ],
)
def test_demo_patients_refuse_bad_settings(n, rate, match):
    with pytest.raises(ValueError, match=match):
        demo.demo_patients(n, rate, seed=0)


def test_demo_clinical_features_follow_the_label_and_have_missing_values():
    patients = demo.demo_patients(2000, 0.3, seed=0)
    before = patients.copy()
    table = demo.demo_clinical(patients, seed=1, missing_rate=0.1)
    pd.testing.assert_frame_equal(patients, before)  # not modified
    assert list(table.columns) == [
        "patient_id",
        "label",
        "demo_marker_a",
        "demo_marker_b",
        "demo_group",
    ]
    assert table["patient_id"].tolist() == patients["patient_id"].tolist()
    assert table["label"].tolist() == patients["label"].tolist()
    means = table.groupby("label")["demo_marker_a"].mean()
    assert means[1] - means[0] == pytest.approx(demo.MARKER_SHIFT["demo_marker_a"], abs=0.15)
    for col in ("demo_marker_a", "demo_marker_b", "demo_group"):
        assert table[col].isna().mean() == pytest.approx(0.1, abs=0.03)
    assert set(table["demo_group"].dropna()) == set(demo.GROUPS)
    none_missing = demo.demo_clinical(patients, seed=1, missing_rate=0.0)
    assert not none_missing.isna().any().any()


@pytest.mark.parametrize(
    ("patients", "match"),
    [
        (pd.DataFrame({"patient_id": ["a"]}), "columns"),
        (pd.DataFrame({"patient_id": [], "label": []}), "empty"),
        (pd.DataFrame({"patient_id": ["a", "a"], "label": [0, 1]}), "once"),
        (pd.DataFrame({"patient_id": ["a", "b"], "label": [0, 2]}), "0 or 1"),
        (pd.DataFrame({"patient_id": ["a", "b"], "label": [0, np.nan]}), "0 or 1"),
    ],
)
def test_bad_patient_tables_are_refused(patients, match):
    with pytest.raises(ValueError, match=match):
        demo.demo_clinical(patients, seed=0)
    with pytest.raises(ValueError, match=match):
        demo.demo_nodules(patients, seed=0)


def test_demo_clinical_refuses_a_bad_missing_rate():
    with pytest.raises(ValueError, match="missing_rate"):
        demo.demo_clinical(demo.demo_patients(20, 0.5, seed=0), seed=0, missing_rate=1.0)


def test_demo_nodules_give_each_positive_patient_one_positive_nodule():
    patients = demo.demo_patients(200, 0.3, seed=0)
    before = patients.copy()
    nodules = demo.demo_nodules(patients, per_patient=(1, 3), seed=4)
    pd.testing.assert_frame_equal(patients, before)
    counts = nodules.groupby("patient_id").size()
    assert set(counts.index) == set(patients["patient_id"])
    assert counts.between(1, 3).all() and counts.nunique() == 3
    positives = nodules.groupby("patient_id")["label"].sum()
    expected = patients.set_index("patient_id")["label"]
    pd.testing.assert_series_equal(positives.sort_index(), expected.sort_index(), check_names=False)
    assert nodules.groupby("patient_id")["series_uid"].nunique().eq(1).all()
    for label, look in demo.NODULE_LOOK.items():
        part = nodules[nodules["label"] == label]
        assert part["radius_mm"].between(*look["radius_mm"]).all()
        assert part["hu"].between(*look["hu"]).all()
    with pytest.raises(ValueError, match="nodules_per_patient"):
        demo.demo_nodules(patients, per_patient=(0, 2), seed=0)
    with pytest.raises(ValueError, match="nodules_per_patient"):
        demo.demo_nodules(patients, per_patient=(3, 2), seed=0)


# --- synthetic images ------------------------------------------------------------------


def grid(size=(20, 16, 12), spacing=(1.0, 1.0, 2.0), origin=(0.0, 0.0, 0.0)):
    return ImageGeometry(origin=origin, spacing=spacing, direction=IDENTITY, size=size)


def test_add_spheres_draws_in_world_mm_without_modifying_the_input():
    g = grid()
    volume = np.full((12, 16, 20), -850.0, dtype=np.float32)
    before = volume.copy()
    out = demo.add_spheres(volume, g, [((10.0, 8.0, 12.0), 3.0, 50.0)])
    np.testing.assert_array_equal(volume, before)  # not modified
    assert out.dtype == np.float32 and out.shape == volume.shape
    assert out[6, 8, 10] == pytest.approx(50.0)  # world (10, 8, 12) = index (x 10, y 8, z 6)
    assert out[0, 0, 0] == pytest.approx(-850.0)  # far away: unchanged
    assert out[6, 8, 13] == pytest.approx(-850.0 + 0.5 * 900)  # on the edge: half covered
    assert out[8, 8, 10] == pytest.approx(-850.0)  # 4 mm away along z (2 mm voxels)


def test_add_spheres_ignores_spheres_outside_and_refuses_bad_input():
    g = grid()
    volume = np.zeros((12, 16, 20), dtype=np.float32)
    np.testing.assert_array_equal(demo.add_spheres(volume, g, [((500, 0, 0), 2, 9)]), volume)
    np.testing.assert_array_equal(demo.add_spheres(volume, g, []), volume)
    with pytest.raises(ValueError, match="positive radius"):
        demo.add_spheres(volume, g, [((1, 1, 1), 0.0, 9)])
    with pytest.raises(ValueError, match="positive radius"):
        demo.add_spheres(volume, g, [((1, 1, 1), 1.0, np.nan)])
    with pytest.raises(ValueError, match="3 finite numbers"):
        demo.add_spheres(volume, g, [((1, np.nan, 1), 1.0, 9)])
    with pytest.raises(ValueError, match="does not match"):
        demo.add_spheres(np.zeros((2, 2, 2)), g, [])
    tilted = ImageGeometry((0, 0, 0), (1, 1, 1), (0, 1, 0, 1, 0, 0, 0, 0, 1), (20, 16, 12))
    with pytest.raises(ValueError, match="axis-aligned"):
        demo.add_spheres(volume, tilted, [])


def test_nodule_patches_are_cut_like_make_patches():
    rng = np.random.default_rng(0)
    big = demo.nodule_patch(6.0, 40.0, SETTINGS, rng=rng)
    small = demo.nodule_patch(2.0, -400.0, SETTINGS, rng=np.random.default_rng(0))
    assert big.shape == (20, 20, 20) and big.dtype == np.float16
    assert big.min() >= 0 and big.max() <= 1
    centre = (slice(8, 12),) * 3
    lung = (-850 + 1000) / 1400  # the lung background after the HU window
    assert float(big[centre].mean()) > 0.7 > float(small[centre].mean())
    assert float(np.median(big[:3, :3, :3])) == pytest.approx(lung, abs=0.03)
    again = demo.nodule_patch(6.0, 40.0, SETTINGS, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(big, again)
    as32 = demo.nodule_patch(6.0, 40.0, {**SETTINGS, "dtype": "float32"}, rng=rng)
    assert as32.dtype == np.float32


def test_demo_scan_has_lungs_and_the_nodules_where_asked():
    nodule = ((-70.0, -20.0, 30.0), 7.0, 20.0)
    image = demo.demo_scan([nodule], seed=1, **SMALL_SCAN)
    arr = sitk.GetArrayFromImage(image)
    assert arr.dtype == np.int16 and image.GetSize() == tuple(SMALL_SCAN["size_xyz"])
    assert image.GetSpacing() == tuple(SMALL_SCAN["spacing_mm"])

    def hu(point):
        x, y, z = image.TransformPhysicalPointToIndex(point)
        return float(arr[z, y, x])

    assert hu((-70.0, -20.0, 30.0)) == pytest.approx(20.0, abs=4 * demo.NOISE_HU)
    assert hu((60.0, 40.0, -60.0)) == pytest.approx(demo.HU["lung"], abs=200)
    assert hu((0.0, 60.0, 0.0)) == pytest.approx(demo.HU["body"], abs=4 * demo.NOISE_HU)
    assert hu((-145.0, -110.0, 0.0)) == pytest.approx(demo.HU["air"], abs=4 * demo.NOISE_HU)
    with pytest.raises(ValueError, match="not inside a lung"):
        demo.demo_scan([((0.0, 0.0, 0.0), 3.0, 20.0)], **SMALL_SCAN)
    with pytest.raises(ValueError, match="must hold the phantom"):
        demo.demo_scan([], size_xyz=(40, 40, 40), spacing_mm=(1.0, 1.0, 1.0))


def test_every_example_nodule_is_inside_a_lung():
    for nodules in demo.SCANS.values():
        for centre, radius, _hu, _look in nodules:
            assert demo.in_lung(centre, margin_mm=radius)


# --- the demo data ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    cfg = demo_cfg(root)
    return cfg, demo.build_demo(cfg)


def test_build_writes_tables_patches_splits_and_scans(built):
    cfg, result = built
    root = Path(cfg["demo"]["dir"])
    assert result.built and result.n_patients == 40 and result.n_positive == 12
    clinical = pd.read_csv(root / "clinical.csv")
    assert len(clinical) == 40 and clinical["patient_id"].is_unique

    shared = load_split(cfg["split"]["file"], patient_col="patient_id")
    assert set(shared["patient_id"]) == set(clinical["patient_id"])
    assert (shared["split"] == "test").sum() == 10  # split.test_size 0.25

    patches = pd.read_csv(root / "patches" / PATCH_TABLE)
    assert len(patches) == result.n_patches and set(patches["dataset"]) == {SYNTHETIC}
    assert set(patches["task"]) == {"malignancy"}
    assert patches.groupby("patient_id")["label"].sum().sum() == 12
    files = [root / "patches" / PATCHES_SUBDIR / f"{p}.npy" for p in patches["patch_id"]]
    assert all(f.is_file() for f in files)
    assert np.load(files[0]).shape == (20, 20, 20)
    saved = yaml.safe_load((root / "patches" / SETTINGS_FILE).read_text())
    assert saved == patch_settings(cfg["patches"])

    splits = load_splits(root / "splits.json")
    check_against_shared_split(splits, shared, patient_col="patient_id")
    assert sorted(p for ids in splits.values() for p in ids) == sorted(clinical["patient_id"])

    centres = pd.read_csv(root / "scans" / demo.SCAN_FILES)
    assert sorted(set(centres["scan"])) == sorted(demo.SCANS)
    for path in result.scans:
        assert path.with_suffix(".raw").is_file()
        image = sitk.ReadImage(str(path))
        for r in centres[centres["scan"] == path.stem].itertuples():
            index = image.TransformPhysicalPointToContinuousIndex((r.x_mm, r.y_mm, r.z_mm))
            assert all(0 <= i < n for i, n in zip(index, image.GetSize(), strict=True))
    readme = (root / "scans" / "README.txt").read_text()
    assert "SYNTHETIC" in readme and "x_mm -70.0" in readme


def test_build_writes_nothing_outside_its_folder_and_records_a_run(built):
    cfg, _ = built
    root = Path(cfg["demo"]["dir"])
    runs = list((root / "reports_dir" / "runs").glob("*_synthetic_demo_data"))
    assert len(runs) == 1
    metrics = json.loads((runs[0] / "metrics.json").read_text())
    assert metrics["synthetic"] is True and metrics["patients"] == 40
    assert "DEMO0001" not in (runs[0] / "metrics.json").read_text()  # aggregates only


def test_build_again_does_nothing_or_refuses_other_settings(built):
    cfg, _ = built
    again = demo.build_demo(cfg)
    assert not again.built and again.n_patients == 40
    other = {**cfg, "demo": {**cfg["demo"], "n_patients": 50}}
    with pytest.raises(ValueError, match="make demo-clean"):
        demo.build_demo(other)


def test_an_unfinished_build_is_refused(tmp_path):
    cfg = demo_cfg(tmp_path)
    Path(cfg["data"]["clinical_path"]).write_text("left over")
    with pytest.raises(FileExistsError, match="make demo-clean"):
        demo.build_demo(cfg)


def test_outputs_must_stay_in_the_demo_folder(tmp_path):
    cfg = demo_cfg(tmp_path / "demo")
    cfg["split"]["file"] = str(tmp_path / "elsewhere" / "splits.csv")
    with pytest.raises(ValueError, match=r"inside demo\.dir"):
        demo.build_demo(cfg)


def test_the_demo_patches_load_as_a_nodule_dataset(built):
    from lungrisk.ct.dataset import nodule_datasets

    cfg, _ = built
    nodules = load_config(ROOT / "configs" / "demo_nodules.yaml")
    nodules = {**nodules, "data": cfg["data"], "split": cfg["split"]}
    nodules["augment"] = {**nodules["augment"], "crop": 16}
    data = nodule_datasets(nodules, SYNTHETIC)
    assert set(data) == {"train", "val", "test"}
    assert sum(len(ds) for ds in data.values()) == built[1].n_patches
    assert all(set(ds.labels) == {0, 1} for ds in data.values())


# --- the shipped configs ---------------------------------------------------------------

WRITES = [
    ("paths", "reports_dir"),
    ("paths", "models_dir"),
    ("paths", "predictions_dir"),
    ("paths", "explanations_dir"),
    ("paths", "api_dir"),
    ("data", "clinical_path"),
    ("data", "patches_dir"),
    ("data", "splits_json"),
    ("split", "file"),
    ("evaluation", "comparison_csv"),
    ("evaluation", "runs_csv"),
]


@pytest.mark.parametrize(
    "name", ["demo", "demo_clinical", "demo_nodules", "demo_fusion", "serving_demo"]
)
def test_demo_configs_write_only_under_data_demo(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    for section, key in WRITES:
        value = (cfg.get(section) or {}).get(key)
        if value is not None:
            assert Path(value).parts[:2] == ("data", "demo"), (section, key, value)
    if name == "demo_nodules":
        assert cfg["evaluation"]["runs_csv"].startswith("data/demo/")
        assert cfg["train"]["dataset"] == SYNTHETIC
    if name in ("demo_clinical", "demo_fusion"):
        assert cfg["evaluation"]["comparison_csv"].startswith("data/demo/")
    assert "synthetic_demo" in cfg["run_name"] or name == "serving_demo"


def test_the_demo_serving_config_carries_the_notice():
    cfg = load_config(ROOT / "configs" / "serving_demo.yaml")
    assert cfg["serving"]["notice"].startswith("SYNTHETIC DEMO")
    assert cfg["serving"]["ct_run"] is None


def test_the_cli_needs_neither_torch_nor_xgboost(tmp_path):
    cfg = demo_cfg(tmp_path / "demo", n=20)
    path = tmp_path / "demo.yaml"
    path.write_text(yaml.safe_dump(cfg))
    code = (
        "import sys; from lungrisk import demo; demo.main(['--config', sys.argv[1]]); "
        "assert 'torch' not in sys.modules and 'xgboost' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, cwd=ROOT
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith("SYNTHETIC DEMO") and "20 made-up patients" in proc.stdout
