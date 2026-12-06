"""Nodule patches, patient-level splits and the 3D / 2D patch datasets
(lungrisk.ct.dataset). Synthetic scans and tables only; all IDs are made up."""

import json

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

from lungrisk.common.cohort_split import SPLIT_COL, assign_split, load_split, make_split
from lungrisk.common.coordinates import ImageGeometry
from lungrisk.common.datasets import LUNA25_COLS
from lungrisk.common.splits import PatientLeakageError, assert_no_patient_overlap
from lungrisk.ct import dataset as nd

PATIENT = "patient_id"
FLIPPED = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)
HU = {"background": -850.0, "nodule": 60.0}
WINDOW = (-1000.0, 400.0)
NODULE_VALUE = (HU["nodule"] - WINDOW[0]) / (WINDOW[1] - WINDOW[0])
PCFG = {"size_mm": 64, "spacing_mm": 1.0, "hu_window": list(WINDOW), "dtype": "float16"}
AUGMENT = {
    "crop": 48,
    "flip_axes": [0, 1, 2],
    "flip_prob": 0.5,
    "rotate90_planes": [[1, 2]],
    "rotate90_prob": 0.5,
    "intensity_shift": 0.05,
    "intensity_prob": 0.5,
}


def make_scan(
    centres_world,
    *,
    size=(70, 64, 40),
    spacing=(0.8, 0.9, 1.5),
    origin=(-28.0, -29.0, -30.0),
    direction=nd.IDENTITY,
    radius_mm=4.0,
) -> sitk.Image:
    """Background lung HU with bright spheres around ``centres_world``."""
    image = sitk.Image(list(size), sitk.sitkInt16)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    geometry = ImageGeometry.from_image(image)
    zz, yy, xx = np.indices(size[::-1])
    index = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    world = geometry.voxel_to_world(index).reshape(*size[::-1], 3)
    arr = np.full(size[::-1], HU["background"], dtype=np.int16)
    for centre in centres_world:
        arr[np.linalg.norm(world - np.asarray(centre), axis=-1) <= radius_mm] = HU["nodule"]
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def blob_centre(patch: np.ndarray) -> np.ndarray:
    """(x, y, z) centre of mass of the bright voxels of a (z, y, x) patch."""
    return np.array(np.nonzero(patch > 0.5)).mean(axis=1)[::-1]


# --- patch geometry and extraction ------------------------------------------------------


def test_patch_geometry_is_centred_and_aligned_with_patient_axes():
    geometry = nd.patch_geometry((10.0, -20.0, 30.5), size=64, spacing=1.0)
    np.testing.assert_allclose(geometry.voxel_to_world([31.5, 31.5, 31.5]), [10.0, -20.0, 30.5])
    assert geometry.size == (64, 64, 64) and geometry.direction == nd.IDENTITY
    np.testing.assert_allclose(geometry.voxel_to_world([0, 0, 0]), [-21.5, -51.5, -1.0])
    with pytest.raises(ValueError):
        nd.patch_geometry((0, 0, 0), size=0, spacing=1.0)


@pytest.mark.parametrize("direction", [nd.IDENTITY, FLIPPED])
def test_extract_patch_is_centred_on_the_nodule_whatever_the_scan_direction(direction):
    centre = (3.2, -4.1, 2.6)
    image = make_scan(
        [centre],
        direction=direction,
        origin=(28.0, 29.0, -30.0) if direction == FLIPPED else (-28.0, -29.0, -30.0),
    )
    before = sitk.GetArrayFromImage(image).copy()
    patch = nd.extract_patch(image, centre, size=64, spacing=1.0, hu_window=WINDOW)
    assert patch.shape == (64, 64, 64) and patch.dtype == np.float32
    assert patch.min() >= 0.0 and patch.max() <= 1.0
    # within a voxel of the original grid (the sphere is voxelised at 0.8 x 0.9 x 1.5 mm)
    np.testing.assert_allclose(blob_centre(patch), [31.5, 31.5, 31.5], atol=0.75)
    assert patch[32, 32, 32] == pytest.approx(NODULE_VALUE, abs=1e-3)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), before)  # input unchanged


def test_extract_patch_fills_outside_the_scan_with_air():
    image = make_scan([])
    corner = ImageGeometry.from_image(image).voxel_to_world([0, 0, 0])
    patch = nd.extract_patch(image, corner, size=16, spacing=1.0, hu_window=WINDOW)
    assert patch[0, 0, 0] == 0.0  # air -> window floor
    assert patch[-1, -1, -1] == pytest.approx((HU["background"] - WINDOW[0]) / 1400, abs=1e-6)


def test_extract_patch_rejects_2d():
    with pytest.raises(ValueError, match="3D"):
        nd.extract_patch(
            sitk.Image([5, 5], sitk.sitkInt16), (0, 0, 0), size=4, spacing=1, hu_window=WINDOW
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"size_mm": 63.5}, "whole multiple"),
        ({"spacing_mm": 0}, "whole multiple"),
        ({"hu_window": None}, "hu_window"),
        ({"hu_window": [400, -1000]}, "low < high"),
        ({"dtype": "int8"}, "dtype"),
    ],
)
def test_patch_settings_reject_bad_values(change, match):
    with pytest.raises(ValueError, match=match):
        nd.patch_settings({**PCFG, **change})


def test_patch_id_is_stable_and_holds_no_id():
    a = nd.patch_id("luna25", "1.2.3", (1.0, 2.0, 3.0))
    assert a == nd.patch_id("luna25", "1.2.3", (1.0004, 2.0, 3.0))  # mm rounded to 1e-3
    assert a != nd.patch_id("luna16", "1.2.3", (1.0, 2.0, 3.0))
    assert len(a) == 16 and "1.2.3" not in a


# --- patch tables -----------------------------------------------------------------------


def luna25_table(rows) -> pd.DataFrame:
    """rows: (patient, series, (x, y, z), label)."""
    out = []
    for i, (patient, series, (x, y, z), label) in enumerate(rows):
        out.append([patient, series, "20000101", x, y, z, 1, f"A{i}", f"N{i}", label, 60, "Male"])
    return pd.DataFrame(out, columns=list(LUNA25_COLS))


def test_luna25_patches_one_per_annotation_and_dedupe():
    table = luna25_table(
        [
            ("000101", "1.1", (0, 0, 0), 0),
            ("000101", "1.1", (0, 0, 0), 0),  # the same point twice: one patch
            ("000101", "1.2", (0, 0, 0), 0),  # same nodule, follow-up scan: own patch
            ("000202", "2.1", (5, 5, 5), 1),
        ]
    )
    before = table.copy()
    patches = nd.luna25_patches(table, patient_col=PATIENT)
    assert len(patches) == 3 and list(patches.columns) == nd.patch_columns(PATIENT)
    assert set(patches["task"]) == {"malignancy"} and patches["label"].sum() == 1
    pd.testing.assert_frame_equal(table, before)
    conflicting = luna25_table([("000101", "1.1", (0, 0, 0), 0), ("000101", "1.1", (0, 0, 0), 1)])
    with pytest.raises(ValueError, match="both labels"):
        nd.luna25_patches(conflicting, patient_col=PATIENT)


def candidates(n_neg_per_series=(30, 5), n_pos=(2, 1)) -> pd.DataFrame:
    rows = []
    for s, (neg, pos) in enumerate(zip(n_neg_per_series, n_pos, strict=True)):
        rows += [(f"9.{s}", float(i), 1.0, 2.0, 0) for i in range(neg)]
        rows += [(f"9.{s}", 100.0 + i, 1.0, 2.0, 1) for i in range(pos)]
    return pd.DataFrame(rows, columns=["seriesuid", "coordX", "coordY", "coordZ", "class"])


def test_sample_candidates_keeps_positives_and_samples_negatives_per_scan():
    cand = candidates()
    before = cand.copy()
    out = nd.sample_candidates(cand, negatives_per_scan=10, seed=1)
    pd.testing.assert_frame_equal(cand, before)
    assert (out["class"] == 1).sum() == 3
    assert out[out["class"] == 0].groupby("seriesuid").size().to_dict() == {"9.0": 10, "9.1": 5}
    shuffled = cand.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(
        nd.sample_candidates(shuffled, negatives_per_scan=10, seed=1), out
    )
    other = nd.sample_candidates(cand, negatives_per_scan=10, seed=2)
    assert not other["coordX"].equals(out["coordX"])  # the seed matters
    assert len(nd.sample_candidates(cand, negatives_per_scan=None, seed=1)) == len(cand)
    assert (nd.sample_candidates(cand, negatives_per_scan=0, seed=1)["class"] == 1).all()
    with pytest.raises(ValueError):
        nd.sample_candidates(cand, negatives_per_scan=-1, seed=1)


def test_luna16_patches_need_a_patient_for_every_series():
    cand = candidates()
    patches = nd.luna16_patches(
        cand,
        {"9.0": "LIDC-IDRI-0001", "9.1": "LIDC-IDRI-0002"},
        patient_col=PATIENT,
        negatives_per_scan=3,
        seed=0,
    )
    assert set(patches[PATIENT]) == {"LIDC-IDRI-0001", "LIDC-IDRI-0002"}
    assert set(patches["task"]) == {"nodule"} and patches["label"].sum() == 3
    with pytest.raises(ValueError, match="no patient"):
        nd.luna16_patches(
            cand, {"9.0": "LIDC-IDRI-0001"}, patient_col=PATIENT, negatives_per_scan=3, seed=0
        )


def test_load_series_patient_map(tmp_path):
    path = tmp_path / "map.csv"
    with pytest.raises(FileNotFoundError, match="LIDC-IDRI patient"):
        nd.load_series_patient_map(path, series_col="Series UID", patient_col="Subject ID")
    pd.DataFrame({"Series UID": ["9.0", "9.0", "9.1"], "Subject ID": ["P1", "P1", "P2"]}).to_csv(
        path, index=False
    )
    assert nd.load_series_patient_map(path, series_col="Series UID", patient_col="Subject ID") == {
        "9.0": "P1",
        "9.1": "P2",
    }
    with pytest.raises(KeyError):
        nd.load_series_patient_map(path, series_col="SeriesUID", patient_col="Subject ID")
    pd.DataFrame({"Series UID": ["9.0", "9.0"], "Subject ID": ["P1", "P2"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="two patients"):
        nd.load_series_patient_map(path, series_col="Series UID", patient_col="Subject ID")


def test_patient_table_has_one_row_per_patient():
    patches = pd.DataFrame(
        {
            PATIENT: ["a", "a", "b", "c"],
            "label": [0, 1, 0, 0],
            "dataset": ["luna25", "luna25", "luna25", "luna16"],
        }
    )
    table = nd.patient_table(patches, patient_col=PATIENT, label_col="label")
    assert table.to_dict(orient="list") == {
        PATIENT: ["a", "b", "c"],
        "label": [1, 0, 0],
        "dataset": ["luna25", "luna25", "luna16"],
    }
    with pytest.raises(ValueError):
        nd.patient_table(patches.iloc[:0], patient_col=PATIENT, label_col="label")


# --- splits -----------------------------------------------------------------------------


def patients_and_shared(n=40, seed=0):
    rng = np.random.default_rng(seed)
    patients = pd.DataFrame(
        {
            PATIENT: [f"P{i:03d}" for i in range(n)],
            "label": rng.integers(0, 2, n),
            "dataset": ["luna25"] * (n // 2) + ["luna16"] * (n - n // 2),
        }
    )
    shared = assign_split(patients, patient_col=PATIENT, label_col="label", test_size=0.25, seed=1)
    return patients, shared


def test_splits_are_patient_level_and_follow_the_shared_split():
    patients, shared = patients_and_shared()
    splits = nd.build_splits(
        patients, shared, patient_col=PATIENT, label_col="label", val_size=0.2, seed=3
    )
    frames = [pd.DataFrame({PATIENT: splits[name]}) for name in nd.SPLITS]
    assert_no_patient_overlap(*frames, patient_col=PATIENT)  # no patient in two splits
    placed = [p for ids in splits.values() for p in ids]
    assert sorted(placed) == sorted(patients[PATIENT])  # everyone placed
    shared_split = dict(zip(shared[PATIENT], shared[SPLIT_COL], strict=True))
    assert {shared_split[p] for p in splits["test"]} == {"test"}
    assert {shared_split[p] for p in splits["train"] + splits["val"]} == {"train"}
    assert len(splits["val"]) == pytest.approx(
        0.2 * (len(splits["train"]) + len(splits["val"])), abs=1
    )
    again = nd.build_splits(
        patients.sample(frac=1.0, random_state=5),
        shared,
        patient_col=PATIENT,
        label_col="label",
        val_size=0.2,
        seed=3,
    )
    assert again == splits  # deterministic, independent of row order


def test_a_patient_with_many_nodules_lands_in_one_split(tmp_path):
    patients, shared = patients_and_shared()
    splits = nd.build_splits(
        patients, shared, patient_col=PATIENT, label_col="label", val_size=0.2, seed=3
    )
    patches = pd.DataFrame(
        {PATIENT: np.repeat(patients[PATIENT], 5), "label": 0, "dataset": "luna25"}
    )
    with_split = nd.attach_splits(patches, splits, patient_col=PATIENT)
    assert (with_split.groupby(PATIENT)[SPLIT_COL].nunique() == 1).all()
    by_split = [with_split[with_split[SPLIT_COL] == s] for s in nd.SPLITS]
    assert_no_patient_overlap(*by_split, patient_col=PATIENT)


def test_build_splits_refuses_patients_missing_from_the_shared_split():
    patients, shared = patients_and_shared()
    with pytest.raises(ValueError, match="make split"):
        nd.build_splits(
            patients, shared.iloc[1:], patient_col=PATIENT, label_col="label", val_size=0.2, seed=0
        )
    with pytest.raises(ValueError, match="val_size"):
        nd.build_splits(
            patients, shared, patient_col=PATIENT, label_col="label", val_size=1.0, seed=0
        )
    with pytest.raises(ValueError, match="once"):
        nd.build_splits(
            pd.concat([patients, patients.iloc[:1]]),
            shared,
            patient_col=PATIENT,
            label_col="label",
            val_size=0.2,
            seed=0,
        )


def test_splits_json_round_trip_and_overlap_check(tmp_path):
    patients, shared = patients_and_shared()
    splits = nd.build_splits(
        patients, shared, patient_col=PATIENT, label_col="label", val_size=0.2, seed=3
    )
    path = nd.write_splits(tmp_path / "splits.json", splits, seed=3)
    assert nd.load_splits(path, patient_col=PATIENT) == splits
    nd.check_against_shared_split(splits, shared, patient_col=PATIENT)

    doc = json.loads(path.read_text())
    doc["patients"]["val"].append(doc["patients"]["test"][0])  # a test patient leaks into val
    path.write_text(json.dumps(doc))
    with pytest.raises(PatientLeakageError):
        nd.load_splits(path, patient_col=PATIENT)
    path.write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError, match="not a"):
        nd.load_splits(path)
    stale = {**splits, "train": splits["train"] + splits["test"][:1], "test": splits["test"][1:]}
    with pytest.raises(ValueError, match="not train patients"):
        nd.check_against_shared_split(stale, shared, patient_col=PATIENT)
    with pytest.raises(ValueError, match="without a split"):
        nd.attach_splits(pd.DataFrame({PATIENT: ["nobody"]}), splits, patient_col=PATIENT)


def test_class_counts_per_dataset_and_split():
    patches = pd.DataFrame(
        {
            PATIENT: ["a", "a", "b", "c", "d"],
            "label": [0, 1, 0, 1, 0],
            "dataset": ["luna25", "luna25", "luna25", "luna16", "luna16"],
            SPLIT_COL: ["train", "train", "test", "train", "val"],
        }
    )
    counts = nd.class_counts(patches, patient_col=PATIENT).set_index(["dataset", "split"])
    columns = ["patients", "patches", "label_0", "label_1"]
    assert counts.loc[("luna25", "train"), columns].tolist() == [1, 2, 1, 1]
    assert counts.loc[("luna16", "val"), "label_0"] == 1
    assert counts.loc[("luna25", "val"), "patches"] == 0
    named = nd.named_class_counts(counts.reset_index())
    assert named["luna25"]["train"] == {"patients": 1, "patches": 2, "benign": 1, "malignant": 1}
    assert named["luna16"]["train"] == {"patients": 1, "patches": 1, "non-nodule": 0, "nodule": 1}
    text = nd.format_class_counts(nd.class_counts(patches, patient_col=PATIENT))
    assert "luna25 (malignancy)" in text and "luna16 (nodule)" in text and "malignant" in text


def test_make_split_takes_in_the_nodule_patients(tmp_path):
    patients, _ = patients_and_shared()
    patients.to_csv(tmp_path / "patients.csv", index=False)
    cfg = {
        "seed": 1,
        "data": {
            "patient_col": PATIENT,
            "label_col": "label",
            "nodule_patients": str(tmp_path / "patients.csv"),
        },
        "split": {"file": str(tmp_path / "splits.csv"), "test_size": 0.25},
    }
    table = make_split([cfg])
    assert sorted(table[PATIENT]) == sorted(patients[PATIENT])


# --- end to end on a synthetic LUNA25 / LUNA16 tree -------------------------------------

LUNA25_SCANS = {  # series -> (patient, [(centre, label)])
    f"1.2.840.9.{i}": (
        f"1000{i:02d}",
        [((3.0 + i, -4.0, 2.5), i % 3 == 0), ((-12.0, 8.0, -5.0), 0)],
    )
    for i in range(10)
}
LUNA16_SCANS = {f"1.3.6.9.{i}": f"LIDC-IDRI-{i:04d}" for i in range(6)}


def build_tree(root):
    """LUNA25 (.mha) and LUNA16 (.mhd) scans, their tables, the LIDC map and a config."""
    images = root / "raw" / "luna25" / "images"
    images.mkdir(parents=True)
    rows = []
    for series, (patient, nodules) in LUNA25_SCANS.items():
        direction = FLIPPED if series.endswith("1") else nd.IDENTITY
        origin = (28.0, 29.0, -30.0) if direction == FLIPPED else (-28.0, -29.0, -30.0)
        sitk.WriteImage(
            make_scan([c for c, _ in nodules], direction=direction, origin=origin),
            str(images / f"{series}.mha"),
        )
        rows += [(patient, series, c, int(y)) for c, y in nodules]
    rows.append(("100099", "1.2.840.9.99", (0.0, 0.0, 0.0), 1))  # its scan is missing
    luna25_table(rows).to_csv(root / "raw" / "luna25" / "luna25.csv", index=False)

    luna16 = root / "raw" / "luna16"
    cand = []
    for i, series in enumerate(LUNA16_SCANS):
        (luna16 / f"subset{i % 2}").mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(
            make_scan([(0.0, 0.0, 0.0)]), str(luna16 / f"subset{i % 2}" / f"{series}.mhd")
        )
        cand.append((series, 0.0, 0.0, 0.0, 1))
        cand += [(series, float(x), 10.0, 0.0, 0) for x in range(-20, 20, 4)]
    cand.append((series, 500.0, 0.0, 0.0, 1))  # outside the scan
    pd.DataFrame(cand, columns=["seriesuid", "coordX", "coordY", "coordZ", "class"]).to_csv(
        luna16 / "candidates_V2.csv", index=False
    )
    pd.DataFrame(
        {"Series UID": list(LUNA16_SCANS), "Subject ID": list(LUNA16_SCANS.values())}
    ).to_csv(luna16 / "lidc.csv", index=False)
    cfg = {
        "extends": "base.yaml",
        "seed": 7,
        "run_name": "nodule_patches",
        "paths": {"reports_dir": str(root / "reports")},
        "data": {
            "patient_col": PATIENT,
            "label_col": "label",
            "nodule_patients": str(root / "processed" / "patches" / "patients.csv"),
            "patches_dir": str(root / "processed" / "patches"),
            "splits_json": str(root / "processed" / "splits.json"),
        },
        "split": {
            "file": str(root / "processed" / "splits.csv"),
            "test_size": 0.25,
            "val_size": 0.2,
        },
        "datasets": {
            "luna25": {
                "csv": str(root / "raw" / "luna25" / "luna25.csv"),
                "images_dir": str(images),
            },
            "luna16": {"scans_dir": str(luna16), "candidates": str(luna16 / "candidates_V2.csv")},
        },
        "patches": {
            **PCFG,
            "luna25": True,
            "luna16": True,
            "luna16_patient_map": {
                "path": str(luna16 / "lidc.csv"),
                "series_col": "Series UID",
                "patient_col": "Subject ID",
            },
            "luna16_negatives_per_scan": 3,
        },
        "augment": AUGMENT,
    }
    (root / "configs").mkdir()
    (root / "configs" / "base.yaml").write_text(yaml.safe_dump({"seed": 7}))
    path = root / "configs" / "nodules.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """``make patches`` on the synthetic tree: patient table, make split, build."""
    from lungrisk.common.config import load_config

    root = tmp_path_factory.mktemp("nodules")
    config = build_tree(root)
    nd.main(["--config", str(config), "--tables-only"])
    cfg = load_config(config)
    make_split([cfg])
    counts = nd.build(cfg)
    return root, cfg, counts


def test_build_writes_patches_splits_and_counts(built):
    root, cfg, counts = built
    patient_col = PATIENT
    patches = nd.load_patch_table(cfg)
    assert set(patches["dataset"]) == {"luna25", "luna16"}
    # LUNA25: 2 nodules x 10 scans; LUNA16: 6 x (1 nodule + 3 sampled negatives)
    assert (patches["dataset"] == "luna25").sum() == 20
    assert (patches["dataset"] == "luna16").sum() == 24
    folder = root / "processed" / "patches" / nd.PATCHES_SUBDIR
    for pid in patches["patch_id"].head(5):
        arr = np.load(folder / f"{pid}.npy")
        assert arr.shape == (64, 64, 64) and arr.dtype == np.float16
    nodule = patches[(patches["dataset"] == "luna16") & (patches["label"] == 1)].iloc[0]
    arr = np.load(folder / f"{nodule['patch_id']}.npy").astype(np.float32)
    np.testing.assert_allclose(blob_centre(arr), [31.5] * 3, atol=0.75)

    failures = pd.read_csv(root / "processed" / "patches" / nd.FAILURES_FILE)
    assert sorted(failures["status"]) == ["missing_scan", "outside_scan"]

    splits = nd.load_splits(cfg["data"]["splits_json"], patient_col=patient_col)
    shared = load_split(cfg["split"]["file"], patient_col=patient_col)
    nd.check_against_shared_split(splits, shared, patient_col=patient_col)
    with_split = nd.attach_splits(patches, splits, patient_col=patient_col)
    assert_no_patient_overlap(
        *(with_split[with_split[SPLIT_COL] == s] for s in nd.SPLITS), patient_col=patient_col
    )
    assert counts["patches"].sum() == len(patches)
    assert set(counts["split"]) == {"train", "val", "test"}
    metrics = json.loads(next((root / "reports" / "runs").glob("*/metrics.json")).read_text())
    assert metrics["patch_status"]["extracted"] == 44
    assert all(p not in json.dumps(metrics) for p in LUNA16_SCANS.values())  # aggregates only
    assert metrics["class_counts"]["luna25"]["train"]["patches"] == int(
        counts.query("dataset == 'luna25' and split == 'train'")["patches"].iloc[0]
    )


def test_rerun_skips_patches_and_refuses_other_settings(built, capsys):
    root, cfg, _ = built
    folder = root / "processed" / "patches" / nd.PATCHES_SUBDIR
    stamp = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    nd.main(["--config", str(root / "configs" / "nodules.yaml")])
    out = capsys.readouterr().out
    assert "Class counts per split" in out and "malignant" in out and "non-nodule" in out
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == stamp  # nothing redone
    other = {**cfg, "patches": {**cfg["patches"], "hu_window": [-1200, 600]}}
    with pytest.raises(ValueError, match="other settings"):
        nd.build(other)


def test_parallel_extraction_gives_the_same_patches(built, tmp_path):
    root, cfg, _ = built
    patches = nd.load_patch_table(cfg)
    scans = nd.scan_paths(cfg, ["luna25", "luna16"])
    status = nd.extract_patches(patches.head(8), scans, tmp_path, cfg["patches"], workers=2)
    assert set(status["status"]) == {"extracted"}
    folder = root / "processed" / "patches" / nd.PATCHES_SUBDIR
    for pid in patches["patch_id"].head(8):
        np.testing.assert_array_equal(
            np.load(tmp_path / nd.PATCHES_SUBDIR / f"{pid}.npy"), np.load(folder / f"{pid}.npy")
        )
    with pytest.raises(ValueError, match="workers"):
        nd.extract_patches(patches, scans, tmp_path, cfg["patches"], workers=0)


def test_patch_ids_stay_text(tmp_path):
    cfg = {"data": {"patches_dir": str(tmp_path), "patient_col": PATIENT}}
    pd.DataFrame(
        {"patch_id": ["0012345678901234"], PATIENT: ["007"], "series_uid": ["1.0"]}
    ).to_csv(tmp_path / nd.PATCH_TABLE, index=False)
    table = nd.load_patch_table(cfg)
    assert table["patch_id"].iloc[0] == "0012345678901234" and table[PATIENT].iloc[0] == "007"


# --- datasets ---------------------------------------------------------------------------


def held_out(data):
    """The test set, or the validation set if this tiny cohort has no test patches."""
    return next(data[name] for name in ("test", "val") if len(data[name]))


def test_3d_datasets_shapes_labels_and_centre_crop(built):
    _, cfg, _ = built
    data = nd.nodule_datasets(cfg, "luna25")
    assert set(data) == set(nd.SPLITS) and sum(len(d) for d in data.values()) == 20
    train, test = data["train"], held_out(data)
    item = train[0]
    assert item["image"].shape == (1, 48, 48, 48) and item["image"].dtype.is_floating_point
    assert float(item["image"].min()) >= 0.0 and float(item["image"].max()) <= 1.0
    assert float(item["label"]) in (0.0, 1.0) and item["patient"] in set(train.patients)

    patch = np.load(test.files[0]).astype(np.float32)
    np.testing.assert_array_equal(test[0]["image"].numpy()[0], patch[8:56, 8:56, 8:56])
    assert set(test.patients).isdisjoint(train.patients)


def test_training_augmentation_is_seeded_by_epoch_and_index(built):
    _, cfg, _ = built
    train = nd.nodule_datasets(cfg, "luna25")["train"]
    first = train[1]["image"]
    np.testing.assert_array_equal(train[1]["image"], first)  # same epoch + index: same item
    assert not np.array_equal(train[2]["image"], first)
    train.set_epoch(1)
    assert not np.array_equal(train[1]["image"], first)  # another epoch: another draw
    train.set_epoch(0)
    np.testing.assert_array_equal(train[1]["image"], first)


def test_2d_datasets_take_the_three_central_slices(built):
    _, cfg, _ = built
    data = nd.nodule_datasets(cfg, "luna16", dims=2)
    test = held_out(data)
    image = test[0]["image"].numpy()
    assert image.shape == (3, 48, 48)
    patch = np.load(test.files[0]).astype(np.float32)
    np.testing.assert_array_equal(image[0], patch[32, 8:56, 8:56])  # axial
    np.testing.assert_array_equal(image[1], patch[8:56, 32, 8:56])  # coronal
    np.testing.assert_array_equal(image[2], patch[8:56, 8:56, 32])  # sagittal
    assert data["train"][0]["image"].shape == (3, 48, 48)


def test_dataloader_batches(built):
    from torch.utils.data import DataLoader

    _, cfg, _ = built
    train = nd.nodule_datasets(cfg, "luna25")["train"]
    batch = next(iter(DataLoader(train, batch_size=2)))
    assert batch["image"].shape == (2, 1, 48, 48, 48) and batch["label"].shape == (2,)


def test_flips_and_rotations_keep_the_patch_centre(tmp_path):
    """A blob symmetric about the patch centre is unchanged by any flip / quarter turn."""
    patch = np.zeros((16, 16, 16), np.float32)
    patch[6:10, 5:11, 5:11] = 1.0  # symmetric about index 7.5 on every axis
    np.save(tmp_path / "p.npy", patch)
    acfg = {**AUGMENT, "crop": 16, "flip_prob": 1.0, "rotate90_prob": 1.0, "intensity_shift": 0}
    transform = nd.make_patch_transform(acfg, train=True)
    ds = nd.NodulePatchDataset([tmp_path / "p.npy"] * 4, [0] * 4, ["a"] * 4, transform=transform)
    for i in range(4):
        np.testing.assert_array_equal(ds[i]["image"].numpy()[0], patch)
    np.testing.assert_array_equal(np.load(tmp_path / "p.npy"), patch)  # file not modified


def test_flips_really_flip(tmp_path):
    patch = np.zeros((8, 8, 8), np.float32)
    patch[1, 2, 3] = 1.0
    np.save(tmp_path / "p.npy", patch)
    acfg = {
        "crop": 8,
        "flip_axes": [2],
        "flip_prob": 1.0,
        "rotate90_planes": [],
        "intensity_shift": 0.0,
    }
    ds = nd.NodulePatchDataset(
        [tmp_path / "p.npy"], [1], ["a"], transform=nd.make_patch_transform(acfg, train=True)
    )
    np.testing.assert_array_equal(ds[0]["image"].numpy()[0], patch[:, :, ::-1])


def test_intensity_shift_stays_in_unit_range(tmp_path):
    patch = np.linspace(0, 1, 8**3, dtype=np.float32).reshape(8, 8, 8)
    np.save(tmp_path / "p.npy", patch)
    acfg = {
        "crop": 8,
        "flip_axes": [],
        "rotate90_planes": [],
        "intensity_shift": 0.3,
        "intensity_prob": 1.0,
    }
    ds = nd.NodulePatchDataset(
        [tmp_path / "p.npy"] * 6,
        [0] * 6,
        ["a"] * 6,
        transform=nd.make_patch_transform(acfg, train=True),
    )
    shifts = []
    for i in range(6):
        image = ds[i]["image"].numpy()[0]
        assert image.min() >= 0.0 and image.max() <= 1.0
        shifts.append(float(image[4, 4, 4] - patch[4, 4, 4]))
    assert max(abs(s) for s in shifts) > 0 and max(abs(s) for s in shifts) <= 0.3 + 1e-6


@pytest.mark.parametrize(
    "change",
    [
        {"crop": 0},
        {"flip_axes": [3]},
        {"rotate90_planes": [[1, 1]]},
        {"intensity_shift": -1},
        {"flip_prob": 2},
    ],
)
def test_make_patch_transform_rejects_bad_settings(change):
    with pytest.raises(ValueError):
        nd.make_patch_transform({**AUGMENT, **change}, train=True)
    with pytest.raises(ValueError):
        nd.make_patch_transform(AUGMENT, train=False, dims=1)


def test_central_slices_numpy_and_torch():
    import torch

    cube = np.arange(4**3, dtype=np.float32).reshape(1, 4, 4, 4)
    out = nd.central_slices(cube)
    assert out.shape == (3, 4, 4)
    np.testing.assert_array_equal(out[0], cube[0, 2])
    np.testing.assert_array_equal(nd.central_slices(torch.from_numpy(cube)).numpy(), out)
    with pytest.raises(ValueError):
        nd.central_slices(np.zeros((1, 4, 4, 5)))


def test_dataset_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        nd.NodulePatchDataset(["a.npy"], [0, 1], ["p"])
