"""notebooks/01_data_audit.ipynb runs end to end on a synthetic LUNA16 / LUNA25 / NLST tree.

The notebook's code cells are executed in order (no Jupyter needed) with
``LUNGRISK_AUDIT_CONFIG`` pointing at a config whose paths are all under tmp_path.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import SimpleITK as sitk
import yaml
from conftest import write_dicom_series

from lungrisk.common.coordinates import ImageGeometry
from lungrisk.common.datasets import LUNA25_COLS

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "01_data_audit.ipynb"
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
FLIPPED = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)

LUNA16_UIDS = ("1.3.6.1.4.1.9328.50.1.1", "1.3.6.1.4.1.9328.50.1.2")
LUNA25_UIDS = ("1.2.840.113654.2.70.1.1", "1.2.840.113654.2.70.1.2", "1.2.840.113654.2.70.1.3")
PATIENTS = ("000101", "000202")


def code_cells() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def make_scan(path: Path, spacing, *, direction=IDENTITY, size=(32, 32, 16)) -> ImageGeometry:
    image = sitk.Image(size, sitk.sitkInt16)
    image.SetSpacing(spacing)
    image.SetOrigin((-110.0, -95.0, -240.0))
    image.SetDirection(direction)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    return ImageGeometry.from_image(image)


def build_luna16(root: Path) -> dict:
    geo = [
        make_scan(root / f"subset{i}" / f"{uid}.mhd", spacing)
        for i, (uid, spacing) in enumerate(
            zip(LUNA16_UIDS, [(0.7, 0.7, 2.5), (0.6, 0.6, 1.25)], strict=True)
        )
    ]
    centres = [geo[0].voxel_to_world(v) for v in ([10, 12, 5], [20, 20, 8])]
    centres.append(geo[1].voxel_to_world([16, 16, 4]))
    ann = pd.DataFrame(centres, columns=["coordX", "coordY", "coordZ"])
    ann.insert(0, "seriesuid", [LUNA16_UIDS[0], LUNA16_UIDS[0], LUNA16_UIDS[1]])
    ann["diameter_mm"] = [4.5, 8.0, 12.0]
    ann.to_csv(root / "annotations.csv", index=False)
    cand = pd.concat([ann.drop(columns="diameter_mm")] * 2, ignore_index=True)
    cand["class"] = [1, 1, 1, 0, 0, 0]
    cand.to_csv(root / "candidates_V2.csv", index=False)
    return {
        "scans_dir": str(root),
        "annotations": str(root / "annotations.csv"),
        "candidates": str(root / "candidates_V2.csv"),
    }


def build_luna25(root: Path) -> dict:
    images = root / "luna25_images"
    geo = [
        make_scan(images / f"{uid}.mha", (0.7, 0.7, 1.0), direction=direction)
        for uid, direction in zip(LUNA25_UIDS, [IDENTITY, FLIPPED, IDENTITY], strict=True)
    ]
    rows = [  # patient, scan, date, voxel, nodule, label, age
        (PATIENTS[0], 0, "20000102", [10, 10, 5], "000101_1", 0, 61),
        (PATIENTS[0], 1, "20010110", [11, 10, 5], "000101_1", 0, 62),
        (PATIENTS[0], 1, "20010110", [25, 5, 12], "000101_2", 1, 62),
        (PATIENTS[1], 2, "19990505", [3, 28, 2], "000202_1", 0, None),
    ]
    table = []
    for i, (pid, scan, date, voxel, nodule, label, age) in enumerate(rows):
        x, y, z = geo[scan].voxel_to_world(voxel)
        uid = LUNA25_UIDS[scan]
        table.append([pid, uid, date, x, y, z, 1, f"{nodule}_{i}", nodule, label, age, "Male"])
    pd.DataFrame(table, columns=list(LUNA25_COLS)).to_csv(root / "luna25.csv", index=False)
    return {"csv": str(root / "luna25.csv"), "images_dir": str(images)}


def build_nlst(root: Path) -> dict:
    for patient, thickness in (("100001", 3.0), ("100002", None)):
        image = sitk.Image((8, 8, 5), sitk.sitkInt16)
        image.SetSpacing((0.7, 0.7, 2.5))
        folder = root / patient / "01-02-1999-NA-CT-12345" / "2.000000-SERIES-67890"
        write_dicom_series(image, folder, thickness=thickness)
    return {"dicom_root": str(root)}


def write_config(root: Path, datasets: dict) -> Path:
    cfg = {
        "seed": 42,
        "run_name": "data_audit",
        "paths": {"reports_dir": str(root / "reports")},
        "datasets": datasets,
        "audit": {
            "figures_dir": str(root / "reports" / "figures"),
            "max_scans": None,
            "nlst_max_series": 10,
        },
    }
    path = root / "audit.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def run_notebook(config: Path, cwd: Path, monkeypatch) -> dict:
    monkeypatch.setenv("LUNGRISK_AUDIT_CONFIG", str(config))
    monkeypatch.chdir(cwd)  # nothing may be written to the repository
    namespace: dict = {"__name__": "__audit_notebook__"}
    for i, source in enumerate(code_cells()):
        exec(compile(source, f"{NOTEBOOK.name}[code {i}]", "exec"), namespace)
    (run_dir,) = (cwd / "reports" / "runs").iterdir()
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def test_notebook_is_stored_without_outputs():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)


@pytest.fixture(scope="module")
def synthetic_tree(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("audit")
    datasets = {
        "luna16": build_luna16(root / "raw" / "luna16"),
        "luna25": build_luna25(root / "raw" / "luna25"),
        "nlst": build_nlst(root / "raw" / "nlst"),
    }
    return root, write_config(root, datasets)


def test_notebook_audits_all_three_datasets(synthetic_tree, monkeypatch, capsys):
    root, config = synthetic_tree
    metrics = run_notebook(config, root, monkeypatch)["audit"]

    luna16 = metrics["luna16"]
    assert luna16["counts"] == {
        "scan_files": 2,
        "nodules": 3,
        "scans_with_nodules": 2,
        "candidates": 6,
        "candidate_scans": 2,
        "candidates_nodule": 3,
        "candidates_not_nodule": 3,
    }
    assert luna16["nodules_inside_scan"] == {"True": 3}  # world -> voxel lands in the scan
    assert luna16["nodule_diameter_mm"]["max"] == 12.0
    assert (luna16["spacing_z_mm"]["min"], luna16["spacing_z_mm"]["max"]) == (1.25, 2.5)

    luna25 = metrics["luna25"]
    assert luna25["counts"]["patients"] == 2 and luna25["counts"]["scans"] == 3
    assert luna25["counts"]["series_in_several_patients"] == 0
    assert luna25["label_rows"] == {"0": 3, "1": 1}
    assert luna25["label_nodules"] == {"0": 2, "1": 1}
    assert luna25["label_patients"] == {"0": 1, "1": 1}
    assert luna25["coords_inside_scan"] == {"True": 4}  # also in the flipped scan
    assert luna25["age"]["n"] == 3 and luna25["age"]["n_missing"] == 1

    nlst = metrics["nlst"]
    assert nlst["series"] == 2 and nlst["patients"] == 2
    assert (nlst["slice_thickness_mm"]["min"], nlst["slice_thickness_mm"]["max"]) == (2.5, 3.0)
    assert nlst["slice_spacing_mm"]["mean"] == pytest.approx(2.5)

    figures = {p.name for p in (root / "reports" / "figures").iterdir()}
    assert figures >= {
        "audit_luna16_inplane_spacing.png",
        "audit_luna16_slice_spacing.png",
        "audit_luna16_nodule_diameter.png",
        "audit_luna16_candidate_class.png",
        "audit_luna25_inplane_spacing.png",
        "audit_luna25_slice_spacing.png",
        "audit_luna25_label.png",
        "audit_luna25_missing.png",
        "audit_nlst_slices.png",
    }

    # Aggregates only: no patient IDs or scan UIDs in the metrics or the printed output.
    saved = json.dumps(metrics)
    printed = capsys.readouterr().out
    for identifier in (*PATIENTS, *LUNA16_UIDS, *LUNA25_UIDS, "100001", "000101_1"):
        assert identifier not in saved
        assert identifier not in printed


def test_notebook_runs_when_no_dataset_is_present(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "raw"
    config = write_config(
        tmp_path,
        {
            "luna16": {
                "scans_dir": str(missing / "luna16"),
                "annotations": str(missing / "luna16" / "annotations.csv"),
                "candidates": str(missing / "luna16" / "candidates_V2.csv"),
            },
            "luna25": {"csv": str(missing / "x.csv"), "images_dir": str(missing / "img")},
            "nlst": {"dicom_root": str(missing / "nlst")},
        },
    )
    metrics = run_notebook(config, tmp_path, monkeypatch)["audit"]
    assert metrics == {"luna16": {"counts": {"scan_files": 0}}}
    out = capsys.readouterr().out
    assert "LUNA16 not found" in out and "LUNA25 CSV not found" in out
    assert "NLST DICOM root not found" in out
