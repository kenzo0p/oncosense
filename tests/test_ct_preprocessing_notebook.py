"""notebooks/02_ct_preprocessing.ipynb runs end to end on a synthetic CT cache.

Synthetic chest phantoms are cached with the folder pipeline (threshold lung mask, so no
lungmask weights are needed), then the notebook's code cells are executed in order (no
Jupyter needed) with ``LUNGRISK_CT_CACHE`` / ``LUNGRISK_CT_ANNOTATIONS`` pointing at them.
"""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from conftest import PHANTOM_HU, make_chest_phantom

from lungrisk.ct.preprocess import discover_scans, run_preprocessing, write_run_outputs

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "02_ct_preprocessing.ipynb"
UIDS = tuple(f"1.3.6.1.4.1.9328.50.77.{i}" for i in range(1, 5))  # made up
NODULES_XYZ = ((20, 28, 18), (40, 24, 14), (24, 30, 20), (44, 30, 16))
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
NODULE_VALUE = (PHANTOM_HU["nodule"] - PCFG["hu_window"][0]) / np.ptp(PCFG["hu_window"])


def code_cells() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def run_notebook(monkeypatch, cwd: Path, cache: Path, annotations: Path | None) -> dict:
    monkeypatch.setenv("LUNGRISK_CT_CACHE", str(cache))
    if annotations is None:
        monkeypatch.delenv("LUNGRISK_CT_ANNOTATIONS", raising=False)
    else:
        monkeypatch.setenv("LUNGRISK_CT_ANNOTATIONS", str(annotations))
    monkeypatch.delenv("LUNGRISK_CT_N_SCANS", raising=False)
    monkeypatch.chdir(cwd)
    namespace: dict = {"__name__": "__ct_preprocessing_notebook__"}
    for i, source in enumerate(code_cells()):
        exec(compile(source, f"{NOTEBOOK.name}[code {i}]", "exec"), namespace)
    return namespace


def all_files(root: Path) -> dict[str, float]:
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def build_cache(root: Path, pcfg: dict) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """Four phantom scans as LUNA16-style ``<seriesuid>.mhd`` files, cached; plus an
    annotations.csv with each phantom's nodule centre (world mm)."""
    raw, cache = root / "raw", root / "cache"
    world = {}
    for i, (uid, nodule) in enumerate(zip(UIDS, NODULES_XYZ, strict=True)):
        image, info = make_chest_phantom(nodule_index_xyz=nodule, seed=i)
        (raw / f"subset{i % 2}").mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(raw / f"subset{i % 2}" / f"{uid}.mhd"))
        world[uid] = np.asarray(info["nodule_world"])
    results = run_preprocessing(discover_scans(raw), cache, pcfg)
    assert (results["status"] == "processed").all()
    write_run_outputs(cache, results, pcfg)
    ann = pd.DataFrame([[uid, *xyz, 6.0] for uid, xyz in world.items()])
    ann.columns = ["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"]
    ann.to_csv(root / "annotations.csv", index=False)
    return cache, root / "annotations.csv", world


@pytest.fixture(scope="module")
def synthetic_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("ct_notebook")
    cache, annotations, world = build_cache(root, PCFG)
    return root, cache, annotations, world


def test_notebook_is_stored_without_outputs():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)


def test_notebook_shows_three_scans_with_masks_and_maps_nodules(
    synthetic_cache, monkeypatch, capsys
):
    root, cache, annotations, _ = synthetic_cache
    before = all_files(root)
    ns = run_notebook(monkeypatch, root, cache, annotations)

    index = pd.read_csv(cache / "index.csv", dtype=str)
    shown = sorted(index["key"])[:3]
    assert [s.key for s in ns["scans"]] == shown
    summary = ns["cache_summary"]
    assert len(summary) == 4 and (summary["lung mask"] == "threshold").all()
    assert (summary["lung volume mL"] > 0).all()

    # One overlay per scan shown, one nodule figure per scan shown; all of them draw.
    assert len(ns["figures"]) == 3 + 3
    for fig in ns["figures"]:
        fig.savefig(io.BytesIO(), format="png")
    for scan in ns["scans"]:  # each view is the slice with the most lung in its direction
        mask = scan.lung_mask()
        x, y, z = ns["centres"][scan.key]
        assert mask[z].sum() == mask.sum(axis=(1, 2)).max()
        assert mask[:, y].sum() == mask.sum(axis=(0, 2)).max()
        assert mask[:, :, x].sum() == mask.sum(axis=(0, 1)).max() > 0

    assert ns["round_trip"]["round-trip error (voxels)"].max() < 1e-6

    nodules = ns["nodules"]
    assert sorted(nodules["key"]) == shown  # only the scans shown; one nodule each
    assert nodules["inside crop"].all()
    np.testing.assert_allclose(nodules["value at centre"], NODULE_VALUE, atol=0.02)

    assert all_files(root) == before  # nothing written or changed
    printed = capsys.readouterr().out
    assert all(uid not in printed for uid in UIDS)  # scans are named by cache key only
    assert all(key in printed for key in shown)


def test_nodule_centres_land_on_the_phantom_nodules(synthetic_cache, monkeypatch):
    """The mapping the notebook uses, checked against each phantom's own geometry."""
    root, cache, annotations, world = synthetic_cache
    ns = run_notebook(monkeypatch, root, cache, annotations)
    index = pd.read_csv(cache / "index.csv", dtype=str)
    uid_of = dict(zip(index["key"], index["scan_id"], strict=True))
    for scan in ns["scans"]:
        uid = uid_of[scan.key]
        original = scan.index_to_original(scan.world_to_index(world[uid]))
        expected = NODULES_XYZ[UIDS.index(uid)]
        np.testing.assert_allclose(original, expected, atol=1e-6)


def test_notebook_without_annotations_or_masks(tmp_path, monkeypatch, capsys):
    pcfg = {**PCFG, "lung_mask": False}
    cache, _, _ = build_cache(tmp_path, pcfg)
    ns = run_notebook(monkeypatch, tmp_path, cache, None)
    assert len(ns["figures"]) == 3 and ns["nodules"].empty
    assert ns["cache_summary"]["lung volume mL"].isna().all()
    for fig in ns["figures"]:
        fig.savefig(io.BytesIO(), format="png")
    assert "Set LUNGRISK_CT_ANNOTATIONS" in capsys.readouterr().out


def test_notebook_runs_without_a_cache(tmp_path, monkeypatch, capsys):
    ns = run_notebook(monkeypatch, tmp_path, tmp_path / "missing", tmp_path / "missing.csv")
    assert ns["figures"] == [] and ns["scans"] == [] and ns["nodules"].empty
    out = capsys.readouterr().out
    assert "No CT cache" in out and "0 cached scans" in out
    assert "file not found" in out
    assert list(tmp_path.iterdir()) == []
