"""Stage 4 Grad-CAM for the 3D nodule model and its randomised-weights sanity check
(torch process; synthetic patches only)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import PATCH_CROP, make_patch_tree

import lungrisk.explain.nodules as nodules
from lungrisk.ct.train import train_nodule_model
from lungrisk.explain.nodules import (
    DEFAULTS,
    explain_nodules,
    heatmaps_differ,
    main,
    nodule_settings,
    orthogonal_slices,
    patch_cam_figure,
    plot_patch_cam,
    plot_sanity_histogram,
    sanity_summary,
)
from lungrisk.explain.wording import HIGHER, forbidden_words

PNG = b"\x89PNG\r\n\x1a\n"


# --- unit tests -------------------------------------------------------------------------


def test_orthogonal_slices_through_the_centre():
    vol = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    before = vol.copy()
    views = orthogonal_slices(vol)
    assert list(views) == ["axial", "coronal", "sagittal"]
    np.testing.assert_array_equal(views["axial"], vol[2])
    np.testing.assert_array_equal(views["coronal"], vol[:, 2])
    np.testing.assert_array_equal(views["sagittal"], vol[:, :, 3])
    views = orthogonal_slices(vol, (0, 4, 5))
    np.testing.assert_array_equal(views["sagittal"], vol[:, :, 5])
    np.testing.assert_array_equal(vol, before)


@pytest.mark.parametrize(
    ("vol", "centre", "match"),
    [
        (np.zeros((4, 4)), None, "3-D"),
        (np.zeros((4, 4, 4)), (4, 0, 0), "outside"),
        (np.zeros((4, 4, 4)), (0, -1, 0), "outside"),
    ],
)
def test_orthogonal_slices_errors(vol, centre, match):
    with pytest.raises(ValueError, match=match):
        orthogonal_slices(vol, centre)


def test_plot_patch_cam(tmp_path):
    rng = np.random.default_rng(0)
    patch, cam = rng.random((8, 8, 8)), np.zeros((8, 8, 8))
    cam[4, 4, 4] = 1.0
    path = plot_patch_cam(patch, cam, tmp_path / "f" / "x.png", title="t", footer="f")
    assert path.read_bytes()[:8] == PNG
    with pytest.raises(ValueError, match="same shape"):
        plot_patch_cam(patch, cam[:4], tmp_path / "y.png", title="t")
    with pytest.raises(ValueError, match="scaled"):
        plot_patch_cam(patch, cam * 3, tmp_path / "y.png", title="t")


def test_heatmaps_differ():
    rng = np.random.default_rng(1)
    a = rng.random((6, 6, 6))
    before = a.copy()
    assert heatmaps_differ(a, 2 * a, max_spearman=0.5) == (pytest.approx(1.0), False)
    rho, changed = heatmaps_differ(a, rng.random((6, 6, 6)), max_spearman=0.5)
    assert abs(rho) < 0.3 and changed is True
    rho, changed = heatmaps_differ(a, np.zeros_like(a), max_spearman=0.5)  # one flat
    assert np.isnan(rho) and changed is True
    rho, changed = heatmaps_differ(np.zeros_like(a), np.ones_like(a), max_spearman=0.5)
    assert np.isnan(rho) and changed is None  # both flat: nothing to compare
    assert heatmaps_differ(a, a, max_spearman=1.0)[1] is False  # rho 1 is never below 1
    np.testing.assert_array_equal(a, before)


def test_sanity_summary():
    out = sanity_summary([0.1, 0.9, np.nan, np.nan], [True, False, True, None], max_spearman=0.5)
    assert out["n_patches"] == 4 and out["n_compared"] == 3 and out["n_changed"] == 2
    assert out["n_valid_spearman"] == 2 and out["spearman_median"] == pytest.approx(0.5)
    assert out["heatmaps_changed"] is True  # 2 of 3 comparable patches changed
    assert sanity_summary([0.9, 0.2], [False, True], max_spearman=0.5)["heatmaps_changed"] is False
    flat = sanity_summary([np.nan], [None], max_spearman=0.5)
    assert flat["heatmaps_changed"] is False and "spearman_median" not in flat
    with pytest.raises(ValueError, match="same length"):
        sanity_summary([0.1], [True, False], max_spearman=0.5)


def test_plot_sanity_histogram(tmp_path):
    path = plot_sanity_histogram([0.1, np.nan, 0.7], tmp_path / "h.png", max_spearman=0.5)
    assert path.read_bytes()[:8] == PNG
    plot_sanity_histogram([np.nan], tmp_path / "empty.png", max_spearman=0.5)


def test_nodule_settings():
    assert nodule_settings({"explain": {}}) == DEFAULTS
    assert DEFAULTS["target_layer"] == "layer4"  # the last convolutional block
    given = nodule_settings({"explain": {"nodule": {"max_patches": 3, "device": "cpu"}}})
    assert given["max_patches"] == 3 and given["batch_size"] == DEFAULTS["batch_size"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"layer": "layer4"}, "Unknown"),
        ({"target_layer": ""}, "target_layer"),
        ({"max_patches": 0}, "max_patches"),
        ({"max_patches": 1.5}, "max_patches"),
        ({"max_patches": True}, "max_patches"),
        ({"batch_size": 0}, "batch_size"),
        ({"sanity_max_spearman": 1.5}, "sanity_max_spearman"),
        ({"sanity_max_spearman": -1}, "sanity_max_spearman"),
        ({"sanity_max_spearman": True}, "sanity_max_spearman"),
    ],
)
def test_nodule_settings_errors(change, match):
    with pytest.raises(ValueError, match=match):
        nodule_settings({"explain": {"nodule": change}})


# --- end to end on a trained 3D nodule run ---------------------------------------------


@pytest.fixture(scope="module")
def nodule_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("nodule_explain")
    cfg = make_patch_tree(root, n_per_label=(10, 8), luna16=False)
    cfg["train"]["epochs"] = 2
    result = train_nodule_model(cfg)
    explain_cfg = {
        **cfg,
        "run_name": "explain_test",
        "paths": {**cfg["paths"], "explanations_dir": str(root / "explanations")},
        "explain": {
            "nodule_run": "latest",
            # layer4 is 1x1x1 on the 16^3 synthetic patches; layer2 is a 4x4x4 grid.
            "nodule": {"target_layer": "layer2", "batch_size": 4, "device": "cpu"},
        },
    }
    return explain_cfg, result


@pytest.fixture(scope="module")
def explained(nodule_run):
    cfg, _ = nodule_run
    return explain_nodules(cfg)


def explain_runs(cfg):
    root = Path(cfg["paths"]["reports_dir"]) / "runs"
    return sorted(p.name for p in root.iterdir() if p.name.endswith("_nodules"))


def with_nodule(cfg, **settings):
    return {
        **cfg,
        "explain": {**cfg["explain"], "nodule": {**cfg["explain"]["nodule"], **settings}},
    }


def test_maps_and_both_figures_for_every_test_patch(nodule_run, explained):
    cfg, result = nodule_run
    patches = pd.read_csv(result.patch_predictions_path, dtype={"patch_id": str})
    test = patches[patches["split"] == "test"]
    table = pd.read_csv(explained.table_path, dtype={"patch_id": str, "patient_id": str})
    assert list(table["patch_id"]) == list(test["patch_id"])
    np.testing.assert_allclose(table["prob"], test["prob"], atol=1e-6)  # reproduced
    assert str(explained.explanations_dir).startswith(cfg["paths"]["explanations_dir"])
    for _, row in table.iterrows():
        for col in ("map_path", "random_map_path"):
            m = np.load(row[col])
            assert m.shape == (PATCH_CROP,) * 3 and m.dtype == np.float16
            assert m.min() >= 0 and m.max() <= 1
        for col in ("figure_path", "random_figure_path"):
            assert Path(row[col]).read_bytes()[:8] == PNG
            assert row["patch_id"] not in row[col] and "SYNPT" not in row[col]
    assert explained.feature_map_grid == (4, 4, 4)
    assert explained.n_patches == len(test)


def test_reports_hold_only_aggregates(nodule_run, explained):
    _, result = nodule_run
    files = sorted(
        p.relative_to(explained.run_dir).as_posix() for p in explained.run_dir.rglob("*")
    )
    assert "figures/gradcam_sanity_spearman.png" in files
    assert not any("map" in f or f.startswith("figures/gradcam_0") for f in files)
    text = "".join((explained.run_dir / f).read_text() for f in ("explanations.json", "run.log"))
    patch_ids = pd.read_csv(result.patch_predictions_path, dtype={"patch_id": str})["patch_id"]
    assert "SYNPT" not in text and not any(p in text for p in patch_ids)


def test_summary_matches_the_per_patch_table(explained):
    summary = json.loads((explained.run_dir / "explanations.json").read_text())["nodule"]
    table = pd.read_csv(explained.table_path)
    assert summary["target_layer"] == "layer2" and summary["feature_map_grid"] == [4, 4, 4]
    assert summary["n_explained_patches"] == len(table)
    assert summary["n_explained_patients"] == table["patient_id"].nunique()
    assert summary["max_abs_prob_difference"] < 1e-4
    sanity = summary["sanity_check"]
    assert sanity == explained.sanity
    assert sanity["n_changed"] == int((table["heatmap_changed"] == True).sum())  # noqa: E712
    rho = table["random_model_spearman"].dropna()
    assert sanity["spearman_median"] == pytest.approx(rho.median())
    assert (table.loc[rho.index, "heatmap_changed"] == (rho < 0.5)).all()


def test_randomised_weights_change_the_heatmaps(explained):
    """The randomised network gives other maps than the trained one on every patch."""
    table = pd.read_csv(explained.table_path)
    rho = table["random_model_spearman"]
    assert rho.notna().all() and (rho < 0.999).all()
    for _, row in table.iterrows():
        assert not np.array_equal(np.load(row["map_path"]), np.load(row["random_map_path"]))


def test_the_check_flags_maps_that_do_not_change(nodule_run, monkeypatch):
    """Known answer: if the "randomised" model kept the trained weights, every heatmap is
    unchanged and the sanity check is not passed."""
    cfg, result = nodule_run
    real = nodules.build_patch_model

    def trained_weights(model_cfg):
        model = real(model_cfg)
        model.load_state_dict(torch.load(result.model_path, weights_only=True))
        return model

    monkeypatch.setattr(nodules, "build_patch_model", trained_weights)
    out = explain_nodules(with_nodule(cfg, max_patches=3, save_figures=False))
    assert out.sanity["n_changed"] == 0 and out.sanity["heatmaps_changed"] is False
    assert out.sanity["spearman_min"] == pytest.approx(1.0)


def test_same_seed_same_maps(nodule_run, explained):
    cfg, _ = nodule_run
    again = explain_nodules(with_nodule(cfg, save_figures=False))
    a, b = pd.read_csv(explained.table_path), pd.read_csv(again.table_path)
    np.testing.assert_allclose(a["random_model_spearman"], b["random_model_spearman"])
    np.testing.assert_allclose(a["cam_max"], b["cam_max"])


def test_max_patches_without_sanity_check_or_figures(nodule_run):
    cfg, _ = nodule_run
    out = explain_nodules(with_nodule(cfg, max_patches=2, sanity_check=False, save_figures=False))
    table = pd.read_csv(out.table_path)
    assert len(table) == 2 and out.sanity is None
    assert "random_map_path" not in table and "figure_path" not in table
    assert not (out.explanations_dir / "figures").exists()
    assert not (out.run_dir / "figures" / "gradcam_sanity_spearman.png").exists()
    assert (
        json.loads((out.run_dir / "explanations.json").read_text())["nodule"]["sanity_check"]
        is None
    )


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"target_layer": "layer4"}, "1x1x1"),  # too coarse for the 16^3 synthetic patches
        ({"target_layer": "nope"}, "not a layer"),
        ({"max_patches": 0}, "max_patches"),
    ],
)
def test_bad_settings_fail_before_a_run_starts(nodule_run, settings, match):
    cfg, _ = nodule_run
    before = explain_runs(cfg)
    with pytest.raises(ValueError, match=match):
        explain_nodules(with_nodule(cfg, **settings))
    assert explain_runs(cfg) == before


def edit_json(path, **changes):
    original = path.read_text()
    path.write_text(json.dumps({**json.loads(original), **changes}))
    return original


@pytest.mark.parametrize(
    ("changes", "match"), [({"dims": 2}, "2D baseline"), ({"task": "other"}, "not a nodule")]
)
def test_runs_that_are_not_3d_nodule_runs_are_refused(nodule_run, changes, match):
    cfg, result = nodule_run
    path = result.run_dir / "artifacts.json"
    original = edit_json(path, **changes)
    try:
        before = explain_runs(cfg)
        with pytest.raises(ValueError, match=match):
            explain_nodules(cfg)
        assert explain_runs(cfg) == before
    finally:
        path.write_text(original)


def test_swapped_weights_are_refused(nodule_run, tmp_path):
    cfg, result = nodule_run
    backup = tmp_path / "model.pt"
    shutil.copy(result.model_path, backup)
    torch.manual_seed(123)
    torch.save(
        nodules.build_patch_model({"architecture": "resnet18_3d"}).state_dict(), result.model_path
    )
    try:
        with pytest.raises(ValueError, match="does not reproduce"):
            explain_nodules(cfg)
    finally:
        shutil.copy(backup, result.model_path)


def test_missing_patch_files_are_refused(nodule_run, tmp_path):
    cfg, result = nodule_run
    patches = pd.read_csv(result.patch_predictions_path, dtype={"patch_id": str})
    first = patches.query("split == 'test'")["patch_id"].iloc[0]
    path = Path(cfg["data"]["patches_dir"]) / "patches" / f"{first}.npy"
    moved = tmp_path / path.name
    shutil.move(path, moved)
    try:
        with pytest.raises(FileNotFoundError, match="1 test patch file"):
            explain_nodules(cfg)
    finally:
        shutil.move(moved, path)


def test_outputs_say_associated_with_higher_predicted_risk(nodule_run, explained, tmp_path, capsys):
    cfg, _ = nodule_run
    text = (explained.run_dir / "explanations.json").read_text()
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(with_nodule(cfg, max_patches=2, save_figures=False)))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "Sanity check, randomised weights" in out and "not for clinical use" in out
    text += out
    assert HIGHER in text
    assert forbidden_words(text) == []


def test_patch_cam_figure_is_not_saved_anywhere(tmp_path):
    rng = np.random.default_rng(0)
    patch, cam = rng.random((8, 8, 8)), rng.random((8, 8, 8))
    fig = patch_cam_figure(patch, cam, title="nodule", footer="footer")
    assert len(fig.axes) == 7  # 2 x 3 slices and the colour bar
    assert HIGHER in fig._suptitle.get_text()
    with pytest.raises(ValueError, match="same shape"):
        patch_cam_figure(patch, cam[:4], title="x")
    assert list(tmp_path.iterdir()) == []
