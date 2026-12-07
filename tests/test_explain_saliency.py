"""Stage 4 Grad-CAM for the CT model (torch process; synthetic volumes only)."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import write_split
from torch import nn

from lungrisk.ct.models import build_ct_model
from lungrisk.ct.train import train_ct
from lungrisk.explain.saliency import (
    GradCam,
    explain_ct,
    feature_map_grid,
    main,
    map_peak,
    map_rank_correlation,
    normalize_map,
    plot_overlay,
)

SHAPE = [32, 32, 32]
CUBE = (slice(4, 12),) * 3  # positives carry a bright cube in this corner
# Arbitrary settings for synthetic volumes only; not a recommendation for real data.
PCFG = {"hu_window": [-1000, 400], "target_spacing_mm": [1.5, 1.5, 1.5], "output_shape": SHAPE}


# --- known-answer and unit tests --------------------------------------------------------


def tiny_model(fc_weight: float) -> nn.Module:
    """logit = fc_weight * mean(relu(x)): Grad-CAM at ``feat`` is proportional to the input
    when fc_weight > 0 (and all zero when < 0)."""
    feat = nn.Conv3d(1, 1, kernel_size=1, bias=False)
    fc = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        feat.weight.fill_(1.0)
        fc.weight.fill_(fc_weight)
    return nn.Sequential(
        OrderedDict(
            feat=feat,
            act=nn.ReLU(),
            pool=nn.AdaptiveAvgPool3d(1),
            flat=nn.Flatten(),
            fc=fc,
        )
    )


def test_grad_cam_known_answer_is_not_inverted():
    x = torch.zeros(1, 1, 8, 8, 8)
    x[0, 0, 2, 5, 6] = 1.0
    x[0, 0, 6, 1, 1] = 0.5
    cam = GradCam(tiny_model(1.0), "feat")(x)
    assert cam.shape == (1, 8, 8, 8)
    scaled, peak = normalize_map(cam[0])
    np.testing.assert_allclose(scaled, x[0, 0].numpy(), atol=1e-6)  # brightest = 1, not 0
    assert map_peak(scaled) == (2, 5, 6)
    assert peak > 0


def test_grad_cam_is_zero_when_nothing_pushes_towards_the_positive_class():
    x = torch.rand(2, 1, 8, 8, 8)
    cam = GradCam(tiny_model(-1.0), "feat")(x)
    assert (cam == 0).all()
    scaled, peak = normalize_map(cam[0])
    assert peak == 0.0 and (scaled == 0).all()


def test_normalize_map():
    cam = np.array([[0.0, 2.0], [1.0, 4.0]])
    before = cam.copy()
    scaled, peak = normalize_map(cam)
    np.testing.assert_allclose(scaled, cam / 4)
    assert peak == 4.0 and scaled.dtype == np.float32
    np.testing.assert_array_equal(cam, before)
    with pytest.raises(ValueError, match="NaN"):
        normalize_map(np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="non-negative"):
        normalize_map(np.array([0.0, -1.0]))


def test_map_rank_correlation():
    a = np.arange(27, dtype=float).reshape(3, 3, 3)
    assert map_rank_correlation(a, a * 5) == pytest.approx(1.0)
    assert map_rank_correlation(a, -a) == pytest.approx(-1.0)
    assert np.isnan(map_rank_correlation(a, np.zeros_like(a)))
    with pytest.raises(ValueError, match="same shape"):
        map_rank_correlation(a, a[:2])


def test_feature_map_grid_checks_the_layer():
    model = build_ct_model({"architecture": "resnet10"})
    assert feature_map_grid(model, "layer3", SHAPE) == (4, 4, 4)
    with pytest.raises(ValueError, match="1x1x1"):
        feature_map_grid(model, "layer4", [16, 16, 16])
    with pytest.raises(ValueError, match="not a layer"):
        feature_map_grid(model, "layer9", SHAPE)
    assert model.training  # mode restored


def test_plot_overlay(tmp_path):
    vol = np.random.default_rng(0).random((8, 8, 8))
    cam = np.zeros((8, 8, 8))
    cam[1, 2, 3] = 1.0
    path = plot_overlay(vol, cam, tmp_path / "o" / "x.png", title="t")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(ValueError, match="same shape"):
        plot_overlay(vol, cam[:4], tmp_path / "y.png", title="t")


# --- end to end on a trained Stage 2 run ---------------------------------------------


def build_cache(root, n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = root / "processed"
    (out / "volumes").mkdir(parents=True)
    labels = (np.arange(n) % 3 == 0).astype(int)
    rows = []
    for i, y in enumerate(labels):
        vol = np.clip(rng.normal(0.3, 0.05, SHAPE), 0, 1).astype(np.float32)
        if y:
            vol[CUBE] += 0.5
        path = out / "volumes" / f"vol_{i:06d}.npy"
        np.save(path, np.clip(vol, 0, 1))
        rows.append({"patient_id": f"SAL{i:04d}", "label": int(y), "volume_path": str(path)})
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    (out / "preprocess.yaml").write_text(yaml.safe_dump(PCFG))
    return out


@pytest.fixture(scope="module")
def ct_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("saliency")
    processed = build_cache(root)
    manifest = pd.read_csv(processed / "manifest.csv", dtype={"patient_id": str})
    split_file = write_split(root / "splits.csv", manifest, seed=3)
    paths = {
        "reports_dir": str(root / "reports"),
        "models_dir": str(root / "models"),
        "predictions_dir": str(root / "predictions"),
        "explanations_dir": str(root / "explanations"),
    }
    common = {
        "seed": 3,
        "paths": paths,
        "data": {
            "patient_col": "patient_id",
            "label_col": "label",
            "processed_dir": str(processed),
        },
        "split": {"file": str(split_file), "test_size": 0.25, "stratify": True},
        "evaluation": {"n_bootstrap": 50, "ci_level": 0.95, "calibration_bins": 5},
    }
    result = train_ct(
        {
            **common,
            "run_name": "ct_test",
            "preprocess": dict(PCFG),
            "augment": {},
            "model": {"architecture": "resnet10", "params": {}},
            "train": {
                "val_size": 0.25,
                # Enough to actually learn the cube (with fewer epochs or lr 1e-3 the model
                # predicts ~0.08 for everyone and its maps are flat).
                "epochs": 12,
                "batch_size": 4,
                "lr": 3e-3,
                "weight_decay": 0.0,
                "early_stopping_patience": 4,
                "num_workers": 0,
                "device": "cpu",
            },
        }
    )
    cfg = {
        **common,
        "run_name": "explain_test",
        "explain": {
            "ct_run": "latest",
            "ct": {
                "target_layer": "layer3",
                "max_patients": None,
                "batch_size": 4,
                "device": "cpu",
                "sanity_check": True,
                "save_overlays": True,
            },
        },
    }
    return cfg, result


@pytest.fixture(scope="module")
def explained(ct_run):
    cfg, _ = ct_run
    return explain_ct(cfg)


def ct_explain_runs(cfg):
    root = Path(cfg["paths"]["reports_dir"]) / "runs"
    return sorted(p.name for p in root.iterdir() if p.name.endswith("_ct") and "explain" in p.name)


def test_maps_for_every_test_patient_outside_reports(ct_run, explained):
    cfg, result = ct_run
    assert explained.explained_run == result.run_dir.name
    assert explained.feature_map_grid == (4, 4, 4)
    assert str(explained.table_path).startswith(cfg["paths"]["explanations_dir"])
    table = pd.read_csv(explained.table_path, dtype={"patient_id": str})
    assert set(table["patient_id"]) == result.test_patients
    assert explained.n_patients == len(result.test_patients)
    for row in table.itertuples():
        cam = np.load(row.map_path)
        assert cam.shape == tuple(SHAPE) and cam.dtype == np.float16
        assert float(cam.max()) in (0.0, 1.0)
        assert Path(row.overlay_path).exists()
    rho = table["random_model_spearman"].dropna()
    assert len(rho) and rho.between(-1, 1).all()


def test_reports_hold_only_aggregates(explained):
    summary = json.loads((explained.run_dir / "explanations.json").read_text())["ct"]
    assert summary["method"] == "Grad-CAM"
    assert summary["feature_map_grid"] == [4, 4, 4]
    assert summary["max_abs_prob_difference"] < 1e-4
    assert summary["sanity_check"]["n_valid"] >= 1
    assert not list(explained.run_dir.rglob("*.npy"))
    figures = list((explained.run_dir / "figures").iterdir())
    assert figures == []  # no patient scans in reports/
    text = "".join(p.read_text() for p in explained.run_dir.glob("*.json"))
    text += (explained.run_dir / "run.log").read_text()
    assert "SAL0" not in text


def test_maps_point_at_the_signal_in_positive_patients(explained):
    """Positives differ from negatives only by the cube, so a trained model's map should
    weigh the cube more than the rest of the volume."""
    table = pd.read_csv(explained.table_path)
    inside = np.zeros(SHAPE, dtype=bool)
    inside[CUBE] = True
    ratios = []
    for row in table[(table.label == 1) & (table.cam_max > 0)].itertuples():
        cam = np.load(row.map_path).astype(float)
        ratios.append(cam[inside].mean() / max(cam[~inside].mean(), 1e-9))
    assert len(ratios) >= 3
    assert np.median(ratios) > 1.5


def test_trained_model_learned_the_task(ct_run):
    _, result = ct_run  # guards the localisation test above against an untrained model
    assert result.test_metrics.brier < 0.05


def test_max_patients_and_no_sanity_check(ct_run):
    cfg, _ = ct_run
    off = {"max_patients": 3, "sanity_check": False, "save_overlays": False}
    ccfg = {**cfg["explain"]["ct"], **off}
    result = explain_ct({**cfg, "explain": {**cfg["explain"], "ct": ccfg}})
    table = pd.read_csv(result.table_path, dtype={"patient_id": str})
    assert len(table) == 3 and list(table["patient_id"]) == sorted(table["patient_id"])
    assert table["random_model_spearman"].isna().all()
    assert "overlay_path" not in table
    summary = json.loads((result.run_dir / "explanations.json").read_text())["ct"]
    assert summary["sanity_check"] is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"target_layer": "layer9"}, "not a layer"),
        ({"target_layer": None}, "target_layer"),
        ({"max_patients": 0}, "max_patients"),
    ],
)
def test_bad_settings_fail_before_a_run_starts(ct_run, change, match):
    cfg, _ = ct_run
    before = ct_explain_runs(cfg)
    bad = {**cfg, "explain": {**cfg["explain"], "ct": {**cfg["explain"]["ct"], **change}}}
    with pytest.raises(ValueError, match=match):
        explain_ct(bad)
    assert ct_explain_runs(cfg) == before


def test_swapped_weights_are_refused(ct_run, tmp_path):
    cfg, result = ct_run
    before = ct_explain_runs(cfg)
    backup = tmp_path / "model.pt"
    backup.write_bytes(result.model_path.read_bytes())
    torch.manual_seed(99)
    torch.save(build_ct_model({"architecture": "resnet10"}).state_dict(), result.model_path)
    try:
        with pytest.raises(ValueError, match="does not reproduce"):
            explain_ct(cfg)
    finally:
        result.model_path.write_bytes(backup.read_bytes())
    assert ct_explain_runs(cfg) == before


def test_cli(ct_run, tmp_path, capsys):
    cfg, _ = ct_run
    cfg = {**cfg, "explain": {**cfg["explain"], "ct": {**cfg["explain"]["ct"], "max_patients": 2}}}
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "Grad-CAM grid: 4x4x4" in out and "associated with higher predicted risk" in out
