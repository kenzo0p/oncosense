import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from lungrisk.ct.model import build_ct_model
from lungrisk.ct.train import EarlyStopping, main, resolve_device, train_ct

SHAPE = [16, 16, 16]
# Arbitrary settings for synthetic volumes only; not a recommendation for real data.
PCFG = {"hu_window": [-1000, 400], "target_spacing_mm": [1.5, 1.5, 1.5], "output_shape": SHAPE}


def build_cache(root, n=60, seed=0):
    """Synthetic cached cohort: positives carry a bright cube in the centre."""
    rng = np.random.default_rng(seed)
    out = root / "processed"
    (out / "volumes").mkdir(parents=True)
    labels = (np.arange(n) % 3 == 0).astype(int)  # 1/3 positives
    rows = []
    for i, y in enumerate(labels):
        vol = np.clip(rng.normal(0.3, 0.05, SHAPE), 0, 1).astype(np.float32)
        if y:
            vol[5:11, 5:11, 5:11] += 0.5
        path = out / "volumes" / f"vol_{i:06d}.npy"
        np.save(path, np.clip(vol, 0, 1))
        rows.append({"patient_id": f"CT{i:04d}", "label": int(y), "volume_path": str(path)})
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    (out / "preprocess.yaml").write_text(yaml.safe_dump(PCFG))
    return out


def make_cfg(root, processed):
    return {
        "seed": 3,
        "run_name": "ct_test",
        "paths": {
            "reports_dir": str(root / "reports"),
            "models_dir": str(root / "models"),
            "predictions_dir": str(root / "predictions"),
        },
        "data": {
            "patient_col": "patient_id",
            "label_col": "label",
            "processed_dir": str(processed),
        },
        "split": {"test_size": 0.25, "stratify": True},
        "evaluation": {"n_bootstrap": 100, "ci_level": 0.95, "calibration_bins": 5},
        "preprocess": dict(PCFG),
        "augment": {"flip_axes": [2], "flip_prob": 0.5},
        "model": {"architecture": "resnet10", "params": {}},
        "train": {
            "val_size": 0.25,
            "epochs": 3,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "early_stopping_patience": 2,
            "num_workers": 0,
            "device": "cpu",
        },
    }


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("ct")
    return root, make_cfg(root, build_cache(root))


@pytest.fixture(scope="module")
def trained(setup):
    _, cfg = setup
    return train_ct(cfg)


def test_patient_sets_are_disjoint_and_complete(trained):
    tr, va, te = trained.train_patients, trained.val_patients, trained.test_patients
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert len(tr | va | te) == 60
    assert len(te) == 15


def test_reports_have_auc_ci_brier_and_calibration(trained):
    metrics = json.loads((trained.run_dir / "metrics.json").read_text())
    for split in ("val", "test"):
        m = metrics[split]
        assert m["auc_ci_low"] <= m["auc"] <= m["auc_ci_high"]
        assert 0 <= m["brier"] <= 1
        assert (trained.run_dir / "figures" / f"calibration_{split}.png").exists()
    history = json.loads((trained.run_dir / "history.json").read_text())["epochs"]
    assert 1 <= len(history) <= 3
    assert {"train_loss", "val_loss", "val_auc"} <= set(history[0])
    artifacts = json.loads((trained.run_dir / "artifacts.json").read_text())
    assert artifacts["best_epoch"] == trained.best_epoch
    assert artifacts["device"] == "cpu"


def test_no_patient_ids_in_reports(trained):
    text = "".join(p.read_text() for p in trained.run_dir.glob("*.json"))
    text += (trained.run_dir / "run.log").read_text()
    text += (trained.run_dir / "config.yaml").read_text()
    assert "CT0" not in text


def test_best_checkpoint_reloads(setup, trained):
    _, cfg = setup
    model = build_ct_model(cfg["model"])
    model.load_state_dict(torch.load(trained.model_path, weights_only=True))
    assert str(trained.model_path).startswith(cfg["paths"]["models_dir"])


def test_predictions_saved_outside_reports(setup, trained):
    _, cfg = setup
    assert str(trained.predictions_path).startswith(cfg["paths"]["predictions_dir"])
    preds = pd.read_csv(trained.predictions_path)
    assert set(preds["split"]) == {"val", "test"}
    assert set(preds.loc[preds.split == "test", "patient_id"]) == trained.test_patients
    assert preds["ct_prob"].between(0, 1).all()


def test_same_seed_same_results(setup, trained):
    _, cfg = setup
    again = train_ct(cfg)
    assert again.test_patients == trained.test_patients
    assert again.history == trained.history
    assert again.test_metrics == trained.test_metrics


def test_stale_cache_refused(setup):
    _, cfg = setup
    stale = {**cfg, "preprocess": {**cfg["preprocess"], "output_shape": [32, 32, 32]}}
    with pytest.raises(ValueError, match="preprocess-ct"):
        train_ct(stale)


def test_cli(setup, tmp_path, capsys):
    _, cfg = setup
    cfg = {**cfg, "train": {**cfg["train"], "epochs": 1}}
    path = tmp_path / "ct.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "Test" in out and "95% CI" in out


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(1.0) is True
    assert stopper.step(0.5) is True
    assert stopper.step(0.6) is False
    assert not stopper.should_stop
    assert stopper.step(0.5) is False  # equal is not an improvement
    assert stopper.should_stop
    assert (stopper.best, stopper.best_step) == (0.5, 1)
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_resolve_device():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")
