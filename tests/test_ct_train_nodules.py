"""Stage 2 nodule malignancy training (lungrisk.ct.train.train_nodule_model) on synthetic
patches: tiny 20^3 patches with a bright centre blob, larger for malignant ones."""

import copy
import itertools
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import make_patch_tree, synthetic_patient
from sklearn.metrics import roc_auc_score
from torch import nn

from lungrisk.common.predictions import load_predictions
from lungrisk.ct.dataset import load_splits, nodule_datasets, write_splits
from lungrisk.ct.models import build_patch_model
from lungrisk.ct.train import (
    LOSSES,
    EarlyStopping,
    FocalLoss,
    append_run_row,
    cosine_schedule,
    main,
    make_loss,
    patient_scores,
    predict_patches,
    train_nodule_model,
    use_amp,
)

PATIENTS = [synthetic_patient(i) for i in range(18)]
# 4 val / 4 test patients: some bootstrap resamples have one class only (expected here).
pytestmark = pytest.mark.filterwarnings("ignore:Only .* bootstrap resamples:RuntimeWarning")


# --- pieces --------------------------------------------------------------------------


def test_focal_loss_with_gamma_0_and_no_alpha_is_bce():
    logits, target = torch.tensor([-2.0, 0.5, 3.0, 0.0]), torch.tensor([0.0, 1.0, 1.0, 0.0])
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    assert FocalLoss(gamma=0, alpha=None)(logits, target).item() == pytest.approx(bce.item())


def test_focal_loss_matches_its_formula_and_down_weights_easy_examples():
    logits, target = torch.tensor([-2.0, 0.5, 3.0, 0.2]), torch.tensor([0.0, 1.0, 1.0, 0.0])
    p = torch.sigmoid(logits)
    p_t = torch.where(target == 1, p, 1 - p)
    alpha_t = torch.where(target == 1, torch.tensor(0.25), torch.tensor(0.75))
    expected = (-alpha_t * (1 - p_t) ** 2 * torch.log(p_t)).mean()
    loss = FocalLoss(gamma=2.0, alpha=0.25)(logits, target)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    # An easy (confident, correct) example loses far more weight than a hard one.
    easy, hard = torch.tensor([4.0]), torch.tensor([-1.0])
    one = torch.tensor([1.0])
    ratio = {
        name: FocalLoss(gamma=2.0, alpha=None)(x, one).item()
        / nn.functional.binary_cross_entropy_with_logits(x, one).item()
        for name, x in (("easy", easy), ("hard", hard))
    }
    assert ratio["easy"] < 0.01 < 0.5 < ratio["hard"]


@pytest.mark.parametrize(("gamma", "alpha"), [(-1.0, None), (2.0, 1.5), (2.0, -0.1)])
def test_focal_loss_rejects_bad_settings(gamma, alpha):
    with pytest.raises(ValueError, match="focal"):
        FocalLoss(gamma=gamma, alpha=alpha)


def test_make_loss_weights_positives_by_the_training_class_ratio():
    labels = [0, 0, 0, 0, 0, 0, 1, 1]
    before = list(labels)
    loss = make_loss({"loss": "weighted_bce"}, labels)
    assert isinstance(loss, nn.BCEWithLogitsLoss)
    assert loss.pos_weight.item() == pytest.approx(3.0)
    assert labels == before
    assert make_loss({"loss": "bce"}, labels).pos_weight is None
    focal = make_loss({"loss": "focal", "focal_gamma": 1.5, "focal_alpha": 0.3}, labels)
    assert (focal.gamma, focal.alpha) == (1.5, 0.3)
    assert set(LOSSES) == {"weighted_bce", "focal", "bce"}


@pytest.mark.parametrize(
    ("tcfg", "labels", "match"),
    [
        ({"loss": "hinge"}, [0, 1], "train.loss"),
        ({"loss": "weighted_bce"}, [0, 0, 0], "both classes"),
        ({"loss": "weighted_bce"}, [], "both classes"),
    ],
)
def test_make_loss_rejects_bad_input(tcfg, labels, match):
    with pytest.raises(ValueError, match=match):
        make_loss(tcfg, labels)


def lrs(total, warmup, min_ratio, base=1.0):
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=base)
    sched = cosine_schedule(opt, total_steps=total, warmup_steps=warmup, min_lr_ratio=min_ratio)
    out = []
    for _ in range(total):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return out, opt.param_groups[0]["lr"]


def test_cosine_schedule_warms_up_then_decays_to_the_minimum():
    seen, final = lrs(total=20, warmup=4, min_ratio=0.1, base=2.0)
    assert seen[:4] == pytest.approx([0.5, 1.0, 1.5, 2.0])  # linear warm-up
    assert seen[4] == pytest.approx(2.0)
    assert all(a >= b for a, b in itertools.pairwise(seen[4:]))  # then decreasing
    assert final == pytest.approx(0.2)  # lr * min_lr_ratio at the end
    seen, final = lrs(total=10, warmup=0, min_ratio=0.0)
    assert seen[0] == 1.0 and final == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": 0},
        {"total_steps": 5, "warmup_steps": 5},
        {"total_steps": 5, "warmup_steps": -1},
        {"total_steps": 5, "min_lr_ratio": 1.5},
    ],
)
def test_cosine_schedule_rejects_bad_settings(kwargs):
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError):
        cosine_schedule(opt, **kwargs)


def test_early_stopping_on_the_highest_value():
    stopper = EarlyStopping(2, mode="max")
    assert [stopper.step(v) for v in (0.6, 0.7, 0.7, 0.65)] == [True, True, False, False]
    assert (stopper.best, stopper.best_step, stopper.should_stop) == (0.7, 1, True)
    with pytest.raises(ValueError, match="mode"):
        EarlyStopping(2, mode="highest")


def test_mixed_precision_only_on_cuda():
    assert not use_amp({"amp": True}, torch.device("cpu"))
    assert not use_amp({"amp": False}, torch.device("cuda"))
    assert use_amp({"amp": True}, torch.device("cuda"))
    assert use_amp({}, torch.device("cuda"))


def test_patient_score_is_the_highest_nodule_probability():
    patients = ["b", "a", "b", "c", "a", "b"]
    labels = [0, 0, 1, 0, 0, 0]
    probs = [0.2, 0.1, 0.7, 0.4, 0.3, 0.5]
    before = (list(patients), list(labels), list(probs))
    out = patient_scores(patients, labels, probs)
    assert out.to_dict(orient="list") == {
        "patient": ["a", "b", "c"],
        "label": [0, 1, 0],
        "score": [0.3, 0.7, 0.4],
    }
    assert (patients, labels, probs) == before
    reordered = patient_scores(patients[::-1], labels[::-1], probs[::-1])
    pd.testing.assert_frame_equal(out, reordered)


@pytest.mark.parametrize(
    ("patients", "labels", "probs", "match"),
    [
        ([], [], [], "No nodules"),
        (["a", "b"], [0, 1], [0.1, np.nan], "missing"),
        (["a", None], [0, 1], [0.1, 0.2], "missing"),
    ],
)
def test_patient_scores_reject_bad_input(patients, labels, probs, match):
    with pytest.raises(ValueError, match=match):
        patient_scores(patients, labels, probs)


def test_append_run_row_keeps_old_rows_and_adds_new_columns(tmp_path):
    path = tmp_path / "reports" / "stage2_runs.csv"
    append_run_row(path, {"run": "r1", "auc": 0.7})
    append_run_row(path, {"run": "r2", "auc": 0.8, "test_patient_auc": 0.75})
    table = pd.read_csv(path)
    assert table["run"].tolist() == ["r1", "r2"]
    assert table["auc"].tolist() == [0.7, 0.8]
    assert np.isnan(table.loc[0, "test_patient_auc"]) and table.loc[1, "test_patient_auc"] == 0.75
    assert [p.name for p in path.parent.iterdir()] == ["stage2_runs.csv"]  # no temp file left


# --- end to end ------------------------------------------------------------------------


def run_text(result) -> str:
    """Everything a run wrote to reports (run folder + runs table)."""
    texts = [p.read_text(errors="ignore") for p in result.run_dir.rglob("*") if p.is_file()]
    return "\n".join([*texts, result.runs_csv.read_text()])


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("nodules")
    return root, make_patch_tree(root)


@pytest.fixture(scope="module")
def trained(tree):
    _, cfg = tree
    cfg = copy.deepcopy(cfg)
    cfg["train"]["epochs"] = 3
    return cfg, train_nodule_model(cfg)


def test_metrics_per_nodule_and_patient_on_val_and_test(trained):
    _, result = trained
    table = result.metrics
    assert list(zip(table["level"], table["split"], strict=True)) == [
        ("nodule", "val"),
        ("nodule", "test"),
        ("patient", "val"),
        ("patient", "test"),
    ]
    for col in (
        "auc",
        "auc_ci_low",
        "auc_ci_high",
        "brier",
        "calibration_slope",
        "calibration_intercept",
        "sens_at_spec",
        "sens_at_spec_ci_low",
        "sens_at_spec_ci_high",
    ):
        assert col in table.columns
    assert (table["specificity_target"] == 0.9).all()
    assert table.loc[table["split"] == "test", "sens_at_val_threshold"].notna().all()
    saved = pd.read_csv(result.run_dir / "stage2_metrics.csv")
    assert len(saved) == 4
    figures = {p.name for p in (result.run_dir / "figures").iterdir()}
    assert figures == {
        f"calibration_{s}_{lvl}.png" for s in ("val", "test") for lvl in ("nodule", "patient")
    }


def test_test_threshold_comes_from_the_validation_patients(trained):
    _, result = trained
    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    for level in ("nodule", "patient"):
        val = metrics[f"val_{level}_operating_point"]
        test = metrics[f"test_{level}_operating_point"]
        assert test["val_threshold"] == val["threshold_at_spec"]
        assert "val_threshold" not in val
        assert {"auc", "auc_ci_low", "brier", "calibration_slope"} <= set(metrics[f"test_{level}"])


def test_patient_level_predictions_are_the_highest_patch_probability(tree, trained):
    root, _ = tree
    cfg, result = trained
    patches = pd.read_csv(result.patch_predictions_path, dtype={"patient_id": str, "patch_id": str})
    patients = load_predictions(
        result.predictions_path, patient_col="patient_id", label_col="label"
    )
    expected = patches.groupby("patient_id").agg(label=("label", "max"), prob=("prob", "max"))
    got = patients.set_index("patient_id").sort_index()
    np.testing.assert_allclose(got["prob"], expected.loc[got.index, "prob"])
    assert (got["label"] == expected.loc[got.index, "label"]).all()
    splits = load_splits(cfg["data"]["splits_json"])
    assert sorted(got.index[got["split"] == "test"]) == splits["test"]
    assert sorted(got.index[got["split"] == "oof"]) == splits["val"]  # val patients
    assert not set(got.index) & set(splits["train"])
    # Only LUNA25 patches; LUNA16 candidates of the same patients are left out.
    table = pd.read_csv(root / "processed" / "patches" / "patches.csv", dtype=str)
    luna25 = set(table.loc[table["dataset"] == "luna25", "patch_id"])
    assert set(patches["patch_id"]) <= luna25
    held_out = table[(table["dataset"] == "luna25") & table["patient_id"].isin(got.index)]
    assert len(patches) == len(held_out)


def test_predictions_and_weights_stay_out_of_reports(tree, trained):
    root, _ = tree
    _, result = trained
    reports = root / "reports"
    assert not result.predictions_path.is_relative_to(reports)
    assert not result.patch_predictions_path.is_relative_to(reports)
    assert not result.model_path.is_relative_to(reports)
    text = run_text(result)
    assert not [p for p in PATIENTS if p in text]


def test_best_epoch_is_reloaded(tree, trained):
    cfg, result = trained
    assert result.best_val_auc == max(h["val_auc"] for h in result.history)
    assert result.history[result.best_epoch]["val_auc"] == result.best_val_auc
    model = build_patch_model(cfg["model"])
    model.load_state_dict(torch.load(result.model_path, weights_only=True))
    loader = torch.utils.data.DataLoader(nodule_datasets(cfg, dims=3)["val"], batch_size=4)
    prob, y, _ = predict_patches(model, loader, torch.device("cpu"))
    assert roc_auc_score(y, prob) == pytest.approx(result.best_val_auc)
    patches = pd.read_csv(result.patch_predictions_path, dtype={"patch_id": str})
    np.testing.assert_allclose(patches.loc[patches["split"] == "val", "prob"], prob, rtol=1e-5)


def test_run_row_is_appended_to_the_runs_table(trained):
    cfg, result = trained
    runs = pd.read_csv(cfg["evaluation"]["runs_csv"])
    row = runs[runs["run"] == result.run_dir.name].iloc[0]
    assert row["architecture"] == "resnet18_3d" and row["dims"] == 3
    assert row["loss"] == "weighted_bce" and not row["amp"]
    assert row["best_val_auc"] == pytest.approx(result.best_val_auc)
    assert (row["n_val_patients"], row["n_test_patients"]) == (4, 4)
    assert row["test_patient_auc"] == pytest.approx(
        result.metrics.query("split == 'test' and level == 'patient'")["auc"].iloc[0]
    )
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["task"] == "nodule_malignancy" and artifacts["epochs_run"] == 3
    history = json.loads((result.run_dir / "history.json").read_text())["epochs"]
    assert [h["epoch"] for h in history] == [0, 1, 2]


def test_same_seed_same_results(trained):
    cfg, result = trained
    again = train_nodule_model(copy.deepcopy(cfg))
    assert [h["val_auc"] for h in again.history] == [h["val_auc"] for h in result.history]
    a = pd.read_csv(result.patch_predictions_path)["prob"]
    b = pd.read_csv(again.patch_predictions_path)["prob"]
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_2d_imagenet_baseline_with_focal_loss(tree):
    _, cfg = tree
    cfg = copy.deepcopy(cfg)
    cfg["model"] = {"architecture": "resnet18_2d_imagenet", "pretrained": False, "input_size": 32}
    cfg["train"]["loss"] = "focal"
    result = train_nodule_model(cfg)
    assert len(result.history) == 1 and result.model_path.is_file()
    runs = pd.read_csv(cfg["evaluation"]["runs_csv"])
    row = runs[runs["run"] == result.run_dir.name].iloc[0]
    assert (row["architecture"], row["dims"], row["loss"]) == ("resnet18_2d_imagenet", 2, "focal")
    assert not row["pretrained"]
    assert not [p for p in PATIENTS if p in run_text(result)]


def test_validation_without_both_classes_is_refused_before_a_run_starts(tmp_path):
    cfg = make_patch_tree(tmp_path, luna16=False)
    splits = load_splits(cfg["data"]["splits_json"])
    positives = [p for p in splits["val"] if p >= synthetic_patient(10)]  # label 1 patients
    splits = {**splits, "val": sorted(set(splits["val"]) - set(positives))}
    splits["train"] = sorted(splits["train"] + positives)
    write_splits(cfg["data"]["splits_json"], splits)
    with pytest.raises(ValueError, match="val patches need both classes"):
        train_nodule_model(cfg)
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("train", "loss", "hinge", "train.loss"),
        ("train", "epochs", 0, "train.epochs"),
        ("evaluation", "specificity", 1.0, "specificity"),
        ("model", "architecture", "resnet18", "must be one of"),
    ],
)
def test_bad_config_is_refused(tree, section, key, value, match):
    _, cfg = tree
    cfg = copy.deepcopy(cfg)
    cfg[section][key] = value
    with pytest.raises(ValueError, match=match):
        train_nodule_model(cfg)


def test_cli_dispatches_on_the_task(tree, tmp_path, capsys):
    _, cfg = tree
    cfg = copy.deepcopy(cfg)
    cfg["evaluation"]["runs_csv"] = str(tmp_path / "runs.csv")
    path = tmp_path / "nodules.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "test  patient" in out and "sens at 90% spec" in out and "Runs table" in out
    assert not [p for p in PATIENTS if p in out]
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 1
