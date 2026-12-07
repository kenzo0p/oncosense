"""torch and xgboost must stay in separate processes.

On macOS the torch wheel ships its own OpenMP runtime and xgboost links Homebrew's;
with both loaded and default threading, whichever library runs second segfaults
(either import order). So: tabular stages (xgboost) never import torch, and CT stages
(torch) never import xgboost.

Each check runs in a fresh interpreter with default OpenMP threading (conftest.py sets
OMP_NUM_THREADS=1 for the shared pytest process; it is removed here).
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

pytest.importorskip("xgboost")
pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def run(code: str, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=ROOT,
    )


def test_seeding_does_not_import_torch():
    proc = run(
        """
        import sys
        from lungrisk.common.seeds import set_global_seed
        set_global_seed(1)
        assert "torch" not in sys.modules
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_stage1_xgboost_training_runs_without_torch():
    proc = run(
        """
        import sys, tempfile, numpy as np, pandas as pd
        from lungrisk.clinical.train import train_clinical
        rng = np.random.default_rng(0)
        x = rng.normal(size=120)
        df = pd.DataFrame({"pid": [f"S{i}" for i in range(120)], "y": (x > 0).astype(int), "x": x})
        d = tempfile.mkdtemp()
        from lungrisk.common.cohort_split import assign_split
        split = assign_split(df, patient_col="pid", label_col="y", test_size=0.25, seed=1)
        split.to_csv(f"{d}/splits.csv", index=False)
        train_clinical({
            "seed": 1,
            "paths": {"reports_dir": d, "models_dir": d, "predictions_dir": d},
            "data": {"patient_col": "pid", "label_col": "y"},
            "split": {"file": f"{d}/splits.csv", "test_size": 0.25, "val_size": 0.2},
            "cv": {"n_splits": 3},
            "evaluation": {"n_bootstrap": 20},
            "features": {"numeric": ["x"], "categorical": []},
            "model": {"type": "xgboost", "params": {"n_estimators": 5}},
        }, df=df)
        assert "torch" not in sys.modules, "Stage 1 must not load torch"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_stage2_modules_do_not_import_xgboost():
    proc = run(
        """
        import sys, torch
        import lungrisk, lungrisk.ct.cohort, lungrisk.ct.data, lungrisk.ct.models, lungrisk.ct.train
        import lungrisk.ct.dataset, lungrisk.ct.preprocess, lungrisk.ct.cache
        import lungrisk.clinical.evaluate  # the nodule trainer's metrics
        from lungrisk.ct.models import build_ct_model
        model = build_ct_model({"architecture": "resnet10"})
        model(torch.rand(2, 1, 16, 16, 16)).sum().backward()  # multi-threaded torch works
        assert "xgboost" not in sys.modules, "Stage 2 must not load xgboost"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_stage3_fusion_runs_without_torch_or_xgboost():
    proc = run(
        """
        import sys, tempfile, numpy as np, pandas as pd
        from lungrisk.common.cohort_split import assign_split
        from lungrisk.fusion.train import train_fusion
        rng = np.random.default_rng(0)
        n = 200
        ids = [f"S{i}" for i in range(n)]
        y = (rng.random(n) < 0.4).astype(int)
        d = tempfile.mkdtemp()
        split = assign_split(pd.DataFrame({"pid": ids, "y": y}), patient_col="pid",
                             label_col="y", test_size=0.25, seed=1)
        split.to_csv(f"{d}/splits.csv", index=False)
        oof = np.where(split.set_index("pid").loc[ids, "split"] == "train", "oof", "test")
        for stage in ("clinical", "ct"):
            p = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=n))))
            pd.DataFrame({"pid": ids, "split": oof, "y": y, "prob": p}).to_csv(
                f"{d}/20261201-100000_r_{stage}.csv", index=False)
        train_fusion({
            "seed": 1,
            "paths": {"reports_dir": d, "models_dir": d, "predictions_dir": d},
            "data": {"patient_col": "pid", "label_col": "y"},
            "split": {"file": f"{d}/splits.csv", "test_size": 0.25, "val_size": 0.2},
            "cv": {"n_splits": 3},
            "evaluation": {"n_bootstrap": 20},
            "fusion": {"horizon_years": 1, "inputs": {"clinical": "latest", "ct": "latest"}},
            "model": {"type": "logistic_regression"},
        })
        assert "torch" not in sys.modules, "Stage 3 must not load torch"
        assert "xgboost" not in sys.modules, "Stage 3 must not load xgboost"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_stage4_shap_does_not_load_torch():
    proc = run(
        """
        import sys, tempfile, numpy as np, pandas as pd
        from pathlib import Path
        sys.path.insert(0, "tests")
        from conftest import make_clinical_df, train_tabular_stages
        from lungrisk.explain.tabular import explain_tabular
        root = Path(tempfile.mkdtemp())
        cfg, _ = train_tabular_stages(root, make_clinical_df(), model_type="xgboost")
        explain_tabular(cfg)
        assert "xgboost" in sys.modules  # the XGBoost clinical model was explained
        assert "torch" not in sys.modules, "Stage 4 SHAP must not load torch"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_stage4_saliency_modules_do_not_import_xgboost_or_shap():
    proc = run(
        """
        import sys, torch
        import lungrisk.explain.saliency as s
        from lungrisk.ct.models import build_ct_model
        cam = s.GradCam(build_ct_model({"architecture": "resnet10"}), "layer3")
        cam(torch.rand(2, 1, 32, 32, 32))  # multi-threaded torch works
        import lungrisk.explain.nodules as n
        from lungrisk.ct.models import build_patch_model
        cam = n.GradCam(build_patch_model({"architecture": "resnet18_3d"}), "layer4")
        cam(torch.rand(2, 1, 48, 48, 48))
        assert "xgboost" not in sys.modules, "Stage 4 Grad-CAM must not load xgboost"
        assert "shap" not in sys.modules, "Stage 4 Grad-CAM must not load shap"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_api_serves_xgboost_and_the_ct_model_without_loading_torch(served_stages, tmp_path):
    cfg, info = served_stages  # clinical model: XGBoost; CT model: torch
    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump(cfg))
    scan = str(next(iter(info["scans"].values())))
    proc = run(
        """
        import sys
        from fastapi.testclient import TestClient
        from api.main import create_app
        with TestClient(create_app(sys.argv[1])) as client:
            health = client.get("/health").json()["models"]
            assert all(health[s]["available"] for s in ("clinical", "ct", "fusion")), health
            body = {"features": {"num_signal": 0.5, "num_noise": 0.1, "cat_a": "x"}}
            r = client.post("/predict/clinical", json=body)  # xgboost + shap, here
            assert r.status_code == 200, r.text
            with open(sys.argv[2], "rb") as f:  # torch, in the worker process
                r = client.post("/predict/ct/scan", files={"files": ("scan.nii.gz", f)})
            assert r.status_code == 200, r.text
            worker = client.app.state.models.get("ct").worker.call("loaded_modules", timeout=60)
        assert "xgboost" in sys.modules and "shap" in sys.modules
        assert "torch" not in sys.modules, "the API process must not load torch"
        assert "torch" in worker, worker
        assert "xgboost" not in worker and "shap" not in worker, "the CT worker loaded them"
        """,
        str(path),
        scan,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
