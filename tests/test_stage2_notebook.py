"""notebooks/03_stage2_kaggle_colab.ipynb trains both nodule models on synthetic patches.

The code cells run in order (no Jupyter) from inside the repo, so nothing is cloned or
installed; the data folder is ``make patches``-shaped, the configs are the real Stage 2
configs with a smaller crop and bootstrap, and outputs go to LUNGRISK_OUTPUT_DIR.
"""

import io
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import PATCH_CROP, make_patch_tree, synthetic_patient

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "03_stage2_kaggle_colab.ipynb"
PATIENTS = [synthetic_patient(i) for i in range(18)]
ENV = (
    "LUNGRISK_REPO_URL",
    "LUNGRISK_BRANCH",
    "LUNGRISK_DATA_DIR",
    "LUNGRISK_OUTPUT_DIR",
    "LUNGRISK_UNZIP_DIR",
    "LUNGRISK_CONFIGS",
    "LUNGRISK_EPOCHS",
    "LUNGRISK_DEVICE",
    "LUNGRISK_PRETRAINED",
    "LUNGRISK_NUM_WORKERS",
)
pytestmark = pytest.mark.filterwarnings("ignore:Only .* bootstrap resamples:RuntimeWarning")


def code_cells() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def run_notebook(monkeypatch, cwd: Path, **env: str) -> dict:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(f"LUNGRISK_{name}", value)
    monkeypatch.chdir(cwd)  # restored afterwards, also after the notebook's os.chdir
    namespace: dict = {"__name__": "__stage2_notebook__"}
    for i, source in enumerate(code_cells()):
        exec(compile(source, f"{NOTEBOOK.name}[code {i}]", "exec"), namespace)
    return namespace


def all_files(root: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def small_configs(root: Path) -> str:
    """The real Stage 2 configs, with a crop that fits the 20^3 synthetic patches."""
    paths = []
    for name, extra in (("stage2_nodules", {}), ("stage2_nodules_2d", {"input_size": 32})):
        cfg = {
            "extends": str(REPO / "configs" / f"{name}.yaml"),
            "augment": {"crop": PATCH_CROP},
            "evaluation": {"n_bootstrap": 50},
            "train": {"batch_size": 8},
        }
        if extra:
            cfg["model"] = extra
        path = root / f"{name}_small.yaml"
        path.write_text(yaml.safe_dump(cfg))
        paths.append(str(path))
    return ",".join(paths)


def settings(tmp_path: Path, data: Path, **more: str) -> dict:
    return {
        "DATA_DIR": str(data),
        "OUTPUT_DIR": str(tmp_path / "out"),
        "CONFIGS": small_configs(tmp_path),
        "EPOCHS": "2",
        "DEVICE": "cpu",
        "PRETRAINED": "0",
        "NUM_WORKERS": "0",
        **more,
    }


def test_notebook_is_stored_without_outputs():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "not for clinical use" in text


def test_notebook_trains_both_models_into_the_output_folder(tmp_path, monkeypatch, capsys):
    make_patch_tree(tmp_path / "tree")
    data = tmp_path / "tree" / "processed"
    watched = {
        "data": all_files(data),
        "reports": all_files(REPO / "reports"),
        "models": all_files(REPO / "models") if (REPO / "models").exists() else {},
    }
    ns = run_notebook(monkeypatch, REPO, **settings(tmp_path, data))

    assert ns["PLATFORM"] == "local" and ns["REPO"] == REPO
    results = ns["results"]
    assert [r.metrics["level"].tolist() for r in results.values()] == [
        ["nodule", "nodule", "patient", "patient"]
    ] * 2
    out = tmp_path / "out"
    runs = pd.read_csv(out / "reports" / "stage2_runs.csv")
    assert runs["architecture"].tolist() == ["resnet18_3d", "resnet18_2d_imagenet"]
    assert (runs["epochs_run"] <= 2).all() and not runs["pretrained"].any()
    for result in results.values():
        assert result.run_dir.parent == out / "reports" / "runs"
        assert result.model_path.is_relative_to(out / "models") and result.model_path.is_file()
        assert result.predictions_path.is_relative_to(out / "predictions")
    for fig in [ns["fig"]]:
        fig.savefig(io.BytesIO(), format="png")

    # Nothing written to the data or to the repo's own reports / models.
    assert all_files(data) == watched["data"]
    assert all_files(REPO / "reports") == watched["reports"]
    models = all_files(REPO / "models") if (REPO / "models").exists() else {}
    assert models == watched["models"]

    printed = capsys.readouterr().out
    assert "malignancy" in printed and "test  patient" in printed  # class counts, metrics
    reports = "\n".join(p.read_text(errors="ignore") for p in (out / "reports").rglob("*.*"))
    for text in (printed, reports):
        assert not [p for p in PATIENTS if p in text]


def test_notebook_unpacks_a_zip_of_the_data(tmp_path, monkeypatch):
    make_patch_tree(tmp_path / "tree", luna16=False)
    archive = shutil.make_archive(str(tmp_path / "lungrisk_data"), "zip", tmp_path / "tree")
    unzip = tmp_path / "unzipped"
    env = settings(tmp_path, Path(archive), UNZIP_DIR=str(unzip), EPOCHS="1")
    env["CONFIGS"] = env["CONFIGS"].split(",")[0]  # the 3D model only
    ns = run_notebook(monkeypatch, REPO, **env)
    assert ns["DATA"] == unzip / "processed"
    assert (unzip / "processed" / "splits.json").is_file()
    assert len(ns["results"]) == 1


def test_notebook_says_which_data_file_is_missing(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match=r"patches/patches\.csv is missing"):
        run_notebook(monkeypatch, REPO, **settings(tmp_path, tmp_path / "nothing"))


def test_notebook_outside_the_repo_needs_a_repo_url(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="LUNGRISK_REPO_URL"):
        run_notebook(monkeypatch, tmp_path)
