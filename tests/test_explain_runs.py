import pandas as pd
import pytest
from conftest import train_tabular_stages

from lungrisk.common.config import ConfigError
from lungrisk.common.splits import PatientLeakageError
from lungrisk.explain.runs import explanations_dir, resolve_stage_run


@pytest.fixture
def trained(tmp_path, clinical_df):
    return train_tabular_stages(tmp_path, clinical_df)


def test_latest_run_and_its_files(trained):
    cfg, results = trained
    run = resolve_stage_run(cfg, "clinical")
    assert run.name == results["clinical"].run_dir.name
    assert run.run_dir == results["clinical"].run_dir
    assert run.model_path == results["clinical"].model_path
    assert run.predictions_path == results["clinical"].predictions_path
    assert run.config["features"]["numeric"] == ["num_signal", "num_noise"]
    assert set(run.predictions.loc[run.predictions.split == "test", "patient_id"]) == (
        results["clinical"].test_patients
    )
    fusion = resolve_stage_run(cfg, "fusion", "latest")
    assert set(fusion.artifacts["inputs"]) == {"clinical", "ct"}


def test_named_run_by_folder_name_or_path(trained):
    cfg, results = trained
    run_dir = results["fusion"].run_dir
    assert resolve_stage_run(cfg, "fusion", run_dir.name).name == run_dir.name
    assert resolve_stage_run(cfg, "fusion", str(run_dir)).name == run_dir.name


def test_missing_run_or_model(trained):
    cfg, results = trained
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_stage_run(cfg, "clinical", "20200101-000000_nope")
    with pytest.raises(FileNotFoundError):
        resolve_stage_run(cfg, "ct")  # only a synthetic prediction file, no run folder
    results["clinical"].model_path.unlink()
    with pytest.raises(FileNotFoundError, match="model file"):
        resolve_stage_run(cfg, "clinical")


def test_run_with_other_columns_is_refused(trained):
    cfg, _ = trained
    other = {**cfg, "data": {"patient_col": "patient_id", "label_col": "outcome"}}
    with pytest.raises(ValueError, match="label_col"):
        resolve_stage_run(other, "clinical")


def test_run_that_disagrees_with_the_shared_split_is_refused(trained):
    cfg, _ = trained
    path = cfg["split"]["file"]
    split = pd.read_csv(path, dtype={"patient_id": str})
    split["split"] = split["split"].map({"train": "test", "test": "train"})
    split.to_csv(path, index=False)
    with pytest.raises(PatientLeakageError):
        resolve_stage_run(cfg, "clinical")


def test_no_run_of_that_stage(trained):
    cfg, _ = trained
    with pytest.raises(FileNotFoundError, match="No fusion run to explain"):
        resolve_stage_run(
            {**cfg, "paths": {**cfg["paths"], "predictions_dir": "nowhere"}}, "fusion"
        )


def test_explanations_dir_is_required():
    assert explanations_dir({"paths": {"explanations_dir": "e"}}).as_posix() == "e"
    with pytest.raises(ConfigError, match="explanations_dir"):
        explanations_dir({"paths": {}})
