"""LUNA25 clinical fields (age, sex) for Stage 1 and the fusion model (synthetic data only).

The Gender codes here ("M", "F") are made up for the tests; the real codes are mapped in
``data.values.sex`` by the project owner.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import write_split

from lungrisk.common.config import load_config
from lungrisk.fusion.luna25 import build, luna25_clinical_table, main, summary

REPO = Path(__file__).resolve().parents[1]
COLUMNS = [
    "PatientID",
    "SeriesInstanceUID",
    "StudyDate",
    "CoordX",
    "CoordY",
    "CoordZ",
    "LesionID",
    "AnnotationID",
    "NoduleID",
    "label",
    "Age_at_StudyDate",
    "Gender",
]
COLS = {"patient_col": "patient_id", "label_col": "label"}


def luna25_rows(rows):
    """LUNA25-shaped table from ``(patient, study date, age, gender)`` tuples, one nodule
    each. Its ``label`` is always 0, so tests can tell it from the patient table's."""
    return pd.DataFrame(
        [
            {
                "PatientID": pid,
                "SeriesInstanceUID": f"1.2.{k}",
                "StudyDate": date,
                "CoordX": 0.0,
                "CoordY": 0.0,
                "CoordZ": 0.0,
                "LesionID": 1,
                "AnnotationID": f"a{k}",
                "NoduleID": f"{pid}_{k}",
                "label": 0,
                "Age_at_StudyDate": age,
                "Gender": gender,
            }
            for k, (pid, date, age, gender) in enumerate(rows)
        ],
        columns=COLUMNS,
    )


@pytest.fixture
def tables():
    luna25 = luna25_rows(
        [
            ("000123", "20000102", 61, "M"),  # later study listed first
            ("000123", "19990105", 60, "M"),
            ("200", "19990101", np.nan, "F"),  # age missing at the first study
            ("200", "20000101", 66, "F"),
            ("300", "20010101", np.nan, np.nan),  # two nodules at the first study
            ("300", "20010101", 70, "F"),
            ("400", "not a date", 58, "M"),  # no readable date: every row counts
            ("400", "", 59, "M"),
            ("999", "19990101", 64, "F"),  # LUNA25 patient without a nodule patch
        ]
    )
    patients = pd.DataFrame(
        {
            "patient_id": ["300", "000123", "200", "400", "LIDC-0001"],
            "label": [1, 0, 1, 0, 1],
            "dataset": ["luna25", "luna25", "luna16+luna25", "luna25", "luna16"],
        }
    )
    return luna25, patients


def test_one_row_per_patient_with_age_at_first_study_and_sex(tables):
    luna25, patients = tables
    out = luna25_clinical_table(luna25, patients, **COLS)
    assert list(out.columns) == ["patient_id", "label", "age", "sex"]
    assert list(out["patient_id"]) == ["000123", "200", "300", "400"]  # LUNA25 only, sorted
    assert all(type(p) is str for p in out["patient_id"])
    table = out.set_index("patient_id")
    assert table.loc["000123", "age"] == 60  # the earliest StudyDate, not the first row
    assert np.isnan(table.loc["200", "age"])  # not taken from a later study
    assert table.loc["300", "age"] == 70  # first non-missing value of the first study
    assert table.loc["400", "age"] == 58
    assert table["sex"].to_dict() == {"000123": "M", "200": "F", "300": "F", "400": "M"}
    # Labels come from the nodule patient table (the CT side), not the LUNA25 rows.
    assert table["label"].to_dict() == {"000123": 0, "200": 1, "300": 1, "400": 0}
    assert out["label"].dtype == int and out["age"].dtype == float


def test_numeric_ids_match_their_text(tables):
    luna25, patients = tables
    luna25 = luna25.assign(PatientID=luna25["PatientID"].replace({"200": 200}))
    patients = patients.assign(patient_id=patients["patient_id"].replace({"200": 200}))
    out = luna25_clinical_table(luna25, patients, **COLS)
    assert "200" in set(out["patient_id"])


def test_inputs_are_not_modified(tables):
    luna25, patients = tables
    before = luna25.copy(), patients.copy()
    luna25_clinical_table(luna25, patients, **COLS)
    pd.testing.assert_frame_equal(luna25, before[0])
    pd.testing.assert_frame_equal(patients, before[1])


def test_conflicting_gender_is_refused_without_ids(tables):
    luna25, patients = tables
    luna25.loc[1, "Gender"] = "F"
    with pytest.raises(ValueError, match="1 LUNA25 patient") as err:
        luna25_clinical_table(luna25, patients, **COLS)
    assert "000123" not in str(err.value)


def test_patient_absent_from_the_luna25_csv_is_refused_without_ids(tables):
    luna25, patients = tables
    luna25 = luna25[luna25["PatientID"] != "300"]
    with pytest.raises(ValueError, match="not in the LUNA25 CSV") as err:
        luna25_clinical_table(luna25, patients, **COLS)
    assert "300" not in str(err.value)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda p: p.assign(dataset="luna16"), "no LUNA25 patients"),
        (lambda p: p.iloc[:0], "no LUNA25 patients"),
        (lambda p: pd.concat([p, p.iloc[:1]]), "each patient once"),
        (lambda p: p.assign(patient_id=p["patient_id"].where(p.index != 0)), "each patient once"),
    ],
)
def test_bad_patient_tables(tables, change, match):
    luna25, patients = tables
    with pytest.raises(ValueError, match=match):
        luna25_clinical_table(luna25, change(patients), **COLS)


@pytest.mark.parametrize(
    ("table", "column"),
    [("luna25", "Gender"), ("luna25", "Age_at_StudyDate"), ("patients", "dataset")],
)
def test_missing_columns(tables, table, column):
    luna25, patients = tables
    frames = {"luna25": luna25, "patients": patients}
    frames[table] = frames[table].drop(columns=column)
    with pytest.raises(KeyError, match=column):
        luna25_clinical_table(frames["luna25"], frames["patients"], **COLS)


def test_summary_shows_counts_and_codes_only(tables):
    luna25, patients = tables
    text = summary(luna25_clinical_table(luna25, patients, **COLS), label_col="label")
    assert "4 patients, 2 with a malignant nodule" in text
    assert "age: 1 missing; range 58-70" in text
    assert "'M': 2" in text and "'F': 2" in text
    assert "000123" not in text and "300" not in text


# --- build / CLI ----------------------------------------------------------------------


def write_inputs(root, luna25, patients):
    luna25.to_csv(root / "luna25.csv", index=False)
    patients.to_csv(root / "patients.csv", index=False)
    cfg = {
        "seed": 0,
        "data": {**COLS, "clinical_path": str(root / "out" / "luna25_clinical.csv")},
        "datasets": {"luna25": {"csv": str(root / "luna25.csv")}},
        "luna25_clinical": {"patients": str(root / "patients.csv")},
    }
    path = root / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return cfg, path


def test_build_writes_the_table(tmp_path, tables):
    luna25, patients = tables
    cfg, _ = write_inputs(tmp_path, luna25, patients)
    table, path = build(cfg)
    assert path == Path(cfg["data"]["clinical_path"])
    saved = pd.read_csv(path, dtype={"patient_id": str})
    pd.testing.assert_frame_equal(saved, table, check_dtype=False)
    assert list(path.parent.iterdir()) == [path]  # no temporary file left


def test_build_needs_the_patient_table(tmp_path, tables):
    cfg, _ = write_inputs(tmp_path, *tables)
    cfg["luna25_clinical"]["patients"] = str(tmp_path / "none.csv")
    with pytest.raises(FileNotFoundError, match="make patches"):
        build(cfg)
    del cfg["luna25_clinical"]
    with pytest.raises(FileNotFoundError, match=r"luna25_clinical\.patients"):
        build(cfg)


def test_cli_prints_counts_not_ids(tmp_path, tables, capsys):
    _, path = write_inputs(tmp_path, *tables)
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "4 patients" in out and "Written:" in out
    assert "000123" not in out


# --- Stage 1 and Stage 3 with the repository configs ------------------------------------


def luna25_cohort(n=360, seed=0):
    """Synthetic LUNA25 table (older patients more often malignant) and patient table."""
    rng = np.random.default_rng(seed)
    ids = np.array([f"10{i:04d}" for i in range(n)])
    y = (rng.random(n) < 0.3).astype(int)
    age = np.clip(np.round(63 + 4 * y + rng.normal(0, 4, n)), 55, 74)
    age[:3] = 80  # outside the NLST eligibility range: dropped by Stage 1
    sex = np.where(rng.random(n) < 0.5, "M", "F")
    luna25 = luna25_rows([(ids[i], "19990101", age[i], sex[i]) for i in range(n)])
    patients = pd.DataFrame({"patient_id": ids, "label": y, "dataset": "luna25"})
    return luna25, patients


def stage1_config(root, clinical_path, split_file, sex_codes):
    paths = {k: str(root / k) for k in ("reports", "models", "predictions", "explanations")}
    overrides = {
        "paths": {
            "reports_dir": paths["reports"],
            "models_dir": paths["models"],
            "predictions_dir": paths["predictions"],
            "explanations_dir": paths["explanations"],
        },
        "data": {"clinical_path": str(clinical_path), "values": {"sex": sex_codes}},
        "split": {"file": str(split_file)},
        "evaluation": {"n_bootstrap": 50, "comparison_csv": str(root / "stage1.csv")},
    }
    return load_config(REPO / "configs" / "clinical_luna25.yaml", overrides)


@pytest.fixture
def luna25_stage1(tmp_path):
    from lungrisk.clinical.train import train_clinical

    luna25, patients = luna25_cohort()
    table = luna25_clinical_table(luna25, patients, **COLS)
    clinical_path = tmp_path / "luna25_clinical.csv"
    table.to_csv(clinical_path, index=False)
    split_file = write_split(tmp_path / "splits.csv", patients)
    cfg = stage1_config(tmp_path, clinical_path, split_file, {"M": "male", "F": "female"})
    return tmp_path, cfg, patients, split_file, train_clinical(cfg)


def test_stage1_trains_on_age_and_sex(luna25_stage1):
    _, cfg, patients, _, result = luna25_stage1
    assert result.primary_model == "logistic_regression"
    assert result.cv_metrics.auc > 0.6  # age carries the signal
    preds = pd.read_csv(result.predictions_path, dtype={"patient_id": str})
    assert set(preds["patient_id"]).isdisjoint(set(patients["patient_id"][:3]))  # age 80
    assert len(preds) == len(patients) - 3
    assert Path(cfg["evaluation"]["comparison_csv"]).is_file()


def test_stage1_stops_on_an_unmapped_gender_code(tmp_path):
    from lungrisk.clinical.train import train_clinical

    luna25, patients = luna25_cohort(n=80)
    table = luna25_clinical_table(luna25, patients, **COLS)
    table.to_csv(tmp_path / "luna25_clinical.csv", index=False)
    split_file = write_split(tmp_path / "splits.csv", patients)
    cfg = stage1_config(tmp_path, tmp_path / "luna25_clinical.csv", split_file, {"M": "male"})
    with pytest.raises(ValueError, match=r"data\.values"):
        train_clinical(cfg)
    cfg = stage1_config(tmp_path, tmp_path / "luna25_clinical.csv", split_file, {})
    with pytest.raises(ValueError, match=r"data\.values"):
        train_clinical(cfg)


def test_fusion_nodules_config_stacks_the_luna25_clinical_risk(luna25_stage1):
    """configs/fusion_nodules.yaml: the newest clinical_luna25 and nodule_resnet3d runs, a
    CT score only for the nodule model's validation and test patients, recalibrated."""
    from lungrisk.fusion.train import train_fusion

    root, _, patients, split_file, clinical = luna25_stage1
    rng = np.random.default_rng(1)
    split = pd.read_csv(split_file, dtype={"patient_id": str}).set_index("patient_id")["split"]
    ids, y = patients["patient_id"].to_numpy(), patients["label"].to_numpy()
    is_test = split.loc[ids].to_numpy() == "test"
    keep = is_test | (rng.random(len(ids)) < 0.6)
    prob = 1 / (1 + np.exp(-(2.5 * (y - 0.5) + rng.normal(0, 1, len(ids)))))
    pred_dir = root / "predictions"
    pd.DataFrame(
        {
            "patient_id": ids[keep],
            "split": np.where(is_test[keep], "test", "oof"),
            "label": y[keep],
            "prob": prob[keep],
        }
    ).to_csv(pred_dir / "20261207-100000_nodule_resnet3d_ctnodule.csv", index=False)
    # A newer clinical run under another name must not be picked.
    other = pd.read_csv(clinical.predictions_path, dtype={"patient_id": str})
    other.to_csv(pred_dir / "29991231-235959_clinical_other_clinical.csv", index=False)

    overrides = {
        "paths": {
            "reports_dir": str(root / "reports"),
            "models_dir": str(root / "models"),
            "predictions_dir": str(pred_dir),
        },
        "split": {"file": str(split_file)},
        "fusion": {"horizon_years": 1},
        "evaluation": {"n_bootstrap": 50, "comparison_csv": str(root / "stage3.csv")},
    }
    cfg = load_config(REPO / "configs" / "fusion_nodules.yaml", overrides)
    result = train_fusion(cfg)

    assert result.input_paths["clinical"] == clinical.predictions_path
    assert result.input_paths["ctnodule"].name == "20261207-100000_nodule_resnet3d_ctnodule.csv"
    assert result.calibration is not None and result.calibration.method in ("platt", "isotonic")
    assert set(result.comparison["model"]) >= {"clinical", "ctnodule", "fusion"}
    assert Path(cfg["evaluation"]["comparison_csv"]).is_file()
    out = result.risk_model.predict_one({"clinical": 0.2, "ctnodule": 0.7})
    assert list(out) == [1] and 0 <= out[1] <= 1


def test_fusion_nodules_config_needs_a_horizon():
    cfg = load_config(REPO / "configs" / "fusion_nodules.yaml")
    assert cfg["fusion"]["horizon_years"] is None  # the project owner sets it
    from lungrisk.fusion.train import train_fusion

    with pytest.raises(ValueError, match="horizon_years"):
        train_fusion(cfg)
