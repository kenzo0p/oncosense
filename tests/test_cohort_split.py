import pandas as pd
import pytest
import yaml

from lungrisk.common.cohort_split import (
    SPLIT_COL,
    TEST,
    TRAIN,
    apply_split,
    assign_split,
    collect_cohort,
    load_split,
    main,
    make_split,
)
from lungrisk.common.config import load_config

KW = dict(patient_col="pid", label_col="y")


def cohort(n=100, start=0, positive_every=4):
    ids = [f"P{i:04d}" for i in range(start, start + n)]
    return pd.DataFrame({"pid": ids, "y": [int(i % positive_every == 0) for i in range(n)]})


def test_first_split_is_stratified_and_complete():
    table = assign_split(cohort(), **KW, test_size=0.2, seed=0)
    assert len(table) == 100 and table["pid"].is_unique
    test_ids = set(table.loc[table[SPLIT_COL] == TEST, "pid"])
    assert len(test_ids) == 20
    labels = cohort().set_index("pid")["y"]
    assert labels[list(test_ids)].mean() == pytest.approx(labels.mean(), abs=0.05)


def test_first_split_is_deterministic_and_order_independent():
    a = assign_split(cohort(), **KW, test_size=0.2, seed=0)
    b = assign_split(cohort().sample(frac=1, random_state=1), **KW, test_size=0.2, seed=0)
    pd.testing.assert_frame_equal(a, b)
    c = assign_split(cohort(), **KW, test_size=0.2, seed=1)
    assert not a.equals(c)


def test_extending_never_moves_existing_patients():
    first = assign_split(cohort(100), **KW, test_size=0.2, seed=0)
    grown = pd.concat([cohort(100), cohort(50, start=100)])
    second = assign_split(grown, **KW, test_size=0.2, seed=0, existing=first)
    assert len(second) == 150
    merged = first.merge(second, on="pid", suffixes=("_before", "_after"))
    assert (merged["split_before"] == merged["split_after"]).all()
    new = second[~second["pid"].isin(first["pid"])]
    assert 0 < (new[SPLIT_COL] == TEST).sum() < 50  # new patients are spread over both


def test_new_patient_assignment_depends_only_on_id_and_seed():
    first = assign_split(cohort(100), **KW, test_size=0.2, seed=0)
    batch = cohort(30, start=100)
    a = assign_split(pd.concat([cohort(100), batch]), **KW, test_size=0.2, seed=0, existing=first)
    one_by_one = first
    for _, row in batch.iloc[::-1].iterrows():  # different order, one at a time
        grown = pd.concat(
            [cohort(100), batch[batch.pid.isin(one_by_one.pid) | (batch.pid == row.pid)]]
        )
        one_by_one = assign_split(grown, **KW, test_size=0.2, seed=0, existing=one_by_one)
    pd.testing.assert_frame_equal(a, one_by_one)


def test_rerun_with_same_cohort_changes_nothing():
    first = assign_split(cohort(), **KW, test_size=0.2, seed=0)
    pd.testing.assert_frame_equal(
        first, assign_split(cohort(), **KW, test_size=0.3, seed=9, existing=first)
    )


@pytest.mark.parametrize("bad", [0, 1, -0.1])
def test_bad_test_size(bad):
    with pytest.raises(ValueError, match="test_size"):
        assign_split(cohort(), **KW, test_size=bad, seed=0)


def test_apply_split_partitions_rows_and_matches_ids_as_text():
    table = pd.DataFrame({"pid": ["7", "8", "9", "10"], SPLIT_COL: [TRAIN, TRAIN, TEST, TRAIN]})
    frame = pd.DataFrame({"pid": [7, 8, 9, 10, 9], "x": range(5)})  # numeric IDs, 2 rows for 9
    train, test = apply_split(frame, table, patient_col="pid")
    assert train["pid"].tolist() == [7, 8, 10]
    assert test["x"].tolist() == [2, 4]


def test_apply_split_rejects_unassigned_patients_and_empty_sides():
    table = pd.DataFrame({"pid": ["a", "b"], SPLIT_COL: [TRAIN, TEST]})
    with pytest.raises(ValueError, match="make split"):
        apply_split(pd.DataFrame({"pid": ["a", "b", "zz"]}), table, patient_col="pid")
    with pytest.raises(ValueError, match="no train or no test"):
        apply_split(pd.DataFrame({"pid": ["a"]}), table, patient_col="pid")


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([("a", "train"), ("a", "test")], "exactly once"),
        ([("a", "valid")], "train/test"),
    ],
)
def test_load_split_validates(tmp_path, rows, match):
    pd.DataFrame(rows, columns=["pid", SPLIT_COL]).to_csv(tmp_path / "s.csv", index=False)
    with pytest.raises(ValueError, match=match):
        load_split(tmp_path / "s.csv", patient_col="pid")


def test_load_split_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="make split"):
        load_split(tmp_path / "none.csv", patient_col="pid")


def write_configs(tmp_path, clinical, ct, **split_overrides):
    clinical.to_csv(tmp_path / "clinical.csv", index=False)
    ct.to_csv(tmp_path / "ct_manifest.csv", index=False)
    split = {"file": str(tmp_path / "splits.csv"), "test_size": 0.25, "stratify": True}
    base = {"seed": 5, "data": {"patient_col": "pid", "label_col": "y"}, "split": split}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "clinical.yaml").write_text(
        yaml.safe_dump(
            {"extends": "base.yaml", "data": {"clinical_path": str(tmp_path / "clinical.csv")}}
        )
    )
    ct_cfg = {
        "extends": "base.yaml",
        "data": {"ct_manifest": str(tmp_path / "ct_manifest.csv")},
        "split": split_overrides,
    }
    (tmp_path / "ct.yaml").write_text(yaml.safe_dump(ct_cfg))
    return [load_config(tmp_path / "clinical.yaml"), load_config(tmp_path / "ct.yaml")]


def test_make_split_covers_union_of_cohorts(tmp_path):
    clinical = cohort(80)  # P0000-P0079
    ct = cohort(60, start=40).assign(ct_path="x.mha")  # P0040-P0099: overlap 40
    configs = write_configs(tmp_path, clinical, ct)
    table = make_split(configs)
    assert set(table["pid"]) == set(clinical["pid"]) | set(ct["pid"])
    assert load_split(tmp_path / "splits.csv", patient_col="pid").equals(table)


def test_collect_cohort_rejects_conflicting_labels(tmp_path):
    clinical = cohort(10)
    ct = clinical.assign(y=1 - clinical["y"], ct_path="x.mha")
    with pytest.raises(ValueError, match="different labels"):
        collect_cohort(write_configs(tmp_path, clinical, ct))


def test_configs_must_agree_on_split_settings(tmp_path):
    configs = write_configs(tmp_path, cohort(10), cohort(10).assign(ct_path="x"), test_size=0.5)
    with pytest.raises(ValueError, match=r"disagree on split\.test_size"):
        make_split(configs)


def test_missing_sources_are_skipped_but_not_all(tmp_path):
    configs = write_configs(tmp_path, cohort(40), cohort(10).assign(ct_path="x"))
    (tmp_path / "ct_manifest.csv").unlink()
    assert len(make_split(configs)) == 40
    (tmp_path / "clinical.csv").unlink()
    with pytest.raises(FileNotFoundError, match="No cohort tables"):
        make_split(configs)


def test_cli(tmp_path, capsys):
    write_configs(tmp_path, cohort(40), cohort(20).assign(ct_path="x"))
    main(["--config", str(tmp_path / "clinical.yaml"), "--config", str(tmp_path / "ct.yaml")])
    assert "train /" in capsys.readouterr().out
    assert (tmp_path / "splits.csv").exists()


def test_collect_cohort_reads_mapped_id_and_label_columns(tmp_path):
    raw = cohort(20).rename(columns={"pid": "SUBJECT", "y": "CANCER"})
    raw["SUBJECT"] = [f"00{i}" for i in range(20)]  # read as text, zeros kept
    raw.to_csv(tmp_path / "raw.csv", index=False)
    cfg = {
        "seed": 5,
        "data": {
            "patient_col": "pid",
            "label_col": "y",
            "clinical_path": str(tmp_path / "raw.csv"),
            "columns": {"pid": "SUBJECT", "y": "CANCER", "age": "AGE"},
        },
        "split": {"file": str(tmp_path / "s.csv"), "test_size": 0.25},
    }
    table = collect_cohort([cfg])
    assert list(table.columns) == ["pid", "y"]
    assert table["pid"].tolist() == raw["SUBJECT"].tolist()


def test_cli_writes_one_split_file_per_group_and_skips_empty_groups(tmp_path, capsys):
    write_configs(tmp_path, cohort(40), cohort(20).assign(ct_path="x"))  # CT ids: a subset
    other = cohort(30, start=500)
    other.to_csv(tmp_path / "other.csv", index=False)
    (tmp_path / "other.yaml").write_text(
        yaml.safe_dump(
            {
                "extends": "base.yaml",
                "data": {"clinical_path": str(tmp_path / "other.csv")},
                "split": {"file": str(tmp_path / "splits_other.csv")},
            }
        )
    )
    paths = [str(tmp_path / n) for n in ("clinical.yaml", "ct.yaml", "other.yaml")]
    main([arg for p in paths for arg in ("--config", p)])
    main_split = load_split(tmp_path / "splits.csv", patient_col="pid")
    other_split = load_split(tmp_path / "splits_other.csv", patient_col="pid")
    assert set(other_split["pid"]) == set(other["pid"])  # only its own cohort
    assert set(main_split["pid"]).isdisjoint(other_split["pid"])
    assert len(main_split) == 40
    assert capsys.readouterr().out.count("train /") == 2

    (tmp_path / "other.csv").unlink()  # a group without tables is skipped
    main([arg for p in paths for arg in ("--config", p)])
    with pytest.raises(FileNotFoundError, match="No cohort tables"):
        main(["--config", str(tmp_path / "other.yaml")])
