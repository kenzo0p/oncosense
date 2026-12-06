import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.features import MISSING_CATEGORY, build_preprocessor


@pytest.fixture
def train():
    return pd.DataFrame(
        {"n": [1.0, 2.0, np.nan, 5.0], "c": np.array(["a", "b", np.nan, "a"], dtype=object)}
    )


def test_numeric_impute_and_scale_learned_from_fit_data_only(train):
    pre = build_preprocessor(["n"], [], missing_indicator=True).fit(train)
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_[0] == 2.0  # median of 1, 2, 5
    test = pd.DataFrame({"n": [100.0, np.nan]})
    out = pre.transform(test)
    # The test value must not change the fitted statistics
    assert imputer.statistics_[0] == 2.0
    assert out.shape == (2, 2)  # value + missing indicator
    assert not out.isna().any().any()


def test_scaled_train_has_zero_mean_unit_variance(train):
    out = build_preprocessor(["n"], [], missing_indicator=False).fit_transform(train)
    np.testing.assert_allclose(out.iloc[:, 0].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(out.iloc[:, 0].std(ddof=0), 1, atol=1e-12)


def test_categorical_missing_and_unseen(train):
    pre = build_preprocessor([], ["c"]).fit(train)
    names = list(pre.get_feature_names_out())
    assert names == ["cat__c_a", "cat__c_b", f"cat__c_{MISSING_CATEGORY}"]
    out = pre.transform(pd.DataFrame({"c": np.array(["zzz", np.nan], dtype=object)}))
    assert out.iloc[0].sum() == 0  # unseen category -> all zeros
    assert out.loc[1, f"cat__c_{MISSING_CATEGORY}"] == 1


def test_output_is_dataframe_with_names_and_input_unchanged(train):
    before = train.copy()
    out = build_preprocessor(["n"], ["c"]).fit_transform(train)
    assert isinstance(out, pd.DataFrame)
    assert out.columns[0].startswith("num__")
    pd.testing.assert_frame_equal(train, before)


def test_requires_some_feature():
    with pytest.raises(ValueError):
        build_preprocessor([], [])
