import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.transforms import CIGARETTES_PER_PACK, pack_years


def test_pack_years_definition():
    # 1 pack/day for 1 year = 1 pack-year; 2 packs/day for 10 years = 20 pack-years
    assert pack_years(CIGARETTES_PER_PACK, 1) == 1.0
    assert pack_years(40, 10) == 20.0
    assert pack_years(10, 30) == 15.0
    assert pack_years(0, 40) == 0.0


def test_pack_years_series_keeps_index_and_propagates_nan():
    cpd = pd.Series([20.0, np.nan, 10.0], index=["a", "b", "c"])
    years = pd.Series([5.0, 10.0, np.nan], index=["a", "b", "c"])
    out = pack_years(cpd, years)
    assert isinstance(out, pd.Series)
    assert out.name == "pack_years"
    assert list(out.index) == ["a", "b", "c"]
    assert out["a"] == 5.0
    assert out[["b", "c"]].isna().all()


def test_pack_years_array():
    out = pack_years(np.array([20, 40]), np.array([1, 2]))
    np.testing.assert_allclose(out, [1.0, 4.0])


@pytest.mark.parametrize(("cpd", "years"), [(-1, 10), (10, -1)])
def test_pack_years_rejects_negative(cpd, years):
    with pytest.raises(ValueError, match="non-negative"):
        pack_years(cpd, years)
