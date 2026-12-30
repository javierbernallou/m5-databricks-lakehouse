import pandas as pd
import pytest

from m5.modeling import critical_ratio, newsvendor_stock, policy_summary, regression_metrics, temporal_split


def test_split_is_ordered_and_28_days():
    df = pd.DataFrame({"date": pd.date_range("2016-01-01", periods=100)})
    train, valid, test = temporal_split(df)
    assert (len(train), len(valid), len(test)) == (44, 28, 28)
    assert train.date.max() < valid.date.min() and valid.date.max() < test.date.min()


def test_metrics():
    m = regression_metrics([2, 2], [1, 4])
    assert (m["mae"], m["wape"], m["bias"]) == (1.5, 0.75, 0.25)


def test_newsvendor():
    assert critical_ratio() == pytest.approx(0.9375)
    assert list(newsvendor_stock([2.0, 2.0], [0.0, 1.0])) == [2, 4]


def test_policy_cost():
    s = policy_summary("x", stock=[3, 1], sales=[2, 2], price=[10, 10])
    assert s["total_cost"] == pytest.approx(0.2 + 3.0)
    assert s["fill_rate"] == 0.75
