import datetime as dt

import pytest

from m5.transformations import (add_status, build_features, build_next_day_features, build_silver_sales,
                                check_quality, quality_report)


def silver_rows(spark, sales):
    start = dt.date(2016, 1, 1)
    return spark.createDataFrame(
        [(start + dt.timedelta(days=i), "I1", "D", "C", "CA_1", "CA", s, 2.0, True, "none", 0, 0)
         for i, s in enumerate(sales)],
        "date date, item_id string, dept_id string, cat_id string, store_id string, state_id string, "
        "sales int, sell_price double, is_on_sale boolean, event_name string, is_event int, snap int")


def test_features_only_use_the_past(spark):
    row = build_features(silver_rows(spark, list(range(29)))).collect()[0]
    assert (row.sales, row.lag_1, row.lag_7, row.lag_28) == (28, 27.0, 21.0, 0.0)
    assert row.rolling_mean_7 == pytest.approx(sum(range(21, 28)) / 7)
    # Cambiar la venta de hoy no puede alterar ninguna variable de hoy.
    other = build_features(silver_rows(spark, list(range(28)) + [999])).collect()[0]
    assert other.rolling_mean_7 == row.rolling_mean_7 and other.rolling_std_28 == row.rolling_std_28


def test_days_without_event_are_kept(spark):
    sales = spark.createDataFrame([("I1", "D", "C", "CA_1", "CA", "3", "4")],
                                  "item_id string, dept_id string, cat_id string, store_id string, "
                                  "state_id string, d_1 string, d_2 string")
    cal = spark.createDataFrame([("d_1", "2016-01-01", "1", "NewYear", "1", "0", "0"),
                                 ("d_2", "2016-01-02", "1", None, "0", "1", "0")],
                                "d string, date string, wm_yr_wk string, event_name_1 string, "
                                "snap_CA string, snap_TX string, snap_WI string")
    prices = spark.createDataFrame([("CA_1", "I1", "1", "2.5")],
                                   "store_id string, item_id string, wm_yr_wk string, sell_price string")
    rows = build_silver_sales(sales, cal, prices, ["CA_1"], "2016-01-01").orderBy("date").collect()
    assert [(r.sales, r.is_event, r.snap) for r in rows] == [(3, 1, 1), (4, 0, 0)]


def test_quality_detects_duplicates(spark):
    df = silver_rows(spark, [1, 2])
    check_quality(quality_report(df))
    with pytest.raises(ValueError, match="duplicate_keys"):
        check_quality(quality_report(df.union(df)))


def test_next_day_uses_real_history(spark):
    silver = silver_rows(spark, list(range(30)))   # del 1 al 30 de enero de 2016
    cal = spark.createDataFrame([("d_31", "2016-01-31", "5", None, "1", "0", "0")],
                                "d string, date string, wm_yr_wk string, event_name_1 string, "
                                "snap_CA string, snap_TX string, snap_WI string")
    prices = spark.createDataFrame([("CA_1", "OTRO", "5", "9.0")],
                                   "store_id string, item_id string, wm_yr_wk string, sell_price string")
    rows = build_next_day_features(silver, cal, prices).collect()
    assert len(rows) == 1
    r = rows[0]
    assert (str(r.date), r.sales, r.lag_1, r.lag_7, r.lag_28) == ("2016-01-31", None, 29.0, 23.0, 2.0)
    assert r.rolling_mean_28 == pytest.approx(sum(range(2, 30)) / 28)
    assert (r.sell_price, r.snap) == (2.0, 1.0)   # sin precio nuevo, conserva el último
    with pytest.raises(ValueError, match="calendario"):
        build_next_day_features(silver, cal.where("false"), prices)


def test_status_rules_and_priority(spark):
    cases = [(5, 1.0, 4, "Rotura"), (0, 1.0, 4, "Sin ventas"), (4, 2.0, 6, "Venta alta"),
             (1, 0.4, 2, "Normal"), (3, 2.5, 6, "Normal")]
    df = spark.createDataFrame(cases, "sales int, predicted_sales double, recommended_stock int, expected string")
    assert add_status(df).where("status <> expected").count() == 0
