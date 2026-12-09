import datetime as dt
import shutil

import numpy as np
import pandas as pd
import pytest

from bizdash import anomaly, churn, forecast
from bizdash.config import DB_PATH
from bizdash.warehouse import connect

CUT = dt.date(2024, 3, 31)


def test_churn_features_do_not_see_the_future(con, tmp_path):
    """Deleting every order after the cutoff must not change a single feature."""
    before = churn.snapshot(con, CUT).set_index("customer_id").sort_index()
    copy = tmp_path / "w.duckdb"
    shutil.copy(DB_PATH, copy)
    c2 = connect(copy, read_only=False)
    c2.execute("DELETE FROM order_items WHERE order_id IN (SELECT order_id FROM orders WHERE order_date > ?)", [CUT])
    c2.execute("DELETE FROM orders WHERE order_date > ?", [CUT])
    after = churn.snapshot(c2, CUT).set_index("customer_id").sort_index()
    c2.close()
    cols = churn.NUMERIC + churn.CATEGORICAL
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert after["churned"].all()  # with the future deleted, everyone looks churned


def test_out_of_time_rejects_overlap(con):
    with pytest.raises(ValueError):
        churn.out_of_time(con, [dt.date(2024, 3, 1)], dt.date(2024, 4, 1))


def test_churn_model_beats_chance(con):
    r = churn.out_of_time(con, [dt.date(2023, 9, 30), dt.date(2023, 12, 31)], dt.date(2024, 6, 30))
    assert r["models"]["gbm"]["auc"] > 0.7
    assert r["models"]["logreg"]["auc"] > 0.7


def test_error_metrics():
    e = forecast.errors(np.array([100, 200]), np.array([110, 180]))
    assert e["mae"] == pytest.approx(15)
    assert e["wape"] == pytest.approx(30 / 300)
    assert e["bias"] == pytest.approx(-10 / 300)


def test_conformal_margin_covers():
    rng = np.random.default_rng(0)
    actual = rng.lognormal(10, 0.3, 2000)
    pred = np.full_like(actual, np.exp(10))
    q = forecast.conformal_log_margin(pd.DataFrame({"actual": actual[:1000], "pred": pred[:1000]}))
    a, p = actual[1000:], pred[1000:]
    cov = np.mean((a >= p * np.exp(-q)) & (a <= p * np.exp(q)))
    assert 0.76 < cov < 0.84


def test_event_uplift_finds_planted_multiplier():
    idx = pd.date_range("2022-01-01", "2023-12-31")
    y = pd.Series(1000.0, index=idx)
    ev = pd.Series({pd.Timestamp("2022-11-25"): "bf", pd.Timestamp("2023-11-24"): "bf"})
    y[ev.index] *= 2.5
    assert forecast.event_uplift(y, ev)["bf"] == pytest.approx(2.5)


def test_backtest_runs(con):
    from bizdash import kpis

    y = kpis.daily_series(con)
    ev = forecast.future_events(con, y.index[-1] + pd.Timedelta(days=60))
    bt = forecast.backtest(y, ev, [pd.Timestamp("2024-06-30")], horizon=14, with_intervals=False)
    assert set(bt.model) >= {"seasonal_naive", "holt_winters", "holt_winters_events", "gbm_calendar"}
    assert len(bt) == 14 * bt.model.nunique()
    assert np.isfinite(bt.pred).all()


def test_robust_detector_on_toy_series():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-01", periods=300)
    y = pd.Series(500 * (1 + 0.15 * (idx.dayofweek >= 5)) * rng.normal(1, 0.03, 300), index=idx)
    bad = [idx[100], idx[200]]
    y[bad[0]] *= 0.4
    y[bad[1]] *= 2.0
    flags = anomaly.robust_weekday(y)
    assert flags[bad].all()
    assert flags.sum() <= 4
    truth = pd.DataFrame({"date": bad, "kind": ["drop", "spike"]})
    m = anomaly.evaluate(flags, truth, pd.DatetimeIndex([]))
    assert m["recall"] == 1.0
