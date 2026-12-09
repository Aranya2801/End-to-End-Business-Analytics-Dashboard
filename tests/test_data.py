import pandas as pd

from bizdash.config import RAW_DIR
from bizdash.generate import calendar_events, generate


def test_generator_is_deterministic(tmp_path):
    a = generate(tmp_path / "a", scale=0.05, seed=3)
    b = generate(tmp_path / "b", scale=0.05, seed=3)
    assert a["counts"] == b["counts"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / "orders.parquet"),
                                  pd.read_parquet(tmp_path / "b" / "orders.parquet"))


def test_planted_anomalies_avoid_promo_days(truth):
    events = set(pd.to_datetime(pd.read_parquet(RAW_DIR / "calendar_events.parquet")["date"]))
    planted = pd.to_datetime([a["date"] for a in truth["anomalies"]])
    assert len(planted) >= 12
    for d in planted:
        for off in range(-3, 4):
            assert d + pd.Timedelta(days=off) not in events


def test_black_friday_dates():
    ev = calendar_events([2022, 2023, 2024])
    bf = ev[ev.event == "black_friday"]["date"].dt.strftime("%Y-%m-%d").tolist()
    assert bf == ["2022-11-25", "2023-11-24", "2024-11-29"]


def test_every_customer_has_a_first_order_on_signup(con):
    bad = con.execute("""
        SELECT count(*) FROM customers c
        LEFT JOIN (SELECT customer_id, min(order_date) d FROM orders GROUP BY 1) o USING (customer_id)
        WHERE o.d IS NULL OR o.d <> c.signup_date""").fetchone()[0]
    assert bad == 0


def test_revenue_ties_out(con):
    raw = con.execute("""
        SELECT sum(quantity * unit_price * (1 - discount_pct)) FROM order_items""").fetchone()[0]
    view = con.execute("SELECT sum(revenue) FROM daily_sales").fetchone()[0]
    assert abs(raw - view) < 1e-6 * raw


def test_daily_sales_has_no_gaps(con):
    n, lo, hi = con.execute("SELECT count(*), min(date), max(date) FROM daily_sales").fetchone()
    assert n == (hi - lo).days + 1


def test_net_revenue_never_exceeds_revenue(con):
    assert con.execute("SELECT count(*) FROM order_facts WHERE net_revenue > revenue + 1e-9").fetchone()[0] == 0
