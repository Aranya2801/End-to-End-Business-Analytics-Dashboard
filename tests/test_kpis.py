import datetime as dt

import pytest

from bizdash import cohorts, kpis, marketing, rfm


def test_summary_keys_and_previous_period(con):
    f = kpis.Filters(dt.date(2024, 1, 1), dt.date(2024, 6, 30))
    s = kpis.summary(con, f)
    for k in ["net_revenue", "orders", "aov", "gross_margin", "new_customers", "return_rate"]:
        assert s[k]["value"] is not None
        assert s[k]["previous"] is not None
    assert 0 < s["gross_margin"]["value"] < 1


def test_filters_narrow_results(con):
    every = kpis.breakdown(con, kpis.Filters(), "region")["net_revenue"].sum()
    west = kpis.breakdown(con, kpis.Filters(regions=["West"]), "region")
    assert list(west["region"]) == ["West"]
    assert west["net_revenue"].sum() < every


def test_filters_are_parameterised(con):
    # an injection attempt is just a value that matches nothing
    df = kpis.breakdown(con, kpis.Filters(regions=["West') OR TRUE --"]), "region")
    assert df.empty


def test_bad_grain_rejected(con):
    with pytest.raises(ValueError):
        kpis.revenue_trend(con, kpis.Filters(), "fortnight")


def test_retention_matrix_shape(con):
    m = cohorts.retention_matrix(con, 6)
    assert (m[0] == 1.0).all()
    vals = m.drop(columns=["size", 0]).stack().dropna()
    assert ((vals >= 0) & (vals <= 1)).all()
    # the newest cohort cannot have month-1 data yet
    assert m[1].isna().iloc[-1]


def test_rfm_scores(con):
    r = rfm.rfm_table(con, dt.date(2024, 6, 30))
    for c in "RFM":
        assert set(r[c].unique()) <= {1, 2, 3, 4, 5}
    assert r["segment"].notna().all()
    assert (r["recency"] >= 0).all()


def test_cac_recovers_planted_values(con, truth):
    econ = marketing.channel_economics(con).set_index("channel")
    for ch, cac in truth["true_cac"].items():
        assert econ.loc[ch, "cac"] == pytest.approx(cac, rel=0.15)
