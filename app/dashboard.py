"""Streamlit dashboard.

    streamlit run app/dashboard.py

Needs data/warehouse.duckdb (python -m bizdash setup). The churn and
forecast tabs also use reports/results.json and data/churn_model.joblib
when they exist (python -m bizdash experiments); without them the churn
model is trained on the spot, which takes about ten seconds.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bizdash import anomaly, churn, cohorts, forecast, kpis, marketing, rfm  # noqa: E402
from bizdash.config import DATA_DIR, DB_PATH, REPORTS_DIR  # noqa: E402
from bizdash.warehouse import connect  # noqa: E402

st.set_page_config(page_title="Business analytics", layout="wide")

BLUE = "#3b6ea5"
PLOT = {"template": "plotly_white", "margin": {"l": 10, "r": 10, "t": 40, "b": 10}}


@st.cache_resource
def _base_con():
    return connect(DB_PATH)


def con():
    # one cursor per rerun; DuckDB connections should not be shared across threads
    return _base_con().cursor()


@st.cache_data
def results() -> dict | None:
    p = REPORTS_DIR / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def options() -> dict:
    c = con()
    return {
        "regions": c.execute("SELECT DISTINCT region FROM customers ORDER BY 1").df()["region"].tolist(),
        "categories": c.execute("SELECT DISTINCT category FROM products ORDER BY 1").df()["category"].tolist(),
        "channels": c.execute("SELECT DISTINCT channel FROM customers ORDER BY 1").df()["channel"].tolist(),
        "bounds": kpis.date_bounds(c),
    }


def money(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    for unit, div in [("M", 1e6), ("k", 1e3)]:
        if abs(x) >= div:
            return f"${x / div:,.2f}{unit}"
    return f"${x:,.0f}"


def pct(x: float | None) -> str | None:
    return None if x is None else f"{x:+.1%}"


try:
    opts = options()
except FileNotFoundError:
    st.error("No warehouse found. Run `python -m bizdash setup` first.")
    st.stop()

lo, hi = opts["bounds"]
with st.sidebar:
    st.header("Filters")
    default_start = max(lo, dt.date(hi.year, 1, 1))
    dates = st.date_input("Period", (default_start, hi), min_value=lo, max_value=hi)
    start, end = (dates if isinstance(dates, tuple) and len(dates) == 2 else (default_start, hi))
    regions = st.multiselect("Region", opts["regions"])
    categories = st.multiselect("Category", opts["categories"])
    channels = st.multiselect("Acquisition channel", opts["channels"])
    st.caption("Synthetic data. See the README for how it was generated.")

F = kpis.Filters(start, end, regions, categories, channels)

tabs = st.tabs(["Overview", "Customers", "Churn", "Forecast", "Anomalies", "Marketing"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    s = kpis.summary(con(), F)
    cols = st.columns(6)
    cols[0].metric("Net revenue", money(s["net_revenue"]["value"]), pct(s["net_revenue"]["change"]))
    cols[1].metric("Gross margin", f"{s['gross_margin']['value']:.1%}", pct(s["gross_margin"]["change"]))
    cols[2].metric("Orders", f"{s['orders']['value']:,.0f}", pct(s["orders"]["change"]))
    cols[3].metric("Avg order value", money(s["aov"]["value"]), pct(s["aov"]["change"]))
    cols[4].metric("New customers", f"{s['new_customers']['value']:,}", pct(s["new_customers"]["change"]))
    cols[5].metric("Return rate", f"{s['return_rate']['value']:.1%}", pct(s["return_rate"]["change"]),
                   delta_color="inverse")
    st.caption(f"Change is against the {(end - start).days + 1} days before {start}.")

    grain = st.radio("Grain", ["day", "week", "month"], index=1, horizontal=True)
    tr = kpis.revenue_trend(con(), F, grain)
    fig = go.Figure()
    fig.add_bar(x=tr.period, y=tr.net_revenue, name="net revenue", marker_color=BLUE)
    fig.add_scatter(x=tr.period, y=tr.gross_profit, name="gross profit", line={"color": "#c0504d"})
    fig.update_layout(title="Revenue and profit", **PLOT, legend={"orientation": "h"})
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    cat = kpis.breakdown(con(), F, "category")
    cat["label"] = cat["margin"].map("{:.0%} margin".format)
    fig = px.bar(cat, x="net_revenue", y="category", orientation="h", text="label",
                 title="Net revenue by category")
    fig.update_traces(marker_color=BLUE, textposition="outside", cliponaxis=False)
    fig.update_layout(**PLOT, yaxis={"categoryorder": "total ascending"},
                      xaxis={"range": [0, cat["net_revenue"].max() * 1.25]})
    c1.plotly_chart(fig, use_container_width=True)
    stt = kpis.breakdown(con(), F, "state")
    fig = px.choropleth(stt, locations="state", locationmode="USA-states", scope="usa",
                        color="net_revenue", color_continuous_scale="Blues", title="Revenue by state")
    fig.update_layout(**PLOT)
    c2.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    hm = kpis.weekday_month_heatmap(con(), F)
    piv = hm.pivot(index="weekday", columns="month", values="avg_revenue")
    piv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(piv)]
    fig = px.imshow(piv, color_continuous_scale="Blues", aspect="auto",
                    title="Average daily revenue, weekday x month")
    fig.update_layout(**PLOT)
    c1.plotly_chart(fig, use_container_width=True)
    tp = kpis.top_products(con(), F, 12)
    c2.markdown("**Top products**")
    c2.dataframe(tp.style.format({"net_revenue": "${:,.0f}", "margin": "{:.1%}",
                                  "return_rate": "{:.1%}"}),
                 hide_index=True, use_container_width=True, height=380)

# ------------------------------------------------------------------ customers
with tabs[1]:
    st.subheader("Cohort retention")
    mat = cohorts.retention_matrix(con(), 12)
    m = mat.drop(columns="size").iloc[:, 1:]
    fig = px.imshow(m, color_continuous_scale="Blues", aspect="auto", zmin=0, zmax=0.5,
                    labels={"x": "months since first order", "y": "cohort", "color": "retained"},
                    text_auto=".0%")
    fig.update_layout(**PLOT, height=700)
    fig.update_yaxes(tickformat="%Y-%m")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("RFM segments")
    as_of = st.date_input("Score customers as of", min(end, hi), min_value=lo, max_value=hi,
                          key="rfm_asof")
    r = rfm.rfm_table(con(), as_of)
    summ = rfm.segment_summary(r).reset_index()
    c1, c2 = st.columns([3, 2])
    fig = px.treemap(summ, path=["segment"], values="customers", color="avg_monetary",
                     color_continuous_scale="Blues", title="Customers per segment (colour = avg spend)")
    fig.update_layout(**PLOT)
    c1.plotly_chart(fig, use_container_width=True)
    c2.dataframe(summ[["segment", "customers", "avg_recency", "avg_frequency", "avg_monetary",
                       "share_revenue"]].style.format(
        {"avg_recency": "{:.0f}", "avg_frequency": "{:.1f}", "avg_monetary": "${:,.0f}",
         "share_revenue": "{:.1%}"}), hide_index=True, use_container_width=True)
    if as_of <= hi - dt.timedelta(days=90):
        fut = rfm.future_value_by_segment(con(), r, as_of).reset_index()
        st.markdown("**What each segment did in the next 90 days**")
        st.dataframe(fut.style.format({"pct_active_next": "{:.1%}",
                                       "future_revenue_per_customer": "${:,.0f}"}),
                     hide_index=True, use_container_width=True)
        st.caption("Quintile RFM labels are relative. In a business where most customers "
                   "leave within a year, 'Loyal' and 'At risk' are mostly people who already left.")

    ltv = cohorts.cumulative_revenue_per_customer(con(), "channel", 12)
    fig = px.line(ltv, x="month", y="cum_revenue_per_customer", color="channel", markers=True,
                  title="Cumulative net revenue per acquired customer (cohorts at least 12 months old)")
    fig.update_layout(**PLOT)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ churn
with tabs[2]:
    res = results()
    if res:
        c = res["churn"][list(k for k in res["churn"] if k.startswith("20"))[0]]
        cols = st.columns(4)
        cols[0].metric("Out-of-time AUC (GBM)", f"{c['gbm']['auc']:.3f}")
        cols[1].metric("Logistic regression", f"{c['logreg']['auc']:.3f}")
        cols[2].metric("Recency rule", f"{c['recency_rule']['auc']:.3f}")
        cols[3].metric("Leaky setup (wrong)",
                       f"{res['churn']['leakage']['leaky_features_random_split']['auc']:.3f}")
        st.caption("Churn = no order in the 90 days after the cutoff. Numbers from "
                   "reports/results.json.")

    @st.cache_resource
    def churn_model():
        p = DATA_DIR / "churn_model.joblib"
        if p.exists():
            return joblib.load(p)
        c = con()
        cut = [dt.date(2024, 3, 31), dt.date(2024, 6, 30), dt.date(2024, 9, 30)]
        df = pd.concat([churn.snapshot(c, x) for x in cut], ignore_index=True)
        return churn.make_model("gbm").fit(df[churn.NUMERIC + churn.CATEGORICAL], df["churned"])

    scored = churn.score_customers(con(), churn_model(), hi)
    if regions:
        scored = scored[scored.region.isin(regions)]
    if channels:
        scored = scored[scored.channel.isin(channels)]
    c1, c2 = st.columns(2)
    fig = px.histogram(scored, x="churn_risk", nbins=40, title=f"Churn risk, customers active in the year to {hi}")
    fig.update_traces(marker_color=BLUE)
    fig.update_layout(**PLOT)
    c1.plotly_chart(fig, use_container_width=True)
    by = scored.groupby("channel").agg(customers=("customer_id", "size"),
                                       mean_risk=("churn_risk", "mean"),
                                       revenue_at_risk=("value_at_risk", "sum")).reset_index()
    by["label"] = by["mean_risk"].map("avg risk {:.0%}".format)
    fig = px.bar(by, x="channel", y="revenue_at_risk", text="label",
                 title="Expected 90-day revenue at risk by channel")
    fig.update_traces(marker_color="#c0504d", textposition="outside", cliponaxis=False)
    fig.update_layout(**PLOT)
    c2.plotly_chart(fig, use_container_width=True)
    st.markdown("**Customers to call first** (risk x revenue in the last 90 days)")
    show = scored[["customer_id", "channel", "region", "recency", "frequency", "revenue_90d",
                   "first_delivery_days", "churn_risk", "value_at_risk"]].head(50)
    st.dataframe(show.style.format({"revenue_90d": "${:,.0f}", "churn_risk": "{:.1%}",
                                    "value_at_risk": "${:,.0f}"}),
                 hide_index=True, use_container_width=True)
    if res:
        imp = pd.DataFrame(res["churn"]["importance"])
        fig = px.bar(imp, x="auc_drop", y="feature", orientation="h", error_x="std",
                     title="Permutation importance (drop in test AUC)")
        fig.update_layout(**PLOT, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ forecast
with tabs[3]:
    res = results()
    y = kpis.daily_series(con(), "net_revenue")
    ev = forecast.future_events(con(), y.index[-1] + pd.Timedelta(days=60))
    q = res["forecast"]["interval"]["log_margin_all_folds"] if res else None
    fc = forecast.forecast_future(y, ev, 28, q)
    hist = y.iloc[-150:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="actual", line={"color": "#444"})
    if q is not None:
        fig.add_scatter(x=fc.date, y=fc.hi80, line={"width": 0}, showlegend=False)
        fig.add_scatter(x=fc.date, y=fc.lo80, fill="tonexty", line={"width": 0},
                        fillcolor="rgba(59,110,165,0.2)", name="80% interval")
    fig.add_scatter(x=fc.date, y=fc.forecast, name="forecast", line={"color": BLUE, "width": 2})
    fig.update_layout(title="Daily net revenue, next 28 days (Holt-Winters + promo calendar)", **PLOT)
    st.plotly_chart(fig, use_container_width=True)
    if res:
        st.markdown("**Backtest, 13 origins across 2024, 28 days ahead each**")
        bt = pd.DataFrame(res["forecast"]["all_days"])
        st.dataframe(bt[["model", "wape", "smape", "bias", "wape_event_days"]].style.format(
            {"wape": "{:.1%}", "smape": "{:.1%}", "bias": "{:+.1%}", "wape_event_days": "{:.1%}"}),
            hide_index=True, use_container_width=True)
        iv = res["forecast"]["interval"]
        st.caption(f"Interval coverage on held-out folds: GBM quantile loss {iv['gbm_quantile_coverage']:.0%}, "
                   f"conformal {iv['conformal_coverage']:.0%} (target 80%).")
    else:
        st.info("Run `python -m bizdash experiments` for backtest numbers and calibrated intervals.")

# ------------------------------------------------------------------ anomalies
with tabs[4]:
    c1, c2 = st.columns([1, 3])
    metric = c1.selectbox("Metric", ["orders", "net_revenue", "customers"])
    thresh = c1.slider("Threshold (robust z)", 2.0, 6.0, 3.5, 0.25)
    use_cal = c1.checkbox("Ignore known promo days", True)
    y = kpis.daily_series(con(), metric)
    evd = kpis.calendar_event_dates(con())
    flags = anomaly.robust_weekday(y, thresh=thresh, skip=evd if use_cal else None)
    ratio = anomaly.weekday_ratio(y)
    fig = go.Figure()
    fig.add_scatter(x=y.index, y=y, line={"color": "#999", "width": 1}, name=metric)
    fl = y[flags]
    fig.add_scatter(x=fl.index, y=fl, mode="markers", marker={"color": "#c0504d", "size": 9},
                    name="flagged")
    fig.update_layout(title=f"{metric}: {int(flags.sum())} days flagged", **PLOT)
    c2.plotly_chart(fig, use_container_width=True)
    tbl = pd.DataFrame({"date": fl.index.date, "value": fl.values,
                        "vs usual weekday": np.expm1(ratio[flags].values)})
    st.dataframe(tbl.sort_values("date", ascending=False).style.format(
        {"value": "{:,.0f}", "vs usual weekday": "{:+.0%}"}), hide_index=True, use_container_width=True)
    st.caption("Each day is compared with the median of the same weekday over the previous four "
               "weeks and scaled by a trailing median absolute deviation, so the check only uses "
               "data that existed on that day.")

# ------------------------------------------------------------------ marketing
with tabs[5]:
    econ = marketing.channel_economics(con())
    st.dataframe(econ.style.format({"gp_12m_per_customer": "${:,.0f}", "rev_12m_per_customer": "${:,.0f}",
                                    "orders_12m_per_customer": "{:.1f}", "cac": "${:,.2f}",
                                    "gp_to_cac": "{:.1f}x"}, na_rep="-"),
                 hide_index=True, use_container_width=True)
    cac = marketing.monthly_cac(con())
    if channels:
        cac = cac[cac.channel.isin(channels)]
    c1, c2 = st.columns(2)
    fig = px.line(cac, x="month", y="cac", color="channel", title="Customer acquisition cost by month")
    fig.update_layout(**PLOT)
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.area(cac, x="month", y="spend", color="channel", title="Monthly spend")
    fig.update_layout(**PLOT)
    c2.plotly_chart(fig, use_container_width=True)
