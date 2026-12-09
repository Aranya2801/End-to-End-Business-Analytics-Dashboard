"""RFM scoring, rule-based segments and a K-Means comparison."""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# (segment, rule on R and FM scores). Checked in order, first match wins.
SEGMENT_RULES = [
    ("Champions", lambda r, fm: (r >= 4) & (fm >= 4)),
    ("Loyal", lambda r, fm: (r >= 3) & (fm >= 4)),
    ("Potential loyalists", lambda r, fm: (r >= 4) & (fm >= 2)),
    ("New", lambda r, fm: (r >= 4) & (fm < 2)),
    ("Need attention", lambda r, fm: (r == 3) & (fm >= 2)),
    ("At risk", lambda r, fm: (r <= 2) & (fm >= 4)),
    ("About to sleep", lambda r, fm: (r == 3) & (fm < 2)),
    ("Hibernating", lambda r, fm: (r <= 2) & (fm >= 2)),
    ("Lost", lambda r, fm: r <= 2),
]


def rfm_table(con: duckdb.DuckDBPyConnection, as_of: dt.date | None = None) -> pd.DataFrame:
    """One row per customer with recency (days), frequency (orders) and monetary (net $)."""
    if as_of is None:
        as_of = con.execute("SELECT max(order_date) FROM orders").fetchone()[0]
    df = con.execute("""
        SELECT customer_id,
               datediff('day', max(order_date), ?::DATE) AS recency,
               count(*)                                  AS frequency,
               sum(net_revenue)                          AS monetary
        FROM order_facts WHERE order_date <= ?
        GROUP BY customer_id
    """, [as_of, as_of]).df()
    return score(df)


def _quintile(s: pd.Series, reverse: bool = False) -> pd.Series:
    # rank first so ties (lots of customers with frequency 1) do not break qcut
    q = pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return 6 - q if reverse else q


def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["R"] = _quintile(df["recency"], reverse=True)
    df["F"] = _quintile(df["frequency"])
    df["M"] = _quintile(df["monetary"])
    fm = np.round((df["F"] + df["M"]) / 2).astype(int)
    seg = pd.Series(pd.NA, index=df.index, dtype="object")
    for name, rule in SEGMENT_RULES:
        mask = seg.isna() & rule(df["R"], fm)
        seg[mask] = name
    df["segment"] = seg.fillna("Other")
    return df


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("segment").agg(customers=("customer_id", "size"),
                                  avg_recency=("recency", "mean"),
                                  avg_frequency=("frequency", "mean"),
                                  avg_monetary=("monetary", "mean"),
                                  total_monetary=("monetary", "sum"))
    g["share_customers"] = g["customers"] / g["customers"].sum()
    g["share_revenue"] = g["total_monetary"] / g["total_monetary"].sum()
    return g.sort_values("total_monetary", ascending=False)


def kmeans_features(df: pd.DataFrame) -> np.ndarray:
    # log because frequency and monetary are heavily right-skewed
    X = np.column_stack([np.log1p(df["recency"]), np.log1p(df["frequency"]),
                         np.log1p(df["monetary"])])
    return StandardScaler().fit_transform(X)


def choose_k(df: pd.DataFrame, ks: range = range(2, 9), sample: int = 8000,
             seed: int = 0) -> pd.DataFrame:
    X = kmeans_features(df)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def kmeans_segments(df: pd.DataFrame, k: int, seed: int = 0) -> pd.Series:
    X = kmeans_features(df)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    return pd.Series(labels, index=df.index, name="cluster")


def agreement(rule_segments: pd.Series, clusters: pd.Series) -> float:
    return float(adjusted_rand_score(rule_segments, clusters))


def future_value_by_segment(con: duckdb.DuckDBPyConnection, df: pd.DataFrame,
                            as_of: dt.date, horizon_days: int = 90,
                            col: str = "segment") -> pd.DataFrame:
    """Net revenue each segment actually produced in the next `horizon_days`.

    This is the check that matters: a segmentation is only useful if it
    separates customers by what they do next, not just by what they did.
    """
    fut = con.execute("""
        SELECT customer_id, sum(net_revenue) AS future_revenue, count(*) AS future_orders
        FROM order_facts
        WHERE order_date > ?::DATE AND order_date <= ?::DATE + INTERVAL (?) DAY
        GROUP BY customer_id
    """, [as_of, as_of, horizon_days]).df()
    m = df.merge(fut, on="customer_id", how="left").fillna({"future_revenue": 0, "future_orders": 0})
    m["active_next"] = m["future_orders"] > 0
    return (m.groupby(col)
             .agg(customers=("customer_id", "size"),
                  pct_active_next=("active_next", "mean"),
                  future_revenue_per_customer=("future_revenue", "mean"))
             .sort_values("future_revenue_per_customer", ascending=False))
