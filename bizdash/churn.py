"""Churn prediction with a point-in-time feature store.

A customer counts as churned at cutoff T if they place no order in the
90 days after T. Features only look at orders on or before T. Training
uses several earlier cutoffs stacked together and the test cutoff is
later than every training label window, so nothing from the test period
can leak into training.

Only customers who ordered in the 365 days before T are scored. Anyone
quiet for over a year is gone already and would make the task look
easier than it is.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HORIZON = 90
ACTIVE_WINDOW = 365
NUMERIC = ["recency", "frequency", "monetary", "aov", "tenure", "orders_90d", "revenue_90d",
           "mean_gap", "discount_share", "return_rate", "first_delivery_days",
           "max_delivery_days", "n_categories"]
CATEGORICAL = ["channel", "region", "age_band"]

FEATURE_SQL = """
WITH o AS (
    SELECT * FROM order_facts WHERE order_date <= $F
),
lines AS (
    SELECT customer_id, avg(returned::INT) AS return_rate, count(DISTINCT category) AS n_categories
    FROM order_lines WHERE order_date <= $F GROUP BY customer_id
),
ranked AS (
    SELECT customer_id, order_date, delivery_days,
           row_number() OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS rn,
           order_date - lag(order_date) OVER (PARTITION BY customer_id ORDER BY order_date, order_id) AS gap
    FROM o
),
agg AS (
    SELECT customer_id,
           datediff('day', max(order_date), $F)                        AS recency,
           count(*)                                                    AS frequency,
           sum(net_revenue)                                            AS monetary,
           avg(revenue)                                                AS aov,
           datediff('day', min(order_date), $F)                        AS tenure,
           count(*) FILTER (WHERE order_date > $F - INTERVAL 90 DAY)   AS orders_90d,
           coalesce(sum(net_revenue) FILTER (WHERE order_date > $F - INTERVAL 90 DAY), 0) AS revenue_90d,
           avg(discounted::INT)                                        AS discount_share,
           max(delivery_days)                                          AS max_delivery_days
    FROM o GROUP BY customer_id
),
gaps AS (
    SELECT customer_id,
           avg(gap)                                     AS mean_gap,
           max(delivery_days) FILTER (WHERE rn = 1)     AS first_delivery_days
    FROM ranked GROUP BY customer_id
),
future AS (
    SELECT customer_id, count(*) AS future_orders
    FROM orders
    WHERE order_date > $T AND order_date <= $T + INTERVAL (HORIZON) DAY
    GROUP BY customer_id
)
SELECT a.*, g.mean_gap, g.first_delivery_days, l.return_rate, l.n_categories,
       c.channel, c.region, c.age_band,
       coalesce(f.future_orders, 0) = 0 AS churned,
       $T AS cutoff
FROM agg a
JOIN gaps g USING (customer_id)
JOIN lines l USING (customer_id)
JOIN customers c USING (customer_id)
LEFT JOIN future f USING (customer_id)
WHERE a.recency <= ACTIVE
"""


def snapshot(con: duckdb.DuckDBPyConnection, cutoff: dt.date,
             feature_cutoff: dt.date | None = None) -> pd.DataFrame:
    """Features as of `cutoff` and the churn label for the following 90 days.

    `feature_cutoff` exists only for the leakage experiment: setting it
    later than `cutoff` lets features see the label window, which is the
    mistake this module is built to avoid.
    """
    sql = (FEATURE_SQL.replace("HORIZON", str(HORIZON))
           .replace("ACTIVE", str(ACTIVE_WINDOW)))
    if feature_cutoff is not None:
        # leaky mode: recency is measured at the wrong date, so the active filter
        # is applied by the caller using the honest snapshot instead
        sql = sql.replace(f"WHERE a.recency <= {ACTIVE_WINDOW}", "WHERE TRUE")
    df = con.execute(sql, {"F": feature_cutoff or cutoff, "T": cutoff}).df()
    df["mean_gap"] = df["mean_gap"].astype(float).fillna(df["tenure"].astype(float) + 1)
    df["churned"] = df["churned"].astype(int)
    return df


def make_model(kind: str) -> Pipeline:
    if kind == "logreg":
        pre = ColumnTransformer([
            ("num", Pipeline([("log", _Log1p()), ("sc", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    if kind == "gbm":
        pre = ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                             min_samples_leaf=50, l2_regularization=1.0,
                                             early_stopping=True, random_state=0)
        return Pipeline([("pre", pre), ("clf", clf)])
    raise ValueError(kind)


class _Log1p:
    """Tiny transformer so the pipeline stays picklable without FunctionTransformer lambdas."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))

    def get_params(self, deep: bool = True) -> dict:
        return {}

    def set_params(self, **_: object) -> _Log1p:
        return self


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": float(np.mean(y)),
        "top_decile_lift": float(np.mean(y[top]) / np.mean(y)),
    }


def recency_baseline(df: pd.DataFrame) -> np.ndarray:
    """Score = days since last order, squashed to (0, 1). No fitting at all."""
    r = df["recency"].to_numpy(dtype=float)
    return r / (r + df["mean_gap"].to_numpy(dtype=float).clip(1))


def out_of_time(con: duckdb.DuckDBPyConnection, train_cutoffs: list[dt.date],
                test_cutoff: dt.date) -> dict:
    last_train_label = max(train_cutoffs) + dt.timedelta(days=HORIZON)
    if last_train_label >= test_cutoff:
        raise ValueError("training labels overlap the test cutoff")
    train = pd.concat([snapshot(con, c) for c in train_cutoffs], ignore_index=True)
    test = snapshot(con, test_cutoff)
    out = {"n_train": len(train), "n_test": len(test), "models": {}}
    out["models"]["recency_rule"] = metrics(test["churned"].to_numpy(), recency_baseline(test))
    fitted = {}
    for kind in ["logreg", "gbm"]:
        m = make_model(kind).fit(train[NUMERIC + CATEGORICAL], train["churned"])
        p = m.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
        out["models"][kind] = metrics(test["churned"].to_numpy(), p)
        fitted[kind] = m
    out["_fitted"] = fitted
    out["_test"] = test
    return out


def importance(model: Pipeline, test: pd.DataFrame, n_repeats: int = 5) -> pd.DataFrame:
    cols = NUMERIC + CATEGORICAL
    r = permutation_importance(model, test[cols], test["churned"], scoring="roc_auc",
                               n_repeats=n_repeats, random_state=0, n_jobs=1)
    return (pd.DataFrame({"feature": cols, "auc_drop": r.importances_mean,
                          "std": r.importances_std})
              .sort_values("auc_drop", ascending=False).reset_index(drop=True))


def leakage_study(con: duckdb.DuckDBPyConnection, cutoff: dt.date,
                  data_end: dt.date) -> dict:
    """Same model, same label, three ways of building the evaluation.

    1. correct: features at T, out-of-time test (reported separately)
    2. random split: features at T, but train/test split at random inside
       one snapshot. No leakage, but optimistic about drift.
    3. leaky: features computed on the full history (they include the
       label window), random split. This is the version that shows up in
       a lot of notebooks.
    """
    res = {}
    honest = snapshot(con, cutoff)
    tr, te = train_test_split(honest, test_size=0.25, random_state=0, stratify=honest["churned"])
    m = make_model("gbm").fit(tr[NUMERIC + CATEGORICAL], tr["churned"])
    res["random_split_same_snapshot"] = metrics(te["churned"].to_numpy(),
                                                m.predict_proba(te[NUMERIC + CATEGORICAL])[:, 1])
    leaky = snapshot(con, cutoff, feature_cutoff=data_end)
    leaky = leaky[leaky.customer_id.isin(honest.customer_id)]
    tr, te = train_test_split(leaky, test_size=0.25, random_state=0, stratify=leaky["churned"])
    m = make_model("gbm").fit(tr[NUMERIC + CATEGORICAL], tr["churned"])
    res["leaky_features_random_split"] = metrics(te["churned"].to_numpy(),
                                                 m.predict_proba(te[NUMERIC + CATEGORICAL])[:, 1])
    return res


def delivery_effect(df: pd.DataFrame, late_days: int = 9) -> dict:
    """Odds ratio of churn for customers whose first delivery took >= `late_days`.

    Logistic regression with recency, frequency, tenure and channel as
    controls, so the estimate is not just "late customers are newer".
    """
    import statsmodels.formula.api as smf

    d = df.assign(late_first=(df["first_delivery_days"] >= late_days).astype(int),
                  log_recency=np.log1p(df["recency"]), log_freq=np.log1p(df["frequency"]),
                  log_tenure=np.log1p(df["tenure"]))
    fit = smf.logit("churned ~ late_first + log_recency + log_freq + log_tenure + C(channel)",
                    data=d).fit(disp=False)
    lo, hi = fit.conf_int().loc["late_first"]
    return {
        "share_late": float(d["late_first"].mean()),
        "churn_rate_late": float(d.loc[d.late_first == 1, "churned"].mean()),
        "churn_rate_on_time": float(d.loc[d.late_first == 0, "churned"].mean()),
        "odds_ratio": float(np.exp(fit.params["late_first"])),
        "odds_ratio_ci95": [float(np.exp(lo)), float(np.exp(hi))],
        "p_value": float(fit.pvalues["late_first"]),
    }


def score_customers(con: duckdb.DuckDBPyConnection, model: Pipeline,
                    as_of: dt.date) -> pd.DataFrame:
    """Risk scores for everyone active at `as_of` (labels may not exist yet)."""
    df = snapshot(con, as_of)
    df["churn_risk"] = model.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
    df["value_at_risk"] = df["churn_risk"] * df["revenue_90d"]
    return df.drop(columns=["churned", "cutoff"]).sort_values("value_at_risk", ascending=False)
