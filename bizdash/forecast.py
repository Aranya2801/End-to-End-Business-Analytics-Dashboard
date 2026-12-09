"""Daily revenue forecasting and a rolling-origin backtest.

Five models plus one average, from dumb to less dumb:

* seasonal naive: next week looks like the last observed week
* weekday mean: average of the same weekday over the last 4 weeks
* Holt-Winters on log revenue (damped trend, weekly season)
* the same Holt-Winters fitted on a series with promo days smoothed
  out, with each promo's typical uplift multiplied back in afterwards
* gradient boosting on calendar features, with the target written as a
  ratio to the trailing 28-day level so the trees never have to
  extrapolate growth. It also knows the promo calendar, which the other
  three do not.

Every lag the GBM uses is at least `horizon` days old, so one model
forecasts the whole horizon directly without feeding predictions back in.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

HORIZON = 28


# ---------------------------------------------------------------- baselines

def seasonal_naive(y: pd.Series, horizon: int) -> np.ndarray:
    last_week = y.iloc[-7:].to_numpy()
    return np.resize(last_week, horizon)


def weekday_mean(y: pd.Series, horizon: int, weeks: int = 4) -> np.ndarray:
    hist = y.iloc[-7 * weeks:]
    means = hist.groupby(hist.index.dayofweek).mean()
    future = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return means.reindex(future.dayofweek).to_numpy()


def holt_winters(y: pd.Series, horizon: int) -> np.ndarray:
    ly = np.log1p(y.clip(lower=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(ly, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=7, initialization_method="estimated").fit()
    return np.expm1(fit.forecast(horizon).to_numpy())


def _event_baseline(y: pd.Series, d: pd.Timestamp, event_days: pd.DatetimeIndex) -> float:
    """Median of the same weekday in the weeks before d, skipping other event days."""
    vals = []
    for k in range(1, 9):
        p = d - pd.Timedelta(weeks=k)
        if p in y.index and p not in event_days:
            vals.append(y[p])
        if len(vals) == 3:
            break
    return float(np.median(vals)) if vals else np.nan


def event_uplift(y: pd.Series, events: pd.Series) -> dict[str, float]:
    """Multiplicative effect of each promo, from its past occurrences in y."""
    ev_days = pd.DatetimeIndex(events.index)
    ratios: dict[str, list[float]] = {}
    for d, name in events.items():
        if d not in y.index:
            continue
        b = _event_baseline(y, d, ev_days)
        if b and np.isfinite(b) and b > 0:
            ratios.setdefault(name, []).append(np.log(max(y[d], 1.0) / b))
    return {k: float(np.exp(np.median(v))) for k, v in ratios.items()}


def holt_winters_events(y: pd.Series, horizon: int, events: pd.Series) -> np.ndarray:
    """Holt-Winters on a series with promo days smoothed out, then promo effects put back.

    Without the smoothing a Black Friday spike drags the level and the
    weekly pattern for weeks afterwards.
    """
    ev_days = pd.DatetimeIndex(events.index)
    up = event_uplift(y, events)
    clean = y.copy()
    for d in ev_days[ev_days.isin(y.index)]:
        b = _event_baseline(y, d, ev_days)
        if np.isfinite(b):
            clean[d] = b
    base = holt_winters(clean, horizon)
    future = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    mult = np.array([up.get(events.get(d), 1.0) if d in events.index else 1.0 for d in future])
    return base * mult


# ---------------------------------------------------------------- GBM

def _features(idx: pd.DatetimeIndex, y: pd.Series, events: pd.Series, horizon: int) -> pd.DataFrame:
    """Calendar + lag features for the dates in idx.

    Promo days are rare (two or three Black Fridays in the training data),
    so the trees cannot learn them well on their own. `holt_winters_events`
    handles them explicitly instead.
    """
    level = y.rolling(28, min_periods=14).mean().shift(horizon)
    f = pd.DataFrame(index=idx)
    f["dow"] = idx.dayofweek
    f["month"] = idx.month
    f["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    f["dom"] = idx.day
    ev = events.reindex(idx).fillna("none")
    for name in sorted(set(events.unique())):
        f[f"ev_{name}"] = (ev == name).astype(int)
    lvl = level.reindex(idx)
    f["lag_364_ratio"] = (y.shift(364).reindex(idx) / y.rolling(28).mean().shift(364).reindex(idx))
    for L in (horizon, horizon + 7):
        f[f"lag_{L}_ratio"] = y.shift(L).reindex(idx) / lvl
    f["level"] = lvl
    return f


def gbm_fit_predict(y: pd.Series, horizon: int, events: pd.Series,
                    quantiles: tuple[float, ...] = (0.5,)) -> dict[float, np.ndarray]:
    future = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    y_ext = pd.concat([y, pd.Series(np.nan, index=future)])
    X_all = _features(y_ext.index, y_ext, events, horizon)
    target = y_ext / X_all["level"]
    train = X_all.index[(X_all.index <= y.index[-1]) & X_all["level"].notna()
                        & X_all["lag_364_ratio"].notna()]
    Xtr = X_all.loc[train].drop(columns="level")
    ytr = target.loc[train]
    Xte = X_all.loc[future].drop(columns="level")
    out = {}
    for q in quantiles:
        loss = {"loss": "quantile", "quantile": q} if q != 0.5 else {"loss": "absolute_error"}
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=10, random_state=0, **loss)
        m.fit(Xtr, ytr)
        out[q] = m.predict(Xte) * X_all.loc[future, "level"].to_numpy()
    return out


def gbm(y: pd.Series, horizon: int, events: pd.Series) -> np.ndarray:
    return gbm_fit_predict(y, horizon, events)[0.5]


# ---------------------------------------------------------------- evaluation

def errors(actual: np.ndarray, pred: np.ndarray) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return {
        "mae": float(np.mean(np.abs(a - p))),
        "wape": float(np.sum(np.abs(a - p)) / np.sum(np.abs(a))),
        "smape": float(np.mean(2 * np.abs(a - p) / (np.abs(a) + np.abs(p) + 1e-9))),
        "bias": float(np.sum(p - a) / np.sum(a)),
    }


def backtest(y: pd.Series, events: pd.Series, origins: list[pd.Timestamp],
             horizon: int = HORIZON, with_intervals: bool = True) -> pd.DataFrame:
    """Forecast `horizon` days after each origin with every model; return one row per day."""
    rows = []
    for origin in origins:
        hist = y.loc[:origin]
        fut = y.loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=horizon)]
        preds = {
            "seasonal_naive": seasonal_naive(hist, horizon),
            "weekday_mean": weekday_mean(hist, horizon),
            "holt_winters": holt_winters(hist, horizon),
            "holt_winters_events": holt_winters_events(hist, horizon, events),
        }
        if with_intervals:
            q = gbm_fit_predict(hist, horizon, events, (0.1, 0.5, 0.9))
            preds["gbm_calendar"] = q[0.5]
        else:
            preds["gbm_calendar"] = gbm(hist, horizon, events)
        preds["hw_events_gbm_average"] = (preds["holt_winters_events"] + preds["gbm_calendar"]) / 2
        for model, p in preds.items():
            df = pd.DataFrame({"date": fut.index, "origin": origin, "model": model,
                               "actual": fut.to_numpy(), "pred": p[: len(fut)]})
            if model == "gbm_calendar" and with_intervals:
                df["lo"], df["hi"] = q[0.1][: len(fut)], q[0.9][: len(fut)]
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["is_event"] = out["date"].isin(events.index)
    return out


def summarize(bt: pd.DataFrame, exclude: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    df = bt if exclude is None else bt[~bt["date"].isin(exclude)]
    rows = []
    for model, g in df.groupby("model"):
        r = {"model": model, **errors(g["actual"], g["pred"])}
        ev = g[g["is_event"]]
        r["wape_event_days"] = errors(ev["actual"], ev["pred"])["wape"] if len(ev) else np.nan
        if "lo" in g and g["lo"].notna().any():
            gg = g.dropna(subset=["lo"])
            r["coverage_80"] = float(((gg["actual"] >= gg["lo"]) & (gg["actual"] <= gg["hi"])).mean())
        rows.append(r)
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def conformal_log_margin(cal: pd.DataFrame, coverage: float = 0.8) -> float:
    """Split-conformal half-width, in log space, for a point forecast.

    `cal` holds backtest rows (actual, pred) from folds that come before
    the ones being evaluated. The interval for a new forecast p is
    p * exp(-q) .. p * exp(q). Log space because errors scale with the
    level, and a Black Friday miss should not widen every quiet Tuesday.
    """
    s = np.abs(np.log1p(cal["actual"].to_numpy()) - np.log1p(cal["pred"].to_numpy()))
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(s, level, method="higher"))


def forecast_future(y: pd.Series, events: pd.Series, horizon: int = HORIZON,
                    log_margin: float | None = None) -> pd.DataFrame:
    """Forecast with the best backtested model. Intervals need a calibrated margin."""
    p = holt_winters_events(y, horizon, events)
    idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    out = pd.DataFrame({"date": idx, "forecast": p})
    if log_margin is not None:
        out["lo80"] = p * np.exp(-log_margin)
        out["hi80"] = p * np.exp(log_margin)
    return out


def future_events(con, until: pd.Timestamp) -> pd.Series:
    """Known calendar events, including next year's, so forecasts past the data end still see them."""
    from bizdash.generate import calendar_events

    ev = con.execute("SELECT date, event FROM calendar_events").df()
    ev["date"] = pd.to_datetime(ev["date"])
    years = range(ev["date"].dt.year.max() + 1, until.year + 1)
    if len(years):
        extra = calendar_events(list(years))[["date", "event"]]
        ev = pd.concat([ev, extra], ignore_index=True)
    return ev.drop_duplicates("date").set_index("date")["event"]
