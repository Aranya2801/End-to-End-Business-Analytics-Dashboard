"""Daily anomaly detection on business metrics, scored against planted incidents.

Detectors return a boolean Series (True = flagged) indexed by date.
Everything except `stl_robust` and `isolation_forest` is causal: the
decision for day t only uses data up to t, which is what a monitoring
job would actually have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import STL

WARMUP = 35


def _log(y: pd.Series) -> pd.Series:
    return np.log1p(y.clip(lower=0))


def global_z(y: pd.Series, thresh: float = 3.0) -> pd.Series:
    z = (y - y.mean()) / y.std()
    return z.abs() > thresh


def rolling_z(y: pd.Series, window: int = 28, thresh: float = 3.0) -> pd.Series:
    mu = y.shift(1).rolling(window).mean()
    sd = y.shift(1).rolling(window).std()
    z = (y - mu) / sd
    return (z.abs() > thresh).fillna(False)


def weekday_ratio(y: pd.Series, weeks: int = 4) -> pd.Series:
    """log(y_t) minus the median log of the same weekday in the previous `weeks` weeks."""
    ly = _log(y)
    lags = pd.concat([ly.shift(7 * k) for k in range(1, weeks + 1)], axis=1)
    return ly - lags.median(axis=1)


def robust_weekday(y: pd.Series, thresh: float = 3.5, weeks: int = 4,
                   scale_window: int = 56, skip: pd.DatetimeIndex | None = None) -> pd.Series:
    """Robust z of the weekday ratio, scaled by a trailing MAD.

    `skip` holds known calendar events. Those days are neither flagged nor
    used as baseline for later days, because a Black Friday spike is
    expected and should not count as an incident.
    """
    y = y.copy()
    if skip is not None:
        known = y.index.isin(skip)
        # replace known-event days with the weekday median so they do not
        # pollute the baseline used for the following weeks
        base = weekday_ratio(y, weeks)
        y[known] = np.expm1(_log(y)[known] - base[known].fillna(0))
    r = weekday_ratio(y, weeks)
    med = r.shift(1).rolling(scale_window, min_periods=21).median()
    mad = (r - med).abs().shift(1).rolling(scale_window, min_periods=21).median()
    z = 0.6745 * (r - med) / mad.replace(0, np.nan)
    flags = (z.abs() > thresh).fillna(False)
    if skip is not None:
        flags[y.index.isin(skip)] = False
    flags.iloc[:WARMUP] = False
    return flags


def stl_robust(y: pd.Series, thresh: float = 3.5, skip: pd.DatetimeIndex | None = None) -> pd.Series:
    res = STL(_log(y), period=7, robust=True).fit().resid
    med = res.median()
    mad = (res - med).abs().median()
    z = 0.6745 * (res - med) / mad
    flags = z.abs() > thresh
    if skip is not None:
        flags[y.index.isin(skip)] = False
    return flags


def isolation_forest(y: pd.Series, contamination: float = 0.015,
                     skip: pd.DatetimeIndex | None = None, seed: int = 0) -> pd.Series:
    r = weekday_ratio(y).fillna(0)
    X = np.column_stack([r, r.diff().fillna(0), y.index.dayofweek])
    pred = IsolationForest(n_estimators=300, contamination=contamination,
                           random_state=seed).fit_predict(X)
    flags = pd.Series(pred == -1, index=y.index)
    if skip is not None:
        flags[y.index.isin(skip)] = False
    flags.iloc[:WARMUP] = False
    return flags


def detectors(events: pd.DatetimeIndex) -> dict:
    return {
        "global_z": lambda y: global_z(y),
        "rolling_z": lambda y: rolling_z(y),
        "robust_weekday": lambda y: robust_weekday(y),
        "robust_weekday+calendar": lambda y: robust_weekday(y, skip=events),
        "stl_robust": lambda y: stl_robust(y),
        "stl_robust+calendar": lambda y: stl_robust(y, skip=events),
        "isolation_forest+calendar": lambda y: isolation_forest(y, skip=events),
    }


def evaluate(flags: pd.Series, truth: pd.DataFrame, events: pd.DatetimeIndex) -> dict:
    """Day-level precision/recall plus incident-level recall.

    truth has one row per anomalous day with columns date and kind. Days
    of the same incident are consecutive, so incidents are runs of dates.
    """
    t_days = pd.DatetimeIndex(truth["date"])
    eval_idx = flags.index[WARMUP:]
    f = flags.loc[eval_idx]
    actual = eval_idx.isin(t_days)
    tp = int((f & actual).sum())
    fp = int((f & ~actual).sum())
    fn = int((~f & actual).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    # group consecutive truth days into incidents
    td = t_days.sort_values()
    incident = (td.to_series().diff() != pd.Timedelta(days=1)).cumsum().to_numpy()
    hit = pd.Series(flags.reindex(td).fillna(False).to_numpy()).groupby(incident).any()
    return {
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "incident_recall": float(hit.mean()),
        "false_alarms": fp,
        "false_alarms_on_promo_days": int((f & f.index.isin(events) & ~actual).sum()),
    }


def run_all(series: dict[str, pd.Series], truth: pd.DataFrame,
            events: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for metric, y in series.items():
        for name, fn in detectors(events).items():
            rows.append({"metric": metric, "detector": name, **evaluate(fn(y), truth, events)})
    return pd.DataFrame(rows)
