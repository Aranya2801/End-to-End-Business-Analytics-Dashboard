"""Read-only JSON API over the warehouse.

    uvicorn api.main:app --reload

Interactive docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from collections.abc import Iterator
import datetime as dt
import json
from typing import Annotated, Literal

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Query
import numpy as np
import pandas as pd

from bizdash import anomaly, cohorts, forecast, kpis, rfm
from bizdash.config import DB_PATH, REPORTS_DIR
from bizdash.warehouse import connect

app = FastAPI(title="Business analytics API", version="1.0.0")


def get_con() -> Iterator[duckdb.DuckDBPyConnection]:
    try:
        c = connect(DB_PATH)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    try:
        yield c
    finally:
        c.close()


Con = Annotated[duckdb.DuckDBPyConnection, Depends(get_con)]


def filters(start: dt.date | None = None, end: dt.date | None = None,
            region: Annotated[list[str] | None, Query()] = None,
            category: Annotated[list[str] | None, Query()] = None,
            channel: Annotated[list[str] | None, Query()] = None) -> kpis.Filters:
    return kpis.Filters(start, end, region or [], category or [], channel or [])


Flt = Annotated[kpis.Filters, Depends(filters)]


def records(df: pd.DataFrame) -> list[dict]:
    # round trip through JSON so numpy and date types serialise cleanly
    return json.loads(df.to_json(orient="records", date_format="iso"))


@app.get("/health")
def health(con: Con) -> dict:
    lo, hi = kpis.date_bounds(con)
    return {"status": "ok", "data_from": str(lo), "data_to": str(hi)}


@app.get("/kpis/summary")
def summary(con: Con, f: Flt) -> dict:
    return json.loads(json.dumps(kpis.summary(con, f), default=float))


@app.get("/revenue/trend")
def trend(con: Con, f: Flt,
          grain: Literal["day", "week", "month", "quarter", "year"] = "month") -> list[dict]:
    return records(kpis.revenue_trend(con, f, grain))


@app.get("/breakdown/{by}")
def breakdown(by: Literal["category", "region", "state", "channel", "age_band"],
              con: Con, f: Flt) -> list[dict]:
    return records(kpis.breakdown(con, f, by))


@app.get("/products/top")
def top_products(con: Con, f: Flt, n: int = Query(10, ge=1, le=100)) -> list[dict]:
    return records(kpis.top_products(con, f, n))


@app.get("/cohorts/retention")
def retention(con: Con, max_months: int = Query(12, ge=1, le=36)) -> list[dict]:
    m = cohorts.retention_matrix(con, max_months).reset_index()
    m.columns = [str(c) for c in m.columns]
    return records(m.replace({np.nan: None}))


@app.get("/segments")
def segments(con: Con, as_of: dt.date | None = None) -> list[dict]:
    return records(rfm.segment_summary(rfm.rfm_table(con, as_of)).reset_index())


@app.get("/forecast")
def revenue_forecast(con: Con, horizon: int = Query(28, ge=1, le=28)) -> list[dict]:
    y = kpis.daily_series(con, "net_revenue")
    ev = forecast.future_events(con, y.index[-1] + pd.Timedelta(days=horizon + 1))
    res = REPORTS_DIR / "results.json"
    q = json.loads(res.read_text())["forecast"]["interval"]["log_margin_all_folds"] if res.exists() else None
    return records(forecast.forecast_future(y, ev, horizon, q))


@app.get("/anomalies")
def anomalies(con: Con,
              metric: Literal["orders", "net_revenue", "customers", "gross_profit"] = "orders",
              threshold: float = Query(3.5, gt=0), ignore_promos: bool = True) -> list[dict]:
    y = kpis.daily_series(con, metric)
    skip = kpis.calendar_event_dates(con) if ignore_promos else None
    flags = anomaly.robust_weekday(y, thresh=threshold, skip=skip)
    ratio = np.expm1(anomaly.weekday_ratio(y))
    out = pd.DataFrame({"date": y.index[flags.to_numpy()], "value": y[flags].to_numpy(),
                        "vs_usual_weekday": ratio[flags].to_numpy()})
    return records(out)
