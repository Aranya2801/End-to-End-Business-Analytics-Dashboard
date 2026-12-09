"""Descriptive queries used by the dashboard and the API.

Every function takes an open DuckDB connection plus optional filters and
returns a pandas DataFrame. Filters are passed as query parameters, never
pasted into the SQL string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt

import duckdb
import pandas as pd

GRAINS = {"day", "week", "month", "quarter", "year"}


@dataclass
class Filters:
    start: dt.date | None = None
    end: dt.date | None = None
    regions: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)

    def where(self, date_col: str = "order_date") -> tuple[str, list]:
        clauses, params = ["TRUE"], []
        if self.start:
            clauses.append(f"{date_col} >= ?")
            params.append(self.start)
        if self.end:
            clauses.append(f"{date_col} <= ?")
            params.append(self.end)
        for col, vals in [("region", self.regions), ("category", self.categories),
                          ("channel", self.channels)]:
            if vals:
                clauses.append(f"{col} IN ({', '.join('?' * len(vals))})")
                params.extend(vals)
        return " AND ".join(clauses), params


def _q(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    return con.execute(sql, params or []).df()


def date_bounds(con: duckdb.DuckDBPyConnection) -> tuple[dt.date, dt.date]:
    lo, hi = con.execute("SELECT min(order_date), max(order_date) FROM orders").fetchone()
    return lo, hi


def summary(con: duckdb.DuckDBPyConnection, f: Filters) -> dict:
    """Headline numbers for the filtered period and the period of equal length before it."""
    lo, hi = date_bounds(con)
    start, end = f.start or lo, f.end or hi
    span = (end - start).days + 1
    prev = Filters(start - dt.timedelta(days=span), start - dt.timedelta(days=1),
                   f.regions, f.categories, f.channels)

    def one(ff: Filters) -> dict:
        w, p = ff.where()
        row = _q(con, f"""
            SELECT sum(net_revenue)                          AS net_revenue,
                   sum(gross_profit)                         AS gross_profit,
                   count(DISTINCT order_id)                  AS orders,
                   count(DISTINCT customer_id)               AS customers,
                   avg(returned::INT)                        AS return_rate
            FROM order_lines WHERE {w}""", p).iloc[0].to_dict()
        # new customers ignore the category filter: a customer is new once, not per category
        wc, pc = Filters(ff.start, ff.end, ff.regions, [], ff.channels).where("first_order")
        new = _q(con, f"SELECT count(*) FROM customer_facts WHERE {wc}", pc).iloc[0, 0]
        row["new_customers"] = int(new)
        rev = row["net_revenue"] or 0.0
        row["aov"] = rev / row["orders"] if row["orders"] else 0.0
        row["gross_margin"] = (row["gross_profit"] or 0.0) / rev if rev else 0.0
        return row

    cur = one(Filters(start, end, f.regions, f.categories, f.channels))
    before = one(prev) if prev.start >= lo else None
    out = {}
    for k, v in cur.items():
        b = before.get(k) if before else None
        change = (v - b) / b if b not in (None, 0) and v is not None else None
        out[k] = {"value": v, "previous": b, "change": change}
    out["period"] = {"start": str(start), "end": str(end)}
    return out


def revenue_trend(con: duckdb.DuckDBPyConnection, f: Filters, grain: str = "month") -> pd.DataFrame:
    if grain not in GRAINS:
        raise ValueError(f"grain must be one of {sorted(GRAINS)}")
    w, p = f.where()
    return _q(con, f"""
        SELECT date_trunc('{grain}', order_date)::DATE AS period,
               sum(net_revenue)            AS net_revenue,
               sum(gross_profit)           AS gross_profit,
               count(DISTINCT order_id)    AS orders,
               count(DISTINCT customer_id) AS customers
        FROM order_lines WHERE {w}
        GROUP BY period ORDER BY period""", p)


def breakdown(con: duckdb.DuckDBPyConnection, f: Filters, by: str) -> pd.DataFrame:
    allowed = {"category", "region", "state", "channel", "age_band"}
    if by not in allowed:
        raise ValueError(f"by must be one of {sorted(allowed)}")
    w, p = f.where()
    return _q(con, f"""
        SELECT {by},
               sum(net_revenue)                       AS net_revenue,
               sum(gross_profit)                      AS gross_profit,
               sum(gross_profit) / sum(net_revenue)   AS margin,
               count(DISTINCT order_id)               AS orders,
               avg(returned::INT)                     AS return_rate
        FROM order_lines WHERE {w}
        GROUP BY {by} ORDER BY net_revenue DESC""", p)


def top_products(con: duckdb.DuckDBPyConnection, f: Filters, n: int = 15) -> pd.DataFrame:
    w, p = f.where()
    return _q(con, f"""
        SELECT l.product_id, any_value(pr.sku) AS sku, any_value(l.category) AS category,
               sum(l.quantity)    AS units,
               sum(l.net_revenue) AS net_revenue,
               sum(l.gross_profit) / nullif(sum(l.net_revenue), 0) AS margin,
               avg(l.returned::INT) AS return_rate
        FROM order_lines l JOIN products pr USING (product_id)
        WHERE {w}
        GROUP BY l.product_id ORDER BY net_revenue DESC LIMIT ?""", [*p, n])


def weekday_month_heatmap(con: duckdb.DuckDBPyConnection, f: Filters) -> pd.DataFrame:
    """Average daily net revenue by weekday x month, for the seasonality chart."""
    w, p = f.where()
    return _q(con, f"""
        WITH d AS (SELECT order_date, sum(net_revenue) AS rev
                   FROM order_lines WHERE {w} GROUP BY order_date)
        SELECT month(order_date) AS month, isodow(order_date) AS weekday, avg(rev) AS avg_revenue
        FROM d GROUP BY ALL ORDER BY month, weekday""", p)


def daily_series(con: duckdb.DuckDBPyConnection, metric: str = "net_revenue") -> pd.Series:
    if metric not in {"net_revenue", "revenue", "orders", "customers", "gross_profit"}:
        raise ValueError(metric)
    df = _q(con, f"SELECT date, {metric} AS y FROM daily_sales ORDER BY date")
    return df.set_index(pd.to_datetime(df["date"]))["y"].astype(float).asfreq("D").fillna(0.0)


def calendar_event_dates(con: duckdb.DuckDBPyConnection) -> pd.DatetimeIndex:
    df = _q(con, "SELECT date FROM calendar_events")
    return pd.DatetimeIndex(pd.to_datetime(df["date"]))
