"""Channel economics: acquisition cost against the profit customers bring back."""

from __future__ import annotations

import duckdb
import pandas as pd


def monthly_cac(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("""
        WITH spend AS (
            SELECT date_trunc('month', date)::DATE AS month, channel,
                   sum(spend) AS spend, sum(clicks) AS clicks, sum(impressions) AS impressions
            FROM marketing_spend GROUP BY ALL),
        new AS (
            SELECT date_trunc('month', first_order)::DATE AS month, channel, count(*) AS new_customers
            FROM customer_facts GROUP BY ALL)
        SELECT s.month, s.channel, s.spend, s.clicks, s.impressions, n.new_customers,
               s.spend / n.new_customers          AS cac,
               s.clicks / s.impressions           AS ctr,
               n.new_customers / s.clicks         AS click_to_customer
        FROM spend s JOIN new n USING (month, channel)
        ORDER BY s.month, s.channel
    """).df()


def channel_economics(con: duckdb.DuckDBPyConnection, months: int = 12) -> pd.DataFrame:
    """12-month gross profit per customer vs CAC, per channel.

    Only customers acquired at least `months` before the data end are used
    for the value side, so every channel is measured over a full year.
    """
    value = con.execute(f"""
        WITH c AS (
            SELECT customer_id, channel, first_order FROM customer_facts
            WHERE first_order <= (SELECT max(order_date) FROM orders) - INTERVAL ({months}) MONTH)
        SELECT c.channel,
               count(DISTINCT c.customer_id)                         AS customers,
               sum(f.gross_profit) / count(DISTINCT c.customer_id)   AS gp_12m_per_customer,
               sum(f.net_revenue)  / count(DISTINCT c.customer_id)   AS rev_12m_per_customer,
               count(*)::DOUBLE    / count(DISTINCT c.customer_id)   AS orders_12m_per_customer
        FROM c JOIN order_facts f USING (customer_id)
        WHERE f.order_date < c.first_order + INTERVAL ({months}) MONTH
        GROUP BY c.channel
    """).df()
    cac = con.execute("""
        SELECT m.channel, sum(m.spend) / any_value(n.new_customers) AS cac
        FROM marketing_spend m
        JOIN (SELECT channel, count(*) AS new_customers FROM customer_facts GROUP BY channel) n
          USING (channel)
        GROUP BY m.channel
    """).df()
    out = value.merge(cac, on="channel", how="left")
    out["cac"] = out["cac"].fillna(0.0)
    out["gp_to_cac"] = out["gp_12m_per_customer"] / out["cac"].where(out["cac"] > 0)
    out["payback_ratio_note"] = out["gp_to_cac"].apply(
        lambda r: "no paid spend" if pd.isna(r) else ("pays back" if r >= 1 else "loses money"))
    return out.sort_values("gp_to_cac", ascending=False, na_position="last").reset_index(drop=True)
