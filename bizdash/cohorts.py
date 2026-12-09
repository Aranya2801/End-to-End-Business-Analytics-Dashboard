"""Monthly acquisition cohorts."""

from __future__ import annotations

import duckdb
import pandas as pd


def retention_matrix(con: duckdb.DuckDBPyConnection, max_months: int = 24) -> pd.DataFrame:
    """Share of each first-order cohort that ordered again k months later.

    Rows are cohort months, columns are months since the first order.
    Column 0 is 1.0 by construction. Cells that are still in the future
    (cohort too young) are left as NaN instead of being shown as zero.
    """
    df = con.execute("""
        WITH firsts AS (
            SELECT customer_id, date_trunc('month', min(order_date)) AS cohort
            FROM orders GROUP BY customer_id),
        act AS (
            SELECT DISTINCT o.customer_id, f.cohort,
                   datediff('month', f.cohort, date_trunc('month', o.order_date)) AS k
            FROM orders o JOIN firsts f USING (customer_id)),
        size AS (SELECT cohort, count(*) AS n FROM firsts GROUP BY cohort)
        SELECT a.cohort::DATE AS cohort, a.k, count(*)::DOUBLE / any_value(s.n) AS retained, any_value(s.n) AS cohort_size
        FROM act a JOIN size s USING (cohort)
        WHERE a.k <= ?
        GROUP BY a.cohort, a.k
    """, [max_months]).df()
    last = con.execute("SELECT date_trunc('month', max(order_date))::DATE FROM orders").fetchone()[0]
    mat = df.pivot(index="cohort", columns="k", values="retained").sort_index()
    for cohort in mat.index:
        age = (last.year - cohort.year) * 12 + (last.month - cohort.month)
        mat.loc[cohort, mat.columns > age] = float("nan")
    sizes = df.groupby("cohort")["cohort_size"].first()
    mat.insert(0, "size", sizes)
    return mat


def cumulative_revenue_per_customer(con: duckdb.DuckDBPyConnection, by: str = "channel",
                                    months: int = 12) -> pd.DataFrame:
    """Average net revenue per acquired customer, k months after acquisition.

    Only cohorts that are at least `months` old are counted, so every
    curve is averaged over the same customers at every k.
    """
    if by not in {"channel", "region", "age_band"}:
        raise ValueError(by)
    return con.execute(f"""
        WITH c AS (
            SELECT customer_id, {by} AS grp, min(order_date) AS first_order
            FROM order_facts GROUP BY customer_id, {by}),
        eligible AS (
            SELECT * FROM c
            WHERE first_order <= (SELECT max(order_date) FROM orders) - INTERVAL ({months}) MONTH),
        rev AS (
            SELECT e.grp, e.customer_id,
                   datediff('month', e.first_order, f.order_date) AS k, f.net_revenue
            FROM eligible e JOIN order_facts f USING (customer_id)
            WHERE datediff('month', e.first_order, f.order_date) < ?),
        n AS (SELECT grp, count(*) AS customers FROM eligible GROUP BY grp),
        per_k AS (SELECT grp, k, sum(net_revenue) AS rev FROM rev GROUP BY grp, k)
        SELECT p.grp AS {by}, p.k AS month, n.customers,
               sum(p.rev) OVER (PARTITION BY p.grp ORDER BY p.k) / n.customers AS cum_revenue_per_customer
        FROM per_k p JOIN n USING (grp)
        ORDER BY {by}, month
    """, [months]).df()
