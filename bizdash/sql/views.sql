-- Analytical layer on top of the raw tables.
-- Revenue is always after line discounts. "net" also removes returned lines.

CREATE OR REPLACE VIEW order_lines AS
SELECT
    i.line_id,
    i.order_id,
    o.order_date,
    o.customer_id,
    o.channel,
    o.delivery_days,
    c.state,
    c.region,
    c.age_band,
    p.product_id,
    p.category,
    i.quantity,
    i.unit_price,
    i.discount_pct,
    i.returned,
    i.quantity * i.unit_price * (1 - i.discount_pct)                       AS revenue,
    i.quantity * i.unit_cost                                                AS cost,
    CASE WHEN i.returned THEN 0
         ELSE i.quantity * (i.unit_price * (1 - i.discount_pct) - i.unit_cost) END AS gross_profit,
    CASE WHEN i.returned THEN 0
         ELSE i.quantity * i.unit_price * (1 - i.discount_pct) END          AS net_revenue
FROM order_items i
JOIN orders    o USING (order_id)
JOIN products  p USING (product_id)
JOIN customers c USING (customer_id);

CREATE OR REPLACE VIEW order_facts AS
SELECT
    order_id,
    any_value(order_date)     AS order_date,
    any_value(customer_id)    AS customer_id,
    any_value(channel)        AS channel,
    any_value(region)         AS region,
    any_value(state)          AS state,
    any_value(delivery_days)  AS delivery_days,
    sum(quantity)             AS units,
    sum(revenue)              AS revenue,
    sum(net_revenue)          AS net_revenue,
    sum(gross_profit)         AS gross_profit,
    max(discount_pct) > 0     AS discounted,
    bool_or(returned)         AS has_return
FROM order_lines
GROUP BY order_id;

CREATE OR REPLACE VIEW daily_sales AS
WITH d AS (
    SELECT order_date AS date,
           count(*)                    AS orders,
           count(DISTINCT customer_id) AS customers,
           sum(revenue)                AS revenue,
           sum(net_revenue)            AS net_revenue,
           sum(gross_profit)           AS gross_profit
    FROM order_facts
    GROUP BY order_date
)
SELECT cal.date,
       coalesce(d.orders, 0)       AS orders,
       coalesce(d.customers, 0)    AS customers,
       coalesce(d.revenue, 0)      AS revenue,
       coalesce(d.net_revenue, 0)  AS net_revenue,
       coalesce(d.gross_profit, 0) AS gross_profit,
       ev.event                    AS calendar_event
FROM (SELECT unnest(range(min(order_date), max(order_date) + INTERVAL 1 DAY, INTERVAL 1 DAY))::DATE AS date
      FROM orders) cal
LEFT JOIN d USING (date)
LEFT JOIN calendar_events ev ON ev.date = cal.date
ORDER BY cal.date;

CREATE OR REPLACE VIEW customer_facts AS
SELECT
    c.customer_id,
    c.signup_date,
    c.channel,
    c.state,
    c.region,
    c.age_band,
    min(f.order_date)      AS first_order,
    max(f.order_date)      AS last_order,
    count(*)               AS orders,
    sum(f.net_revenue)     AS net_revenue,
    sum(f.gross_profit)    AS gross_profit
FROM customers c
JOIN order_facts f USING (customer_id)
GROUP BY ALL;
