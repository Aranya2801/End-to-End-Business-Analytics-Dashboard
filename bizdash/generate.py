"""Synthetic e-commerce data with effects planted on purpose.

Real company data would be better, but it never comes with an answer key.
Here every pattern the analysis is supposed to find was put in by this
script, so each method can be checked against the truth:

* weekly and yearly seasonality plus known promo days (Black Friday etc.)
* unannounced anomalies (outages, a payment bug, traffic spikes) that are
  written only to ground_truth.json, never to the warehouse
* channel-dependent customer lifetimes and a "bad first delivery" effect
  that roughly halves how long a customer stays
* a different true acquisition cost for each marketing channel

Customers buy following a Poisson process that is thinned by a daily
calendar weight. For each customer the number of repeat orders is drawn
from the integrated weight over their active window, and the order dates
are drawn by inverting the cumulative weight, so the whole thing is
vectorised and runs in a few seconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bizdash.config import END_DATE, RAW_DIR, SEED, START_DATE

CHANNELS = {
    # name: (true CAC in $, daily spend at start, mean lifetime days, orders per 100 days)
    "organic": (0.0, 0.0, 420, 2.2),
    "paid_search": (42.0, 330.0, 360, 2.4),
    "social": (24.0, 260.0, 190, 2.0),
    "email": (14.0, 60.0, 520, 2.9),
    "affiliate": (33.0, 120.0, 300, 2.1),
}
ORGANIC_SIGNUPS_PER_DAY = 4.0

STATES = {
    "CA": ("West", 0.14), "WA": ("West", 0.04), "OR": ("West", 0.03), "CO": ("West", 0.03),
    "TX": ("Southwest", 0.11), "AZ": ("Southwest", 0.04),
    "FL": ("Southeast", 0.08), "GA": ("Southeast", 0.05), "NC": ("Southeast", 0.05),
    "NY": ("Northeast", 0.09), "PA": ("Northeast", 0.06), "MA": ("Northeast", 0.04),
    "NJ": ("Northeast", 0.04),
    "IL": ("Midwest", 0.06), "OH": ("Midwest", 0.05), "MI": ("Midwest", 0.04),
    "MN": ("Midwest", 0.03), "WI": ("Midwest", 0.02),
}

CATEGORIES = {
    # name: (median price, price spread, margin, return rate, popularity weight)
    "Electronics": (180.0, 0.7, 0.18, 0.09, 1.3),
    "Home & Kitchen": (55.0, 0.6, 0.35, 0.05, 1.2),
    "Fashion": (40.0, 0.5, 0.55, 0.16, 1.5),
    "Beauty": (22.0, 0.5, 0.60, 0.04, 1.0),
    "Sports": (60.0, 0.6, 0.38, 0.06, 0.7),
    "Books": (16.0, 0.4, 0.30, 0.02, 0.8),
    "Toys": (30.0, 0.5, 0.40, 0.05, 0.6),
    "Grocery": (12.0, 0.4, 0.22, 0.01, 0.9),
}

DOW_FACTOR = np.array([0.92, 0.95, 0.97, 1.00, 1.05, 1.15, 1.10])  # Mon..Sun

BAD_FIRST_DELIVERY_RATE = 0.12
BAD_FIRST_DELIVERY_LIFETIME_MULT = 0.45


def _thanksgiving(year: int) -> pd.Timestamp:
    nov1 = pd.Timestamp(year=year, month=11, day=1)
    first_thu = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + pd.Timedelta(weeks=3)


def calendar_events(years: list[int]) -> pd.DataFrame:
    """Promotions the business knows about in advance."""
    rows = []
    for y in years:
        bf = _thanksgiving(y) + pd.Timedelta(days=1)
        rows += [
            (bf, "black_friday", 2.6),
            (bf + pd.Timedelta(days=1), "black_friday_weekend", 1.8),
            (bf + pd.Timedelta(days=2), "black_friday_weekend", 1.6),
            (bf + pd.Timedelta(days=3), "cyber_monday", 2.1),
            (pd.Timestamp(y, 7, 11), "summer_sale", 1.7),
            (pd.Timestamp(y, 7, 12), "summer_sale", 1.6),
            (pd.Timestamp(y, 2, 12), "valentines", 1.3),
            (pd.Timestamp(y, 2, 13), "valentines", 1.35),
        ]
        for d in pd.date_range(f"{y}-12-08", f"{y}-12-19"):
            rows.append((d, "holiday_shopping", 1.35))
        rows.append((pd.Timestamp(y, 12, 25), "christmas_day", 0.55))
    ev = pd.DataFrame(rows, columns=["date", "event", "multiplier"])
    return ev.drop_duplicates("date", keep="first").sort_values("date").reset_index(drop=True)


def planted_anomalies(rng: np.random.Generator, days: pd.DatetimeIndex,
                      known: set[pd.Timestamp]) -> pd.DataFrame:
    """Unannounced incidents. These go to ground truth only."""
    kinds = [
        ("site_outage", 0.30, 1), ("site_outage", 0.40, 1), ("site_outage", 0.35, 1),
        ("payment_bug", 0.55, 3), ("payment_bug", 0.60, 2),
        ("traffic_spike", 1.9, 1), ("traffic_spike", 2.2, 1), ("traffic_spike", 1.8, 1),
        ("influencer_mention", 1.7, 2), ("tracking_tag_dup", 1.6, 1),
        ("site_outage", 0.45, 1), ("traffic_spike", 2.0, 1),
    ]
    blocked = set()
    for k in known:
        for off in range(-3, 4):
            blocked.add(k + pd.Timedelta(days=off))
    # keep the first two months clean so rolling methods have a warm-up period
    candidates = [d for d in days[60:-5] if d not in blocked]
    rows, used = [], set()
    for kind, mult, length in kinds:
        while True:
            start = candidates[rng.integers(len(candidates))]
            span = [start + pd.Timedelta(days=i) for i in range(length)]
            near = {s + pd.Timedelta(days=o) for s in span for o in range(-10, 11)}
            if not (near & used) and all(s not in blocked for s in span):
                break
        used.update(span)
        for d in span:
            rows.append((d, kind, mult))
    return pd.DataFrame(rows, columns=["date", "kind", "multiplier"]).sort_values("date").reset_index(drop=True)


def daily_weights(days: pd.DatetimeIndex, events: pd.DataFrame,
                  anomalies: pd.DataFrame) -> pd.DataFrame:
    doy = days.dayofyear.to_numpy()
    yearly = 1.0 + 0.12 * np.cos(2 * np.pi * (doy - 355) / 365.25)
    dow = DOW_FACTOR[days.dayofweek.to_numpy()]
    ev = events.set_index("date")["multiplier"].reindex(days).fillna(1.0).to_numpy()
    an = anomalies.set_index("date")["multiplier"].reindex(days).fillna(1.0).to_numpy()
    w = yearly * dow * ev * an
    return pd.DataFrame({"date": days, "weight": w, "anomaly_mult": an})


def make_products(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    cats = list(CATEGORIES)
    pop = np.array([CATEGORIES[c][4] for c in cats])
    cat_idx = rng.choice(len(cats), size=n, p=pop / pop.sum())
    rows = []
    for i, ci in enumerate(cat_idx):
        c = cats[ci]
        med, spread, margin, ret, _ = CATEGORIES[c]
        price = round(float(med * rng.lognormal(0, spread)), 2)
        m = float(np.clip(rng.normal(margin, 0.06), 0.05, 0.8))
        rows.append((i + 1, f"{c[:3].upper()}-{i + 1:04d}", c, max(price, 3.0),
                     round(max(price, 3.0) * (1 - m), 2), ret))
    df = pd.DataFrame(rows, columns=["product_id", "sku", "category", "list_price",
                                     "unit_cost", "base_return_rate"])
    # Zipf-ish popularity inside the catalogue
    df["popularity"] = 1.0 / np.arange(1, n + 1) ** 0.8
    df["popularity"] = rng.permutation(df["popularity"].to_numpy())
    return df


def make_marketing(rng: np.random.Generator, wdf: pd.DataFrame, scale: float) -> pd.DataFrame:
    days = wdf["date"]
    t = np.arange(len(days)) / 365.25
    season = wdf["weight"].to_numpy() / wdf["weight"].mean()
    rows = []
    for ch, (_, spend0, _, _) in CHANNELS.items():
        if ch == "organic":
            continue
        growth = 1 + 0.35 * t
        noise = rng.lognormal(0, 0.15, len(days))
        spend = spend0 * scale * growth * (0.6 + 0.4 * season) * noise
        cpc = rng.uniform(0.6, 1.4)
        clicks = rng.poisson(spend / cpc)
        impressions = (clicks / rng.uniform(0.012, 0.03, len(days))).astype(int)
        rows.append(pd.DataFrame({"date": days, "channel": ch, "spend": spend.round(2),
                                  "impressions": impressions, "clicks": clicks}))
    return pd.concat(rows, ignore_index=True)


def make_customers(rng: np.random.Generator, wdf: pd.DataFrame,
                   marketing: pd.DataFrame, scale: float) -> pd.DataFrame:
    days = wdf["date"].to_numpy()
    season = wdf["weight"].to_numpy() / wdf["weight"].mean()
    t = np.arange(len(days)) / 365.25
    parts = []
    for ch, (cac, _, _, _) in CHANNELS.items():
        if ch == "organic":
            lam = ORGANIC_SIGNUPS_PER_DAY * scale * (1 + 0.3 * t) * season
        else:
            spend = marketing.loc[marketing.channel == ch, "spend"].to_numpy()
            lam = spend / cac
        counts = rng.poisson(lam)
        d = np.repeat(days, counts)
        parts.append(pd.DataFrame({"signup_date": d, "channel": ch}))
    cust = pd.concat(parts, ignore_index=True).sort_values("signup_date", kind="stable")
    cust = cust.reset_index(drop=True)
    n = len(cust)
    cust.insert(0, "customer_id", np.arange(1, n + 1))

    st = list(STATES)
    p = np.array([STATES[s][1] for s in st])
    cust["state"] = rng.choice(st, size=n, p=p / p.sum())
    cust["region"] = cust["state"].map({s: STATES[s][0] for s in st})
    cust["age_band"] = rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], size=n,
                                  p=[0.17, 0.31, 0.24, 0.16, 0.12])

    life_mean = cust["channel"].map({c: v[2] for c, v in CHANNELS.items()}).to_numpy()
    rate = cust["channel"].map({c: v[3] / 100 for c, v in CHANNELS.items()}).to_numpy()
    bad_first = rng.random(n) < BAD_FIRST_DELIVERY_RATE
    life_mean = np.where(bad_first, life_mean * BAD_FIRST_DELIVERY_LIFETIME_MULT, life_mean)
    cust["_lifetime_days"] = rng.exponential(life_mean)
    cust["_orders_per_day"] = rate * rng.gamma(2.0, 0.5, n)  # mean = rate
    cust["_bad_first_delivery"] = bad_first
    return cust


def make_orders(rng: np.random.Generator, wdf: pd.DataFrame,
                cust: pd.DataFrame) -> pd.DataFrame:
    days = wdf["date"].to_numpy()
    W = np.concatenate([[0.0], np.cumsum(wdf["weight"].to_numpy())])
    day0 = days[0]
    a = ((cust["signup_date"].to_numpy() - day0) / np.timedelta64(1, "D")).astype(int)
    b = np.minimum(a + 1 + np.floor(cust["_lifetime_days"].to_numpy()).astype(int), len(days))
    a1 = np.minimum(a + 1, len(days))  # repeat orders start the day after the first one
    mass = W[b] - W[a1]
    n_rep = rng.poisson(cust["_orders_per_day"].to_numpy() * np.clip(mass, 0, None))

    cid_rep = np.repeat(cust["customer_id"].to_numpy(), n_rep)
    lo = np.repeat(W[a1], n_rep)
    hi = np.repeat(W[b], n_rep)
    u = lo + rng.random(len(lo)) * (hi - lo)
    day_idx = np.clip(np.searchsorted(W, u, side="right") - 1, 0, len(days) - 1)

    first = pd.DataFrame({"customer_id": cust["customer_id"].to_numpy(),
                          "order_date": cust["signup_date"].to_numpy(), "is_first": True})
    rep = pd.DataFrame({"customer_id": cid_rep, "order_date": days[day_idx], "is_first": False})
    orders = pd.concat([first, rep], ignore_index=True)
    orders = orders.sort_values(["order_date", "customer_id"], kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))

    bad = orders["customer_id"].map(cust.set_index("customer_id")["_bad_first_delivery"])
    deliv = np.clip(np.round(rng.normal(3.2, 1.1, len(orders))), 1, 8)
    late = orders["is_first"].to_numpy() & bad.to_numpy()
    deliv[late] = rng.integers(9, 16, late.sum())
    orders["delivery_days"] = deliv.astype(int)
    orders["channel"] = orders["customer_id"].map(cust.set_index("customer_id")["channel"])
    return orders


def make_items(rng: np.random.Generator, orders: pd.DataFrame, products: pd.DataFrame,
               events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_items = rng.choice([1, 2, 3, 4], size=len(orders), p=[0.48, 0.30, 0.15, 0.07])
    oid = np.repeat(orders["order_id"].to_numpy(), n_items)
    odate = np.repeat(orders["order_date"].to_numpy(), n_items)
    p = products["popularity"].to_numpy()
    pidx = rng.choice(len(products), size=len(oid), p=p / p.sum())
    prod = products.iloc[pidx].reset_index(drop=True)
    qty = rng.choice([1, 1, 1, 1, 2, 2, 3], size=len(oid))

    promo_days = set(pd.to_datetime(events.loc[events.multiplier > 1.0, "date"]).to_numpy())
    on_promo = np.isin(odate, list(promo_days))
    disc = np.where(rng.random(len(oid)) < 0.10, 0.10, 0.0)
    promo_disc = rng.choice([0.15, 0.2, 0.25, 0.3], size=len(oid))
    disc = np.where(on_promo & (rng.random(len(oid)) < 0.7), promo_disc, disc)
    price_noise = rng.normal(1.0, 0.02, len(oid))
    unit_price = np.round(prod["list_price"].to_numpy() * price_noise, 2)

    items = pd.DataFrame({
        "order_id": oid, "product_id": prod["product_id"].to_numpy(), "quantity": qty,
        "unit_price": unit_price, "discount_pct": disc,
        "unit_cost": prod["unit_cost"].to_numpy(),
    })
    late = np.repeat(orders["delivery_days"].to_numpy() >= 9, n_items)
    ret_p = prod["base_return_rate"].to_numpy() * np.where(late, 2.5, 1.0)
    items["returned"] = rng.random(len(items)) < ret_p
    items.insert(0, "line_id", np.arange(1, len(items) + 1))
    return items, products.drop(columns=["popularity", "base_return_rate"])


def generate(out_dir: Path = RAW_DIR, scale: float = 1.0, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    events = calendar_events(sorted(set(days.year)))
    anomalies = planted_anomalies(rng, days, set(events.date))
    wdf = daily_weights(days, events, anomalies)

    products = make_products(rng)
    marketing = make_marketing(rng, wdf, scale)
    cust = make_customers(rng, wdf, marketing, scale)
    orders = make_orders(rng, wdf, cust)
    items, products = make_items(rng, orders, products, events)

    truth_cols = ["customer_id", "_lifetime_days", "_orders_per_day", "_bad_first_delivery"]
    cust[truth_cols].rename(columns=lambda c: c.lstrip("_")).to_parquet(
        out_dir / "customer_truth.parquet", index=False)
    cust.drop(columns=truth_cols[1:]).to_parquet(out_dir / "customers.parquet", index=False)
    orders.drop(columns=["is_first"]).to_parquet(out_dir / "orders.parquet", index=False)
    items.to_parquet(out_dir / "order_items.parquet", index=False)
    products.to_parquet(out_dir / "products.parquet", index=False)
    marketing.to_parquet(out_dir / "marketing_spend.parquet", index=False)
    events.to_parquet(out_dir / "calendar_events.parquet", index=False)

    truth = {
        "seed": seed,
        "scale": scale,
        "anomalies": [{"date": d.strftime("%Y-%m-%d"), "kind": k, "multiplier": m}
                      for d, k, m in anomalies.itertuples(index=False)],
        "true_cac": {c: v[0] for c, v in CHANNELS.items() if c != "organic"},
        "mean_lifetime_days": {c: v[2] for c, v in CHANNELS.items()},
        "bad_first_delivery_rate": BAD_FIRST_DELIVERY_RATE,
        "bad_first_delivery_lifetime_mult": BAD_FIRST_DELIVERY_LIFETIME_MULT,
        "counts": {"customers": len(cust), "orders": len(orders), "order_items": len(items),
                   "products": len(products)},
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    args = ap.parse_args()
    t = generate(args.out, args.scale, args.seed)
    print(json.dumps(t["counts"]))


if __name__ == "__main__":
    main()
