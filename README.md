# End-to-end business analytics dashboard

[![tests](https://github.com/Aranya2801/End-to-End-Business-Analytics-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Aranya2801/End-to-End-Business-Analytics-Dashboard/actions/workflows/ci.yml)

An analytics stack for an online retailer: a DuckDB warehouse, the usual KPI dashboard, and four models on top of it (churn, revenue forecasting, anomaly detection, customer segmentation). Everything runs on a laptop in a couple of minutes.

The data is synthetic, and that is on purpose. With real company data you can build a churn model or an anomaly detector, but you can't tell whether it found what is actually there. So the generator plants specific effects (outages on known dates, a "late first delivery makes people leave" effect, a true acquisition cost per channel) and keeps the answers in a separate file that the warehouse never sees. Each method is then scored against that answer key, and every result is repeated over five random seeds.

![dashboard](reports/figures/dashboard.png)

## What's in it

```
bizdash/
  generate.py     synthetic customers, orders, products, marketing spend + ground truth
  warehouse.py    loads the parquet files into DuckDB
  sql/views.sql   order_lines, order_facts, daily_sales, customer_facts
  kpis.py         revenue, margin, AOV, breakdowns (parameterised SQL)
  cohorts.py      retention matrix, cumulative revenue per customer
  rfm.py          RFM scores, rule-based segments, K-Means
  churn.py        point-in-time features, out-of-time evaluation, leakage study
  forecast.py     5 forecasting models + rolling-origin backtest + conformal intervals
  anomaly.py      7 detectors scored against the planted incidents
  marketing.py    CAC by channel and 12-month gross profit per customer
app/dashboard.py  Streamlit dashboard (6 tabs)
api/main.py       FastAPI, read-only JSON endpoints
experiments/      runs everything, writes reports/results.json and the figures
tests/            33 tests, including one that checks the churn features can't see the future
```

## Running it

Python 3.10 or newer. These commands work the same in PowerShell and bash.

```
pip install -r requirements.txt

python -m bizdash setup           # ~3 s: generates data/raw/*.parquet and data/warehouse.duckdb
streamlit run app/dashboard.py    # http://localhost:8501

python -m bizdash experiments     # ~5 min: all experiments on 5 seeds -> reports/
python -m bizdash experiments --seeds 1   # ~1 min, main seed only

uvicorn api.main:app --reload     # http://127.0.0.1:8000/docs
pytest                            # needs requirements-dev.txt
```

Running the experiments also saves the trained churn model and the forecast interval width, which the dashboard picks up. Without them the dashboard still works; it trains a churn model on first load instead.

## The data

Three years (2022 to 2024) of a growing online store: 51,400 customers, 297,344 orders, 538,008 order lines, 400 products in 8 categories, and daily spend for 4 paid channels. `python -m bizdash generate --scale 0.5` makes a smaller version.

How it's generated:

- New customers arrive from each paid channel as Poisson(daily spend / true CAC). Organic signups grow on their own.
- After the first order each customer buys at their own Poisson rate until a hidden end date. Lifetimes depend on the channel (social customers leave fastest, email customers stay longest).
- 12% of customers get a late first delivery (9 to 15 days). Their expected lifetime is multiplied by 0.45. This is the effect the churn analysis should be able to find.
- The order rate on each day is multiplied by weekday and yearly seasonality and by known promos (Black Friday, Cyber Monday, a July sale, mid-December shopping, Christmas Day).
- 12 incidents are planted on random dates away from the promos: outages (orders down to 30-45%), a payment bug over several days, traffic spikes. They exist only in `ground_truth.json`.

The repeat orders are sampled by inverting the cumulative daily weight inside each customer's active window, so the generator is vectorised and has no per-day loop.

## Results

All numbers below come from `reports/results.json` (seed 42). The ± values are the standard deviation over seeds 42, 7, 123, 2024 and 31337, where each seed regenerates the whole dataset.

### Churn

Churn means no order in the 90 days after a cutoff date. Features are computed only from orders up to the cutoff. Training stacks four quarterly cutoffs, all of whose label windows close before the test cutoff (2024-06-30). Only customers who ordered in the previous year are scored; about 66% of them churn.

| model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| recency rule (no training) | 0.752 | 0.849 | 0.196 |
| logistic regression | 0.852 | 0.917 | 0.148 |
| gradient boosting | **0.864** | **0.929** | **0.142** |

Over five seeds the GBM gets 0.867 ± 0.004 and logistic regression 0.856 ± 0.004. With a later test cutoff (2024-09-30) the GBM reaches 0.878.

The interesting part is how easy it is to get a much better looking number by evaluating it wrong:

![leakage](reports/figures/churn_leakage.png)

| setup | ROC AUC |
|---|---|
| out-of-time, features at the cutoff (what's reported above) | 0.864 |
| random 75/25 split inside one snapshot | 0.861 |
| features computed on the full history, random split | 0.994 |

The last row is the version you get if the features are built from the whole table before splitting. "Days since last order" then already knows whether the customer came back, and the model looks close to perfect. `tests/test_models.py::test_churn_features_do_not_see_the_future` guards against this: it deletes every order after the cutoff and checks that no feature changes.

Did the model find the planted delivery effect? `first_delivery_days` is the 4th most important feature (permutation importance; recency is by far the first). A logistic regression that controls for recency, frequency, tenure and channel gives an odds ratio of **1.95** (95% CI 1.74 to 2.19) for churning after a late first delivery, and 2.10 ± 0.14 across seeds. The planted effect is on lifetime (×0.45) and not on the odds directly, so there's no exact number to match; what matters is that it shows up clearly after controlling for the obvious confounders.

### Revenue forecasting

28-day-ahead forecasts of daily net revenue from 13 origins spread over 2024 (364 forecast days per model).

| model | WAPE | WAPE on promo days | bias |
|---|---|---|---|
| seasonal naive (repeat last week) | 17.2% | 29.1% | -1.1% |
| same-weekday mean, last 4 weeks | 12.7% | 22.2% | -2.5% |
| gradient boosting, calendar features | 11.2% | 17.9% | +0.5% |
| Holt-Winters (log, damped trend, weekly season) | 11.0% | 20.5% | -2.0% |
| **Holt-Winters + promo calendar** | **9.7%** | **9.9%** | -1.8% |

Across seeds: 8.9% ± 0.8 for Holt-Winters + promo calendar against 10.1% ± 0.9 for plain Holt-Winters.

The winning model is plain Holt-Winters with one change. Before fitting, each known promo day is replaced by the median of the same weekday in the weeks before it, so that Black Friday doesn't drag the level up for the next month. The typical uplift of each promo (measured the same way on past years) is then multiplied back onto the forecast. On promo days this halves the error.

The gradient boosting model was a bit of a disappointment. It sees the same promo flags but has only two or three Black Fridays to learn from, and with a minimum leaf size of 10 it probably can't isolate them. It also uses last year's value on the same date as a feature. That helps on ordinary days (overall WAPE went from 12.6% to 11.2% when I added it) but puts the Black Friday bump on the wrong day, because Black Friday moves by up to a week between years.

![forecast](reports/figures/forecast_backtest.png)

Prediction intervals: the quantile-loss GBM's nominal 80% intervals covered only 65% of held-out days. I replaced them with split-conformal intervals in log space around the Holt-Winters forecast, calibrated on the first 6 origins and tested on the other 7. Coverage on the held-out folds is 83% (84% ± 3 across seeds).

### Anomaly detection

Day-level scores against the 16 planted anomalous days (12 incidents), on daily order counts:

| detector | precision | recall | F1 | false alarms |
|---|---|---|---|---|
| global z-score | 0.30 | 0.19 | 0.23 | 7 |
| rolling 28-day z-score | 0.39 | 0.75 | 0.51 | 19 |
| STL residual, robust z | 0.15 | 1.00 | 0.26 | 90 |
| STL residual + promo calendar | 0.21 | 1.00 | 0.34 | 61 |
| robust weekday ratio | 0.39 | 1.00 | 0.56 | 25 |
| **robust weekday ratio + promo calendar** | **1.00** | **0.94** | **0.97** | **0** |
| isolation forest + promo calendar | 0.89 | 0.50 | 0.64 | 1 |

The robust weekday detector compares each day with the median of the same weekday in the previous four weeks and scales the gap by a trailing median absolute deviation. It only uses data available on that day, so it could run as a daily job. 24 of its 25 false alarms without the calendar were promo days. Telling it about the promos (skip them, and keep them out of the baseline) made the biggest difference of anything I tried. Across seeds its F1 is 0.87 ± 0.08 with the calendar and 0.41 ± 0.11 without it.

On revenue instead of orders everything is worse (best F1 0.71), because a few large electronics orders add a lot of day-to-day noise. If I had to monitor one number, it would be order count.

### Segmentation

Rule-based RFM segments (quintile scores) against K-Means on log-scaled R, F, M, scored as of 2024-09-30 and checked against what customers did in the next 90 days:

![rfm](reports/figures/rfm_future_value.png)

Champions spent $467 per customer in the next quarter and 61% of them ordered again. The segments called "Loyal" (4.4% active next quarter) and "At risk" (0.1%) are almost all gone already. Quintile labels are relative: in a store where most customers leave within a year, the middle recency quintile is about 235 days since the last order, which is not "loyal" in any useful sense. The names are fine for a slide but the thresholds should be set on actual recency in days.

K-Means silhouette is flat between k=2 and k=5 (0.36 to 0.33), so there's no natural number of clusters in RFM space. With k=4 the clusters separate future spend about as well as the rules do, and agree with them only loosely (adjusted Rand index 0.23).

### Marketing

The measured CAC per channel (total spend / customers acquired) comes back within 1% of the planted value for every channel. Email has the cheapest customers who also spend the most; social is cheap but its customers bring in the least gross profit in their first year.

| channel | CAC | 12-month gross profit per customer | ratio |
|---|---|---|---|
| email | $13.96 | $504 | 36.1x |
| social | $24.03 | $246 | 10.2x |
| affiliate | $32.74 | $317 | 9.7x |
| paid search | $42.12 | $375 | 8.9x |

These ratios are high because the generator's acquisition costs are low compared with the margin on a typical basket. Treat them as a ranking, not as realistic magnitudes.

## Dashboard

Six tabs: overview (KPIs against the previous period, trend, category and state breakdowns, weekday × month heatmap, top products), customers (cohort retention, RFM, revenue per customer by channel), churn (risk distribution, revenue at risk, a call list), forecast (next 28 days with the conformal interval and the backtest table), anomalies (adjustable threshold, with or without the promo calendar), and marketing. The sidebar filters by date range, region, category and acquisition channel.

![cohorts](reports/figures/cohort_retention.png)

## Limitations

- The data is simulated. The methods carry over to real data, but the exact numbers don't. A real store will have messier effects than a clean multiplier, and its anomalies won't be spaced 10 days away from every promo.
- The generator and the models were written by the same person, so some choices on both sides line up (the weekday-ratio detector fits the multiplicative weekday effect very well). The answer key keeps the evaluation honest; it doesn't make the setup neutral.
- Churn is a fixed 90-day window. A survival model would use the timing information better.
- The API has no authentication. It only reads, but don't expose it to the internet as is.

## License

MIT
