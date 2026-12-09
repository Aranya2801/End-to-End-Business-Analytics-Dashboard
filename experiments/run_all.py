"""Run every experiment, save figures and a results file.

    python -m experiments.run_all              # main seed + 4 extra seeds
    python -m experiments.run_all --seeds 1    # main seed only (about a minute)

The main seed (42) writes into data/ and reports/ and is what the
dashboard reads. Extra seeds regenerate the whole dataset in a scratch
folder so the robustness table shows how much each number moves when
the simulated world changes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from bizdash import anomaly, churn, cohorts, forecast, kpis, marketing, rfm  # noqa: E402
from bizdash.config import DATA_DIR, REPORTS_DIR  # noqa: E402
from bizdash.generate import generate  # noqa: E402
from bizdash.warehouse import build, connect  # noqa: E402

TEST_CUTOFFS = [dt.date(2024, 6, 30), dt.date(2024, 9, 30)]
FORECAST_ORIGINS = list(pd.date_range("2023-12-31", periods=13, freq="28D"))
N_CALIBRATION_FOLDS = 6
RFM_AS_OF = dt.date(2024, 9, 30)
EXTRA_SEEDS = [7, 123, 2024, 31337]

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def quarter_ends_before(test: dt.date, n: int = 4) -> list[dt.date]:
    """The last n quarter-end cutoffs whose 90-day label window closes before `test`."""
    out = []
    d = pd.Timestamp(test)
    while len(out) < n:
        d = (d - pd.offsets.QuarterEnd(1))
        if (d + pd.Timedelta(days=churn.HORIZON)).date() < test:
            out.append(d.date())
    return sorted(out)


def run_churn(con, figdir: Path | None) -> dict:
    res = {}
    for test in TEST_CUTOFFS:
        r = churn.out_of_time(con, quarter_ends_before(test), test)
        key = str(test)
        res[key] = {"n_train": r["n_train"], "n_test": r["n_test"], **r["models"]}
        if test == TEST_CUTOFFS[0]:
            imp = churn.importance(r["_fitted"]["gbm"], r["_test"])
            res["importance"] = imp.head(8).to_dict(orient="records")
            res["delivery_effect"] = churn.delivery_effect(r["_test"])
            leak = churn.leakage_study(con, test, dt.date(2024, 12, 31))
            res["leakage"] = leak
            model = r["_fitted"]["gbm"]
            test_df = r["_test"]
    # final model for the dashboard: train on every cutoff with a complete label
    final_cutoffs = quarter_ends_before(dt.date(2025, 1, 1), 6)
    full = pd.concat([churn.snapshot(con, c) for c in final_cutoffs], ignore_index=True)
    final = churn.make_model("gbm").fit(full[churn.NUMERIC + churn.CATEGORICAL], full["churned"])
    res["_final_model"] = final

    if figdir:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        y = test_df["churned"].to_numpy()
        for name, p in [("GBM (out-of-time)", model.predict_proba(test_df[churn.NUMERIC + churn.CATEGORICAL])[:, 1]),
                        ("recency rule", churn.recency_baseline(test_df))]:
            fpr, tpr, _ = roc_curve(y, p)
            auc = res[str(TEST_CUTOFFS[0])]["gbm" if name.startswith("GBM") else "recency_rule"]["auc"]
            ax.plot(fpr, tpr, label=f"{name}  AUC {auc:.3f}")
        ax.plot([0, 1], [0, 1], ls=":", c="grey")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title(f"Churn, test cutoff {TEST_CUTOFFS[0]}")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / "churn_roc.png")
        plt.close(fig)

        names = ["out-of-time\n(correct)", "random split\nsame snapshot", "leaky features\nrandom split"]
        vals = [res[str(TEST_CUTOFFS[0])]["gbm"]["auc"],
                res["leakage"]["random_split_same_snapshot"]["auc"],
                res["leakage"]["leaky_features_random_split"]["auc"]]
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        bars = ax.bar(names, vals, color=["#3b6ea5", "#8aa9c9", "#c0504d"])
        ax.bar_label(bars, fmt="%.3f")
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("ROC AUC")
        ax.set_title("Same model, three evaluation setups")
        fig.tight_layout()
        fig.savefig(figdir / "churn_leakage.png")
        plt.close(fig)
    return res


def run_forecast(con, truth_days: pd.DatetimeIndex, figdir: Path | None) -> dict:
    y = kpis.daily_series(con, "net_revenue")
    ev = forecast.future_events(con, y.index[-1] + pd.Timedelta(days=60))
    bt = forecast.backtest(y, ev, FORECAST_ORIGINS)
    summ = forecast.summarize(bt)
    summ_clean = forecast.summarize(bt, exclude=truth_days)

    cal_origins = FORECAST_ORIGINS[:N_CALIBRATION_FOLDS]
    # raw quantile intervals from the GBM, as trained
    g = bt[(bt.model == "gbm_calendar") & ~bt.origin.isin(cal_origins)]
    raw_cov = float(((g.actual >= g.lo) & (g.actual <= g.hi)).mean())
    # conformal intervals around the best point model
    h = bt[bt.model == "holt_winters_events"]
    cal, hold = h[h.origin.isin(cal_origins)], h[~h.origin.isin(cal_origins)]
    q = forecast.conformal_log_margin(cal)
    adj_cov = float(((hold.actual >= hold.pred * np.exp(-q))
                     & (hold.actual <= hold.pred * np.exp(q))).mean())
    q_all = forecast.conformal_log_margin(h)

    if figdir:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        window = bt[(bt.date >= "2024-10-20") & (bt.date <= "2024-12-31")]
        a = window[window.model == "seasonal_naive"]
        ax.plot(a.date, a.actual, c="black", lw=1.2, label="actual")
        for m, c in [("seasonal_naive", "#bbbbbb"), ("holt_winters", "#e3a33b"),
                     ("holt_winters_events", "#3b6ea5")]:
            w = window[window.model == m]
            ax.plot(w.date, w.pred, c=c, lw=1.2, label=m)
        w = window[window.model == "holt_winters_events"]
        ax.fill_between(w.date, w.pred * np.exp(-q_all), w.pred * np.exp(q_all), color="#3b6ea5",
                        alpha=0.15, label="80% conformal interval")
        ax.set_ylabel("net revenue / day ($)")
        ax.set_title("Backtest (28 days ahead) through Black Friday and December 2024")
        ax.legend(fontsize=8, ncol=4, loc="upper left")
        fig.tight_layout()
        fig.savefig(figdir / "forecast_backtest.png")
        plt.close(fig)

    return {
        "all_days": summ.to_dict(orient="records"),
        "excluding_planted_anomalies": summ_clean.to_dict(orient="records"),
        "interval": {"gbm_quantile_coverage": raw_cov, "conformal_coverage": adj_cov,
                     "log_margin_calibration_folds": q, "log_margin_all_folds": q_all,
                     "calibration_folds": N_CALIBRATION_FOLDS,
                     "holdout_folds": len(FORECAST_ORIGINS) - N_CALIBRATION_FOLDS},
    }


def run_anomaly(con, truth: pd.DataFrame, figdir: Path | None) -> dict:
    ev = kpis.calendar_event_dates(con)
    series = {"orders": kpis.daily_series(con, "orders"),
              "net_revenue": kpis.daily_series(con, "net_revenue")}
    table = anomaly.run_all(series, truth, ev)
    if figdir:
        y = series["orders"]
        flags = anomaly.robust_weekday(y, skip=ev)
        naive = anomaly.stl_robust(y)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(y.index, y, c="#888888", lw=0.7)
        td = pd.DatetimeIndex(truth.date)
        ax.scatter(td, y.reindex(td), s=60, facecolors="none", edgecolors="#c0504d", lw=1.4,
                   label="planted incident", zorder=3)
        fl = y.index[flags.to_numpy()]
        ax.scatter(fl, y.reindex(fl), s=14, c="#3b6ea5", label="flagged: robust weekday + calendar",
                   zorder=4)
        fp = y.index[(naive & ~y.index.isin(td)).to_numpy()]
        ax.scatter(fp, y.reindex(fp), s=8, marker="x", c="#e3a33b", label="false alarm: plain STL",
                   zorder=2)
        ax.set_ylabel("orders / day")
        ax.set_title("Daily orders with planted incidents")
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(figdir / "anomalies.png")
        plt.close(fig)
    return {"table": table.to_dict(orient="records")}


def run_segments(con, figdir: Path | None) -> dict:
    r = rfm.rfm_table(con, RFM_AS_OF)
    ks = rfm.choose_k(r)
    best_k = int(ks.loc[ks.silhouette.idxmax(), "k"])
    k_used = 4  # see README: silhouette barely changes from 2 to 5, 4 is easier to act on
    r["cluster"] = rfm.kmeans_segments(r, k_used)
    fut_seg = rfm.future_value_by_segment(con, r, RFM_AS_OF)
    fut_cl = rfm.future_value_by_segment(con, r, RFM_AS_OF, col="cluster")
    if figdir:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        d = fut_seg.sort_values("future_revenue_per_customer")
        ax.barh(d.index, d.future_revenue_per_customer, color="#3b6ea5")
        ax.set_xlabel(f"net revenue per customer in the 90 days after {RFM_AS_OF}")
        ax.set_title("What each RFM segment did next")
        fig.tight_layout()
        fig.savefig(figdir / "rfm_future_value.png")
        plt.close(fig)
    return {
        "summary": rfm.segment_summary(r).reset_index().to_dict(orient="records"),
        "silhouette_by_k": ks.to_dict(orient="records"),
        "best_k_by_silhouette": best_k,
        "k_used": k_used,
        "ari_rules_vs_kmeans": rfm.agreement(r.segment, r.cluster),
        "future_by_segment": fut_seg.reset_index().to_dict(orient="records"),
        "future_by_cluster": fut_cl.reset_index().to_dict(orient="records"),
    }


def run_descriptive(con, truth: dict, figdir: Path | None) -> dict:
    econ = marketing.channel_economics(con)
    est = econ.set_index("channel")["cac"].to_dict()
    cac_check = {c: {"true": v, "estimated": est.get(c)} for c, v in truth["true_cac"].items()}
    ret = cohorts.retention_matrix(con, 12)
    if figdir:
        m = ret.drop(columns="size").iloc[:, 1:13]
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(m.to_numpy(dtype=float), aspect="auto", cmap="Blues", vmin=0, vmax=0.5)
        ax.set_yticks(range(len(m)), [d.strftime("%Y-%m") for d in m.index], fontsize=7)
        ax.set_xticks(range(m.shape[1]), m.columns)
        ax.set_xlabel("months since first order")
        ax.set_title("Share of each monthly cohort ordering again")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(figdir / "cohort_retention.png")
        plt.close(fig)
    m1 = ret[1].dropna()
    m6 = ret[6].dropna() if 6 in ret else pd.Series(dtype=float)
    return {
        "channel_economics": econ.drop(columns="payback_ratio_note").to_dict(orient="records"),
        "cac_recovery": cac_check,
        "retention_month1_mean": float(m1.mean()),
        "retention_month6_mean": float(m6.mean()) if len(m6) else None,
    }


def run_seed(seed: int, data_dir: Path, figdir: Path | None) -> dict:
    t0 = time.time()
    raw = data_dir / "raw"
    db = data_dir / "warehouse.duckdb"
    truth = generate(raw, seed=seed)
    build(raw, db)
    con = connect(db)
    tdf = pd.DataFrame(truth["anomalies"])
    tdf["date"] = pd.to_datetime(tdf["date"])
    out = {"seed": seed, "counts": truth["counts"]}
    out["descriptive"] = run_descriptive(con, truth, figdir)
    out["churn"] = run_churn(con, figdir)
    out["forecast"] = run_forecast(con, pd.DatetimeIndex(tdf.date), figdir)
    out["anomaly"] = run_anomaly(con, tdf, figdir)
    out["segments"] = run_segments(con, figdir)
    con.close()
    out["seconds"] = round(time.time() - t0, 1)
    return out


def headline(r: dict) -> dict:
    """The handful of numbers compared across seeds."""
    c = r["churn"][str(TEST_CUTOFFS[0])]
    fc = {d["model"]: d for d in r["forecast"]["all_days"]}
    an = {(d["metric"], d["detector"]): d for d in r["anomaly"]["table"]}
    return {
        "churn_auc_gbm": c["gbm"]["auc"],
        "churn_auc_logreg": c["logreg"]["auc"],
        "churn_auc_recency_rule": c["recency_rule"]["auc"],
        "churn_auc_leaky": r["churn"]["leakage"]["leaky_features_random_split"]["auc"],
        "late_delivery_odds_ratio": r["churn"]["delivery_effect"]["odds_ratio"],
        "wape_seasonal_naive": fc["seasonal_naive"]["wape"],
        "wape_holt_winters": fc["holt_winters"]["wape"],
        "wape_gbm_calendar": fc["gbm_calendar"]["wape"],
        "wape_hw_events": fc["holt_winters_events"]["wape"],
        "wape_event_days_hw": fc["holt_winters"]["wape_event_days"],
        "wape_event_days_hw_events": fc["holt_winters_events"]["wape_event_days"],
        "interval_cov_gbm_quantile": r["forecast"]["interval"]["gbm_quantile_coverage"],
        "interval_cov_conformal": r["forecast"]["interval"]["conformal_coverage"],
        "anomaly_f1_stl": an[("orders", "stl_robust")]["f1"],
        "anomaly_f1_robust_weekday": an[("orders", "robust_weekday")]["f1"],
        "anomaly_f1_robust_weekday_cal": an[("orders", "robust_weekday+calendar")]["f1"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1 + len(EXTRA_SEEDS),
                    help="how many seeds to run, main seed included")
    args = ap.parse_args()

    figdir = REPORTS_DIR / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    main_res = run_seed(42, DATA_DIR, figdir)
    joblib.dump(main_res["churn"].pop("_final_model"), DATA_DIR / "churn_model.joblib")
    print(f"seed 42 done in {main_res['seconds']}s")

    rows = [{"seed": 42, **headline(main_res)}]
    scratch = DATA_DIR / "seeds"
    for s in EXTRA_SEEDS[: max(0, args.seeds - 1)]:
        r = run_seed(s, scratch / str(s), None)
        r["churn"].pop("_final_model")
        rows.append({"seed": s, **headline(r)})
        print(f"seed {s} done in {r['seconds']}s")
    if scratch.exists():
        shutil.rmtree(scratch)

    robust = pd.DataFrame(rows)
    main_res["robustness"] = {
        "per_seed": robust.to_dict(orient="records"),
        "mean": robust.drop(columns="seed").mean().to_dict(),
        "std": robust.drop(columns="seed").std().to_dict() if len(robust) > 1 else None,
    }
    (REPORTS_DIR / "results.json").write_text(json.dumps(main_res, indent=2, default=str))
    print(robust.round(3).to_string(index=False))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
