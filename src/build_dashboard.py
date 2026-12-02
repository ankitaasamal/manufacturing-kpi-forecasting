"""Build static charts (for the README) and an interactive HTML dashboard (docs/index.html -> GitHub Pages)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
FIG = ROOT / "reports" / "figures"
DOCS = ROOT / "docs"
COLORS = ["#2563eb", "#f59e0b", "#10b981", "#ef4444"]

monthly = pd.read_csv(R / "monthly_kpis.csv", parse_dates=["month"])
summary = pd.read_csv(R / "kpi_summary_latest_year.csv")
models = pd.read_csv(R / "model_comparison.csv")
preds = pd.read_csv(R / "backtest_predictions.csv", parse_dates=["date"])
weekly = pd.read_csv(R / "weekly_demand.csv", parse_dates=[0], index_col=0)["orders_units"]
future = pd.read_csv(R / "forecast_next_8_weeks.csv", parse_dates=[0], index_col=0)["forecast_units"]
validation = json.loads((R / "validation_report.json").read_text())
best = json.loads((R / "best_model.json").read_text())["best_model"]


def static_charts():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for c, (line, g) in zip(COLORS, monthly.groupby("line")):
        ax.plot(g["month"], g["oee"] * 100, label=line, color=c, lw=2)
    ax.axhline(85, ls="--", color="grey", lw=1); ax.text(monthly["month"].min(), 85.4, "World-class OEE 85%", color="grey", fontsize=8)
    ax.set_ylabel("OEE %"); ax.set_title("Monthly OEE by production line"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "oee_trend.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    m = models.sort_values("MAPE", ascending=False)
    ax.barh(m["model"], m["MAPE"], color=[COLORS[0] if x == best else "#cbd5e1" for x in m["model"]])
    for y, v in enumerate(m["MAPE"]): ax.text(v + 0.2, y, f"{v:.1f}%", va="center")
    ax.set_xlabel("MAPE (lower is better)"); ax.set_title("Forecast model comparison - 8-fold rolling backtest")
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    hist = weekly[weekly.index >= weekly.index.max() - pd.Timedelta(weeks=60)]
    ax.plot(hist.index, hist, color="#334155", lw=1.8, label="Actual weekly orders")
    bp = preds[preds["model"] == best]
    for i, (_, g) in enumerate(bp.groupby("fold")):
        ax.plot(g["date"], g["forecast"], color=COLORS[0], lw=1.4, alpha=.8, label=f"{best} backtest" if i == 0 else None)
    ax.plot(future.index, future, color=COLORS[1], lw=2.2, ls="--", marker="o", ms=3, label="Next 8 weeks forecast")
    ax.set_title("Weekly demand: backtest and 8-week forecast"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "forecast.png", dpi=150); plt.close(fig)


def html_dashboard():
    DOCS.mkdir(exist_ok=True)
    data = {
        "months": sorted(monthly["month"].dt.strftime("%Y-%m").unique().tolist()),
        "oee": {l: (g.sort_values("month")["oee"] * 100).round(1).tolist() for l, g in monthly.groupby("line")},
        "downtime": {l: (g.sort_values("month")["downtime"] / 60).round(0).tolist() for l, g in monthly.groupby("line")},
        "summary": summary.to_dict(orient="records"),
        "models": models.to_dict(orient="records"),
        "best": best,
        "validation": validation,
        "weeks": [d.strftime("%Y-%m-%d") for d in weekly.index] + [d.strftime("%Y-%m-%d") for d in future.index],
        "actual": weekly.round().tolist() + [None] * len(future),
        "future": [None] * (len(weekly) - 1) + [float(weekly.iloc[-1])] + future.round().tolist(),
        "backtest": {m: {d.strftime("%Y-%m-%d"): v for d, v in zip(g["date"], g["forecast"])}
                     for m, g in preds.groupby("model")},
    }
    html = (Path(__file__).parent / "dashboard_template.html").read_text()
    (DOCS / "index.html").write_text(html.replace("__DATA__", json.dumps(data)))


if __name__ == "__main__":
    static_charts()
    html_dashboard()
    print("Charts ->", FIG, "| Dashboard ->", DOCS / "index.html")
