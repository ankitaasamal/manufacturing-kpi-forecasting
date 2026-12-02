"""KPI layer: OEE (Availability x Performance x Quality), on-time fulfilment, downtime Pareto."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "plant_operations_clean.csv"
OUT = ROOT / "reports"


def monthly_kpis(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["planned_minutes"] > 0].copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    g = df.groupby(["line", "month"]).agg(
        planned=("planned_minutes", "sum"), downtime=("downtime_minutes", "sum"),
        produced=("units_produced", "sum"), scrapped=("units_scrapped", "sum"),
        orders=("orders_units", "sum"),
        ideal_capacity=("ideal_rate_per_min", "first"),
    ).reset_index()
    run = g["planned"] - g["downtime"]
    g["availability"] = run / g["planned"]
    g["performance"] = g["produced"] / (run * g["ideal_capacity"])
    g["quality"] = (g["produced"] - g["scrapped"]) / g["produced"]
    g["oee"] = g["availability"] * g["performance"] * g["quality"]
    g["fulfilment_rate"] = ((g["produced"] - g["scrapped"]) / g["orders"]).clip(upper=1)
    return g.drop(columns="ideal_capacity")


def summary(df: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    last = m[m["month"].dt.year == m["month"].dt.year.max()]
    s = last.groupby("line").agg(
        availability=("availability", "mean"), performance=("performance", "mean"),
        quality=("quality", "mean"), oee=("oee", "mean"),
        fulfilment_rate=("fulfilment_rate", "mean"),
        downtime_hours=("downtime", lambda x: x.sum() / 60),
    )
    # high-downtime days (latest year) = downtime > 3x the line's median on working days
    w = df[(df["planned_minutes"] > 0) & (df["date"].dt.year == df["date"].dt.year.max())]
    thr = w.groupby("line")["downtime_minutes"].transform("median") * 3
    s["high_downtime_days"] = w[w["downtime_minutes"] > thr].groupby("line").size()
    return s.round(3)


if __name__ == "__main__":
    df = pd.read_csv(CLEAN, parse_dates=["date"])
    m = monthly_kpis(df)
    m.to_csv(OUT / "monthly_kpis.csv", index=False)
    s = summary(df, m)
    s.to_csv(OUT / "kpi_summary_latest_year.csv")
    print(s.to_string())
