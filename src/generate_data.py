"""Generate a realistic, *simulated* daily operations dataset for a 3-line manufacturing plant.

The data intentionally contains real-world problems (missing values, duplicates,
sensor glitches, negative counts) so the cleaning/validation step has something to do.
Replace this step with your own export (ERP / MES / SharePoint list) using the same columns.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "plant_operations_raw.csv"

LINES = {
    # line: (base demand units/day, ideal rate units/min, base availability)
    "Line A - Assembly": (950, 1.10, 0.90),
    "Line B - Machining": (620, 0.75, 0.86),
    "Line C - Packaging": (1400, 1.60, 0.92),
}
# German public holidays (Baden-Württemberg) – plant closed
HOLIDAYS = pd.to_datetime([
    f"{y}-{md}" for y in (2023, 2024, 2025)
    for md in ("01-01", "01-06", "05-01", "10-03", "11-01", "12-25", "12-26")
])


def simulate() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    rows = []
    for line, (base, ideal_rate, base_avail) in LINES.items():
        t = np.arange(len(dates))
        trend = 1 + 0.00025 * t                                   # ~ +27% over 3 years
        yearly = 1 + 0.12 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
        weekly = np.array([1.08, 1.05, 1.02, 1.0, 0.92, 0.35, 0.0])[dates.dayofweek]
        august = np.where(dates.month == 8, 0.75, 1.0)            # summer shutdown effect
        noise = RNG.normal(1, 0.07, len(dates))
        demand = np.asarray(base * trend * yearly * weekly * august * noise, dtype=float)
        demand[dates.isin(HOLIDAYS)] = 0
        demand = np.clip(demand, 0, None)

        planned_min = np.where(demand > 0, np.where(dates.dayofweek == 5, 480, 960), 0)
        downtime = np.where(planned_min > 0,
                            planned_min * (1 - base_avail) * RNG.gamma(2, 0.5, len(dates)), 0)
        # occasional major breakdowns
        breakdown = RNG.random(len(dates)) < 0.015
        downtime = np.where(breakdown & (planned_min > 0), downtime + RNG.uniform(120, 400, len(dates)), downtime)
        downtime = np.minimum(downtime, planned_min)
        run_min = planned_min - downtime
        perf = np.clip(RNG.normal(0.88, 0.04, len(dates)), 0.6, 0.99)
        produced = np.minimum(run_min * ideal_rate * perf, demand * 1.05)
        scrap_rate = np.clip(RNG.normal(0.025, 0.008, len(dates)) + 0.02 * breakdown, 0, 0.2)
        scrap = produced * scrap_rate

        for i, d in enumerate(dates):
            rows.append({
                "date": d.date().isoformat(), "line": line,
                "orders_units": round(demand[i]), "planned_minutes": int(planned_min[i]),
                "downtime_minutes": round(downtime[i], 1), "ideal_rate_per_min": ideal_rate,
                "units_produced": round(produced[i]), "units_scrapped": round(scrap[i]),
            })
    return pd.DataFrame(rows)


def inject_quality_issues(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    idx = RNG.choice(n, 60, replace=False)
    df.loc[idx, "units_produced"] = np.nan                         # missing sensor readings
    idx = RNG.choice(n, 25, replace=False)
    df.loc[idx, "downtime_minutes"] = -df.loc[idx, "downtime_minutes"]  # sign errors
    idx = RNG.choice(n, 8, replace=False)
    df.loc[idx, "orders_units"] = df.loc[idx, "orders_units"] * 10   # typo outliers (extra 0)
    dups = df.sample(30, random_state=1)                            # duplicated uploads
    return pd.concat([df, dups]).sample(frac=1, random_state=2).reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = inject_quality_issues(simulate())
    raw.to_csv(OUT, index=False)
    print(f"Wrote {len(raw):,} rows -> {OUT}")
