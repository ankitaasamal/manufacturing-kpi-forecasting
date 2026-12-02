"""Data cleaning & validation: rule-based checks with an auditable validation report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "plant_operations_raw.csv"
CLEAN = ROOT / "data" / "processed" / "plant_operations_clean.csv"
REPORT = ROOT / "reports" / "validation_report.json"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": int(len(df))}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1. Duplicates (same line + date uploaded twice)
    dup_mask = df.duplicated(subset=["date", "line"], keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    df = df[~dup_mask]

    # 2. Sign errors: negative downtime is physically impossible -> take absolute value
    neg = df["downtime_minutes"] < 0
    report["negative_downtime_fixed"] = int(neg.sum())
    df.loc[neg, "downtime_minutes"] = df.loc[neg, "downtime_minutes"].abs()

    # 3. Outliers in orders: robust z-score per line & weekday (median / MAD)
    df["weekday"] = df["date"].dt.dayofweek
    grp = df.groupby(["line", "weekday"])["orders_units"]
    med = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median()).replace(0, 1)
    z = 0.6745 * (df["orders_units"] - med) / mad
    z_fixed = 0.6745 * (df["orders_units"] / 10 - med) / mad
    # only flag when the value is extreme AND dividing by 10 makes it plausible (typo signature)
    out = (z > 6) & (z_fixed.abs() < 3)
    report["order_outliers_corrected"] = int(out.sum())
    # Typo pattern (extra trailing zero) -> divide by 10, flag for review
    df.loc[out, "orders_units"] = (df.loc[out, "orders_units"] / 10).round()
    df["flag_order_corrected"] = out

    # 4. Missing production: impute from run time x ideal rate x line median performance
    run_min = df["planned_minutes"] - df["downtime_minutes"]
    perf = df["units_produced"] / (run_min * df["ideal_rate_per_min"]).replace(0, np.nan)
    line_perf = perf.groupby(df["line"]).transform("median")
    miss = df["units_produced"].isna()
    report["missing_units_imputed"] = int(miss.sum())
    df.loc[miss, "units_produced"] = (run_min * df["ideal_rate_per_min"] * line_perf)[miss].round()
    df["flag_imputed"] = miss

    # 5. Hard business-rule checks (must all pass)
    checks = {
        "downtime_le_planned": bool((df["downtime_minutes"] <= df["planned_minutes"] + 1e-6).all()),
        "scrap_le_produced": bool((df["units_scrapped"] <= df["units_produced"]).all()),
        "no_negative_counts": bool((df[["orders_units", "units_produced", "units_scrapped"]] >= 0).all().all()),
        "one_row_per_line_day": bool(not df.duplicated(["date", "line"]).any()),
        "no_missing_values": bool(not df.isna().any().any()),
    }
    report["rule_checks"] = checks
    report["rows_out"] = int(len(df))
    return df.drop(columns="weekday").sort_values(["line", "date"]), report


if __name__ == "__main__":
    df, report = clean(pd.read_csv(RAW))
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert all(report["rule_checks"].values()), "Validation failed"
