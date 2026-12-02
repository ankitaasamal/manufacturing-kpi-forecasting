"""Weekly demand forecasting: compare 4 models with a rolling-origin backtest (MAE / MAPE / RMSE).

Models
  1. Seasonal Naive   - same week last year (baseline every model must beat)
  2. Holt (ETS A,A,N) - exponential smoothing with trend; alpha/beta tuned on training data
  3. Fourier Regression - trend + yearly Fourier terms + holiday/shutdown flags (Prophet-style decomposition)
  4. Gradient Boosting - lag & calendar features, recursive multi-step (XGBoost-style, via scikit-learn)
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "plant_operations_clean.csv"
OUT = ROOT / "reports"
H = 8          # forecast horizon: 8 weeks (typical capacity-planning window)
SEASON = 52


def weekly_series(df: pd.DataFrame) -> pd.Series:
    s = df.groupby("date")["orders_units"].sum().resample("W-SUN").sum()
    return s.iloc[1:-1]  # drop partial first/last weeks


# ---------- feature helpers ----------
def calendar_features(idx: pd.DatetimeIndex, t0: pd.Timestamp) -> pd.DataFrame:
    t = ((idx - t0).days / 7).astype(float)
    doy = idx.dayofyear.values
    X = pd.DataFrame({"t": t}, index=idx)
    for k in (1, 2, 3):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    X["august"] = (idx.month == 8).astype(int)
    X["xmas"] = ((idx.month == 12) & (idx.day >= 22) | (idx.month == 1) & (idx.day <= 7)).astype(int)
    return X


# ---------- models ----------
def seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    return train.iloc[-SEASON:-SEASON + h].values if h < SEASON else train.iloc[-SEASON:].values[:h]


def holt(train: pd.Series, h: int) -> np.ndarray:
    y = train.values

    def run(a, b):
        level, trend = y[0], y[1] - y[0]
        sse = 0.0
        for v in y[1:]:
            f = level + trend
            sse += (v - f) ** 2
            new_level = a * v + (1 - a) * (level + trend)
            trend = b * (new_level - level) + (1 - b) * trend
            level = new_level
        return sse, level, trend

    best = min(product(np.linspace(0.05, 0.95, 19), np.linspace(0.01, 0.5, 10)), key=lambda p: run(*p)[0])
    _, level, trend = run(*best)
    return level + trend * np.arange(1, h + 1)


def fourier_regression(train: pd.Series, h: int) -> np.ndarray:
    t0 = train.index[0]
    fut = pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-SUN")
    m = Ridge(alpha=1.0).fit(calendar_features(train.index, t0), train.values)
    return m.predict(calendar_features(fut, t0))


def gradient_boosting(train: pd.Series, h: int) -> np.ndarray:
    lags = [1, 2, 4, 52]
    t0 = train.index[0]

    def feats(series: pd.Series, idx) -> pd.DataFrame:
        X = calendar_features(pd.DatetimeIndex(idx), t0).drop(columns="t")
        for L in lags:
            X[f"lag{L}"] = [series.get(d - pd.Timedelta(weeks=L), np.nan) for d in idx]
        return X

    # learn the de-trended ratio to last year's value -> lets trees extrapolate growth
    X = feats(train, train.index).dropna()
    yr = train.loc[X.index] / X["lag52"]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=5, random_state=0).fit(X, yr)
    hist = train.copy()
    preds = []
    for d in pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-SUN"):
        x = feats(hist, [d])
        p = float(model.predict(x)[0] * x["lag52"].iloc[0])
        preds.append(p)
        hist.loc[d] = p
    return np.array(preds)


MODELS = {"Seasonal Naive": seasonal_naive, "Holt (ETS)": holt,
          "Fourier Regression": fourier_regression, "Gradient Boosting": gradient_boosting}


def metrics(y, p) -> dict:
    e = y - p
    return {"MAE": np.mean(np.abs(e)), "MAPE": np.mean(np.abs(e) / y) * 100, "RMSE": np.sqrt(np.mean(e ** 2))}


def backtest(s: pd.Series, n_folds: int = 8):
    rows, preds = [], []
    origins = range(len(s) - H - (n_folds - 1) * 4 - 0, len(s) - H + 1, 4)  # step 4 weeks
    for fold, o in enumerate(origins):
        train, test = s.iloc[:o], s.iloc[o:o + H]
        for name, f in MODELS.items():
            p = f(train, H)
            rows.append({"fold": fold, "model": name, **metrics(test.values, p)})
            preds += [{"fold": fold, "model": name, "date": d.date().isoformat(), "actual": a, "forecast": round(float(v))}
                      for d, a, v in zip(test.index, test.values, p)]
    res = pd.DataFrame(rows)
    return res.groupby("model")[["MAE", "MAPE", "RMSE"]].mean().sort_values("MAPE"), pd.DataFrame(preds)


if __name__ == "__main__":
    df = pd.read_csv(CLEAN, parse_dates=["date"])
    s = weekly_series(df)
    s.to_csv(OUT / "weekly_demand.csv", header=["orders_units"])
    table, preds = backtest(s)
    table.round(2).to_csv(OUT / "model_comparison.csv")
    preds.to_csv(OUT / "backtest_predictions.csv", index=False)
    best = table.index[0]
    future = pd.Series(MODELS[best](s, H),
                       index=pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=H, freq="W-SUN"))
    future.round().to_csv(OUT / "forecast_next_8_weeks.csv", header=["forecast_units"])
    (OUT / "best_model.json").write_text(json.dumps({"best_model": best}))
    print(table.round(2).to_string())
    print("Best:", best)
