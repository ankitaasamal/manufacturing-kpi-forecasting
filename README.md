# Manufacturing KPI Analytics & Demand Forecasting

An end-to-end **operational analytics pipeline** for a 3-line manufacturing plant. It starts from messy raw production data and ends with a validated dataset, OEE KPI reporting, a backtested comparison of forecasting models and an interactive BI-style dashboard.

**[▶ Live dashboard](https://<your-github-username>.github.io/manufacturing-kpi-forecasting/)** (GitHub Pages, served from `/docs`)

> The data is **simulated** but realistic: trend, yearly and weekly seasonality, German public holidays, an August shutdown, machine breakdowns, and injected data-quality issues. To run the pipeline on real ERP/MES exports, swap `src/generate_data.py` for your own export with the same columns.

---

## Why this project
Industrial companies make capacity and staffing decisions from two questions:
1. **How well are our lines performing?** → OEE = Availability × Performance × Quality
2. **How much demand is coming?** → short-term (8-week) demand forecast

This repo answers both in one reproducible pipeline. It reflects the reporting and forecasting work I did professionally (Power BI KPI dashboards, Python data preparation, forecasting model evaluation).

## Pipeline

```
raw CSV ──► clean & validate ──► KPI layer (OEE) ──► forecast backtest ──► dashboard
 (3,318 rows,   (rule checks +       (monthly per line)   (4 models, 8 folds,    (HTML + PNG)
  dirty)         audit report)                              MAE/MAPE/RMSE)
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/generate_data.py` | Simulates 3 years of daily plant data, then injects missing values, duplicates, sign errors and typo outliers |
| 2 | `src/clean_validate.py` | Deduplication, robust outlier detection (median/MAD per line and weekday), imputation, business-rule checks → `reports/validation_report.json` |
| 3 | `src/kpis.py` | Monthly Availability, Performance, Quality, OEE, order fulfilment and downtime per line |
| 4 | `src/forecast.py` | Rolling-origin backtest of 4 forecasting models on weekly demand, 8-week horizon |
| 5 | `src/build_dashboard.py` | Static charts + interactive dashboard (`docs/index.html`) |

## Results

### Data validation
| Issue | Rows handled |
|---|---|
| Duplicate uploads removed | 30 |
| Negative downtime (sign errors) fixed | 19 |
| Order-entry typos (×10) detected & corrected | 7 |
| Missing production values imputed | 60 |
| Business-rule checks passed | 5 / 5 |

Corrected and imputed rows are flagged (`flag_order_corrected`, `flag_imputed`) so they can be audited instead of silently overwritten.

### Forecast model comparison (8-fold rolling-origin backtest, 8-week horizon)
| Model | MAE | MAPE | RMSE |
|---|---:|---:|---:|
| **Gradient Boosting** (lag + calendar features) | **633** | **3.31 %** | **828** |
| Fourier Regression (trend + seasonality, Prophet-style) | 885 | 4.94 % | 1,147 |
| Seasonal Naive (baseline) | 1,563 | 8.11 % | 1,652 |
| Holt exponential smoothing | 2,240 | 12.56 % | 2,822 |

![Model comparison](reports/figures/model_comparison.png)
![Forecast](reports/figures/forecast.png)

**Takeaways**
- Gradient boosting cuts forecast error by **~60% versus the seasonal-naive baseline**. It learns the ratio to last year's demand, which lets a tree model handle growth (plain trees can't extrapolate a trend).
- Holt smoothing does *worse* than the naive baseline: it has no seasonal component, so it can't anticipate the August shutdown or Christmas. Seasonality matters more than trend here.
- Every model is compared against a naive baseline on the same folds. A model that doesn't beat the baseline isn't worth deploying.

### Operational KPIs (latest year)
| Line | Availability | Performance | Quality | **OEE** | Order fulfilment |
|---|---:|---:|---:|---:|---:|
| A – Assembly | 89.3 % | 88.1 % | 97.5 % | **76.7 %** | 72.7 % |
| B – Machining | 86.1 % | 87.5 % | 97.5 % | **73.4 %** | 72.6 % |
| C – Packaging | 92.1 % | 87.7 % | 97.5 % | **78.7 %** | 73.4 % |

![OEE trend](reports/figures/oee_trend.png)

**Takeaways**
- All lines run 6–12 points below the 85% "world-class" OEE benchmark. **Line B's main loss is availability** (most downtime hours), so maintenance is the lever there rather than speed.
- Only ~73% of ordered units are delivered: **annual demand grew ~19% from 2023 to 2025 while capacity stayed flat**. Combined with the 8-week forecast, this gives a quantified case for capacity planning (extra shift or availability improvements).

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # ~5 seconds; regenerates data, reports and dashboard
```
Then open `docs/index.html` in a browser.

## Tech
Python · pandas · NumPy · scikit-learn · matplotlib · Chart.js

## Possible extensions
- Add SARIMA (statsmodels), Prophet and XGBoost to the same backtest harness. Each is a one-function addition to `MODELS` in `src/forecast.py`
- Forecast per line and reconcile to the plant total (hierarchical forecasting)
- Predict breakdown days from downtime patterns (predictive maintenance)
- Connect to a live source (SQL / SharePoint / REST API) and schedule refreshes

---
*Author: Ankita Samal — M.Sc. Computer Science (Autonomous Systems), University of Stuttgart*
