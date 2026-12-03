# Time Series Forecasting: PJM East Electricity Demand

**Live Interactive App:** https://pjm-energy-demand-forecast.streamlit.app/

Predicting next-day (24-hour-ahead) electricity load across the PJM East (`PJME`) transmission zone, testing whether the gains over simple baselines are statistically real, and measuring where and why forecasts fail.

## Dataset & Cleaning
- **Source:** [PJM Hourly Energy Consumption (Kaggle)](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) (`PJME_hourly.csv`).
- **Span:** `2002-01-01 01:00:00` to `2018-08-03 00:00:00` (`145,366` raw hourly records).
- **Preprocessing (`src/data.py`):** Sorted chronologically, merged `4` Daylight Saving Time (DST) fall-back duplicate hours by mean, reindexed to a continuous `1h` grid, and linearly interpolated `30` missing/spring-forward hours (`145,392` clean hourly records).
- **Load Range:** Min `14,544.0 MW` | Median `31,420.0 MW` | Mean `32,078.93 MW` | Max `62,009.0 MW`.

## Validation & Leakage Controls
- **Holdout Split:** Training set `136,632` hours (`2002-01-01` to `2017-08-03 00:00`) and a held-out test set of `8,760` hours (`2017-08-03 01:00` to `2018-08-03 00:00`, the final 365 days).
- **Cross-Validation:** 5-fold expanding-window `TimeSeriesSplit` across `136,296` training feature rows.
- **Causal Features (`src/features.py`):** Lags (`lag_24`, `lag_48`, `lag_168`, `lag_336`) and rolling statistics (`roll_mean_24`, `roll_std_24`, `roll_mean_168`, `roll_std_168`) are computed on `y.shift(24)`. Calendar and US federal holiday flags (`is_holiday`, `is_holiday_eve`, `is_holiday_after`) are known in advance, so they do not leak.
- **Runtime Guardrails (`src/guardrails.py`):** Pydantic v2 validation for forecast requests and load records, safe `data/` path containment, and Babel formatting (`en`, `id`).

## Model Benchmark (8,760-Hour Held-Out Test Set)
| Model | Horizon | MAE (MW) | 95% CI (MW) | RMSE (MW) | MAPE (%) | MASE | Bias (MW) |
|-------|---------|----------|-------------|-----------|----------|------|-----------|
| **LightGBM** | 24h ahead | **1,858.73** | 1,735.44 to 1,978.70 | **2,533.64** | **5.82%** | **0.6196** | +75.40 |
| Naive (`t-24h`) | 24h ahead | 2,306.80 | 2,165.49 to 2,453.80 | 3,146.15 | 7.32% | 0.7689 | -6.46 |
| ARIMA `(2, 1, 2)`, rolled daily | 24h ahead | 2,448.87 | 2,317.10 to 2,569.14 | 3,231.47 | 7.65% | 0.8163 | +24.21 |
| Prophet (no recent-load input) | 365-day span | 3,241.42 | 3,042.98 to 3,457.66 | 4,227.92 | 10.23% | 1.0805 | -484.05 |
| Seasonal Naive (`t-168h`) | 24h ahead | 3,581.81 | 3,312.47 to 3,849.10 | 4,852.33 | 11.22% | 1.1939 | -37.32 |

- **Reading the table:** MASE divides MAE by the in-sample weekly seasonal naive MAE (`3000.01 MW`); below `1` beats that baseline. Confidence intervals are 95% moving-block bootstrap intervals over whole days (`1000` resamples, seed `42`).
- **Is the gap real?** A Diebold-Mariano test on absolute error (HAC lag `23`, Harvey correction) puts LightGBM ahead of every competitor with `p < 1e-11`. The closest rival is Naive (`t-24h`) at `p = 1.2215e-12`, so the 19.4% MAE reduction over yesterday's load is not noise.
- **Fair comparison:** ARIMA is rolled forward one day at a time. Prophet forecasts the whole year from the end of training and never sees recent load, so it is a long-horizon reference and not a like-for-like rival.
- **Holiday flags:** Adding the three holiday features moved LightGBM test MAE from `1,881.49` to `1,858.73 MW` (`-22.76 MW`). Useful, but small.
- **LightGBM 5-Fold CV:** `MAE 1,648.10 MW` (std `62.16`), `RMSE 2,303.69 MW` (std `73.30`), `MAPE 4.98%` (std `0.29%`).
- **Top Feature Contributions (split count):** `roll_mean_168` (`13.24%`), `roll_std_168` (`10.58%`), `roll_mean_24` (`9.90%`), `dayofyear` (`9.75%`), `doy_sin` (`8.73%`).

## Prediction Intervals
An 80% interval from raw quantile regression covered only `57.40%` of test hours. After split-conformal calibration (CQR, calibrated on the final 365 days of training, `q = 796.45 MW`), coverage rose to `77.34%` with a mean width of `5,521.11 MW`. It is still under the 80% target because the test year differs from the calibration year. Coverage by hour ranges from `72.60%` (hours `15` and `17`) to `83.29%` (hour `5`), so the intervals are least reliable during the afternoon ramp.

## Error Analysis (LightGBM Test Errors)
- **Hour of Day:** Lowest error at `10:00` (`MAE 1,507.24 MW`, `MAPE 4.65%`); highest at `17:00` (`MAE 2,406.37 MW`, `MAPE 6.83%`) and `18:00` (`MAE 2,396.35 MW`, `MAPE 6.66%`).
- **Season:** January (`MAE 2,661.92 MW`, `MAPE 7.53%`), June (`MAE 2,540.59 MW`, `MAPE 7.88%`), and July (`MAE 2,508.04 MW`, `MAPE 6.92%`) are hardest. November (`MAE 1,138.29 MW`, `MAPE 4.03%`) and October (`MAE 1,173.39 MW`, `MAPE 4.23%`) are easiest.
- **Day Type:** Weekday `MAE 1,828.92 MW` (`MAPE 5.60%`, `n=6,264`) vs. weekend `MAE 1,933.54 MW` (`MAPE 6.39%`, `n=2,496`). Holiday hours: `MAE 1,955.42 MW` (`n=264`) vs. other hours `MAE 1,855.73 MW` (`n=8,496`).
- **Worst Days:** `2017-12-31` (`MAE 5,916.31 MW`, `MAPE 15.06%`, actual daily mean `39,016.00 MW` vs. predicted `33,099.69 MW`), `2018-01-06` (`MAE 5,774.14 MW`) and `2018-07-07` (`MAE 5,663.26 MW`, `MAPE 19.96%`). On `2018-05-28` (Memorial Day) the model still over-predicted by roughly `4,752 MW` of MAE (`MAPE 19.19%`) despite the holiday flag.
- **Residuals:** Bias is `+75.40 MW`. Residual autocorrelation is small (`0.05` at lag 24, `-0.0561` at lag 168) but detectable over `8,760` hours (Ljung-Box `p = 0.0` at lag 24).

## Notebooks (Executable Locally & in Google Colab)
- [01_eda.ipynb](notebooks/01_eda.ipynb) — DST cleaning audit, Augmented Dickey-Fuller stationarity check, hourly/monthly profiles, and STL decomposition ([Open in Colab](https://colab.research.google.com/github/GaneshArwan/time_series_energy_demand/blob/main/notebooks/01_eda.ipynb))
- [02_modeling.ipynb](notebooks/02_modeling.ipynb) — Causal features, 5-model benchmark with confidence intervals and significance tests, prediction intervals, and error breakdown ([Open in Colab](https://colab.research.google.com/github/GaneshArwan/time_series_energy_demand/blob/main/notebooks/02_modeling.ipynb))

## Interactive Demo & Project Layout
- **Streamlit Cloud:** https://pjm-energy-demand-forecast.streamlit.app/
- **Dashboard:** forecast explorer with 80% interval band and model overlays, model comparison with confidence intervals and significance, month-by-hour error heatmap, interval coverage by hour, and an English/Indonesian toggle.

```text
├── app.py                   # Streamlit dashboard
├── .streamlit/config.toml   # Light theme and privacy settings
├── artifacts/               # Precomputed metrics, STL, and test predictions (about 1 MB)
├── data/                    # Local CSV workspace (gitignored except .gitkeep)
├── notebooks/               # Executed EDA and modeling notebooks
├── src/
│   ├── data.py              # Safe CSV ingestion and DST hourly grid normalization
│   ├── features.py          # Causal lag, rolling, calendar, and holiday features
│   ├── guardrails.py        # Pydantic v2 schemas, path containment, Babel i18n
│   └── train.py             # Split, CV, 5 models, intervals, statistics, artifact export
└── tests/
    ├── test_guardrails.py   # Validation, path safety, and locale formatting tests
    └── test_pipeline.py     # DST cleaning, causality, metrics, DM test, intervals, pipeline
```

## Setup & Local Execution
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Retrain models and regenerate artifacts (requires data/PJME_hourly.csv, about 1 minute)
.\.venv\Scripts\python.exe -m src.train

# Launch the dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

## Methodology & Limitations
Electricity demand in `PJME` is driven strongly by temperature, and the Kaggle file has load timestamps without weather. Every model here therefore works from recent demand and calendar effects alone. When weather turns sharply within 24 hours, or on unusual days such as New Year's Eve (`2017-12-31`) and early June weekends, lag-based forecasts miss the swing. The evaluation covers one region and one held-out year, from a single training run, so the intervals above describe that year and not every future one. Adding historical and forecast temperature, a regional holiday calendar, and rolling retraining would address the largest errors directly.
