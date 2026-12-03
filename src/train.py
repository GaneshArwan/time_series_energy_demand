"""Leak-free chronological training, evaluation, and artifact export pipeline."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import holidays
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from prophet import Prophet
from scipy.stats import t as student_t
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

from src.data import load_pjm_series
from src.features import build_causal_features
from src.guardrails import ForecastRequest

_DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
_TEST_HOURS_DEFAULT = 365 * 24
_CAL_HOURS_DEFAULT = 365 * 24

# Suppress verbose stan/prophet info logs during training runs.
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def compute_in_sample_mase_denominator(
    train_y: pd.Series | np.ndarray,
    seasonal_period: int = 168,
) -> float:
    """Compute in-sample seasonal-naive MAE denominator for MASE."""
    values = np.asarray(train_y, dtype="float64")
    if values.size <= seasonal_period:
        raise ValueError("Training series is too short to compute seasonal MASE denominator.")
    denom = float(np.mean(np.abs(values[seasonal_period:] - values[:-seasonal_period])))
    if denom <= 0.0:
        raise ValueError("MASE denominator must be strictly positive.")
    return denom


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mase_denom: float | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), optional MASE, and bias."""
    actual = np.asarray(y_true, dtype="float64")
    pred = np.asarray(y_pred, dtype="float64")
    if actual.shape != pred.shape or actual.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(pred)):
        raise ValueError("y_true and y_pred must contain only finite values.")

    positive_mask = actual > 0.0
    if not np.any(positive_mask):
        raise ValueError("MAPE requires at least one strictly positive actual value.")

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(root_mean_squared_error(actual, pred))
    mape = float(
        np.mean(np.abs(actual[positive_mask] - pred[positive_mask]) / actual[positive_mask])
        * 100.0
    )
    bias = float(np.mean(pred - actual))
    result: dict[str, float] = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "bias": round(bias, 2),
    }
    if mase_denom is not None:
        if mase_denom <= 0.0:
            raise ValueError("mase_denom must be strictly positive.")
        result["mase"] = round(mae / mase_denom, 4)
    return result


def compute_block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_size: int = 24,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% moving-block bootstrap CI of MAE using whole-day blocks."""
    actual = np.asarray(y_true, dtype="float64")
    pred = np.asarray(y_pred, dtype="float64")
    abs_err = np.abs(actual - pred)
    n_blocks = len(abs_err) // block_size
    if n_blocks < 2:
        raise ValueError("Test series must contain at least 2 whole-day blocks for bootstrap.")

    trimmed = abs_err[: n_blocks * block_size].reshape(n_blocks, block_size)
    block_maes = trimmed.mean(axis=1)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    boot_maes = block_maes[sample_idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_maes, [0.025, 0.975])
    return {
        "mae_low": round(float(ci_low), 2),
        "mae_high": round(float(ci_high), 2),
    }


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    lag: int = 23,
) -> dict[str, float]:
    """Run two-sided Diebold-Mariano test (MAE loss, Bartlett HAC, Harvey correction).

    Negative ``dm_stat`` indicates ``pred_a`` achieves lower absolute error than ``pred_b``.
    """
    actual = np.asarray(y_true, dtype="float64")
    err_a = np.abs(actual - np.asarray(pred_a, dtype="float64"))
    err_b = np.abs(actual - np.asarray(pred_b, dtype="float64"))
    diff = err_a - err_b
    n_obs = diff.size
    if n_obs < 2:
        raise ValueError("Diebold-Mariano test requires at least 2 observations.")

    d_bar = float(np.mean(diff))
    centered = diff - d_bar
    gamma_0 = float(np.dot(centered, centered) / n_obs)
    long_run_var = gamma_0
    max_lag = min(lag, n_obs - 1)
    for k in range(1, max_lag + 1):
        weight = 1.0 - (k / (max_lag + 1))
        gamma_k = float(np.dot(centered[k:], centered[:-k]) / n_obs)
        long_run_var += 2.0 * weight * gamma_k

    var_d_bar = long_run_var / n_obs
    if var_d_bar <= 1e-18:
        if abs(d_bar) <= 1e-18:
            return {"dm_stat": 0.0, "p_value": 1.0}
        return {"dm_stat": float(np.sign(d_bar) * np.inf), "p_value": 0.0}

    dm_raw = d_bar / float(np.sqrt(var_d_bar))
    horizon = max_lag + 1
    harvey_num = n_obs + 1.0 - 2.0 * horizon + (horizon * (horizon - 1.0)) / n_obs
    harvey_factor = float(np.sqrt(harvey_num / n_obs)) if harvey_num > 0.0 else 1.0
    dm_stat = dm_raw * harvey_factor
    p_value = float(2.0 * student_t.sf(abs(dm_stat), df=n_obs - 1))
    return {
        "dm_stat": round(float(dm_stat), 4),
        "p_value": round(p_value, 6) if p_value >= 1e-6 else float(f"{p_value:.4e}"),
    }


def predict_naive_24(df: pd.DataFrame, test_hours: int) -> np.ndarray:
    """Predict test window using strictly causal 24-hour naive (t - 24h)."""
    if len(df) < test_hours + 24:
        raise ValueError("Series is too short for 24-hour naive baseline.")
    shifted = df["y"].shift(24).iloc[-test_hours:]
    return shifted.to_numpy(dtype="float64")


def predict_seasonal_naive(df: pd.DataFrame, test_hours: int) -> np.ndarray:
    """Predict test window using strictly causal weekly seasonal naive (t - 168h)."""
    if len(df) < test_hours + 168:
        raise ValueError("Series is too short for 168-hour seasonal naive baseline.")
    shifted = df["y"].shift(168).iloc[-test_hours:]
    return shifted.to_numpy(dtype="float64")


def predict_arima_hourly(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    order: tuple[int, int, int] = (2, 1, 2),
) -> np.ndarray:
    """Forecast next-day demand via rolling ARIMA(2,1,2) and train-only 168h profile.

    Fits ARIMA(2,1,2) on full daily training means, then steps through test days
    using ``append(new_obs, refit=False)`` and a 1-step-ahead forecast per day,
    multiplied by the train-only hour-of-week profile (168 slots).
    """
    train_indexed = train_df.set_index("ds")["y"]
    day_counts = train_indexed.groupby(train_indexed.index.floor("D")).size()
    full_days = day_counts[day_counts == 24].index
    daily_train_all = train_indexed.resample("1D").mean().dropna()
    daily_train = (
        daily_train_all.loc[daily_train_all.index.isin(full_days)]
        if len(full_days) >= 7
        else daily_train_all
    )
    daily_train = daily_train.asfreq("D")
    series_name = daily_train.name

    combined = pd.concat([train_df[["ds", "y"]], test_df[["ds", "y"]]], ignore_index=True)
    daily_actuals = combined.set_index("ds")["y"].resample("1D").mean().asfreq("D")

    cur_res = ARIMA(daily_train, order=order).fit()
    last_observed_day = daily_train.index.max()

    test_dates = sorted(pd.to_datetime(test_df["ds"]).dt.floor("D").unique())
    daily_fc_map: dict[pd.Timestamp, float] = {}
    for target_day in test_dates:
        # Advance filter only through target_day - 1 day (strictly causal).
        while last_observed_day < target_day - pd.Timedelta(days=1):
            next_day = last_observed_day + pd.Timedelta(days=1)
            obs = pd.Series(
                [float(daily_actuals.loc[next_day])],
                index=pd.DatetimeIndex([next_day], freq="D"),
                name=series_name,
            )
            cur_res = cur_res.append(obs, refit=False)
            last_observed_day = next_day
        daily_fc_map[target_day] = float(cur_res.forecast(steps=1).iloc[0])

    train_how_slot = train_indexed.index.day_of_week * 24 + train_indexed.index.hour
    test_ds = pd.to_datetime(test_df["ds"])
    test_dates_series = test_ds.dt.floor("D")
    test_how_slot = test_ds.dt.day_of_week * 24 + test_ds.dt.hour
    daily_mapped = test_dates_series.map(daily_fc_map).to_numpy(dtype="float64")

    train_mean = float(train_indexed.mean())
    if train_mean > 0.0:
        how_profile = train_indexed.groupby(train_how_slot).mean() / train_mean
        preds = daily_mapped * test_how_slot.map(how_profile).to_numpy(dtype="float64")
    else:
        how_offset = train_indexed.groupby(train_how_slot).mean() - train_mean
        preds = daily_mapped + test_how_slot.map(how_offset).to_numpy(dtype="float64")

    if np.isnan(preds).any():
        raise ValueError("ARIMA predictions contain NaN values due to date/slot alignment.")
    return preds


def predict_prophet_hourly(train_df: pd.DataFrame, test_ds: pd.Series) -> np.ndarray:
    """Fit Prophet multi-horizon benchmark (no recent-load input) on train and predict test."""
    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )
    model.fit(train_df[["ds", "y"]])
    forecast = model.predict(pd.DataFrame({"ds": pd.to_datetime(test_ds)}))
    return forecast["yhat"].to_numpy(dtype="float64")


def _build_lgbm_regressor(
    objective: str = "regression",
    alpha: float | None = None,
) -> LGBMRegressor:
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample_for_bin": 50000,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    return LGBMRegressor(**params)


def evaluate_and_fit_lightgbm(
    featured_df: pd.DataFrame,
    feature_cols: list[str],
    test_start: pd.Timestamp,
    n_splits: int = 5,
    cal_hours: int = _CAL_HOURS_DEFAULT,
    nominal: float = 0.8,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
]:
    """Run CV on train, fit full-train point model, and calibrate CQR intervals."""
    train_feat = featured_df.loc[featured_df["ds"] < test_start].reset_index(drop=True)
    test_feat = featured_df.loc[featured_df["ds"] >= test_start].reset_index(drop=True)
    if train_feat.empty or test_feat.empty:
        raise ValueError("Featured train or test split is empty.")
    if cal_hours < 1 or cal_hours >= len(train_feat):
        raise ValueError("cal_hours must be >= 1 and strictly less than train_feat rows.")

    x_train = train_feat[feature_cols]
    y_train = train_feat["y"].to_numpy(dtype="float64")
    x_test = test_feat[feature_cols]

    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, val_idx) in enumerate(splitter.split(x_train), start=1):
        cv_model = _build_lgbm_regressor()
        cv_model.fit(x_train.iloc[tr_idx], y_train[tr_idx])
        val_pred = cv_model.predict(x_train.iloc[val_idx])
        fold_metrics = compute_metrics(y_train[val_idx], val_pred)
        folds.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(tr_idx)),
                "val_rows": int(len(val_idx)),
                **fold_metrics,
            }
        )

    cv_summary = {
        "n_splits": n_splits,
        "train_feature_rows": int(len(train_feat)),
        "folds": folds,
        "mean": {
            metric: round(float(np.mean([f[metric] for f in folds])), 2)
            for metric in ("mae", "rmse", "mape")
        },
        "std": {
            metric: round(float(np.std([f[metric] for f in folds])), 2)
            for metric in ("mae", "rmse", "mape")
        },
    }

    final_model = _build_lgbm_regressor()
    final_model.fit(x_train, y_train)
    test_pred = np.asarray(final_model.predict(x_test), dtype="float64")

    # Split conformalized quantile regression (CQR) using training tail only.
    prop_train = train_feat.iloc[:-cal_hours]
    cal_df = train_feat.iloc[-cal_hours:]
    if not (cal_df["ds"].max() < test_start):
        raise ValueError("Calibration window must end strictly before test_start.")

    x_prop = prop_train[feature_cols]
    y_prop = prop_train["y"].to_numpy(dtype="float64")
    x_cal = cal_df[feature_cols]
    y_cal = cal_df["y"].to_numpy(dtype="float64")

    lo_model = _build_lgbm_regressor(objective="quantile", alpha=0.1)
    lo_model.fit(x_prop, y_prop)
    hi_model = _build_lgbm_regressor(objective="quantile", alpha=0.9)
    hi_model.fit(x_prop, y_prop)

    cal_raw_lo = np.asarray(lo_model.predict(x_cal), dtype="float64")
    cal_raw_hi = np.asarray(hi_model.predict(x_cal), dtype="float64")
    cal_lo = np.minimum(cal_raw_lo, cal_raw_hi)
    cal_hi = np.maximum(cal_raw_lo, cal_raw_hi)

    scores = np.maximum(cal_lo - y_cal, y_cal - cal_hi)
    n_cal = len(scores)
    q_level = min(1.0, math.ceil((n_cal + 1) * nominal) / n_cal)
    q_mw = float(np.quantile(scores, q_level, method="higher"))

    test_raw_lo = np.asarray(lo_model.predict(x_test), dtype="float64")
    test_raw_hi = np.asarray(hi_model.predict(x_test), dtype="float64")
    raw_lo = np.minimum(test_raw_lo, test_raw_hi)
    raw_hi = np.maximum(test_raw_lo, test_raw_hi)

    test_lo = np.minimum(raw_lo - q_mw, raw_hi + q_mw)
    test_hi = np.maximum(raw_lo - q_mw, raw_hi + q_mw)

    cqr_info: dict[str, Any] = {
        "raw_lo": raw_lo,
        "raw_hi": raw_hi,
        "q_mw": q_mw,
        "calibration_rows": n_cal,
        "cal_end": pd.Timestamp(cal_df["ds"].iloc[-1]),
    }

    raw_importances = np.asarray(final_model.feature_importances_, dtype="float64")
    total_imp = float(raw_importances.sum())
    importance_records = [
        {
            "feature": feat,
            "importance": int(imp),
            "importance_pct": round((float(imp) / total_imp * 100.0) if total_imp > 0.0 else 0.0, 2),
        }
        for feat, imp in zip(feature_cols, raw_importances, strict=True)
    ]
    importance_records.sort(key=lambda item: item["importance"], reverse=True)
    return test_pred, test_lo, test_hi, cqr_info, cv_summary, importance_records


def compute_interval_metrics(
    y_true: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    test_ds: pd.Series | np.ndarray,
    raw_lo: np.ndarray,
    raw_hi: np.ndarray,
    calibration_rows: int,
    q_mw: float,
    nominal: float = 0.8,
) -> dict[str, Any]:
    """Compute CQR and uncalibrated interval coverage, width, and hourly coverage."""
    actual = np.asarray(y_true, dtype="float64")
    lo = np.asarray(y_lo, dtype="float64")
    hi = np.asarray(y_hi, dtype="float64")
    r_lo = np.asarray(raw_lo, dtype="float64")
    r_hi = np.asarray(raw_hi, dtype="float64")

    covered = (actual >= lo) & (actual <= hi)
    raw_covered = (actual >= r_lo) & (actual <= r_hi)
    hours = pd.Series(pd.to_datetime(test_ds)).dt.hour.to_numpy()
    coverage_by_hour = [
        round(float(covered[hours == h].mean()), 4) if np.any(hours == h) else 0.0
        for h in range(24)
    ]
    return {
        "nominal": nominal,
        "method": "CQR split-conformal",
        "calibration_rows": int(calibration_rows),
        "q_mw": round(float(q_mw), 2),
        "coverage": round(float(np.mean(covered)), 4),
        "mean_width_mw": round(float(np.mean(hi - lo)), 2),
        "raw_coverage": round(float(np.mean(raw_covered)), 4),
        "coverage_by_hour": coverage_by_hour,
    }


def compute_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute residual ACF at lags 24/168 and Ljung-Box p-value at lag 24."""
    resid = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    n_obs = len(resid)
    if n_obs <= 24:
        raise ValueError("Need > 24 residuals for lag-24 diagnostics.")

    nlags = min(168, n_obs - 1)
    acf_vals = acf(resid, nlags=nlags, fft=True)
    acf_lag24 = round(float(acf_vals[24]), 4)
    acf_lag168 = round(float(acf_vals[168]), 4) if n_obs > 168 else None

    lb_df = acorr_ljungbox(resid, lags=[24], return_df=True)
    lb_p = float(lb_df["lb_pvalue"].iloc[0])
    return {
        "model": model_name,
        "acf_lag24": acf_lag24,
        "acf_lag168": acf_lag168,
        "ljung_box_p_lag24": round(lb_p, 6) if lb_p >= 1e-6 else float(f"{lb_p:.4e}"),
    }


def compute_stl_decomposition(clean_df: pd.DataFrame, period: int = 365) -> pd.DataFrame:
    """Compute robust STL decomposition on daily mean demand."""
    daily_series = clean_df.set_index("ds")["y"].resample("1D").mean().dropna()
    stl_result = STL(daily_series, period=period, robust=True).fit()
    decomp = pd.DataFrame(
        {
            "ds": daily_series.index.strftime("%Y-%m-%d"),
            "observed": np.round(stl_result.observed.to_numpy(dtype="float64"), 2),
            "trend": np.round(stl_result.trend.to_numpy(dtype="float64"), 2),
            "seasonal": np.round(stl_result.seasonal.to_numpy(dtype="float64"), 2),
            "residual": np.round(stl_result.resid.to_numpy(dtype="float64"), 2),
        }
    )
    return decomp


def compute_error_analysis(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute hourly, monthly, day-type, holiday, and worst-day error breakdown."""
    frame = pd.DataFrame(
        {
            "ds": pd.to_datetime(test_df["ds"]),
            "actual": test_df["y"].to_numpy(dtype="float64"),
            "pred": np.asarray(y_pred, dtype="float64"),
        }
    )
    frame["abs_err"] = np.abs(frame["actual"] - frame["pred"])
    frame["pct_err"] = np.where(
        frame["actual"] > 0.0,
        frame["abs_err"] / frame["actual"] * 100.0,
        np.nan,
    )
    frame["hour"] = frame["ds"].dt.hour
    frame["month"] = frame["ds"].dt.month
    frame["is_weekend"] = frame["ds"].dt.day_of_week >= 5
    frame["date"] = frame["ds"].dt.strftime("%Y-%m-%d")

    min_year = int(frame["ds"].dt.year.min())
    max_year = int(frame["ds"].dt.year.max())
    us_holidays = holidays.US(years=range(min_year, max_year + 1))
    holiday_dates = set(us_holidays.keys())
    frame["is_holiday"] = frame["ds"].dt.date.isin(holiday_dates)

    by_hour = [
        {
            "hour": int(hour),
            "mae": round(float(grp["abs_err"].mean()), 2),
            "mape": round(float(grp["pct_err"].mean()), 2),
        }
        for hour, grp in frame.groupby("hour", sort=True)
    ]

    by_month = [
        {
            "month": int(month),
            "mae": round(float(grp["abs_err"].mean()), 2),
            "mape": round(float(grp["pct_err"].mean()), 2),
        }
        for month, grp in frame.groupby("month", sort=True)
    ]

    day_type_summary: dict[str, dict[str, Any]] = {}
    for is_wknd, label in ((False, "weekday"), (True, "weekend")):
        subset = frame.loc[frame["is_weekend"] == is_wknd]
        day_type_summary[label] = {
            "mae": round(float(subset["abs_err"].mean()), 2),
            "mape": round(float(subset["pct_err"].mean()), 2),
            "count": int(len(subset)),
        }

    holiday_summary: dict[str, dict[str, Any]] = {}
    for is_hol, label in ((True, "holiday"), (False, "non_holiday")):
        subset = frame.loc[frame["is_holiday"] == is_hol]
        holiday_summary[label] = {
            "mae": round(float(subset["abs_err"].mean()), 2) if not subset.empty else 0.0,
            "mape": round(float(subset["pct_err"].mean()), 2) if not subset.empty else 0.0,
            "count": int(len(subset)),
        }

    daily_errors = (
        frame.groupby("date", as_index=False)
        .agg(
            mae=("abs_err", "mean"),
            mape=("pct_err", "mean"),
            actual_mean_mw=("actual", "mean"),
            pred_mean_mw=("pred", "mean"),
            holiday_flag=("is_holiday", "any"),
        )
        .sort_values("mae", ascending=False)
        .head(10)
    )
    top_10_days = [
        {
            "date": str(row.date),
            "mae": round(float(row.mae), 2),
            "mape": round(float(row.mape), 2),
            "actual_mean_mw": round(float(row.actual_mean_mw), 2),
            "pred_mean_mw": round(float(row.pred_mean_mw), 2),
            "holiday_flag": bool(row.holiday_flag),
        }
        for row in daily_errors.itertuples(index=False)
    ]

    return {
        "best_model": model_name,
        "by_hour": by_hour,
        "by_month": by_month,
        "by_day_type": day_type_summary,
        "by_holiday": holiday_summary,
        "top_10_highest_mae_days": top_10_days,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_pipeline(
    filename: str = "PJME_hourly.csv",
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    test_hours: int = _TEST_HOURS_DEFAULT,
    horizon_hours: int = 24,
    stl_period: int = 365,
    n_cv_splits: int = 5,
    n_bootstrap: int = 1000,
    cal_hours: int = _CAL_HOURS_DEFAULT,
) -> dict[str, Any]:
    """Execute end-to-end leak-free training and export compact artifacts."""
    clean_df, summary = load_pjm_series(filename=filename, data_dir=data_dir)
    request = ForecastRequest(region=summary["region"], horizon_hours=horizon_hours)

    if len(clean_df) <= test_hours + 336:
        raise ValueError("Series does not have enough observations for train/test split.")

    train_df = clean_df.iloc[:-test_hours].reset_index(drop=True)
    test_df = clean_df.iloc[-test_hours:].reset_index(drop=True)
    test_start = pd.Timestamp(test_df["ds"].iloc[0])

    featured_df, feature_cols = build_causal_features(clean_df, horizon_hours=request.horizon_hours)
    y_test = test_df["y"].to_numpy(dtype="float64")
    mase_denom = compute_in_sample_mase_denominator(train_df["y"], seasonal_period=168)

    naive24_pred = predict_naive_24(clean_df, test_hours=test_hours)
    naive168_pred = predict_seasonal_naive(clean_df, test_hours=test_hours)
    arima_pred = predict_arima_hourly(train_df, test_df)
    prophet_pred = predict_prophet_hourly(train_df, test_df["ds"])
    lgbm_pred, lgbm_lo, lgbm_hi, cqr_info, lgbm_cv, feature_importance = evaluate_and_fit_lightgbm(
        featured_df=featured_df,
        feature_cols=feature_cols,
        test_start=test_start,
        n_splits=n_cv_splits,
        cal_hours=cal_hours,
    )

    predictions: dict[str, np.ndarray] = {
        "Naive (t-24h)": naive24_pred,
        "Seasonal Naive (t-168h)": naive168_pred,
        "ARIMA": arima_pred,
        "Prophet (no recent-load input)": prophet_pred,
        "LightGBM": lgbm_pred,
    }
    model_metrics = {
        name: compute_metrics(y_test, pred, mase_denom=mase_denom)
        for name, pred in predictions.items()
    }
    best_model = min(model_metrics, key=lambda name: model_metrics[name]["mae"])

    bootstrap_ci = {
        name: compute_block_bootstrap_ci(y_test, pred, block_size=24, n_resamples=n_bootstrap, seed=42)
        for name, pred in predictions.items()
    }
    significance = {
        name: diebold_mariano_test(y_test, lgbm_pred, pred, lag=23)
        for name, pred in predictions.items()
        if name != "LightGBM"
    }
    intervals = compute_interval_metrics(
        y_true=y_test,
        y_lo=lgbm_lo,
        y_hi=lgbm_hi,
        test_ds=test_df["ds"],
        raw_lo=cqr_info["raw_lo"],
        raw_hi=cqr_info["raw_hi"],
        calibration_rows=cqr_info["calibration_rows"],
        q_mw=cqr_info["q_mw"],
        nominal=0.8,
    )
    residual_diagnostics = compute_residual_diagnostics(y_test, predictions[best_model], model_name=best_model)

    metrics_payload: dict[str, Any] = {
        "split": {
            "horizon_hours": request.horizon_hours,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_start": train_df["ds"].iloc[0].isoformat(),
            "train_end": train_df["ds"].iloc[-1].isoformat(),
            "test_start": test_df["ds"].iloc[0].isoformat(),
            "test_end": test_df["ds"].iloc[-1].isoformat(),
            "mase_denominator_mw": round(mase_denom, 2),
        },
        "horizon_notes": {
            "24h_ahead": [
                "Naive (t-24h)",
                "Seasonal Naive (t-168h)",
                "ARIMA",
                "LightGBM",
            ],
            "multi_horizon_no_recent_load": ["Prophet (no recent-load input)"],
        },
        "models": model_metrics,
        "best_model": best_model,
        "bootstrap_ci": bootstrap_ci,
        "significance": significance,
        "intervals": intervals,
        "residual_diagnostics": residual_diagnostics,
        "lightgbm_cv": lgbm_cv,
    }

    decomp_df = compute_stl_decomposition(clean_df, period=stl_period)
    error_analysis = compute_error_analysis(test_df, predictions[best_model], model_name=best_model)
    test_predictions_df = pd.DataFrame(
        {
            "ds": test_df["ds"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "actual_mw": np.round(y_test, 2),
            "naive24_mw": np.round(naive24_pred, 2),
            "naive_mw": np.round(naive168_pred, 2),
            "arima_mw": np.round(arima_pred, 2),
            "prophet_mw": np.round(prophet_pred, 2),
            "lgbm_mw": np.round(lgbm_pred, 2),
            "lgbm_lo_mw": np.round(lgbm_lo, 2),
            "lgbm_hi_mw": np.round(lgbm_hi, 2),
        }
    )

    artifacts_dir = (output_dir if output_dir is not None else _DEFAULT_ARTIFACTS_DIR).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    _write_json(artifacts_dir / "dataset_summary.json", summary)
    _write_json(artifacts_dir / "metrics.json", metrics_payload)
    decomp_df.to_csv(artifacts_dir / "decomposition_daily.csv", index=False)
    test_predictions_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)
    _write_json(artifacts_dir / "error_analysis.json", error_analysis)
    _write_json(
        artifacts_dir / "feature_importance.json",
        {"model": "LightGBM", "features": feature_importance},
    )
    return metrics_payload


def main() -> None:
    """CLI entrypoint for training and artifact generation."""
    metrics = run_pipeline()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
