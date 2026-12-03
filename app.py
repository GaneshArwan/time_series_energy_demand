"""Interactive Streamlit dashboard for PJM East next-day electricity demand forecasts."""

from __future__ import annotations

import calendar
import json
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.guardrails import ForecastRequest, format_energy_mw, get_message

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
REPO_URL = "https://github.com/GaneshArwan/time_series_energy_demand"
COLAB_URL = "https://colab.research.google.com/github/GaneshArwan/time_series_energy_demand/blob/main/notebooks/"

INK, TEAL, AMBER = "#1F2933", "#0F766E", "#B45309"

# Model name -> (prediction column, line color, stroke dash).
SERIES: dict[str, tuple[str, str, list[int]]] = {
    "Actual": ("actual_mw", INK, [1, 0]),
    "LightGBM": ("lgbm_mw", TEAL, [1, 0]),
    "Seasonal Naive (t-168h)": ("naive_mw", "#6B7280", [5, 3]),
    "Naive (t-24h)": ("naive24_mw", "#9AA3AF", [2, 2]),
    "ARIMA": ("arima_mw", "#4B5563", [8, 3]),
    "Prophet (no recent-load input)": ("prophet_mw", "#7C8794", [3, 3, 1, 3]),
}
RANGES: dict[str, int] = {"7d": 7, "30d": 30, "90d": 90, "365d": 365}

COPY: dict[str, dict[str, str]] = {
    "en": {
        "title": "PJM East Electricity Demand Forecast",
        "subtitle": "Next-day hourly load forecasts, validated on one held-out year with no look-ahead.",
        "language": "Language",
        "facts": "Fixed setup",
        "links": "Project links",
        "tab_forecast": "Forecast",
        "tab_models": "Model comparison",
        "tab_errors": "Where errors happen",
        "tab_method": "Method and limits",
        "kpi_mae": "Test MAE",
        "kpi_mape": "Test MAPE",
        "kpi_cov": "80% interval coverage",
        "kpi_window": "Held-out window",
        "vs_naive": "vs seasonal naive",
        "range": "Window",
        "models": "Compare against",
        "band": "Show 80% interval",
        "window_mae": "Window MAE",
        "window_rmse": "Window RMSE",
        "window_mape": "Window MAPE",
        "daily_note": "Showing daily means for readability. Metrics use hourly values.",
        "download": "Download window as CSV",
        "x_time": "Time",
        "y_mw": "Demand (MW)",
        "heatmap": "Mean absolute error by month and hour (MW)",
        "hour": "Hour of day",
        "month": "Month",
        "worst": "Ten highest-error days",
        "daytype": "Weekday vs weekend",
        "holiday": "US federal holiday vs other days",
        "cv": "LightGBM 5-fold expanding-window CV",
        "importance": "Top feature importance (% of splits)",
        "ci_note": "Error bars are 95% moving-block bootstrap intervals (blocks of whole days).",
        "coverage_hour": "80% interval coverage by hour",
        "coverage_note": "Dashed line is the 80% target. Coverage dips in the afternoon ramp, where errors are largest.",
    },
    "id": {
        "title": "Prakiraan Permintaan Listrik PJM East",
        "subtitle": "Prakiraan beban per jam untuk hari berikutnya, divalidasi pada satu tahun data uji tanpa kebocoran masa depan.",
        "language": "Bahasa",
        "facts": "Pengaturan tetap",
        "links": "Tautan proyek",
        "tab_forecast": "Prakiraan",
        "tab_models": "Perbandingan model",
        "tab_errors": "Kapan error terjadi",
        "tab_method": "Metode dan batasan",
        "kpi_mae": "MAE uji",
        "kpi_mape": "MAPE uji",
        "kpi_cov": "Cakupan interval 80%",
        "kpi_window": "Rentang data uji",
        "vs_naive": "dibanding seasonal naive",
        "range": "Rentang",
        "models": "Bandingkan dengan",
        "band": "Tampilkan interval 80%",
        "window_mae": "MAE rentang",
        "window_rmse": "RMSE rentang",
        "window_mape": "MAPE rentang",
        "daily_note": "Grafik memakai rata-rata harian agar terbaca. Metrik memakai nilai per jam.",
        "download": "Unduh rentang sebagai CSV",
        "x_time": "Waktu",
        "y_mw": "Permintaan (MW)",
        "heatmap": "Rata-rata error absolut per bulan dan jam (MW)",
        "hour": "Jam",
        "month": "Bulan",
        "worst": "Sepuluh hari dengan error tertinggi",
        "daytype": "Hari kerja vs akhir pekan",
        "holiday": "Libur federal AS vs hari lain",
        "cv": "CV expanding-window 5-fold LightGBM",
        "importance": "Fitur terpenting (% split)",
        "ci_note": "Garis error adalah interval bootstrap blok bergerak 95% (blok berupa hari penuh).",
        "coverage_hour": "Cakupan interval 80% per jam",
        "coverage_note": "Garis putus-putus adalah target 80%. Cakupan turun pada sore hari, saat error paling besar.",
    },
}

METHOD_MD: dict[str, str] = {
    "en": """
**Data.** PJM East hourly load (`PJME_hourly.csv`), cleaned onto a strict hourly grid. DST duplicates are averaged and short gaps are interpolated.

**No look-ahead.** Every lag and rolling feature is shifted by the 24-hour horizon. Calendar and US federal holiday flags are known in advance, so they are safe to use.

**Validation.** The final 365 days are held out. Cross-validation inside the training period uses expanding windows only.

**Comparison caveats.** LightGBM and the naive baselines see recent actual load. ARIMA is rolled forward one day at a time. Prophet forecasts the whole year from the training end and sees no recent load, so it is a long-horizon reference and not a like-for-like rival.

**Limits.** No weather data, one region, one held-out year, and one training run. Intervals come from quantile regression and are checked only by empirical coverage.
""",
    "id": """
**Data.** Beban per jam PJM East (`PJME_hourly.csv`), dibersihkan ke grid jam yang rapat. Duplikat DST dirata-rata dan celah pendek diinterpolasi.

**Tanpa kebocoran masa depan.** Semua lag dan fitur rolling digeser sesuai horizon 24 jam. Penanda kalender dan libur federal AS diketahui lebih dulu, jadi aman dipakai.

**Validasi.** 365 hari terakhir ditahan sebagai data uji. Validasi silang pada periode latih hanya memakai expanding window.

**Catatan perbandingan.** LightGBM dan baseline naive melihat beban aktual terbaru. ARIMA digulirkan satu hari per langkah. Prophet memprakirakan satu tahun penuh dari akhir data latih tanpa melihat beban terbaru, sehingga hanya acuan jangka panjang dan bukan pesaing sebanding.

**Batasan.** Tanpa data cuaca, satu wilayah, satu tahun data uji, dan satu kali pelatihan. Interval berasal dari quantile regression dan hanya diperiksa lewat cakupan empiris.
""",
}


def _safe_artifact(filename: str) -> Path:
    base = ARTIFACTS_DIR.resolve()
    target = (base / filename).resolve()
    if target == base or not target.is_relative_to(base) or not target.is_file():
        raise FileNotFoundError(f"Missing artifact: {filename}")
    return target


def _read_json(filename: str) -> dict[str, Any]:
    return json.loads(_safe_artifact(filename).read_text(encoding="utf-8"))


@st.cache_data
def load_artifacts() -> dict[str, Any]:
    """Load precomputed forecasting artifacts safely."""
    return {
        "summary": _read_json("dataset_summary.json"),
        "metrics": _read_json("metrics.json"),
        "errors": _read_json("error_analysis.json"),
        "feat_imp": _read_json("feature_importance.json"),
        "preds": pd.read_csv(_safe_artifact("test_predictions.csv"), parse_dates=["ds"]),
    }


def window_metrics(actual: pd.Series, pred: pd.Series) -> tuple[float, float, float]:
    """Return MAE, RMSE, and MAPE (%) for a window."""
    y = actual.to_numpy(dtype=float)
    diff = y - pred.to_numpy(dtype=float)
    positive = y > 0
    mape = float(np.mean(np.abs(diff[positive]) / y[positive]) * 100.0) if positive.any() else 0.0
    return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff**2))), mape


def forecast_chart(window: pd.DataFrame, labels: list[str], band: bool, copy: dict[str, str]) -> alt.Chart:
    """Layered line chart with optional interval band and a hover tooltip."""
    cols = [SERIES[name][0] for name in labels]
    long = window.melt(id_vars="ds", value_vars=cols, var_name="col", value_name="mw")
    col_to_label = {SERIES[name][0]: name for name in labels}
    long["series"] = long["col"].map(col_to_label)

    scale_kw = {"domain": labels}
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("ds:T", title=copy["x_time"]),
            y=alt.Y("mw:Q", title=copy["y_mw"], scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(**scale_kw, range=[SERIES[n][1] for n in labels]),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.StrokeDash(
                "series:N", scale=alt.Scale(**scale_kw, range=[SERIES[n][2] for n in labels]), legend=None
            ),
        )
    )
    layers: list[alt.Chart] = []
    if band and {"lgbm_lo_mw", "lgbm_hi_mw"}.issubset(window.columns):
        layers.append(
            alt.Chart(window)
            .mark_area(opacity=0.14, color=TEAL)
            .encode(x="ds:T", y=alt.Y("lgbm_lo_mw:Q", scale=alt.Scale(zero=False)), y2="lgbm_hi_mw:Q")
        )
    layers.append(lines)

    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["ds"], empty=False)
    tooltip = [alt.Tooltip("ds:T", title=copy["x_time"], format="%Y-%m-%d %H:%M")]
    tooltip += [alt.Tooltip(f"{SERIES[n][0]}:Q", title=n, format=",.0f") for n in labels]
    hover = alt.Chart(window).mark_rule(color="#CBD5E1").encode(x="ds:T", tooltip=tooltip).transform_filter(nearest)
    picker = alt.Chart(window).mark_point(opacity=0).encode(x="ds:T").add_params(nearest)
    return alt.layer(*layers, picker, hover).properties(height=380)


def render_forecast_tab(data: dict[str, Any], copy: dict[str, str], locale: str) -> None:
    preds: pd.DataFrame = data["preds"]
    available = [name for name, (col, _, _) in SERIES.items() if col in preds.columns and name != "Actual"]

    left, right = st.columns([2, 3])
    with left:
        range_key = st.segmented_control(copy["range"], list(RANGES), default="30d") or "30d"
    with right:
        picks = st.pills(copy["models"], available, selection_mode="multi", default=["LightGBM"])
    show_band = st.toggle(copy["band"], value=True) if "lgbm_lo_mw" in preds.columns else False

    days = RANGES[range_key]
    window = preds[preds["ds"] >= preds["ds"].max() - pd.Timedelta(days=days)].reset_index(drop=True)
    primary = picks[0] if picks else "LightGBM"
    pcol = SERIES[primary][0]
    mae, rmse, mape = window_metrics(window["actual_mw"], window[pcol])
    base_col = SERIES["Seasonal Naive (t-168h)"][0]
    base_mae = window_metrics(window["actual_mw"], window[base_col])[0] if base_col in window else None

    c1, c2, c3 = st.columns(3)
    delta = f"{(mae / base_mae - 1) * 100:+.1f}% {copy['vs_naive']}" if base_mae and primary != "Seasonal Naive (t-168h)" else None
    c1.metric(f"{copy['window_mae']} ({primary})", format_energy_mw(mae, locale), delta=delta, delta_color="inverse", border=True)
    c2.metric(copy["window_rmse"], format_energy_mw(rmse, locale), border=True)
    c3.metric(copy["window_mape"], f"{mape:.2f}%", border=True)

    labels = ["Actual", *picks] if picks else ["Actual", "LightGBM"]
    chart_df = window
    if days > 45:
        chart_df = window.set_index("ds").resample("1D").mean().reset_index()
        st.caption(copy["daily_note"])
    st.altair_chart(forecast_chart(chart_df, labels, show_band, copy), width="stretch")
    st.download_button(copy["download"], window.to_csv(index=False), "pjm_forecast_window.csv", "text/csv")


def render_models_tab(data: dict[str, Any], copy: dict[str, str]) -> None:
    metrics = data["metrics"]
    ci = metrics.get("bootstrap_ci", {})
    sig = metrics.get("significance", {})
    rows = []
    for name, vals in metrics["models"].items():
        low, high = ci.get(name, {}).get("mae_low"), ci.get(name, {}).get("mae_high")
        p_val = sig.get(name, {}).get("p_value")
        rows.append(
            {
                "Model": name,
                "MAE (MW)": vals["mae"],
                "MAE 95% CI": f"{low:,.0f} to {high:,.0f}" if low is not None else "n/a",
                "RMSE (MW)": vals["rmse"],
                "MAPE (%)": vals["mape"],
                "MASE": vals.get("mase"),
                "Bias (MW)": vals.get("bias"),
                "p vs LightGBM": p_val,
            }
        )
    table = pd.DataFrame(rows).sort_values("MAE (MW)").reset_index(drop=True)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "MAE (MW)": st.column_config.NumberColumn(format="%.0f"),
            "RMSE (MW)": st.column_config.NumberColumn(format="%.0f"),
            "MAPE (%)": st.column_config.NumberColumn(format="%.2f"),
            "MASE": st.column_config.NumberColumn(format="%.2f", help="MAE divided by in-sample weekly seasonal naive MAE. Below 1 beats the baseline."),
            "Bias (MW)": st.column_config.NumberColumn(format="%.0f", help="Mean of forecast minus actual."),
            "p vs LightGBM": st.column_config.NumberColumn(format="%.4f", help="Diebold-Mariano test on absolute error. Small values mean the gap is unlikely to be chance."),
        },
    )

    chart_df = table.assign(
        low=[ci.get(m, {}).get("mae_low") for m in table["Model"]],
        high=[ci.get(m, {}).get("mae_high") for m in table["Model"]],
    )
    bars = alt.Chart(chart_df).mark_bar(color=TEAL, opacity=0.85).encode(
        y=alt.Y("Model:N", sort="x", title=None),
        x=alt.X("MAE (MW):Q", title="MAE (MW)"),
        tooltip=["Model", "MAE (MW)", "MAPE (%)"],
    )
    layers = [bars]
    if chart_df["low"].notna().all():
        layers.append(alt.Chart(chart_df).mark_rule(color=INK, strokeWidth=2).encode(y=alt.Y("Model:N", sort="x"), x="low:Q", x2="high:Q"))
        st.caption(copy["ci_note"])
    st.altair_chart(alt.layer(*layers).properties(height=240), width="stretch")

    with st.expander(copy["cv"]):
        folds = pd.DataFrame(metrics["lightgbm_cv"]["folds"])
        st.dataframe(folds, hide_index=True, width="stretch")
        imp = pd.DataFrame(data["feat_imp"]["features"]).head(12)
        st.caption(copy["importance"])
        st.altair_chart(
            alt.Chart(imp).mark_bar(color=TEAL).encode(
                y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("importance_pct:Q", title="%")
            ).properties(height=300),
            width="stretch",
        )


def render_errors_tab(data: dict[str, Any], copy: dict[str, str], locale: str) -> None:
    preds: pd.DataFrame = data["preds"]
    errors = data["errors"]
    col = SERIES.get(errors.get("best_model", "LightGBM"), SERIES["LightGBM"])[0]
    grid = (
        preds.assign(
            abs_err=(preds["actual_mw"] - preds[col]).abs(),
            hour=preds["ds"].dt.hour,
            month=preds["ds"].dt.month,
        )
        .groupby(["month", "hour"], as_index=False)["abs_err"]
        .mean()
    )
    grid["month_name"] = grid["month"].map(lambda m: calendar.month_abbr[m])
    st.subheader(copy["heatmap"])
    st.altair_chart(
        alt.Chart(grid).mark_rect().encode(
            x=alt.X("hour:O", title=copy["hour"]),
            y=alt.Y("month_name:O", sort=[calendar.month_abbr[m] for m in range(1, 13)], title=copy["month"]),
            color=alt.Color("abs_err:Q", scale=alt.Scale(scheme="tealblues"), title="MAE (MW)"),
            tooltip=[alt.Tooltip("month_name:O", title=copy["month"]), alt.Tooltip("hour:O", title=copy["hour"]), alt.Tooltip("abs_err:Q", title="MAE", format=",.0f")],
        ).properties(height=320),
        width="stretch",
    )

    left, right = st.columns(2)
    with left:
        st.subheader(copy["daytype"])
        day = pd.DataFrame(errors["by_day_type"]).T.reset_index(names="type")
        st.dataframe(day, hide_index=True, width="stretch")
    with right:
        st.subheader(copy["holiday"])
        if "by_holiday" in errors:
            hol = pd.DataFrame(errors["by_holiday"]).T.reset_index(names="type")
            st.dataframe(hol, hide_index=True, width="stretch")
        else:
            st.caption("n/a")

    st.subheader(copy["worst"])
    st.dataframe(pd.DataFrame(errors["top_10_highest_mae_days"]), hide_index=True, width="stretch")

    diag = data["metrics"].get("residual_diagnostics")
    if diag:
        st.caption(
            f"Residual autocorrelation: lag 24 = {diag.get('acf_lag24', float('nan')):.2f}, "
            f"lag 168 = {diag.get('acf_lag168', float('nan')):.2f}. "
            f"Ljung-Box p (lag 24) = {diag.get('ljung_box_p_lag24', float('nan')):.4f}."
        )

    by_hour = data["metrics"].get("intervals", {}).get("coverage_by_hour")
    if by_hour:
        st.subheader(copy["coverage_hour"])
        cov = pd.DataFrame({"hour": range(24), "coverage": by_hour})
        bars = alt.Chart(cov).mark_bar(color=TEAL, opacity=0.85).encode(
            x=alt.X("hour:O", title=copy["hour"]),
            y=alt.Y("coverage:Q", title="Coverage", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("hour:O", title=copy["hour"]), alt.Tooltip("coverage:Q", format=".1%")],
        )
        target = alt.Chart(pd.DataFrame({"y": [0.8]})).mark_rule(color=AMBER, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
        st.altair_chart((bars + target).properties(height=220), width="stretch")
        st.caption(copy["coverage_note"])


def main() -> None:
    """Render the Streamlit forecasting application."""
    st.set_page_config(page_title="PJM Energy Demand Forecast", layout="wide")
    data = load_artifacts()
    summary, metrics = data["summary"], data["metrics"]

    with st.sidebar:
        locale = st.segmented_control("Language / Bahasa", ["en", "id"], default="en") or "en"
        copy = COPY[locale]
        request = ForecastRequest(region=summary["region"], horizon_hours=metrics["split"]["horizon_hours"], locale=locale)
        st.subheader(copy["facts"])
        st.write(f"**{request.region}** · {request.horizon_hours}h ahead")
        st.caption(
            f"{summary['clean_rows']:,} hourly rows, {summary['start_date'][:10]} to {summary['end_date'][:10]}. "
            f"{get_message('forecast_ready', locale)}"
        )
        st.subheader(copy["links"])
        st.link_button("GitHub", REPO_URL, width="stretch")
        st.link_button("Colab: EDA", COLAB_URL + "01_eda.ipynb", width="stretch")
        st.link_button("Colab: modeling", COLAB_URL + "02_modeling.ipynb", width="stretch")

    st.title(copy["title"])
    st.caption(copy["subtitle"])

    best = metrics["best_model"]
    best_vals = metrics["models"][best]
    naive_vals = metrics["models"].get("Seasonal Naive (t-168h)")
    intervals = metrics.get("intervals", {})
    split = metrics["split"]

    k1, k2, k3, k4 = st.columns(4)
    delta = f"{(best_vals['mae'] / naive_vals['mae'] - 1) * 100:+.1f}% {copy['vs_naive']}" if naive_vals else None
    k1.metric(f"{copy['kpi_mae']} ({best})", format_energy_mw(best_vals["mae"], locale), delta=delta, delta_color="inverse", border=True)
    k2.metric(copy["kpi_mape"], f"{best_vals['mape']:.2f}%", border=True)
    if "coverage" in intervals:
        k3.metric(
            copy["kpi_cov"],
            f"{intervals['coverage'] * 100:.1f}%",
            help=f"Calibrated ({intervals.get('method', 'n/a')}). Raw coverage {intervals.get('raw_coverage', 0) * 100:.1f}%. Mean width {intervals.get('mean_width_mw', 0):,.0f} MW.",
            border=True,
        )
    else:
        k3.metric("RMSE", format_energy_mw(best_vals["rmse"], locale), border=True)
    k4.metric(copy["kpi_window"], f"{split['test_rows']:,} h", help=f"{split['test_start'][:10]} to {split['test_end'][:10]}", border=True)

    tabs = st.tabs([copy["tab_forecast"], copy["tab_models"], copy["tab_errors"], copy["tab_method"]])
    with tabs[0]:
        render_forecast_tab(data, copy, locale)
    with tabs[1]:
        render_models_tab(data, copy)
    with tabs[2]:
        render_errors_tab(data, copy, locale)
    with tabs[3]:
        st.markdown(METHOD_MD[locale])


if __name__ == "__main__":
    main()
