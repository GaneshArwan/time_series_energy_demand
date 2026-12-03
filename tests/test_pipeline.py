"""Unit and integration tests for data, features, and training pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_pjm_series
from src.features import build_causal_features
from src.train import (
    compute_interval_metrics,
    compute_metrics,
    diebold_mariano_test,
    evaluate_and_fit_lightgbm,
    run_pipeline,
)


class TestLoadPjmSeries(unittest.TestCase):
    """Tests for load_pjm_series cleaning and validation."""

    def test_dst_duplicate_mean_and_gap_interpolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            csv_path = data_dir / "PJME_hourly.csv"
            rows = [
                ("2025-03-09 03:00:00", 32000.0),
                ("2025-03-09 00:00:00", 29000.0),
                ("2025-03-09 01:00:00", 30000.0),
                # 02:00:00 missing (spring-forward gap -> interpolated 31000.0)
                ("2025-03-09 04:00:00", 33000.0),
                ("2025-03-09 04:00:00", 35000.0),  # duplicate -> mean 34000.0
            ]
            raw = pd.DataFrame(rows, columns=["Datetime", "PJME_MW"])
            raw.to_csv(csv_path, index=False)

            clean_df, summary = load_pjm_series("PJME_hourly.csv", data_dir=data_dir)

            self.assertEqual(list(clean_df.columns), ["ds", "y"])
            self.assertEqual(str(clean_df["ds"].dtype), "datetime64[ns]")
            self.assertIsNone(clean_df["ds"].dt.tz)
            self.assertEqual(str(clean_df["y"].dtype), "float64")
            self.assertEqual(len(clean_df), 5)

            gap_val = clean_df.loc[clean_df["ds"] == pd.Timestamp("2025-03-09 02:00:00"), "y"].iloc[0]
            dup_val = clean_df.loc[clean_df["ds"] == pd.Timestamp("2025-03-09 04:00:00"), "y"].iloc[0]
            self.assertAlmostEqual(float(gap_val), 31000.0)
            self.assertAlmostEqual(float(dup_val), 34000.0)

            self.assertEqual(summary["region"], "PJME")
            self.assertEqual(summary["raw_rows"], 5)
            self.assertEqual(summary["clean_rows"], 5)
            self.assertEqual(summary["duplicates_resolved"], 1)
            self.assertEqual(summary["gaps_interpolated"], 1)
            self.assertEqual(summary["min_mw"], 29000.0)
            self.assertEqual(summary["max_mw"], 34000.0)

    def test_rejects_unsafe_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_pjm_series("../secret.csv", data_dir=Path(tmp))


class TestCausalFeatures(unittest.TestCase):
    """Tests for strict chronological causality and holiday features."""

    def _make_series(self, n_hours: int = 500, start: str = "2025-06-15") -> pd.DataFrame:
        ds = pd.date_range(start, periods=n_hours, freq="1h")
        y = 30000.0 + np.arange(n_hours, dtype="float64") * 5.0
        return pd.DataFrame({"ds": ds, "y": y})

    def test_strict_causality_with_holiday_features(self) -> None:
        horizon = 24
        base_df = self._make_series(500)
        feat_orig, feature_cols = build_causal_features(base_df, horizon_hours=horizon)

        for col in ("is_holiday", "is_holiday_eve", "is_holiday_after"):
            self.assertIn(col, feature_cols)

        # Verify July 4th, eve (July 3rd), and day-after (July 5th) calendar flags.
        jul3 = feat_orig.loc[feat_orig["ds"] == pd.Timestamp("2025-07-03 12:00:00")].iloc[0]
        jul4 = feat_orig.loc[feat_orig["ds"] == pd.Timestamp("2025-07-04 12:00:00")].iloc[0]
        jul5 = feat_orig.loc[feat_orig["ds"] == pd.Timestamp("2025-07-05 12:00:00")].iloc[0]
        self.assertEqual(int(jul3["is_holiday_eve"]), 1)
        self.assertEqual(int(jul4["is_holiday"]), 1)
        self.assertEqual(int(jul5["is_holiday_after"]), 1)

        target_idx = 420
        target_ts = base_df.loc[target_idx, "ds"]

        mutated_df = base_df.copy()
        for offset in range(horizon):
            mutated_df.loc[target_idx - offset, "y"] += 9999.0

        feat_mutated, _ = build_causal_features(mutated_df, horizon_hours=horizon)

        row_orig = feat_orig.loc[feat_orig["ds"] == target_ts, feature_cols].iloc[0]
        row_mut = feat_mutated.loc[feat_mutated["ds"] == target_ts, feature_cols].iloc[0]
        pd.testing.assert_series_equal(row_orig, row_mut)

        past_mutated = base_df.copy()
        past_mutated.loc[target_idx - horizon, "y"] += 5000.0
        feat_past, _ = build_causal_features(past_mutated, horizon_hours=horizon)
        row_past = feat_past.loc[feat_past["ds"] == target_ts, feature_cols].iloc[0]
        self.assertFalse(row_orig.equals(row_past))

    def test_excludes_lags_smaller_than_horizon_and_rejects_bad_horizon(self) -> None:
        base_df = self._make_series(500)
        _, cols_48 = build_causal_features(base_df, horizon_hours=48)
        self.assertNotIn("lag_24", cols_48)
        self.assertIn("lag_48", cols_48)
        self.assertIn("lag_168", cols_48)
        self.assertIn("lag_336", cols_48)

        with self.assertRaises(ValueError):
            build_causal_features(base_df, horizon_hours=0)


class TestStatisticalMetrics(unittest.TestCase):
    """Tests for accuracy metrics, Diebold-Mariano test, and interval coverage."""

    def test_exact_metrics_bias_mase_and_zero_guard(self) -> None:
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 180.0, 330.0])
        metrics = compute_metrics(y_true, y_pred, mase_denom=40.0)

        self.assertAlmostEqual(metrics["mae"], 20.0)
        self.assertAlmostEqual(metrics["rmse"], 21.60)
        self.assertAlmostEqual(metrics["mape"], 10.0)
        self.assertAlmostEqual(metrics["bias"], 6.67)
        self.assertAlmostEqual(metrics["mase"], 0.5)

        guarded = compute_metrics(np.array([0.0, 100.0]), np.array([10.0, 110.0]))
        self.assertAlmostEqual(guarded["mape"], 10.0)

    def test_diebold_mariano_identical_and_superior(self) -> None:
        rng = np.random.default_rng(7)
        y_true = 30000.0 + rng.normal(0.0, 500.0, size=240)
        pred_a = y_true + rng.normal(0.0, 50.0, size=240)
        pred_b = y_true + rng.normal(0.0, 400.0, size=240)

        same = diebold_mariano_test(y_true, pred_a, pred_a, lag=23)
        self.assertAlmostEqual(same["dm_stat"], 0.0)
        self.assertAlmostEqual(same["p_value"], 1.0)

        diff = diebold_mariano_test(y_true, pred_a, pred_b, lag=23)
        self.assertLess(diff["dm_stat"], 0.0)
        self.assertLess(diff["p_value"], 0.01)

    def test_interval_metrics_bounds_and_cqr_calibration_strictly_before_test(self) -> None:
        ds = pd.date_range("2025-01-01", periods=24, freq="1h")
        y_true = np.full(24, 200.0)
        raw_lo = np.full(24, 195.0)
        raw_hi = np.full(24, 205.0)
        y_lo = np.full(24, 190.0)
        y_hi = np.full(24, 210.0)
        y_true[0] = 220.0  # 1 miss out of 24
        iv = compute_interval_metrics(
            y_true=y_true,
            y_lo=y_lo,
            y_hi=y_hi,
            test_ds=ds,
            raw_lo=raw_lo,
            raw_hi=raw_hi,
            calibration_rows=100,
            q_mw=5.0,
            nominal=0.8,
        )
        self.assertEqual(iv["nominal"], 0.8)
        self.assertEqual(iv["method"], "CQR split-conformal")
        self.assertEqual(iv["calibration_rows"], 100)
        self.assertAlmostEqual(iv["q_mw"], 5.0)
        self.assertTrue(0.0 <= iv["coverage"] <= 1.0)
        self.assertTrue(0.0 <= iv["raw_coverage"] <= 1.0)
        self.assertAlmostEqual(iv["coverage"], 23.0 / 24.0, places=4)
        self.assertAlmostEqual(iv["mean_width_mw"], 20.0)
        self.assertEqual(len(iv["coverage_by_hour"]), 24)
        self.assertTrue(all(0.0 <= c <= 1.0 for c in iv["coverage_by_hour"]))

        # Verify calibration window ends strictly before test_start.
        n_hours = 600
        series_ds = pd.date_range("2025-01-01", periods=n_hours, freq="1h")
        series_y = 30000.0 + 1000.0 * np.sin(2.0 * np.pi * np.arange(n_hours) / 24.0)
        feat_df, feat_cols = build_causal_features(pd.DataFrame({"ds": series_ds, "y": series_y}))
        test_start = pd.Timestamp(series_ds[-72])
        _, lo, hi, cqr_info, _, _ = evaluate_and_fit_lightgbm(
            featured_df=feat_df,
            feature_cols=feat_cols,
            test_start=test_start,
            n_splits=3,
            cal_hours=72,
        )
        self.assertLess(cqr_info["cal_end"], test_start)
        self.assertEqual(cqr_info["calibration_rows"], 72)
        self.assertTrue(np.all(lo <= hi))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_metrics(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
        with self.assertRaises(ValueError):
            compute_metrics(np.array([10.0]), np.array([10.0, 20.0]))


class TestPipelineArtifacts(unittest.TestCase):
    """End-to-end synthetic pipeline run validating upgraded artifact schemas."""

    def test_run_pipeline_writes_valid_artifacts(self) -> None:
        rng = np.random.default_rng(42)
        n_hours = 45 * 24  # 1,080 hours ending past 2025-07-04 so test covers July 4 holiday
        ds = pd.date_range("2025-05-25 00:00:00", periods=n_hours, freq="1h")
        hours = np.arange(n_hours, dtype="float64")
        y = (
            30000.0
            + 4000.0 * np.sin(2.0 * np.pi * hours / 24.0)
            + 1500.0 * np.sin(2.0 * np.pi * hours / 168.0)
            + rng.normal(0.0, 250.0, size=n_hours)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "artifacts"
            data_dir.mkdir()
            pd.DataFrame({"Datetime": ds, "PJME_MW": y}).to_csv(
                data_dir / "PJME_hourly.csv", index=False
            )

            metrics = run_pipeline(
                filename="PJME_hourly.csv",
                data_dir=data_dir,
                output_dir=out_dir,
                test_hours=8 * 24,
                horizon_hours=24,
                stl_period=7,
                n_cv_splits=3,
                n_bootstrap=100,
                cal_hours=7 * 24,
            )

            expected_files = (
                "dataset_summary.json",
                "metrics.json",
                "decomposition_daily.csv",
                "test_predictions.csv",
                "error_analysis.json",
                "feature_importance.json",
            )
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), f"Missing artifact: {fname}")

            loaded_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            expected_models = {
                "Naive (t-24h)",
                "Seasonal Naive (t-168h)",
                "ARIMA",
                "Prophet (no recent-load input)",
                "LightGBM",
            }
            self.assertEqual(set(loaded_metrics["models"].keys()), expected_models)
            for m_vals in loaded_metrics["models"].values():
                for key in ("mae", "rmse", "mape", "mase", "bias"):
                    self.assertIn(key, m_vals)

            self.assertEqual(set(loaded_metrics["bootstrap_ci"].keys()), expected_models)
            for ci in loaded_metrics["bootstrap_ci"].values():
                self.assertLessEqual(ci["mae_low"], ci["mae_high"])

            self.assertEqual(
                set(loaded_metrics["significance"].keys()),
                expected_models - {"LightGBM"},
            )
            for dm in loaded_metrics["significance"].values():
                self.assertTrue(0.0 <= dm["p_value"] <= 1.0)

            iv = loaded_metrics["intervals"]
            self.assertEqual(iv["nominal"], 0.8)
            self.assertEqual(iv["method"], "CQR split-conformal")
            self.assertEqual(iv["calibration_rows"], 7 * 24)
            self.assertIsInstance(iv["q_mw"], float)
            self.assertTrue(0.0 <= iv["coverage"] <= 1.0)
            self.assertTrue(0.0 <= iv["raw_coverage"] <= 1.0)
            self.assertGreaterEqual(iv["mean_width_mw"], 0.0)
            self.assertEqual(len(iv["coverage_by_hour"]), 24)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in iv["coverage_by_hour"]))

            diag = loaded_metrics["residual_diagnostics"]
            self.assertIn("acf_lag24", diag)
            self.assertIn("acf_lag168", diag)
            self.assertIn("ljung_box_p_lag24", diag)
            self.assertEqual(metrics["best_model"], loaded_metrics["best_model"])

            preds_df = pd.read_csv(out_dir / "test_predictions.csv")
            self.assertEqual(
                list(preds_df.columns),
                [
                    "ds",
                    "actual_mw",
                    "naive24_mw",
                    "naive_mw",
                    "arima_mw",
                    "prophet_mw",
                    "lgbm_mw",
                    "lgbm_lo_mw",
                    "lgbm_hi_mw",
                ],
            )
            self.assertEqual(len(preds_df), 8 * 24)
            self.assertFalse(preds_df.isna().any().any())
            self.assertTrue((preds_df["lgbm_lo_mw"] <= preds_df["lgbm_hi_mw"]).all())

            err = json.loads((out_dir / "error_analysis.json").read_text(encoding="utf-8"))
            self.assertIn("by_holiday", err)
            self.assertIn("holiday", err["by_holiday"])
            self.assertIn("non_holiday", err["by_holiday"])
            self.assertGreater(err["by_holiday"]["holiday"]["count"], 0)
            for day_entry in err["top_10_highest_mae_days"]:
                self.assertIn("holiday_flag", day_entry)
                self.assertIsInstance(day_entry["holiday_flag"], bool)


if __name__ == "__main__":
    unittest.main()
