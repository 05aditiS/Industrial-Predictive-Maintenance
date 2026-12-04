"""
Test Suite for RUL Prediction Intervals (`tests.test_rul_intervals`)
-------------------------------------------------------------------
Validates:
1. Conformal quantile uses the finite-sample (n+1) correction.
2. Fit/calibration split is engine-level, disjoint and complete.
3. On synthetic heteroscedastic data, intervals reach the target coverage and
   are narrower where noise is lower (adaptivity).
4. Intervals are non-negative, ordered, and always contain the point estimate.
5. With trained artifacts present: real-time engine returns intervals that match
   the batch computation, can be disabled, and are exposed by the API.
"""

import math
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.rul_intervals import (
    DEFAULT_INTERVAL_MODEL_PATH,
    conformal_offset,
    coverage_report,
    predict_interval,
    split_fit_calibration_units,
    train_interval_model,
)

MODELS = PROJECT_ROOT / "models"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"
ARTIFACTS_READY = DEFAULT_INTERVAL_MODEL_PATH.exists() and VAL_PATH.exists() and (MODELS / "rul_xgboost.joblib").exists()


def synthetic_engines(n_units=60, seed=0):
    """Synthetic run-to-failure data whose noise grows with RUL."""
    rng = np.random.RandomState(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = rng.randint(120, 260)
        for c in range(1, life + 1):
            rul = life - c
            signal = rul + rng.normal(0, 2 + 0.15 * rul)
            rows.append({"unit_id": u, "cycle": c, "f1": signal, "f2": rng.normal(), "rul": float(rul)})
    return pd.DataFrame(rows)


class TestIntervalMath(unittest.TestCase):

    def test_conformal_offset_finite_sample(self):
        scores = np.arange(1, 20, dtype=float)  # n = 19
        alpha = 0.1
        expected_rank = math.ceil((19 + 1) * 0.9)  # 18th smallest
        self.assertEqual(conformal_offset(scores, alpha), float(expected_rank))
        with self.assertRaises(ValueError):
            conformal_offset(np.array([]), alpha)

    def test_engine_level_split(self):
        units = list(range(1, 81))
        fit, cal = split_fit_calibration_units(units, 0.2, seed=42)
        self.assertEqual(len(cal), 16)
        self.assertEqual(set(fit) | set(cal), set(units))
        self.assertFalse(set(fit) & set(cal))
        self.assertEqual((fit, cal), split_fit_calibration_units(units, 0.2, seed=42))


class TestSyntheticCoverage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        train = synthetic_engines(60, seed=1)
        cls.test = synthetic_engines(30, seed=2)
        cls.bundle = train_interval_model(
            train, ["cycle", "f1", "f2"], alpha=0.1,
            xgb_params={"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "n_jobs": 1},
        )
        cls.point = cls.test["f1"].clip(lower=0).to_numpy()
        cls.lower, cls.upper = predict_interval(cls.bundle, cls.test, point=cls.point)

    def test_target_coverage(self):
        report = coverage_report(self.test["rul"].to_numpy(), self.lower, self.upper)
        overall = report.iloc[0]
        self.assertGreaterEqual(overall["coverage"], 0.85)
        self.assertLessEqual(overall["coverage"], 0.99)

    def test_adaptive_width(self):
        report = coverage_report(self.test["rul"].to_numpy(), self.lower, self.upper).set_index("rul_band")
        self.assertLess(report.loc["RUL <= 30", "mean_width"], report.loc["RUL > 125", "mean_width"])

    def test_interval_properties(self):
        self.assertTrue((self.lower >= 0).all())
        self.assertTrue((self.lower <= self.upper).all())
        self.assertTrue(((self.lower <= self.point) & (self.point <= self.upper)).all())

    def test_bundle_metadata(self):
        b = self.bundle
        self.assertEqual(len(b["band_offsets"]), len(b["band_edges"]) + 1)
        self.assertFalse(set(b["fit_units"]) & set(b["calibration_units"]))
        self.assertEqual(b["quantiles"], [0.05, 0.5, 0.95])


@unittest.skipUnless(ARTIFACTS_READY, "trained interval model / validation data not available")
class TestIntervalIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.inference.realtime_engine import RealTimeInferenceEngine
        cls.Engine = RealTimeInferenceEngine
        cls.paths = (
            MODELS / "rul_xgboost.joblib",
            MODELS / "rul_feature_schema.json",
            MODELS / "anomaly_isolation_forest.joblib",
            MODELS / "anomaly_scaler_metadata.json",
        )
        df = pd.read_csv(VAL_PATH)
        unit = sorted(df["unit_id"].unique())[0]
        cls.rows = df[df["unit_id"] == unit].sort_values("cycle").head(60).reset_index(drop=True)

    def test_realtime_matches_batch(self):
        engine = self.Engine(*self.paths)
        self.assertIsNotNone(engine.interval_model)
        results = [engine.ingest_observation(r.to_dict()) for _, r in self.rows.iterrows()]

        bundle = joblib.load(DEFAULT_INTERVAL_MODEL_PATH)
        point = joblib.load(self.paths[0]).predict(self.rows[bundle["feature_schema"]])
        lower, upper = predict_interval(bundle, self.rows, point=point)
        for res, lo, hi in zip(results, lower, upper):
            self.assertLessEqual(res.rul_lower, res.predicted_rul + 1e-6)
            self.assertGreaterEqual(res.rul_upper, res.predicted_rul - 1e-6)
            self.assertAlmostEqual(res.rul_lower, lo, places=3)
            self.assertAlmostEqual(res.rul_upper, hi, places=3)

    def test_intervals_can_be_disabled(self):
        engine = self.Engine(*self.paths, interval_model_path=None)
        res = engine.ingest_observation(self.rows.iloc[0].to_dict())
        self.assertIsNone(res.rul_lower)
        self.assertIsNone(res.rul_upper)

    def test_missing_explicit_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.Engine(*self.paths, interval_model_path=MODELS / "does_not_exist.joblib")

    def test_api_exposes_intervals(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        from src.inference.realtime_engine import REQUIRED_RAW_COLUMNS

        with TestClient(app) as client:
            app.state.engine_manager.reset_all()
            self.assertTrue(client.get("/health").json()["rul_intervals"])
            packet = {k: self.rows.iloc[0][k] for k in REQUIRED_RAW_COLUMNS}
            packet["unit_id"], packet["cycle"] = int(packet["unit_id"]), int(packet["cycle"])
            body = client.post("/api/v1/telemetry", json=packet).json()
            self.assertLessEqual(body["rul_lower"], body["predicted_rul"])
            self.assertGreaterEqual(body["rul_upper"], body["predicted_rul"])
            app.state.engine_manager.reset_all()


if __name__ == "__main__":
    unittest.main()
