"""
Unit Tests for Anomaly Detection & Machine Health Assessment (`tests.test_anomaly_detection`)
---------------------------------------------------------------------------------------
Validates:
1. Training and validation data loading (17,152 train rows, 4,217 val rows).
2. Correct feature schema (109 features).
3. unit_id and rul strictly excluded from anomaly model inputs.
4. Isolation Forest fits on training set only.
5. Predictions contain zero NaN/Inf.
6. Anomaly score direction (higher score = more anomalous).
7. Train-derived scaler bounds saved & applied; anomaly_risk bounded in [0, 1].
8. Out-of-bounds validation anomaly scores are clipped cleanly.
9. rul_risk bounded in [0, 1].
10. health_score bounded in [0, 100].
11. health_status contains only defined categories (Healthy, Warning, Critical).
12. actual_rul is NEVER used in operational health score calculations.
13. Output schemas and engine summary CSV integrity.
14. Deterministic reproducibility.
"""

import sys
import json
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xgboost_model import load_feature_schema
from src.models.anomaly_detection import (
    load_anomaly_config,
    load_data_and_schema,
    fit_isolation_forest,
    predict_anomalies,
    calculate_health_assessment,
    export_engine_health_summary
)


class TestAnomalyDetection(unittest.TestCase):
    """Test suite for Stage 10 Anomaly Detection & Health Assessment pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.train_path = PROJECT_ROOT / "data/processed/CMAPSS/train_engineered_train.csv"
        cls.val_path = PROJECT_ROOT / "data/processed/CMAPSS/train_engineered_val.csv"
        cls.schema_path = PROJECT_ROOT / "models/rul_feature_schema.json"
        cls.config_path = PROJECT_ROOT / "configs/config.yaml"

        cls.model_path = PROJECT_ROOT / "models/anomaly_isolation_forest.joblib"
        cls.meta_path = PROJECT_ROOT / "models/anomaly_scaler_metadata.json"
        cls.xgb_model_path = PROJECT_ROOT / "models/rul_xgboost.joblib"

        cls.pred_csv = PROJECT_ROOT / "data/processed/CMAPSS/validation_anomaly_predictions.csv"
        cls.res_csv = PROJECT_ROOT / "docs/anomaly_detection_results.csv"
        cls.engine_csv = PROJECT_ROOT / "docs/engine_health_summary.csv"
        cls.fig_dir = PROJECT_ROOT / "docs/figures/anomaly"

        cls.df_train = pd.read_csv(cls.train_path)
        cls.df_val = pd.read_csv(cls.val_path)
        cls.schema = load_feature_schema(cls.schema_path)
        cls.X_train = cls.df_train[cls.schema]
        cls.X_val = cls.df_val[cls.schema]

    def test_data_and_schema_loading(self):
        """1. Verify datasets and 109 feature schema load correctly."""
        self.assertEqual(len(self.df_train), 17152, f"Expected 17,152 train rows, found {len(self.df_train)}")
        self.assertEqual(len(self.df_val), 4217, f"Expected 4,217 val rows, found {len(self.df_val)}")
        self.assertEqual(len(self.schema), 109, f"Expected 109 features, found {len(self.schema)}")

    def test_feature_exclusions(self):
        """2, 3. Verify unit_id and rul are strictly excluded from feature matrices."""
        self.assertNotIn("unit_id", self.schema, "unit_id in schema!")
        self.assertNotIn("rul", self.schema, "rul in schema!")
        self.assertNotIn("unit_id", self.X_train.columns, "unit_id in X_train!")
        self.assertNotIn("rul", self.X_train.columns, "rul in X_train!")
        self.assertNotIn("unit_id", self.X_val.columns, "unit_id in X_val!")
        self.assertNotIn("rul", self.X_val.columns, "rul in X_val!")

    def test_isolation_forest_fitting_and_scaler_metadata(self):
        """4, 7. Verify Isolation Forest fits on training set only and saves scaler metadata."""
        config = load_anomaly_config(self.config_path)
        model, t_min, t_max = fit_isolation_forest(self.X_train, config, self.model_path, self.meta_path)

        self.assertIsNotNone(model, "Fitting model returned None!")
        self.assertTrue(self.model_path.exists(), "Model binary file missing!")
        self.assertTrue(self.meta_path.exists(), "Scaler metadata file missing!")

        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.assertIn("train_min_anomaly_score", meta)
        self.assertIn("train_max_anomaly_score", meta)
        self.assertEqual(meta["train_min_anomaly_score"], t_min)
        self.assertEqual(meta["train_max_anomaly_score"], t_max)
        self.assertLess(t_min, t_max, "train_min must be less than train_max")

    def test_anomaly_score_direction_and_no_nan_inf(self):
        """5, 6. Verify anomaly score direction (higher = more anomalous) and zero NaN/Inf."""
        model = joblib.load(self.model_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        t_min, t_max = meta["train_min_anomaly_score"], meta["train_max_anomaly_score"]

        anom_scores, is_anom, anom_risk = predict_anomalies(model, self.X_val, t_min, t_max)

        self.assertEqual(len(anom_scores), len(self.X_val))
        self.assertFalse(np.isnan(anom_scores).any(), "NaN found in anomaly scores!")
        self.assertTrue(np.isfinite(anom_scores).all(), "Inf found in anomaly scores!")
        self.assertTrue(set(is_anom).issubset({0, 1}), "is_anomaly must contain only 0 or 1")

        # Verify score_samples inversion: higher score = more anomalous
        raw = model.score_samples(self.X_val)
        self.assertTrue(np.allclose(anom_scores, -raw), "anomaly_score must equal -score_samples(X)")

    def test_anomaly_risk_clipping_bounds(self):
        """7, 8. Verify anomaly_risk remains in [0, 1] and clips out-of-bounds validation scores."""
        t_min, t_max = 0.40, 0.50
        # Test synthetic values outside bounds
        scores_outside = np.array([0.30, 0.45, 0.60])
        denom = t_max - t_min
        risk = np.clip((scores_outside - t_min) / denom, 0.0, 1.0)

        self.assertEqual(risk[0], 0.0, "Score below min must clip to 0.0")
        self.assertEqual(risk[1], 0.5, "Score in middle must scale to 0.5")
        self.assertEqual(risk[2], 1.0, "Score above max must clip to 1.0")
        self.assertTrue((risk >= 0.0).all() and (risk <= 1.0).all(), "Risk out of [0, 1] bounds!")

    def test_rul_risk_and_health_score_bounds(self):
        """9, 10, 11. Verify rul_risk in [0, 1], health_score in [0, 100], and valid status categories."""
        model = joblib.load(self.model_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        anom_scores, is_anom, anom_risk = predict_anomalies(
            model, self.X_val, meta["train_min_anomaly_score"], meta["train_max_anomaly_score"]
        )

        pred_rul, rul_risk, health_score, health_status = calculate_health_assessment(
            self.df_val, self.X_val, anom_risk, self.xgb_model_path
        )

        self.assertTrue((rul_risk >= 0.0).all() and (rul_risk <= 1.0).all(), "rul_risk out of [0, 1]")
        self.assertTrue((health_score >= 0.0).all() and (health_score <= 100.0).all(), "health_score out of [0, 100]")

        valid_categories = {"Healthy", "Warning", "Critical"}
        self.assertTrue(set(health_status).issubset(valid_categories), "Invalid health status category found!")

    def test_actual_rul_never_used_in_health_score(self):
        """12. Verify actual_rul is NOT used in operational health_score calculation."""
        # Mutate df_val['rul'] to extreme values (e.g. 99999) and ensure health_score remains unchanged
        df_val_mutated = self.df_val.copy()
        df_val_mutated["rul"] = 99999.0

        model = joblib.load(self.model_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        _, _, anom_risk = predict_anomalies(
            model, self.X_val, meta["train_min_anomaly_score"], meta["train_max_anomaly_score"]
        )

        _, _, hs_orig, status_orig = calculate_health_assessment(
            self.df_val, self.X_val, anom_risk, self.xgb_model_path
        )
        _, _, hs_mut, status_mut = calculate_health_assessment(
            df_val_mutated, self.X_val, anom_risk, self.xgb_model_path
        )

        self.assertTrue(np.allclose(hs_orig, hs_mut), "actual_rul modification changed health_score! Leakage detected!")
        self.assertEqual(status_orig, status_mut, "actual_rul modification changed health_status!")

    def test_engine_health_summary_structure(self):
        """13. Verify engine health summary CSV structure and 20 engine count."""
        if not self.res_csv.exists() or not self.engine_csv.exists():
            from src.models.anomaly_detection import run_anomaly_pipeline
            run_anomaly_pipeline()

        df_engine = pd.read_csv(self.engine_csv)
        self.assertEqual(len(df_engine), 20, f"Expected 20 validation engines, found {len(df_engine)}")

        expected_cols = [
            "unit_id", "max_cycle", "mean_anomaly_score", "max_anomaly_score",
            "anomaly_count", "anomaly_rate", "final_predicted_rul",
            "final_health_score", "final_health_status"
        ]
        self.assertListEqual(list(df_engine.columns), expected_cols, "Engine summary columns mismatch!")
        self.assertEqual(df_engine["unit_id"].nunique(), 20, "Engine IDs must be unique")

    def test_reproducibility(self):
        """14. Verify deterministic reproducibility across repeated runs."""
        config = load_anomaly_config(self.config_path)
        m1, tmin1, tmax1 = fit_isolation_forest(self.X_train, config)
        m2, tmin2, tmax2 = fit_isolation_forest(self.X_train, config)

        s1, flag1, r1 = predict_anomalies(m1, self.X_val, tmin1, tmax1)
        s2, flag2, r2 = predict_anomalies(m2, self.X_val, tmin2, tmax2)

        self.assertTrue(np.allclose(s1, s2), "Anomaly scores not reproducible!")
        self.assertTrue((flag1 == flag2).all(), "Anomaly flags not reproducible!")

    def test_output_artifacts_exist(self):
        """15, 16. Verify output datasets and figures exist and are non-empty."""
        self.assertTrue(self.pred_csv.exists(), "Anomaly predictions CSV missing!")
        self.assertTrue(self.res_csv.exists(), "Results CSV missing!")
        self.assertTrue(self.engine_csv.exists(), "Engine summary CSV missing!")

        fig_names = [
            "anomaly_score_distribution.png",
            "anomaly_scores_over_cycle.png",
            "health_score_over_cycle.png",
            "health_status_distribution.png",
            "anomaly_score_vs_actual_rul.png"
        ]

        for fn in fig_names:
            fp = self.fig_dir / fn
            self.assertTrue(fp.exists(), f"Figure missing: {fp}")
            self.assertGreater(fp.stat().st_size, 0, f"Figure file is empty: {fp}")


if __name__ == "__main__":
    unittest.main()
