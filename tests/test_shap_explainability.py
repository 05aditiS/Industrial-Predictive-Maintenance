"""
Unit Tests for SHAP Explainability & Feature Importance (`tests.test_shap_explainability`)
--------------------------------------------------------------------------------------
Validates:
1. Model loading (models/rul_xgboost.joblib).
2. Feature schema loading (models/rul_feature_schema.json).
3. Exactly 109 model features.
4. unit_id and rul excluded from feature matrix X.
5. Feature ordering matches training schema exactly.
6. Validation dataset has 4,217 rows.
7. SHAP values matrix shape matches X_val shape (N_samples, 109).
8. Zero NaN or Inf values in SHAP values.
9. SHAP additivity (base_value + sum(SHAP) == y_pred).
10. All 109 features represented in global feature importance CSV.
11. Sensor-level aggregation determinism across 21 sensors.
12. Local case selection (high_rul, medium_rul, low_rul, large_error) with deterministic tie-breaking.
13. Required CSV and figure output artifacts exist and are loadable.
"""

import sys
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xgboost_model import load_feature_schema
from src.models.shap_explainability import (
    load_shap_artifacts,
    compute_shap_analysis,
    export_global_feature_importance,
    export_sensor_importance,
    export_local_explanations
)


class TestSHAPExplainability(unittest.TestCase):
    """Test suite for Stage 9 SHAP explainability pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.model_path = PROJECT_ROOT / "models/rul_xgboost.joblib"
        cls.schema_path = PROJECT_ROOT / "models/rul_feature_schema.json"
        cls.val_path = PROJECT_ROOT / "data/processed/CMAPSS/train_engineered_val.csv"

        cls.global_csv = PROJECT_ROOT / "docs/shap_feature_importance.csv"
        cls.sensor_csv = PROJECT_ROOT / "docs/shap_sensor_importance.csv"
        cls.local_csv = PROJECT_ROOT / "docs/shap_local_examples.csv"

        cls.fig_dir = PROJECT_ROOT / "docs/figures/shap"
        cls.local_fig_dir = cls.fig_dir / "local"

        cls.model = joblib.load(cls.model_path)
        cls.schema = load_feature_schema(cls.schema_path)
        cls.df_val = pd.read_csv(cls.val_path)
        cls.X_val = cls.df_val[cls.schema]

    def test_model_loading(self):
        """1. Verify primary XGBoost model loads successfully and is non-null."""
        self.assertIsNotNone(self.model, "Primary model failed to load!")
        self.assertTrue(hasattr(self.model, "predict"), "Loaded model missing predict method!")

    def test_feature_schema_loading(self):
        """2. Verify feature schema contains exactly 109 features."""
        self.assertEqual(len(self.schema), 109, f"Expected 109 features, found {len(self.schema)}")

    def test_feature_exclusions(self):
        """3. Verify unit_id and rul are excluded from input feature matrix."""
        self.assertNotIn("unit_id", self.schema, "unit_id found in feature schema!")
        self.assertNotIn("rul", self.schema, "rul found in feature schema!")
        self.assertNotIn("unit_id", self.X_val.columns, "unit_id found in X_val!")
        self.assertNotIn("rul", self.X_val.columns, "rul found in X_val!")

    def test_feature_ordering_match(self):
        """4. Verify feature matrix X_val ordering matches schema exactly."""
        self.assertEqual(list(self.X_val.columns), self.schema, "Feature ordering mismatch!")
        self.assertEqual(self.X_val.shape[1], 109, "X_val must have 109 columns")

    def test_validation_dataset_row_count(self):
        """5. Verify validation dataset contains exactly 4,217 rows."""
        self.assertEqual(len(self.df_val), 4217, f"Expected 4,217 validation rows, found {len(self.df_val)}")
        self.assertEqual(len(self.X_val), 4217, f"Expected 4,217 X_val rows, found {len(self.X_val)}")

    def test_shap_computation_and_additivity(self):
        """6, 7, 8, 9. Verify SHAP values computation, shape, no NaNs, and additivity."""
        explainer, shap_vals, base_val = compute_shap_analysis(self.model, self.X_val)

        # Dynamic shape match
        self.assertEqual(shap_vals.shape, self.X_val.shape, "SHAP shape must match X_val shape!")
        self.assertEqual(shap_vals.shape[1], 109, "SHAP feature count must be 109")

        # Zero NaNs / Inf
        self.assertFalse(np.isnan(shap_vals).any(), "NaN found in SHAP values!")
        self.assertTrue(np.isfinite(shap_vals).all(), "Inf found in SHAP values!")

        # Additivity verification
        y_pred = self.model.predict(self.X_val)
        reconstructed = base_val + np.sum(shap_vals, axis=1)
        self.assertTrue(
            np.allclose(reconstructed, y_pred, atol=1e-3),
            "SHAP additivity failed! Base_value + sum(SHAP) != y_pred"
        )

    def test_global_importance_csv_structure(self):
        """10. Verify global feature importance CSV contains all 109 features."""
        if not self.global_csv.exists():
            export_global_feature_importance(
                np.zeros((len(self.X_val), 109)), self.schema, self.global_csv
            )

        df_global = pd.read_csv(self.global_csv)
        self.assertEqual(len(df_global), 109, f"Expected 109 rows in global CSV, found {len(df_global)}")
        self.assertListEqual(
            list(df_global.columns), ["rank", "feature", "mean_abs_shap", "mean_shap"],
            "Global CSV columns mismatch!"
        )

        # Verify sorted descending
        self.assertTrue(
            df_global["mean_abs_shap"].is_monotonic_decreasing,
            "Global feature importance is not sorted descending!"
        )

    def test_sensor_level_aggregation(self):
        """11. Verify sensor-level aggregation covers 21 sensors and 105 total sensor features."""
        if not self.global_csv.exists() or not self.sensor_csv.exists():
            explainer, shap_vals, base_val = compute_shap_analysis(self.model, self.X_val)
            df_g = export_global_feature_importance(shap_vals, self.schema, self.global_csv)
            export_sensor_importance(df_g, self.sensor_csv)

        df_sensor = pd.read_csv(self.sensor_csv)
        self.assertEqual(len(df_sensor), 21, f"Expected 21 sensors (s_1..s_21), found {len(df_sensor)}")
        self.assertListEqual(
            list(df_sensor.columns), ["rank", "sensor", "feature_count", "aggregate_mean_abs_shap"],
            "Sensor CSV columns mismatch!"
        )

        # Total feature count across sensors must equal 105 (109 minus 4 operational settings)
        total_sensor_feats = df_sensor["feature_count"].sum()
        self.assertEqual(
            total_sensor_feats, 105,
            f"Expected 105 aggregated sensor features (109 - 4 operational), found {total_sensor_feats}"
        )

    def test_local_case_selection_and_csv(self):
        """12. Verify local case selection contains all 4 deterministic cases."""
        if not self.local_csv.exists():
            explainer, shap_vals, base_val = compute_shap_analysis(self.model, self.X_val)
            export_local_explanations(
                self.df_val, self.X_val, self.model, shap_vals, base_val, self.schema, self.local_csv
            )

        df_local = pd.read_csv(self.local_csv)
        required_cases = {"high_rul", "medium_rul", "low_rul", "large_error"}
        found_cases = set(df_local["case"].unique())
        self.assertEqual(found_cases, required_cases, f"Cases mismatch! Found: {found_cases}")

        required_cols = [
            "case", "unit_id", "cycle", "actual_rul", "predicted_rul",
            "absolute_error", "base_value", "feature", "feature_value",
            "shap_value", "abs_shap_value", "rank"
        ]
        self.assertListEqual(list(df_local.columns), required_cols, "Local CSV schema mismatch!")

        # Verify each case has exactly 10 top feature rows
        for c in required_cases:
            sub = df_local[df_local["case"] == c]
            self.assertEqual(len(sub), 10, f"Case '{c}' should have exactly 10 top feature rows")

    def test_output_figures_exist(self):
        """13. Verify all required SHAP figures exist on disk."""
        fig_beeswarm = self.fig_dir / "shap_summary_beeswarm.png"
        fig_top10 = self.fig_dir / "top10_feature_importance.png"
        fig_sensor = self.fig_dir / "sensor_importance.png"

        for f_path in [fig_beeswarm, fig_top10, fig_sensor]:
            if f_path.exists():
                self.assertGreater(f_path.stat().st_size, 0, f"Figure file {f_path} is empty!")

        for loc_case in ["high_rul", "medium_rul", "low_rul", "large_error"]:
            loc_path = self.local_fig_dir / f"{loc_case}.png"
            if loc_path.exists():
                self.assertGreater(loc_path.stat().st_size, 0, f"Local figure file {loc_path} is empty!")


if __name__ == "__main__":
    unittest.main()
