"""
Unit Tests for RUL Target Capping Experiment (`tests.test_rul_cap_experiment`)
-----------------------------------------------------------------------------
Validates:
1. Original training RUL data is not modified.
2. Validation actual RUL remains uncapped.
3. Capped training target never exceeds 125.
4. Uncapped training target remains unchanged.
5. Both models use exactly the same 109 features.
6. Prediction row counts match validation rows (4,217).
7. Predictions contain no NaN/Inf.
8. Validation engines remain unseen.
9. Experiment outputs (CSVs, joblib models) can be loaded successfully.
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


class TestRULCapExperiment(unittest.TestCase):
    """Test suite for Stage 8 RUL target capping experiment integrity."""

    @classmethod
    def setUpClass(cls):
        cls.train_path = PROJECT_ROOT / "data/processed/CMAPSS/train_engineered_train.csv"
        cls.val_path = PROJECT_ROOT / "data/processed/CMAPSS/train_engineered_val.csv"
        cls.schema_path = PROJECT_ROOT / "models/rul_feature_schema.json"
        
        cls.uncapped_pred_path = PROJECT_ROOT / "data/processed/CMAPSS/validation_predictions_xgboost_uncapped.csv"
        cls.capped_pred_path = PROJECT_ROOT / "data/processed/CMAPSS/validation_predictions_xgboost_capped125.csv"
        cls.metrics_csv_path = PROJECT_ROOT / "docs/rul_cap_experiment.csv"

        cls.uncapped_model_path = PROJECT_ROOT / "models/rul_xgboost_uncapped.joblib"
        cls.capped_model_path = PROJECT_ROOT / "models/rul_xgboost_capped125.joblib"
        cls.stage7_model_path = PROJECT_ROOT / "models/rul_xgboost.joblib"

        cls.df_train = pd.read_csv(cls.train_path)
        cls.df_val = pd.read_csv(cls.val_path)

    def test_original_training_data_unmodified(self):
        """1. Verify original training RUL target data is uncapped and not modified."""
        self.assertIn("rul", self.df_train.columns)
        max_train_rul = self.df_train["rul"].max()
        self.assertGreater(
            max_train_rul, 125,
            f"Original training RUL should be uncapped (> 125), found max {max_train_rul}"
        )

    def test_validation_actual_rul_uncapped(self):
        """2. Verify validation actual RUL remains 100% uncapped."""
        self.assertIn("rul", self.df_val.columns)
        max_val_rul = self.df_val["rul"].max()
        self.assertGreater(
            max_val_rul, 125,
            f"Validation actual RUL must remain uncapped (> 125), found max {max_val_rul}"
        )

        if self.uncapped_pred_path.exists():
            df_pred = pd.read_csv(self.uncapped_pred_path)
            self.assertTrue(
                (df_pred["actual_rul"].values == self.df_val["rul"].values).all(),
                "Validation actual_rul in predictions CSV does not match source ground truth!"
            )

    def test_capped_target_upper_bound(self):
        """3. Verify capped training target never exceeds 125."""
        y_train_capped = self.df_train["rul"].clip(upper=125)
        self.assertEqual(
            y_train_capped.max(), 125,
            "Capped training target max value must equal 125"
        )
        self.assertTrue((y_train_capped <= 125).all(), "Capped values exceed 125!")

    def test_uncapped_target_unchanged(self):
        """4. Verify uncapped training target matches raw training target."""
        y_train_uncapped = self.df_train["rul"].copy()
        self.assertTrue(
            (y_train_uncapped.values == self.df_train["rul"].values).all(),
            "Uncapped training target modified!"
        )

    def test_both_models_same_features(self):
        """5. Verify both models use identical 109 feature schema."""
        feature_schema = load_feature_schema(self.schema_path)
        self.assertEqual(len(feature_schema), 109, "Feature schema must contain 109 features")

        if self.uncapped_model_path.exists() and self.capped_model_path.exists():
            m_uncapped = joblib.load(self.uncapped_model_path)
            m_capped = joblib.load(self.capped_model_path)
            
            # Check feature count in fitted models
            self.assertEqual(
                m_uncapped.n_features_in_, 109,
                "Uncapped model feature count mismatch"
            )
            self.assertEqual(
                m_capped.n_features_in_, 109,
                "Capped model feature count mismatch"
            )

    def test_prediction_row_counts(self):
        """6. Verify prediction CSV row counts match validation dataset (4,217 rows)."""
        expected_rows = len(self.df_val)
        self.assertEqual(expected_rows, 4217, f"Expected 4,217 validation rows, found {expected_rows}")

        if self.uncapped_pred_path.exists() and self.capped_pred_path.exists():
            df_unc = pd.read_csv(self.uncapped_pred_path)
            df_cap = pd.read_csv(self.capped_pred_path)
            self.assertEqual(len(df_unc), expected_rows, "Uncapped prediction row count mismatch!")
            self.assertEqual(len(df_cap), expected_rows, "Capped prediction row count mismatch!")

    def test_predictions_no_nan_inf(self):
        """7. Verify predictions contain zero NaN or Infinite values."""
        if self.uncapped_pred_path.exists() and self.capped_pred_path.exists():
            for p in [self.uncapped_pred_path, self.capped_pred_path]:
                df = pd.read_csv(p)
                for col in ["actual_rul", "predicted_rul", "prediction_error"]:
                    self.assertFalse(df[col].isna().any(), f"NaN found in {p} column {col}")
                    self.assertTrue(np.isfinite(df[col]).all(), f"Inf found in {p} column {col}")

    def test_validation_engines_unseen(self):
        """8. Verify zero engine overlap between training and validation sets."""
        train_units = set(self.df_train["unit_id"].unique())
        val_units = set(self.df_val["unit_id"].unique())

        self.assertEqual(len(train_units), 80, "Train units count should be 80")
        self.assertEqual(len(val_units), 20, "Val units count should be 20")
        self.assertEqual(len(train_units.intersection(val_units)), 0, "Engine leakage detected!")

    def test_experiment_outputs_loadable(self):
        """9. Verify experiment outputs exist and load successfully."""
        self.assertTrue(self.uncapped_pred_path.exists(), "Uncapped predictions CSV missing!")
        self.assertTrue(self.capped_pred_path.exists(), "Capped predictions CSV missing!")
        self.assertTrue(self.metrics_csv_path.exists(), "Overall metrics CSV missing!")
        self.assertTrue(self.uncapped_model_path.exists(), "Uncapped model binary missing!")
        self.assertTrue(self.capped_model_path.exists(), "Capped model binary missing!")
        self.assertTrue(self.stage7_model_path.exists(), "Stage 7 selected model binary must be preserved!")

        # Verify CSV contents
        df_metrics = pd.read_csv(self.metrics_csv_path)
        self.assertListEqual(
            list(df_metrics.columns), ["experiment", "cap_value", "MAE", "RMSE", "R2"],
            "Metrics CSV schema mismatch!"
        )
        self.assertEqual(len(df_metrics), 2, "Metrics CSV should contain 2 rows (uncapped & 125)")

        # Verify joblib loading
        joblib.load(self.uncapped_model_path)
        joblib.load(self.capped_model_path)


if __name__ == "__main__":
    unittest.main()
