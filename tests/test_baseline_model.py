"""
Unit Tests for Baseline Model Training (`tests.test_baseline_model`)
-------------------------------------------------------------------
Automated test suite verifying target/id column exclusion, feature schema
consistency, prediction row count alignment, non-null prediction values,
and unseen validation engine separation.
"""

from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src.models.baseline_model import (
    load_train_val_datasets,
    prepare_features_and_target,
    train_baseline_random_forest,
    generate_validation_predictions,
)
from src.models.evaluate import calculate_regression_metrics

TRAIN_PATH = Path("data/processed/CMAPSS/train_engineered_train.csv")
VAL_PATH = Path("data/processed/CMAPSS/train_engineered_val.csv")


class TestBaselineModel(unittest.TestCase):
    """Test suite for Stage 6 baseline RUL modeling pipeline."""

    @classmethod
    def setUpClass(cls):
        """Load actual processed datasets or generate synthetic fallbacks."""
        if TRAIN_PATH.exists() and VAL_PATH.exists():
            cls.df_train = pd.read_csv(TRAIN_PATH)
            cls.df_val = pd.read_csv(VAL_PATH)
        else:
            # Synthetic fallbacks for isolated test environments
            train_rows = []
            for u in range(1, 9):
                for c in range(1, 21):
                    train_rows.append({"unit_id": u, "cycle": c, "s_2": 640.0 + c*0.1, "rul": 20 - c})
            val_rows = []
            for u in range(9, 11):
                for c in range(1, 21):
                    val_rows.append({"unit_id": u, "cycle": c, "s_2": 640.0 + c*0.1, "rul": 20 - c})
            cls.df_train = pd.DataFrame(train_rows)
            cls.df_val = pd.DataFrame(val_rows)

    def test_feature_target_exclusion(self):
        """Verifies that 'rul' target and 'unit_id' identifier are strictly excluded from features."""
        X_train, y_train, X_val, y_val, feature_names = prepare_features_and_target(
            self.df_train, self.df_val
        )
        self.assertNotIn("rul", X_train.columns)
        self.assertNotIn("rul", X_val.columns)
        self.assertNotIn("unit_id", X_train.columns)
        self.assertNotIn("unit_id", X_val.columns)
        self.assertNotIn("rul", feature_names)
        self.assertNotIn("unit_id", feature_names)

    def test_schema_consistency(self):
        """Verifies feature schema consistency between train and validation sets."""
        X_train, y_train, X_val, y_val, feature_names = prepare_features_and_target(
            self.df_train, self.df_val
        )
        self.assertListEqual(list(X_train.columns), list(X_val.columns))
        self.assertListEqual(list(X_train.columns), feature_names)

    def test_prediction_count_and_nulls(self):
        """Verifies prediction row count equality and absence of NaN/Inf values."""
        X_train, y_train, X_val, y_val, feature_names = prepare_features_and_target(
            self.df_train, self.df_val
        )
        params = {"n_estimators": 5, "max_depth": 5, "random_state": 42, "n_jobs": -1}
        model = train_baseline_random_forest(X_train, y_train, params=params)

        pred_df = generate_validation_predictions(
            model, self.df_val, feature_names, output_filepath=Path("tests/temp_val_preds.csv")
        )

        self.assertEqual(len(pred_df), len(self.df_val))
        self.assertFalse(pred_df["predicted_rul"].isnull().any())
        self.assertTrue(np.isfinite(pred_df["predicted_rul"]).all())

        # Clean up temporary test prediction file if created
        temp_file = Path("tests/temp_val_preds.csv")
        if temp_file.exists():
            temp_file.unlink()

    def test_unseen_validation_engines(self):
        """Verifies that validation unit_id values are strictly unseen during model training."""
        train_units = set(self.df_train["unit_id"].unique())
        val_units = set(self.df_val["unit_id"].unique())
        intersection = train_units.intersection(val_units)
        self.assertEqual(len(intersection), 0, f"Leakage! Validation engines seen in training: {intersection}")

    def test_metrics_calculation(self):
        """Verifies that MAE, RMSE, and R2 metrics calculate valid numeric values."""
        y_true = np.array([100.0, 50.0, 10.0])
        y_pred = np.array([95.0, 52.0, 8.0])
        metrics = calculate_regression_metrics(y_true, y_pred)

        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("r2", metrics)
        self.assertGreaterEqual(metrics["r2"], -1.0)


if __name__ == "__main__":
    unittest.main()
