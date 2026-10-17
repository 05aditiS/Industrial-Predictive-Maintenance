"""
Unit Tests for XGBoost Model Training and Model Comparison (`tests.test_xgboost_model`)
-------------------------------------------------------------------------------------
Automated test suite verifying target/id column exclusion, 109-feature schema consistency,
prediction row count alignment, non-null prediction values, unseen validation engine separation,
joblib model loading, and model comparison selection logic.
"""

from pathlib import Path
import unittest
import joblib
import numpy as np
import pandas as pd

from src.models.xgboost_model import (
    load_xgboost_config,
    load_feature_schema,
    train_xgboost_model,
    save_xgboost_artifacts,
    generate_xgboost_validation_predictions,
)
from src.models.compare_models import (
    load_validation_predictions,
    compare_model_performance,
)

TRAIN_PATH = Path("data/processed/CMAPSS/train_engineered_train.csv")
VAL_PATH = Path("data/processed/CMAPSS/train_engineered_val.csv")
SCHEMA_PATH = Path("models/rul_feature_schema.json")
XGB_MODEL_PATH = Path("models/rul_xgboost.joblib")


class TestXGBoostModel(unittest.TestCase):
    """Test suite for Stage 7 XGBoost RUL modeling and model comparison."""

    @classmethod
    def setUpClass(cls):
        """Load actual processed datasets or generate synthetic fallbacks."""
        if TRAIN_PATH.exists() and VAL_PATH.exists() and SCHEMA_PATH.exists():
            cls.df_train = pd.read_csv(TRAIN_PATH)
            cls.df_val = pd.read_csv(VAL_PATH)
            cls.feature_schema = load_feature_schema(SCHEMA_PATH)
        else:
            # Synthetic fallbacks for isolated test environments
            feature_cols = [f"feat_{i}" for i in range(1, 110)]
            cls.feature_schema = feature_cols

            train_rows = []
            for u in range(1, 9):
                for c in range(1, 21):
                    row = {"unit_id": u, "cycle": c, "rul": 20 - c}
                    for f in feature_cols:
                        row[f] = np.random.randn()
                    train_rows.append(row)

            val_rows = []
            for u in range(9, 11):
                for c in range(1, 21):
                    row = {"unit_id": u, "cycle": c, "rul": 20 - c}
                    for f in feature_cols:
                        row[f] = np.random.randn()
                    val_rows.append(row)

            cls.df_train = pd.DataFrame(train_rows)
            cls.df_val = pd.DataFrame(val_rows)

    def test_feature_schema_length_and_exclusions(self):
        """Verifies feature schema has exactly 109 features and excludes 'rul' and 'unit_id'."""
        self.assertEqual(len(self.feature_schema), 109, f"Expected 109 features, got {len(self.feature_schema)}")
        self.assertNotIn("rul", self.feature_schema)
        self.assertNotIn("unit_id", self.feature_schema)

    def test_xgboost_training_and_predictions(self):
        """Verifies XGBoost training, prediction row count alignment, and absence of NaNs/Infs."""
        X_train = self.df_train[self.feature_schema]
        y_train = self.df_train["rul"]

        params = {
            "n_estimators": 10,
            "max_depth": 3,
            "learning_rate": 0.1,
            "random_state": 42,
            "n_jobs": -1
        }
        model = train_xgboost_model(X_train, y_train, params=params)

        temp_pred_path = Path("tests/temp_val_preds_xgb.csv")
        pred_df = generate_xgboost_validation_predictions(
            model, self.df_val, self.feature_schema, output_filepath=temp_pred_path
        )

        self.assertEqual(len(pred_df), len(self.df_val))
        self.assertFalse(pred_df["predicted_rul"].isnull().any())
        self.assertTrue(np.isfinite(pred_df["predicted_rul"]).all())

        if temp_pred_path.exists():
            temp_pred_path.unlink()

    def test_unseen_validation_engines(self):
        """Verifies validation unit_id values are strictly unseen during training."""
        train_units = set(self.df_train["unit_id"].unique())
        val_units = set(self.df_val["unit_id"].unique())
        intersection = train_units.intersection(val_units)
        self.assertEqual(len(intersection), 0, f"Engine leakage detected: {intersection}")

    def test_joblib_model_loading(self):
        """Verifies that saved XGBoost joblib model binary can be reloaded and perform inference."""
        if XGB_MODEL_PATH.exists():
            model = joblib.load(XGB_MODEL_PATH)
            X_val = self.df_val[self.feature_schema]
            preds = model.predict(X_val)
            self.assertEqual(len(preds), len(self.df_val))
            self.assertFalse(np.isnan(preds).any())

    def test_model_comparison_logic(self):
        """Verifies comparison metrics calculation and programmatically correct winner selection."""
        # Synthetic prediction DataFrames
        actuals = np.array([100.0, 80.0, 60.0, 40.0, 20.0])
        rf_preds = pd.DataFrame({"actual_rul": actuals, "predicted_rul": actuals + np.array([5, 5, 5, 5, 5])})
        xgb_preds = pd.DataFrame({"actual_rul": actuals, "predicted_rul": actuals + np.array([2, 2, 2, 2, 2])})

        comp_dict = compare_model_performance(rf_preds, xgb_preds)

        self.assertEqual(comp_dict["comparison"]["winner"], "XGBoost")
        self.assertTrue(comp_dict["xgboost"]["is_winner"])
        self.assertFalse(comp_dict["random_forest"]["is_winner"])
        self.assertGreater(comp_dict["comparison"]["mae_pct_improvement"], 0)


if __name__ == "__main__":
    unittest.main()
