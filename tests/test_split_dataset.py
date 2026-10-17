"""
Unit Tests for Engine-Level Dataset Splitting (`tests.test_split_dataset`)
-------------------------------------------------------------------------
Automated test suite verifying zero data leakage, row count preservation,
schema column preservation, and deterministic reproducibility.
"""

from pathlib import Path
import unittest
import pandas as pd

from src.data.split_dataset import (
    engine_level_split,
    validate_split,
    load_split_config,
)

ENGINEERED_DATASET_PATH = Path("data/processed/CMAPSS/train_FD001_engineered.csv")


def get_sample_df() -> pd.DataFrame:
    """Loads engineered dataset, or generates synthetic telemetry if file missing."""
    if ENGINEERED_DATASET_PATH.exists():
        return pd.read_csv(ENGINEERED_DATASET_PATH)

    rows = []
    for unit in range(1, 11):
        for cycle in range(1, 21):
            rows.append({
                "unit_id": unit,
                "cycle": cycle,
                "setting_1": 0.0,
                "s_2": 640.0 + cycle * 0.1,
                "s_2_mean_10": 640.0,
                "rul": 20 - cycle
            })
    return pd.DataFrame(rows)


class TestEngineLevelSplit(unittest.TestCase):
    """Test suite for engine_level_split function."""

    def setUp(self):
        self.df = get_sample_df()

    def test_no_engine_overlap(self):
        """Verifies that no unit_id is present in both train and validation splits."""
        df_train, df_val = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        train_units = set(df_train["unit_id"].unique())
        val_units = set(df_val["unit_id"].unique())
        overlap = train_units.intersection(val_units)
        self.assertEqual(len(overlap), 0, f"Found engine overlap between splits: {overlap}")

    def test_row_count_preservation(self):
        """Verifies that total row count across train and validation matches source DataFrame exactly."""
        df_train, df_val = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        total_rows = len(df_train) + len(df_val)
        self.assertEqual(total_rows, len(self.df), f"Row count mismatch! Source: {len(self.df)}, Split sum: {total_rows}")

    def test_required_columns(self):
        """Verifies that all columns in the original dataset exist in both train and val subsets."""
        df_train, df_val = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        for col in self.df.columns:
            self.assertIn(col, df_train.columns)
            self.assertIn(col, df_val.columns)

    def test_reproducibility(self):
        """Verifies that split results are completely deterministic when using the same random seed."""
        df_train1, df_val1 = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        df_train2, df_val2 = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        pd.testing.assert_frame_equal(df_train1, df_train2)
        pd.testing.assert_frame_equal(df_val1, df_val2)

    def test_validate_split_function(self):
        """Verifies that the automated validate_split assertion helper passes cleanly."""
        df_train, df_val = engine_level_split(self.df, val_ratio=0.2, random_seed=42)
        self.assertTrue(validate_split(self.df, df_train, df_val))


if __name__ == "__main__":
    unittest.main()
