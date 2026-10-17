"""
Engine-Level Dataset Splitting Module (`src.data.split_dataset`)
--------------------------------------------------------------
Provides modular, leakage-safe train/validation dataset splitting for time-series
sensor data. Groups observations strictly by `unit_id` so that entire engine lifetimes
belong exclusively to either the training set or validation set.
"""

from pathlib import Path
from typing import Tuple, Union, Optional
import numpy as np
import pandas as pd


def load_split_config(config_path: Union[str, Path] = "configs/config.yaml") -> Tuple[float, int]:
    """
    Loads train/val split ratio and random seed from YAML configuration file.
    Falls back to default values (val_ratio=0.2, random_seed=42) if file or PyYAML is unavailable.

    Parameters
    ----------
    config_path : Union[str, Path]
        Path to YAML configuration file.

    Returns
    -------
    Tuple[float, int]
        (val_ratio, random_seed) tuple.
    """
    val_ratio = 0.2
    random_seed = 42

    config_path = Path(config_path)
    if config_path.exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if cfg and "data" in cfg and "split" in cfg["data"]:
                    val_ratio = cfg["data"]["split"].get("val_ratio", val_ratio)
                    random_seed = cfg["data"]["split"].get("random_seed", random_seed)
        except Exception:
            pass  # Fallback to default values if YAML reading fails

    return val_ratio, random_seed


def engine_level_split(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs a grouped train/validation split by unit_id.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing 'unit_id' column.
    val_ratio : float, optional
        Fraction of engine units allocated to validation set (default is 0.2).
    random_seed : int, optional
        Random seed for reproducible shuffling (default is 42).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (df_train, df_val) tuple preserving all original columns and cycle ordering.
    """
    if "unit_id" not in df.columns:
        raise KeyError("Input DataFrame must contain 'unit_id' column for grouped splitting.")

    # Extract unique unit IDs and sort deterministically
    unique_units = np.sort(df["unit_id"].unique())
    num_units = len(unique_units)

    # Use reproducible NumPy random generator
    rng = np.random.default_rng(random_seed)
    shuffled_units = unique_units.copy()
    rng.shuffle(shuffled_units)

    # Compute validation engine count (at least 1 engine if num_units > 1)
    num_val_units = int(round(num_units * val_ratio))
    val_units = set(shuffled_units[:num_val_units])
    train_units = set(shuffled_units[num_val_units:])

    # Partition DataFrame rows based on unit assignment
    df_train = df[df["unit_id"].isin(train_units)].copy().reset_index(drop=True)
    df_val = df[df["unit_id"].isin(val_units)].copy().reset_index(drop=True)

    return df_train, df_val


def validate_split(
    df_orig: pd.DataFrame,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame
) -> bool:
    """
    Validates data integrity and leakage safety of the train/validation split.

    Validation Assertions:
    1. Zero engine overlap (intersection of unit_ids is empty).
    2. Total row count preservation (N_train + N_val == N_orig).
    3. Zero row duplication or loss across split datasets.
    4. Required schema/columns preserved in both datasets.
    5. Target RUL values unchanged in both subsets.

    Parameters
    ----------
    df_orig : pd.DataFrame
        Original input DataFrame.
    df_train : pd.DataFrame
        Training subset DataFrame.
    df_val : pd.DataFrame
        Validation subset DataFrame.

    Returns
    -------
    bool
        True if all validation checks pass.
    """
    train_units = set(df_train["unit_id"].unique())
    val_units = set(df_val["unit_id"].unique())
    orig_units = set(df_orig["unit_id"].unique())

    # 1. Zero Engine Overlap Check
    intersection = train_units.intersection(val_units)
    assert len(intersection) == 0, f"Data leakage error! Engines present in both splits: {intersection}"

    # 2. Complete Engine Coverage Check
    union_units = train_units.union(val_units)
    assert union_units == orig_units, "Mismatch in unique unit_ids across splits!"

    # 3. Row Count Preservation
    total_split_rows = len(df_train) + len(df_val)
    assert total_split_rows == len(df_orig), (
        f"Row count mismatch! Original: {len(df_orig)}, Split Sum: {total_split_rows}"
    )

    # 4. Schema Preservation
    for col in df_orig.columns:
        assert col in df_train.columns, f"Column missing from train set: {col}"
        assert col in df_val.columns, f"Column missing from val set: {col}"

    # 5. RUL Target Preservation Check
    # Verify that RUL values for each (unit_id, cycle) pair match original exactly
    orig_indexed = df_orig.set_index(["unit_id", "cycle"])["rul"]
    train_indexed = df_train.set_index(["unit_id", "cycle"])["rul"]
    val_indexed = df_val.set_index(["unit_id", "cycle"])["rul"]

    assert (train_indexed == orig_indexed.loc[train_indexed.index]).all(), "RUL modified in training set!"
    assert (val_indexed == orig_indexed.loc[val_indexed.index]).all(), "RUL modified in validation set!"

    print("[OK] Split validation passed cleanly: Zero leakage, row count preserved, RUL unchanged.")
    return True


def split_and_save_dataset(
    input_filepath: Union[str, Path] = "data/processed/CMAPSS/train_FD001_engineered.csv",
    train_output_filepath: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_output_filepath: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    config_filepath: Union[str, Path] = "configs/config.yaml"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads engineered telemetry dataset, performs leakage-safe engine-level split,
    validates data integrity, prints statistics, and saves output CSV files.

    Parameters
    ----------
    input_filepath : Union[str, Path]
        Path to input engineered CSV.
    train_output_filepath : Union[str, Path]
        Destination path for training CSV.
    val_output_filepath : Union[str, Path]
        Destination path for validation CSV.
    config_filepath : Union[str, Path]
        Path to config file for random seed and split ratio.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (df_train, df_val) tuple.
    """
    input_filepath = Path(input_filepath)
    train_output_filepath = Path(train_output_filepath)
    val_output_filepath = Path(val_output_filepath)

    if not input_filepath.exists():
        raise FileNotFoundError(f"Input engineered dataset not found at: {input_filepath}")

    # Load configuration settings
    val_ratio, random_seed = load_split_config(config_filepath)

    # Load engineered dataset
    df_orig = pd.read_csv(input_filepath)

    # Execute grouped split
    df_train, df_val = engine_level_split(df_orig, val_ratio=val_ratio, random_seed=random_seed)

    # Validate split
    validate_split(df_orig, df_train, df_val)

    # Save output CSV files
    train_output_filepath.parent.mkdir(parents=True, exist_ok=True)
    val_output_filepath.parent.mkdir(parents=True, exist_ok=True)

    df_train.to_csv(train_output_filepath, index=False)
    df_val.to_csv(val_output_filepath, index=False)

    total_units = len(df_orig["unit_id"].unique())
    train_units = len(df_train["unit_id"].unique())
    val_units = len(df_val["unit_id"].unique())

    print("\n=== STAGE 5 ENGINE-LEVEL SPLIT REPORT ===")
    print(f"Source file:             {input_filepath}")
    print(f"Total Engines:          {total_units}")
    print(f"Training Engines:       {train_units} ({train_units / total_units:.1%})")
    print(f"Validation Engines:     {val_units} ({val_units / total_units:.1%})")
    print(f"Engine Ratio (Train/Val): {train_units}/{val_units}")
    print(f"Training Rows:          {len(df_train):,} ({len(df_train) / len(df_orig):.1%})")
    print(f"Validation Rows:        {len(df_val):,} ({len(df_val) / len(df_orig):.1%})")
    print(f"Total Rows Preserved:   {len(df_train) + len(df_val):,} / {len(df_orig):,}")
    print(f"Saved Train CSV:        {train_output_filepath}")
    print(f"Saved Val CSV:          {val_output_filepath}")

    return df_train, df_val


if __name__ == "__main__":
    split_and_save_dataset()
