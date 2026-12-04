"""
Time-Series Feature Engineering Module (`src.features.engineering`)
------------------------------------------------------------------
Provides reusable, causal feature engineering transformations for NASA C-MAPSS
turbofan engine sensor telemetry. Computes rolling statistics, first-order
differences, and rolling trend/slope metrics strictly per `unit_id` without
future data leakage.
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import pandas as pd


# Default 14 active degradation sensors selected from EDA for initial feature engineering
DEFAULT_SENSOR_COLUMNS: List[str] = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9",
    "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"
]

# Excluded sensors due to low dataset variance in FD001 (std < 0.01)
EXCLUDED_SENSOR_COLUMNS: List[str] = [
    "s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"
]


def load_rul_dataset(filepath: Union[str, Path]) -> pd.DataFrame:
    """
    Loads processed C-MAPSS dataset containing RUL target labels.

    Parameters
    ----------
    filepath : Union[str, Path]
        Path to processed CSV file (e.g. data/processed/CMAPSS/train_FD001_with_rul.csv).

    Returns
    -------
    pd.DataFrame
        DataFrame containing operational telemetry and RUL target labels.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Processed RUL dataset not found at: {filepath}")

    df = pd.read_csv(filepath)
    return df


def _calc_causal_slope(arr: np.ndarray) -> float:
    """
    Computes linear regression slope over a 1D array of windowed observations.

    Parameters
    ----------
    arr : np.ndarray
        Windowed array of sensor values.

    Returns
    -------
    float
        Linear slope m from y = m*x + c. Returns 0.0 if window size < 2 or zero variance.
    """
    n = len(arr)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_dev = x - (n - 1) / 2.0
    num = np.dot(x_dev, arr - np.mean(arr))
    den = np.dot(x_dev, x_dev)
    if den == 0.0:
        return 0.0
    return num / den


def add_causal_rolling_features(
    df: pd.DataFrame,
    sensor_columns: List[str],
    window_size: int = 10
) -> pd.DataFrame:
    """
    Computes causal rolling statistics (mean, std, rms, kurtosis) per unit_id.

    Parameters
    ----------
    df : pd.DataFrame
        Telemetry DataFrame containing 'unit_id' and 'cycle'.
    sensor_columns : List[str]
        List of sensor column names to engineer features for.
    window_size : int, optional
        Sliding window size (default is 10).

    Returns
    -------
    pd.DataFrame
        DataFrame with new rolling feature columns appended.
    """
    df_out = df.copy()

    # Ensure dataset is explicitly sorted by unit_id and cycle for strict causality
    df_out = df_out.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)

    grouped = df_out.groupby("unit_id")

    for col in sensor_columns:
        # 1. Rolling Mean (closed='right', center=False)
        mean_col = f"{col}_mean_{window_size}"
        df_out[mean_col] = (
            grouped[col]
            .transform(lambda s: s.rolling(window_size, min_periods=1, center=False).mean())
        )

        # 2. Rolling Std (closed='right', center=False)
        # Single observation window N=1 produces NaN std; fill with 0.0 (zero variance)
        std_col = f"{col}_std_{window_size}"
        df_out[std_col] = (
            grouped[col]
            .transform(lambda s: s.rolling(window_size, min_periods=1, center=False).std())
            .fillna(0.0)
        )

        # 3. Rolling RMS (Root Mean Square: sqrt(mean(s^2)))
        rms_col = f"{col}_rms_{window_size}"
        df_out[rms_col] = np.sqrt(
            grouped[col]
            .transform(lambda s: (s ** 2).rolling(window_size, min_periods=1, center=False).mean())
        )

        # 4. Rolling Kurtosis (closed='right', center=False)
        # N < 4 produces NaN kurtosis in sample formula; fill with 0.0.
        # A constant window has undefined kurtosis; pandas versions disagree
        # (rolling().kurt() returns -3.0 in pandas>=3, Series.kurt() returns 0.0),
        # so it is pinned to 0.0 here and in the real-time engine for parity.
        kurt_col = f"{col}_kurt_{window_size}"
        rolling_kurt = (
            grouped[col]
            .transform(lambda s: s.rolling(window_size, min_periods=1, center=False).kurt())
            .fillna(0.0)
        )
        rolling_range = grouped[col].transform(
            lambda s: s.rolling(window_size, min_periods=1, center=False).max()
            - s.rolling(window_size, min_periods=1, center=False).min()
        )
        df_out[kurt_col] = rolling_kurt.where(rolling_range > 0, 0.0)

    return df_out


def add_difference_features(
    df: pd.DataFrame,
    sensor_columns: List[str]
) -> pd.DataFrame:
    """
    Computes first-order causal differences (s(t) - s(t-1)) per unit_id.

    Parameters
    ----------
    df : pd.DataFrame
        Telemetry DataFrame containing 'unit_id' and 'cycle'.
    sensor_columns : List[str]
        List of sensor column names.

    Returns
    -------
    pd.DataFrame
        DataFrame with new difference feature columns appended.
    """
    df_out = df.copy()

    # Ensure dataset is explicitly sorted by unit_id and cycle
    df_out = df_out.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)

    grouped = df_out.groupby("unit_id")

    for col in sensor_columns:
        diff_col = f"{col}_diff"
        # Cycle 1 has no previous observation; first-order diff produces NaN. Fill with 0.0.
        df_out[diff_col] = grouped[col].diff().fillna(0.0)

    return df_out


def add_trend_features(
    df: pd.DataFrame,
    sensor_columns: List[str],
    window_size: int = 10
) -> pd.DataFrame:
    """
    Computes causal linear regression slope/trend over a rolling window per unit_id.

    Parameters
    ----------
    df : pd.DataFrame
        Telemetry DataFrame containing 'unit_id' and 'cycle'.
    sensor_columns : List[str]
        List of sensor column names.
    window_size : int, optional
        Sliding window size (default is 10).

    Returns
    -------
    pd.DataFrame
        DataFrame with new trend feature columns appended.
    """
    df_out = df.copy()

    # Ensure dataset is explicitly sorted by unit_id and cycle
    df_out = df_out.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)

    grouped = df_out.groupby("unit_id")

    for col in sensor_columns:
        trend_col = f"{col}_trend_{window_size}"
        df_out[trend_col] = (
            grouped[col]
            .transform(
                lambda s: s.rolling(window_size, min_periods=1, center=False)
                .apply(_calc_causal_slope, raw=True)
            )
            .fillna(0.0)
        )

    return df_out


def create_engineered_dataset(
    input_filepath: Union[str, Path],
    output_filepath: Union[str, Path],
    sensor_columns: Optional[List[str]] = None,
    window_size: int = 10
) -> pd.DataFrame:
    """
    Loads processed RUL dataset, applies causal feature engineering transformations
    (rolling stats, differences, trend slopes), validates output integrity, and saves CSV.

    Parameters
    ----------
    input_filepath : Union[str, Path]
        Path to input dataset (e.g. data/processed/CMAPSS/train_FD001_with_rul.csv).
    output_filepath : Union[str, Path]
        Path to output dataset destination (e.g. data/processed/CMAPSS/train_FD001_engineered.csv).
    sensor_columns : Optional[List[str]], optional
        Sensors to engineer features for. Defaults to DEFAULT_SENSOR_COLUMNS.
    window_size : int, optional
        Sliding window size (default is 10).

    Returns
    -------
    pd.DataFrame
        Engineered DataFrame containing raw features, RUL target, and time-series metrics.
    """
    input_filepath = Path(input_filepath)
    output_filepath = Path(output_filepath)

    if sensor_columns is None:
        sensor_columns = DEFAULT_SENSOR_COLUMNS

    # 1. Load source dataset
    df_raw = load_rul_dataset(input_filepath)

    # 2. Sort explicitly by unit_id and cycle
    df_base = df_raw.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)

    # 3. Add causal rolling features (mean, std, rms, kurtosis)
    df_engineered = add_causal_rolling_features(df_base, sensor_columns, window_size=window_size)

    # 4. Add difference features (diff)
    df_engineered = add_difference_features(df_engineered, sensor_columns)

    # 5. Add trend features (linear slope over window)
    df_engineered = add_trend_features(df_engineered, sensor_columns, window_size=window_size)

    # 6. Validate output against input source dataset
    validate_engineered_dataset(df_raw, df_engineered, window_size=window_size)

    # 7. Save engineered CSV
    output_filepath.parent.mkdir(parents=True, exist_ok=True)
    df_engineered.to_csv(output_filepath, index=False)
    print(f"Successfully saved engineered dataset to: {output_filepath}")

    return df_engineered


def validate_engineered_dataset(
    original_df: pd.DataFrame,
    engineered_df: pd.DataFrame,
    window_size: int = 10
) -> bool:
    """
    Performs rigorous automated validation checks on the engineered dataset.

    Checks:
    - Dynamic row count matching source dataset exactly.
    - Grouping by unit_id preserved and cycles strictly increasing.
    - Original RUL target values unchanged.
    - Zero NaN values across all engineered features.
    - Causality check (no cross-unit rolling leakage).

    Parameters
    ----------
    original_df : pd.DataFrame
        Source DataFrame before feature engineering.
    engineered_df : pd.DataFrame
        Transformed DataFrame after feature engineering.
    window_size : int, optional
        Window size used in calculations.

    Returns
    -------
    bool
        True if all validation assertions pass.
    """
    # 1. Dynamic Row Count Match
    assert len(engineered_df) == len(original_df), (
        f"Row count mismatch! Original: {len(original_df)}, Engineered: {len(engineered_df)}"
    )

    # 2. Cycle Ordering & Unit Integrity
    orig_sorted = original_df.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)
    assert engineered_df["unit_id"].equals(orig_sorted["unit_id"]), "unit_id order mismatch!"
    assert engineered_df["cycle"].equals(orig_sorted["cycle"]), "cycle order mismatch!"

    # Verify cycle strictly increases within each unit_id
    cycle_diffs = engineered_df.groupby("unit_id")["cycle"].diff().dropna()
    assert (cycle_diffs == 1).all(), "Cycles are not strictly sequential (+1) within units!"

    # 3. Target Preservation
    assert engineered_df["rul"].equals(orig_sorted["rul"]), "Error: RUL target column was modified!"

    # 4. Original Columns Preservation
    for col in original_df.columns:
        assert col in engineered_df.columns, f"Original column missing: {col}"
        assert (engineered_df[col] == orig_sorted[col]).all(), f"Original column modified: {col}"

    # 5. Zero NaNs Check
    null_counts = engineered_df.isnull().sum()
    assert null_counts.sum() == 0, f"Found NaN values in engineered dataset!\n{null_counts[null_counts > 0]}"

    # 6. Causality / Cross-Unit Leakage Validation Check
    # Verify that unit boundary (cycle 1 of unit N+1) diff feature is 0.0 (not unit N's last cycle)
    unit_start_rows = engineered_df[engineered_df["cycle"] == 1]
    for col in DEFAULT_SENSOR_COLUMNS:
        diff_col = f"{col}_diff"
        if diff_col in engineered_df.columns:
            assert (unit_start_rows[diff_col] == 0.0).all(), (
                f"Causality leak detected in {diff_col}! First cycle of units contains non-zero diff from previous unit."
            )

    print("[OK] All validation checks passed successfully!")
    return True
