"""
Dataset Preprocessing & RUL Target Generation Module (`src.data.make_dataset`)
-----------------------------------------------------------------------------
Provides reusable functions for loading raw NASA C-MAPSS turbofan engine
telemetry data and engineering Remaining Useful Life (RUL) target labels.
"""

from pathlib import Path
import pandas as pd


# Explicit 26-column schema defined by NASA C-MAPSS dataset documentation
COLUMN_NAMES = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
] + [f"s_{i}" for i in range(1, 22)]


def load_raw_cmapss_data(filepath: Path) -> pd.DataFrame:
    """
    Loads raw C-MAPSS text telemetry data into a pandas DataFrame.

    Parameters
    ----------
    filepath : Path
        Path to raw space-delimited text file (e.g. data/raw/CMAPSS/train_FD001.txt).

    Returns
    -------
    pd.DataFrame
        DataFrame with 26 standardized columns.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Raw dataset file not found at: {filepath}")

    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )
    return df


def calculate_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates Remaining Useful Life (RUL) target labels for each engine unit.

    For run-to-failure training data:
        max_cycle = max observed operational cycle for unit_id
        RUL = max_cycle - current_cycle

    Parameters
    ----------
    df : pd.DataFrame
        Raw telemetry DataFrame containing 'unit_id' and 'cycle'.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'rul' column appended.
    """
    df_out = df.copy()

    # Calculate maximum cycle per unit_id
    max_cycles = df_out.groupby("unit_id")["cycle"].transform("max")

    # RUL calculation: max_cycle_for_unit - current_cycle
    df_out["rul"] = max_cycles - df_out["cycle"]

    # --- Data Integrity Assertions ---
    # 1. Verify RUL is non-negative across all rows
    assert (df_out["rul"] >= 0).all(), "Error: Found negative RUL values!"

    # 2. Verify that final cycle of every engine unit has RUL == 0
    max_cycle_rows = df_out.loc[df_out["cycle"] == max_cycles]
    assert (max_cycle_rows["rul"] == 0).all(), "Error: Final cycle RUL is not 0 for all units!"

    # 3. Verify unit_id and cycle schema preservation
    assert df_out["unit_id"].equals(df["unit_id"]), "Error: unit_id values modified!"
    assert df_out["cycle"].equals(df["cycle"]), "Error: cycle values modified!"

    return df_out


def process_and_save_rul_dataset(
    input_filepath: Path,
    output_filepath: Path
) -> pd.DataFrame:
    """
    Loads raw C-MAPSS data, computes RUL labels, validates target logic,
    and exports processed dataset to CSV.

    Parameters
    ----------
    input_filepath : Path
        Path to raw dataset file.
    output_filepath : Path
        Destination path for processed CSV file.

    Returns
    -------
    pd.DataFrame
        Processed DataFrame with RUL labels.
    """
    input_filepath = Path(input_filepath)
    output_filepath = Path(output_filepath)

    # Load raw data
    df_raw = load_raw_cmapss_data(input_filepath)

    # Compute RUL labels
    df_labeled = calculate_rul(df_raw)

    # Create destination output directory if needed
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    # Save processed CSV dataset (preserving index=False for clean CSV)
    df_labeled.to_csv(output_filepath, index=False)
    print(f"Successfully processed dataset saved to: {output_filepath}")

    return df_labeled
