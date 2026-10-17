"""
Evaluation and Visualization Module (`src.models.evaluate`)
-----------------------------------------------------------
Provides functions for computing regression metrics (MAE, RMSE, R²)
and generating publication-quality validation plots.
"""

from pathlib import Path
from typing import Dict, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    """
    Computes standard regression evaluation metrics (MAE, RMSE, R²).

    Parameters
    ----------
    y_true : Union[np.ndarray, pd.Series]
        Ground truth target values (actual RUL).
    y_pred : Union[np.ndarray, pd.Series]
        Model predicted target values.

    Returns
    -------
    Dict[str, float]
        Dictionary containing 'mae', 'rmse', and 'r2'.
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }


def generate_evaluation_plots(
    val_predictions_df: pd.DataFrame,
    output_dir: Union[str, Path] = "docs/figures"
) -> Dict[str, Path]:
    """
    Generates and saves 3 evaluation figures for validation set predictions:
    1. Actual vs Predicted RUL (scatter plot with y=x identity line)
    2. Prediction Error Distribution (histogram / error residual distribution)
    3. Prediction Error vs Actual RUL (residual analysis plot)

    Parameters
    ----------
    val_predictions_df : pd.DataFrame
        DataFrame containing 'actual_rul', 'predicted_rul', and 'prediction_error'.
    output_dir : Union[str, Path]
        Directory path to save PNG figures.

    Returns
    -------
    Dict[str, Path]
        Dictionary mapping plot names to saved file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = val_predictions_df["actual_rul"]
    y_pred = val_predictions_df["predicted_rul"]
    errors = val_predictions_df["prediction_error"]

    saved_files = {}

    # Set clean visualization style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Actual vs Predicted RUL Plot
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.scatter(y_true, y_pred, alpha=0.4, color="#1f77b4", edgecolors="none", s=20)
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Ideal Prediction (y = x)")
    ax1.set_xlabel("Actual Remaining Useful Life (RUL)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Predicted Remaining Useful Life (RUL)", fontsize=11, fontweight="bold")
    ax1.set_title("Actual vs. Predicted RUL (Validation Set)", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)
    fig1.tight_layout()
    plot1_path = output_dir / "actual_vs_predicted_rul.png"
    fig1.savefig(plot1_path, dpi=300)
    plt.close(fig1)
    saved_files["actual_vs_predicted"] = plot1_path

    # 2. Prediction Error Distribution Plot
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.hist(errors, bins=50, color="#2ca02c", edgecolor="black", alpha=0.7, density=True)
    ax2.axvline(0, color="red", linestyle="--", linewidth=2, label="Zero Error Baseline")
    ax2.set_xlabel("Prediction Error (Actual RUL - Predicted RUL)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax2.set_title("Validation Prediction Error Distribution", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.5)
    fig2.tight_layout()
    plot2_path = output_dir / "prediction_error_distribution.png"
    fig2.savefig(plot2_path, dpi=300)
    plt.close(fig2)
    saved_files["error_distribution"] = plot2_path

    # 3. Prediction Error vs Actual RUL Plot
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    ax3.scatter(y_true, errors, alpha=0.4, color="#ff7f0e", edgecolors="none", s=20)
    ax3.axhline(0, color="red", linestyle="--", linewidth=2, label="Zero Error Line")
    ax3.set_xlabel("Actual Remaining Useful Life (RUL)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Prediction Error (Actual RUL - Predicted RUL)", fontsize=11, fontweight="bold")
    ax3.set_title("Prediction Error vs. Actual RUL", fontsize=13, fontweight="bold")
    ax3.legend(loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.5)
    fig3.tight_layout()
    plot3_path = output_dir / "prediction_error_vs_actual_rul.png"
    fig3.savefig(plot3_path, dpi=300)
    plt.close(fig3)
    saved_files["error_vs_actual"] = plot3_path

    print(f"[OK] Saved 3 evaluation plots to: {output_dir}")
    return saved_files
