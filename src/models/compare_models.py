"""
Model Comparison Module (`src.models.compare_models`)
------------------------------------------------------
Compares Random Forest baseline vs. XGBoost regression models on unseen validation engines.
Evaluates MAE (primary metric), RMSE (secondary/tie-breaker), and R² score.
Exports comparison table to `docs/model_comparison.csv` and visualization to `docs/figures/model_comparison.png`.
"""

import sys
from pathlib import Path
from typing import Dict, Tuple, Union

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.evaluate import calculate_regression_metrics


def load_validation_predictions(
    rf_pred_path: Union[str, Path] = "data/processed/CMAPSS/validation_predictions.csv",
    xgb_pred_path: Union[str, Path] = "data/processed/CMAPSS/validation_predictions_xgboost.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads validation predictions for Random Forest and XGBoost models.

    Parameters
    ----------
    rf_pred_path : Union[str, Path]
        Path to Random Forest validation predictions CSV.
    xgb_pred_path : Union[str, Path]
        Path to XGBoost validation predictions CSV.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (df_rf_preds, df_xgb_preds)
    """
    rf_path = Path(rf_pred_path)
    xgb_path = Path(xgb_pred_path)

    if not rf_path.exists():
        raise FileNotFoundError(f"Random Forest prediction file not found at: {rf_path}")
    if not xgb_path.exists():
        raise FileNotFoundError(f"XGBoost prediction file not found at: {xgb_path}")

    df_rf = pd.read_csv(rf_path)
    df_xgb = pd.read_csv(xgb_path)

    # Sanity checks
    assert len(df_rf) == len(df_xgb), (
        f"Validation row count mismatch between RF ({len(df_rf)}) and XGBoost ({len(df_xgb)})!"
    )
    assert (df_rf["actual_rul"].values == df_xgb["actual_rul"].values).all(), (
        "Ground truth actual_rul values mismatch between prediction files!"
    )

    return df_rf, df_xgb


def compare_model_performance(
    df_rf: pd.DataFrame,
    df_xgb: pd.DataFrame
) -> Dict:
    """
    Computes regression metrics for both models and determines winning model based on:
    1. Primary Metric: MAE (lower is better)
    2. Secondary Metric / Tie-breaker: RMSE (lower is better)
    3. Additional Metric: R² (higher is better)

    Parameters
    ----------
    df_rf : pd.DataFrame
        Random Forest validation predictions.
    df_xgb : pd.DataFrame
        XGBoost validation predictions.

    Returns
    -------
    Dict
        Detailed metrics comparison dictionary.
    """
    rf_metrics = calculate_regression_metrics(df_rf["actual_rul"], df_rf["predicted_rul"])
    xgb_metrics = calculate_regression_metrics(df_xgb["actual_rul"], df_xgb["predicted_rul"])

    rf_mae, rf_rmse, rf_r2 = rf_metrics["mae"], rf_metrics["rmse"], rf_metrics["r2"]
    xgb_mae, xgb_rmse, xgb_r2 = xgb_metrics["mae"], xgb_metrics["rmse"], xgb_metrics["r2"]

    # Model Selection Logic (MAE primary, RMSE secondary)
    if xgb_mae < rf_mae:
        winner = "XGBoost"
    elif rf_mae < xgb_mae:
        winner = "Random Forest"
    else:
        # Tie-breaker on RMSE
        if xgb_rmse < rf_rmse:
            winner = "XGBoost"
        elif rf_rmse < xgb_rmse:
            winner = "Random Forest"
        else:
            winner = "Tie"

    # Relative improvements (XGBoost relative to Baseline Random Forest)
    mae_diff = rf_mae - xgb_mae
    mae_pct_improvement = (mae_diff / rf_mae) * 100.0

    rmse_diff = rf_rmse - xgb_rmse
    rmse_pct_improvement = (rmse_diff / rf_rmse) * 100.0

    r2_diff = xgb_r2 - rf_r2

    return {
        "random_forest": {
            "model_name": "Random Forest Baseline",
            "mae": rf_mae,
            "rmse": rf_rmse,
            "r2": rf_r2,
            "num_features": 109,
            "training_engines": 80,
            "validation_engines": 20,
            "validation_rows": len(df_rf),
            "is_winner": winner == "Random Forest"
        },
        "xgboost": {
            "model_name": "XGBoost Regressor",
            "mae": xgb_mae,
            "rmse": xgb_rmse,
            "r2": xgb_r2,
            "num_features": 109,
            "training_engines": 80,
            "validation_engines": 20,
            "validation_rows": len(df_xgb),
            "is_winner": winner == "XGBoost"
        },
        "comparison": {
            "winner": winner,
            "mae_reduction_cycles": mae_diff,
            "mae_pct_improvement": mae_pct_improvement,
            "rmse_reduction_cycles": rmse_diff,
            "rmse_pct_improvement": rmse_pct_improvement,
            "r2_score_increase": r2_diff
        }
    }


def export_comparison_csv(
    comparison_dict: Dict,
    output_filepath: Union[str, Path] = "docs/model_comparison.csv"
) -> Path:
    """
    Exports structured model comparison results to CSV file.

    Parameters
    ----------
    comparison_dict : Dict
        Dictionary from `compare_model_performance`.
    output_filepath : Union[str, Path]
        Target CSV file path.

    Returns
    -------
    Path
        Path to saved CSV artifact.
    """
    output_filepath = Path(output_filepath)
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    rf_data = comparison_dict["random_forest"]
    xgb_data = comparison_dict["xgboost"]

    rows = [
        {
            "model_name": rf_data["model_name"],
            "mae": round(rf_data["mae"], 4),
            "rmse": round(rf_data["rmse"], 4),
            "r2": round(rf_data["r2"], 4),
            "num_features": rf_data["num_features"],
            "training_engines": rf_data["training_engines"],
            "validation_engines": rf_data["validation_engines"],
            "validation_rows": rf_data["validation_rows"],
            "is_winner": rf_data["is_winner"]
        },
        {
            "model_name": xgb_data["model_name"],
            "mae": round(xgb_data["mae"], 4),
            "rmse": round(xgb_data["rmse"], 4),
            "r2": round(xgb_data["r2"], 4),
            "num_features": xgb_data["num_features"],
            "training_engines": xgb_data["training_engines"],
            "validation_engines": xgb_data["validation_engines"],
            "validation_rows": xgb_data["validation_rows"],
            "is_winner": xgb_data["is_winner"]
        }
    ]

    df_comparison = pd.DataFrame(rows)
    df_comparison.to_csv(output_filepath, index=False)
    print(f"[OK] Saved model comparison CSV to: {output_filepath}")

    return output_filepath


def plot_model_comparison(
    comparison_dict: Dict,
    output_filepath: Union[str, Path] = "docs/figures/model_comparison.png"
) -> Path:
    """
    Generates publication-quality comparison bar charts for MAE, RMSE, and R².

    Parameters
    ----------
    comparison_dict : Dict
        Dictionary from `compare_model_performance`.
    output_filepath : Union[str, Path]
        Target image file path.

    Returns
    -------
    Path
        Path to saved plot artifact.
    """
    output_filepath = Path(output_filepath)
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    rf_data = comparison_dict["random_forest"]
    xgb_data = comparison_dict["xgboost"]

    metrics = ["MAE (cycles)", "RMSE (cycles)", "R² Score"]
    rf_values = [rf_data["mae"], rf_data["rmse"], rf_data["r2"]]
    xgb_values = [xgb_data["mae"], xgb_data["rmse"], xgb_data["r2"]]

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    bar_width = 0.45
    colors = ["#1f77b4", "#ff7f0e"]  # RF Blue, XGB Orange

    # 1. MAE Comparison
    bars1 = axes[0].bar(["Random Forest", "XGBoost"], [rf_data["mae"], xgb_data["mae"]], color=colors, width=bar_width)
    axes[0].set_title("Mean Absolute Error (MAE)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("MAE (Lower is Better)", fontsize=10)
    axes[0].set_ylim(0, max(rf_data["mae"], xgb_data["mae"]) * 1.2)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')

    # 2. RMSE Comparison
    bars2 = axes[1].bar(["Random Forest", "XGBoost"], [rf_data["rmse"], xgb_data["rmse"]], color=colors, width=bar_width)
    axes[1].set_title("Root Mean Squared Error (RMSE)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("RMSE (Lower is Better)", fontsize=10)
    axes[1].set_ylim(0, max(rf_data["rmse"], xgb_data["rmse"]) * 1.2)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')

    # 3. R² Score Comparison
    bars3 = axes[2].bar(["Random Forest", "XGBoost"], [rf_data["r2"], xgb_data["r2"]], color=colors, width=bar_width)
    axes[2].set_title("R² Variance Score", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("R² (Higher is Better)", fontsize=10)
    axes[2].set_ylim(0.85, 1.0)
    for bar in bars3:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2.0, yval + 0.002, f"{yval:.4f}", ha='center', va='bottom', fontweight='bold')

    fig.suptitle("Stage 7 Model Comparison: Random Forest Baseline vs. XGBoost Regressor", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved model comparison plot to: {output_filepath}")
    return output_filepath


def run_model_comparison_pipeline(
    rf_pred_path: Union[str, Path] = "data/processed/CMAPSS/validation_predictions.csv",
    xgb_pred_path: Union[str, Path] = "data/processed/CMAPSS/validation_predictions_xgboost.csv",
    csv_output_path: Union[str, Path] = "docs/model_comparison.csv",
    fig_output_path: Union[str, Path] = "docs/figures/model_comparison.png"
) -> Dict:
    """
    Orchestrates validation prediction loading, metrics comparison, CSV export,
    plot generation, and summary reporting.

    Returns
    -------
    Dict
        Comparison results dictionary.
    """
    df_rf, df_xgb = load_validation_predictions(rf_pred_path, xgb_pred_path)
    comparison_dict = compare_model_performance(df_rf, df_xgb)

    csv_path = export_comparison_csv(comparison_dict, csv_output_path)
    fig_path = plot_model_comparison(comparison_dict, fig_output_path)

    rf_info = comparison_dict["random_forest"]
    xgb_info = comparison_dict["xgboost"]
    comp = comparison_dict["comparison"]

    print("\n=== STAGE 7 MODEL COMPARISON REPORT ===")
    print(f"Random Forest Baseline -> MAE: {rf_info['mae']:.4f} | RMSE: {rf_info['rmse']:.4f} | R²: {rf_info['r2']:.4f}")
    print(f"XGBoost Regressor      -> MAE: {xgb_info['mae']:.4f} | RMSE: {xgb_info['rmse']:.4f} | R²: {xgb_info['r2']:.4f}")
    print(f"---------------------------------------------------")
    print(f"WINNING MODEL:           {comp['winner'].upper()}")
    print(f"MAE Reduction:           {comp['mae_reduction_cycles']:.4f} cycles ({comp['mae_pct_improvement']:.2f}% improvement)")
    print(f"RMSE Reduction:          {comp['rmse_reduction_cycles']:.4f} cycles ({comp['rmse_pct_improvement']:.2f}% improvement)")
    print(f"R² Increase:             +{comp['r2_score_increase']:.4f}")
    print(f"Saved CSV Artifact:      {csv_path}")
    print(f"Saved Plot Artifact:     {fig_path}")

    return comparison_dict


if __name__ == "__main__":
    run_model_comparison_pipeline()
