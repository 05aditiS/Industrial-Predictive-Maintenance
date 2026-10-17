"""
RUL Target Capping Experiment & Low-RUL Error Analysis (`src.models.rul_cap_experiment`)
-------------------------------------------------------------------------------------
Investigates whether capping the training RUL target at 125 cycles improves prediction
performance, particularly near machine failure (low RUL), compared to an uncapped training target.

Key Rules:
1. Only the training target (y_train) is capped at 125 cycles: y_train_capped125 = y_train.clip(upper=125).
2. Validation actual RUL (y_val) remains 100% uncapped to preserve ground truth evaluation integrity.
3. prediction_error = actual_rul - predicted_rul
   - Positive error (> 0): Model underpredicts RUL (predicted < actual).
   - Negative error (< 0): Model overpredicts RUL (predicted > actual).
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from src.models.evaluate import calculate_regression_metrics
from src.models.xgboost_model import load_feature_schema, load_xgboost_config, train_xgboost_model


def run_rul_cap_experiment(
    train_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    schema_path: Union[str, Path] = "models/rul_feature_schema.json",
    config_path: Union[str, Path] = "configs/config.yaml",
    figures_dir: Union[str, Path] = "docs/figures/rul_cap",
    metrics_csv_path: Union[str, Path] = "docs/rul_cap_experiment.csv"
) -> Dict:
    """
    Executes RUL target capping experiment:
    1. Loads train/val data and 109-feature schema.
    2. Constructs uncapped and capped-at-125 training targets.
    3. Trains two independent XGBoost regressors.
    4. Evaluates on identical uncapped validation set.
    5. Saves prediction CSVs, overall metrics CSV, and comparison plots.

    Returns
    -------
    Dict
        Results dictionary containing overall and low-RUL metrics.
    """
    train_path = Path(train_path)
    val_path = Path(val_path)
    schema_path = Path(schema_path)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv_path = Path(metrics_csv_path)
    metrics_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Feature Schema & Datasets
    feature_schema = load_feature_schema(schema_path)
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # Sanity checks on datasets
    assert len(feature_schema) == 109, f"Expected 109 features, found {len(feature_schema)}"
    train_units = set(df_train["unit_id"].unique())
    val_units = set(df_val["unit_id"].unique())
    assert len(train_units.intersection(val_units)) == 0, "Engine leakage detected between train and val!"

    X_train = df_train[feature_schema]
    X_val = df_val[feature_schema]

    # Ground truth targets
    y_train_uncapped = df_train["rul"].copy()
    y_train_capped125 = df_train["rul"].clip(upper=125)
    y_val_uncapped = df_val["rul"].copy()  # Validation target remains strictly uncapped!

    # 2. Load XGBoost Configuration
    params = load_xgboost_config(config_path)

    print("\n==================================================")
    print("STAGE 8: RUL TARGET CAPPING EXPERIMENT")
    print("==================================================")
    print(f"Train Rows:        {len(X_train):,} ({len(train_units)} engines)")
    print(f"Validation Rows:   {len(X_val):,} ({len(val_units)} unseen engines)")
    print(f"Feature Schema:    {len(feature_schema)} features")
    print(f"Cap Value:         125 cycles (Applied ONLY to training target)")

    # 3. Train Uncapped Model
    print("\n--- Training Model A: Uncapped RUL Target ---")
    model_uncapped = train_xgboost_model(X_train, y_train_uncapped, params)
    model_uncapped_path = Path("models/rul_xgboost_uncapped.joblib")
    model_uncapped_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_uncapped, model_uncapped_path)
    print(f"[OK] Saved uncapped model binary to: {model_uncapped_path}")

    # 4. Train Capped-125 Model
    print("\n--- Training Model B: Capped-at-125 RUL Target ---")
    model_capped125 = train_xgboost_model(X_train, y_train_capped125, params)
    model_capped125_path = Path("models/rul_xgboost_capped125.joblib")
    joblib.dump(model_capped125, model_capped125_path)
    print(f"[OK] Saved capped-125 model binary to: {model_capped125_path}")

    # 5. Generate Predictions on Uncapped Validation Set
    y_pred_uncapped = model_uncapped.predict(X_val)
    y_pred_capped125 = model_capped125.predict(X_val)

    # Sanity checks on predictions
    assert not np.isnan(y_pred_uncapped).any(), "NaN found in uncapped predictions!"
    assert not np.isnan(y_pred_capped125).any(), "NaN found in capped predictions!"
    assert np.isfinite(y_pred_uncapped).all(), "Inf found in uncapped predictions!"
    assert np.isfinite(y_pred_capped125).all(), "Inf found in capped predictions!"
    assert len(y_pred_uncapped) == len(df_val), "Uncapped prediction count mismatch!"
    assert len(y_pred_capped125) == len(df_val), "Capped prediction count mismatch!"

    # Prediction DataFrames
    df_pred_uncapped = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": y_val_uncapped,
        "predicted_rul": y_pred_uncapped,
        "prediction_error": y_val_uncapped - y_pred_uncapped
    })

    df_pred_capped125 = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": y_val_uncapped,
        "predicted_rul": y_pred_capped125,
        "prediction_error": y_val_uncapped - y_pred_capped125
    })

    # Export prediction CSVs
    uncapped_csv_path = Path("data/processed/CMAPSS/validation_predictions_xgboost_uncapped.csv")
    capped_csv_path = Path("data/processed/CMAPSS/validation_predictions_xgboost_capped125.csv")
    df_pred_uncapped.to_csv(uncapped_csv_path, index=False)
    df_pred_capped125.to_csv(capped_csv_path, index=False)
    print(f"[OK] Saved uncapped validation predictions: {uncapped_csv_path}")
    print(f"[OK] Saved capped-125 validation predictions: {capped_csv_path}")

    # 6. Overall Metrics Calculation
    metrics_uncapped = calculate_regression_metrics(y_val_uncapped, y_pred_uncapped)
    metrics_capped125 = calculate_regression_metrics(y_val_uncapped, y_pred_capped125)

    overall_df = pd.DataFrame([
        {
            "experiment": "uncapped",
            "cap_value": "uncapped",
            "MAE": metrics_uncapped["mae"],
            "RMSE": metrics_uncapped["rmse"],
            "R2": metrics_uncapped["r2"]
        },
        {
            "experiment": "125",
            "cap_value": "125",
            "MAE": metrics_capped125["mae"],
            "RMSE": metrics_capped125["rmse"],
            "R2": metrics_capped125["r2"]
        }
    ])
    overall_df.to_csv(metrics_csv_path, index=False)
    print(f"[OK] Saved overall experiment metrics to: {metrics_csv_path}")

    # 7. Low-RUL Error Analysis
    ranges = [
        ("RUL <= 10", lambda r: r <= 10),
        ("RUL <= 20", lambda r: r <= 20),
        ("RUL <= 30", lambda r: r <= 30),
        ("RUL 31-60", lambda r: (r >= 31) & (r <= 60)),
        ("RUL > 60",  lambda r: r > 60)
    ]

    low_rul_analysis = []
    for label, mask_func in ranges:
        mask = mask_func(y_val_uncapped)
        sub_actual = y_val_uncapped[mask]
        count = int(mask.sum())

        sub_pred_uncapped = y_pred_uncapped[mask]
        err_uncapped = df_pred_uncapped.loc[mask, "prediction_error"]
        mae_uncapped = float(np.mean(np.abs(err_uncapped)))
        rmse_uncapped = float(np.sqrt(np.mean(err_uncapped ** 2)))
        mean_err_uncapped = float(np.mean(err_uncapped))

        sub_pred_capped125 = y_pred_capped125[mask]
        err_capped125 = df_pred_capped125.loc[mask, "prediction_error"]
        mae_capped125 = float(np.mean(np.abs(err_capped125)))
        rmse_capped125 = float(np.sqrt(np.mean(err_capped125 ** 2)))
        mean_err_capped125 = float(np.mean(err_capped125))

        low_rul_analysis.append({
            "range": label,
            "count": count,
            "uncapped_mae": mae_uncapped,
            "uncapped_rmse": rmse_uncapped,
            "uncapped_mean_error": mean_err_uncapped,
            "capped125_mae": mae_capped125,
            "capped125_rmse": rmse_capped125,
            "capped125_mean_error": mean_err_capped125,
            "mae_diff_abs": mae_capped125 - mae_uncapped,
            "mae_diff_pct": ((mae_capped125 - mae_uncapped) / mae_uncapped) * 100.0
        })

    low_rul_df = pd.DataFrame(low_rul_analysis)

    # 8. Print Console Summary Reports
    print("\n==================================================")
    print("1. OVERALL METRICS COMPARISON")
    print("==================================================")
    print(f"Uncapped:   MAE = {metrics_uncapped['mae']:.4f} | RMSE = {metrics_uncapped['rmse']:.4f} | R2 = {metrics_uncapped['r2']:.4f}")
    print(f"Capped-125: MAE = {metrics_capped125['mae']:.4f} | RMSE = {metrics_capped125['rmse']:.4f} | R2 = {metrics_capped125['r2']:.4f}")

    mae_change = metrics_capped125['mae'] - metrics_uncapped['mae']
    rmse_change = metrics_capped125['rmse'] - metrics_uncapped['rmse']
    r2_change = metrics_capped125['r2'] - metrics_uncapped['r2']
    print(f"Overall Delta: MAE = {mae_change:+.4f} ({mae_change/metrics_uncapped['mae']*100:+.2f}%) | RMSE = {rmse_change:+.4f} ({rmse_change/metrics_uncapped['rmse']*100:+.2f}%) | R2 = {r2_change:+.4f}")

    print("\n==================================================")
    print("2. LOW-RUL BREAKDOWN BY ACTUAL RUL RANGE")
    print("==================================================")
    for row in low_rul_analysis:
        print(f"Range: {row['range']:<10} | Obs: {row['count']:<4} | Uncapped MAE: {row['uncapped_mae']:6.2f} (Err: {row['uncapped_mean_error']:+6.2f}) | Capped MAE: {row['capped125_mae']:6.2f} (Err: {row['capped125_mean_error']:+6.2f}) | MAE Delta: {row['mae_diff_abs']:+6.2f} ({row['mae_diff_pct']:+6.2f}%)")

    # 9. Generate & Save 5 Visualizations
    generate_experiment_plots(df_pred_uncapped, df_pred_capped125, low_rul_df, figures_dir)

    return {
        "metrics_uncapped": metrics_uncapped,
        "metrics_capped125": metrics_capped125,
        "overall_df": overall_df,
        "low_rul_df": low_rul_df,
        "uncapped_csv": str(uncapped_csv_path),
        "capped_csv": str(capped_csv_path),
        "figures_dir": str(figures_dir)
    }


def generate_experiment_plots(
    df_uncapped: pd.DataFrame,
    df_capped125: pd.DataFrame,
    low_rul_df: pd.DataFrame,
    output_dir: Path
):
    """
    Generates 5 publication-quality figures for target capping experiment.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 1: Actual vs Predicted RUL Comparison
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    max_val = max(df_uncapped["actual_rul"].max(), df_uncapped["predicted_rul"].max(), df_capped125["predicted_rul"].max())
    
    ax1.scatter(df_uncapped["actual_rul"], df_uncapped["predicted_rul"], alpha=0.3, color="#1f77b4", s=15)
    ax1.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Ideal (y = x)")
    ax1.axhline(125, color="orange", linestyle=":", label="125 Cap Threshold")
    ax1.set_xlabel("Actual RUL (cycles)", fontweight="bold")
    ax1.set_ylabel("Predicted RUL (cycles)", fontweight="bold")
    ax1.set_title("Uncapped Target Model", fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.scatter(df_capped125["actual_rul"], df_capped125["predicted_rul"], alpha=0.3, color="#2ca02c", s=15)
    ax2.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Ideal (y = x)")
    ax2.axhline(125, color="orange", linestyle=":", label="125 Cap Threshold")
    ax2.set_xlabel("Actual RUL (cycles)", fontweight="bold")
    ax2.set_title("Capped-125 Target Model", fontweight="bold")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig1.suptitle("Actual vs. Predicted RUL: Uncapped vs. Capped-125 Training Target", fontsize=14, fontweight="bold")
    fig1.tight_layout()
    fig1.savefig(output_dir / "actual_vs_predicted_comparison.png", dpi=300)
    plt.close(fig1)

    # Figure 2: Error Distribution Comparison
    fig2, ax = plt.subplots(figsize=(9, 6))
    ax.hist(df_uncapped["prediction_error"], bins=50, alpha=0.5, color="#1f77b4", label="Uncapped Error", density=True)
    ax.hist(df_capped125["prediction_error"], bins=50, alpha=0.5, color="#2ca02c", label="Capped-125 Error", density=True)
    ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Zero Error Line")
    ax.set_xlabel("Prediction Error (Actual RUL - Predicted RUL)", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_title("Validation Prediction Error Distribution Comparison", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(output_dir / "error_distribution_comparison.png", dpi=300)
    plt.close(fig2)

    # Figure 3: MAE by RUL Range
    fig3, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(low_rul_df))
    width = 0.35

    rects1 = ax.bar(x - width/2, low_rul_df["uncapped_mae"], width, label="Uncapped Model", color="#1f77b4", alpha=0.85)
    rects2 = ax.bar(x + width/2, low_rul_df["capped125_mae"], width, label="Capped-125 Model", color="#2ca02c", alpha=0.85)

    ax.set_xlabel("Actual RUL Range", fontweight="bold")
    ax.set_ylabel("Mean Absolute Error (MAE in cycles)", fontweight="bold")
    ax.set_title("MAE Comparison Across Actual RUL Ranges", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(low_rul_df["range"], fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    # Add bar values
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig3.tight_layout()
    fig3.savefig(output_dir / "mae_by_rul_range.png", dpi=300)
    plt.close(fig3)

    # Figure 4: Error vs Actual RUL
    fig4, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df_uncapped["actual_rul"], df_uncapped["prediction_error"], alpha=0.3, color="#1f77b4", s=15, label="Uncapped Model")
    ax.scatter(df_capped125["actual_rul"], df_capped125["prediction_error"], alpha=0.3, color="#2ca02c", s=15, label="Capped-125 Model")
    ax.axhline(0, color="red", linestyle="--", linewidth=2, label="Zero Error Line")
    ax.set_xlabel("Actual RUL (cycles)", fontweight="bold")
    ax.set_ylabel("Prediction Error (Actual RUL - Predicted RUL)", fontweight="bold")
    ax.set_title("Prediction Error vs. Actual RUL Residual Analysis", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig4.tight_layout()
    fig4.savefig(output_dir / "error_vs_actual_rul_comparison.png", dpi=300)
    plt.close(fig4)

    # Figure 5: Representative Engine Prediction Curves
    # Select 2 sample engines from validation set
    sample_units = sorted(df_uncapped["unit_id"].unique())[:2]
    fig5, axes = plt.subplots(len(sample_units), 1, figsize=(11, 4 * len(sample_units)), sharex=False)
    if len(sample_units) == 1:
        axes = [axes]

    for idx, uid in enumerate(sample_units):
        ax = axes[idx]
        u_unc = df_uncapped[df_uncapped["unit_id"] == uid].sort_values("cycle")
        u_cap = df_capped125[df_capped125["unit_id"] == uid].sort_values("cycle")

        ax.plot(u_unc["cycle"], u_unc["actual_rul"], "k-", linewidth=2, label="Actual Ground Truth RUL")
        ax.plot(u_unc["cycle"], u_unc["predicted_rul"], "b--", linewidth=1.8, label="Uncapped XGBoost Pred")
        ax.plot(u_cap["cycle"], u_cap["predicted_rul"], "g-.", linewidth=1.8, label="Capped-125 XGBoost Pred")
        ax.axhline(125, color="orange", linestyle=":", label="125 Cap Level")
        ax.set_xlabel("Operating Cycle", fontweight="bold")
        ax.set_ylabel("RUL (cycles)", fontweight="bold")
        ax.set_title(f"Validation Engine Unit {uid}: RUL Degradation Trajectory", fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.5)

    fig5.tight_layout()
    fig5.savefig(output_dir / "engine_prediction_curves.png", dpi=300)
    plt.close(fig5)

    print(f"[OK] Saved 5 experiment visualization figures to: {output_dir}")


if __name__ == "__main__":
    run_rul_cap_experiment()
