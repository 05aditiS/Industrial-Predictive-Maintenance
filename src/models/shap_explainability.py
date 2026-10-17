"""
SHAP Explainability & Feature Importance Module (`src.models.shap_explainability`)
-------------------------------------------------------------------------------
Calculates global and local SHAP (SHapley Additive exPlanations) feature attributions
for the primary validated XGBoost RUL model on unseen validation engines (4,217 rows).

DISCLAIMER:
SHAP explains model behavior and feature attribution towards predicting Remaining
Useful Life (RUL). It does NOT establish physical causation, sensor causality, or
mechanical breakdown root causes.
"""

import sys
import json
import re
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

from src.models.xgboost_model import load_feature_schema


def load_shap_artifacts(
    model_path: Union[str, Path] = "models/rul_xgboost.joblib",
    schema_path: Union[str, Path] = "models/rul_feature_schema.json",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv"
) -> Tuple[object, List[str], pd.DataFrame, pd.DataFrame]:
    """
    Loads primary XGBoost model binary, feature schema, and validation dataset.

    Parameters
    ----------
    model_path : Union[str, Path]
        Path to trained XGBoost model joblib.
    schema_path : Union[str, Path]
        Path to 109-feature JSON schema.
    val_path : Union[str, Path]
        Path to validation dataset CSV.

    Returns
    -------
    Tuple[object, List[str], pd.DataFrame, pd.DataFrame]
        Loaded model object, feature names list, full validation DataFrame, and feature matrix X_val.
    """
    model_path = Path(model_path)
    schema_path = Path(schema_path)
    val_path = Path(val_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Primary model not found at: {model_path}")
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema not found at: {schema_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at: {val_path}")

    model = joblib.load(model_path)
    feature_schema = load_feature_schema(schema_path)
    df_val = pd.read_csv(val_path)

    # Dynamic & Explicit Assertions
    assert len(feature_schema) == 109, f"Feature schema must contain 109 features, found {len(feature_schema)}"
    for col in ["unit_id", "rul"]:
        assert col not in feature_schema, f"Excluded column '{col}' found in feature schema!"
        assert col in df_val.columns, f"Required column '{col}' missing from validation dataset!"

    X_val = df_val[feature_schema].copy()
    assert X_val.shape[1] == 109, f"Feature matrix X_val must have 109 columns, found {X_val.shape[1]}"
    assert list(X_val.columns) == feature_schema, "Feature ordering mismatch!"

    print(f"[OK] Successfully loaded model from: {model_path}")
    print(f"[OK] Loaded validation dataset with {len(df_val):,} rows and {X_val.shape[1]} features.")

    return model, feature_schema, df_val, X_val


def compute_shap_analysis(
    model: object,
    X_val: pd.DataFrame
) -> Tuple[object, np.ndarray, float]:
    """
    Computes SHAP values using shap.TreeExplainer on validation feature matrix X_val.

    Parameters
    ----------
    model : object
        Fitted XGBoost regressor model object.
    X_val : pd.DataFrame
        Validation feature matrix (4,217 rows x 109 features).

    Returns
    -------
    Tuple[object, np.ndarray, float]
        SHAP explainer object, SHAP values matrix (4217, 109), and base expected value.
    """
    import shap

    print("Computing SHAP values using shap.TreeExplainer ...")
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_val)

    # Extract base value
    if isinstance(explainer.expected_value, (list, np.ndarray)):
        base_value = float(explainer.expected_value[0])
    else:
        base_value = float(explainer.expected_value)

    # Sanity & Dimension Validation Checks
    assert shap_vals.shape == X_val.shape, (
        f"SHAP matrix dimensions ({shap_vals.shape}) must match X_val dimensions ({X_val.shape})!"
    )
    assert not np.isnan(shap_vals).any(), "NaN values detected in computed SHAP matrix!"
    assert np.isfinite(shap_vals).all(), "Infinite values detected in computed SHAP matrix!"

    # SHAP Additivity Validation
    y_pred = model.predict(X_val)
    reconstructed_pred = base_value + np.sum(shap_vals, axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed_pred - y_pred)))
    assert np.allclose(reconstructed_pred, y_pred, atol=1e-3), (
        f"SHAP additivity assertion failed! Max reconstruction error: {max_additivity_err:.6f}"
    )
    print(f"[OK] SHAP additivity verified! Max reconstruction diff: {max_additivity_err:.6e} (Base Value: {base_value:.4f})")

    return explainer, shap_vals, base_value


def export_global_feature_importance(
    shap_vals: np.ndarray,
    feature_names: List[str],
    output_csv_path: Union[str, Path] = "docs/shap_feature_importance.csv"
) -> pd.DataFrame:
    """
    Calculates global feature importance (mean absolute SHAP) for all 109 features.

    Parameters
    ----------
    shap_vals : np.ndarray
        SHAP values matrix (N_samples, 109).
    feature_names : List[str]
        List of 109 feature names.
    output_csv_path : Union[str, Path]
        CSV destination path.

    Returns
    -------
    pd.DataFrame
        DataFrame containing global feature importances sorted descending.
    """
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    mean_shap = np.mean(shap_vals, axis=0)

    df_imp = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
        "mean_shap": mean_shap
    })

    df_imp = df_imp.sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp.insert(0, "rank", range(1, len(df_imp) + 1))

    assert len(df_imp) == 109, f"Expected 109 features in global importance CSV, found {len(df_imp)}"

    df_imp.to_csv(output_csv_path, index=False)
    print(f"[OK] Exported global SHAP feature importance to: {output_csv_path}")

    return df_imp


def export_sensor_importance(
    df_feat_imp: pd.DataFrame,
    output_csv_path: Union[str, Path] = "docs/shap_sensor_importance.csv"
) -> pd.DataFrame:
    r"""
    Aggregates SHAP importance across engineered features for each source sensor.

    Engineered feature pattern: ^(s_\d+)(?:_.*)?$ (e.g. s_2_mean_10, s_2_diff, s_2_trend_10 -> s_2).
    Only sensors represented in the 109 schema (s_1 .. s_21) are aggregated.

    Parameters
    ----------
    df_feat_imp : pd.DataFrame
        Global feature importance DataFrame.
    output_csv_path : Union[str, Path]
        CSV destination path.

    Returns
    -------
    pd.DataFrame
        DataFrame containing aggregated sensor importances.
    """
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    sensor_map: Dict[str, List[float]] = {}

    for _, row in df_feat_imp.iterrows():
        feat = row["feature"]
        val = row["mean_abs_shap"]

        match = re.match(r"^(s_\d+)(?:_.*)?$", feat)
        if match:
            sensor = match.group(1)
            sensor_map.setdefault(sensor, []).append(val)

    sensor_rows = []
    for sensor, vals in sensor_map.items():
        sensor_rows.append({
            "sensor": sensor,
            "feature_count": len(vals),
            "aggregate_mean_abs_shap": float(np.sum(vals))
        })

    df_sensor = pd.DataFrame(sensor_rows)
    df_sensor = df_sensor.sort_values(by="aggregate_mean_abs_shap", ascending=False).reset_index(drop=True)
    df_sensor.insert(0, "rank", range(1, len(df_sensor) + 1))

    assert len(df_sensor) == 21, f"Expected 21 sensors (s_1..s_21), found {len(df_sensor)}"

    df_sensor.to_csv(output_csv_path, index=False)
    print(f"[OK] Exported sensor-level aggregated SHAP importance to: {output_csv_path}")

    return df_sensor


def export_local_explanations(
    df_val: pd.DataFrame,
    X_val: pd.DataFrame,
    model: object,
    shap_vals: np.ndarray,
    base_value: float,
    feature_names: List[str],
    output_csv_path: Union[str, Path] = "docs/shap_local_examples.csv"
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Deterministically selects 4 local validation cases (high_rul, medium_rul, low_rul, large_error)
    with strict tie-breaking by smallest unit_id, then smallest cycle.

    Parameters
    ----------
    df_val : pd.DataFrame
        Validation DataFrame.
    X_val : pd.DataFrame
        Validation feature matrix.
    model : object
        Fitted XGBoost model.
    shap_vals : np.ndarray
        SHAP values matrix.
    base_value : float
        Explainer base expected value.
    feature_names : List[str]
        109 feature names.
    output_csv_path : Union[str, Path]
        CSV destination path.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Dict]]
        DataFrame of local examples CSV and dictionary of selected local case details.
    """
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_val)
    df_work = df_val[["unit_id", "cycle", "rul"]].copy()
    df_work.rename(columns={"rul": "actual_rul"}, inplace=True)
    df_work["predicted_rul"] = y_pred
    df_work["absolute_error"] = np.abs(df_work["actual_rul"] - y_pred)
    df_work["idx"] = np.arange(len(df_work))

    # 1. High-RUL case: max actual_rul
    df_high = df_work.sort_values(by=["actual_rul", "unit_id", "cycle"], ascending=[False, True, True])
    idx_high = int(df_high.iloc[0]["idx"])

    # 2. Medium-RUL case: closest to median actual RUL
    med_target = float(df_work["actual_rul"].median())
    df_work["dist_med"] = np.abs(df_work["actual_rul"] - med_target)
    df_med = df_work.sort_values(by=["dist_med", "unit_id", "cycle"], ascending=[True, True, True])
    idx_med = int(df_med.iloc[0]["idx"])

    # 3. Low-RUL case: min actual_rul
    df_low = df_work.sort_values(by=["actual_rul", "unit_id", "cycle"], ascending=[True, True, True])
    idx_low = int(df_low.iloc[0]["idx"])

    # 4. Large-error case: max absolute_error
    df_err = df_work.sort_values(by=["absolute_error", "unit_id", "cycle"], ascending=[False, True, True])
    idx_err = int(df_err.iloc[0]["idx"])

    cases = [
        ("high_rul", idx_high),
        ("medium_rul", idx_med),
        ("low_rul", idx_low),
        ("large_error", idx_err)
    ]

    local_rows = []
    cases_dict = {}

    for case_name, idx in cases:
        row_info = df_work.loc[idx]
        u_id = int(row_info["unit_id"])
        cyc = int(row_info["cycle"])
        act_r = float(row_info["actual_rul"])
        pred_r = float(row_info["predicted_rul"])
        abs_e = float(row_info["absolute_error"])

        s_vals = shap_vals[idx]
        x_vals = X_val.iloc[idx].values

        # Sort top 10 features by abs(shap_value)
        feat_df = pd.DataFrame({
            "feature": feature_names,
            "feature_value": x_vals,
            "shap_value": s_vals,
            "abs_shap_value": np.abs(s_vals)
        })
        feat_df = feat_df.sort_values(by="abs_shap_value", ascending=False).reset_index(drop=True)
        top10_feats = feat_df.head(10).copy()

        cases_dict[case_name] = {
            "idx": idx,
            "unit_id": u_id,
            "cycle": cyc,
            "actual_rul": act_r,
            "predicted_rul": pred_r,
            "absolute_error": abs_e,
            "base_value": base_value,
            "top10_features": top10_feats
        }

        for rank_idx, f_row in top10_feats.iterrows():
            local_rows.append({
                "case": case_name,
                "unit_id": u_id,
                "cycle": cyc,
                "actual_rul": act_r,
                "predicted_rul": pred_r,
                "absolute_error": abs_e,
                "base_value": base_value,
                "feature": f_row["feature"],
                "feature_value": float(f_row["feature_value"]),
                "shap_value": float(f_row["shap_value"]),
                "abs_shap_value": float(f_row["abs_shap_value"]),
                "rank": rank_idx + 1
            })

    df_local_export = pd.DataFrame(local_rows)
    df_local_export.to_csv(output_csv_path, index=False)
    print(f"[OK] Exported deterministic local explanations to: {output_csv_path}")

    return df_local_export, cases_dict


def generate_shap_visualizations(
    shap_vals: np.ndarray,
    X_val: pd.DataFrame,
    feature_names: List[str],
    df_global_imp: pd.DataFrame,
    df_sensor_imp: pd.DataFrame,
    cases_dict: Dict[str, Dict],
    figures_dir: Union[str, Path] = "docs/figures/shap"
):
    """
    Generates publication-quality SHAP visualization figures under docs/figures/shap/.
    """
    import shap
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    local_dir = figures_dir / "local"
    local_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. SHAP Beeswarm Summary Plot
    fig_beeswarm = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, X_val, feature_names=feature_names, show=False)
    plt.title("SHAP Summary Beeswarm Plot: Global Feature Attributions\n(Attribution towards predicted RUL; does not imply physical causality)",
              fontsize=11, fontweight="bold", pad=15)
    plt.tight_layout()
    beeswarm_path = figures_dir / "shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"[OK] Saved SHAP beeswarm plot to: {beeswarm_path}")

    # 2. Top-10 Global Feature Importance Plot
    top10_df = df_global_imp.head(10).iloc[::-1]  # Reverse for bottom-to-top bar layout
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax2.barh(top10_df["feature"], top10_df["mean_abs_shap"], color="#1f77b4", edgecolor="black", alpha=0.85)
    ax2.set_xlabel("Mean Absolute SHAP Value (Impact on Model Prediction)", fontweight="bold")
    ax2.set_title("Top 10 Global Features by Mean Absolute SHAP Importance", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    for i, v in enumerate(top10_df["mean_abs_shap"]):
        ax2.text(v + 0.05, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    fig2.tight_layout()
    top10_path = figures_dir / "top10_feature_importance.png"
    fig2.savefig(top10_path, dpi=300)
    plt.close(fig2)
    print(f"[OK] Saved Top 10 feature importance plot to: {top10_path}")

    # 3. Sensor-Level Importance Plot
    sensor_df = df_sensor_imp.iloc[::-1]  # Reverse for horizontal layout
    fig3, ax3 = plt.subplots(figsize=(9, 7))
    ax3.barh(sensor_df["sensor"], sensor_df["aggregate_mean_abs_shap"], color="#2ca02c", edgecolor="black", alpha=0.85)
    ax3.set_xlabel("Aggregate Mean Absolute SHAP Value (Sum of Sensor Features)", fontweight="bold")
    ax3.set_title("Aggregated Source-Sensor Importance (21 Sensors)", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.5)

    for i, (v, cnt) in enumerate(zip(sensor_df["aggregate_mean_abs_shap"], sensor_df["feature_count"])):
        ax3.text(v + 0.1, i, f"{v:.2f} ({cnt} feat)", va="center", fontsize=8)

    fig3.tight_layout()
    sensor_path = figures_dir / "sensor_importance.png"
    fig3.savefig(sensor_path, dpi=300)
    plt.close(fig3)
    print(f"[OK] Saved sensor importance plot to: {sensor_path}")

    # 4. Local Explanation Plots (high_rul, medium_rul, low_rul, large_error)
    for case_name, case_data in cases_dict.items():
        fig_loc, ax_loc = plt.subplots(figsize=(9, 5))
        top_f = case_data["top10_features"].iloc[::-1]  # Reverse for bar layout
        colors = ["#2ca02c" if val >= 0 else "#d62728" for val in top_f["shap_value"]]

        ax_loc.barh(top_f["feature"], top_f["shap_value"], color=colors, edgecolor="black", alpha=0.85)
        ax_loc.axvline(0, color="black", linestyle="--", linewidth=1)
        ax_loc.set_xlabel("SHAP Value (Attribution to Predicted RUL)", fontweight="bold")
        
        title_str = (
            f"Local Case Explanation: {case_name.upper()} (Unit {case_data['unit_id']}, Cycle {case_data['cycle']})\n"
            f"Actual RUL: {case_data['actual_rul']:.1f} | Pred RUL: {case_data['predicted_rul']:.1f} | Base Value: {case_data['base_value']:.1f}"
        )
        ax_loc.set_title(title_str, fontsize=10, fontweight="bold")
        ax_loc.grid(True, linestyle="--", alpha=0.5)

        for i, val in enumerate(top_f["shap_value"]):
            offset = 0.05 if val >= 0 else -0.05
            ha = "left" if val >= 0 else "right"
            ax_loc.text(val + offset, i, f"{val:+.2f}", va="center", ha=ha, fontsize=8, fontweight="bold")

        fig_loc.tight_layout()
        loc_plot_path = local_dir / f"{case_name}.png"
        fig_loc.savefig(loc_plot_path, dpi=300)
        plt.close(fig_loc)
        print(f"[OK] Saved local explanation plot to: {loc_plot_path}")


def run_shap_pipeline() -> Dict:
    """
    Executes full Stage 9 SHAP Explainability pipeline.
    """
    print("\n==================================================")
    print("STAGE 9: SHAP EXPLAINABILITY & FEATURE IMPORTANCE")
    print("==================================================")

    # 1. Load Model and Data
    model, feature_names, df_val, X_val = load_shap_artifacts()

    # 2. Compute SHAP Values & Validate Additivity
    explainer, shap_vals, base_value = compute_shap_analysis(model, X_val)

    # 3. Export Global Feature Importance CSV
    df_global_imp = export_global_feature_importance(shap_vals, feature_names)

    # 4. Export Sensor-Level Importance CSV
    df_sensor_imp = export_sensor_importance(df_global_imp)

    # 5. Export Deterministic Local Cases CSV
    df_local_export, cases_dict = export_local_explanations(
        df_val, X_val, model, shap_vals, base_value, feature_names
    )

    # 6. Generate Visualizations
    generate_shap_visualizations(
        shap_vals, X_val, feature_names, df_global_imp, df_sensor_imp, cases_dict
    )

    print("\n=== STAGE 9 SHAP SUMMARY REPORT ===")
    print(f"Validation Rows Analyzed:  {len(df_val):,}")
    print(f"Model Features Analyzed:   {len(feature_names)}")
    print(f"Base Value (E[y]):         {base_value:.4f} cycles")
    print("\nTop 5 Global Features:")
    for _, r in df_global_imp.head(5).iterrows():
        print(f"  Rank {r['rank']:2d}: {r['feature']:<20} | Mean |SHAP| = {r['mean_abs_shap']:.4f}")

    print("\nTop 5 Source Sensors:")
    for _, r in df_sensor_imp.head(5).iterrows():
        print(f"  Rank {r['rank']:2d}: {r['sensor']:<10} ({r['feature_count']} features) | Aggregate |SHAP| = {r['aggregate_mean_abs_shap']:.4f}")

    print("\nLocal Case Summary:")
    for c_name, c_info in cases_dict.items():
        print(f"  {c_name:<12}: Unit {c_info['unit_id']:2d}, Cycle {c_info['cycle']:3d} | Actual RUL = {c_info['actual_rul']:5.1f} | Pred RUL = {c_info['predicted_rul']:5.1f} | Abs Err = {c_info['absolute_error']:5.1f}")

    return {
        "df_global_imp": df_global_imp,
        "df_sensor_imp": df_sensor_imp,
        "df_local_export": df_local_export,
        "cases_dict": cases_dict,
        "base_value": base_value
    }


if __name__ == "__main__":
    run_shap_pipeline()
