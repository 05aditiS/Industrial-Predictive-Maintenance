"""
Anomaly Detection & Machine Health Assessment Module (`src.models.anomaly_detection`)
-----------------------------------------------------------------------------------
Implements unsupervised anomaly detection using Isolation Forest fitted strictly on
training data (80 engines, 17,152 rows) and evaluated on 20 unseen validation engines
(4,217 rows). Combines anomaly risk with predicted RUL to generate normalized machine
health scores (0-100) and health status categories (Healthy, Warning, Critical).

IMPORTANT RESEARCH BOUNDARIES & DISCLAIMERS:
1. Anomaly detection is an unsupervised research baseline and does NOT prove mechanical
   failure or physical root cause.
2. unit_id and rul are strictly excluded from Isolation Forest model inputs.
3. actual_rul is NEVER used in operational health score calculations at inference time.
   predicted_rul from the primary XGBoost model (models/rul_xgboost.joblib) is used instead.
4. Predicted RUL risk is normalized against a 125-cycle reference derived from the Stage 8
   experimental analysis. This reference is a research heuristic and is not an operationally
   calibrated failure threshold.
5. The 50/50 combination (health_score = (1 - (0.5 * anomaly_risk + 0.5 * rul_risk)) * 100) is
   a research-baseline weighting heuristic, not an empirically optimized failure probability.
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
from sklearn.ensemble import IsolationForest

from src.models.xgboost_model import load_feature_schema


def load_anomaly_config(
    config_path: Union[str, Path] = "configs/config.yaml"
) -> Dict:
    """
    Loads anomaly detection configuration from YAML file.

    Returns
    -------
    Dict
        Hyperparameters for IsolationForest.
    """
    default_cfg = {
        "method": "isolation_forest",
        "contamination": 0.05,
        "n_estimators": 100,
        "random_state": 42,
        "n_jobs": -1
    }

    config_path = Path(config_path)
    if config_path.exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if cfg and "models" in cfg and "anomaly_detection" in cfg["models"]:
                    default_cfg.update(cfg["models"]["anomaly_detection"])
        except Exception:
            pass

    return default_cfg


def load_data_and_schema(
    train_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    schema_path: Union[str, Path] = "models/rul_feature_schema.json"
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], pd.DataFrame, pd.DataFrame]:
    """
    Loads datasets and 109-feature schema. Validates exclusions of unit_id and rul.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, List[str], pd.DataFrame, pd.DataFrame]
        df_train, df_val, feature_schema, X_train, X_val.
    """
    train_path = Path(train_path)
    val_path = Path(val_path)
    schema_path = Path(schema_path)

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    feature_schema = load_feature_schema(schema_path)

    assert len(feature_schema) == 109, f"Expected 109 features, found {len(feature_schema)}"
    for col in ["unit_id", "rul"]:
        assert col not in feature_schema, f"Excluded column '{col}' found in feature schema!"

    X_train = df_train[feature_schema].copy()
    X_val = df_val[feature_schema].copy()

    assert X_train.shape[1] == 109, f"X_train feature count mismatch: {X_train.shape[1]}"
    assert X_val.shape[1] == 109, f"X_val feature count mismatch: {X_val.shape[1]}"

    return df_train, df_val, feature_schema, X_train, X_val


def fit_isolation_forest(
    X_train: pd.DataFrame,
    config: Dict = None,
    model_output_path: Union[str, Path] = "models/anomaly_isolation_forest.joblib",
    metadata_output_path: Union[str, Path] = "models/anomaly_scaler_metadata.json"
) -> Tuple[IsolationForest, float, float]:
    """
    Fits IsolationForest strictly on training feature matrix X_train.
    Derives train_min_anomaly_score and train_max_anomaly_score exclusively from X_train.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix (17,152 rows x 109 features).
    config : Dict
        Configuration parameters.
    model_output_path : Union[str, Path]
        Model joblib path.
    metadata_output_path : Union[str, Path]
        Scaler metadata JSON path.

    Returns
    -------
    Tuple[IsolationForest, float, float]
        Fitted IsolationForest model, train_min_anomaly_score, train_max_anomaly_score.
    """
    if config is None:
        config = load_anomaly_config()

    model_output_path = Path(model_output_path)
    metadata_output_path = Path(metadata_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fitting IsolationForest on X_train ({len(X_train):,} rows, 109 features) ...")
    model_kwargs = {
        "n_estimators": config.get("n_estimators", 100),
        "contamination": config.get("contamination", 0.05),
        "random_state": config.get("random_state", 42),
        "n_jobs": config.get("n_jobs", -1)
    }

    model = IsolationForest(**model_kwargs)
    model.fit(X_train)

    # Compute training scores for normalization bounds
    # score_samples: smaller (more negative) = more anomalous.
    # Invert sign so higher score = more anomalous.
    train_raw_scores = model.score_samples(X_train)
    train_scores = -train_raw_scores

    train_min = float(np.min(train_scores))
    train_max = float(np.max(train_scores))

    # Save model binary
    joblib.dump(model, model_output_path)
    print(f"[OK] Saved IsolationForest model binary to: {model_output_path}")

    # Save scaler metadata JSON
    metadata = {
        "train_min_anomaly_score": train_min,
        "train_max_anomaly_score": train_max,
        "contamination": config.get("contamination", 0.05),
        "n_estimators": config.get("n_estimators", 100),
        "random_state": config.get("random_state", 42)
    }
    with open(metadata_output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[OK] Saved train-derived scaler metadata to: {metadata_output_path} (Min: {train_min:.4f}, Max: {train_max:.4f})")

    return model, train_min, train_max


def predict_anomalies(
    model: IsolationForest,
    X: pd.DataFrame,
    train_min: float,
    train_max: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predicts anomaly scores, flags, and normalized anomaly risk for observations X.

    Sign Convention:
    anomaly_score = -model.score_samples(X) (higher score = more anomalous).
    is_anomaly = 1 if model.predict(X) == -1 else 0.
    anomaly_risk = clip((anomaly_score - train_min) / (train_max - train_min), 0.0, 1.0).

    Parameters
    ----------
    model : IsolationForest
        Fitted IsolationForest model.
    X : pd.DataFrame
        Input feature matrix.
    train_min : float
        Train-derived min anomaly score.
    train_max : float
        Train-derived max anomaly score.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        anomaly_scores, is_anomaly, anomaly_risk.
    """
    raw_scores = model.score_samples(X)
    anomaly_scores = -raw_scores
    preds = model.predict(X)
    is_anomaly = (preds == -1).astype(int)

    # Robust normalization: clip to [0.0, 1.0] to handle out-of-bounds validation scores
    denom = train_max - train_min if train_max != train_min else 1.0
    anomaly_risk = np.clip((anomaly_scores - train_min) / denom, 0.0, 1.0)

    assert not np.isnan(anomaly_scores).any(), "NaN found in anomaly scores!"
    assert np.isfinite(anomaly_scores).all(), "Inf found in anomaly scores!"
    assert (anomaly_risk >= 0.0).all() and (anomaly_risk <= 1.0).all(), "anomaly_risk out of [0, 1] bounds!"

    return anomaly_scores, is_anomaly, anomaly_risk


def calculate_health_assessment(
    df_val: pd.DataFrame,
    X_val: pd.DataFrame,
    anomaly_risk: np.ndarray,
    xgb_model_path: Union[str, Path] = "models/rul_xgboost.joblib"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Calculates operational machine health assessment combining predicted RUL and anomaly risk.

    Rules:
    - actual_rul is NEVER used in operational scoring.
    - predicted_rul is computed from Stage 7 XGBoost model.
    - rul_risk = clip(1.0 - (predicted_rul / 125.0), 0.0, 1.0).
    - health_score = clip((1.0 - (0.5 * anomaly_risk + 0.5 * rul_risk)) * 100.0, 0.0, 100.0).
    - health_status: Healthy (>=70), Warning (30-70), Critical (<30).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]
        predicted_rul, rul_risk, health_score, health_status.
    """
    xgb_model_path = Path(xgb_model_path)
    if not xgb_model_path.exists():
        raise FileNotFoundError(f"Primary XGBoost model not found at: {xgb_model_path}")

    xgb_model = joblib.load(xgb_model_path)
    predicted_rul = xgb_model.predict(X_val)

    # 1. RUL Risk Calculation (reference: 125 cycles)
    rul_risk = np.clip(1.0 - (predicted_rul / 125.0), 0.0, 1.0)

    # 2. Combined Health Score (50/50 research baseline weighting)
    combined_risk = 0.5 * anomaly_risk + 0.5 * rul_risk
    health_score = np.clip((1.0 - combined_risk) * 100.0, 0.0, 100.0)

    # 3. Categorical Health Status
    health_status = []
    for hs in health_score:
        if hs >= 70.0:
            health_status.append("Healthy")
        elif hs >= 30.0:
            health_status.append("Warning")
        else:
            health_status.append("Critical")

    assert (rul_risk >= 0.0).all() and (rul_risk <= 1.0).all(), "rul_risk out of [0, 1] bounds!"
    assert (health_score >= 0.0).all() and (health_score <= 100.0).all(), "health_score out of [0, 100] bounds!"

    return predicted_rul, rul_risk, health_score, health_status


def export_engine_health_summary(
    df_combined: pd.DataFrame,
    output_path: Union[str, Path] = "docs/engine_health_summary.csv"
) -> pd.DataFrame:
    """
    Generates engine-level summary aggregation for validation engines.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for u_id, group in df_combined.groupby("unit_id"):
        group_sorted = group.sort_values("cycle")
        final_row = group_sorted.iloc[-1]

        max_cycle = int(group_sorted["cycle"].max())
        mean_anom = float(group_sorted["anomaly_score"].mean())
        max_anom = float(group_sorted["anomaly_score"].max())
        anom_cnt = int(group_sorted["is_anomaly"].sum())
        anom_rate = float(anom_cnt / len(group_sorted))
        final_pred_rul = float(final_row["predicted_rul"])
        final_hs = float(final_row["health_score"])
        final_stat = str(final_row["health_status"])

        summary_rows.append({
            "unit_id": u_id,
            "max_cycle": max_cycle,
            "mean_anomaly_score": mean_anom,
            "max_anomaly_score": max_anom,
            "anomaly_count": anom_cnt,
            "anomaly_rate": anom_rate,
            "final_predicted_rul": final_pred_rul,
            "final_health_score": final_hs,
            "final_health_status": final_stat
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary = df_summary.sort_values("unit_id").reset_index(drop=True)
    df_summary.to_csv(output_path, index=False)
    print(f"[OK] Saved engine health summary to: {output_path}")

    return df_summary


def generate_anomaly_visualizations(
    df_combined: pd.DataFrame,
    output_dir: Union[str, Path] = "docs/figures/anomaly"
):
    """
    Generates 5 visualization figures under docs/figures/anomaly/.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Anomaly Score Distribution Plot
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.hist(df_combined["anomaly_score"], bins=50, color="#1f77b4", edgecolor="black", alpha=0.75)
    ax1.set_xlabel("Anomaly Score (-IsolationForest.score_samples)", fontweight="bold")
    ax1.set_ylabel("Observation Count", fontweight="bold")
    ax1.set_title("Validation Anomaly Score Distribution (Isolation Forest)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    fig1.tight_layout()
    fig1.savefig(output_dir / "anomaly_score_distribution.png", dpi=300)
    plt.close(fig1)

    # 2. Anomaly Scores Over Cycle
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sample_units = sorted(df_combined["unit_id"].unique())[:3]
    for uid in sample_units:
        sub = df_combined[df_combined["unit_id"] == uid].sort_values("cycle")
        ax2.plot(sub["cycle"], sub["anomaly_score"], label=f"Engine Unit {uid}")

    ax2.set_xlabel("Operating Cycle", fontweight="bold")
    ax2.set_ylabel("Anomaly Score (Higher = More Anomalous)", fontweight="bold")
    ax2.set_title("Anomaly Scores Trajectory Over Operating Cycles", fontweight="bold")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(output_dir / "anomaly_scores_over_cycle.png", dpi=300)
    plt.close(fig2)

    # 3. Health Score Over Cycle
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    for uid in sample_units:
        sub = df_combined[df_combined["unit_id"] == uid].sort_values("cycle")
        ax3.plot(sub["cycle"], sub["health_score"], label=f"Engine Unit {uid} Health Score")

    ax3.axhline(70, color="green", linestyle=":", label="Healthy Threshold (>=70)")
    ax3.axhline(30, color="red", linestyle=":", label="Critical Threshold (<30)")
    ax3.set_xlabel("Operating Cycle", fontweight="bold")
    ax3.set_ylabel("Machine Health Score (0-100)", fontweight="bold")
    ax3.set_title("Normalized Machine Health Score Trajectory", fontweight="bold")
    ax3.legend(loc="lower left")
    ax3.grid(True, linestyle="--", alpha=0.5)
    fig3.tight_layout()
    fig3.savefig(output_dir / "health_score_over_cycle.png", dpi=300)
    plt.close(fig3)

    # 4. Health Status Distribution
    fig4, ax4 = plt.subplots(figsize=(8, 6))
    counts = df_combined["health_status"].value_counts()
    categories = ["Healthy", "Warning", "Critical"]
    val_counts = [counts.get(cat, 0) for cat in categories]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]

    ax4.bar(categories, val_counts, color=colors, edgecolor="black", alpha=0.85)
    ax4.set_xlabel("Health Status Category", fontweight="bold")
    ax4.set_ylabel("Observation Count", fontweight="bold")
    ax4.set_title("Validation Health Status Distribution", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)

    for i, v in enumerate(val_counts):
        ax4.text(i, v + 20, f"{v:,}", ha="center", fontweight="bold")

    fig4.tight_layout()
    fig4.savefig(output_dir / "health_status_distribution.png", dpi=300)
    plt.close(fig4)

    # 5. Post-Hoc Validation Plot: Anomaly Score vs Actual RUL
    fig5, ax5 = plt.subplots(figsize=(9, 6))
    ax5.scatter(df_combined["actual_rul"], df_combined["anomaly_score"], alpha=0.3, color="#9467bd", s=15)
    ax5.set_xlabel("Actual Ground Truth RUL (cycles)", fontweight="bold")
    ax5.set_ylabel("Anomaly Score (Higher = More Anomalous)", fontweight="bold")
    ax5.set_title("Post-Hoc Validation: Anomaly Score vs. Actual RUL\n(Offline Analysis Only — Actual RUL not used in scoring)", fontsize=10, fontweight="bold")
    ax5.grid(True, linestyle="--", alpha=0.5)
    fig5.tight_layout()
    fig5.savefig(output_dir / "anomaly_score_vs_actual_rul.png", dpi=300)
    plt.close(fig5)

    print(f"[OK] Saved 5 anomaly and health visualization figures to: {output_dir}")


def run_anomaly_pipeline() -> Dict:
    """
    Executes complete Stage 10 Anomaly Detection & Health Assessment pipeline.
    """
    print("\n==================================================")
    print("STAGE 10: ANOMALY DETECTION & MACHINE HEALTH ASSESSMENT")
    print("==================================================")

    # 1. Load Data and Schema
    df_train, df_val, feature_schema, X_train, X_val = load_data_and_schema()

    # 2. Fit IsolationForest on X_train ONLY
    config = load_anomaly_config()
    model, train_min, train_max = fit_isolation_forest(X_train, config)

    # 3. Predict Anomalies & Risk on X_val
    anomaly_scores, is_anomaly, anomaly_risk = predict_anomalies(model, X_val, train_min, train_max)

    # 4. Calculate Machine Health Assessment (using predicted_rul from XGBoost)
    predicted_rul, rul_risk, health_score, health_status = calculate_health_assessment(
        df_val, X_val, anomaly_risk
    )

    # 5. Export validation predictions CSV
    df_anom_pred = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": df_val["rul"],
        "anomaly_score": anomaly_scores,
        "is_anomaly": is_anomaly
    })
    pred_path = Path("data/processed/CMAPSS/validation_anomaly_predictions.csv")
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    df_anom_pred.to_csv(pred_path, index=False)
    print(f"[OK] Saved validation anomaly predictions to: {pred_path}")

    # 6. Export combined results CSV
    df_combined = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": df_val["rul"],  # Offline validation only
        "predicted_rul": predicted_rul,
        "anomaly_score": anomaly_scores,
        "is_anomaly": is_anomaly,
        "rul_risk": rul_risk,
        "anomaly_risk": anomaly_risk,
        "health_score": health_score,
        "health_status": health_status
    })
    res_path = Path("docs/anomaly_detection_results.csv")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    df_combined.to_csv(res_path, index=False)
    print(f"[OK] Saved combined anomaly detection results to: {res_path}")

    # 7. Export engine-level health summary CSV
    df_engine_summary = export_engine_health_summary(df_combined)

    # 8. Generate Visualizations
    generate_anomaly_visualizations(df_combined)

    print("\n=== STAGE 10 ANOMALY & HEALTH ASSESSMENT SUMMARY REPORT ===")
    print(f"Training Rows Analyzed:     {len(df_train):,} (80 engines)")
    print(f"Validation Rows Analyzed:   {len(df_val):,} (20 unseen engines)")
    print(f"Features Used:              109 numeric features (unit_id & rul excluded)")
    print(f"IsolationForest Params:     n_estimators={config['n_estimators']}, contamination={config['contamination']}")
    print(f"Train Anomaly Bounds:       Min = {train_min:.4f} | Max = {train_max:.4f}")
    print(f"Validation Anomaly Count:   {int(is_anomaly.sum()):,} / {len(df_val):,} ({is_anomaly.mean()*100:.2f}%)")
    print(f"Mean Health Score:          {health_score.mean():.2f} / 100")
    print("\nHealth Status Distribution:")
    for stat, cnt in df_combined["health_status"].value_counts().items():
        print(f"  {stat:<10}: {cnt:,} observations ({cnt/len(df_val)*100:.2f}%)")

    return {
        "model": model,
        "train_min": train_min,
        "train_max": train_max,
        "df_combined": df_combined,
        "df_engine_summary": df_engine_summary
    }


if __name__ == "__main__":
    run_anomaly_pipeline()
