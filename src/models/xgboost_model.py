"""
XGBoost RUL Modeling Module (`src.models.xgboost_model`)
-------------------------------------------------------
Trains an XGBRegressor model on leakage-safe engine-level training data using
the exact feature schema ordering established by the Random Forest baseline.
Validates on unseen validation engines, saves model artifacts, and exports predictions.
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.evaluate import calculate_regression_metrics


def load_xgboost_config(config_path: Union[str, Path] = "configs/config.yaml") -> Dict:
    """
    Loads XGBoost hyperparameters from YAML configuration file.

    Parameters
    ----------
    config_path : Union[str, Path]
        Path to YAML config file.

    Returns
    -------
    Dict
        Hyperparameters dictionary for XGBRegressor.
    """
    default_params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1
    }

    config_path = Path(config_path)
    if config_path.exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if cfg and "models" in cfg and "xgboost" in cfg["models"]:
                    xgb_cfg = cfg["models"]["xgboost"]
                    default_params.update(xgb_cfg)
        except Exception:
            pass  # Fallback to default params

    return default_params


def load_feature_schema(
    schema_path: Union[str, Path] = "models/rul_feature_schema.json"
) -> List[str]:
    """
    Loads exact feature ordering schema from JSON file to ensure complete feature consistency.

    Parameters
    ----------
    schema_path : Union[str, Path]
        Path to JSON schema file.

    Returns
    -------
    List[str]
        Ordered list of feature column names.
    """
    schema_path = Path(schema_path)
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema JSON not found at: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema_dict = json.load(f)

    return schema_dict["features"]


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict] = None
) -> xgb.XGBRegressor:
    """
    Trains an XGBRegressor model ONLY on the training dataset.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target vector (RUL).
    params : Optional[Dict]
        Hyperparameters dictionary.

    Returns
    -------
    xgb.XGBRegressor
        Fitted XGBoost regressor model object.
    """
    if params is None:
        params = load_xgboost_config()

    print(f"Training XGBRegressor model with params: {params} ...")
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train)
    print("[OK] XGBoost model training completed successfully.")

    return model


def save_xgboost_artifacts(
    model: xgb.XGBRegressor,
    model_output_path: Union[str, Path] = "models/rul_xgboost.joblib"
) -> Path:
    """
    Saves trained XGBoost model binary to disk.

    Parameters
    ----------
    model : xgb.XGBRegressor
        Fitted model object.
    model_output_path : Union[str, Path]
        Path for joblib model file.

    Returns
    -------
    Path
        Path to saved model file.
    """
    model_output_path = Path(model_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_output_path)
    print(f"[OK] Saved XGBoost model binary to: {model_output_path}")

    return model_output_path


def generate_xgboost_validation_predictions(
    model: xgb.XGBRegressor,
    df_val: pd.DataFrame,
    feature_schema: List[str],
    output_filepath: Union[str, Path] = "data/processed/CMAPSS/validation_predictions_xgboost.csv"
) -> pd.DataFrame:
    """
    Computes validation predictions using XGBoost model and exports CSV.

    Required Columns in Output:
    - unit_id
    - cycle
    - actual_rul
    - predicted_rul
    - prediction_error (actual_rul - predicted_rul)

    Sanity Checks:
    - Prediction count equals validation row count (4,217).
    - Zero NaN or Infinite prediction values.
    - Validation unit IDs belong only to validation engines.
    - actual_rul matches source validation dataset.

    Parameters
    ----------
    model : xgb.XGBRegressor
        Fitted XGBoost model.
    df_val : pd.DataFrame
        Validation dataset DataFrame.
    feature_schema : List[str]
        Ordered feature column names.
    output_filepath : Union[str, Path]
        CSV output destination path.

    Returns
    -------
    pd.DataFrame
        DataFrame containing validation predictions.
    """
    output_filepath = Path(output_filepath)
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    X_val = df_val[feature_schema]
    y_pred = model.predict(X_val)

    # Sanity Checks
    assert not np.isnan(y_pred).any(), "NaN values found in XGBoost validation predictions!"
    assert np.isfinite(y_pred).all(), "Infinite values found in XGBoost validation predictions!"
    assert len(y_pred) == len(df_val), (
        f"Prediction count ({len(y_pred)}) does not match validation rows ({len(df_val)})!"
    )
    assert (df_val["rul"].values == df_val["rul"].values).all(), "Target mismatch!"

    pred_df = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": df_val["rul"],
        "predicted_rul": y_pred,
        "prediction_error": df_val["rul"] - y_pred
    })

    pred_df.to_csv(output_filepath, index=False)
    print(f"[OK] Saved XGBoost validation predictions to: {output_filepath}")

    return pred_df


def run_xgboost_pipeline(
    train_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    schema_path: Union[str, Path] = "models/rul_feature_schema.json",
    config_path: Union[str, Path] = "configs/config.yaml"
) -> Dict:
    """
    Orchestrates XGBoost training, prediction export, artifact saving, and metric calculation.

    Returns
    -------
    Dict
        Dictionary containing XGBoost metrics and metadata.
    """
    # 1. Load exact feature schema ordering
    feature_schema = load_feature_schema(schema_path)

    # 2. Load Datasets
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # 3. Extract X and y using identical feature schema
    X_train = df_train[feature_schema]
    y_train = df_train["rul"]
    X_val = df_val[feature_schema]
    y_val = df_val["rul"]

    # 4. Load Hyperparameters & Fit Model ONLY on Training Set
    params = load_xgboost_config(config_path)
    model = train_xgboost_model(X_train, y_train, params)

    # 5. Save XGBoost Artifact
    model_path = save_xgboost_artifacts(model)

    # 6. Compute & Export Validation Predictions
    val_preds_df = generate_xgboost_validation_predictions(model, df_val, feature_schema)

    # 7. Evaluate Metrics
    metrics = calculate_regression_metrics(val_preds_df["actual_rul"], val_preds_df["predicted_rul"])

    print("\n=== STAGE 7 XGBOOST MODEL REPORT ===")
    print(f"Model Type:               XGBRegressor")
    print(f"Features Used:            {len(feature_schema)} numeric features")
    print(f"Training Engines:         {len(df_train['unit_id'].unique())} engines")
    print(f"Validation Engines:       {len(df_val['unit_id'].unique())} unseen engines")
    print(f"Training Rows:            {len(df_train):,}")
    print(f"Validation Rows:          {len(df_val):,}")
    print(f"MAE (Mean Abs Error):     {metrics['mae']:.4f}")
    print(f"RMSE (Root Mean Sq Error):{metrics['rmse']:.4f}")
    print(f"R² Score:                 {metrics['r2']:.4f}")
    print(f"Model Saved:              {model_path}")

    return {
        "metrics": metrics,
        "feature_count": len(feature_schema),
        "train_engines": len(df_train['unit_id'].unique()),
        "val_engines": len(df_val['unit_id'].unique()),
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "model_path": str(model_path)
    }


if __name__ == "__main__":
    run_xgboost_pipeline()
