"""
Baseline RUL Modeling Module (`src.models.baseline_model`)
---------------------------------------------------------
Trains a RandomForestRegressor baseline model on leakage-safe engine-level
training data, validates on unseen validation engines, saves model artifacts
and feature schemas, and exports prediction outputs.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.models.evaluate import calculate_regression_metrics, generate_evaluation_plots


def load_model_config(config_path: Union[str, Path] = "configs/config.yaml") -> Dict:
    """
    Loads baseline model hyperparameters from YAML configuration.

    Parameters
    ----------
    config_path : Union[str, Path]
        Path to YAML config file.

    Returns
    -------
    Dict
        Hyperparameters dictionary for RandomForestRegressor.
    """
    default_params = {
        "n_estimators": 100,
        "max_depth": 15,
        "random_state": 42,
        "n_jobs": -1
    }

    config_path = Path(config_path)
    if config_path.exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if cfg and "models" in cfg and "baseline_random_forest" in cfg["models"]:
                    rf_cfg = cfg["models"]["baseline_random_forest"]
                    default_params.update(rf_cfg)
        except Exception:
            pass  # Fallback to default params

    return default_params


def load_train_val_datasets(
    train_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads train and validation CSV datasets separately.

    Parameters
    ----------
    train_path : Union[str, Path]
        Path to training CSV dataset.
    val_path : Union[str, Path]
        Path to validation CSV dataset.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (df_train, df_val) DataFrames.
    """
    train_path = Path(train_path)
    val_path = Path(val_path)

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at: {val_path}")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    return df_train, df_val


def prepare_features_and_target(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    target_col: str = "rul",
    exclude_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """
    Extracts feature matrices X and target vectors y for train and validation splits.

    Requirements & Verification:
    - Excludes 'unit_id' (engine identifier) and 'rul' (target).
    - Selects numeric feature columns only.
    - Asserts that resulting train and validation feature columns are identical in name and order.
    - Asserts that exactly 109 features are selected for current 111-column engineered dataset.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training telemetry DataFrame.
    df_val : pd.DataFrame
        Validation telemetry DataFrame.
    target_col : str
        Name of target column (default 'rul').
    exclude_cols : Optional[List[str]]
        Explicit columns to exclude from feature set X.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]
        (X_train, y_train, X_val, y_val, feature_names)
    """
    if exclude_cols is None:
        exclude_cols = ["unit_id", target_col]
    elif target_col not in exclude_cols:
        exclude_cols.append(target_col)

    # Filter out excluded columns and select numeric columns only
    train_feature_cols = [
        col for col in df_train.columns
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(df_train[col])
    ]
    val_feature_cols = [
        col for col in df_val.columns
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(df_val[col])
    ]

    # Assert train and validation feature schemas match identically
    assert train_feature_cols == val_feature_cols, (
        "Feature schema mismatch between train and validation datasets!"
    )

    # Assert exactly 109 features are selected for current 111-column dataset
    if len(df_train.columns) == 111:
        assert len(train_feature_cols) == 109, (
            f"Expected exactly 109 feature columns for 111-column dataset, got {len(train_feature_cols)}!"
        )

    # Verify no target-derived feature is accidentally included in X
    assert target_col not in train_feature_cols, f"Data leakage! Target column '{target_col}' found in feature set X!"
    assert "unit_id" not in train_feature_cols, "Data leakage! Identifier 'unit_id' found in feature set X!"

    X_train = df_train[train_feature_cols].copy()
    y_train = df_train[target_col].copy()
    X_val = df_val[train_feature_cols].copy()
    y_val = df_val[target_col].copy()

    return X_train, y_train, X_val, y_val, train_feature_cols


def train_baseline_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict] = None
) -> RandomForestRegressor:
    """
    Trains a RandomForestRegressor baseline model ONLY on the training dataset.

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
    RandomForestRegressor
        Fitted scikit-learn model object.
    """
    if params is None:
        params = load_model_config()

    print(f"Training RandomForestRegressor model with params: {params} ...")
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    print("[OK] Model training completed successfully.")

    return model


def save_model_artifacts(
    model: RandomForestRegressor,
    feature_schema: List[str],
    model_output_path: Union[str, Path] = "models/rul_baseline_random_forest.joblib",
    schema_output_path: Union[str, Path] = "models/rul_feature_schema.json"
) -> Tuple[Path, Path]:
    """
    Saves trained model binary and feature schema JSON file.

    Parameters
    ----------
    model : RandomForestRegressor
        Fitted model.
    feature_schema : List[str]
        Ordered list of feature names used during training.
    model_output_path : Union[str, Path]
        Path for joblib model file.
    schema_output_path : Union[str, Path]
        Path for feature schema JSON file.

    Returns
    -------
    Tuple[Path, Path]
        (model_path, schema_path)
    """
    model_output_path = Path(model_output_path)
    schema_output_path = Path(schema_output_path)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    schema_output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Save Joblib Model
    joblib.dump(model, model_output_path)

    # 2. Save Feature Schema JSON
    schema_dict = {
        "num_features": len(feature_schema),
        "target": "rul",
        "features": feature_schema
    }
    with open(schema_output_path, "w", encoding="utf-8") as f:
        json.dump(schema_dict, f, indent=2)

    print(f"[OK] Saved model binary to: {model_output_path}")
    print(f"[OK] Saved feature schema JSON to: {schema_output_path}")

    return model_output_path, schema_output_path


def generate_validation_predictions(
    model: RandomForestRegressor,
    df_val: pd.DataFrame,
    feature_schema: List[str],
    output_filepath: Union[str, Path] = "data/processed/CMAPSS/validation_predictions.csv"
) -> pd.DataFrame:
    """
    Computes RUL predictions on unseen validation data and exports prediction CSV.

    Required Columns in Output:
    - unit_id
    - cycle
    - actual_rul
    - predicted_rul
    - prediction_error (actual_rul - predicted_rul)

    Sanity Checks:
    - Zero NaN or Infinite prediction values.
    - Prediction row count matches validation row count exactly.
    - Preserves unit_id and cycle.

    Parameters
    ----------
    model : RandomForestRegressor
        Fitted model.
    df_val : pd.DataFrame
        Validation dataset DataFrame.
    feature_schema : List[str]
        Ordered feature column names.
    output_filepath : Union[str, Path]
        CSV destination path.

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
    assert not np.isnan(y_pred).any(), "NaN values found in validation predictions!"
    assert np.isfinite(y_pred).all(), "Infinite values found in validation predictions!"
    assert len(y_pred) == len(df_val), (
        f"Prediction count ({len(y_pred)}) does not match validation rows ({len(df_val)})!"
    )

    pred_df = pd.DataFrame({
        "unit_id": df_val["unit_id"],
        "cycle": df_val["cycle"],
        "actual_rul": df_val["rul"],
        "predicted_rul": y_pred,
        "prediction_error": df_val["rul"] - y_pred
    })

    pred_df.to_csv(output_filepath, index=False)
    print(f"[OK] Saved validation predictions to: {output_filepath}")

    return pred_df


def run_baseline_pipeline(
    train_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_train.csv",
    val_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    config_path: Union[str, Path] = "configs/config.yaml"
) -> Dict:
    """
    Orchestrates baseline training, validation scoring, artifact persistence,
    plot generation, and metric reporting.

    Returns
    -------
    Dict
        Dictionary containing actual evaluation metrics and pipeline metadata.
    """
    # 1. Load Datasets
    df_train, df_val = load_train_val_datasets(train_path, val_path)

    # 2. Extract & Validate Feature Matrices (Excludes unit_id and rul)
    X_train, y_train, X_val, y_val, feature_schema = prepare_features_and_target(df_train, df_val)

    # 3. Load Hyperparameters & Fit Model ONLY on Training Set
    params = load_model_config(config_path)
    model = train_baseline_random_forest(X_train, y_train, params)

    # 4. Save Model Artifacts
    model_path, schema_path = save_model_artifacts(model, feature_schema)

    # 5. Compute Validation Predictions & Export CSV
    val_preds_df = generate_validation_predictions(model, df_val, feature_schema)

    # 6. Evaluate Performance Metrics
    metrics = calculate_regression_metrics(val_preds_df["actual_rul"], val_preds_df["predicted_rul"])

    # 7. Generate Evaluation Figures
    plot_files = generate_evaluation_plots(val_preds_df, output_dir="docs/figures")

    # Print Full Stage 6 Execution Summary
    print("\n=== STAGE 6 BASELINE RUL MODELING REPORT ===")
    print(f"Model Type:               RandomForestRegressor")
    print(f"Features Used:            {len(feature_schema)} numeric features")
    print(f"Training Engines:         {len(df_train['unit_id'].unique())} engines")
    print(f"Validation Engines:       {len(df_val['unit_id'].unique())} unseen engines")
    print(f"Training Rows:            {len(df_train):,}")
    print(f"Validation Rows:          {len(df_val):,}")
    print(f"MAE (Mean Abs Error):     {metrics['mae']:.4f}")
    print(f"RMSE (Root Mean Sq Error):{metrics['rmse']:.4f}")
    print(f"R² Score:                 {metrics['r2']:.4f}")
    print(f"Model Saved:              {model_path}")
    print(f"Schema Saved:             {schema_path}")

    return {
        "metrics": metrics,
        "feature_count": len(feature_schema),
        "train_engines": len(df_train['unit_id'].unique()),
        "val_engines": len(df_val['unit_id'].unique()),
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "model_path": str(model_path),
        "schema_path": str(schema_path)
    }


if __name__ == "__main__":
    run_baseline_pipeline()
