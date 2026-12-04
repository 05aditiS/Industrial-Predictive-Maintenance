"""
Simulated Real-Time Inference Engine (`src.inference.realtime_engine`)
---------------------------------------------------------------------
Provides a stateful, streaming inference engine that ingests multi-sensor turbofan
telemetry cycle-by-cycle without future data leakage. Computes strictly causal
time-series features over a rolling window, generates real-time Remaining Useful Life
(RUL) predictions with XGBoost, computes anomaly risk with Isolation Forest, and
evaluates normalized machine health scores and operational health statuses.

Operational Invariant:
- Ground truth `rul` is NEVER required or consumed as an operational inference input.
- Past and current observations (<= t) are strictly isolated per `unit_id`.
- Future observations (> t) NEVER participate in feature generation or scoring for cycle t.
"""

import sys
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.features.engineering import DEFAULT_SENSOR_COLUMNS, _calc_causal_slope
from src.models.xgboost_model import load_feature_schema


# Expected operational settings and sensor definitions
SETTING_COLUMNS: List[str] = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS: List[str] = [f"s_{i}" for i in range(1, 22)]
REQUIRED_RAW_COLUMNS: List[str] = ["unit_id", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS


@dataclass
class InferenceResult:
    """
    Structured outcome of a single-cycle streaming inference evaluation.

    Attributes
    ----------
    unit_id : int
        Engine identifier.
    cycle : int
        Operational cycle number.
    predicted_rul : Optional[float]
        Predicted Remaining Useful Life from primary XGBoost model.
    rul_lower, rul_upper : Optional[float]
        Calibrated prediction interval for RUL (default 90%), available when the
        interval model (models/rul_interval_model.joblib) is present.
    anomaly_score : Optional[float]
        Inverted Isolation Forest anomaly score (-score_samples). Higher = more anomalous.
    is_anomaly : Optional[int]
        Binary anomaly indicator (1 = anomalous, 0 = normal).
    anomaly_risk : Optional[float]
        Train-normalized anomaly risk clipped to [0.0, 1.0].
    rul_risk : Optional[float]
        Normalized RUL risk clipped to [0.0, 1.0] (reference: 125 cycles).
    health_score : Optional[float]
        Composite health index clipped to [0.0, 100.0].
    health_status : Optional[str]
        Categorical health level: 'Healthy' (>=70), 'Warning' (30-70), 'Critical' (<30).
    ready : bool
        True if the cycle was successfully scored; False during warm-up or on error.
    status : str
        Execution status code ('SCORED', 'WARMUP', 'ERROR').
    reason : Optional[str]
        Diagnostic explanation if status is not 'SCORED'.
    features : Optional[Dict[str, float]]
        The exact 109-feature vector generated for this cycle.
    """
    unit_id: int
    cycle: int
    predicted_rul: Optional[float] = None
    rul_lower: Optional[float] = None
    rul_upper: Optional[float] = None
    anomaly_score: Optional[float] = None
    is_anomaly: Optional[int] = None
    anomaly_risk: Optional[float] = None
    rul_risk: Optional[float] = None
    health_score: Optional[float] = None
    health_status: Optional[str] = None
    ready: bool = True
    status: str = "SCORED"
    reason: Optional[str] = None
    features: Optional[Dict[str, float]] = None

    def to_dict(self, include_features: bool = False) -> Dict[str, Any]:
        """
        Converts InferenceResult to a standard dictionary.

        Parameters
        ----------
        include_features : bool
            Whether to include the full 109-feature dictionary in the output.

        Returns
        -------
        Dict[str, Any]
            Dictionary representation of the inference result.
        """
        d = asdict(self)
        if not include_features:
            d.pop("features", None)
        return d


class RealTimeInferenceEngine:
    """
    Stateful real-time inference engine for industrial turbofan telemetry.

    Maintains sequential observation history per engine unit, computes 109 causal
    time-series features matching the trained schema, and evaluates both regression
    (RUL) and anomaly detection models to produce composite health indicators.
    """

    def __init__(
        self,
        rul_model_path: Union[str, Path] = "models/rul_xgboost.joblib",
        schema_path: Union[str, Path] = "models/rul_feature_schema.json",
        anomaly_model_path: Union[str, Path] = "models/anomaly_isolation_forest.joblib",
        anomaly_metadata_path: Union[str, Path] = "models/anomaly_scaler_metadata.json",
        window_size: int = 10,
        min_warmup_cycles: int = 1,
        interval_model_path: Optional[Union[str, Path]] = "auto",
    ):
        """
        Initializes the inference engine and preloads all required ML artifacts.

        Parameters
        ----------
        rul_model_path : Union[str, Path]
            Path to trained XGBoost regressor binary.
        schema_path : Union[str, Path]
            Path to JSON schema specifying exact 109 feature names and ordering.
        anomaly_model_path : Union[str, Path]
            Path to trained Isolation Forest binary.
        anomaly_metadata_path : Union[str, Path]
            Path to JSON metadata containing train-derived normalization bounds.
        window_size : int
            Rolling window size for time-series features (default: 10).
        min_warmup_cycles : int
            Minimum cycles required before producing predictions (default: 1).
            In Stage 4, min_periods=1 was used during training, enabling valid scoring
            from cycle 1 onwards. If set > 1, cycles < min_warmup_cycles return WARMUP.
        interval_model_path : Optional[Union[str, Path]]
            RUL prediction-interval model (`src.models.rul_intervals`). "auto" loads
            `rul_interval_model.joblib` next to the RUL model if it exists; None
            disables intervals; an explicit path must exist.
        """
        self.rul_model_path = Path(rul_model_path)
        self.schema_path = Path(schema_path)
        self.anomaly_model_path = Path(anomaly_model_path)
        self.anomaly_metadata_path = Path(anomaly_metadata_path)
        self.window_size = int(window_size)
        self.min_warmup_cycles = int(min_warmup_cycles)

        # 1. Load Feature Schema
        self.feature_schema = load_feature_schema(self.schema_path)
        assert len(self.feature_schema) == 109, (
            f"Expected 109 features in schema, found {len(self.feature_schema)}"
        )
        assert "unit_id" not in self.feature_schema, "Leakage hazard: unit_id in feature schema!"
        assert "rul" not in self.feature_schema, "Leakage hazard: rul in feature schema!"

        # 2. Load Trained XGBoost Model
        if not self.rul_model_path.exists():
            raise FileNotFoundError(f"RUL model artifact not found at: {self.rul_model_path}")
        self.rul_model = joblib.load(self.rul_model_path)

        # 3. Load Trained Isolation Forest Model
        if not self.anomaly_model_path.exists():
            raise FileNotFoundError(f"Anomaly model artifact not found at: {self.anomaly_model_path}")
        self.anomaly_model = joblib.load(self.anomaly_model_path)

        # 4. Load Train-Derived Anomaly Normalization Metadata
        if not self.anomaly_metadata_path.exists():
            raise FileNotFoundError(f"Anomaly metadata not found at: {self.anomaly_metadata_path}")
        with open(self.anomaly_metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.train_min_anomaly_score = float(meta["train_min_anomaly_score"])
        self.train_max_anomaly_score = float(meta["train_max_anomaly_score"])
        self.anomaly_denom = (
            self.train_max_anomaly_score - self.train_min_anomaly_score
            if self.train_max_anomaly_score != self.train_min_anomaly_score
            else 1.0
        )

        # 5. Optional RUL Prediction-Interval Model
        self.interval_model_path: Optional[Path] = None
        self.interval_model: Optional[Dict[str, Any]] = None
        if interval_model_path == "auto":
            candidate = self.rul_model_path.parent / "rul_interval_model.joblib"
            if candidate.exists():
                self.interval_model_path = candidate
        elif interval_model_path is not None:
            self.interval_model_path = Path(interval_model_path)
            if not self.interval_model_path.exists():
                raise FileNotFoundError(f"Interval model not found at: {self.interval_model_path}")
        if self.interval_model_path is not None:
            self.interval_model = joblib.load(self.interval_model_path)
            if list(self.interval_model["feature_schema"]) != list(self.feature_schema):
                raise ValueError("Interval model feature schema does not match the RUL feature schema.")

        # 6. Internal State Storage (per unit_id)
        # Format: unit_id -> list of raw observation dictionaries (up to window_size)
        self._buffers: Dict[int, List[Dict[str, float]]] = {}
        # Format: unit_id -> last seen cycle integer
        self._last_cycles: Dict[int, int] = {}
        # Format: unit_id -> total cycles ingested
        self._cycle_counts: Dict[int, int] = {}

    @property
    def active_units(self) -> List[int]:
        """Returns list of unit_ids currently tracked in memory."""
        return sorted(list(self._buffers.keys()))

    def reset_engine(self, unit_id: int) -> None:
        """
        Clears telemetry buffer and state for a specific engine unit.

        Parameters
        ----------
        unit_id : int
            Engine identifier to reset.
        """
        self._buffers.pop(unit_id, None)
        self._last_cycles.pop(unit_id, None)
        self._cycle_counts.pop(unit_id, None)

    def reset_all(self) -> None:
        """Clears state for all tracked engines."""
        self._buffers.clear()
        self._last_cycles.clear()
        self._cycle_counts.clear()

    def get_engine_state(self, unit_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieves internal telemetry buffer diagnostics for a specific unit.

        Parameters
        ----------
        unit_id : int
            Engine identifier.

        Returns
        -------
        Optional[Dict[str, Any]]
            State summary or None if unit is not tracked.
        """
        if unit_id not in self._buffers:
            return None
        return {
            "unit_id": unit_id,
            "buffer_length": len(self._buffers[unit_id]),
            "last_cycle": self._last_cycles.get(unit_id),
            "total_cycles_ingested": self._cycle_counts.get(unit_id, 0)
        }

    def _validate_raw_observation(
        self,
        observation: Union[Dict[str, Any], pd.Series]
    ) -> Tuple[int, int, Dict[str, float]]:
        """
        Validates raw observation inputs and extracts numerical values.

        Enforces:
        - Presence of unit_id and cycle.
        - Presence of all 3 operational settings and 21 sensors.
        - Numerical validity (no NaNs, non-numerics, or infs).
        - Monotonic cycle ordering (cycle > last_cycle).
        """
        if isinstance(observation, pd.Series):
            obs_dict = observation.to_dict()
        elif isinstance(observation, dict):
            obs_dict = observation
        else:
            raise TypeError(f"Unsupported observation type: {type(observation)}. Expected dict or pd.Series.")

        # Check required fields
        for col in REQUIRED_RAW_COLUMNS:
            if col not in obs_dict:
                raise ValueError(f"Missing required telemetry field: '{col}'")

        try:
            unit_id = int(obs_dict["unit_id"])
            cycle = int(obs_dict["cycle"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid non-integer unit_id or cycle: {exc}") from exc

        # Strict sequential cycle ordering
        if unit_id in self._last_cycles:
            last_c = self._last_cycles[unit_id]
            if cycle <= last_c:
                raise ValueError(
                    f"Out-of-order or duplicate cycle detected for Unit {unit_id}! "
                    f"Incoming cycle {cycle} <= last cycle {last_c}."
                )

        # Validate settings and sensors
        cleaned_obs: Dict[str, float] = {"cycle": float(cycle)}
        for col in SETTING_COLUMNS + SENSOR_COLUMNS:
            val = obs_dict[col]
            try:
                val_f = float(val)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Non-numeric value in telemetry field '{col}': {val}") from exc

            if np.isnan(val_f) or np.isinf(val_f):
                raise ValueError(f"NaN or Inf encountered in telemetry field '{col}': {val}")

            cleaned_obs[col] = val_f

        return unit_id, cycle, cleaned_obs

    def _compute_causal_features(
        self,
        unit_id: int,
        cleaned_obs: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Generates 109 causal time-series features matching the Stage 4 batch methodology.

        Parameters
        ----------
        unit_id : int
            Engine identifier.
        cleaned_obs : Dict[str, float]
            Validated raw observation for current cycle.

        Returns
        -------
        Dict[str, float]
            Complete feature dictionary covering all 109 schema features.
        """
        buffer = self._buffers[unit_id]
        buf_df = pd.DataFrame(buffer)

        feat_vec: Dict[str, float] = {}

        # 1. Base Features
        feat_vec["cycle"] = cleaned_obs["cycle"]
        for s in SETTING_COLUMNS:
            feat_vec[s] = cleaned_obs[s]
        for s in SENSOR_COLUMNS:
            feat_vec[s] = cleaned_obs[s]

        # 2. Causal Rolling Metrics across active degradation sensors
        for col in DEFAULT_SENSOR_COLUMNS:
            series = buf_df[col]
            n_obs = len(series)

            # Rolling Mean (min_periods=1)
            feat_vec[f"{col}_mean_{self.window_size}"] = float(series.mean())

            # Rolling Std (min_periods=1, fillna(0.0))
            if n_obs > 1:
                feat_vec[f"{col}_std_{self.window_size}"] = float(series.std(ddof=1))
            else:
                feat_vec[f"{col}_std_{self.window_size}"] = 0.0

            # Rolling RMS (Root Mean Square)
            feat_vec[f"{col}_rms_{self.window_size}"] = float(np.sqrt((series ** 2).mean()))

            # Rolling Kurtosis (sample kurtosis, N<4 produces NaN -> 0.0)
            # Constant windows are pinned to 0.0 (see src/features/engineering.py).
            k = series.kurt() if series.max() > series.min() else 0.0
            feat_vec[f"{col}_kurt_{self.window_size}"] = 0.0 if pd.isna(k) else float(k)

            # Difference: s(t) - s(t-1)
            if n_obs > 1:
                feat_vec[f"{col}_diff"] = float(series.iloc[-1] - series.iloc[-2])
            else:
                feat_vec[f"{col}_diff"] = 0.0

            # Trend / Linear Slope over window
            feat_vec[f"{col}_trend_{self.window_size}"] = float(_calc_causal_slope(series.values))

        return feat_vec

    def ingest_observation(
        self,
        observation: Union[Dict[str, Any], pd.Series]
    ) -> InferenceResult:
        """
        Ingests a single raw telemetry packet and returns real-time inference results.

        Parameters
        ----------
        observation : Union[Dict[str, Any], pd.Series]
            Raw telemetry packet containing unit_id, cycle, settings, and sensors.
            Ground truth 'rul' is NOT required and is ignored if passed.

        Returns
        -------
        InferenceResult
            Structured result containing predicted RUL, anomaly score, risks, and health status.
        """
        # 1. Input Validation
        unit_id, cycle, cleaned_obs = self._validate_raw_observation(observation)

        # 2. Update Engine Buffer (sliding window up to window_size)
        if unit_id not in self._buffers:
            self._buffers[unit_id] = []
            self._cycle_counts[unit_id] = 0

        self._buffers[unit_id].append(cleaned_obs)
        if len(self._buffers[unit_id]) > self.window_size:
            self._buffers[unit_id].pop(0)

        self._last_cycles[unit_id] = cycle
        self._cycle_counts[unit_id] += 1
        total_seen = self._cycle_counts[unit_id]

        # 3. Handle Warm-up Policy
        if total_seen < self.min_warmup_cycles:
            return InferenceResult(
                unit_id=unit_id,
                cycle=cycle,
                ready=False,
                status="WARMUP",
                reason=(
                    f"Insufficient cycle history: {total_seen} cycles seen, "
                    f"minimum warmup required is {self.min_warmup_cycles}."
                )
            )

        # 4. Generate Causal Feature Vector
        feature_dict = self._compute_causal_features(unit_id, cleaned_obs)

        # 5. Align Features with Trained 109-Feature Schema
        feature_values = [feature_dict[feat_name] for feat_name in self.feature_schema]
        X_df = pd.DataFrame([feature_values], columns=self.feature_schema)

        # 6. RUL Inference (XGBoost)
        pred_rul = float(self.rul_model.predict(X_df)[0])

        # 6b. Calibrated RUL prediction interval (optional)
        rul_lower: Optional[float] = None
        rul_upper: Optional[float] = None
        if self.interval_model is not None:
            from src.models.rul_intervals import predict_interval
            lo, hi = predict_interval(self.interval_model, X_df, point=np.array([pred_rul]))
            rul_lower, rul_upper = float(lo[0]), float(hi[0])

        # 7. Anomaly Inference (Isolation Forest)
        raw_score = float(self.anomaly_model.score_samples(X_df)[0])
        anomaly_score = -raw_score  # Higher score = more anomalous
        is_anomaly = int(self.anomaly_model.predict(X_df)[0] == -1)

        # 8. Anomaly Risk Normalization (Train-derived bounds)
        anomaly_risk = float(
            np.clip(
                (anomaly_score - self.train_min_anomaly_score) / self.anomaly_denom,
                0.0,
                1.0
            )
        )

        # 9. RUL Risk Calculation (125-cycle heuristic reference)
        rul_risk = float(np.clip(1.0 - (pred_rul / 125.0), 0.0, 1.0))

        # 10. Composite Health Assessment (50/50 baseline weighting)
        combined_risk = 0.5 * anomaly_risk + 0.5 * rul_risk
        health_score = float(np.clip((1.0 - combined_risk) * 100.0, 0.0, 100.0))

        # 11. Categorical Health Status
        if health_score >= 70.0:
            health_status = "Healthy"
        elif health_score >= 30.0:
            health_status = "Warning"
        else:
            health_status = "Critical"

        return InferenceResult(
            unit_id=unit_id,
            cycle=cycle,
            predicted_rul=pred_rul,
            rul_lower=rul_lower,
            rul_upper=rul_upper,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly,
            anomaly_risk=anomaly_risk,
            rul_risk=rul_risk,
            health_score=health_score,
            health_status=health_status,
            ready=True,
            status="SCORED",
            reason=None,
            features=feature_dict
        )


def replay_engine_stream(
    engine: RealTimeInferenceEngine,
    val_data_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    unit_id: int = 3,
    output_csv: Optional[Union[str, Path]] = "docs/realtime_inference_demo.csv"
) -> pd.DataFrame:
    """
    Executes deterministic chronological replay of an engine's telemetry through the inference engine.

    Parameters
    ----------
    engine : RealTimeInferenceEngine
        Initialized real-time inference engine.
    val_data_path : Union[str, Path]
        Path to validation dataset containing raw telemetry columns.
    unit_id : int
        Engine identifier to replay (default: Unit 3).
    output_csv : Optional[Union[str, Path]]
        Destination path for generated streaming CSV artifact.

    Returns
    -------
    pd.DataFrame
        DataFrame containing cycle-by-cycle inference results.
    """
    val_data_path = Path(val_data_path)
    if not val_data_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at: {val_data_path}")

    df_val = pd.read_csv(val_data_path)
    df_unit = df_val[df_val["unit_id"] == unit_id].sort_values("cycle").reset_index(drop=True)

    if len(df_unit) == 0:
        raise ValueError(f"Engine unit_id={unit_id} not found in {val_data_path}!")

    print(f"Replaying Unit {unit_id} ({len(df_unit)} cycles) through RealTimeInferenceEngine ...")
    engine.reset_engine(unit_id)

    results: List[Dict[str, Any]] = []

    for _, row in df_unit.iterrows():
        # Strip 'rul' target if present to strictly enforce operational boundaries
        raw_packet = {col: row[col] for col in REQUIRED_RAW_COLUMNS}

        res = engine.ingest_observation(raw_packet)
        res_dict = res.to_dict(include_features=False)

        # For offline evaluation only, attach actual_rul
        if "rul" in row:
            res_dict["actual_rul"] = float(row["rul"])

        results.append(res_dict)

    df_results = pd.DataFrame(results)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_results.to_csv(out_path, index=False)
        print(f"[OK] Saved real-time streaming demonstration to: {out_path}")

    return df_results


def validate_batch_vs_realtime_parity(
    engine: RealTimeInferenceEngine,
    val_data_path: Union[str, Path] = "data/processed/CMAPSS/train_engineered_val.csv",
    unit_id: int = 3,
    tolerance: float = 1e-4
) -> Dict[str, Any]:
    """
    Rigorously validates numerical parity between the batch engineered validation dataset
    and the real-time sliding-buffer inference pipeline for an engine.

    Checks:
    - Feature names and ordering match schema exactly.
    - Max feature difference across all 109 features across all cycles < tolerance.
    - Max XGBoost predicted RUL difference < tolerance.
    - Max Isolation Forest anomaly score difference < tolerance.
    - Anomaly flag agreement rate is 100%.
    - Max Health score difference < tolerance.
    - Health status agreement rate is 100%.

    Parameters
    ----------
    engine : RealTimeInferenceEngine
        Initialized inference engine.
    val_data_path : Union[str, Path]
        Path to batch engineered validation dataset.
    unit_id : int
        Unit identifier to validate against.
    tolerance : float
        Acceptable absolute floating-point tolerance (default: 1e-4).

    Returns
    -------
    Dict[str, Any]
        Parity validation report.
    """
    val_data_path = Path(val_data_path)
    df_val = pd.read_csv(val_data_path)
    df_unit = df_val[df_val["unit_id"] == unit_id].sort_values("cycle").reset_index(drop=True)

    # 1. Compute batch predictions
    schema = engine.feature_schema
    X_batch = df_unit[schema]
    batch_rul = engine.rul_model.predict(X_batch)
    batch_raw_scores = engine.anomaly_model.score_samples(X_batch)
    batch_anom_scores = -batch_raw_scores
    batch_is_anom = (engine.anomaly_model.predict(X_batch) == -1).astype(int)
    batch_anom_risk = np.clip(
        (batch_anom_scores - engine.train_min_anomaly_score) / engine.anomaly_denom,
        0.0,
        1.0
    )
    batch_rul_risk = np.clip(1.0 - (batch_rul / 125.0), 0.0, 1.0)
    batch_hs = np.clip((1.0 - (0.5 * batch_anom_risk + 0.5 * batch_rul_risk)) * 100.0, 0.0, 100.0)

    # 2. Reset and replay sequentially
    engine.reset_engine(unit_id)
    max_feat_diff = 0.0
    max_feat_name = ""
    max_rul_diff = 0.0
    max_anom_diff = 0.0
    max_hs_diff = 0.0
    anom_flag_mismatches = 0
    status_mismatches = 0

    for idx, row in df_unit.iterrows():
        raw_packet = {col: row[col] for col in REQUIRED_RAW_COLUMNS}
        res = engine.ingest_observation(raw_packet)

        # Feature vector parity
        for feat in schema:
            diff = abs(res.features[feat] - row[feat])
            if diff > max_feat_diff:
                max_feat_diff = diff
                max_feat_name = feat

        # Prediction parity
        rul_diff = abs(res.predicted_rul - batch_rul[idx])
        if rul_diff > max_rul_diff:
            max_rul_diff = rul_diff

        # Anomaly score parity
        anom_diff = abs(res.anomaly_score - batch_anom_scores[idx])
        if anom_diff > max_anom_diff:
            max_anom_diff = anom_diff

        # Anomaly flag parity
        if res.is_anomaly != batch_is_anom[idx]:
            anom_flag_mismatches += 1

        # Health score parity
        hs_diff = abs(res.health_score - batch_hs[idx])
        if hs_diff > max_hs_diff:
            max_hs_diff = hs_diff

        # Health status check
        expected_status = (
            "Healthy" if batch_hs[idx] >= 70.0
            else "Warning" if batch_hs[idx] >= 30.0
            else "Critical"
        )
        if res.health_status != expected_status:
            status_mismatches += 1

    report = {
        "unit_id": unit_id,
        "cycles_evaluated": len(df_unit),
        "feature_count": len(schema),
        "max_feature_difference": max_feat_diff,
        "max_difference_feature": max_feat_name,
        "max_rul_difference": max_rul_diff,
        "max_anomaly_score_difference": max_anom_diff,
        "max_health_score_difference": max_hs_diff,
        "anomaly_flag_mismatches": anom_flag_mismatches,
        "health_status_mismatches": status_mismatches,
        "parity_passed": (
            max_feat_diff < tolerance and
            max_rul_diff < tolerance and
            max_anom_diff < tolerance and
            max_hs_diff < tolerance and
            anom_flag_mismatches == 0 and
            status_mismatches == 0
        )
    }

    print("\n=== BATCH-VS-REALTIME PARITY REPORT ===")
    print(f"Validation Unit:             Unit {unit_id} ({len(df_unit)} cycles)")
    print(f"Max Feature Diff:            {max_feat_diff:.3e} ({max_feat_name})")
    print(f"Max Predicted RUL Diff:      {max_rul_diff:.3e} cycles")
    print(f"Max Anomaly Score Diff:      {max_anom_diff:.3e}")
    print(f"Max Health Score Diff:       {max_hs_diff:.3e}")
    print(f"Anomaly Flag Mismatches:     {anom_flag_mismatches} / {len(df_unit)}")
    print(f"Health Status Mismatches:    {status_mismatches} / {len(df_unit)}")
    print(f"Overall Parity Status:       {'[PASSED]' if report['parity_passed'] else '[FAILED]'}")

    return report


def generate_streaming_health_plot(
    df_replay: pd.DataFrame,
    output_path: Union[str, Path] = "docs/figures/realtime_inference_demo.png"
) -> Path:
    """
    Generates a 3-panel visualization illustrating real-time inference over an engine's lifecycle:
    1. Predicted RUL vs. Actual RUL
    2. Real-time Anomaly Score and Anomaly Flags
    3. Composite Health Score with operational status bands (Healthy, Warning, Critical).

    Parameters
    ----------
    df_replay : pd.DataFrame
        Replay dataframe generated by `replay_engine_stream`.
    output_path : Union[str, Path]
        File destination for figure.

    Returns
    -------
    Path
        Saved image path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    cycles = df_replay["cycle"].values
    unit_id = df_replay["unit_id"].iloc[0]

    # Panel 1: RUL Tracking
    ax1 = axes[0]
    if "actual_rul" in df_replay.columns:
        ax1.plot(cycles, df_replay["actual_rul"], label="Actual RUL (Ground Truth)", color="#4A5568", linestyle="--", alpha=0.8, linewidth=1.8)
    ax1.plot(cycles, df_replay["predicted_rul"], label="Predicted RUL (Real-Time XGBoost)", color="#2B6CB0", linewidth=2.0)
    ax1.set_ylabel("Remaining Useful Life (cycles)", fontsize=11, fontweight="bold")
    ax1.set_title(f"Simulated Real-Time Inference Stream — Engine Unit {unit_id} Lifecycle", fontsize=13, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Anomaly Score & Flags
    ax2 = axes[1]
    ax2.plot(cycles, df_replay["anomaly_score"], label="Anomaly Score (-score_samples)", color="#D69E2E", linewidth=1.8)
    anom_pts = df_replay[df_replay["is_anomaly"] == 1]
    if len(anom_pts) > 0:
        ax2.scatter(anom_pts["cycle"], anom_pts["anomaly_score"], color="#E53E3E", s=45, label=f"Anomaly Flags (N={len(anom_pts)})", zorder=5)
    ax2.set_ylabel("Anomaly Score", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Machine Health Score
    ax3 = axes[2]
    # Colored operational zones
    ax3.axhspan(70, 100, color="#38A169", alpha=0.15, label="Healthy Zone (>= 70)")
    ax3.axhspan(30, 70, color="#DD6B20", alpha=0.15, label="Warning Zone (30-70)")
    ax3.axhspan(0, 30, color="#E53E3E", alpha=0.15, label="Critical Zone (< 30)")

    ax3.plot(cycles, df_replay["health_score"], label="Composite Health Score", color="#2D3748", linewidth=2.2)
    ax3.set_ylabel("Health Score (0-100)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Operational Operating Cycle", fontsize=11, fontweight="bold")
    ax3.set_ylim(-2, 102)
    ax3.legend(loc="lower left", frameon=True, ncol=2)
    ax3.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved real-time streaming health figure to: {output_path}")

    return output_path


def main():
    """Runs the standard Stage 11 simulation, parity validation, and demonstration export."""
    print("Initializing RealTimeInferenceEngine ...")
    engine = RealTimeInferenceEngine()

    # 1. Run Batch-vs-Realtime Parity Validation on Unit 3
    parity_report = validate_batch_vs_realtime_parity(engine, unit_id=3)
    if not parity_report["parity_passed"]:
        raise RuntimeError("Parity validation failed! Real-time pipeline does not match batch pipeline.")

    # 2. Run Replay on Unit 3
    demo_df = replay_engine_stream(engine, unit_id=3, output_csv="docs/realtime_inference_demo.csv")

    # 3. Generate Timeline Figure
    generate_streaming_health_plot(demo_df, output_path="docs/figures/realtime_inference_demo.png")
    print("\nStage 11 standalone execution completed successfully!")


if __name__ == "__main__":
    main()
