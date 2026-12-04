"""
Pydantic Schemas for Industrial Predictive Maintenance API (`src.api.schemas`)
-----------------------------------------------------------------------------
Defines request and response schemas for real-time telemetry streaming,
machine health assessment, engine state inspection, and service health checks.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class TelemetryRequest(BaseModel):
    """
    Input schema for a single cycle of raw turbofan engine telemetry.

    Strict Invariants:
    - Ground truth 'rul' is forbidden to prevent data leakage.
    - All operational settings and sensor values must be finite numerical floats.
    """
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "unit_id": 3,
                "cycle": 1,
                "setting_1": 0.0,
                "setting_2": -0.0005,
                "setting_3": 100.0,
                "s_1": 518.67, "s_2": 641.63, "s_3": 1591.57, "s_4": 1401.44,
                "s_5": 14.63, "s_6": 21.62, "s_7": 553.94, "s_8": 2388.10,
                "s_9": 9043.47, "s_10": 1.30, "s_11": 47.50, "s_12": 521.40,
                "s_13": 2388.00, "s_14": 8138.98, "s_15": 8.42, "s_16": 0.03,
                "s_17": 391.65, "s_18": 2388.0, "s_19": 100.0, "s_20": 38.94,
                "s_21": 23.36
            }
        }
    )

    unit_id: int = Field(..., ge=1, description="Unique engine identifier")
    cycle: int = Field(..., ge=1, description="Sequential operational flight cycle number")
    setting_1: float = Field(..., description="Operational resolver setting 1")
    setting_2: float = Field(..., description="Operational resolver setting 2")
    setting_3: float = Field(..., description="Operational resolver setting 3")
    s_1: float = Field(..., description="Sensor 1 measurement")
    s_2: float = Field(..., description="Sensor 2 measurement (LPC outlet temp)")
    s_3: float = Field(..., description="Sensor 3 measurement (HPC outlet temp)")
    s_4: float = Field(..., description="Sensor 4 measurement (LPT outlet temp)")
    s_5: float = Field(..., description="Sensor 5 measurement")
    s_6: float = Field(..., description="Sensor 6 measurement")
    s_7: float = Field(..., description="Sensor 7 measurement (HPC outlet pressure)")
    s_8: float = Field(..., description="Sensor 8 measurement (Physical fan speed)")
    s_9: float = Field(..., description="Sensor 9 measurement (Physical core speed)")
    s_10: float = Field(..., description="Sensor 10 measurement")
    s_11: float = Field(..., description="Sensor 11 measurement (Static HPC outlet pressure)")
    s_12: float = Field(..., description="Sensor 12 measurement (Ratio of fuel flow to Ps30)")
    s_13: float = Field(..., description="Sensor 13 measurement (Corrected fan speed)")
    s_14: float = Field(..., description="Sensor 14 measurement (Corrected core speed)")
    s_15: float = Field(..., description="Sensor 15 measurement (Bypass ratio)")
    s_16: float = Field(..., description="Sensor 16 measurement")
    s_17: float = Field(..., description="Sensor 17 measurement (Bleed enthalpy)")
    s_18: float = Field(..., description="Sensor 18 measurement")
    s_19: float = Field(..., description="Sensor 19 measurement")
    s_20: float = Field(..., description="Sensor 20 measurement (HPT coolant bleed)")
    s_21: float = Field(..., description="Sensor 21 measurement (LPT coolant bleed)")


class TelemetryResponse(BaseModel):
    """
    Response schema for single-cycle real-time predictive maintenance inference.
    """
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "unit_id": 3,
                "cycle": 1,
                "predicted_rul": 180.61,
                "rul_lower": 121.4,
                "rul_upper": 268.9,
                "anomaly_score": 0.5259,
                "is_anomaly": 1,
                "anomaly_risk": 0.7027,
                "rul_risk": 0.0,
                "health_score": 64.86,
                "health_status": "Warning",
                "ready": True,
                "status": "SCORED",
                "reason": None
            }
        }
    )

    unit_id: int = Field(..., description="Engine identifier")
    cycle: int = Field(..., description="Operational cycle number")
    predicted_rul: Optional[float] = Field(None, description="Predicted Remaining Useful Life in cycles")
    rul_lower: Optional[float] = Field(None, ge=0.0, description="Lower bound of the calibrated RUL prediction interval (90% by default)")
    rul_upper: Optional[float] = Field(None, ge=0.0, description="Upper bound of the calibrated RUL prediction interval (90% by default)")
    anomaly_score: Optional[float] = Field(None, description="Inverted Isolation Forest anomaly score")
    is_anomaly: Optional[int] = Field(None, description="Binary anomaly flag (1=anomalous, 0=normal)")
    anomaly_risk: Optional[float] = Field(None, ge=0.0, le=1.0, description="Train-normalized anomaly risk in [0, 1]")
    rul_risk: Optional[float] = Field(None, ge=0.0, le=1.0, description="Normalized RUL risk in [0, 1]")
    health_score: Optional[float] = Field(None, ge=0.0, le=100.0, description="Composite health index in [0, 100]")
    health_status: Optional[str] = Field(None, description="Health category: Healthy, Warning, or Critical")
    ready: bool = Field(..., description="True if scored; False during warm-up or error")
    status: str = Field(..., description="Execution status: SCORED, WARMUP, or ERROR")
    reason: Optional[str] = Field(None, description="Diagnostic details if status is not SCORED")


class EngineStateResponse(BaseModel):
    """
    Response schema describing current in-memory streaming state for a specific engine.
    """
    unit_id: int = Field(..., description="Engine identifier")
    has_received_telemetry: bool = Field(..., description="True if engine has received any telemetry packets")
    latest_cycle: Optional[int] = Field(None, description="Most recent operational cycle received")
    buffer_length: int = Field(..., description="Number of recent observations currently in rolling buffer (max 10)")
    ready_for_scoring: bool = Field(..., description="True if engine has met warmup threshold and is scoring")
    total_cycles_ingested: int = Field(..., description="Total cumulative cycles processed for this engine")


class EngineResetResponse(BaseModel):
    """
    Response schema confirming engine state reset.
    """
    unit_id: int = Field(..., description="Engine identifier reset")
    status: str = Field(default="reset_successful", description="Outcome status")
    message: str = Field(..., description="Human-readable confirmation message")


class ServiceHealthResponse(BaseModel):
    """
    Service liveness and engine readiness health check response.
    """
    status: str = Field(default="ok", description="Overall HTTP service status")
    inference_engine: str = Field(default="ready", description="ML inference engine status")
    version: str = Field(default="0.1.0", description="API version")
    active_engines_count: int = Field(..., description="Number of engine units currently tracked in memory")
    model_artifacts: List[str] = Field(..., description="List of preloaded model artifact paths")
    rul_intervals: bool = Field(False, description="True if calibrated RUL prediction intervals are enabled")


# ----------------------------------------------------------------------
# Stage 13: Maintenance Intelligence (RAG) schemas
# ----------------------------------------------------------------------

class MaintenanceQueryRequest(BaseModel):
    """Free-text question to the maintenance assistant."""
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "question": "Ps30 (s_11) keeps rising on this engine. What should I inspect?",
                "unit_id": 3,
                "top_k": 4
            }
        }
    )

    question: str = Field(..., min_length=3, max_length=1000, description="Question for the assistant")
    unit_id: Optional[int] = Field(None, ge=1, description="Optional engine whose latest scored cycle grounds the answer")
    top_k: int = Field(4, ge=1, le=10, description="Number of knowledge-base sections to retrieve")


class Citation(BaseModel):
    """A knowledge-base section used in an answer."""
    doc_id: str
    title: str
    section: str
    citation: str
    score: float


class SensorDeviationItem(BaseModel):
    """A sensor whose rolling mean deviates from its healthy baseline."""
    sensor: str
    name: str
    subsystem: str
    current_mean: float
    baseline_mean: float
    z_score: float
    expected_direction: int
    degradation_consistent: bool


class MaintenanceResponse(BaseModel):
    """Answer from the maintenance assistant with citations."""
    question: str
    answer: str
    mode: str = Field(..., description="'extractive' (offline, quotes the knowledge base) or 'llm'")
    model: Optional[str] = Field(None, description="LLM model used when mode is 'llm'")
    citations: List[Citation]
    sensor_deviations: List[SensorDeviationItem] = Field(default_factory=list)
    unit_id: Optional[int] = None
    cycle: Optional[int] = None
    health_status: Optional[str] = None


class KnowledgeDocument(BaseModel):
    """Summary of one knowledge-base document."""
    doc_id: str
    title: str
    category: str
    sections: List[str]


# ----------------------------------------------------------------------
# Stage 14: Fleet monitoring & replay simulation schemas
# ----------------------------------------------------------------------

class FleetEngineSummary(TelemetryResponse):
    """Latest inference result for one engine plus stream counters."""
    cycles_ingested: int = Field(..., description="Cycles ingested since the last reset")
    anomaly_count: int = Field(..., description="Anomaly-flagged cycles since the last reset")


class FleetResponse(BaseModel):
    """Latest status of every tracked engine."""
    engines: List[FleetEngineSummary]
    status_counts: dict = Field(..., description="Count of engines per health status")


class EngineHistoryResponse(BaseModel):
    """Per-cycle inference history for one engine."""
    unit_id: int
    history: List[TelemetryResponse]
    latest_sensors: Optional[dict] = Field(None, description="Most recent raw sensor and setting values")


class SimulationStartRequest(BaseModel):
    """Selects engines for telemetry replay."""
    model_config = ConfigDict(extra="forbid")
    unit_ids: Optional[List[int]] = Field(None, description="Engines to replay; defaults to validation engines")
    num_units: int = Field(6, ge=1, le=100, description="Number of engines when unit_ids is omitted")


class SimulationStepRequest(BaseModel):
    """Advances the replay by a number of cycles."""
    model_config = ConfigDict(extra="forbid")
    cycles: int = Field(1, ge=1, le=100, description="Cycles to replay for every unfinished engine")


class SimulationEngineStatus(BaseModel):
    unit_id: int
    cycles_replayed: int
    finished: bool


class SimulationStatusResponse(BaseModel):
    """Replay simulator status."""
    running: bool
    dataset: str
    source: str
    engines: List[SimulationEngineStatus]
    ingested: Optional[int] = None
    latest: Optional[List[TelemetryResponse]] = None
