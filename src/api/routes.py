"""
API Route Definitions (`src.api.routes`)
----------------------------------------
Exposes versioned endpoints (/api/v1) for telemetry ingestion, engine state inspection,
and selective engine resets, as well as root-level service health checks.
"""

import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.api.schemas import (
    TelemetryRequest,
    TelemetryResponse,
    EngineStateResponse,
    EngineResetResponse,
    ServiceHealthResponse,
)
from src.api.state import EngineManager

logger = logging.getLogger("src.api.routes")

# Versioned API router
v1_router = APIRouter(prefix="/api/v1", tags=["Predictive Maintenance v1"])

# Root utility router (unversioned)
root_router = APIRouter(tags=["System Health"])


def get_engine_manager(request: Request) -> EngineManager:
    """Dependency that extracts the thread-safe EngineManager from application state."""
    manager: Optional[EngineManager] = getattr(request.app.state, "engine_manager", None)
    if manager is None:
        try:
            from pathlib import Path
            from src.inference.realtime_engine import RealTimeInferenceEngine
            project_root = Path(__file__).resolve().parents[2]
            engine = RealTimeInferenceEngine(
                rul_model_path=project_root / "models" / "rul_xgboost.joblib",
                schema_path=project_root / "models" / "rul_feature_schema.json",
                anomaly_model_path=project_root / "models" / "anomaly_isolation_forest.joblib",
                anomaly_metadata_path=project_root / "models" / "anomaly_scaler_metadata.json"
            )
            manager = EngineManager(engine)
            request.app.state.engine_manager = manager
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"RealTimeInferenceEngine is not initialized or unavailable: {exc}"
            ) from exc
    return manager


# ----------------------------------------------------------------------
# Root Health Endpoint
# ----------------------------------------------------------------------

@root_router.get(
    "/health",
    response_model=ServiceHealthResponse,
    summary="Check Service Liveness & Inference Readiness",
    description="Returns HTTP service liveness status and verifies that the ML inference engine is preloaded."
)
async def health_check(
    manager: EngineManager = Depends(get_engine_manager)
) -> ServiceHealthResponse:
    """Evaluates whether the API server is operational and the ML engine is ready."""
    return ServiceHealthResponse(
        status="ok",
        inference_engine="ready",
        version="0.1.0",
        active_engines_count=len(manager.active_units),
        model_artifacts=manager.model_artifacts
    )


# ----------------------------------------------------------------------
# Telemetry Ingestion Endpoint
# ----------------------------------------------------------------------

@v1_router.post(
    "/telemetry",
    response_model=TelemetryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest Real-Time Sensor Telemetry",
    description="Receives a single cycle of turbofan sensor measurements, calculates causal features, and evaluates RUL, anomaly risk, and health score."
)
async def ingest_telemetry(
    telemetry: TelemetryRequest,
    manager: EngineManager = Depends(get_engine_manager)
) -> TelemetryResponse:
    """
    Ingests one telemetry observation and returns real-time predictive maintenance metrics.

    Errors:
    - 400 Bad Request: Non-monotonic, duplicate, or out-of-order flight cycle.
    - 422 Unprocessable Entity: Missing sensor or invalid numeric fields.
    """
    obs_dict = telemetry.model_dump()
    try:
        result = manager.ingest(obs_dict)
    except ValueError as exc:
        logger.warning(
            f"Telemetry validation rejected for Unit {telemetry.unit_id}, cycle {telemetry.cycle}: {exc}"
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.error(
            f"Unexpected inference failure for Unit {telemetry.unit_id}, cycle {telemetry.cycle}: {exc}",
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal inference engine failure while processing telemetry."
        ) from exc

    return TelemetryResponse(**result.to_dict(include_features=False))


# ----------------------------------------------------------------------
# Engine State Inspection Endpoint
# ----------------------------------------------------------------------

@v1_router.get(
    "/engines/{unit_id}/state",
    response_model=EngineStateResponse,
    summary="Inspect Engine Streaming Diagnostics",
    description="Retrieves current telemetry buffer length, latest processed cycle, and readiness for a specific engine."
)
async def get_engine_state(
    unit_id: int,
    manager: EngineManager = Depends(get_engine_manager)
) -> EngineStateResponse:
    """Returns streaming diagnostics for a specific unit_id or 404 if untracked."""
    state = manager.get_state(unit_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Engine Unit {unit_id} has no active state or telemetry history."
        )

    return EngineStateResponse(
        unit_id=unit_id,
        has_received_telemetry=True,
        latest_cycle=state.get("last_cycle"),
        buffer_length=state.get("buffer_length", 0),
        ready_for_scoring=state.get("total_cycles_ingested", 0) >= 1,
        total_cycles_ingested=state.get("total_cycles_ingested", 0)
    )


# ----------------------------------------------------------------------
# Engine State Reset Endpoint
# ----------------------------------------------------------------------

@v1_router.delete(
    "/engines/{unit_id}/state",
    response_model=EngineResetResponse,
    summary="Reset Engine Streaming State",
    description="Clears telemetry buffer and historical cycle trackers for a specific engine without modifying other engines."
)
async def reset_engine_state(
    unit_id: int,
    manager: EngineManager = Depends(get_engine_manager)
) -> EngineResetResponse:
    """Idempotently clears the telemetry buffer for a single engine unit."""
    manager.reset_engine(unit_id)
    logger.info(f"Streaming buffer for Unit {unit_id} reset successfully.")
    return EngineResetResponse(
        unit_id=unit_id,
        status="reset_successful",
        message=f"Engine Unit {unit_id} streaming buffer and state cleared successfully."
    )
