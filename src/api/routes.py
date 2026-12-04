"""
API Route Definitions (`src.api.routes`)
----------------------------------------
Exposes versioned endpoints (/api/v1) for telemetry ingestion, engine state inspection,
and selective engine resets, as well as root-level service health checks.
"""

import logging
from dataclasses import asdict
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool

from src.api.schemas import (
    TelemetryRequest,
    TelemetryResponse,
    EngineStateResponse,
    EngineResetResponse,
    ServiceHealthResponse,
    MaintenanceQueryRequest,
    MaintenanceResponse,
    KnowledgeDocument,
    FleetEngineSummary,
    FleetResponse,
    EngineHistoryResponse,
    SimulationStartRequest,
    SimulationStepRequest,
    SimulationStatusResponse,
)
from src.api.state import EngineManager
from src.api.simulator import FleetReplaySimulator, SimulatorUnavailable
from src.rag.assistant import MaintenanceAssistant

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
        model_artifacts=manager.model_artifacts,
        rul_intervals=manager.interval_model_path is not None,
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


# ======================================================================
# Stage 13: Maintenance Intelligence (RAG + LLM)
# ======================================================================

rag_router = APIRouter(prefix="/api/v1", tags=["Maintenance Intelligence (RAG)"])


def get_assistant(request: Request) -> MaintenanceAssistant:
    """Dependency returning the shared MaintenanceAssistant (built once, lazily)."""
    assistant = getattr(request.app.state, "assistant", None)
    if assistant is None:
        try:
            assistant = MaintenanceAssistant()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Maintenance assistant unavailable: {exc}",
            ) from exc
        request.app.state.assistant = assistant
    return assistant


def _to_maintenance_response(resp) -> MaintenanceResponse:
    return MaintenanceResponse(**asdict(resp))


@rag_router.post(
    "/maintenance/query",
    response_model=MaintenanceResponse,
    summary="Ask the Maintenance Assistant",
    description=(
        "Retrieves the most relevant maintenance manual / SOP sections for a free-text "
        "question and returns a cited answer. If unit_id is given, the engine's latest "
        "scored cycle (health status, predicted RUL, drifting sensors) grounds the answer."
    ),
)
async def maintenance_query(
    body: MaintenanceQueryRequest,
    manager: EngineManager = Depends(get_engine_manager),
    assistant: MaintenanceAssistant = Depends(get_assistant),
) -> MaintenanceResponse:
    result = None
    if body.unit_id is not None:
        result = manager.get_latest_scored(body.unit_id)
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Engine Unit {body.unit_id} has no scored telemetry yet.",
            )
    resp = await run_in_threadpool(assistant.answer_question, body.question, result, body.top_k)
    return _to_maintenance_response(resp)


@rag_router.get(
    "/engines/{unit_id}/recommendation",
    response_model=MaintenanceResponse,
    summary="Maintenance Recommendation for an Engine",
    description=(
        "Builds a retrieval query from the engine's latest health status, RUL planning band, "
        "anomaly flag and drifting sensors, and returns cited maintenance guidance."
    ),
)
async def engine_recommendation(
    unit_id: int,
    top_k: int = Query(4, ge=1, le=10),
    manager: EngineManager = Depends(get_engine_manager),
    assistant: MaintenanceAssistant = Depends(get_assistant),
) -> MaintenanceResponse:
    result = manager.get_latest_scored(unit_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Engine Unit {unit_id} has no scored telemetry yet.",
        )
    resp = await run_in_threadpool(assistant.recommend, result, top_k)
    return _to_maintenance_response(resp)


@rag_router.get(
    "/maintenance/documents",
    response_model=List[KnowledgeDocument],
    summary="List Knowledge-Base Documents",
)
async def list_documents(
    assistant: MaintenanceAssistant = Depends(get_assistant),
) -> List[KnowledgeDocument]:
    docs: Dict[str, KnowledgeDocument] = {}
    for c in assistant.chunks:
        if c.doc_id not in docs:
            docs[c.doc_id] = KnowledgeDocument(doc_id=c.doc_id, title=c.title, category=c.category, sections=[])
        docs[c.doc_id].sections.append(c.section)
    return list(docs.values())


# ======================================================================
# Stage 14: Fleet monitoring & telemetry replay
# ======================================================================

fleet_router = APIRouter(prefix="/api/v1", tags=["Fleet Monitoring"])


def get_simulator(
    request: Request, manager: EngineManager = Depends(get_engine_manager)
) -> FleetReplaySimulator:
    sim = getattr(request.app.state, "simulator", None)
    if sim is None or sim.manager is not manager:
        sim = FleetReplaySimulator(manager)
        request.app.state.simulator = sim
    return sim


@fleet_router.get("/fleet", response_model=FleetResponse, summary="Fleet Health Snapshot")
async def fleet_snapshot(manager: EngineManager = Depends(get_engine_manager)) -> FleetResponse:
    engines = manager.fleet_snapshot()
    counts = {"Healthy": 0, "Warning": 0, "Critical": 0, "Pending": 0}
    for e in engines:
        counts[e.get("health_status") or "Pending"] = counts.get(e.get("health_status") or "Pending", 0) + 1
    return FleetResponse(engines=[FleetEngineSummary(**e) for e in engines], status_counts=counts)


@fleet_router.get(
    "/engines/{unit_id}/history",
    response_model=EngineHistoryResponse,
    summary="Engine Inference History",
)
async def engine_history(
    unit_id: int,
    last_n: Optional[int] = Query(None, ge=1, le=5000),
    manager: EngineManager = Depends(get_engine_manager),
) -> EngineHistoryResponse:
    history = manager.get_history(unit_id, last_n)
    if history is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Engine Unit {unit_id} has no telemetry history.",
        )
    return EngineHistoryResponse(
        unit_id=unit_id,
        history=[TelemetryResponse(**h) for h in history],
        latest_sensors=manager.get_latest_raw(unit_id),
    )


@fleet_router.post(
    "/simulation/start",
    response_model=SimulationStatusResponse,
    summary="Start Telemetry Replay",
    description="Selects engines from the raw C-MAPSS file and resets their streaming state.",
)
async def simulation_start(
    body: SimulationStartRequest,
    sim: FleetReplaySimulator = Depends(get_simulator),
) -> SimulationStatusResponse:
    try:
        return SimulationStatusResponse(**await run_in_threadpool(sim.start, body.unit_ids, body.num_units))
    except SimulatorUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@fleet_router.post(
    "/simulation/step",
    response_model=SimulationStatusResponse,
    summary="Advance Telemetry Replay",
)
async def simulation_step(
    body: SimulationStepRequest,
    sim: FleetReplaySimulator = Depends(get_simulator),
) -> SimulationStatusResponse:
    try:
        return SimulationStatusResponse(**await run_in_threadpool(sim.step, body.cycles))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@fleet_router.get(
    "/simulation/status",
    response_model=SimulationStatusResponse,
    summary="Telemetry Replay Status",
)
async def simulation_status(sim: FleetReplaySimulator = Depends(get_simulator)) -> SimulationStatusResponse:
    return SimulationStatusResponse(**sim.status())
