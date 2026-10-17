"""
API Package (`src.api`)
-----------------------
FastAPI REST microservice interface serving health endpoints, machine status streams,
real-time anomaly alerts, and model predictions.
"""

from src.api.main import app, create_app
from src.api.schemas import (
    TelemetryRequest,
    TelemetryResponse,
    EngineStateResponse,
    EngineResetResponse,
    ServiceHealthResponse,
)
from src.api.state import EngineManager

__all__ = [
    "app",
    "create_app",
    "EngineManager",
    "TelemetryRequest",
    "TelemetryResponse",
    "EngineStateResponse",
    "EngineResetResponse",
    "ServiceHealthResponse",
]
