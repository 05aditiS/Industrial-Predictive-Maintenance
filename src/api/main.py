"""
FastAPI REST Application Entrypoint (`src.api.main`)
----------------------------------------------------
Initializes the FastAPI application, manages application lifespan (preloading
the RealTimeInferenceEngine and ML model artifacts once), configures middleware,
and registers versioned routes.
"""

import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from src.inference.realtime_engine import RealTimeInferenceEngine
from src.api.state import EngineManager
from src.api.routes import root_router, v1_router, rag_router, fleet_router
from src.rag.assistant import MaintenanceAssistant

DASHBOARD_HTML = PROJECT_ROOT / "src" / "dashboard" / "index.html"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("src.api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager. Preloads ML artifacts and initializes
    the RealTimeInferenceEngine once on application startup.
    """
    logger.info("Initializing RealTimeInferenceEngine for FastAPI service ...")
    try:
        # Load engine with canonical trained model paths
        engine = RealTimeInferenceEngine(
            rul_model_path=PROJECT_ROOT / "models" / "rul_xgboost.joblib",
            schema_path=PROJECT_ROOT / "models" / "rul_feature_schema.json",
            anomaly_model_path=PROJECT_ROOT / "models" / "anomaly_isolation_forest.joblib",
            anomaly_metadata_path=PROJECT_ROOT / "models" / "anomaly_scaler_metadata.json"
        )
        app.state.engine_manager = EngineManager(engine)
        logger.info("[OK] RealTimeInferenceEngine successfully preloaded and ready.")
    except Exception as exc:
        logger.critical(f"FATAL: Failed to preload ML artifacts during startup: {exc}", exc_info=True)
        raise RuntimeError(f"Service startup aborted due to model loading failure: {exc}") from exc

    # Stage 13: the maintenance assistant is optional; the API still serves
    # predictions if the knowledge base cannot be loaded.
    try:
        app.state.assistant = MaintenanceAssistant()
        logger.info(
            f"[OK] Maintenance assistant ready ({app.state.assistant.document_count} documents, "
            f"{len(app.state.assistant.chunks)} sections, generator={app.state.assistant.generator.mode}, "
            f"sensor baseline={'loaded' if app.state.assistant.sensor_baseline else 'missing'})."
        )
    except Exception as exc:
        logger.warning(f"Maintenance assistant unavailable: {exc}")
        app.state.assistant = None

    yield

    logger.info("Service shutdown: cleaning up active engine state.")
    if hasattr(app.state, "engine_manager") and app.state.engine_manager:
        app.state.engine_manager.reset_all()


def create_app(engine: Optional[RealTimeInferenceEngine] = None) -> FastAPI:
    """
    Factory function to create and configure a FastAPI application instance.

    Parameters
    ----------
    engine : Optional[RealTimeInferenceEngine]
        Optional custom or pre-initialized inference engine (e.g. for testing).

    Returns
    -------
    FastAPI
        Configured FastAPI application instance.
    """
    # If custom engine is provided (e.g. for unit tests), bypass default lifespan loading
    app_lifespan = None if engine is not None else lifespan

    app = FastAPI(
        title="Industrial Predictive Maintenance Platform API",
        description=(
            "REST API service for industrial turbofan health monitoring, real-time "
            "Remaining Useful Life (RUL) prediction with XGBoost, and unsupervised "
            "anomaly detection with Isolation Forest, RAG maintenance guidance, and an "
            "operational dashboard at /dashboard."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=app_lifespan
    )

    # Enable CORS for external dashboards and local development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(root_router)
    app.include_router(v1_router)
    app.include_router(rag_router)
    app.include_router(fleet_router)

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        """Stage 14 operational dashboard (single self-contained HTML page)."""
        return FileResponse(DASHBOARD_HTML, media_type="text/html")

    if engine is not None:
        app.state.engine_manager = EngineManager(engine)

    return app


# Default application instance for ASGI servers (Uvicorn)
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
