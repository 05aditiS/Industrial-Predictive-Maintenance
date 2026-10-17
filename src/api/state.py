"""
Thread-Safe Engine State Management (`src.api.state`)
-----------------------------------------------------
Wraps `RealTimeInferenceEngine` with a synchronization lock to guarantee safe
state updates, inspection, and resets across concurrent HTTP requests in a
single-process FastAPI runtime.

Architecture Note:
This single-process synchronization is intended for research and development services.
Multi-worker or multi-container deployments (e.g., Gunicorn workers or Kubernetes pods)
would require a distributed state architecture (e.g., Redis or sticky session routing).
"""

import threading
from typing import Any, Dict, List, Optional
from src.inference.realtime_engine import RealTimeInferenceEngine, InferenceResult


class EngineManager:
    """
    Thread-safe facade managing the lifecycle and invocation of `RealTimeInferenceEngine`.
    """

    def __init__(self, engine: RealTimeInferenceEngine):
        """
        Initializes the state manager with a pre-instantiated RealTimeInferenceEngine.

        Parameters
        ----------
        engine : RealTimeInferenceEngine
            Preloaded inference engine.
        """
        self.engine = engine
        self._lock = threading.Lock()

    def ingest(self, observation: Dict[str, Any]) -> InferenceResult:
        """
        Thread-safely ingests one telemetry packet and returns the inference result.

        Parameters
        ----------
        observation : Dict[str, Any]
            Raw telemetry packet.

        Returns
        -------
        InferenceResult
            Computed RUL, anomaly risk, and machine health score.
        """
        with self._lock:
            return self.engine.ingest_observation(observation)

    def get_state(self, unit_id: int) -> Optional[Dict[str, Any]]:
        """
        Thread-safely retrieves streaming diagnostics for a specific unit.

        Parameters
        ----------
        unit_id : int
            Engine identifier.

        Returns
        -------
        Optional[Dict[str, Any]]
            State dictionary or None if untracked.
        """
        with self._lock:
            return self.engine.get_engine_state(unit_id)

    def reset_engine(self, unit_id: int) -> None:
        """
        Thread-safely clears buffer and state for a specific engine unit.

        Parameters
        ----------
        unit_id : int
            Engine identifier.
        """
        with self._lock:
            self.engine.reset_engine(unit_id)

    def reset_all(self) -> None:
        """Thread-safely clears state across all engines."""
        with self._lock:
            self.engine.reset_all()

    @property
    def active_units(self) -> List[int]:
        """Thread-safely retrieves list of active engine unit IDs."""
        with self._lock:
            return self.engine.active_units

    @property
    def model_artifacts(self) -> List[str]:
        """Returns list of preloaded model artifact paths."""
        return [
            str(self.engine.rul_model_path),
            str(self.engine.schema_path),
            str(self.engine.anomaly_model_path),
            str(self.engine.anomaly_metadata_path),
        ]
