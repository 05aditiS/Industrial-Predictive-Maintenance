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
from collections import deque
from typing import Any, Deque, Dict, List, Optional
from src.inference.realtime_engine import RealTimeInferenceEngine, InferenceResult

# Maximum number of per-cycle results kept in memory per engine for the dashboard.
DEFAULT_HISTORY_LIMIT = 1000


class EngineManager:
    """
    Thread-safe facade managing the lifecycle and invocation of `RealTimeInferenceEngine`.
    """

    def __init__(self, engine: RealTimeInferenceEngine, history_limit: int = DEFAULT_HISTORY_LIMIT):
        """
        Initializes the state manager with a pre-instantiated RealTimeInferenceEngine.

        Parameters
        ----------
        engine : RealTimeInferenceEngine
            Preloaded inference engine.
        history_limit : int
            Maximum number of per-cycle results retained per engine (Stage 14 dashboard).
        """
        self.engine = engine
        self._lock = threading.Lock()
        self.history_limit = int(history_limit)
        # Per-engine history of results (without the feature vector) and the latest
        # full result (with features) used for RAG sensor-deviation context.
        self._history: Dict[int, Deque[Dict[str, Any]]] = {}
        self._latest_full: Dict[int, Dict[str, Any]] = {}
        self._latest_raw: Dict[int, Dict[str, Any]] = {}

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
            result = self.engine.ingest_observation(observation)
            unit_id = result.unit_id
            history = self._history.setdefault(unit_id, deque(maxlen=self.history_limit))
            history.append(result.to_dict(include_features=False))
            if result.status == "SCORED":
                self._latest_full[unit_id] = result.to_dict(include_features=True)
            self._latest_raw[unit_id] = {
                k: observation[k] for k in observation if k.startswith(("s_", "setting_"))
            }
            return result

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
            self._history.pop(unit_id, None)
            self._latest_full.pop(unit_id, None)
            self._latest_raw.pop(unit_id, None)

    def reset_all(self) -> None:
        """Thread-safely clears state across all engines."""
        with self._lock:
            self.engine.reset_all()
            self._history.clear()
            self._latest_full.clear()
            self._latest_raw.clear()

    # ------------------------------------------------------------------
    # Stage 13/14: history and latest-result accessors
    # ------------------------------------------------------------------

    def get_history(self, unit_id: int, last_n: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
        """Returns the per-cycle result history for an engine, or None if untracked."""
        with self._lock:
            history = self._history.get(unit_id)
            if history is None:
                return None
            items = list(history)
        if last_n is not None and last_n > 0:
            items = items[-last_n:]
        return items

    def get_latest_scored(self, unit_id: int) -> Optional[Dict[str, Any]]:
        """Returns the latest scored result for an engine, including its feature vector."""
        with self._lock:
            latest = self._latest_full.get(unit_id)
            return dict(latest) if latest is not None else None

    def get_latest_raw(self, unit_id: int) -> Optional[Dict[str, Any]]:
        """Returns the latest raw sensor and setting values received for an engine."""
        with self._lock:
            raw = self._latest_raw.get(unit_id)
            return dict(raw) if raw is not None else None

    def fleet_snapshot(self) -> List[Dict[str, Any]]:
        """Returns the latest result for every tracked engine, sorted by unit_id."""
        with self._lock:
            snapshot = []
            for unit_id in sorted(self._history):
                history = self._history[unit_id]
                if not history:
                    continue
                latest = dict(history[-1])
                latest["cycles_ingested"] = len(history)
                latest["anomaly_count"] = sum(1 for h in history if h.get("is_anomaly") == 1)
                snapshot.append(latest)
            return snapshot

    @property
    def active_units(self) -> List[int]:
        """Thread-safely retrieves list of active engine unit IDs."""
        with self._lock:
            return self.engine.active_units

    @property
    def interval_model_path(self) -> Optional[str]:
        """Path of the RUL prediction-interval model, or None if intervals are disabled."""
        path = getattr(self.engine, "interval_model_path", None)
        return str(path) if path else None

    @property
    def model_artifacts(self) -> List[str]:
        """Returns list of preloaded model artifact paths."""
        return [
            str(self.engine.rul_model_path),
            str(self.engine.schema_path),
            str(self.engine.anomaly_model_path),
            str(self.engine.anomaly_metadata_path),
        ]
