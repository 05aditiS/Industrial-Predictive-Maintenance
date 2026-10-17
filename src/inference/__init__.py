"""
Inference Package (`src.inference`)
----------------------------------
Engine for streaming real-time sensor measurements, managing sliding data buffers,
loading trained model artifacts, and computing real-time anomaly risk scores.
"""

from src.inference.realtime_engine import (
    InferenceResult,
    RealTimeInferenceEngine,
    replay_engine_stream,
    validate_batch_vs_realtime_parity,
    generate_streaming_health_plot
)

__all__ = [
    "InferenceResult",
    "RealTimeInferenceEngine",
    "replay_engine_stream",
    "validate_batch_vs_realtime_parity",
    "generate_streaming_health_plot"
]
