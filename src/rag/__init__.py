"""
Maintenance Intelligence Package (`src.rag`)
--------------------------------------------
Retrieval-Augmented decision support over maintenance manuals and SOPs:
knowledge-base loading, TF-IDF vector retrieval, sensor-deviation context, and
extractive or LLM-backed answer generation with citations.

Names are imported lazily so that `python -m src.rag.<module>` runs cleanly.
"""

from importlib import import_module

_EXPORTS = {
    "AssistantResponse": "src.rag.assistant",
    "MaintenanceAssistant": "src.rag.assistant",
    "rul_band": "src.rag.assistant",
    "AnthropicGenerator": "src.rag.generator",
    "BaseGenerator": "src.rag.generator",
    "ExtractiveGenerator": "src.rag.generator",
    "GeneratedAnswer": "src.rag.generator",
    "build_generator": "src.rag.generator",
    "DocumentChunk": "src.rag.knowledge_base",
    "load_knowledge_base": "src.rag.knowledge_base",
    "parse_markdown_document": "src.rag.knowledge_base",
    "BaseRetriever": "src.rag.retriever",
    "RetrievedChunk": "src.rag.retriever",
    "TfidfRetriever": "src.rag.retriever",
    "SENSOR_CATALOG": "src.rag.sensor_context",
    "SensorDeviation": "src.rag.sensor_context",
    "build_sensor_baseline": "src.rag.sensor_context",
    "compute_sensor_deviations": "src.rag.sensor_context",
    "load_sensor_baseline": "src.rag.sensor_context",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'src.rag' has no attribute {name!r}")
