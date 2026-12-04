"""
Maintenance Intelligence Assistant (`src.rag.assistant`)
--------------------------------------------------------
Retrieval-Augmented decision support that links the real-time health
assessment (Stage 11) to maintenance procedures.

Two entry points:

* `answer_question(question, result=None)`: free-text question, optionally
  grounded in an engine's latest inference result.
* `recommend(result)`: automatic recommendation for an engine's latest scored
  cycle. The query is built from the health status, the RUL planning band, the
  anomaly flag, and the sensors drifting from their healthy baseline. The
  health-status policy section matching the engine's status is always included,
  so the escalation rule for Critical engines can never be missed by retrieval.

Usage (offline demo against the knowledge base):
    python -m src.rag.assistant "What should I do when s_11 is rising?"
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.generator import BaseGenerator, ExtractiveGenerator, build_generator
from src.rag.knowledge_base import DEFAULT_KB_DIR, DocumentChunk, load_knowledge_base
from src.rag.retriever import BaseRetriever, RetrievedChunk, TfidfRetriever
from src.rag.sensor_context import (
    DEFAULT_BASELINE_PATH,
    SensorDeviation,
    compute_sensor_deviations,
    load_sensor_baseline,
)

POLICY_DOC_ID = "POL-HEALTH-001"
STATUS_SECTION_PREFIX = {
    "Healthy": "Healthy status",
    "Warning": "Warning status",
    "Critical": "Critical status",
}

# Ranking weights used for automatic recommendations (procedures before reference text).
CATEGORY_WEIGHT = {
    "procedure": 1.0,
    "troubleshooting": 1.0,
    "policy": 0.9,
    "guide": 0.7,
    "reference": 0.5,
}


def rul_band(predicted_rul: Optional[float]) -> Optional[str]:
    """Maps predicted RUL to the planning bands in POL-HEALTH-001."""
    if predicted_rul is None:
        return None
    if predicted_rul <= 30:
        return "Imminent (30 cycles or less)"
    if predicted_rul <= 60:
        return "Short horizon (30 to 60 cycles)"
    if predicted_rul <= 125:
        return "Medium horizon (60 to 125 cycles)"
    return "Long horizon (above 125 cycles)"


@dataclass
class AssistantResponse:
    """Structured assistant output returned by the API."""

    question: str
    answer: str
    mode: str
    model: Optional[str]
    citations: List[Dict[str, Any]]
    sensor_deviations: List[Dict[str, Any]] = field(default_factory=list)
    unit_id: Optional[int] = None
    cycle: Optional[int] = None
    health_status: Optional[str] = None


class MaintenanceAssistant:
    """RAG assistant over the maintenance knowledge base."""

    def __init__(
        self,
        chunks: Optional[List[DocumentChunk]] = None,
        retriever: Optional[BaseRetriever] = None,
        generator: Optional[BaseGenerator] = None,
        sensor_baseline: Optional[Mapping[str, Any]] = None,
        kb_dir: Union[str, Path] = DEFAULT_KB_DIR,
        baseline_path: Union[str, Path] = DEFAULT_BASELINE_PATH,
    ):
        self.chunks = chunks if chunks is not None else load_knowledge_base(kb_dir)
        self.retriever = retriever or TfidfRetriever(self.chunks)
        self.generator = generator or build_generator()
        self.sensor_baseline = (
            sensor_baseline if sensor_baseline is not None else load_sensor_baseline(baseline_path)
        )

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    @property
    def document_count(self) -> int:
        return len({c.doc_id for c in self.chunks})

    def _policy_chunk(self, status: Optional[str]) -> Optional[DocumentChunk]:
        prefix = STATUS_SECTION_PREFIX.get(status or "")
        if not prefix:
            return None
        for c in self.chunks:
            if c.doc_id == POLICY_DOC_ID and c.section.startswith(prefix):
                return c
        return None

    def deviations_for(self, result: Optional[Mapping[str, Any]]) -> List[SensorDeviation]:
        if not result:
            return []
        return compute_sensor_deviations(result.get("features") or {}, self.sensor_baseline)

    @staticmethod
    def describe_engine(
        result: Mapping[str, Any], deviations: List[SensorDeviation]
    ) -> str:
        """Plain-language summary of an engine's latest scored cycle."""
        lines = [
            f"Engine {result['unit_id']} at cycle {result['cycle']}: "
            f"{result.get('health_status')} (health score {result.get('health_score', 0):.1f}/100)."
        ]
        pred = result.get("predicted_rul")
        if pred is not None:
            rul_txt = f"{pred:.0f} cycles" if pred > 0 else "at or below zero cycles (past predicted end of life)"
            lo, hi = result.get("rul_lower"), result.get("rul_upper")
            if lo is not None and hi is not None:
                rul_txt += f" (90% prediction interval {lo:.0f}–{hi:.0f})"
            lines.append(f"Predicted RUL {rul_txt}, planning band: {rul_band(pred)}.")
            if lo is not None and pred > 30 and lo <= 30:
                lines.append(
                    "The interval's lower bound is already in the Imminent band; "
                    "plan against the lower bound, not the central estimate."
                )
        if result.get("anomaly_risk") is not None:
            flag = "flagged as anomalous" if result.get("is_anomaly") else "not flagged"
            lines.append(f"Anomaly risk {result['anomaly_risk']:.2f} ({flag}).")
        if deviations:
            consistent = [d for d in deviations if d.degradation_consistent]
            lines.append("Sensors drifting from healthy baseline: " + "; ".join(d.describe() for d in deviations) + ".")
            hpc_like = {d.subsystem for d in consistent} & {"hpc", "turbine", "bleed"}
            if len(consistent) >= 3 and hpc_like:
                lines.append(
                    f"{len(consistent)} channels are moving together in their degradation direction, "
                    "a pattern typical of HPC degradation rather than a single faulty sensor."
                )
            elif len(deviations) == 1:
                lines.append("Only one channel deviates, so rule out an instrumentation fault first.")
        elif result.get("features") is not None:
            lines.append("No sensor is more than 2 SD from its healthy baseline.")
        return " ".join(lines)

    @staticmethod
    def subsystem_hint(deviations: List[SensorDeviation]) -> Optional[str]:
        """Maps the pattern of drifting sensors to the most relevant procedure terms."""
        if not deviations:
            return None
        if len(deviations) == 1:
            return "single sensor fault triage instrumentation"
        consistent = {d.subsystem for d in deviations if d.degradation_consistent}
        if "hpc" in consistent:
            return "hpc compressor degradation inspection"
        if "turbine" in consistent:
            return "t50 thermal margin turbine temperature"
        if "speed" in consistent or "bypass" in consistent:
            return "fan core speed deviation"
        return "sensor fault triage"

    def build_query(self, result: Mapping[str, Any], deviations: List[SensorDeviation]) -> str:
        """Short retrieval query: status, RUL band, anomaly flag, sensor IDs, procedure hint."""
        terms = [f"{result.get('health_status', '')} status"]
        if result.get("is_anomaly"):
            terms.append("anomaly flag")
        lo, pred = result.get("rul_lower"), result.get("predicted_rul")
        if lo is not None and pred is not None and pred > 30 and lo <= 30:
            terms.append("prediction interval lower bound")
        terms.extend(d.sensor for d in deviations)
        hint = self.subsystem_hint(deviations)
        if hint:
            terms.append(hint)
        else:
            terms.append("routine monitoring rul planning band prediction")
        return " ".join(terms)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _merge(self, pinned: Optional[DocumentChunk], hits: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        merged: List[RetrievedChunk] = []
        if pinned is not None:
            merged.append(RetrievedChunk(chunk=pinned, score=1.0))
        for h in hits:
            if pinned is not None and h.chunk.chunk_id == pinned.chunk_id:
                continue
            merged.append(h)
        return merged[:top_k]

    def _respond(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        result: Optional[Mapping[str, Any]],
        deviations: List[SensorDeviation],
    ) -> AssistantResponse:
        engine_context = self.describe_engine(result, deviations) if result else None
        generated = self.generator.generate(question, retrieved, engine_context)
        return AssistantResponse(
            question=question,
            answer=generated.answer,
            mode=generated.mode,
            model=generated.model,
            citations=[
                {
                    "doc_id": r.chunk.doc_id,
                    "title": r.chunk.title,
                    "section": r.chunk.section,
                    "citation": r.chunk.citation,
                    "score": round(r.score, 4),
                }
                for r in retrieved
            ],
            sensor_deviations=[d.to_dict() for d in deviations],
            unit_id=result.get("unit_id") if result else None,
            cycle=result.get("cycle") if result else None,
            health_status=result.get("health_status") if result else None,
        )

    def answer_question(
        self,
        question: str,
        result: Optional[Mapping[str, Any]] = None,
        top_k: int = 4,
    ) -> AssistantResponse:
        """Answers a free-text question, optionally grounded in an engine result."""
        deviations = self.deviations_for(result)
        hits = self.retriever.search(question, top_k=top_k)
        if result:
            # The question leads; engine context only fills the remaining slots.
            context_hits = self.retriever.search(
                f"{question} {self.build_query(result, deviations)}", top_k=top_k
            )
            seen = {h.chunk.chunk_id for h in hits}
            hits = sorted(
                hits + [h for h in context_hits if h.chunk.chunk_id not in seen],
                key=lambda h: -h.score,
            )
            primary = [h for h in hits if h.chunk.chunk_id in seen]
            extra = [h for h in hits if h.chunk.chunk_id not in seen]
            hits = (primary[: max(1, top_k - 1)] + extra)[:top_k] if extra else primary[:top_k]
        return self._respond(question, hits, result, deviations)

    def recommend(self, result: Mapping[str, Any], top_k: int = 4) -> AssistantResponse:
        """Generates a maintenance recommendation for a scored inference result."""
        if not result or result.get("status") != "SCORED":
            raise ValueError("A scored inference result is required for a recommendation.")
        deviations = self.deviations_for(result)
        query = self.build_query(result, deviations)
        hits = self.retriever.search(query, top_k=top_k * 3)
        # Drop policy sections for other health statuses (they would contradict this one).
        other_status = {
            p for s, p in STATUS_SECTION_PREFIX.items() if s != result.get("health_status")
        }
        hits = [
            h for h in hits
            if not (h.chunk.doc_id == POLICY_DOC_ID and any(h.chunk.section.startswith(p) for p in other_status))
        ]
        # A healthy engine with nothing drifting needs monitoring guidance, not repair procedures.
        if result.get("health_status") == "Healthy" and not deviations:
            hits = [h for h in hits if h.chunk.category in ("policy", "guide")]
        # Recommendations should point to actionable documents first.
        hits = sorted(
            hits,
            key=lambda h: -h.score * CATEGORY_WEIGHT.get(h.chunk.category, 0.7),
        )
        retrieved = self._merge(self._policy_chunk(result.get("health_status")), hits, top_k)
        question = f"What maintenance action is recommended for engine {result['unit_id']}?"
        return self._respond(question, retrieved, result, deviations)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What should I do when an engine is Critical?"
    assistant = MaintenanceAssistant(generator=ExtractiveGenerator())
    resp = assistant.answer_question(q)
    print(resp.answer)
