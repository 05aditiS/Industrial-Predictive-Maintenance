"""
Answer Generation (`src.rag.generator`)
---------------------------------------
Turns retrieved maintenance guidance plus engine context into an answer.

Two generators share one interface:

* `ExtractiveGenerator` (default, offline): assembles the answer from the engine
  context and verbatim excerpts of the retrieved sections, each with a citation.
  It never adds text that is not in the knowledge base or the model outputs, so
  it cannot hallucinate procedures.
* `AnthropicGenerator` (optional): sends the same context to a Claude model and
  asks for a concise, cited answer grounded only in that context. Enabled when
  the `anthropic` package is installed and `ANTHROPIC_API_KEY` is set. Any API
  failure falls back to the extractive answer.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from src.rag.retriever import RetrievedChunk

logger = logging.getLogger("src.rag.generator")

DEFAULT_LLM_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = (
    "You are a maintenance decision-support assistant for turbofan engines. "
    "Answer using ONLY the engine context and the numbered guidance excerpts provided. "
    "Cite every procedural statement with the excerpt's citation label exactly as given, "
    "for example [SOP-HPC-001 §Inspection steps]. If the excerpts do not cover the question, "
    "say so plainly instead of guessing. Never invent limits, intervals, part numbers or "
    "torque values. Model predictions carry error: present them as estimates. "
    "Keep the answer short: a one-sentence assessment, then numbered actions."
)


@dataclass
class GeneratedAnswer:
    """Output of a generator."""

    answer: str
    mode: str  # "extractive" or "llm"
    model: Optional[str] = None


class BaseGenerator(ABC):
    """Interface for answer generators."""

    mode: str = "base"

    @abstractmethod
    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        engine_context: Optional[str] = None,
    ) -> GeneratedAnswer:
        """Builds an answer from the question, retrieved chunks and engine context."""


def _excerpt(text: str, max_lines: int = 6, max_chars: int = 700) -> str:
    """Keeps the most actionable lines of a section (list items first)."""
    # Re-join wrapped list items so each bullet is one complete line.
    lines: List[str] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        is_item = re.match(r"^\s*(?:[-*]|\d+\.|\|)\s*", ln)
        if lines and not is_item and re.match(r"^\s*(?:[-*]|\d+\.)\s+", lines[-1]):
            lines[-1] = f"{lines[-1]} {ln.strip()}"
        else:
            lines.append(ln.rstrip())
    list_lines = [ln for ln in lines if re.match(r"^\s*(?:[-*]|\d+\.)\s+", ln)]
    chosen = list_lines[:max_lines] if list_lines else lines[:max_lines]
    out = "\n".join(chosen)
    if len(out) > max_chars:
        out = out[: max_chars].rsplit(" ", 1)[0] + " …"
    return out


def format_context_block(retrieved: List[RetrievedChunk]) -> str:
    """Formats retrieved chunks as numbered excerpts with citation labels."""
    blocks = []
    for i, r in enumerate(retrieved, start=1):
        blocks.append(f"({i}) {r.chunk.citation} {r.chunk.title}\n{r.chunk.text}")
    return "\n\n".join(blocks)


class ExtractiveGenerator(BaseGenerator):
    """Deterministic, offline generator that quotes the retrieved guidance."""

    mode = "extractive"

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        engine_context: Optional[str] = None,
    ) -> GeneratedAnswer:
        parts: List[str] = []
        if engine_context:
            parts.append(engine_context.strip())
        if not retrieved:
            parts.append(
                "No matching guidance was found in the maintenance knowledge base. "
                "Escalate to the reliability engineer."
            )
            return GeneratedAnswer(answer="\n\n".join(parts), mode=self.mode)

        parts.append("Relevant guidance:")
        for r in retrieved:
            parts.append(f"{r.chunk.citation} {r.chunk.title}\n{_excerpt(r.chunk.text)}")
        return GeneratedAnswer(answer="\n\n".join(parts), mode=self.mode)


class AnthropicGenerator(BaseGenerator):
    """Claude-backed generator with extractive fallback."""

    mode = "llm"

    def __init__(
        self,
        model: Optional[str] = None,
        max_tokens: int = 700,
        client: Optional[object] = None,
    ):
        self.model = model or os.getenv("RAG_LLM_MODEL", DEFAULT_LLM_MODEL)
        self.max_tokens = int(max_tokens)
        self._fallback = ExtractiveGenerator()
        if client is not None:
            self.client = client
        else:
            import anthropic  # imported lazily so the package stays optional

            self.client = anthropic.Anthropic()

    def generate(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        engine_context: Optional[str] = None,
    ) -> GeneratedAnswer:
        if not retrieved:
            return self._fallback.generate(question, retrieved, engine_context)

        user_msg = (
            f"Engine context:\n{engine_context or 'None provided.'}\n\n"
            f"Guidance excerpts:\n{format_context_block(retrieved)}\n\n"
            f"Question: {question}"
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = "".join(
                getattr(block, "text", "") for block in getattr(response, "content", [])
            ).strip()
            if not text:
                raise ValueError("Empty LLM response")
            return GeneratedAnswer(answer=text, mode=self.mode, model=self.model)
        except Exception as exc:  # network, auth, rate limit, etc.
            logger.warning(f"LLM generation failed, using extractive fallback: {exc}")
            return self._fallback.generate(question, retrieved, engine_context)


def build_generator(prefer_llm: bool = True) -> BaseGenerator:
    """
    Returns an `AnthropicGenerator` when it is usable, otherwise an
    `ExtractiveGenerator`. Set ``RAG_USE_LLM=0`` to force extractive mode.
    """
    use_llm = prefer_llm and os.getenv("RAG_USE_LLM", "1") != "0" and os.getenv("ANTHROPIC_API_KEY")
    if use_llm:
        try:
            return AnthropicGenerator()
        except Exception as exc:
            logger.warning(f"Anthropic generator unavailable ({exc}); using extractive mode.")
    return ExtractiveGenerator()
