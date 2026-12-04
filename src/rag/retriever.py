"""
Document Retrieval (`src.rag.retriever`)
----------------------------------------
Vector retrieval over maintenance document chunks.

The default backend is a TF-IDF vector index (scikit-learn) with cosine
similarity. It runs fully offline, needs no embedding-model download, builds in
milliseconds for a corpus of this size, and is deterministic, which keeps the
test suite reproducible.

The `BaseRetriever` interface lets a dense-embedding backend (e.g. ChromaDB with
sentence-transformer embeddings) be swapped in later without touching the
assistant or the API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.rag.knowledge_base import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a retriever together with its similarity score."""

    chunk: DocumentChunk
    score: float


class BaseRetriever(ABC):
    """Interface for document retrievers."""

    @abstractmethod
    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Returns the ``top_k`` most relevant chunks for ``query``."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of indexed chunks."""


class TfidfRetriever(BaseRetriever):
    """
    TF-IDF cosine-similarity retriever.

    Sensor identifiers such as ``s_11`` are kept as single tokens by the token
    pattern so that they can be matched exactly.
    """

    def __init__(self, chunks: Sequence[DocumentChunk], min_score: float = 0.01):
        if not chunks:
            raise ValueError("TfidfRetriever requires at least one chunk.")
        self.chunks: List[DocumentChunk] = list(chunks)
        self.min_score = float(min_score)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z]+_\d+\b|\b\w\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        self.matrix = self.vectorizer.fit_transform([c.search_text for c in self.chunks])

    @property
    def size(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        if not query or not query.strip():
            return []
        top_k = max(1, int(top_k))
        q_vec = self.vectorizer.transform([query])
        scores = linear_kernel(q_vec, self.matrix).ravel()
        # Stable ordering: score desc, then corpus order for ties.
        order = np.lexsort((np.arange(len(scores)), -scores))
        results: List[RetrievedChunk] = []
        for idx in order[:top_k]:
            score = float(scores[idx])
            if score < self.min_score:
                break
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=score))
        return results
