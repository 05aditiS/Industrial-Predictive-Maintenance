"""
Maintenance Knowledge Base Loader (`src.rag.knowledge_base`)
------------------------------------------------------------
Loads maintenance manuals / SOPs written as Markdown with a small front-matter
block, and splits them into section-level chunks for retrieval.

Each `##` heading starts a new chunk. The document's tags are attached to every
chunk so that queries mentioning a sensor name (e.g. ``s_11``) or a subsystem
(e.g. ``hpc``) match the relevant procedures even if the section body does not
repeat the term.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_DIR = PROJECT_ROOT / "docs" / "knowledge_base"

_FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable section of a maintenance document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    category: str
    text: str
    tags: List[str] = field(default_factory=list)
    source_path: str = ""

    @property
    def citation(self) -> str:
        """Human-readable citation label, e.g. ``[SOP-HPC-001 §Inspection steps]``."""
        return f"[{self.doc_id} §{self.section}]"

    @property
    def search_text(self) -> str:
        """Text indexed by the retriever (title, section, tags, and body)."""
        return " ".join([self.title, self.section, " ".join(self.tags), self.text])


def _parse_front_matter(raw: str) -> (Dict[str, str], str):
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, raw[match.end():]


def parse_markdown_document(path: Union[str, Path]) -> List[DocumentChunk]:
    """
    Parses one Markdown document into section chunks.

    Parameters
    ----------
    path : Union[str, Path]
        Path to a Markdown file with optional front matter.

    Returns
    -------
    List[DocumentChunk]
        One chunk per ``##`` section (text before the first ``##`` is kept as an
        "Overview" chunk when it is non-empty).
    """
    path = Path(path)
    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))

    doc_id = meta.get("doc_id", path.stem.upper())
    title = meta.get("title", path.stem.replace("_", " ").title())
    category = meta.get("category", "general")
    tags = [t.strip().lower() for t in meta.get("tags", "").split(",") if t.strip()]

    chunks: List[DocumentChunk] = []
    current_section = "Overview"
    current_lines: List[str] = []

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        # Drop the H1 title line if present; it is already captured in `title`.
        text = re.sub(r"^#\s+.*\n?", "", text).strip()
        if text:
            idx = len(chunks)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#{idx}",
                    doc_id=doc_id,
                    title=title,
                    section=current_section,
                    category=category,
                    text=text,
                    tags=tags,
                    source_path=str(path),
                )
            )

    for line in body.splitlines():
        heading = re.match(r"^##\s+(.*)", line)
        if heading:
            flush()
            current_section = heading.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()
    return chunks


def load_knowledge_base(kb_dir: Union[str, Path] = DEFAULT_KB_DIR) -> List[DocumentChunk]:
    """
    Loads every Markdown document in ``kb_dir`` (except README.md) as chunks.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist or contains no documents.
    """
    kb_dir = Path(kb_dir)
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    chunks: List[DocumentChunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        chunks.extend(parse_markdown_document(path))

    if not chunks:
        raise FileNotFoundError(f"No knowledge base documents found in: {kb_dir}")
    return chunks
