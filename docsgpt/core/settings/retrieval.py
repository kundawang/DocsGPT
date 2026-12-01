"""Retrieval strategy and GraphRAG."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, field_validator

from docsgpt.core.settings._shared import SettingsGroup, normalize_choice


class RetrievalSettings(SettingsGroup):
    """Which vector store answers searches and how retrieval fans out across sources."""

    VECTOR_STORE: Literal["faiss", "elasticsearch", "mongodb", "qdrant", "milvus", "pgvector"] = Field(
        default="faiss", description="Vector store backend."
    )
    RETRIEVAL_MAX_PARALLEL_SOURCES: int = Field(
        default=4,
        ge=1,
        description="Concurrent per-source searches in one retrieval; the query is embedded once and shared.",
    )
    RETRIEVAL_SOURCE_TIMEOUT: float = Field(
        default=30.0,
        ge=0,
        description=(
            "Total wall-clock deadline in seconds for the per-source searches of one retrieval. "
            "A source still running when the deadline fires is recorded as failed and skipped while "
            "the sources that already answered are merged in source order; 0 disables the deadline "
            "and waits for every source. The remaining time is also forwarded to each vector store "
            "client as its request timeout."
        ),
    )
    PER_SOURCE_RETRIEVAL_ENABLED: bool = Field(
        default=True,
        description="Kill-switch for per-source retrieval dispatch; False collapses to a single retriever.",
    )
    GRAPHRAG_ENABLED: bool = Field(default=False, description="Gates graph-aware ingestion and retrieval.")
    GRAPHRAG_EXTRACTION_MODEL: Optional[str] = Field(
        default=None,
        description=(
            "Model for ingest-time graph extraction when the source sets none; unset, or a model the instance "
            "has disabled, uses the source owner's task model: their pick in Settings > General, else the "
            "instance's in Admin > Defaults, else TASK_MODEL_ID, else the default model."
        ),
    )
    GRAPHRAG_MAX_CHUNKS_FOR_EXTRACTION: int = Field(
        default=2000, ge=0, description="Hard cap on chunks extracted per source (cost control); 0 extracts nothing."
    )
    GRAPHRAG_EXTRACTION_WORKERS: int = Field(
        default=8,
        ge=1,
        le=32,
        description=(
            "Concurrent extraction calls during ingest. Model calls run in parallel while "
            "graph writes stay serial, so ordering and idempotency are unchanged; 1 is fully serial."
        ),
    )

    @field_validator("VECTOR_STORE", mode="before")
    @classmethod
    def _normalize_vector_store(cls, v):
        return normalize_choice(v)
