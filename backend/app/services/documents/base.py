"""Abstract base classes and contracts for agricultural document retrieval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


class DocumentRetrieverError(Exception):
    """Raised when document retrieval fails."""


@dataclass(frozen=True)
class DocumentChunk:
    """Retrieved text chunk with full source attribution metadata."""

    doc_id: str
    title: str
    source: str
    filename: str
    file: str
    category: str
    page_or_section: Optional[str]
    last_verified: Optional[str]
    content: str
    score: float = 0.0


class DocumentRetriever(ABC):
    """Interface for document retrieval (swap keyword/BM25 for vector DB later)."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the document retriever implementation."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when the document repository index is available."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        preferred_crops: Optional[List[str]] = None,
    ) -> List[DocumentChunk]:
        """Return top_k ranked document chunks relevant to the farmer's query."""
