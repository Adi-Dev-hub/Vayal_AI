"""Abstract base classes and data contracts for Knowledge / RAG providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


class KnowledgeProviderError(Exception):
    """Raised when a knowledge retrieval provider fails."""


@dataclass(frozen=True)
class KnowledgeChunk:
    """Single retrieved context snippet used to ground LLM responses."""

    id: str
    title: str
    category: str
    content: str
    score: float = 0.0


class KnowledgeProvider(ABC):
    """Interface that every RAG / Knowledge provider must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the knowledge provider."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when the knowledge store is ready to query."""

    @abstractmethod
    def retrieve(self, query: str, *, top_k: int = 3) -> List[KnowledgeChunk]:
        """Return top_k relevant knowledge chunks for the user query."""
