"""Abstract base classes and data contracts for Language Model providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Optional, Sequence


class LLMProviderError(Exception):
    """Raised when an LLM provider fails or is misconfigured."""


@dataclass(frozen=True)
class ChatMessage:
    """Single conversational turn stored in session history."""

    role: Literal["user", "assistant"]
    content: str


@dataclass
class LLMResult:
    """Standardized response returned by any LLM provider."""

    text: str
    provider: str = ""
    model: str = ""
    duration_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class LLMProvider(ABC):
    """Interface that every LLM provider must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the LLM provider (e.g., 'gemini')."""

    @property
    @abstractmethod
    def model_name(self) -> Optional[str]:
        """Active model identifier."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required API key and model are configured."""

    @abstractmethod
    def generate(
        self,
        user_message: str,
        history: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
    ) -> LLMResult:
        """Generate an assistant reply given the current message and history."""
