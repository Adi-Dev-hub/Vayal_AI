"""Abstract base classes and data contracts for Speech-to-Text providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


class STTProviderError(Exception):
    """Raised when a Speech-to-Text provider fails or is misconfigured."""


@dataclass
class STTResult:
    """Standardized transcription output returned by any STT provider."""

    transcript: str
    language_code: Optional[str] = None
    language_probability: Optional[float] = None
    provider: str = ""
    model: str = ""
    duration_ms: float = 0.0
    request_id: Optional[str] = None


class STTProvider(ABC):
    """Interface that every Speech-to-Text provider must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the STT provider (e.g., 'sarvam')."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials and model settings exist."""

    @abstractmethod
    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        *,
        language_code: Optional[str] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> STTResult:
        """Transcribe audio bytes into text."""
