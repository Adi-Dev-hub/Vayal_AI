"""Abstract base classes and data contracts for Text-to-Speech providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


class TTSProviderError(Exception):
    """Raised when a Text-to-Speech provider fails or is misconfigured."""


@dataclass
class TTSResult:
    """Standardized synthesized audio payload returned by any TTS provider."""

    audio_base64: str
    audio_format: str
    provider: str = ""
    model: str = ""
    speaker: Optional[str] = None
    language_code: str = ""
    char_count: int = 0
    duration_ms: float = 0.0
    request_id: Optional[str] = None


class TTSProvider(ABC):
    """Interface that every Text-to-Speech provider must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the TTS provider (e.g., 'sarvam')."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials and model settings exist."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        language_code: Optional[str] = None,
        speaker: Optional[str] = None,
        model: Optional[str] = None,
        pace: Optional[float] = None,
        pitch: Optional[float] = None,
        output_audio_codec: Optional[str] = None,
    ) -> TTSResult:
        """Synthesize text into base64-encoded browser-playable audio."""
