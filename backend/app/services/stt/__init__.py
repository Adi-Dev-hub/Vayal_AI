"""Speech-to-Text provider package."""

from .base import STTProvider, STTProviderError, STTResult
from .sarvam import SarvamSTTProvider

__all__ = ["STTProvider", "STTProviderError", "STTResult", "SarvamSTTProvider"]
