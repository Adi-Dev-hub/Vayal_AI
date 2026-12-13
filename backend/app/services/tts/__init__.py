"""Text-to-Speech provider package."""

from .base import TTSProvider, TTSProviderError, TTSResult
from .sarvam import SarvamTTSProvider

__all__ = ["TTSProvider", "TTSProviderError", "TTSResult", "SarvamTTSProvider"]
