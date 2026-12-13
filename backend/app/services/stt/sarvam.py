"""Sarvam AI Saaras Speech-to-Text provider implementation."""

import time
from typing import Optional

from sarvamai import SarvamAI

from backend.app.config import Settings
from backend.app.services.stt.base import STTProvider, STTProviderError, STTResult


class SarvamSTTProvider(STTProvider):
    """Speech-to-Text provider backed by Sarvam AI's Saaras models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = (
            SarvamAI(
                api_subscription_key=settings.sarvam_api_key,
                timeout=settings.api_timeout_seconds,
            )
            if settings.sarvam_api_key
            else None
        )

    @property
    def provider_name(self) -> str:
        return "sarvam"

    def is_configured(self) -> bool:
        return bool(
            self._client is not None
            and self._settings.sarvam_api_key
            and self._settings.sarvam_api_key != "your_api_key_here"
            and self._settings.sarvam_stt_model
        )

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
        if not self._client:
            raise STTProviderError(
                "SARVAM_API_KEY is not configured. Add it to your .env file."
            )

        selected_model = model or self._settings.sarvam_stt_model
        if not selected_model:
            raise STTProviderError(
                "SARVAM_STT_MODEL is not configured. Set it in your .env file."
            )

        selected_language = language_code or self._settings.sarvam_stt_language_code
        selected_mode = mode or self._settings.sarvam_stt_mode

        started = time.perf_counter()
        try:
            response = self._client.speech_to_text.transcribe(
                file=(filename, audio_bytes, content_type),
                language_code=selected_language,
                model=selected_model,
                mode=selected_mode,
            )
        except Exception as exc:
            raise STTProviderError(f"Sarvam STT request failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        transcript = (response.transcript or "").strip()

        return STTResult(
            transcript=transcript,
            language_code=response.language_code or selected_language,
            language_probability=response.language_probability,
            provider=self.provider_name,
            model=selected_model,
            duration_ms=round(elapsed_ms, 2),
            request_id=response.request_id,
        )
