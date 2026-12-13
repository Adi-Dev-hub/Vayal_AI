"""Sarvam AI Bulbul Text-to-Speech provider implementation."""

import time
from typing import Any, Dict, Optional

from sarvamai import SarvamAI

from backend.app.config import Settings
from backend.app.services.tts.base import TTSProvider, TTSProviderError, TTSResult


class SarvamTTSProvider(TTSProvider):
    """Text-to-Speech provider backed by Sarvam AI's Bulbul models."""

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
            and self._settings.sarvam_tts_model
        )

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
        if not self._client:
            raise TTSProviderError(
                "SARVAM_API_KEY is not configured. Add it to your .env file."
            )

        clean_text = text.strip()
        if not clean_text:
            raise TTSProviderError("Cannot synthesize empty text.")

        selected_model = model or self._settings.sarvam_tts_model
        if not selected_model:
            raise TTSProviderError(
                "SARVAM_TTS_MODEL is not configured. Set it in your .env file."
            )

        selected_language = language_code or self._settings.sarvam_tts_language_code
        selected_speaker = speaker or self._settings.sarvam_tts_speaker
        selected_codec = output_audio_codec or self._settings.sarvam_tts_codec

        kwargs: Dict[str, Any] = {
            "text": clean_text,
            "language_code": selected_language,
            "model": selected_model,
            "output_audio_codec": selected_codec,
        }
        if selected_speaker:
            kwargs["speaker"] = selected_speaker
        if pace is not None and pace != 1.0:
            kwargs["pace"] = pace
        if pitch is not None and pitch != 0.0 and selected_model == "bulbul:v2":
            kwargs["pitch"] = pitch

        started = time.perf_counter()
        try:
            response = self._client.text_to_speech.convert(**kwargs)
        except Exception as exc:
            raise TTSProviderError(f"Sarvam TTS request failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not response.audios or len(response.audios) == 0:
            raise TTSProviderError("Sarvam TTS returned no audio data.")

        return TTSResult(
            audio_base64=response.audios[0],
            audio_format=selected_codec,
            provider=self.provider_name,
            model=selected_model,
            speaker=selected_speaker,
            language_code=selected_language,
            char_count=len(clean_text),
            duration_ms=round(elapsed_ms, 2),
            request_id=response.request_id,
        )
