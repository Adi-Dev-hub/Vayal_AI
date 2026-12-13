"""Google Gemini Flash provider implementation using the official google-genai SDK."""

import time
from typing import List, Optional, Sequence

from google import genai
from google.genai import types

from backend.app.config import Settings
from backend.app.services.llm.base import (
    ChatMessage,
    LLMProvider,
    LLMProviderError,
    LLMResult,
)

DEFAULT_MULTILINGUAL_SYSTEM_INSTRUCTION = (
    "You are a helpful, friendly Malayalam-speaking voice AI assistant. "
    "You directly understand Malayalam, English, and mixed Malayalam-English (Manglish) speech without translating unnecessarily. "
    "Always reply in the same language the user used: "
    "if the user writes or speaks in Malayalam, respond in natural Malayalam script; "
    "if the user uses English, respond in English; "
    "if the user uses mixed Malayalam and English, respond naturally in the same style. "
    "Keep responses conversational, accurate, and concise (typically 1 to 3 sentences) so they sound natural when spoken aloud. "
    "Avoid markdown bullets, asterisks, or heavy formatting."
)


class GeminiLLMProvider(LLMProvider):
    """LLM provider backed by Google Gemini Flash models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        timeout_ms = max(1000, int(settings.api_timeout_seconds * 1000))
        self._client = (
            genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(
                        attempts=3,
                        initial_delay=1.0,
                        max_delay=4.0,
                        http_status_codes=[429, 500, 503, 504],
                    ),
                ),
            )
            if settings.gemini_api_key
            else None
        )

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> Optional[str]:
        return self._settings.gemini_model

    def is_configured(self) -> bool:
        return bool(self._client is not None and self._settings.gemini_model)

    def generate(
        self,
        user_message: str,
        history: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
    ) -> LLMResult:
        if not self._client:
            raise LLMProviderError(
                "GEMINI_API_KEY is not configured. Add it to your .env file."
            )

        model = self._settings.gemini_model
        if not model:
            raise LLMProviderError(
                "GEMINI_MODEL is not configured. Set a supported Gemini Flash model ID in your .env file."
            )

        clean_message = user_message.strip()
        if not clean_message:
            raise LLMProviderError("Cannot send an empty message to Gemini.")

        # Convert conversation history + current user message into Gemini Content items.
        contents: List[types.Content] = []
        for msg in history:
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=clean_message)],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction or DEFAULT_MULTILINGUAL_SYSTEM_INSTRUCTION,
            temperature=self._settings.gemini_temperature,
            max_output_tokens=self._settings.gemini_max_output_tokens,
        )

        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        reply_text = self._extract_text(response)
        if not reply_text:
            raise LLMProviderError("Gemini returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        completion_tokens = (
            getattr(usage, "candidates_token_count", None) if usage else None
        )
        total_tokens = getattr(usage, "total_token_count", None) if usage else None

        return LLMResult(
            text=reply_text,
            provider=self.provider_name,
            model=model,
            duration_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _extract_text(response: object) -> str:
        """Extract non-thought text parts cleanly without triggering SDK warnings."""
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            chunks = [
                part.text
                for part in parts
                if getattr(part, "text", None) and not getattr(part, "thought", False)
            ]
            if chunks:
                return "".join(chunks).strip()
        return (getattr(response, "text", None) or "").strip()
