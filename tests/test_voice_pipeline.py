"""Automated unit and failure-isolation tests for the Malayalam Voice AI backend."""

import base64
import unittest
from typing import Optional, Sequence

from fastapi.testclient import TestClient

from pathlib import Path

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.conversation.manager import ConversationManager
from backend.app.main import create_app
from backend.app.pipeline import AppServices
from backend.app.services.knowledge.kerala_farming import (
    LocalKeralaFarmingKnowledgeProvider,
)
from backend.app.services.llm.base import ChatMessage, LLMProvider, LLMProviderError, LLMResult
from backend.app.services.stt.base import STTProvider, STTProviderError, STTResult
from backend.app.services.tts.base import TTSProvider, TTSProviderError, TTSResult
from backend.app.utils.audio import detect_tts_language, normalize_content_type


def _test_settings() -> Settings:
    return Settings(
        sarvam_api_key="test-sarvam-key",
        sarvam_stt_model="saaras:v3",
        sarvam_stt_language_code="unknown",
        sarvam_stt_mode="transcribe",
        sarvam_tts_model="bulbul:v3",
        sarvam_tts_speaker="kavya",
        sarvam_tts_language_code="ml-IN",
        sarvam_tts_codec="mp3",
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-3.8-flash",
        gemini_temperature=0.4,
        gemini_max_output_tokens=300,
        max_history_turns=2,
        max_audio_file_mb=1,
        api_timeout_seconds=10.0,
        frontend_origins=["http://localhost:8000"],
    )


class FakeSTTProvider(STTProvider):
    def __init__(self, transcript: str = "നമസ്കാരം", fail: bool = False) -> None:
        self.transcript = transcript
        self.fail = fail

    @property
    def provider_name(self) -> str:
        return "sarvam"

    def is_configured(self) -> bool:
        return True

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
        if self.fail:
            raise STTProviderError("Simulated STT outage")
        return STTResult(
            transcript=self.transcript,
            language_code="ml-IN",
            provider=self.provider_name,
            model=model or "saaras:v3",
            duration_ms=12.0,
        )


class FakeLLMProvider(LLMProvider):
    def __init__(self, reply: str = "സുഖമാണ്!", fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.seen_histories = []
        self.seen_instructions = []

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> Optional[str]:
        return "gemini-3.8-flash"

    def is_configured(self) -> bool:
        return True

    def generate(
        self,
        user_message: str,
        history: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
    ) -> LLMResult:
        self.seen_histories.append(list(history))
        self.seen_instructions.append(system_instruction)
        if self.fail:
            raise LLMProviderError("Simulated Gemini outage")
        return LLMResult(
            text=self.reply,
            provider=self.provider_name,
            model="gemini-3.8-flash",
            duration_ms=25.0,
            prompt_tokens=10,
            completion_tokens=8,
            total_tokens=18,
        )


class FakeTTSProvider(TTSProvider):
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    @property
    def provider_name(self) -> str:
        return "sarvam"

    def is_configured(self) -> bool:
        return True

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
        self.calls.append({"text": text, "language_code": language_code})
        if self.fail:
            raise TTSProviderError("Simulated TTS outage")
        sample = base64.b64encode(b"FAKE_MP3_BYTES").decode("ascii")
        return TTSResult(
            audio_base64=sample,
            audio_format=output_audio_codec or "mp3",
            provider=self.provider_name,
            model=model or "bulbul:v3",
            speaker=speaker or "kavya",
            language_code=language_code or "ml-IN",
            char_count=len(text),
            duration_ms=15.0,
        )


def _make_client(*, stt=None, llm=None, tts=None, knowledge=None) -> TestClient:
    settings = _test_settings()
    services = AppServices(
        settings=settings,
        stt_provider=stt or FakeSTTProvider(),
        llm_provider=llm or FakeLLMProvider(),
        tts_provider=tts or FakeTTSProvider(),
        conversation_manager=ConversationManager(max_history_turns=settings.max_history_turns),
        knowledge_provider=knowledge,
    )
    return TestClient(create_app(custom_services=services))


class VoicePipelineTests(unittest.TestCase):
    def test_health_hides_secrets(self):
        client = _make_client()
        res = client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertNotIn("test-sarvam-key", res.text)
        self.assertNotIn("test-gemini-key", res.text)

    def test_audio_validation_rejects_empty_and_bad_mime(self):
        client = _make_client()
        res_empty = client.post(
            "/api/voice",
            files={"file": ("empty.webm", b"", "audio/webm")},
        )
        self.assertEqual(res_empty.status_code, 400)

        res_bad = client.post(
            "/api/voice",
            files={"file": ("script.txt", b"hello", "text/plain")},
        )
        self.assertEqual(res_bad.status_code, 400)

    def test_codec_mime_normalization_and_language_detection(self):
        self.assertEqual(normalize_content_type("audio/webm;codecs=opus"), "audio/webm")
        self.assertEqual(detect_tts_language("നമസ്കാരം!"), "ml-IN")
        self.assertEqual(detect_tts_language("Hello, how can I help?"), "en-IN")

    def test_stt_failure_isolated(self):
        client = _make_client(stt=FakeSTTProvider(fail=True))
        res = client.post(
            "/api/voice",
            files={"file": ("mic.webm", b"AUDIO", "audio/webm;codecs=opus")},
            data={"session_id": "sess-1"},
        )
        self.assertEqual(res.status_code, 502)
        body = res.json()
        self.assertEqual(body["error_stage"], "stt")
        self.assertIsNone(body["user_text"])

    def test_llm_failure_preserves_recognized_user_text(self):
        client = _make_client(
            stt=FakeSTTProvider(transcript="ഇന്ന് മഴയുണ്ടോ?"),
            llm=FakeLLMProvider(fail=True),
        )
        res = client.post(
            "/api/voice",
            files={"file": ("mic.webm", b"AUDIO", "audio/webm")},
            data={"session_id": "sess-2"},
        )
        self.assertEqual(res.status_code, 502)
        body = res.json()
        self.assertEqual(body["error_stage"], "llm")
        self.assertEqual(body["user_text"], "ഇന്ന് മഴയുണ്ടോ?")
        self.assertIsNone(body["assistant_text"])

    def test_tts_failure_preserves_assistant_text_response(self):
        client = _make_client(
            stt=FakeSTTProvider(transcript="സുഖമാണോ?"),
            llm=FakeLLMProvider(reply="എനിക്ക് സുഖമാണ്, നന്ദി!"),
            tts=FakeTTSProvider(fail=True),
        )
        res = client.post(
            "/api/voice",
            files={"file": ("mic.webm", b"AUDIO", "audio/webm")},
            data={"session_id": "sess-3"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "partial_success")
        self.assertEqual(body["error_stage"], "tts")
        self.assertEqual(body["user_text"], "സുഖമാണോ?")
        self.assertEqual(body["assistant_text"], "എനിക്ക് സുഖമാണ്, നന്ദി!")
        self.assertIsNone(body["audio_base64"])
        self.assertIn("Audio generation failed", body["tts_error"])

    def test_session_isolation_and_history_limit(self):
        llm = FakeLLMProvider(reply="മറുപടി")
        client = _make_client(llm=llm)

        # Turn 1, 2, 3 on session A (max_history_turns=2 -> keeps max 4 messages)
        for idx in range(3):
            res = client.post(
                "/api/chat",
                json={"message": f"msg-{idx}", "session_id": "session-A"},
            )
            self.assertEqual(res.status_code, 200)

        # Session B must start with empty history
        res_b = client.post(
            "/api/chat",
            json={"message": "hello-B", "session_id": "session-B"},
        )
        self.assertEqual(res_b.status_code, 200)
        self.assertEqual(llm.seen_histories[-1], [])

        # Turn 4 on session A must see at most 4 messages (2 turns)
        client.post(
            "/api/chat",
            json={"message": "msg-3", "session_id": "session-A"},
        )
        self.assertEqual(len(llm.seen_histories[-1]), 4)
        self.assertEqual(llm.seen_histories[-1][0].content, "msg-1")

    def test_invalid_session_id_rejected(self):
        client = _make_client()
        res = client.post(
            "/api/chat",
            json={"message": "hi", "session_id": "../bad/session"},
        )
        self.assertEqual(res.status_code, 400)

    def test_frontend_served_and_cors_configured(self):
        client = _make_client()
        res = client.get("/", headers={"Origin": "http://localhost:8000"})
        self.assertEqual(res.status_code, 200)
        self.assertIn("Vayal AI", res.text)
        self.assertIn("വയൽ AI", res.text)
        self.assertIn("Your Intelligent Farming Companion", res.text)
        self.assertNotIn("Karshaka Sahayi", res.text)
        self.assertNotIn("കർഷക സഹായി", res.text)
        # Voice-first workspace is directly rendered without standalone TTS/STT tabs
        self.assertIn("voiceAssistantWorkspace", res.text)
        self.assertIn("loopRecordBtn", res.text)
        self.assertIn("autoPlayToggleBtn", res.text)
        self.assertIn("headerProfileBtn", res.text)
        self.assertIn("headerDocsBtn", res.text)
        self.assertNotIn("tabBtn-tts", res.text)
        self.assertNotIn("tabBtn-stt", res.text)
        self.assertNotIn("panel-tts", res.text)
        self.assertNotIn("panel-stt", res.text)
        self.assertEqual(
            res.headers.get("access-control-allow-origin"),
            "http://localhost:8000",
        )

    def test_internal_tts_and_stt_endpoints_remain_functional(self):
        client = _make_client()
        tts_res = client.post("/api/tts", json={"text": "നമസ്കാരം"})
        self.assertEqual(tts_res.status_code, 200)
        self.assertIn("audio_base64", tts_res.json())

        stt_res = client.post(
            "/api/stt",
            files={"file": ("mic.webm", b"AUDIO", "audio/webm")},
        )
        self.assertEqual(stt_res.status_code, 200)
        self.assertEqual(stt_res.json()["transcript"], "നമസ്കാരം")

    def test_kerala_farming_rag_and_response_formats(self):
        kb_path = PROJECT_ROOT / "knowledge_base" / "kerala_farming_kb.json"
        kb = LocalKeralaFarmingKnowledgeProvider(kb_path)
        self.assertTrue(kb.is_configured())

        # Bilingual retrieval works for Malayalam and English queries
        ml_hits = kb.retrieve("വാഴയുടെ ഇലയിൽ മഞ്ഞപ്പും പുള്ളിയും കാണുന്നു", top_k=2)
        self.assertTrue(any(c.id == "banana_vazha" for c in ml_hits))

        en_hits = kb.retrieve("How to prevent quick wilt in black pepper?", top_k=2)
        self.assertTrue(any(c.id == "pepper_kurumulaku" for c in en_hits))

        llm = FakeLLMProvider(reply="പ്രശ്നം: ഇലപ്പുള്ളി രോഗം.\nപരിഹാരം: ഉണങ്ങിയ ഇലകൾ നീക്കം ചെയ്യുക.")
        client = _make_client(llm=llm, knowledge=kb)

        # Prompt endpoint returns formats & farmer starter prompts
        prompts_res = client.get("/api/prompts")
        self.assertEqual(prompts_res.status_code, 200)
        prompts_body = prompts_res.json()
        self.assertGreaterEqual(len(prompts_body["supporting_prompts"]), 4)
        self.assertTrue(any(f["id"] == "problem_solution" for f in prompts_body["response_formats"]))

        # Turn 1 injects RAG context + requested response_format into system instruction
        res1 = client.post(
            "/api/chat",
            json={
                "message": "വാഴയുടെ ഇലയിൽ മഞ്ഞപ്പ് കാണുന്നു",
                "session_id": "farmer-1",
                "response_format": "problem_solution",
                "generate_audio": False,
            },
        )
        self.assertEqual(res1.status_code, 200)
        body1 = res1.json()
        self.assertEqual(body1["response_format"], "problem_solution")
        self.assertTrue(any("വാഴ" in s for s in body1["context_sources"]))
        self.assertIn("Vayal AI", llm.seen_instructions[-1])
        self.assertIn("KERALA FARMING KNOWLEDGE BASE", llm.seen_instructions[-1])
        self.assertIn("RESPONSE FORMAT REQUIREMENT (problem_solution)", llm.seen_instructions[-1])

        # Turn 2 vague follow-up still inherits previous turn's farming context
        res2 = client.post(
            "/api/chat",
            json={
                "message": "ഇതിന് എന്ത് ചെയ്യണം?",
                "session_id": "farmer-1",
                "response_format": "quick_voice",
                "generate_audio": False,
            },
        )
        self.assertEqual(res2.status_code, 200)
        body2 = res2.json()
        self.assertEqual(body2["response_format"], "quick_voice")
        self.assertTrue(any("വാഴ" in s for s in body2["context_sources"]))


if __name__ == "__main__":
    unittest.main()
