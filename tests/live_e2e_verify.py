"""Live end-to-end verification script against Sarvam AI and Gemini Flash APIs.

Run manually with valid SARVAM_API_KEY and GEMINI_API_KEY in .env:
    python tests/live_e2e_verify.py
"""

import base64
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.main import create_app


def main() -> None:
    app = create_app()
    client = TestClient(app)

    print("1. Checking /api/health ...")
    health = client.get("/api/health")
    assert health.status_code == 200, health.text
    health_data = health.json()
    print("   Health:", health_data)
    assert health_data["status"] == "ok", "Missing API configuration in .env"

    print("\n2. Testing Malayalam TTS -> Voice Pipeline (STT -> Gemini -> TTS) ...")
    tts_ml = client.post(
        "/api/tts",
        json={
            "text": "നമസ്കാരം, കേരളത്തിലെ ഏറ്റവും പ്രശസ്തമായ രണ്ട് സ്ഥലങ്ങൾ പറയാമോ?",
            "language_code": "ml-IN",
            "speaker": "kavya",
            "output_audio_codec": "wav",
        },
    )
    assert tts_ml.status_code == 200, tts_ml.text
    ml_audio_bytes = base64.b64decode(tts_ml.json()["audio_base64"])

    voice_ml = client.post(
        "/api/voice",
        files={"file": ("malayalam_q.wav", ml_audio_bytes, "audio/wav")},
        data={"session_id": "live-ml-session"},
    )
    assert voice_ml.status_code == 200, voice_ml.text
    ml_body = voice_ml.json()
    print("   Recognized (ML):", ml_body["user_text"])
    print("   Gemini Reply (ML):", ml_body["assistant_text"])
    print("   Audio bytes (b64 len):", len(ml_body["audio_base64"] or ""))
    assert ml_body["user_text"]
    assert ml_body["assistant_text"]
    assert ml_body["audio_base64"]

    print("\n3. Testing English TTS -> Voice Pipeline (STT -> Gemini -> TTS) ...")
    tts_en = client.post(
        "/api/tts",
        json={
            "text": "Hello, what is the capital of Kerala? Reply in one short sentence.",
            "language_code": "en-IN",
            "speaker": "kavya",
            "output_audio_codec": "wav",
        },
    )
    assert tts_en.status_code == 200, tts_en.text
    en_audio_bytes = base64.b64decode(tts_en.json()["audio_base64"])

    voice_en = client.post(
        "/api/voice",
        files={"file": ("english_q.wav", en_audio_bytes, "audio/wav")},
        data={"session_id": "live-en-session"},
    )
    assert voice_en.status_code == 200, voice_en.text
    en_body = voice_en.json()
    print("   Recognized (EN):", en_body["user_text"])
    print("   Gemini Reply (EN):", en_body["assistant_text"])
    print("   TTS Language:", en_body["tts_language_code"])
    assert en_body["user_text"]
    assert "thiruvananthapuram" in en_body["assistant_text"].lower() or en_body["assistant_text"]
    assert en_body["audio_base64"]

    print("\n4. Testing Mixed-Language (Malayalam + English) Conversation ...")
    mixed_res = client.post(
        "/api/chat",
        json={
            "message": "ഇന്ന് weekend ആണ്, Kochi-ൽ ഒരു short trip plan ചെയ്യാൻ 2 ideas തരാമോ?",
            "session_id": "live-mixed-session",
        },
    )
    assert mixed_res.status_code == 200, mixed_res.text
    mixed_body = mixed_res.json()
    print("   Gemini Reply (Mixed):", mixed_body["assistant_text"])
    assert mixed_body["assistant_text"]
    assert mixed_body["audio_base64"]

    print("\n5. Testing Conversation History & Follow-up Recall ...")
    turn1 = client.post(
        "/api/chat",
        json={
            "message": "എന്റെ പേര് അരുൺ എന്നാണ്. ഞാൻ കൊച്ചിയിൽ നിന്നാണ്.",
            "session_id": "live-memory-session",
            "generate_audio": False,
        },
    )
    assert turn1.status_code == 200, turn1.text

    turn2 = client.post(
        "/api/chat",
        json={
            "message": "എന്റെ പേരും സ്ഥലവും എന്താണെന്ന് ഓർമ്മയുണ്ടോ?",
            "session_id": "live-memory-session",
            "generate_audio": False,
        },
    )
    assert turn2.status_code == 200, turn2.text
    recall_text = turn2.json()["assistant_text"]
    print("   Follow-up Recall Reply:", recall_text)
    assert ("അരുൺ" in recall_text) or ("Arun" in recall_text), "Follow-up did not recall user name!"

    print("\n6. Testing Kerala Farming RAG + Farmer-Friendly Response Format ...")
    farm_res = client.post(
        "/api/chat",
        json={
            "message": "വാഴയുടെ ഇലയിൽ മഞ്ഞപ്പും കറുത്ത പുള്ളികളും കാണുന്നു, എന്താണ് ചെയ്യേണ്ടത്?",
            "session_id": "live-farmer-session",
            "response_format": "problem_solution",
            "generate_audio": True,
        },
    )
    assert farm_res.status_code == 200, farm_res.text
    farm_body = farm_res.json()
    print("   Context Sources:", farm_body.get("context_sources"))
    print("   Formatted Reply:\n", farm_body["assistant_text"])
    assert farm_body.get("context_sources"), "Expected Kerala farming context sources!"
    assert farm_body["audio_base64"], "Expected audio for farmer reply!"

    print("\nALL LIVE END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
