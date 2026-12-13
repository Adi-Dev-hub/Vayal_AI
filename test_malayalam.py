import os
import base64

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

if not os.getenv("SARVAM_API_KEY") and os.path.exists(".env"):
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))

from sarvamai import SarvamAI

api_key = os.getenv("SARVAM_API_KEY")
if not api_key:
    raise ValueError("SARVAM_API_KEY is not set. Please add it to your .env file.")

client = SarvamAI(api_subscription_key=api_key)

def test_malayalam_tts():
    print("=" * 50)
    print("Testing Malayalam Text-to-Speech (TTS)...")
    text = "നമസ്കാരം! സാർവം എഐ മലയാളം ടെക്സ്റ്റ് ടു സ്പീച്ച് വിജയകരമായി പ്രവർത്തിക്കുന്നു."
    print(f"Text: {text}")
    print("Speaker: kavya, Model: bulbul:v3, Codec: wav")

    response = client.text_to_speech.convert(
        text=text,
        language_code="ml-IN",
        speaker="kavya",
        model="bulbul:v3",
        output_audio_codec="wav",
    )

    if response.audios and len(response.audios) > 0:
        audio_bytes = base64.b64decode(response.audios[0])
        output_file = "output_malayalam.wav"
        with open(output_file, "wb") as f:
            f.write(audio_bytes)
        print(f"[SUCCESS] Audio saved to '{output_file}' ({len(audio_bytes)} bytes)")
        return output_file
    else:
        print("[FAIL] No audio returned.")
        return None

def test_malayalam_stt(audio_file):
    print("=" * 50)
    print("Testing Malayalam Speech-to-Text (STT)...")
    print(f"Transcribing audio file: {audio_file}")

    with open(audio_file, "rb") as f:
        audio_bytes = f.read()

    response = client.speech_to_text.transcribe(
        file=(audio_file, audio_bytes, "audio/wav"),
        language_code="ml-IN",
        model="saaras:v3",
        mode="transcribe",
    )

    print(f"[SUCCESS] Transcribed Malayalam Text:\n>>> {response.transcript}")
    if response.language_code:
        print(f"Detected Language: {response.language_code}")
    return response.transcript

if __name__ == "__main__":
    audio_path = test_malayalam_tts()
    if audio_path:
        test_malayalam_stt(audio_path)

