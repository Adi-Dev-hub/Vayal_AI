"""Centralized configuration loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"


def _load_env_file(env_path: Path) -> None:
    """Load environment variables from .env without overriding host env unless needed."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def _get_optional_str(name: str) -> Optional[str]:
    val = os.getenv(name, "").strip()
    return val or None


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _parse_origins(raw: Optional[str]) -> List[str]:
    if not raw:
        return ["http://localhost:8000", "http://127.0.0.1:8000"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:8000", "http://127.0.0.1:8000"]


@dataclass(frozen=True)
class Settings:
    """Application settings sourced from environment variables."""

    # Sarvam AI (STT & TTS)
    sarvam_api_key: Optional[str]
    sarvam_stt_model: Optional[str]
    sarvam_stt_language_code: str
    sarvam_stt_mode: str
    sarvam_tts_model: Optional[str]
    sarvam_tts_speaker: str
    sarvam_tts_language_code: str
    sarvam_tts_codec: str

    # Gemini (LLM)
    gemini_api_key: Optional[str]
    gemini_model: Optional[str]
    gemini_temperature: float
    gemini_max_output_tokens: int

    # Conversation, audio validation, timeouts, CORS
    max_history_turns: int
    max_audio_file_mb: int
    api_timeout_seconds: float
    frontend_origins: List[str]

    # Kerala farming knowledge (RAG) & response formatting
    knowledge_enabled: bool = True
    knowledge_top_k: int = 3
    default_response_format: str = "action_steps"

    # Farmer profiles & local agricultural document repository
    farmer_profile_enabled: bool = True
    profile_storage: str = "sqlite"
    profile_db_path: str = "backend/app/data/farmer_profiles.db"
    document_knowledge_enabled: bool = True
    document_knowledge_top_k: int = 3
    document_chunk_size: int = 1000
    document_chunk_overlap: int = 150
    knowledge_base_dir: str = "knowledge_base"
    max_document_file_mb: int = 25
    admin_api_key: Optional[str] = None

    @property
    def max_audio_bytes(self) -> int:
        return self.max_audio_file_mb * 1024 * 1024

    @property
    def max_document_bytes(self) -> int:
        return self.max_document_file_mb * 1024 * 1024


def load_settings() -> Settings:
    """Load and return centralized application settings."""
    _load_env_file(ENV_PATH)

    return Settings(
        sarvam_api_key=_get_optional_str("SARVAM_API_KEY"),
        sarvam_stt_model=_get_optional_str("SARVAM_STT_MODEL"),
        sarvam_stt_language_code=_get_optional_str("SARVAM_STT_LANGUAGE_CODE") or "unknown",
        sarvam_stt_mode=_get_optional_str("SARVAM_STT_MODE") or "transcribe",
        sarvam_tts_model=_get_optional_str("SARVAM_TTS_MODEL"),
        sarvam_tts_speaker=_get_optional_str("SARVAM_TTS_SPEAKER") or "kavya",
        sarvam_tts_language_code=_get_optional_str("SARVAM_TTS_LANGUAGE_CODE") or "ml-IN",
        sarvam_tts_codec=_get_optional_str("SARVAM_TTS_CODEC") or "mp3",
        gemini_api_key=_get_optional_str("GEMINI_API_KEY"),
        gemini_model=_get_optional_str("GEMINI_MODEL"),
        gemini_temperature=_get_float("GEMINI_TEMPERATURE", 0.4),
        gemini_max_output_tokens=_get_int("GEMINI_MAX_OUTPUT_TOKENS", 300),
        max_history_turns=_get_int("MAX_HISTORY_TURNS", 10),
        max_audio_file_mb=_get_int("MAX_AUDIO_FILE_MB", 15),
        api_timeout_seconds=_get_float("API_TIMEOUT_SECONDS", 30.0),
        frontend_origins=_parse_origins(_get_optional_str("FRONTEND_ORIGIN")),
        knowledge_enabled=_get_bool("KNOWLEDGE_ENABLED", True),
        knowledge_top_k=_get_int("KNOWLEDGE_TOP_K", 3),
        default_response_format=_get_optional_str("DEFAULT_RESPONSE_FORMAT") or "action_steps",
        farmer_profile_enabled=_get_bool("FARMER_PROFILE_ENABLED", True),
        profile_storage=_get_optional_str("PROFILE_STORAGE") or "sqlite",
        profile_db_path=_get_optional_str("PROFILE_DB_PATH")
        or "backend/app/data/farmer_profiles.db",
        document_knowledge_enabled=_get_bool("DOCUMENT_KNOWLEDGE_ENABLED", True),
        document_knowledge_top_k=_get_int("DOCUMENT_KNOWLEDGE_TOP_K", 3),
        document_chunk_size=_get_int("DOCUMENT_CHUNK_SIZE", 1000),
        document_chunk_overlap=_get_int("DOCUMENT_CHUNK_OVERLAP", 150),
        knowledge_base_dir=_get_optional_str("KNOWLEDGE_BASE_DIR") or "knowledge_base",
        max_document_file_mb=_get_int("MAX_DOCUMENT_FILE_MB", 25),
        admin_api_key=_get_optional_str("ADMIN_API_KEY"),
    )
