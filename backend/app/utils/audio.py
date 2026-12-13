"""Audio upload validation and language detection utilities."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

ALLOWED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".webm",
    ".ogg",
    ".opus",
    ".m4a",
    ".mp4",
    ".flac",
    ".aac",
    ".amr",
    ".wma",
}

ALLOWED_AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mp3",
    "audio/mpeg",
    "audio/mpeg3",
    "audio/x-mpeg-3",
    "audio/webm",
    "video/webm",  # Some browsers label MediaRecorder webm streams as video/webm
    "audio/ogg",
    "audio/opus",
    "audio/flac",
    "audio/x-flac",
    "audio/aac",
    "audio/x-aac",
    "audio/mp4",
    "audio/x-m4a",
    "audio/m4a",
    "audio/amr",
    "audio/x-ms-wma",
    "application/octet-stream",
}

_MALAYALAM_CHAR_RE = re.compile(r"[\u0D00-\u0D7F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


class AudioValidationError(ValueError):
    """Raised when an uploaded audio file fails validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedAudio:
    """Normalized audio metadata after validation."""

    data: bytes
    filename: str
    content_type: str


def normalize_content_type(content_type: Optional[str]) -> str:
    """Strip codec parameters (e.g., 'audio/webm;codecs=opus' -> 'audio/webm')."""
    if not content_type:
        return "audio/webm"
    base = content_type.split(";", 1)[0].strip().lower()
    if base == "video/webm":
        return "audio/webm"
    return base or "audio/webm"


def validate_audio_upload(
    data: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    max_bytes: int,
) -> ValidatedAudio:
    """Validate uploaded audio bytes, size, extension, and MIME type."""
    if not data:
        raise AudioValidationError("Uploaded audio file is empty.", status_code=400)

    if len(data) > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        raise AudioValidationError(
            f"Audio file exceeds maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    safe_name = Path(filename or "recording.webm").name or "recording.webm"
    ext = Path(safe_name).suffix.lower()
    normalized_mime = normalize_content_type(content_type)

    if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio file extension '{ext}'.",
            status_code=400,
        )

    if normalized_mime not in ALLOWED_AUDIO_MIME_TYPES:
        raise AudioValidationError(
            f"Unsupported audio content type '{normalized_mime}'.",
            status_code=400,
        )

    # Ensure filename has an extension matching common browser recordings.
    if not ext:
        safe_name = f"{safe_name}.webm"

    return ValidatedAudio(
        data=data,
        filename=safe_name,
        content_type=normalized_mime,
    )


def detect_tts_language(text: str, default_language: str = "ml-IN") -> str:
    """Choose 'ml-IN' for Malayalam/mixed text and 'en-IN' for English-only text."""
    if _MALAYALAM_CHAR_RE.search(text):
        return "ml-IN"
    if _LATIN_CHAR_RE.search(text):
        return "en-IN"
    return default_language
