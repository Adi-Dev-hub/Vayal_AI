"""Voice pipeline route (/api/voice) and standalone /api/stt, /api/tts routes."""

import time
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from backend.app.conversation.manager import InvalidSessionError
from backend.app.pipeline import execute_voice_pipeline
from backend.app.services.stt.base import STTProviderError
from backend.app.services.tts.base import TTSProviderError
from backend.app.utils.audio import AudioValidationError, validate_audio_upload
from backend.app.utils.usage_logger import log_usage_event

router = APIRouter(tags=["voice"])


class TTSRequest(BaseModel):
    text: str
    speaker: Optional[str] = None
    model: Optional[str] = None
    language_code: Optional[str] = None
    pace: Optional[float] = 1.0
    pitch: Optional[float] = 0.0
    output_audio_codec: Optional[str] = None


@router.post("/api/voice")
async def voice_pipeline(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    farmer_id: Optional[str] = Form(None),
    stt_model: Optional[str] = Form(None),
    stt_mode: Optional[str] = Form(None),
    stt_language_code: Optional[str] = Form(None),
    speaker: Optional[str] = Form(None),
    tts_model: Optional[str] = Form(None),
    response_format: Optional[str] = Form(None),
):
    """Process audio through Sarvam STT -> Profile + RAG -> Gemini Flash -> Sarvam TTS."""
    services = request.app.state.services

    try:
        resolved_session = services.conversation_manager.resolve_session_id(session_id)
    except InvalidSessionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_bytes = await file.read()
    try:
        validated = validate_audio_upload(
            data=raw_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=services.settings.max_audio_bytes,
        )
    except AudioValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return execute_voice_pipeline(
        services=services,
        audio=validated,
        session_id=resolved_session,
        farmer_id=farmer_id,
        stt_model=stt_model,
        stt_mode=stt_mode,
        stt_language_code=stt_language_code,
        speaker=speaker,
        tts_model=tts_model,
        response_format=response_format,
    )


@router.post("/api/tts")
async def text_to_speech(request: Request, req: TTSRequest):
    """Standalone Text-to-Speech endpoint preserved for the TTS tab."""
    services = request.app.state.services
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    started = time.perf_counter()
    try:
        result = services.tts_provider.synthesize(
            text,
            language_code=req.language_code,
            speaker=req.speaker,
            model=req.model,
            pace=req.pace,
            pitch=req.pitch,
            output_audio_codec=req.output_audio_codec,
        )
        log_usage_event(
            endpoint="/api/tts",
            session_id="standalone",
            status="success",
            tts_provider=result.provider,
            tts_char_count=result.char_count,
            tts_duration_ms=result.duration_ms,
            total_duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        return {
            "audio_base64": result.audio_base64,
            "audio_format": result.audio_format,
            "text": text,
            "speaker": result.speaker,
            "request_id": result.request_id,
        }
    except TTSProviderError as exc:
        log_usage_event(
            endpoint="/api/tts",
            session_id="standalone",
            status="failure",
            error_stage="tts",
            tts_provider=services.tts_provider.provider_name,
            total_duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/stt")
async def speech_to_text(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    mode: Optional[str] = Form(None),
    language_code: Optional[str] = Form(None),
):
    """Standalone Speech-to-Text endpoint preserved for the STT tab."""
    services = request.app.state.services
    raw_bytes = await file.read()

    try:
        validated = validate_audio_upload(
            data=raw_bytes,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=services.settings.max_audio_bytes,
        )
    except AudioValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    started = time.perf_counter()
    try:
        result = services.stt_provider.transcribe(
            validated.data,
            validated.filename,
            validated.content_type,
            language_code=language_code or "ml-IN",
            model=model,
            mode=mode,
        )
        log_usage_event(
            endpoint="/api/stt",
            session_id="standalone",
            status="success",
            stt_provider=result.provider,
            stt_duration_ms=result.duration_ms,
            total_duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        return {
            "transcript": result.transcript,
            "language_code": result.language_code or "ml-IN",
            "language_probability": result.language_probability,
            "request_id": result.request_id,
        }
    except STTProviderError as exc:
        log_usage_event(
            endpoint="/api/stt",
            session_id="standalone",
            status="failure",
            error_stage="stt",
            stt_provider=services.stt_provider.provider_name,
            total_duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        raise HTTPException(status_code=502, detail=str(exc)) from exc
