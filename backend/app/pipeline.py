"""Shared orchestration pipeline for Voice (STT -> Profile + RAG -> LLM -> TTS) and Chat."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi.responses import JSONResponse

from backend.app.config import Settings
from backend.app.conversation.manager import ConversationManager
from backend.app.prompts.farmer_prompts import (
    build_farmer_system_instruction,
    normalize_response_format,
)
from backend.app.services.documents.base import (
    DocumentChunk,
    DocumentRetriever,
    DocumentRetrieverError,
)
from backend.app.services.knowledge.base import (
    KnowledgeChunk,
    KnowledgeProvider,
    KnowledgeProviderError,
)
from backend.app.services.llm.base import ChatMessage, LLMProvider, LLMProviderError
from backend.app.services.profile.service import (
    ProfileContextResult,
    ProfileContextService,
)
from backend.app.services.stt.base import STTProvider, STTProviderError
from backend.app.services.tts.base import TTSProvider, TTSProviderError
from backend.app.utils.audio import ValidatedAudio, detect_tts_language
from backend.app.utils.usage_logger import log_usage_event


@dataclass
class AppServices:
    """Container holding active provider instances and shared managers."""

    settings: Settings
    stt_provider: STTProvider
    llm_provider: LLMProvider
    tts_provider: TTSProvider
    conversation_manager: ConversationManager
    knowledge_provider: Optional[KnowledgeProvider] = None
    profile_service: Optional[ProfileContextService] = None
    document_retriever: Optional[DocumentRetriever] = None


def _last_user_turn(history: Sequence[ChatMessage]) -> str:
    return next(
        (msg.content for msg in reversed(history) if msg.role == "user"),
        "",
    )


def _retrieve_profile_context(
    services: AppServices,
    farmer_id: Optional[str],
    user_text: str,
    history: Sequence[ChatMessage],
) -> ProfileContextResult:
    if not services.profile_service or not services.settings.farmer_profile_enabled:
        return ProfileContextResult(used=False)
    return services.profile_service.get_relevant_context(farmer_id, user_text, history)


def _retrieve_kb_context(
    services: AppServices,
    user_text: str,
    history: Sequence[ChatMessage],
) -> List[KnowledgeChunk]:
    """Fetch relevant Kerala farming KB chunks, falling back to recent turn context."""
    provider = services.knowledge_provider
    if not provider or not services.settings.knowledge_enabled or not provider.is_configured():
        return []

    top_k = max(1, services.settings.knowledge_top_k)
    try:
        chunks = provider.retrieve(user_text, top_k=top_k)
        if not chunks and history:
            last_user = _last_user_turn(history)
            if last_user:
                chunks = provider.retrieve(f"{last_user} {user_text}", top_k=top_k)
        return chunks
    except KnowledgeProviderError:
        return []


def _retrieve_document_context(
    services: AppServices,
    user_text: str,
    history: Sequence[ChatMessage],
    preferred_crops: Sequence[str] = (),
) -> Tuple[List[DocumentChunk], bool]:
    """Fetch relevant local agricultural document chunks with follow-up fallback."""
    retriever = services.document_retriever
    if (
        not retriever
        or not services.settings.document_knowledge_enabled
        or not retriever.is_configured()
    ):
        return [], False

    top_k = max(1, services.settings.document_knowledge_top_k)
    crops_list = list(preferred_crops) if preferred_crops else None
    try:
        chunks = retriever.retrieve(
            user_text, top_k=top_k, preferred_crops=crops_list
        )
        if not chunks and history:
            last_user = _last_user_turn(history)
            if last_user:
                chunks = retriever.retrieve(
                    f"{last_user} {user_text}",
                    top_k=top_k,
                    preferred_crops=crops_list,
                )
        return chunks, True
    except DocumentRetrieverError:
        return [], True


def _serialize_document_sources(chunks: Sequence[DocumentChunk]) -> List[Dict[str, Any]]:
    seen = set()
    sources: List[Dict[str, Any]] = []
    for c in chunks:
        key = (c.doc_id, c.page_or_section or "")
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "source": c.source,
                "filename": c.filename,
                "page_or_section": c.page_or_section,
                "last_verified": c.last_verified,
            }
        )
    return sources


def _run_llm_and_tts(
    *,
    services: AppServices,
    endpoint: str,
    session_id: str,
    farmer_id: Optional[str],
    user_text: str,
    detected_language: Optional[str],
    speaker: Optional[str],
    tts_model: Optional[str],
    response_format: Optional[str],
    generate_audio: bool,
    started_at: float,
    stt_provider_name: Optional[str] = None,
    stt_duration_ms: Optional[float] = None,
) -> JSONResponse:
    """Retrieve profile + document + KB context, run LLM, update history, and synthesize TTS."""
    history = services.conversation_manager.get_history(session_id)
    fmt_id = normalize_response_format(
        response_format or services.settings.default_response_format
    )

    profile_ctx = _retrieve_profile_context(services, farmer_id, user_text, history)
    kb_chunks = _retrieve_kb_context(services, user_text, history)
    doc_chunks, doc_retrieval_performed = _retrieve_document_context(
        services,
        user_text,
        history,
        preferred_crops=profile_ctx.matched_crops,
    )

    kb_sources = [chunk.title for chunk in kb_chunks]
    doc_sources = _serialize_document_sources(doc_chunks)
    doc_ids = list(dict.fromkeys(c.doc_id for c in doc_chunks))
    context_sources = kb_sources + [
        f"{d['title']} ({d['page_or_section']})" if d.get("page_or_section") else d["title"]
        for d in doc_sources
    ]

    system_instruction = build_farmer_system_instruction(
        response_format=fmt_id,
        context_chunks=kb_chunks,
        document_chunks=doc_chunks,
        profile_context=profile_ctx,
    )

    try:
        llm_result = services.llm_provider.generate(
            user_text,
            history,
            system_instruction=system_instruction,
        )
    except LLMProviderError as exc:
        total_ms = (time.perf_counter() - started_at) * 1000.0
        log_usage_event(
            endpoint=endpoint,
            session_id=session_id,
            status="failure",
            error_stage="llm",
            stt_provider=stt_provider_name,
            stt_duration_ms=stt_duration_ms,
            llm_model=services.llm_provider.model_name,
            knowledge_chunks_used=len(kb_chunks),
            profile_used=profile_ctx.used,
            document_retrieval_performed=doc_retrieval_performed,
            retrieved_document_count=len(doc_ids),
            retrieved_chunk_count=len(doc_chunks),
            retrieved_document_ids=doc_ids,
            response_format=fmt_id,
            total_duration_ms=total_ms,
        )
        return JSONResponse(
            status_code=502,
            content={
                "status": "partial_error",
                "error_stage": "llm",
                "detail": f"Assistant response generation failed: {exc}",
                "session_id": session_id,
                "farmer_id": farmer_id,
                "user_text": user_text,
                "detected_language": detected_language,
                "assistant_text": None,
                "audio_base64": None,
                "audio_format": None,
                "response_format": fmt_id,
                "profile_context_used": profile_ctx.used,
                "profile_summary": profile_ctx.summary_label,
                "kb_sources": kb_sources,
                "document_sources": doc_sources,
                "context_sources": context_sources,
            },
        )

    assistant_text = llm_result.text.strip()
    services.conversation_manager.append_turn(session_id, user_text, assistant_text)

    if not generate_audio or not assistant_text:
        total_ms = (time.perf_counter() - started_at) * 1000.0
        log_usage_event(
            endpoint=endpoint,
            session_id=session_id,
            status="success",
            stt_provider=stt_provider_name,
            stt_duration_ms=stt_duration_ms,
            llm_model=llm_result.model,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            llm_duration_ms=llm_result.duration_ms,
            knowledge_chunks_used=len(kb_chunks),
            profile_used=profile_ctx.used,
            document_retrieval_performed=doc_retrieval_performed,
            retrieved_document_count=len(doc_ids),
            retrieved_chunk_count=len(doc_chunks),
            retrieved_document_ids=doc_ids,
            response_format=fmt_id,
            total_duration_ms=total_ms,
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "error_stage": None,
                "tts_error": None,
                "session_id": session_id,
                "farmer_id": farmer_id,
                "user_text": user_text,
                "detected_language": detected_language,
                "assistant_text": assistant_text,
                "audio_base64": None,
                "audio_format": None,
                "speaker": None,
                "tts_language_code": None,
                "response_format": fmt_id,
                "profile_context_used": profile_ctx.used,
                "profile_summary": profile_ctx.summary_label,
                "kb_sources": kb_sources,
                "document_sources": doc_sources,
                "context_sources": context_sources,
            },
        )

    tts_language = detect_tts_language(
        assistant_text,
        default_language=services.settings.sarvam_tts_language_code,
    )

    try:
        tts_result = services.tts_provider.synthesize(
            assistant_text,
            language_code=tts_language,
            speaker=speaker,
            model=tts_model,
        )
    except TTSProviderError as exc:
        total_ms = (time.perf_counter() - started_at) * 1000.0
        log_usage_event(
            endpoint=endpoint,
            session_id=session_id,
            status="partial_tts_failure",
            error_stage="tts",
            stt_provider=stt_provider_name,
            stt_duration_ms=stt_duration_ms,
            llm_model=llm_result.model,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            llm_duration_ms=llm_result.duration_ms,
            tts_provider=services.tts_provider.provider_name,
            tts_char_count=len(assistant_text),
            knowledge_chunks_used=len(kb_chunks),
            profile_used=profile_ctx.used,
            document_retrieval_performed=doc_retrieval_performed,
            retrieved_document_count=len(doc_ids),
            retrieved_chunk_count=len(doc_chunks),
            retrieved_document_ids=doc_ids,
            response_format=fmt_id,
            total_duration_ms=total_ms,
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "partial_success",
                "error_stage": "tts",
                "tts_error": f"Audio generation failed: {exc}",
                "session_id": session_id,
                "farmer_id": farmer_id,
                "user_text": user_text,
                "detected_language": detected_language,
                "assistant_text": assistant_text,
                "audio_base64": None,
                "audio_format": None,
                "speaker": speaker or services.settings.sarvam_tts_speaker,
                "tts_language_code": tts_language,
                "response_format": fmt_id,
                "profile_context_used": profile_ctx.used,
                "profile_summary": profile_ctx.summary_label,
                "kb_sources": kb_sources,
                "document_sources": doc_sources,
                "context_sources": context_sources,
            },
        )

    total_ms = (time.perf_counter() - started_at) * 1000.0
    log_usage_event(
        endpoint=endpoint,
        session_id=session_id,
        status="success",
        stt_provider=stt_provider_name,
        stt_duration_ms=stt_duration_ms,
        llm_model=llm_result.model,
        prompt_tokens=llm_result.prompt_tokens,
        completion_tokens=llm_result.completion_tokens,
        total_tokens=llm_result.total_tokens,
        llm_duration_ms=llm_result.duration_ms,
        tts_provider=tts_result.provider,
        tts_char_count=tts_result.char_count,
        tts_duration_ms=tts_result.duration_ms,
        knowledge_chunks_used=len(kb_chunks),
        profile_used=profile_ctx.used,
        document_retrieval_performed=doc_retrieval_performed,
        retrieved_document_count=len(doc_ids),
        retrieved_chunk_count=len(doc_chunks),
        retrieved_document_ids=doc_ids,
        response_format=fmt_id,
        total_duration_ms=total_ms,
    )

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "error_stage": None,
            "tts_error": None,
            "session_id": session_id,
            "farmer_id": farmer_id,
            "user_text": user_text,
            "detected_language": detected_language,
            "assistant_text": assistant_text,
            "audio_base64": tts_result.audio_base64,
            "audio_format": tts_result.audio_format,
            "speaker": tts_result.speaker,
            "tts_language_code": tts_result.language_code,
            "response_format": fmt_id,
            "profile_context_used": profile_ctx.used,
            "profile_summary": profile_ctx.summary_label,
            "kb_sources": kb_sources,
            "document_sources": doc_sources,
            "context_sources": context_sources,
        },
    )


def execute_voice_pipeline(
    *,
    services: AppServices,
    audio: ValidatedAudio,
    session_id: str,
    farmer_id: Optional[str] = None,
    stt_model: Optional[str] = None,
    stt_mode: Optional[str] = None,
    stt_language_code: Optional[str] = None,
    speaker: Optional[str] = None,
    tts_model: Optional[str] = None,
    response_format: Optional[str] = None,
) -> JSONResponse:
    """Run Audio -> STT -> Profile + RAG -> LLM -> TTS pipeline."""
    started_at = time.perf_counter()

    try:
        stt_result = services.stt_provider.transcribe(
            audio.data,
            audio.filename,
            audio.content_type,
            language_code=stt_language_code,
            model=stt_model,
            mode=stt_mode,
        )
    except STTProviderError as exc:
        total_ms = (time.perf_counter() - started_at) * 1000.0
        log_usage_event(
            endpoint="/api/voice",
            session_id=session_id,
            status="failure",
            error_stage="stt",
            stt_provider=services.stt_provider.provider_name,
            total_duration_ms=total_ms,
        )
        return JSONResponse(
            status_code=502,
            content={
                "status": "error",
                "error_stage": "stt",
                "detail": f"Speech recognition failed: {exc}",
                "session_id": session_id,
                "user_text": None,
                "assistant_text": None,
                "audio_base64": None,
                "audio_format": None,
            },
        )

    if not stt_result.transcript:
        total_ms = (time.perf_counter() - started_at) * 1000.0
        log_usage_event(
            endpoint="/api/voice",
            session_id=session_id,
            status="empty_transcript",
            error_stage="stt",
            stt_provider=stt_result.provider,
            stt_duration_ms=stt_result.duration_ms,
            total_duration_ms=total_ms,
        )
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error_stage": "stt",
                "detail": "No speech could be recognized in the recording. Please try speaking again.",
                "session_id": session_id,
                "user_text": "",
                "assistant_text": None,
                "audio_base64": None,
                "audio_format": None,
            },
        )

    return _run_llm_and_tts(
        services=services,
        endpoint="/api/voice",
        session_id=session_id,
        farmer_id=farmer_id,
        user_text=stt_result.transcript,
        detected_language=stt_result.language_code,
        speaker=speaker,
        tts_model=tts_model,
        response_format=response_format,
        generate_audio=True,
        started_at=started_at,
        stt_provider_name=stt_result.provider,
        stt_duration_ms=stt_result.duration_ms,
    )


def execute_chat_pipeline(
    *,
    services: AppServices,
    message: str,
    session_id: str,
    farmer_id: Optional[str] = None,
    speaker: Optional[str] = None,
    tts_model: Optional[str] = None,
    response_format: Optional[str] = None,
    generate_audio: bool = True,
) -> JSONResponse:
    """Run Text -> Profile + RAG -> LLM -> optional TTS pipeline."""
    started_at = time.perf_counter()
    return _run_llm_and_tts(
        services=services,
        endpoint="/api/chat",
        session_id=session_id,
        farmer_id=farmer_id,
        user_text=message,
        detected_language=None,
        speaker=speaker,
        tts_model=tts_model,
        response_format=response_format,
        generate_audio=generate_audio,
        started_at=started_at,
    )
