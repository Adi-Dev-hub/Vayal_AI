"""Structured usage and latency logging without credentials or raw audio."""

from datetime import datetime, timezone
import json
import logging
from typing import List, Optional


def _configure_usage_logger() -> logging.Logger:
    logger = logging.getLogger("malayalam_voice.usage")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


_USAGE_LOGGER = _configure_usage_logger()


def log_usage_event(
    *,
    endpoint: str,
    session_id: Optional[str],
    status: str,
    total_duration_ms: float,
    stt_provider: Optional[str] = None,
    stt_duration_ms: Optional[float] = None,
    llm_model: Optional[str] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    llm_duration_ms: Optional[float] = None,
    tts_provider: Optional[str] = None,
    tts_char_count: Optional[int] = None,
    tts_duration_ms: Optional[float] = None,
    knowledge_chunks_used: Optional[int] = None,
    profile_used: Optional[bool] = None,
    document_retrieval_performed: Optional[bool] = None,
    retrieved_document_count: Optional[int] = None,
    retrieved_chunk_count: Optional[int] = None,
    retrieved_document_ids: Optional[List[str]] = None,
    response_format: Optional[str] = None,
    error_stage: Optional[str] = None,
) -> None:
    """Emit a single JSON-formatted usage record for monitoring and cost analysis."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "session_id": session_id or "none",
        "status": status,
        "error_stage": error_stage,
        "stt_provider": stt_provider,
        "stt_duration_ms": stt_duration_ms,
        "llm_model": llm_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "llm_duration_ms": llm_duration_ms,
        "tts_provider": tts_provider,
        "tts_char_count": tts_char_count,
        "tts_duration_ms": tts_duration_ms,
        "knowledge_chunks_used": knowledge_chunks_used,
        "profile_used": profile_used,
        "document_retrieval_performed": document_retrieval_performed,
        "retrieved_document_count": retrieved_document_count,
        "retrieved_chunk_count": retrieved_chunk_count,
        "retrieved_document_ids": retrieved_document_ids,
        "response_format": response_format,
        "total_duration_ms": round(total_duration_ms, 2),
    }
    _USAGE_LOGGER.info(json.dumps(record, ensure_ascii=False))
