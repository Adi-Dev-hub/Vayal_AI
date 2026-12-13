"""Text chat route (/api/chat) and session management endpoints."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.app.conversation.manager import InvalidSessionError
from backend.app.pipeline import execute_chat_pipeline
from backend.app.prompts.farmer_prompts import (
    FARMER_SUPPORTING_PROMPTS,
    RESPONSE_FORMATS,
)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    farmer_id: Optional[str] = None
    speaker: Optional[str] = None
    tts_model: Optional[str] = None
    response_format: Optional[str] = None
    generate_audio: bool = True


@router.get("/api/prompts")
async def get_farmer_prompts(request: Request):
    """Return supporting Kerala farmer prompts and selectable response formats."""
    services = request.app.state.services
    formats = [
        {"id": fmt["id"], "label": fmt["label"]}
        for fmt in RESPONSE_FORMATS.values()
    ]
    return {
        "default_response_format": services.settings.default_response_format,
        "response_formats": formats,
        "supporting_prompts": FARMER_SUPPORTING_PROMPTS,
    }


@router.post("/api/chat")
async def chat_endpoint(request: Request, req: ChatRequest):
    """Process text message through RAG + Gemini Flash + conversation history + Sarvam TTS."""
    services = request.app.state.services
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        resolved_session = services.conversation_manager.resolve_session_id(
            req.session_id
        )
    except InvalidSessionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return execute_chat_pipeline(
        services=services,
        message=message,
        session_id=resolved_session,
        farmer_id=req.farmer_id,
        speaker=req.speaker,
        tts_model=req.tts_model,
        response_format=req.response_format,
        generate_audio=req.generate_audio,
    )


@router.delete("/api/chat/{session_id}")
async def reset_session(request: Request, session_id: str):
    """Clear stored conversation history for a specific session."""
    services = request.app.state.services
    try:
        resolved_session = services.conversation_manager.resolve_session_id(session_id)
    except InvalidSessionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cleared = services.conversation_manager.clear_session(resolved_session)
    return {"status": "ok", "session_id": resolved_session, "cleared": cleared}
