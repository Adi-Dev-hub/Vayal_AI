"""FastAPI application initialization, CORS configuration, and route wiring."""

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from backend.app.config import PROJECT_ROOT, Settings, load_settings
from backend.app.conversation.manager import ConversationManager
from backend.app.pipeline import AppServices
from backend.app.routes import chat, documents, health, profile, voice
from backend.app.services.documents.repository import DocumentRepository
from backend.app.services.documents.retriever import LocalDocumentRetriever
from backend.app.services.knowledge.kerala_farming import (
    LocalKeralaFarmingKnowledgeProvider,
)
from backend.app.services.llm.gemini import GeminiLLMProvider
from backend.app.services.profile.service import ProfileContextService
from backend.app.services.profile.sqlite_store import SQLiteProfileStore
from backend.app.services.stt.sarvam import SarvamSTTProvider
from backend.app.services.tts.sarvam import SarvamTTSProvider

INDEX_HTML_PATH = PROJECT_ROOT / "index.html"


def _resolve_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


def _resolve_farming_kb_path(kb_dir: Path) -> Path:
    primary = kb_dir / "kerala_farming_kb.json"
    if primary.exists():
        return primary
    return PROJECT_ROOT / "backend" / "app" / "data" / "kerala_farming_kb.json"


def create_app(custom_services: Optional[AppServices] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings: Settings = (
        custom_services.settings if custom_services else load_settings()
    )

    application = FastAPI(
        title="Vayal AI (വയൽ AI)",
        version="2.1.0",
        description="Vayal AI — Your Intelligent Farming Companion. Modular Malayalam, English & Manglish Voice AI with Farmer Profiles & Local Agricultural Documents.",
    )

    allow_all = "*" in settings.frontend_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else settings.frontend_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if custom_services is not None:
        application.state.services = custom_services
    else:
        kb_dir = _resolve_path(settings.knowledge_base_dir)
        farming_kb_path = _resolve_farming_kb_path(kb_dir)

        profile_service = None
        if settings.farmer_profile_enabled:
            db_path = _resolve_path(settings.profile_db_path)
            profile_service = ProfileContextService(SQLiteProfileStore(db_path))

        document_retriever = None
        if settings.document_knowledge_enabled:
            repo = DocumentRepository(kb_dir)
            repo.sync_repository()
            document_retriever = LocalDocumentRetriever(
                repo,
                chunk_size=settings.document_chunk_size,
                chunk_overlap=settings.document_chunk_overlap,
            )

        application.state.services = AppServices(
            settings=settings,
            stt_provider=SarvamSTTProvider(settings),
            llm_provider=GeminiLLMProvider(settings),
            tts_provider=SarvamTTSProvider(settings),
            conversation_manager=ConversationManager(
                max_history_turns=settings.max_history_turns
            ),
            knowledge_provider=(
                LocalKeralaFarmingKnowledgeProvider(farming_kb_path)
                if settings.knowledge_enabled
                else None
            ),
            profile_service=profile_service,
            document_retriever=document_retriever,
        )

    application.include_router(health.router)
    application.include_router(voice.router)
    application.include_router(chat.router)
    application.include_router(profile.router)
    application.include_router(documents.router)

    @application.get("/", response_class=HTMLResponse)
    async def serve_index():
        return Path(INDEX_HTML_PATH).read_text(encoding="utf-8")

    return application


app = create_app()
