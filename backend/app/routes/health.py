"""Health and readiness check route."""

from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def health_check(request: Request):
    """Return backend readiness and provider configuration status without secrets."""
    services = request.app.state.services
    stt_ok = services.stt_provider.is_configured()
    llm_ok = services.llm_provider.is_configured()
    tts_ok = services.tts_provider.is_configured()
    kb = services.knowledge_provider
    kb_ok = bool(kb and services.settings.knowledge_enabled and kb.is_configured())
    profile_svc = services.profile_service
    profile_ok = bool(
        profile_svc
        and services.settings.farmer_profile_enabled
        and profile_svc.store.is_configured()
    )
    doc_ret = services.document_retriever
    doc_enabled = services.settings.document_knowledge_enabled
    doc_ok = bool(doc_ret and doc_enabled and doc_ret.is_configured())
    registered_docs = 0
    index_status = "disabled"
    if doc_ret and doc_enabled:
        idx_data = doc_ret.repository.load_index()
        registered_docs = len(idx_data.get("documents") or [])
        index_status = "ready" if doc_ok else "missing"

    return {
        "status": "ok" if (stt_ok and llm_ok and tts_ok) else "degraded",
        # Keep legacy key flag for backward compatibility with existing frontend checks.
        "api_key_configured": stt_ok and llm_ok,
        "services": {
            "stt": {
                "provider": services.stt_provider.provider_name,
                "configured": stt_ok,
                "model": services.settings.sarvam_stt_model,
            },
            "llm": {
                "provider": services.llm_provider.provider_name,
                "configured": llm_ok,
                "model": services.llm_provider.model_name,
            },
            "tts": {
                "provider": services.tts_provider.provider_name,
                "configured": tts_ok,
                "model": services.settings.sarvam_tts_model,
            },
            "knowledge": {
                "provider": kb.provider_name if kb else None,
                "enabled": services.settings.knowledge_enabled,
                "configured": kb_ok,
            },
            "farmer_profile": {
                "enabled": services.settings.farmer_profile_enabled,
                "storage": services.settings.profile_storage,
                "configured": profile_ok,
            },
            "document_repository": {
                "enabled": doc_enabled,
                "provider": doc_ret.provider_name if doc_ret else None,
                "configured": doc_ok,
                "index_status": index_status,
                "registered_documents": registered_docs,
            },
        },
    }
