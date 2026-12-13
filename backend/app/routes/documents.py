"""Routes for viewing the agricultural document index and admin management."""

from typing import List, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile

from backend.app.services.documents.repository import (
    ALLOWED_DOCUMENT_CATEGORIES,
    DocumentRepositoryError,
)

router = APIRouter(tags=["documents"])


def _get_repo(request: Request):
    services = request.app.state.services
    retriever = services.document_retriever
    if not retriever or not services.settings.document_knowledge_enabled:
        raise HTTPException(
            status_code=503, detail="Document knowledge repository is disabled."
        )
    return retriever.repository


def _require_admin(request: Request, x_admin_key: Optional[str]) -> None:
    expected = request.app.state.services.settings.admin_api_key
    if expected and x_admin_key != expected:
        raise HTTPException(status_code=403, detail="Invalid or missing admin key.")


def _split_csv_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


@router.get("/api/documents")
async def list_documents(request: Request):
    """Return registered agricultural documents and repository metadata."""
    repo = _get_repo(request)
    index = repo.load_index()
    docs = index.get("documents", [])
    return {
        "total_documents": len(docs),
        "categories": list(ALLOWED_DOCUMENT_CATEGORIES),
        "documents": [
            {
                "id": d.get("id"),
                "title": d.get("title"),
                "filename": d.get("filename"),
                "file": d.get("file"),
                "category": d.get("category"),
                "crops": d.get("crops", []),
                "topics": d.get("topics", []),
                "languages": d.get("languages", []),
                "region": d.get("region"),
                "source": d.get("source"),
                "last_verified": d.get("last_verified"),
                "modified_at": d.get("modified_at"),
                "section_count": d.get("section_count"),
            }
            for d in docs
        ],
    }


@router.post("/api/admin/documents/upload", status_code=201)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    category: str = Form("general_agriculture"),
    title: Optional[str] = Form(None),
    crops: Optional[str] = Form(None),
    topics: Optional[str] = Form(None),
    languages: Optional[str] = Form(None),
    region: str = Form("Kerala"),
    source: str = Form("Manual Repository"),
    last_verified: Optional[str] = Form(None),
    x_admin_key: Optional[str] = Header(None),
):
    """Admin endpoint to upload, extract, and register an agricultural document."""
    _require_admin(request, x_admin_key)
    repo = _get_repo(request)

    raw_bytes = await file.read()
    max_bytes = request.app.state.services.settings.max_document_bytes
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Document exceeds maximum allowed size of {request.app.state.services.settings.max_document_file_mb} MB.",
        )

    try:
        entry = repo.register_uploaded_document(
            data=raw_bytes,
            filename=file.filename or "document.txt",
            category=category,
            title=title,
            crops=_split_csv_list(crops),
            topics=_split_csv_list(topics),
            languages=_split_csv_list(languages),
            region=region,
            source=source,
            last_verified=last_verified,
        )
    except DocumentRepositoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "ok", "document": entry}


@router.post("/api/admin/documents/sync")
async def sync_documents(
    request: Request,
    x_admin_key: Optional[str] = Header(None),
):
    """Rescan knowledge_base/documents/ and synchronize index files."""
    _require_admin(request, x_admin_key)
    repo = _get_repo(request)
    report = repo.sync_repository()
    return {"status": "ok", **report}


@router.delete("/api/admin/documents/{doc_id}")
async def delete_document(
    request: Request,
    doc_id: str,
    delete_file: bool = False,
    x_admin_key: Optional[str] = Header(None),
):
    """Remove a document from the index (and optionally delete the stored file)."""
    _require_admin(request, x_admin_key)
    repo = _get_repo(request)
    removed = repo.remove_document(doc_id, delete_file=delete_file)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found in index.")
    return {"status": "ok", "deleted": True, "doc_id": doc_id}
