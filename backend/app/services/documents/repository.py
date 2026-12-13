"""Local agricultural document repository, duplicate detector, and index manager."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid

from backend.app.services.documents.extractor import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    DocumentExtractionError,
    ExtractedDocument,
    compute_sha256,
    extract_document_text,
)

ALLOWED_DOCUMENT_CATEGORIES = (
    "crops",
    "soil",
    "fertilizers",
    "irrigation",
    "pest_management",
    "disease_management",
    "government_schemes",
    "crop_calendars",
    "organic_farming",
    "general_agriculture",
)

_CROP_HINT_KEYWORDS = {
    "banana": ["banana", "vazha", "nendran", "sigatoka", "panama", "വാഴ", "നേന്ത്രൻ"],
    "coconut": ["coconut", "thengu", "bud rot", "rhinoceros", "mite", "തെങ്ങ്", "തേങ്ങ"],
    "paddy": ["paddy", "rice", "virippu", "mundakan", "puncha", "നെല്ല്", "നെൽകൃഷി"],
    "pepper": ["pepper", "kurumulaku", "quick wilt", "phytophthora", "കുരുമുളക്"],
    "rubber": ["rubber", "tapping", "leaf fall", "റബ്ബർ"],
    "cardamom": ["cardamom", "ഏലം"],
    "ginger": ["ginger", "ഇഞ്ചി"],
    "turmeric": ["turmeric", "മഞ്ഞൾ"],
    "vegetables": ["vegetable", "okra", "bitter gourd", "cowpea", "പച്ചക്കറി", "വെണ്ട", "പാവൽ"],
}

_TOPIC_HINT_KEYWORDS = [
    "leaf yellowing",
    "leaf spot",
    "panama wilt",
    "quick wilt",
    "bud rot",
    "rhizome rot",
    "soil ph",
    "liming",
    "fertilizer",
    "organic",
    "irrigation",
    "drip",
    "pest",
    "disease",
    "subsidy",
    "insurance",
    "monsoon",
    "crop calendar",
]


class DocumentRepositoryError(Exception):
    """Raised when document registration or index management fails."""


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "document.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u0D00-\u0D7F]+", "_", base).strip("._")
    return cleaned or "document.txt"


def _infer_languages(text: str) -> List[str]:
    langs: List[str] = []
    if re.search(r"[\u0D00-\u0D7F]", text):
        langs.append("Malayalam")
    if re.search(r"[A-Za-z]", text):
        langs.append("English")
    return langs or ["English"]


def _infer_crops_and_topics(title: str, text: str) -> Tuple[List[str], List[str]]:
    sample = f"{title} {text[:4000]}".lower()
    crops = [
        crop
        for crop, terms in _CROP_HINT_KEYWORDS.items()
        if any(term in sample for term in terms)
    ]
    topics = [topic for topic in _TOPIC_HINT_KEYWORDS if topic in sample]
    return crops, topics


class DocumentRepository:
    """Manages knowledge_base/documents/, extracted cache, and index files."""

    def __init__(self, knowledge_base_dir: Path) -> None:
        self._kb_dir = Path(knowledge_base_dir)
        self._docs_dir = self._kb_dir / "documents"
        self._cache_dir = self._kb_dir / ".cache"
        self._index_json_path = self._kb_dir / "knowledge_index.json"
        self._index_txt_path = self._kb_dir / "knowledge_index.txt"
        self._lock = threading.Lock()

        self._ensure_layout()

    @property
    def kb_dir(self) -> Path:
        return self._kb_dir

    @property
    def documents_dir(self) -> Path:
        return self._docs_dir

    @property
    def index_json_path(self) -> Path:
        return self._index_json_path

    @property
    def index_txt_path(self) -> Path:
        return self._index_txt_path

    def _ensure_layout(self) -> None:
        self._kb_dir.mkdir(parents=True, exist_ok=True)
        self._docs_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        for category in ALLOWED_DOCUMENT_CATEGORIES:
            (self._docs_dir / category).mkdir(parents=True, exist_ok=True)
        if not self._index_json_path.exists():
            self._write_indices({"documents": []})

    def is_configured(self) -> bool:
        return self._index_json_path.exists() and self._docs_dir.exists()

    def load_index(self) -> Dict[str, Any]:
        with self._lock:
            return self._read_index_unlocked()

    def _read_index_unlocked(self) -> Dict[str, Any]:
        if not self._index_json_path.exists():
            return {"documents": []}
        try:
            data = json.loads(self._index_json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("documents"), list):
                return data
        except Exception:
            pass
        return {"documents": []}

    def _write_indices(self, index_data: Dict[str, Any]) -> None:
        self._index_json_path.write_text(
            json.dumps(index_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self._index_txt_path.write_text(
            self._render_text_catalogue(index_data.get("documents", [])),
            encoding="utf-8",
        )

    @staticmethod
    def _render_text_catalogue(docs: List[Dict[str, Any]]) -> str:
        header = [
            "KERALA FARMERS ASSISTANT - LOCAL AGRICULTURAL KNOWLEDGE INDEX",
            f"Updated: {_utc_now()}",
            f"Total Registered Documents: {len(docs)}",
            "=" * 72,
            "",
        ]
        if not docs:
            header.append(
                "No uploaded agricultural documents registered yet. "
                "Add PDF, TXT, DOCX, CSV, or XLSX files under knowledge_base/documents/<category>/ "
                "and run /api/admin/documents/sync."
            )
            return "\n".join(header) + "\n"

        blocks: List[str] = []
        for idx, doc in enumerate(docs, start=1):
            crops = ", ".join(doc.get("crops") or []) or "General"
            topics = ", ".join(doc.get("topics") or []) or "General agriculture"
            langs = ", ".join(doc.get("languages") or []) or "English"
            blocks.append(
                "\n".join(
                    [
                        f"[{idx}] {doc.get('title', 'Untitled')}",
                        f"    ID            : {doc.get('id', '')}",
                        f"    Filename      : {doc.get('filename', '')}",
                        f"    Location      : {doc.get('file', '')}",
                        f"    Category      : {doc.get('category', 'general_agriculture')}",
                        f"    Crops Covered : {crops}",
                        f"    Topics        : {topics}",
                        f"    Languages     : {langs}",
                        f"    Region        : {doc.get('region', 'Kerala')}",
                        f"    Source Org    : {doc.get('source', 'Manual Repository')}",
                        f"    Last Verified : {doc.get('last_verified', '')}",
                        f"    Modified At   : {doc.get('modified_at', '')}",
                        "",
                    ]
                )
            )
        return "\n".join(header + blocks)

    def _cache_path(self, doc_id: str) -> Path:
        return self._cache_dir / f"{doc_id}.json"

    def _save_extracted_cache(self, doc_id: str, extracted: ExtractedDocument) -> None:
        payload = {
            "doc_id": doc_id,
            "file_hash": extracted.file_hash,
            "extraction_method": extracted.extraction_method,
            "warnings": extracted.warnings,
            "sections": [
                {"label": s.label, "text": s.text} for s in extracted.sections
            ],
        }
        self._cache_path(doc_id).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def load_cached_sections(self, doc_id: str) -> List[Dict[str, str]]:
        cache_file = self._cache_path(doc_id)
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                sections = data.get("sections") or []
                if isinstance(sections, list):
                    return sections
            except Exception:
                pass

        # Fallback: locate file in index and extract on demand.
        index = self.load_index()
        entry = next((d for d in index["documents"] if d.get("id") == doc_id), None)
        if not entry:
            return []
        rel_path = entry.get("file", "")
        full_path = (self._kb_dir / rel_path).resolve()
        if not str(full_path).startswith(str(self._kb_dir.resolve())) or not full_path.exists():
            return []
        try:
            extracted = extract_document_text(full_path)
            self._save_extracted_cache(doc_id, extracted)
            return [{"label": s.label, "text": s.text} for s in extracted.sections]
        except DocumentExtractionError:
            return []

    def register_uploaded_document(
        self,
        *,
        data: bytes,
        filename: str,
        category: str = "general_agriculture",
        title: Optional[str] = None,
        crops: Optional[List[str]] = None,
        topics: Optional[List[str]] = None,
        languages: Optional[List[str]] = None,
        region: str = "Kerala",
        source: str = "Manual Repository",
        last_verified: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not data:
            raise DocumentRepositoryError("Uploaded document is empty.")

        clean_category = (category or "general_agriculture").strip().lower()
        if clean_category not in ALLOWED_DOCUMENT_CATEGORIES:
            raise DocumentRepositoryError(
                f"Invalid category '{clean_category}'. Allowed: {', '.join(ALLOWED_DOCUMENT_CATEGORIES)}"
            )

        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
            raise DocumentRepositoryError(
                f"Unsupported format '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))}"
            )

        target_dir = (self._docs_dir / clean_category).resolve()
        if not str(target_dir).startswith(str(self._docs_dir.resolve())):
            raise DocumentRepositoryError("Invalid target directory.")

        target_path = target_dir / safe_name
        if target_path.exists():
            stem = Path(safe_name).stem
            target_path = target_dir / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"

        target_path.write_bytes(data)

        try:
            extracted = extract_document_text(target_path)
        except DocumentExtractionError as exc:
            target_path.unlink(missing_ok=True)
            raise DocumentRepositoryError(str(exc)) from exc

        with self._lock:
            index_data = self._read_index_unlocked()
            docs: List[Dict[str, Any]] = index_data["documents"]

            # Duplicate content check by SHA-256 hash.
            duplicate = next(
                (d for d in docs if d.get("file_hash") == extracted.file_hash),
                None,
            )
            if duplicate:
                target_path.unlink(missing_ok=True)
                raise DocumentRepositoryError(
                    f"Duplicate document content already registered as '{duplicate.get('title')}' ({duplicate.get('file')})."
                )

            rel_file = target_path.relative_to(self._kb_dir).as_posix()
            entry = self._build_entry(
                doc_id=f"{clean_category[:8]}_{uuid.uuid4().hex[:8]}",
                file_path=target_path,
                rel_file=rel_file,
                category=clean_category,
                extracted=extracted,
                title=title,
                crops=crops,
                topics=topics,
                languages=languages,
                region=region,
                source=source,
                last_verified=last_verified,
            )
            docs.append(entry)
            self._save_extracted_cache(entry["id"], extracted)
            self._write_indices({"documents": docs})
            return entry

    def sync_repository(self) -> Dict[str, Any]:
        """Scan knowledge_base/documents/ to add, update, deduplicate, and prune index."""
        with self._lock:
            index_data = self._read_index_unlocked()
            existing_by_file: Dict[str, Dict[str, Any]] = {
                d["file"]: d for d in index_data["documents"] if d.get("file")
            }

            discovered_files = sorted(
                p
                for p in self._docs_dir.rglob("*")
                if p.is_file()
                and p.name != ".gitkeep"
                and p.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
            )

            seen_files: set[str] = set()
            seen_hashes: Dict[str, str] = {}
            updated_docs: List[Dict[str, Any]] = []
            added: List[str] = []
            updated: List[str] = []
            duplicates: List[Dict[str, str]] = []
            failed: List[Dict[str, str]] = []

            for file_path in discovered_files:
                rel_file = file_path.relative_to(self._kb_dir).as_posix()
                seen_files.add(rel_file)
                category = self._infer_category(file_path)
                mtime_iso = datetime.fromtimestamp(
                    file_path.stat().st_mtime, tz=timezone.utc
                ).isoformat()

                try:
                    file_hash = compute_sha256(file_path)
                except Exception as exc:
                    failed.append({"file": rel_file, "error": str(exc)})
                    continue

                if file_hash in seen_hashes:
                    duplicates.append(
                        {"file": rel_file, "duplicate_of": seen_hashes[file_hash]}
                    )
                    continue

                existing = existing_by_file.get(rel_file)
                if (
                    existing
                    and existing.get("file_hash") == file_hash
                    and self._cache_path(existing["id"]).exists()
                ):
                    seen_hashes[file_hash] = rel_file
                    updated_docs.append(existing)
                    continue

                try:
                    extracted = extract_document_text(file_path)
                except DocumentExtractionError as exc:
                    failed.append({"file": rel_file, "error": str(exc)})
                    continue

                seen_hashes[file_hash] = rel_file
                doc_id = (
                    existing["id"]
                    if existing and existing.get("id")
                    else f"{category[:8]}_{uuid.uuid4().hex[:8]}"
                )
                entry = self._build_entry(
                    doc_id=doc_id,
                    file_path=file_path,
                    rel_file=rel_file,
                    category=category,
                    extracted=extracted,
                    title=existing.get("title") if existing else None,
                    crops=existing.get("crops") if existing else None,
                    topics=existing.get("topics") if existing else None,
                    languages=existing.get("languages") if existing else None,
                    region=existing.get("region", "Kerala") if existing else "Kerala",
                    source=existing.get("source", "Manual Repository")
                    if existing
                    else "Manual Repository",
                    last_verified=existing.get("last_verified") if existing else None,
                    modified_at=mtime_iso,
                )
                self._save_extracted_cache(doc_id, extracted)
                updated_docs.append(entry)
                if existing:
                    updated.append(rel_file)
                else:
                    added.append(rel_file)

            removed = [
                rel
                for rel in existing_by_file.keys()
                if rel not in seen_files
                or not any(d.get("file") == rel for d in updated_docs)
            ]
            # Remove orphaned caches for pruned documents.
            active_ids = {d["id"] for d in updated_docs}
            for old_entry in existing_by_file.values():
                if old_entry.get("id") and old_entry["id"] not in active_ids:
                    self._cache_path(old_entry["id"]).unlink(missing_ok=True)

            self._write_indices({"documents": updated_docs})
            return {
                "total_indexed": len(updated_docs),
                "added": added,
                "updated": updated,
                "removed": removed,
                "duplicates": duplicates,
                "failed": failed,
            }

    def remove_document(self, doc_id: str, *, delete_file: bool = False) -> bool:
        with self._lock:
            index_data = self._read_index_unlocked()
            docs: List[Dict[str, Any]] = index_data["documents"]
            target = next((d for d in docs if d.get("id") == doc_id), None)
            if not target:
                return False

            remaining = [d for d in docs if d.get("id") != doc_id]
            self._cache_path(doc_id).unlink(missing_ok=True)
            if delete_file and target.get("file"):
                candidate = (self._kb_dir / target["file"]).resolve()
                if str(candidate).startswith(str(self._docs_dir.resolve())):
                    candidate.unlink(missing_ok=True)

            self._write_indices({"documents": remaining})
            return True

    def _infer_category(self, file_path: Path) -> str:
        rel_parts = file_path.relative_to(self._docs_dir).parts
        if rel_parts and rel_parts[0] in ALLOWED_DOCUMENT_CATEGORIES:
            return rel_parts[0]
        return "general_agriculture"

    @staticmethod
    def _build_entry(
        *,
        doc_id: str,
        file_path: Path,
        rel_file: str,
        category: str,
        extracted: ExtractedDocument,
        title: Optional[str] = None,
        crops: Optional[List[str]] = None,
        topics: Optional[List[str]] = None,
        languages: Optional[List[str]] = None,
        region: str = "Kerala",
        source: str = "Manual Repository",
        last_verified: Optional[str] = None,
        modified_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        derived_title = (
            title.strip()
            if title and title.strip()
            else file_path.stem.replace("_", " ").replace("-", " ").title()
        )
        inferred_crops, inferred_topics = _infer_crops_and_topics(
            derived_title, extracted.full_text
        )
        clean_crops = [c.strip().lower() for c in (crops or []) if c.strip()] or inferred_crops
        clean_topics = [t.strip().lower() for t in (topics or []) if t.strip()] or inferred_topics
        clean_langs = [l.strip() for l in (languages or []) if l.strip()] or _infer_languages(
            extracted.full_text
        )

        stat = file_path.stat()
        mod_iso = modified_at or datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat()

        return {
            "id": doc_id,
            "file": rel_file,
            "filename": file_path.name,
            "title": derived_title,
            "category": category,
            "crops": clean_crops,
            "topics": clean_topics,
            "languages": clean_langs,
            "region": region.strip() or "Kerala",
            "source": source.strip() or "Manual Repository",
            "last_verified": (last_verified or "").strip() or _utc_today(),
            "modified_at": mod_iso,
            "size_bytes": stat.st_size,
            "section_count": len(extracted.sections),
            "extraction_method": extracted.extraction_method,
            "file_hash": extracted.file_hash,
            "warnings": extracted.warnings,
        }
