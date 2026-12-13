"""Keyword, metadata, and chunk-based document retrieval engine."""

import re
from typing import Any, Dict, List, Optional, Set

from backend.app.services.documents.base import DocumentChunk, DocumentRetriever
from backend.app.services.documents.repository import DocumentRepository

_TOKEN_RE = re.compile(r"[\u0D00-\u0D7F]+|[A-Za-z0-9]+")

# Cross-lingual crop synonyms so Malayalam/Manglish queries match English documents and vice versa.
_CROP_SYNONYMS: Dict[str, Set[str]] = {
    "banana": {"banana", "vazha", "nendran", "sigatoka", "panama", "വാഴ", "നേന്ത്രൻ", "മഞ്ഞപ്പ്", "ഇലപ്പുള്ളി"},
    "coconut": {"coconut", "thengu", "thenga", "bud rot", "rhinoceros", "തെങ്ങ്", "തെങ്ങി", "തേങ്ങ", "കൂമ്പുചീയൽ"},
    "paddy": {"paddy", "rice", "nelkrishi", "virippu", "mundakan", "puncha", "നെല്ല്", "നെൽ", "നെൽകൃഷി"},
    "pepper": {"pepper", "kurumulaku", "quick wilt", "phytophthora", "കുരുമുളക്", "ദ്രുതവാട്ടം"},
    "rubber": {"rubber", "tapping", "leaf fall", "റബ്ബർ", "ടാപ്പിംഗ്"},
    "cardamom": {"cardamom", "elam", "ഏലം", "ഏലക്ക"},
    "ginger": {"ginger", "inji", "ഇഞ്ചി"},
    "turmeric": {"turmeric", "manjal", "മഞ്ഞൾ"},
    "vegetables": {"vegetable", "okra", "bitter gourd", "cowpea", "പച്ചക്കറി", "വെണ്ട", "പാവൽ", "പയർ"},
}

_TOPIC_SYNONYMS: Dict[str, Set[str]] = {
    "disease": {"disease", "yellow", "yellowing", "spot", "wilt", "rot", "fungus", "രോഗം", "മഞ്ഞപ്പ്", "പുള്ളി", "വാട്ടം", "ചീയൽ"},
    "pest": {"pest", "insect", "beetle", "weevil", "fly", "aphid", "കീടം", "പുഴു", "ചെല്ല്", "വെള്ളീച്ച"},
    "fertilizer": {"fertilizer", "nutrient", "manure", "npk", "urea", "potash", "lime", "ph", "വളം", "കുമ്മായം", "പുളിപ്പ്"},
    "irrigation": {"irrigation", "water", "drainage", "drought", "നന", "വെള്ളം", "നീർവാർച്ച"},
    "organic": {"organic", "compost", "neem", "trichoderma", "pseudomonas", "ജൈവ", "ചാണകം"},
    "scheme": {"scheme", "subsidy", "insurance", "krishi bhavan", "pm-kisan", "സബ്സിഡി", "ഇൻഷുറൻസ്", "കൃഷിഭവൻ"},
}

_STOP_WORDS = {
    "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or",
    "a", "an", "my", "what", "how", "why", "when", "should", "can", "do", "does", "with",
    "എന്ത്", "എന്താണ്", "എങ്ങനെ", "എപ്പോൾ", "ഉണ്ട്", "ആണ്", "ഒരു", "ചെയ്യണം", "ചെയ്യേണ്ടത്",
}


def _tokenize(text: str) -> List[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOP_WORDS and len(tok) >= 2
    ]


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> List[str]:
    """Split text into overlapping chunks without breaking short paragraphs awkwardly."""
    clean = text.strip()
    if not clean:
        return []
    size = max(200, chunk_size)
    overlap = max(0, min(chunk_overlap, size // 2))
    if len(clean) <= size:
        return [clean]

    chunks: List[str] = []
    start = 0
    length = len(clean)
    while start < length:
        end = min(length, start + size)
        if end < length:
            # Try snapping to nearest whitespace/newline near the end of window.
            split_at = clean.rfind("\n", start + size // 2, end)
            if split_at == -1:
                split_at = clean.rfind(" ", start + size // 2, end)
            if split_at > start:
                end = split_at
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


class LocalDocumentRetriever(DocumentRetriever):
    """Metadata-filtered + bilingual keyword chunk retriever over knowledge_index.json.

    Structured behind `DocumentRetriever` so vector embeddings can replace
    scoring cleanly in the future without altering routes or pipeline callers.
    """

    def __init__(
        self,
        repository: DocumentRepository,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        self._repository = repository
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def provider_name(self) -> str:
        return "local_document_retriever"

    @property
    def repository(self) -> DocumentRepository:
        return self._repository

    def is_configured(self) -> bool:
        return self._repository.is_configured()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        preferred_crops: Optional[List[str]] = None,
    ) -> List[DocumentChunk]:
        clean_query = query.strip()
        if not clean_query or top_k <= 0:
            return []

        index = self._repository.load_index()
        docs = index.get("documents") or []
        if not docs:
            return []

        q_lower = clean_query.lower()
        q_tokens = set(_tokenize(clean_query))
        inferred_crops = self._detect_crops(q_lower, q_tokens)
        expanded_terms = self._expand_terms(q_lower, q_tokens, inferred_crops)
        preferred_lower = {c.strip().lower() for c in (preferred_crops or []) if c.strip()}

        # Step 1: Score documents via metadata (category, crops, topics, region, title).
        candidate_docs: List[tuple[float, Dict[str, Any]]] = []
        for doc in docs:
            meta_score = self._score_document_metadata(
                doc,
                q_lower=q_lower,
                q_tokens=q_tokens,
                expanded_terms=expanded_terms,
                inferred_crops=inferred_crops,
                preferred_crops=preferred_lower,
            )
            if meta_score >= 0:
                candidate_docs.append((meta_score, doc))

        candidate_docs.sort(key=lambda item: item[0], reverse=True)
        # Inspect top candidate documents rather than scanning an entire huge corpus.
        shortlisted = candidate_docs[: max(5, top_k * 3)]

        # Step 2: Chunk shortlisted documents and rank chunks.
        ranked_chunks: List[DocumentChunk] = []
        for meta_score, doc in shortlisted:
            sections = self._repository.load_cached_sections(doc["id"])
            for section in sections:
                sec_label = section.get("label") or "Section"
                sec_text = section.get("text") or ""
                for piece in chunk_text(
                    sec_text,
                    chunk_size=self._chunk_size,
                    chunk_overlap=self._chunk_overlap,
                ):
                    text_score = self._score_chunk_text(
                        piece, q_lower=q_lower, q_tokens=q_tokens, expanded_terms=expanded_terms
                    )
                    total_score = meta_score + text_score
                    if text_score <= 0 and meta_score < 3.0:
                        continue
                    if total_score <= 0:
                        continue
                    ranked_chunks.append(
                        DocumentChunk(
                            doc_id=str(doc.get("id", "")),
                            title=str(doc.get("title", "")),
                            source=str(doc.get("source", "Manual Repository")),
                            filename=str(doc.get("filename", "")),
                            file=str(doc.get("file", "")),
                            category=str(doc.get("category", "general_agriculture")),
                            page_or_section=sec_label,
                            last_verified=doc.get("last_verified"),
                            content=piece,
                            score=round(total_score, 2),
                        )
                    )

        ranked_chunks.sort(key=lambda c: c.score, reverse=True)
        return ranked_chunks[:top_k]

    @staticmethod
    def _detect_crops(q_lower: str, q_tokens: Set[str]) -> Set[str]:
        matched: Set[str] = set()
        for canonical, aliases in _CROP_SYNONYMS.items():
            if any((a in q_lower) or (a in q_tokens) for a in aliases):
                matched.add(canonical)
        return matched

    @staticmethod
    def _expand_terms(
        q_lower: str, q_tokens: Set[str], inferred_crops: Set[str]
    ) -> Set[str]:
        expanded = set(q_tokens)
        for crop in inferred_crops:
            expanded.update(_CROP_SYNONYMS.get(crop, set()))
        for aliases in _TOPIC_SYNONYMS.values():
            if any((a in q_lower) or (a in q_tokens) for a in aliases):
                expanded.update(aliases)
        return expanded

    @staticmethod
    def _score_document_metadata(
        doc: Dict[str, Any],
        *,
        q_lower: str,
        q_tokens: Set[str],
        expanded_terms: Set[str],
        inferred_crops: Set[str],
        preferred_crops: Set[str],
    ) -> float:
        score = 0.0
        doc_crops = {str(c).lower() for c in (doc.get("crops") or [])}
        doc_topics = {str(t).lower() for t in (doc.get("topics") or [])}
        doc_title = str(doc.get("title", "")).lower()
        doc_category = str(doc.get("category", "")).lower()
        doc_region = str(doc.get("region", "")).lower()

        # Strong boost when document crops match inferred query crops.
        if inferred_crops:
            if doc_crops & inferred_crops:
                score += 6.0
            elif doc_crops:
                # Penalize docs specifically tagged for unrelated crops (e.g. paddy when asking banana).
                score -= 2.5

        # Moderate boost when document matches farmer's profile crops.
        if preferred_crops and (doc_crops & preferred_crops):
            score += 2.0

        # Topic and title overlap.
        for topic in doc_topics:
            if topic in q_lower or any(tok in topic for tok in expanded_terms):
                score += 2.5

        title_tokens = set(_tokenize(doc_title))
        score += 1.5 * len(expanded_terms & title_tokens)

        if any(tok in doc_category for tok in expanded_terms):
            score += 1.5

        if "kerala" in doc_region:
            score += 0.5

        # Keep documents with non-negative relevance or keyword hits in title.
        if score <= 0 and not (q_tokens & title_tokens):
            return 0.0
        return score

    @staticmethod
    def _score_chunk_text(
        chunk: str,
        *,
        q_lower: str,
        q_tokens: Set[str],
        expanded_terms: Set[str],
    ) -> float:
        chunk_lower = chunk.lower()
        chunk_tokens = set(_tokenize(chunk))
        score = 0.0

        # Direct query token matches carry higher weight than synonym expansions.
        direct_hits = q_tokens & chunk_tokens
        score += 2.5 * len(direct_hits)

        synonym_hits = (expanded_terms - q_tokens) & chunk_tokens
        score += 1.0 * len(synonym_hits)

        # Substring fallback for Malayalam agglutinative roots & multi-word phrases.
        for term in expanded_terms:
            if len(term) >= 4 and term in chunk_lower and term not in chunk_tokens:
                score += 1.2

        if len(q_lower) >= 6 and q_lower in chunk_lower:
            score += 4.0

        return score
