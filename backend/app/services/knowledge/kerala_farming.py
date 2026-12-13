"""Local bilingual (Malayalam + English) Kerala farming knowledge retriever."""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Set

from backend.app.services.knowledge.base import (
    KnowledgeChunk,
    KnowledgeProvider,
    KnowledgeProviderError,
)

# Matches Malayalam Unicode blocks, Latin words, and digits.
_TOKEN_RE = re.compile(r"[\u0D00-\u0D7F]+|[A-Za-z0-9]+")
_STOP_WORDS = {
    "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and",
    "or", "a", "an", "my", "me", "tell", "about", "what", "how", "why", "when",
    "with", "from", "this", "that", "can", "you", "give",
}


def _tokenize(text: str) -> List[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOP_WORDS and len(tok) >= 2
    ]


class LocalKeralaFarmingKnowledgeProvider(KnowledgeProvider):
    """Lightweight bilingual keyword/stem retriever over Kerala farming JSON data.

    Designed behind `KnowledgeProvider` so a vector-embedding or cloud search
    retriever can replace it later without changing routes or the pipeline.
    """

    def __init__(self, kb_path: Path) -> None:
        self._kb_path = kb_path
        self._entries: List[Dict[str, Any]] = []
        if kb_path.exists():
            try:
                raw = json.loads(kb_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self._entries = raw
            except Exception as exc:
                raise KnowledgeProviderError(
                    f"Failed to load Kerala farming knowledge base: {exc}"
                ) from exc

    @property
    def provider_name(self) -> str:
        return "local_kerala_farming_kb"

    def is_configured(self) -> bool:
        return len(self._entries) > 0

    def retrieve(self, query: str, *, top_k: int = 3) -> List[KnowledgeChunk]:
        clean_query = query.strip()
        if not clean_query or not self._entries or top_k <= 0:
            return []

        q_lower = clean_query.lower()
        q_tokens: Set[str] = set(_tokenize(clean_query))
        scored: List[KnowledgeChunk] = []

        for entry in self._entries:
            score = self._score_entry(entry, q_lower, q_tokens)
            if score > 0:
                scored.append(
                    KnowledgeChunk(
                        id=str(entry.get("id", "")),
                        title=str(entry.get("title", "")),
                        category=str(entry.get("category", "general")),
                        content=str(entry.get("content", "")),
                        score=round(score, 2),
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    @staticmethod
    def _score_entry(
        entry: Dict[str, Any], q_lower: str, q_tokens: Set[str]
    ) -> float:
        score = 0.0
        keywords = entry.get("keywords") or []

        for raw_kw in keywords:
            kw = str(raw_kw).strip().lower()
            if not kw:
                continue

            # Exact phrase or agglutinated Malayalam root substring match.
            if kw in q_lower:
                score += 3.0 if " " in kw or len(kw) >= 4 else 2.0
                continue

            # Token overlap or prefix match (handles Malayalam inflections like വാഴ -> വാഴയുടെ).
            for tok in q_tokens:
                if tok == kw:
                    score += 2.5
                    break
                if len(kw) >= 3 and len(tok) >= 3 and (tok.startswith(kw) or kw.startswith(tok)):
                    score += 1.5
                    break

        # Light boost for matches in title or content tokens.
        title_tokens = set(_tokenize(str(entry.get("title", ""))))
        content_tokens = set(_tokenize(str(entry.get("content", ""))))
        score += 1.0 * len(q_tokens & title_tokens)
        score += 0.3 * len(q_tokens & content_tokens)
        return score
