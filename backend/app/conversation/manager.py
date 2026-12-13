"""Session-isolated conversation history management.

Note on Cloud Deployment:
    The default `InMemorySessionStore` keeps histories in process memory.
    This is ideal for a single-user prototype or single-worker container, but
    history does not survive container restarts and is not shared across multiple
    horizontally scaled instances. To scale across multiple cloud instances,
    implement `SessionStore` backed by Redis, Firestore, or PostgreSQL and pass
    it to `ConversationManager`.
"""

from abc import ABC, abstractmethod
import re
import threading
from typing import Dict, List, Optional
import uuid

from backend.app.services.llm.base import ChatMessage

_SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class InvalidSessionError(ValueError):
    """Raised when a supplied session ID violates format or safety constraints."""


class SessionStore(ABC):
    """Persistence interface for conversation session histories."""

    @abstractmethod
    def get_messages(self, session_id: str) -> List[ChatMessage]:
        """Return a copy of messages stored for the given session."""

    @abstractmethod
    def set_messages(self, session_id: str, messages: List[ChatMessage]) -> None:
        """Persist the full message list for a session."""

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        """Delete a session's stored messages."""


class InMemorySessionStore(SessionStore):
    """Thread-safe in-memory session storage for single-instance deployments."""

    def __init__(self) -> None:
        self._sessions: Dict[str, List[ChatMessage]] = {}
        self._lock = threading.Lock()

    def get_messages(self, session_id: str) -> List[ChatMessage]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def set_messages(self, session_id: str, messages: List[ChatMessage]) -> None:
        with self._lock:
            self._sessions[session_id] = list(messages)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


class ConversationManager:
    """Manages isolated conversation histories and turn limits per session."""

    def __init__(
        self,
        max_history_turns: int = 10,
        store: Optional[SessionStore] = None,
    ) -> None:
        self._max_messages = max(0, max_history_turns) * 2
        self._store = store or InMemorySessionStore()
        self._lock = threading.Lock()

    def resolve_session_id(self, session_id: Optional[str]) -> str:
        """Validate a provided session_id or create a new UUID when omitted."""
        if session_id is None or not session_id.strip():
            return uuid.uuid4().hex

        cleaned = session_id.strip()
        if not _SESSION_ID_PATTERN.match(cleaned):
            raise InvalidSessionError(
                "Invalid session_id. Use 1-64 alphanumeric, hyphen, or underscore characters."
            )
        return cleaned

    def get_history(self, session_id: str) -> List[ChatMessage]:
        """Return bounded conversation history for a validated session_id."""
        messages = self._store.get_messages(session_id)
        if self._max_messages == 0:
            return []
        return messages[-self._max_messages :]

    def append_turn(
        self, session_id: str, user_message: str, assistant_message: str
    ) -> List[ChatMessage]:
        """Append a user + assistant exchange and enforce the history window."""
        with self._lock:
            messages = self._store.get_messages(session_id)
            messages.append(ChatMessage(role="user", content=user_message))
            messages.append(ChatMessage(role="assistant", content=assistant_message))
            if self._max_messages > 0:
                messages = messages[-self._max_messages :]
            else:
                messages = []
            self._store.set_messages(session_id, messages)
            return messages

    def clear_session(self, session_id: str) -> bool:
        """Reset conversation history for a session."""
        return self._store.delete_session(session_id)
