"""Session-based conversation memory for resolving follow-up questions.

IMPORTANT: Conversation history is used strictly to disambiguate follow-up
references (e.g., "What about senior citizens?") before fresh retrieval.
It must NEVER be treated as an authoritative source of financial policy facts.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Dict, List, Optional


class ConversationMemory:
    """Thread-safe bounded in-memory conversation store."""

    def __init__(self, max_turns: int = 6, max_sessions: int = 500) -> None:
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, List[Dict[str, str | float]]] = OrderedDict()
        self._lock = threading.Lock()

    def get_history(self, conversation_id: Optional[str]) -> List[Dict[str, str | float]]:
        """Return recent messages for conversation_id (empty list if missing)."""
        if not conversation_id:
            return []
        with self._lock:
            msgs = self._sessions.get(conversation_id, [])
            if msgs:
                self._sessions.move_to_end(conversation_id)
            return [dict(m) for m in msgs]

    def add_exchange(
        self, conversation_id: str, question: str, answer: str
    ) -> None:
        """Append a user/assistant turn and prune older turns beyond max_turns."""
        if not conversation_id:
            return
        now = time.time()
        with self._lock:
            history = self._sessions.setdefault(conversation_id, [])
            history.append({"role": "user", "content": question.strip(), "timestamp": now})
            history.append({"role": "assistant", "content": answer.strip(), "timestamp": now})

            max_messages = self.max_turns * 2
            if len(history) > max_messages:
                self._sessions[conversation_id] = history[-max_messages:]

            self._sessions.move_to_end(conversation_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, conversation_id: str) -> bool:
        """Delete a conversation session. Returns True if it existed."""
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None

    def get_last_user_question(self, conversation_id: Optional[str]) -> Optional[str]:
        """Return the most recent user question in a conversation."""
        history = self.get_history(conversation_id)
        for msg in reversed(history):
            if msg.get("role") == "user":
                return str(msg.get("content", ""))
        return None
