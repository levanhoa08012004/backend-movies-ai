"""
Round 25-C — Structured multi-turn session state.

Re-enable conversation context (CLAUDE.md §11 disabled `behavior_summary` để
tránh "Lost in Conversation" drift) nhưng dưới dạng STRUCTURED state thay vì
free-text. Inspired by SAPIENT planning module + LiC arxiv 2602.07338.

In-memory only — no persistence (privacy + ops simplicity). LRU eviction khi
vượt cap. Frontend trách nhiệm sinh UUID per chat session và gửi `session_id`
vào /recommendations/v2 request body.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class SessionState:
    session_id: str
    recent_intents: List[str] = field(default_factory=list)  # last 3 intent_class
    rejected_films: List[str] = field(default_factory=list)  # set-like, dedupe
    session_genre_drift: float = 0.0  # 0..1
    turn_count: int = 0
    last_query: Optional[str] = None
    last_genres: List[str] = field(default_factory=list)  # last turn's include_genres
    updated_at: float = 0.0


_TTL_SEC = 30 * 60  # 30 min
_CAP = 1000


class SessionStateStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: Dict[str, SessionState] = {}

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [
            sid for sid, st in self._states.items()
            if (now - st.updated_at) > _TTL_SEC
        ]
        for sid in expired:
            self._states.pop(sid, None)

    def _evict_overflow_locked(self) -> None:
        if len(self._states) <= _CAP:
            return
        # Drop oldest 10%
        n_drop = max(1, len(self._states) // 10)
        items = sorted(self._states.items(), key=lambda kv: kv[1].updated_at)
        for sid, _ in items[:n_drop]:
            self._states.pop(sid, None)

    def get(self, session_id: str) -> Optional[SessionState]:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            self._evict_expired_locked()
            return self._states.get(sid)

    def get_or_create(self, session_id: str) -> SessionState:
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        with self._lock:
            self._evict_expired_locked()
            st = self._states.get(sid)
            if st is None:
                st = SessionState(session_id=sid, updated_at=time.time())
                self._states[sid] = st
                self._evict_overflow_locked()
            return st

    def update(
        self,
        session_id: str,
        *,
        intent_class: Optional[str] = None,
        query: Optional[str] = None,
        rejected_titles: Optional[List[str]] = None,
        current_genres: Optional[List[str]] = None,
    ) -> SessionState:
        """Bump turn_count + roll intent_history + compute drift."""
        st = self.get_or_create(session_id)
        with self._lock:
            st.turn_count += 1
            if intent_class:
                st.recent_intents.append(str(intent_class))
                # Keep last 3
                if len(st.recent_intents) > 3:
                    st.recent_intents = st.recent_intents[-3:]
            if rejected_titles:
                seen = {t.lower() for t in st.rejected_films}
                for t in rejected_titles:
                    tl = str(t).strip()
                    if tl and tl.lower() not in seen:
                        st.rejected_films.append(tl)
                        seen.add(tl.lower())
                # Cap rejected list to avoid prompt bloat
                if len(st.rejected_films) > 30:
                    st.rejected_films = st.rejected_films[-30:]
            # Drift: Jaccard distance giữa last_genres và current_genres
            cur_g = [str(g).strip().lower() for g in (current_genres or []) if str(g).strip()]
            if st.last_genres and cur_g:
                a = set(st.last_genres); b = set(cur_g)
                inter = len(a & b); union = len(a | b)
                jaccard_sim = (inter / union) if union > 0 else 1.0
                drift = 1.0 - jaccard_sim
                # EMA smooth
                st.session_genre_drift = 0.6 * st.session_genre_drift + 0.4 * drift
            if cur_g:
                st.last_genres = cur_g
            if query:
                st.last_query = str(query)
            st.updated_at = time.time()
            return st

    def add_rejected(
        self, session_id: str, titles: List[str],
    ) -> SessionState:
        return self.update(session_id, rejected_titles=titles)

    def render_for_prompt(self, state: Optional[SessionState]) -> str:
        """Inline-render structured state thành prompt block (tách RIÊNG khỏi
        behavior_summary cũ — đó là long-term gu, đây là session ephemeral).

        Round 26-E — sanitize rejected_films / last_query qua llm_input_guard
        để chống prompt injection từ frontend.

        Returns empty string nếu state rỗng (turn=0).
        """
        if state is None or state.turn_count == 0:
            return ""
        # Lazy import — avoid module-load cycle, default ON.
        try:
            import os as _os
            if (_os.getenv("V2_LLM_INPUT_GUARD") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            ):
                from backend.llm_input_guard import sanitize_user_text as _sanitize
            else:
                _sanitize = lambda s, max_chars=300: s[:max_chars]
        except Exception:
            _sanitize = lambda s, max_chars=300: (s or "")[:max_chars]

        lines = ["[SESSION STATE — context only, current query takes priority]"]
        if state.recent_intents:
            # recent_intents là class names canonical → safe, no sanitize.
            lines.append(
                f"- Previous intents this session: "
                f"{', '.join(state.recent_intents[-3:])}"
            )
        if state.rejected_films:
            rej_safe = [
                _sanitize(t, max_chars=80) for t in state.rejected_films[-10:]
            ]
            rej_safe = [r for r in rej_safe if r]
            if rej_safe:
                lines.append(f"- User rejected: {', '.join(rej_safe)}")
                lines.append("- DO NOT re-suggest rejected items.")
        if state.session_genre_drift > 0.5:
            lines.append(
                f"- High genre drift ({state.session_genre_drift:.2f}) — user "
                f"exploring; weight profile slightly LESS."
            )
        return "\n".join(lines)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"sessions": len(self._states)}


_SINGLETON: Optional[SessionStateStore] = None
_SINGLETON_LOCK = threading.Lock()


def get_session_store() -> SessionStateStore:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = SessionStateStore()
    return _SINGLETON
