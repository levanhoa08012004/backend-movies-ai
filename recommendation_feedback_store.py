"""
Round 30-B — Implicit feedback collection cho recommendations.

Khác `feedback_store.py` (general user action: wishlist add / dismiss): store
này nhận event SAU mỗi lần show recommendation card → user click / skip / dwell.
Schema gắn với `query_hash` để join sau với `v2_telemetry.jsonl` (cùng hash).

Privacy: hash user_id (SHA256[:12]), session_id (SHA256[:8]), query (SHA256[:10]).
KHÔNG lưu raw user_id hoặc query text. Title vẫn lưu plain để analysis.

Format: JSONL append-only — Data/recommendation_feedback.jsonl. JSONL chọn
thay vì single JSON vì append O(1) qua file lock, không phải re-serialize cả file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PATH = _ROOT / "Data" / "recommendation_feedback.jsonl"
_lock = threading.Lock()


def _enabled() -> bool:
    return (os.getenv("V2_FEEDBACK_ENDPOINT") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _path() -> Path:
    p = os.getenv("V2_FEEDBACK_FILE")
    return Path(p) if p else _DEFAULT_PATH


def _hash(s: str, n: int = 12) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:n]


_ALLOWED_ACTIONS = frozenset({
    "click", "skip", "dwell", "impression", "like", "dislike", "share", "save"
})


def append_feedback(
    *,
    user_id: Optional[str],
    query: Optional[str],
    query_hash: Optional[str],
    title: str,
    tmdb_id: Optional[int],
    rank_position: int,
    action: str,
    dwell_ms: Optional[int] = None,
    score_at_time: Optional[float] = None,
    session_id: Optional[str] = None,
    intent_class: Optional[str] = None,
    recorded_ts: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append-only log 1 feedback event. Best-effort fail-silent.

    Returns the recorded entry (without raw user_id / query) for caller debug.
    Raises ValueError nếu action invalid hoặc title rỗng.
    """
    action_norm = (action or "").strip().lower()
    if action_norm not in _ALLOWED_ACTIONS:
        raise ValueError(f"action phải thuộc {sorted(_ALLOWED_ACTIONS)}, got {action!r}")
    title_norm = (title or "").strip()
    if not title_norm:
        raise ValueError("title không được rỗng")

    # query_hash priority: caller-supplied (giống v2_telemetry) → fallback hash query
    qh = (query_hash or "").strip() or _hash(query or "", 10)

    entry: Dict[str, Any] = {
        "ts": round(recorded_ts if recorded_ts is not None else time.time(), 3),
        "user_id_hash": _hash(user_id or "", 12),
        "session_id_hash": _hash(session_id or "", 8) if session_id else "",
        "query_hash": qh,
        "intent_class": intent_class or "",
        "title": title_norm,
        "tmdb_id": int(tmdb_id) if tmdb_id is not None else None,
        "rank_position": int(rank_position),
        "action": action_norm,
        "dwell_ms": int(dwell_ms) if dwell_ms is not None else None,
        "score_at_time": round(float(score_at_time), 4) if score_at_time is not None else None,
    }
    if extra:
        # whitelist primitive types only — guard against PII / huge blobs
        safe_extra: Dict[str, Any] = {}
        for k, v in extra.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                safe_extra[str(k)[:40]] = v
        if safe_extra:
            entry["extra"] = safe_extra

    if not _enabled():
        return entry  # honor flag but don't write

    line = json.dumps(entry, ensure_ascii=False)
    path = _path()
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:
        log.warning("recommendation_feedback append fail: %s", e)
    return entry


def stats() -> Dict[str, Any]:
    p = _path()
    if not p.is_file():
        return {"path": str(p), "lines": 0, "size_bytes": 0}
    try:
        sz = p.stat().st_size
        with open(p, "r", encoding="utf-8") as f:
            n = sum(1 for _ in f)
        return {"path": str(p), "lines": n, "size_bytes": sz}
    except Exception as e:
        return {"path": str(p), "error": str(e)}
