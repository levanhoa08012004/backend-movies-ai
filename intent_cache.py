"""
Phase 4 — Intent extraction cache.

File-based JSON cache để né LLM call lặp cho query trùng nhau. Mỗi entry
được khóa bằng sha256 của (query | refinement | behavior_hash | history_tail |
model | env_version) và có TTL.

Không cần Redis — query intent chỉ 50–200 KB/1k entry → JSON file đủ nhanh
ở scale này. Atomic write tránh corrupt khi nhiều worker.

Sử dụng:
    from backend.intent_cache import get as cache_get, put as cache_put
    key = make_key(query, refinement, behavior_summary, history)
    if hit := cache_get(key):
        return hit
    intent = ... # gọi LLM
    cache_put(key, intent)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PATH = _ROOT / "Data" / "intent_cache.json"
_lock = threading.Lock()

# Bump khi schema intent đổi → invalidate toàn bộ cache cũ.
# v2_qa (Round 19): Query-Attribution Gate — invalidate cached intents that may
# carry profile/history bleed in prefer_languages / themes / search_phrase.
# v2_qa_25a (Round 25-A): Vibe evidence validator — intent giờ có _vibe_*
# ephemeral fields, invalidate cache cũ để re-run extract với seed prompt.
# v2_qa_25c (Round 25-C): session_state_text included trong cache key →
# invalidate để session-aware extracts không hit stale stateless entries.
_CACHE_VERSION = "v2_qa_25c"


def _ttl_seconds() -> int:
    try:
        return max(60, int((os.getenv("INTENT_CACHE_TTL_SEC") or "86400").strip()))
    except ValueError:
        return 86400


def _enabled() -> bool:
    return (os.getenv("INTENT_CACHE_DISABLE") or "").strip().lower() not in ("1", "true", "yes")


def _max_entries() -> int:
    try:
        return max(100, int((os.getenv("INTENT_CACHE_MAX") or "5000").strip()))
    except ValueError:
        return 5000


def _path() -> Path:
    p = os.getenv("INTENT_CACHE_PATH")
    return Path(p) if p else _DEFAULT_PATH


def _load() -> Dict[str, Any]:
    p = _path()
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        log.warning("intent_cache load fail (%s) — coi như rỗng", e)
        return {}


def _save(data: Dict[str, Any]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def make_key(
    query: str,
    *,
    refinement: Optional[str] = None,
    behavior_summary: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
) -> str:
    """Build cache key stable theo input — KHÔNG bao gồm timestamp."""
    q = (query or "").strip().lower()
    rf = (refinement or "").strip().lower()
    bs = (behavior_summary or "").strip().lower()
    # Chỉ lấy 4 lượt cuối để query lặp với history tương tự hit cache, không bị
    # ép miss vì 1 message cũ.
    hist_tail = (history or [])[-4:]
    hist_norm = json.dumps(
        [{"role": (h.get("role") or "").lower(),
          "content": (h.get("content") or "").strip().lower()} for h in hist_tail],
        ensure_ascii=False, sort_keys=True,
    )
    m = (model or os.getenv("OPENAI_MODEL") or "").strip().lower()
    payload = f"{_CACHE_VERSION}|{m}|{q}|{rf}|{bs}|{hist_norm}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def get(key: str) -> Optional[Dict[str, Any]]:
    if not _enabled():
        return None
    with _lock:
        data = _load()
        entry = data.get(key)
        if not entry:
            return None
        ts = float(entry.get("ts") or 0)
        if (time.time() - ts) > _ttl_seconds():
            return None
        intent = entry.get("intent")
        if not isinstance(intent, dict):
            return None
        log.info("intent_cache HIT key=%s (age=%.0fs)", key[:8], time.time() - ts)
        return intent


def put(key: str, intent: Dict[str, Any]) -> None:
    if not _enabled() or not isinstance(intent, dict):
        return
    with _lock:
        data = _load()
        data[key] = {"intent": intent, "ts": time.time()}
        # Trim đơn giản: nếu vượt max → bỏ entry cũ nhất.
        cap = _max_entries()
        if len(data) > cap:
            items = sorted(data.items(), key=lambda kv: float(kv[1].get("ts") or 0))
            for k, _ in items[: len(data) - cap]:
                data.pop(k, None)
        try:
            _save(data)
            log.info("intent_cache PUT key=%s (size=%d)", key[:8], len(data))
        except OSError as e:
            log.warning("intent_cache save fail: %s", e)


def stats() -> Dict[str, Any]:
    with _lock:
        data = _load()
    now = time.time()
    ttl = _ttl_seconds()
    fresh = sum(1 for v in data.values() if (now - float(v.get("ts") or 0)) <= ttl)
    return {
        "entries": len(data),
        "fresh": fresh,
        "ttl_sec": ttl,
        "max_entries": _max_entries(),
        "path": str(_path()),
    }
