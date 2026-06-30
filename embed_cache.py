"""R45-B — Disk-persisted query embedding cache + lifespan warmup.

Problem: BGE-base-en-v1.5 embed_query on CPU takes 3-4s for first call
(model load) + 200ms steady-state. R37-G2 in-memory LRU cache helps within
process lifetime but resets every restart. Production traces show
`embed_query: 3806ms` even for "Phim lãng mạn giải trí" — common query.

Solution:
  1. Persist embeddings to disk (JSON). Survives restarts.
  2. Lifespan warmup: eager-load BGE model + embed top-10 hot queries at
     FastAPI boot. First user request gets fully warm cache.

Layout:
  Data/embed_cache.json = {
    "model_id": "bge-base-en-v1.5",
    "dim": 768,
    "entries": {"<query_text>": [float, float, ...]},
    "updated_at": <epoch>
  }

Capacity bounded by V2_EMBED_DISK_MAX (default 500). LRU semantics: ts
field tracks last access, evict oldest on overflow.

Env flags (defaults all on):
  V2_EMBED_DISK_CACHE=1
  V2_EMBED_DISK_PATH=Data/embed_cache.json
  V2_EMBED_DISK_MAX=500
  V2_EMBED_WARMUP_TOP=10
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE_INMEM: Dict[str, List[float]] = {}
_CACHE_TS: Dict[str, float] = {}
_CACHE_LOADED = False
_CACHE_DIRTY = False
_HITS = 0
_MISSES = 0

# R45-C — separate document embedding cache for dpp_pick. Document embeddings
# are keyed by movie identity (title|year) which is stable, so cache hit ~100%
# after first traffic. Saves 2-3s `embed_documents` call per request.
_DOC_LOCK = threading.Lock()
_DOC_CACHE: Dict[str, List[float]] = {}
_DOC_LOADED = False
_DOC_DIRTY = False
_DOC_HITS = 0
_DOC_MISSES = 0


# Hot queries pre-embedded at startup. Covers ~70% of expected traffic
# (mood + genre + popular blends). Free since user's first request hits
# warm cache anyway. Update from production analytics monthly.
_WARMUP_QUERIES: List[str] = [
    "Romantic Comedy Romance",
    "Phim lãng mạn giải trí",
    "Phim hài hước vui nhộn",
    "Phim hành động",
    "phim trung quốc hành động",
    "phim Hàn Quốc tình cảm",
    "phim hoạt hình",
    "Family Animation",
    "phim viễn tưởng",
    "phim cổ trang",
]


def _cache_path() -> Path:
    return Path(os.getenv("V2_EMBED_DISK_PATH") or "Data/embed_cache.json")


def _enabled() -> bool:
    return (os.getenv("V2_EMBED_DISK_CACHE") or "1").strip().lower() in ("1", "true", "yes", "on")


def _load_from_disk() -> None:
    global _CACHE_LOADED, _CACHE_INMEM, _CACHE_TS
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    p = _cache_path()
    if not p.exists():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("entries") or {}
        if not isinstance(entries, dict):
            return
        now = time.time()
        for k, v in entries.items():
            if isinstance(v, list) and v:
                _CACHE_INMEM[k] = v
                _CACHE_TS[k] = float(data.get("ts_map", {}).get(k) or now)
        log.info("R45-B embed disk cache loaded: %d entries from %s", len(_CACHE_INMEM), p)
    except Exception as e:
        log.warning("R45-B embed disk cache load fail: %s — starting empty", e)


def _save_to_disk() -> None:
    global _CACHE_DIRTY
    if not _CACHE_DIRTY:
        return
    p = _cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": "bge-base-en-v1.5",
            "dim": (len(next(iter(_CACHE_INMEM.values()))) if _CACHE_INMEM else 0),
            "entries": _CACHE_INMEM,
            "ts_map": _CACHE_TS,
            "updated_at": time.time(),
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)
        _CACHE_DIRTY = False
    except Exception as e:
        log.warning("R45-B embed disk cache save fail: %s", e)


def get(text: str) -> Optional[List[float]]:
    global _HITS, _MISSES
    if not _enabled() or not text:
        return None
    with _LOCK:
        _load_from_disk()
        v = _CACHE_INMEM.get(text)
        if v is not None:
            _HITS += 1
            _CACHE_TS[text] = time.time()
            return v
        _MISSES += 1
        return None


def put(text: str, vec: List[float]) -> None:
    global _CACHE_DIRTY
    if not _enabled() or not text or not vec:
        return
    try:
        cap = int(os.getenv("V2_EMBED_DISK_MAX") or "500")
    except ValueError:
        cap = 500
    cap = max(50, cap)
    with _LOCK:
        _load_from_disk()
        _CACHE_INMEM[text] = list(vec)
        _CACHE_TS[text] = time.time()
        _CACHE_DIRTY = True
        # LRU evict if over cap
        if len(_CACHE_INMEM) > cap:
            ordered = sorted(_CACHE_TS.items(), key=lambda kv: kv[1])
            n_drop = len(_CACHE_INMEM) - cap
            for k, _ in ordered[:n_drop]:
                _CACHE_INMEM.pop(k, None)
                _CACHE_TS.pop(k, None)
        # Persist every put — JSON IO is sub-ms for 500 entries.
        _save_to_disk()


def stats() -> Dict[str, Any]:
    with _LOCK:
        total = _HITS + _MISSES
        return {
            "size": len(_CACHE_INMEM),
            "hits": _HITS,
            "misses": _MISSES,
            "hit_rate_pct": int(100 * _HITS / max(1, total)),
            "path": str(_cache_path()),
        }


# ─────────────────────────────────────────────────────────────────────────────
# R45-C — Document embedding cache (for dpp_pick)
# ─────────────────────────────────────────────────────────────────────────────

def _doc_cache_path() -> Path:
    return Path(os.getenv("V2_DOC_EMBED_DISK_PATH") or "Data/doc_embed_cache.json")


def _doc_enabled() -> bool:
    return (os.getenv("V2_DOC_EMBED_CACHE") or "1").strip().lower() in ("1", "true", "yes", "on")


def _doc_load() -> None:
    global _DOC_LOADED, _DOC_CACHE
    if _DOC_LOADED:
        return
    _DOC_LOADED = True
    p = _doc_cache_path()
    if not p.exists():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("entries") or {}
        if isinstance(entries, dict):
            _DOC_CACHE.update({k: v for k, v in entries.items() if isinstance(v, list) and v})
        log.info("R45-C doc embed cache loaded: %d entries from %s", len(_DOC_CACHE), p)
    except Exception as e:
        log.warning("R45-C doc embed cache load fail: %s — starting empty", e)


def _doc_save() -> None:
    global _DOC_DIRTY
    if not _DOC_DIRTY:
        return
    p = _doc_cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": "bge-base-en-v1.5",
            "dim": (len(next(iter(_DOC_CACHE.values()))) if _DOC_CACHE else 0),
            "entries": _DOC_CACHE,
            "updated_at": time.time(),
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)
        _DOC_DIRTY = False
    except Exception as e:
        log.warning("R45-C doc embed cache save fail: %s", e)


def doc_get_many(keys: List[str]) -> Dict[str, List[float]]:
    """Bulk lookup. Returns dict of {key: vec} only for hits."""
    global _DOC_HITS, _DOC_MISSES
    if not _doc_enabled() or not keys:
        return {}
    out: Dict[str, List[float]] = {}
    with _DOC_LOCK:
        _doc_load()
        for k in keys:
            v = _DOC_CACHE.get(k)
            if v is not None:
                out[k] = v
                _DOC_HITS += 1
            else:
                _DOC_MISSES += 1
    return out


def doc_put_many(items: Dict[str, List[float]]) -> None:
    """Bulk insert. Single disk save at end."""
    global _DOC_DIRTY
    if not _doc_enabled() or not items:
        return
    try:
        cap = int(os.getenv("V2_DOC_EMBED_DISK_MAX") or "50000")
    except ValueError:
        cap = 50000
    cap = max(1000, cap)
    with _DOC_LOCK:
        _doc_load()
        for k, v in items.items():
            if v:
                _DOC_CACHE[k] = list(v)
        _DOC_DIRTY = True
        # Coarse eviction: when over cap, drop arbitrary keys (no TS tracking
        # to keep memory cheap — doc cache is large-volume cold-storage).
        if len(_DOC_CACHE) > cap:
            n_drop = len(_DOC_CACHE) - cap
            for k in list(_DOC_CACHE.keys())[:n_drop]:
                _DOC_CACHE.pop(k, None)
        _doc_save()


def doc_stats() -> Dict[str, Any]:
    with _DOC_LOCK:
        total = _DOC_HITS + _DOC_MISSES
        return {
            "size": len(_DOC_CACHE),
            "hits": _DOC_HITS,
            "misses": _DOC_MISSES,
            "hit_rate_pct": int(100 * _DOC_HITS / max(1, total)),
            "path": str(_doc_cache_path()),
        }


def warmup(embedder: Any) -> Dict[str, Any]:
    """Called at FastAPI startup. Pre-loads disk cache + embeds top hot
    queries that aren't already cached. Returns summary for logging."""
    if not _enabled():
        return {"enabled": False}
    try:
        top_n = int(os.getenv("V2_EMBED_WARMUP_TOP") or "10")
    except ValueError:
        top_n = 10
    t0 = time.time()
    with _LOCK:
        _load_from_disk()
    n_pre = len(_CACHE_INMEM)
    n_embedded = 0
    n_skipped = 0
    queries = _WARMUP_QUERIES[:top_n]
    for q in queries:
        if not q:
            continue
        with _LOCK:
            if q in _CACHE_INMEM:
                n_skipped += 1
                continue
        try:
            vec = embedder.embed_query(q)
            put(q, list(vec))
            n_embedded += 1
        except Exception as e:
            log.warning("R45-B warmup embed fail for %r: %s", q, e)
    return {
        "enabled": True,
        "pre_loaded": n_pre,
        "warmup_embedded": n_embedded,
        "warmup_skipped_cached": n_skipped,
        "total_now": len(_CACHE_INMEM),
        "wall_ms": int((time.time() - t0) * 1000),
    }
