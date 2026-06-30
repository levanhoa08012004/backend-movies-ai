

from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_CACHE: "OrderedDict[str, Tuple[float, np.ndarray]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_STATS = {"hits": 0, "misses": 0, "evictions": 0, "computed": 0, "skipped": 0}


def _resolve_ts(b: Dict[str, Any], now: float) -> Optional[float]:
    """Best-effort timestamp: prefer epoch `ts`; fallback `recency_days` (legacy)."""
    ts = b.get("ts")
    try:
        ts_f = float(ts) if ts is not None else 0.0
    except (TypeError, ValueError):
        ts_f = 0.0
    if ts_f > 0:
        return ts_f
    rd = b.get("recency_days")
    try:
        rd_f = float(rd) if rd is not None else None
    except (TypeError, ValueError):
        rd_f = None
    if rd_f is not None and rd_f >= 0:
        return now - rd_f * 86400.0
    return None


def compute_taste_vector(
    user_id: str,
    embeddings: Any,
    behavior_store: Any,
    *,
    min_rating: float = 4.0,
    max_movies: int = 15,
    recency_tau_days: float = 180.0,
) -> Optional[np.ndarray]:
    """Average BGE embedding của user's high-rated movies, weighted by
    `rating/5 × exp(-Δt/tau)`. Returns L2-normalized float64 vector or None
    if user has < 3 qualifying behaviors.
    """
    try:
        profile = behavior_store.get_profile(user_id)
    except Exception:
        return None
    behaviors: List[Dict[str, Any]] = profile.get("behaviors") or []
    if not behaviors:
        return None
    liked: List[Tuple[str, float, Optional[float]]] = []
    now = time.time()
    for b in behaviors:
        title = str(b.get("movie") or "").strip()
        if not title:
            continue
        try:
            r = float(b.get("rating") or 0.0)
        except (TypeError, ValueError):
            r = 0.0
        if r < float(min_rating):
            continue
        ts = _resolve_ts(b, now)
        liked.append((title, r, ts))
    if len(liked) < 3:
        return None

    tau_sec = max(60.0, float(recency_tau_days) * 86400.0)
    weighted: List[Tuple[str, float]] = []
    for title, r, ts in liked:
        if ts is not None and ts > 0:
            dt = max(0.0, now - ts)
            decay = math.exp(-dt / tau_sec)
        else:
            decay = 1.0  # legacy entries: uniform weight
        w = (r / 5.0) * decay
        if w > 0:
            weighted.append((title, w))
    if not weighted:
        return None
    weighted.sort(key=lambda kv: -kv[1])
    weighted = weighted[: max(3, int(max_movies))]

    vecs: List[np.ndarray] = []
    for title, w in weighted:
        try:
            v = np.asarray(embeddings.embed_query(title), dtype=np.float64)
        except Exception:
            continue
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            continue
        vecs.append((v / n) * w)
    if not vecs:
        return None
    taste = np.sum(vecs, axis=0)
    norm = float(np.linalg.norm(taste))
    if norm < 1e-12:
        return None
    return taste / norm


def _cache_evict_to_cap() -> None:
    try:
        cap = int(os.getenv("V2_TASTE_VECTOR_CACHE_CAP") or "256")
    except ValueError:
        cap = 256
    while len(_CACHE) > cap:
        _CACHE.popitem(last=False)
        _STATS["evictions"] += 1


def get_cached_taste_vector(
    user_id: str,
    embeddings: Any,
    behavior_store: Any,
    *,
    ttl_sec: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_movies: Optional[int] = None,
    recency_tau_days: Optional[float] = None,
) -> Optional[np.ndarray]:
    """LRU + TTL cached wrapper. Cap default 256 users, TTL default 3600s."""
    if not user_id:
        return None
    if ttl_sec is None:
        try:
            ttl_sec = int(os.getenv("V2_TASTE_VECTOR_CACHE_TTL") or "3600")
        except ValueError:
            ttl_sec = 3600
    if min_rating is None:
        try:
            min_rating = float(os.getenv("V2_TASTE_VECTOR_MIN_RATING") or "4.0")
        except ValueError:
            min_rating = 4.0
    if max_movies is None:
        try:
            max_movies = int(os.getenv("V2_TASTE_VECTOR_MAX_MOVIES") or "15")
        except ValueError:
            max_movies = 15
    if recency_tau_days is None:
        try:
            recency_tau_days = float(os.getenv("V2_TASTE_VECTOR_RECENCY_TAU") or "180")
        except ValueError:
            recency_tau_days = 180.0

    now = time.time()
    with _CACHE_LOCK:
        entry = _CACHE.get(user_id)
        if entry is not None:
            stored_at, vec = entry
            if (now - stored_at) <= ttl_sec:
                _CACHE.move_to_end(user_id)
                _STATS["hits"] += 1
                return vec
            # expired
            del _CACHE[user_id]
        _STATS["misses"] += 1

    vec = compute_taste_vector(
        user_id, embeddings, behavior_store,
        min_rating=min_rating, max_movies=max_movies,
        recency_tau_days=recency_tau_days,
    )
    if vec is None:
        with _CACHE_LOCK:
            _STATS["skipped"] += 1
        return None
    with _CACHE_LOCK:
        _CACHE[user_id] = (now, vec)
        _CACHE.move_to_end(user_id)
        _STATS["computed"] += 1
        _cache_evict_to_cap()
    return vec


def invalidate(user_id: Optional[str] = None) -> None:
    """Drop cached vector(s). Called on new rating events (defer wiring R38+)."""
    with _CACHE_LOCK:
        if user_id is None:
            _CACHE.clear()
        else:
            _CACHE.pop(user_id, None)


def stats() -> Dict[str, Any]:
    with _CACHE_LOCK:
        total = _STATS["hits"] + _STATS["misses"]
        hit_rate = (_STATS["hits"] / total * 100.0) if total else 0.0
        return {
            "size": len(_CACHE),
            "hits": _STATS["hits"],
            "misses": _STATS["misses"],
            "evictions": _STATS["evictions"],
            "computed": _STATS["computed"],
            "skipped": _STATS["skipped"],
            "hit_rate_pct": round(hit_rate, 1),
        }
