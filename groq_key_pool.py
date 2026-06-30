"""
R37-E — Multi-key Groq rotation + cooldown tracking.

Single 6k TPD free key bị burn out trong vài phút eval. Pool support multiple
keys (env `GROQ_API_KEYS=k1,k2,k3`), round-robin pick + cooldown khi gặp 429.

Usage:
    from backend import groq_key_pool
    key = groq_key_pool.get_active_key(fallback="<single key>")
    # ... call API ...
    if got_429:
        groq_key_pool.mark_throttled(key, wait_sec=12.0)
        key = groq_key_pool.get_active_key(fallback="<single key>")  # next
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class _KeyState:
    key: str
    n_used: int = 0
    n_429: int = 0
    cooldown_until: float = 0.0
    last_used_ts: float = 0.0


@dataclass
class _Pool:
    keys: List[_KeyState] = field(default_factory=list)
    rr_idx: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_env_keys: str = ""


_pool = _Pool()


def _parse_keys_from_env() -> List[str]:
    """Read GROQ_API_KEYS (plural) first, then fallback GROQ_API_KEY (singular)
    then OPENAI_API_KEY (transparent provider switch in main.py)."""
    raw = (os.getenv("GROQ_API_KEYS") or "").strip()
    if raw:
        return [k.strip() for k in raw.split(",") if k.strip()]
    single = (os.getenv("GROQ_API_KEY") or "").strip()
    if single:
        return [single]
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if openai_key:
        return [openai_key]
    return []


def _ensure_pool() -> None:
    """Rebuild pool nếu env keys thay đổi (hỗ trợ hot-reload trong dev)."""
    raw = (os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY") or "").strip()
    with _pool.lock:
        if raw == _pool.last_env_keys and _pool.keys:
            return
        keys = _parse_keys_from_env()
        _pool.keys = [_KeyState(key=k) for k in keys]
        _pool.rr_idx = 0
        _pool.last_env_keys = raw


def get_active_key(fallback: Optional[str] = None) -> str:
    """Pick next non-cooldown key via round-robin. Return fallback nếu hết key.

    Cooldown logic: nếu mọi key đều đang cooldown, return key có cooldown ngắn
    nhất (best-effort retry — pool sẽ tự refresh nếu 429 lại).
    """
    _ensure_pool()
    now = time.time()
    with _pool.lock:
        if not _pool.keys:
            return fallback or ""
        n = len(_pool.keys)
        # Round-robin scan starting from rr_idx
        for offset in range(n):
            idx = (_pool.rr_idx + offset) % n
            ks = _pool.keys[idx]
            if ks.cooldown_until <= now:
                ks.n_used += 1
                ks.last_used_ts = now
                _pool.rr_idx = (idx + 1) % n
                return ks.key
        # All in cooldown → pick the one with earliest cooldown expiry
        ks = min(_pool.keys, key=lambda k: k.cooldown_until)
        ks.n_used += 1
        ks.last_used_ts = now
        return ks.key


def mark_throttled(key: str, wait_sec: float = 6.0) -> None:
    """Set cooldown_until = now + wait_sec cho key vừa 429."""
    _ensure_pool()
    if not key:
        return
    now = time.time()
    with _pool.lock:
        for ks in _pool.keys:
            if ks.key == key:
                ks.n_429 += 1
                ks.cooldown_until = now + max(0.5, float(wait_sec))
                return


def stats() -> Dict[str, object]:
    """Return current pool state cho telemetry/debug."""
    _ensure_pool()
    now = time.time()
    with _pool.lock:
        return {
            "n_keys": len(_pool.keys),
            "rr_idx": _pool.rr_idx,
            "keys": [
                {
                    "tail": ks.key[-4:] if ks.key else "",
                    "n_used": ks.n_used,
                    "n_429": ks.n_429,
                    "cooldown_remaining_s": round(
                        max(0.0, ks.cooldown_until - now), 1
                    ),
                }
                for ks in _pool.keys
            ],
        }


def reset() -> None:
    """Clear pool state — chỉ dùng cho test."""
    with _pool.lock:
        _pool.keys = []
        _pool.rr_idx = 0
        _pool.last_env_keys = ""
