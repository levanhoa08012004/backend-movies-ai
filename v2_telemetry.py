"""
Round 26-F — v2 endpoint telemetry foundation.

Log alpha/beta/gamma decisions per request → JSONL append-only. Foundation
cho future data-driven alpha tuning (A/B). KHÔNG implement full A/B yet —
chỉ collect signal.

Privacy: hash user_id (sha256[:12]); KHÔNG log raw query text (chỉ hash +
intent_class). Best-effort logging — không block request nếu fail.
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
_DEFAULT_PATH = _ROOT / "Data" / "v2_telemetry.jsonl"
_lock = threading.Lock()


def _enabled() -> bool:
    return (os.getenv("V2_TELEMETRY") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _path() -> Path:
    p = os.getenv("V2_TELEMETRY_PATH")
    return Path(p) if p else _DEFAULT_PATH


def _hash(s: str, n: int = 12) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:n]


_FLAG_NAMES: List[str] = [
    "V2_VIBE_SEEDING", "V2_AMBIGUOUS_REWRITE", "V2_SESSION_STATE",
    "V2_REF_FILM_EXPANSION", "V2_RECENT_INTENT", "V2_COOCCUR",
    "V2_SOCIAL_CF", "V2_LLM_INPUT_GUARD",
    "V2_USE_MULTIKNOB", "V2_QUERY_ATTRIBUTABLE_CLASSIFY",
]


def _snapshot_flags() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k in _FLAG_NAMES:
        v = (os.getenv(k) or "").strip().lower()
        out[k] = 1 if v in ("1", "true", "yes", "on") else 0
    return out


def log_v2_decision(
    *,
    user_id: Optional[str],
    session_id: Optional[str],
    query: str,
    intent_class: Optional[str],
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    spec_score: Optional[float] = None,
    expansion_used: Optional[List[str]] = None,
    top_k_ids: Optional[List[int]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Append-only log alpha/beta/gamma decisions per /recommendations/v2 call.

    Best-effort — fail silent (no block request) nếu disk full / IO error.
    """
    if not _enabled():
        return
    try:
        entry: Dict[str, Any] = {
            "ts": round(time.time(), 3),
            "user_id_hash": _hash(user_id or "", 12),
            "session_id_hash": _hash(session_id or "", 8),
            "query_hash": _hash(query or "", 10),
            "intent_class": intent_class or "",
            "alpha": round(float(alpha), 4) if alpha is not None else None,
            "beta": round(float(beta), 4) if beta is not None else None,
            "gamma": round(float(gamma), 4) if gamma is not None else None,
            "spec_score": round(float(spec_score), 4) if spec_score is not None else None,
            "expansion_used": list(expansion_used or []),
            "top_k_ids": list(top_k_ids or [])[:10],
            "flags": _snapshot_flags(),
        }
        if extra:
            for k, v in extra.items():
                if k not in entry:
                    entry[k] = v
        line = json.dumps(entry, ensure_ascii=False)
        path = _path()
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:
        log.warning("v2_telemetry log fail: %s", e)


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
