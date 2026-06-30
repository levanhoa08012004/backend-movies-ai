"""
Lưu hồ sơ sở thích dài hạn cấp user:
- preference controls từ các lượt refine hội thoại
- lịch sử query refine gần đây
- cast/director/genre/tone ưa thích hoặc muốn tránh
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "Data", "user_profiles.json")
_lock = threading.Lock()


def _empty_state() -> Dict[str, Any]:
    return {"profiles": {}}


def _load(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return _empty_state()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "profiles" not in data or not isinstance(data["profiles"], dict):
            data["profiles"] = {}
        return data
    except (json.JSONDecodeError, OSError):
        return _empty_state()


def _save(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _uniq_strs(values: List[Any], limit: int = 20) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in values:
        s = str(x or "").strip()
        if not s:
            continue
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
        if len(out) >= limit:
            break
    return out


class UserProfileStore:
    def __init__(self, path: Optional[str] = None):
        self.path = os.path.abspath(path or _DEFAULT_PATH)

    def _read(self) -> Dict[str, Any]:
        with _lock:
            return _load(self.path)

    def _write(self, state: Dict[str, Any]) -> None:
        with _lock:
            _save(self.path, state)

    def get_profile(self, user_id: str) -> Dict[str, Any]:
        uid = str(user_id).strip()
        state = self._read()
        base = state["profiles"].get(uid, {})
        return {
            "user_id": uid,
            "preferences": dict(base.get("preferences") or {}),
            "recent_refinements": list(base.get("recent_refinements") or []),
            "updated_at": base.get("updated_at"),
        }

    def update_from_refinement(
        self,
        user_id: str,
        *,
        refinement_query: Optional[str],
        controls: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        uid = str(user_id).strip()
        if not uid:
            raise ValueError("user_id không hợp lệ")
        state = self._read()
        prof = state["profiles"].setdefault(uid, {"preferences": {}, "recent_refinements": []})
        prefs = prof.setdefault("preferences", {})
        ctrls = dict(controls or {})

        for k in (
            "prefer_genres",
            "exclude_genres",
            "prefer_tones",
            "avoid_tones",
            "include_cast",
            "include_directors",
        ):
            if k in ctrls and isinstance(ctrls.get(k), list):
                prefs[k] = _uniq_strs(list(prefs.get(k) or []) + list(ctrls.get(k) or []))

        for k in ("avoid_violence", "avoid_horror", "prefer_newer", "prefer_classic"):
            if k in ctrls and ctrls.get(k) is not None:
                prefs[k] = bool(ctrls.get(k))

        for k in ("min_year", "max_year", "max_per_main_genre"):
            if k in ctrls and ctrls.get(k) is not None:
                try:
                    prefs[k] = int(ctrls.get(k))
                except (TypeError, ValueError):
                    pass

        rq = str(refinement_query or "").strip()
        if rq:
            hist = list(prof.get("recent_refinements") or [])
            hist.append({"text": rq, "ts": time.time()})
            prof["recent_refinements"] = hist[-12:]

        prof["updated_at"] = time.time()
        self._write(state)
        return self.get_profile(uid)


store = UserProfileStore()
