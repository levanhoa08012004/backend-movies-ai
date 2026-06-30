"""
Vòng phản hồi (bước 8): ghi log impression / click / dismiss sau khi hiển thị gợi ý.
Chưa huấn luyện lại embedding — chỉ lưu dữ liệu cho phân tích hoặc batch sau.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "Data", "recommendation_feedback.json")
_lock = threading.Lock()

# Điều chỉnh nhẹ vào movie_scores (sau aggregate) — không huấn luyện lại embed.
_EVENT_SCORE_DELTAS = {
    "click": 0.2,
    "like": 0.22,
    "impression": 0.0,
    "dismiss": -0.14,
    "skip": -0.12,
    "dislike": -0.2,
}


def _load(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {"events": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "events" not in data:
            data["events"] = []
        return data
    except (json.JSONDecodeError, OSError):
        return {"events": []}


def _save(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class FeedbackStore:
    def __init__(self, path: Optional[str] = None):
        self.path = os.path.abspath(path or _DEFAULT_PATH)

    def append_event(
        self,
        *,
        event: str,
        movie: str,
        user_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ev = {
            "ts": time.time(),
            "event": str(event).strip(),
            "movie": str(movie).strip(),
            "user_id": (str(user_id).strip() if user_id else None),
            "extra": extra or {},
        }
        if not ev["event"] or not ev["movie"]:
            raise ValueError("event và movie là bắt buộc")
        with _lock:
            state = _load(self.path)
            state["events"].append(ev)
            _save(self.path, state)
        return ev

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with _lock:
            state = _load(self.path)
        events = list(state.get("events", []))
        return events[-limit:]

    def aggregate_movie_deltas_for_user(
        self,
        user_id: Optional[str],
        *,
        max_events: int = 500,
        cap_per_movie: float = 0.55,
    ) -> Dict[str, float]:
        """
        Gộp delta trọng số theo phim cho một user (sự kiện gần đây).
        Trả map title string → delta (cộng vào movie_scores sau _aggregate_behavior_scores).
        """
        if not user_id or not str(user_id).strip():
            return {}
        uid = str(user_id).strip()
        with _lock:
            state = _load(self.path)
        events = list(state.get("events", []))[-max(1, int(max_events)) :]
        deltas: Dict[str, float] = {}
        for ev in events:
            if str(ev.get("user_id") or "").strip() != uid:
                continue
            movie = str(ev.get("movie") or "").strip()
            if not movie:
                continue
            et = str(ev.get("event") or "").lower().strip()
            dw = float(_EVENT_SCORE_DELTAS.get(et, 0.0))
            if abs(dw) < 1e-12:
                continue
            deltas[movie] = deltas.get(movie, 0.0) + dw
        if cap_per_movie and cap_per_movie > 0:
            for k in list(deltas.keys()):
                deltas[k] = max(-cap_per_movie, min(cap_per_movie, deltas[k]))
        return deltas


store = FeedbackStore()
