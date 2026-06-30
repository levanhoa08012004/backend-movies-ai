"""
Lưu lịch sử hành vi theo user_id và quan hệ user liên quan (JSON cục bộ).
Dùng cho gợi ý: hành vi của tôi + hành vi của người được liên kết (trọng số similarity).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "Data", "user_behavior_history.json")

_lock = threading.Lock()


def _empty_state() -> Dict[str, Any]:
    return {"users": {}, "relationships": {}}


def _load(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return _empty_state()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "users" not in data:
            data["users"] = {}
        if "relationships" not in data:
            data["relationships"] = {}
        return data
    except (json.JSONDecodeError, OSError):
        return _empty_state()


def _save(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class UserBehaviorStore:
    def __init__(self, path: Optional[str] = None):
        self.path = os.path.abspath(path or _DEFAULT_PATH)

    def _read(self) -> Dict[str, Any]:
        with _lock:
            return _load(self.path)

    def _write(self, state: Dict[str, Any]) -> None:
        with _lock:
            _save(self.path, state)

    def ensure_user(self, user_id: str) -> None:
        state = self._read()
        uid = str(user_id).strip()
        if not uid:
            return
        state["users"].setdefault(uid, {"behaviors": []})
        state["relationships"].setdefault(uid, [])
        self._write(state)

    def append_behavior(self, user_id: str, behavior: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Thêm một sự kiện hành vi cho user. Trả về toàn bộ behaviors sau khi thêm."""
        state = self._read()
        uid = str(user_id).strip()
        if not uid:
            raise ValueError("user_id không hợp lệ")
        state["users"].setdefault(uid, {"behaviors": []})
        entry = {k: v for k, v in behavior.items() if v is not None}
        if "movie" not in entry:
            raise ValueError("behavior cần có khóa 'movie' (tiêu đề phim trong dataset)")
        state["users"][uid]["behaviors"].append(entry)
        self._write(state)
        return list(state["users"][uid]["behaviors"])

    def set_related(self, user_id: str, related_user_id: str, similarity_weight: float) -> Dict[str, Any]:
        """Gắn user khác như nguồn hành vi tương tự (0..1)."""
        state = self._read()
        uid = str(user_id).strip()
        rid = str(related_user_id).strip()
        if not uid or not rid:
            raise ValueError("user_id và related_user_id là bắt buộc")
        state["users"].setdefault(uid, {"behaviors": []})
        state["users"].setdefault(rid, {"behaviors": []})
        rels = state["relationships"].setdefault(uid, [])
        w = float(similarity_weight)
        w = max(0.0, min(1.0, w))
        found = False
        for r in rels:
            if r.get("related_user_id") == rid:
                r["similarity_weight"] = w
                found = True
                break
        if not found:
            rels.append({"related_user_id": rid, "similarity_weight": w})
        self._write(state)
        return {"user_id": uid, "related_user_id": rid, "similarity_weight": w}

    def remove_related(self, user_id: str, related_user_id: str) -> None:
        state = self._read()
        uid = str(user_id).strip()
        rid = str(related_user_id).strip()
        rels = state["relationships"].get(uid, [])
        state["relationships"][uid] = [r for r in rels if r.get("related_user_id") != rid]
        self._write(state)

    def get_profile(self, user_id: str) -> Dict[str, Any]:
        state = self._read()
        uid = str(user_id).strip()
        user = state["users"].get(uid, {"behaviors": []})
        rels = state["relationships"].get(uid, [])
        return {
            "user_id": uid,
            "behaviors": list(user.get("behaviors", [])),
            "related": list(rels),
        }

    # ---- Round 26-B — Sequential recency weighting (SASRec-inspired lite) ----
    def get_recent_weighted_titles(
        self, user_id: str, tau_days: float = 14.0, top_n: int = 10,
    ) -> List[Tuple[str, float]]:
        """Trả về top_n watched titles của user, sorted by recency weight desc.

        Weight formula: `exp(-Δt_days/tau) * watch_ratio`. Default watch_ratio
        = 1.0 nếu không có data. Recency dựa trên `ts` (epoch seconds);
        entries thiếu ts (legacy) bị skip để không pollute signal.

        Áp dụng SASRec / TransAct V2 lifelong recency decay (arxiv 2409.02856).
        """
        prof = self.get_profile(user_id)
        behaviors = prof.get("behaviors") or []
        if not behaviors:
            return []
        now = time.time()
        tau_sec = max(60.0, float(tau_days) * 86400.0)
        # Aggregate per movie (latest ts wins, watch_ratio max)
        agg: Dict[str, Dict[str, float]] = {}
        for b in behaviors:
            title = str(b.get("movie") or "").strip()
            if not title:
                continue
            ts = b.get("ts")
            try:
                ts_f = float(ts) if ts is not None else 0.0
            except (TypeError, ValueError):
                ts_f = 0.0
            if ts_f <= 0:
                continue  # skip legacy entries
            wr = b.get("watch_ratio")
            try:
                wr_f = float(wr) if wr is not None else 1.0
            except (TypeError, ValueError):
                wr_f = 1.0
            wr_f = max(0.0, min(1.0, wr_f))
            entry = agg.setdefault(title, {"ts": ts_f, "watch_ratio": wr_f})
            if ts_f > entry["ts"]:
                entry["ts"] = ts_f
            if wr_f > entry["watch_ratio"]:
                entry["watch_ratio"] = wr_f
        # Compute weights
        weighted: List[Tuple[str, float]] = []
        for title, e in agg.items():
            dt = max(0.0, now - e["ts"])
            recency = math.exp(-dt / tau_sec)
            w = recency * e["watch_ratio"]
            if w > 0:
                weighted.append((title, w))
        weighted.sort(key=lambda kv: -kv[1])
        return weighted[: max(1, int(top_n))]

    # ---- Round 26-D — Social CF via relationships ----
    def get_related_top_films(
        self, user_id: str, top_per_user: int = 3, max_users: int = 5,
    ) -> List[Tuple[str, float]]:
        """Aggregate top-rated/watched films từ related users.

        Returns [(title, weight)] where weight = similarity_weight *
        normalized_rating (rating/10 nếu có; else watch_ratio; else 0.5).
        Top per user → up to max_users related → dedupe by title (max weight).

        Privacy: KHÔNG trả related user identity, chỉ aggregate movie_id/title.
        """
        prof = self.get_profile(user_id)
        rels = prof.get("related") or []
        if not rels:
            return []
        # Sort relations by similarity desc, cap max_users
        rels_sorted = sorted(
            rels, key=lambda r: -float(r.get("similarity_weight") or 0.0)
        )[: max(1, int(max_users))]

        title_to_weight: Dict[str, float] = {}
        for rel in rels_sorted:
            rid = str(rel.get("related_user_id") or "").strip()
            sim = float(rel.get("similarity_weight") or 0.0)
            if not rid or sim <= 0.0:
                continue
            related_prof = self.get_profile(rid)
            related_behaviors = related_prof.get("behaviors") or []
            # Score per film in related user's history
            film_scores: Dict[str, float] = {}
            for b in related_behaviors:
                t = str(b.get("movie") or "").strip()
                if not t:
                    continue
                rating = b.get("rating")
                wr = b.get("watch_ratio")
                try:
                    r_f = float(rating) if rating is not None else None
                except (TypeError, ValueError):
                    r_f = None
                try:
                    wr_f = float(wr) if wr is not None else None
                except (TypeError, ValueError):
                    wr_f = None
                if r_f is not None:
                    score = max(0.0, min(1.0, r_f / 10.0))
                elif wr_f is not None:
                    score = max(0.0, min(1.0, wr_f))
                else:
                    score = 0.5
                if score > film_scores.get(t, 0.0):
                    film_scores[t] = score
            # Top N films từ related user
            top_films = sorted(film_scores.items(), key=lambda kv: -kv[1])[
                : max(1, int(top_per_user))
            ]
            for t, s in top_films:
                w = sim * s
                if w > title_to_weight.get(t, 0.0):
                    title_to_weight[t] = w
        out = sorted(title_to_weight.items(), key=lambda kv: -kv[1])
        return out

    # ---- R49-B — Implicit feedback aggregator -------------------------------
    # Per-user-per-title engagement score [0,1] from weighted-combine of
    # action types (share/save/finish/play/click/...). Per user proposal §3.2
    # in the 12-month roadmap.
    #
    # Weights (default, overridable via env):
    #     share = 1.00, save = 0.80, finish = 0.70, rate = 0.60,
    #     play = 0.30, comment = 0.55, click = 0.05, impression = 0.05
    #
    # `finish` is synthesized from `action='watch'` + `watch_ratio ≥ 0.85`;
    # `play` is `action='watch'` + watch_ratio < 0.85.
    # Recency decay: exp(-Δdays/tau), default tau=30 days (implicit signals
    # decay faster than explicit ratings — recent clicks matter more).
    def compute_implicit_feedback_score(
        self,
        user_id: str,
        movie_title: str,
        *,
        tau_days: float = 30.0,
    ) -> float:
        """Per-user-per-title engagement score in [0,1]."""
        if not user_id or not movie_title:
            return 0.0
        try:
            prof = self.get_profile(user_id)
        except Exception:
            return 0.0
        behaviors = prof.get("behaviors") or []
        if not behaviors:
            return 0.0
        target = movie_title.strip().lower()
        weights = {
            "share": float(os.getenv("V2_IMPLICIT_W_SHARE") or "1.00"),
            "save": float(os.getenv("V2_IMPLICIT_W_SAVE") or "0.80"),
            "finish": float(os.getenv("V2_IMPLICIT_W_FINISH") or "0.70"),
            "rate": float(os.getenv("V2_IMPLICIT_W_RATE") or "0.60"),
            "comment": float(os.getenv("V2_IMPLICIT_W_COMMENT") or "0.55"),
            "play": float(os.getenv("V2_IMPLICIT_W_PLAY") or "0.30"),
            "click": float(os.getenv("V2_IMPLICIT_W_CLICK") or "0.05"),
            "impression": float(os.getenv("V2_IMPLICIT_W_IMPRESSION") or "0.05"),
        }
        now = time.time()
        tau_sec = max(60.0, float(tau_days) * 86400.0)
        score = 0.0
        for b in behaviors:
            title = str(b.get("movie") or "").strip().lower()
            if title != target:
                continue
            action = str(b.get("action") or "rate").strip().lower()
            # Synthesize finish vs play from watch action
            if action == "watch":
                wr = b.get("watch_ratio")
                try:
                    wr_f = float(wr) if wr is not None else 0.0
                except (TypeError, ValueError):
                    wr_f = 0.0
                action = "finish" if wr_f >= 0.85 else "play"
            w_action = weights.get(action, 0.10)
            # For rate action, also scale by rating/5 (1★ shouldn't count as full positive)
            if action == "rate":
                try:
                    rating = float(b.get("rating") or 0.0)
                    if rating > 0:
                        w_action *= max(0.0, min(1.0, rating / 5.0))
                    else:
                        continue
                except (TypeError, ValueError):
                    continue
            # Recency
            ts = b.get("ts")
            try:
                ts_f = float(ts) if ts is not None else 0.0
            except (TypeError, ValueError):
                ts_f = 0.0
            if ts_f <= 0:
                rd = b.get("recency_days")
                try:
                    rd_f = float(rd) if rd is not None else 0.0
                except (TypeError, ValueError):
                    rd_f = 0.0
                ts_f = now - rd_f * 86400.0
            dt = max(0.0, now - ts_f)
            recency = math.exp(-dt / tau_sec)
            score += w_action * recency
        # Saturate via 1 - exp(-score) so multiple actions compound but cap
        # toward 1.0 (avoids unbounded growth on prolific users).
        return float(max(0.0, min(1.0, 1.0 - math.exp(-score))))

    def compute_implicit_feedback_map(
        self, user_id: str, *, tau_days: float = 30.0,
    ) -> Dict[str, float]:
        """Per-user implicit score for all titles user has touched. Returns
        dict[title_lower → score [0,1]]. Used by recommend_v2 R49-C stage as
        a single lookup table (computed once per request, not per candidate).
        """
        if not user_id:
            return {}
        try:
            prof = self.get_profile(user_id)
        except Exception:
            return {}
        behaviors = prof.get("behaviors") or []
        seen = {str(b.get("movie") or "").strip().lower() for b in behaviors if b.get("movie")}
        out: Dict[str, float] = {}
        for title in seen:
            if not title:
                continue
            s = self.compute_implicit_feedback_score(user_id, title, tau_days=tau_days)
            if s > 0:
                out[title] = s
        return out


store = UserBehaviorStore()
