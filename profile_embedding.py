"""
Phase 2c — Profile summary embedding store (LLMRec-style taste vector).

Đọc Data/user_profiles.json:llm_profile.summary_long → embed bằng MiniLM →
cache vào RAM. At query time `recommendation_v2.run_v2` blend:
    q' = alpha * q + (1 - alpha) * p_emb

Tách store khỏi pipeline để hot-reload sau khi re-augment users mà không
phải restart uvicorn (gọi `clear_cache(user_id)`).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_PROFILES_PATH = _ROOT / "Data" / "user_profiles.json"


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


class ProfileEmbStore:
    def __init__(self, embeddings: Any):
        self._emb = embeddings
        self._cache: Dict[str, np.ndarray] = {}
        self._profile_ts: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._last_mtime: float = 0.0
        self._profiles: Dict[str, Dict[str, Any]] = {}

    def _refresh_if_changed(self) -> None:
        try:
            mt = _PROFILES_PATH.stat().st_mtime
        except OSError:
            return
        if mt == self._last_mtime and self._profiles:
            return
        try:
            data = json.loads(_PROFILES_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("ProfileEmbStore reload fail: %s", e)
            return
        self._profiles = (data or {}).get("profiles") or {}
        self._last_mtime = mt
        # invalidate cache entries whose source TS changed
        for uid in list(self._cache.keys()):
            cur_ts = self._cur_profile_ts(uid)
            if cur_ts is None or cur_ts != self._profile_ts.get(uid):
                self._cache.pop(uid, None)
                self._profile_ts.pop(uid, None)

    def _cur_profile_ts(self, user_id: str) -> Optional[float]:
        prof = (self._profiles.get(str(user_id)) or {}).get("llm_profile") or {}
        ts = prof.get("generated_at")
        try:
            return float(ts) if ts else None
        except Exception:
            return None

    def _build_text(self, profile: Dict[str, Any]) -> str:
        """Compose summary_long + structured cues into one taste paragraph."""
        parts = []
        # Archetype label đầu tiên — strongest signal cho retrieval
        arche = str(profile.get("archetype_class") or "").strip()
        if arche and arche != "mixed_eclectic":
            parts.append(f"Archetype: {arche.replace('_', ' ')}")
        sl = str(profile.get("summary_long") or "").strip()
        if sl:
            parts.append(sl)
        ns = profile.get("narrative_style") or []
        if ns:
            parts.append("Narrative style: " + ", ".join(str(x) for x in ns))
        th = profile.get("themes_pref") or []
        if th:
            parts.append("Themes: " + ", ".join(str(x) for x in th))
        mood = profile.get("mood_pref") or []
        if mood:
            parts.append("Mood: " + ", ".join(str(x) for x in mood))
        # Multi-cluster taste — quan trọng với mixed_eclectic profile để embed
        # không bị nén về 1 cluster duy nhất.
        clusters = profile.get("mood_clusters") or []
        if isinstance(clusters, list) and clusters:
            cb = []
            for c in clusters[:4]:
                if not isinstance(c, dict):
                    continue
                nm = str(c.get("name") or "").strip()
                tones = ", ".join(str(x) for x in (c.get("tones") or []))
                themes = ", ".join(str(x) for x in (c.get("themes") or []))
                bits = []
                if nm:
                    bits.append(nm)
                if tones:
                    bits.append(f"tones={tones}")
                if themes:
                    bits.append(f"themes={themes}")
                if bits:
                    cb.append("(" + "; ".join(bits) + ")")
            if cb:
                parts.append("Taste clusters: " + " ".join(cb))
        at = profile.get("auteur_taste") or []
        if at:
            parts.append("Auteur taste: " + ", ".join(str(x) for x in at))
        rf = profile.get("reference_films") or []
        if rf:
            parts.append("Reference films: " + ", ".join(str(x) for x in rf))
        axes_bits = []
        for k in ("intellectual_density", "realism_pref", "moral_complexity",
                  "competence_axis", "investigation_axis"):
            v = profile.get(k)
            if isinstance(v, (int, float)):
                axes_bits.append(f"{k}={float(v):.2f}")
        if axes_bits:
            parts.append("Axes: " + ", ".join(axes_bits))
        return " | ".join(parts)

    def get(self, user_id: Optional[str]) -> Optional[np.ndarray]:
        """Trả về unit vector taste của user, hoặc None nếu thiếu profile/summary_long."""
        if not user_id:
            return None
        self._refresh_if_changed()
        uid = str(user_id)
        cur_ts = self._cur_profile_ts(uid)
        if cur_ts is None:
            return None
        with self._lock:
            cached = self._cache.get(uid)
            if cached is not None and self._profile_ts.get(uid) == cur_ts:
                return cached
            prof = (self._profiles.get(uid) or {}).get("llm_profile") or {}
            text = self._build_text(prof)
            if not text:
                return None
            try:
                vec = np.asarray(self._emb.embed_query(text), dtype=np.float64)
                vec = _norm(vec)
            except Exception as e:
                log.warning("ProfileEmbStore embed fail (user=%s): %s", uid, e)
                return None
            self._cache[uid] = vec
            self._profile_ts[uid] = cur_ts
            log.info("ProfileEmbStore cached user=%s text=%d chars", uid, len(text))
            return vec

    def clear_cache(self, user_id: Optional[str] = None) -> None:
        with self._lock:
            if user_id is None:
                self._cache.clear()
                self._profile_ts.clear()
            else:
                self._cache.pop(str(user_id), None)
                self._profile_ts.pop(str(user_id), None)

    # ---- Round 26-B — Sequential recent_intent vector ----
    # Per-user cache of recent_intent vector + ts (to invalidate khi behavior
    # mới được append). Independent của summary_long embedding cache (which
    # rebuilds nightly).
    def compute_recent_intent_vector(
        self, user_id: str, behavior_store: Any, tau_days: float = 14.0,
        top_n: int = 10, min_events: int = 3,
    ) -> Optional[np.ndarray]:
        """Weighted mean BGE embedding của recent top_n watched titles.

        Áp dụng SASRec / TransAct V2 lifelong sequential modeling
        (arxiv 2409.02856 / 2504.10507) — recency decay τ=14d.

        Returns None nếu user có <min_events behavior với valid ts.
        """
        if not user_id or behavior_store is None:
            return None
        try:
            weighted = behavior_store.get_recent_weighted_titles(
                user_id, tau_days=tau_days, top_n=top_n,
            )
        except Exception as e:
            log.warning("recent_intent get_recent fail: %s", e)
            return None
        if len(weighted) < int(min_events):
            return None
        # Weighted mean of normalized embeddings
        vecs: list = []
        weights: list = []
        for title, w in weighted:
            try:
                v = np.asarray(self._emb.embed_query(title), dtype=np.float64)
                v = _norm(v)
                vecs.append(v)
                weights.append(float(w))
            except Exception as e:
                log.warning("recent_intent embed fail (title=%r): %s", title, e)
        if not vecs:
            return None
        warr = np.asarray(weights, dtype=np.float64)
        wsum = float(warr.sum())
        if wsum <= 1e-12:
            return None
        vstack = np.stack(vecs)
        mean = (vstack * (warr / wsum).reshape(-1, 1)).sum(axis=0)
        return _norm(mean)

    def recent_vs_profile_drift(
        self, user_id: str, behavior_store: Any, **kwargs,
    ) -> Optional[float]:
        """Cosine distance giữa recent_intent_vec và profile summary_long vec.

        Range [0, 2]. > 0.4 = user đang shift taste (recent diverges from
        long-term gu) → caller bumps γ_recent. < 0.2 = consistent → giữ
        γ_profile cao.

        Returns None nếu không đủ data ở either side.
        """
        rec = self.compute_recent_intent_vector(user_id, behavior_store, **kwargs)
        if rec is None:
            return None
        prof_vec = self.get(user_id)
        if prof_vec is None:
            return None
        try:
            cos = float(np.dot(rec, prof_vec))
            return max(0.0, 1.0 - cos)  # cosine distance in [0, 2]
        except Exception as e:
            log.warning("recent_vs_profile_drift fail: %s", e)
            return None


_SINGLETON: Optional[ProfileEmbStore] = None
_SINGLETON_LOCK = threading.Lock()


def get_store(embeddings: Any) -> ProfileEmbStore:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = ProfileEmbStore(embeddings)
    return _SINGLETON
