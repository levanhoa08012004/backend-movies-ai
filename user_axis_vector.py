"""R49-A — Per-axis user taste vector (7 axes, [0,1] each).

Decomposes user taste into 7 interpretable axes that can drive per-axis
personalization (vs the monolithic R38-B taste vector that's a single BGE-768
average). Per user proposal §2.1 in 12-month roadmap:

    smartness ≡ intellectual_density  (cerebral / thinking-heavy)
    realism                            (vs fantasy/spectacle)
    humor                              (funny / fun / hài hước)
    darkness                           (dark / melancholy / cerebral)
    romance                            (love / lãng mạn)
    action                             (action / hành động)
    emotion                            (emotional / cảm xúc / moving)

Two sources are blended into each axis score:

1. **llm_profile per-axis numeric** (where directly available):
       - smartness ← `intellectual_density`
       - realism   ← `realism_pref`
       - emotion   ← `moral_complexity` × 0.7 + ½ (proxy, no direct field)
   For the other 4 axes (humor/darkness/romance/action) llm_profile only has
   list-typed signals (themes_pref / mood_pref / disliked_genres) so we fall
   back to behavior-aggregated.

2. **Behavior-aggregated** (per user_behavior_store):
       For each rated movie M with rating r and timestamp t, look up the
       movie's aug_axes (via catalog_lookup), compute axis_score(M) per axis,
       and aggregate as `Σ w(r,t) × axis(M) / Σ w(r,t)` where
       `w(r,t) = (r/5) × exp(-Δdays/τ)` (τ default 180 days).

   The mapping from aug_axes (8 catalog fields: action_intensity, cerebral,
   dialogue_weight, intellectual_density, moral_complexity, popcorn, realism,
   slow_burn) into the 7 user axes:
       smartness ← intellectual_density
       realism   ← realism
       humor     ← popcorn × 0.6 + (1 - slow_burn) × 0.4  (popcorn proxy)
       darkness  ← cerebral × 0.5 + (1 - popcorn) × 0.5
       romance   ← token presence in aug_themes ("love"/"romance"/"lãng mạn")
       action    ← action_intensity
       emotion   ← moral_complexity × 0.5 + dialogue_weight × 0.5

Default 0.5 when neither source has signal.

API:
    compute_user_axis_vector(user_id, llm_profile, behavior_store, ...) → dict
    get_cached_axis_vector(user_id, llm_profile, behavior_store, ttl_sec=21600)
    invalidate(user_id=None) → drop cache (called on new rating/behavior)
    stats() → cache telemetry
"""

from __future__ import annotations

import ast
import math
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import pandas as pd

USER_AXES = (
    "smartness", "realism", "humor", "darkness", "romance", "action", "emotion",
)

_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_STATS = {"hits": 0, "misses": 0, "evictions": 0, "computed": 0, "skipped": 0}

# Catalog lookup: title → aug_axes dict. Lazily built on first use.
_CATALOG_LOOKUP: Optional[Dict[str, Dict[str, float]]] = None
_CATALOG_THEMES: Optional[Dict[str, str]] = None
_CATALOG_LOCK = threading.Lock()


def _build_catalog_lookup() -> None:
    """Load aug_axes + aug_themes per title from CSV (lazy, once)."""
    global _CATALOG_LOOKUP, _CATALOG_THEMES
    with _CATALOG_LOCK:
        if _CATALOG_LOOKUP is not None:
            return
        ax_lookup: Dict[str, Dict[str, float]] = {}
        themes_lookup: Dict[str, str] = {}
        try:
            main = pd.read_csv(
                "Data/final_metadata.csv", usecols=["id", "title"]
            )
            aug = pd.read_csv(
                "Data/final_metadata_augmented.csv",
                usecols=["id", "aug_axes", "aug_themes"],
            )
            df = main.merge(aug, on="id", how="left")
            for _, row in df.iterrows():
                title = str(row.get("title") or "").strip().lower()
                if not title:
                    continue
                v = row.get("aug_axes")
                if isinstance(v, str) and v.strip():
                    try:
                        ax = ast.literal_eval(v)
                        if isinstance(ax, dict):
                            ax_lookup[title] = {k: float(vv) for k, vv in ax.items() if isinstance(vv, (int, float))}
                    except Exception:
                        pass
                t = row.get("aug_themes")
                if isinstance(t, str) and t.strip():
                    themes_lookup[title] = t.strip().lower()
        except Exception:
            pass
        _CATALOG_LOOKUP = ax_lookup
        _CATALOG_THEMES = themes_lookup


def _movie_axes(title: str) -> Dict[str, float]:
    """Compute 7-axis vector for a single movie. Default 0.5 when unknown."""
    if _CATALOG_LOOKUP is None:
        _build_catalog_lookup()
    k = (title or "").strip().lower()
    ax = (_CATALOG_LOOKUP or {}).get(k) or {}
    themes = (_CATALOG_THEMES or {}).get(k) or ""
    intel = float(ax.get("intellectual_density", 0.5))
    realism = float(ax.get("realism", 0.5))
    popcorn = float(ax.get("popcorn", 0.5))
    slow_burn = float(ax.get("slow_burn", 0.5))
    cerebral = float(ax.get("cerebral", 0.5))
    moral = float(ax.get("moral_complexity", 0.5))
    dialogue = float(ax.get("dialogue_weight", 0.5))
    action_int = float(ax.get("action_intensity", 0.5))
    # Romance token presence (proxy — aug_axes has no romance field).
    has_romance = any(
        tok in themes for tok in ("love", "romance", "lãng mạn", "lang man", "tình yêu", "tinh yeu")
    )
    return {
        "smartness": intel,
        "realism": realism,
        "humor": min(1.0, popcorn * 0.6 + (1.0 - slow_burn) * 0.4),
        "darkness": min(1.0, cerebral * 0.5 + (1.0 - popcorn) * 0.5),
        "romance": 0.80 if has_romance else 0.30,
        "action": action_int,
        "emotion": min(1.0, moral * 0.5 + dialogue * 0.5),
    }


def _llm_seed(llm_profile: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Seed values from llm_profile per-axis numeric fields (where available)."""
    if not llm_profile:
        return {}
    out: Dict[str, float] = {}
    for k_src, k_dst in (
        ("intellectual_density", "smartness"),
        ("realism_pref", "realism"),
        ("moral_complexity", "emotion"),
    ):
        v = llm_profile.get(k_src)
        try:
            if v is not None:
                out[k_dst] = max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            continue
    return out


def compute_user_axis_vector(
    user_id: str,
    llm_profile: Optional[Dict[str, Any]],
    behavior_store: Any,
    *,
    min_rating: float = 3.5,
    max_movies: int = 40,
    recency_tau_days: float = 180.0,
    llm_blend_weight: float = 0.55,
) -> Dict[str, float]:
    """Per-axis user taste. Blend = llm_blend_weight × llm_seed + (1-w) × behavior_avg.

    When llm_seed lacks an axis, behavior_avg fills it directly. When behavior
    is empty, llm_seed fills directly. Final default 0.5.
    """
    llm_seed = _llm_seed(llm_profile)

    # Behavior aggregation
    behaviors: List[Dict[str, Any]] = []
    try:
        prof = behavior_store.get_profile(user_id) or {}
        behaviors = prof.get("behaviors") or []
    except Exception:
        behaviors = []

    now = time.time()
    tau_sec = recency_tau_days * 86400.0
    axis_num: Dict[str, float] = {ax: 0.0 for ax in USER_AXES}
    axis_den: Dict[str, float] = {ax: 0.0 for ax in USER_AXES}
    n_used = 0

    for b in behaviors[:max_movies * 2]:
        title = b.get("movie")
        if not title:
            continue
        try:
            rating = float(b.get("rating") or 0.0)
        except (TypeError, ValueError):
            rating = 0.0
        if rating < min_rating:
            continue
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
        w = (rating / 5.0) * math.exp(-dt / tau_sec)
        if w < 1e-6:
            continue
        m_ax = _movie_axes(str(title))
        for ax in USER_AXES:
            axis_num[ax] += w * float(m_ax.get(ax, 0.5))
            axis_den[ax] += w
        n_used += 1
        if n_used >= max_movies:
            break

    behavior_avg: Dict[str, float] = {}
    if n_used > 0:
        for ax in USER_AXES:
            if axis_den[ax] > 1e-9:
                behavior_avg[ax] = axis_num[ax] / axis_den[ax]

    # Blend
    out: Dict[str, float] = {}
    for ax in USER_AXES:
        seed_v = llm_seed.get(ax)
        beh_v = behavior_avg.get(ax)
        if seed_v is not None and beh_v is not None:
            out[ax] = max(0.0, min(1.0, llm_blend_weight * seed_v + (1.0 - llm_blend_weight) * beh_v))
        elif seed_v is not None:
            out[ax] = max(0.0, min(1.0, seed_v))
        elif beh_v is not None:
            out[ax] = max(0.0, min(1.0, beh_v))
        else:
            out[ax] = 0.5
    out["_n_behaviors_used"] = float(n_used)
    return out


def _cache_evict_to_cap() -> None:
    cap = 256
    try:
        cap = max(16, int(os.getenv("V2_AXIS_VEC_CACHE_CAP") or "256"))
    except ValueError:
        pass
    while len(_CACHE) > cap:
        _CACHE.popitem(last=False)
        _STATS["evictions"] += 1


def get_cached_axis_vector(
    user_id: str,
    llm_profile: Optional[Dict[str, Any]],
    behavior_store: Any,
    *,
    ttl_sec: Optional[float] = None,
) -> Dict[str, float]:
    """Cached per-axis user vector. TTL configurable via V2_AXIS_VEC_TTL_SEC."""
    if not user_id:
        return {ax: 0.5 for ax in USER_AXES}
    if ttl_sec is None:
        try:
            ttl_sec = float(os.getenv("V2_AXIS_VEC_TTL_SEC") or "21600")
        except ValueError:
            ttl_sec = 21600.0
    now = time.time()
    with _CACHE_LOCK:
        ent = _CACHE.get(user_id)
        if ent is not None:
            ts, vec = ent
            if (now - ts) < float(ttl_sec):
                _STATS["hits"] += 1
                _CACHE.move_to_end(user_id)
                return dict(vec)
        _STATS["misses"] += 1
    vec = compute_user_axis_vector(user_id, llm_profile, behavior_store)
    with _CACHE_LOCK:
        _CACHE[user_id] = (now, dict(vec))
        _STATS["computed"] += 1
        _cache_evict_to_cap()
    return vec


def invalidate(user_id: Optional[str] = None) -> None:
    """Drop cached vector(s). Called on new rating/behavior/comment events."""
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
