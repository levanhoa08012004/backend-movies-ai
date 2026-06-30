"""R39-E — Online metrics: PSS + A/B bucketing + jsonl logging.

PSS (Profile Signal Strength): mean cosine(taste_vector, top_pick_embedding).
Higher = top picks better reflect user's actual watched preferences. Sister
metric to offline eval scripts/eval_personalization.py — measured per-request
in production for trend tracking.

A/B bucket: hash(user_id) % 100. Treatment percentile from env. Bucket name
emitted in log so dashboard can split metrics by treatment vs control.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Iterable, List, Optional, Sequence

try:
    import numpy as np
except ImportError:
    np = None

log = logging.getLogger(__name__)

# Append-only log path. Bounded by ops-side rotation (logrotate).
_DEFAULT_LOG_PATH = os.path.join("Data", "online_metrics.jsonl")
_WRITE_LOCK = threading.Lock()


def assign_bucket(user_id: Optional[str]) -> str:
    """Hash user_id → treatment/control bucket. Empty/anon → control."""
    if not user_id:
        return "control"
    try:
        pct_treatment = int(os.getenv("V2_AB_TREATMENT_PCT") or "50")
    except ValueError:
        pct_treatment = 50
    pct_treatment = max(0, min(100, pct_treatment))
    if pct_treatment == 0:
        return "control"
    if pct_treatment >= 100:
        return "treatment"
    h = int(hashlib.sha256(str(user_id).encode("utf-8")).hexdigest(), 16)
    return "treatment" if ((h % 100) + 1) <= pct_treatment else "control"


def compute_pss(
    taste_vec: Optional["np.ndarray"],
    pick_embeddings: Sequence["np.ndarray"],
) -> float:
    """Profile Signal Strength = mean cosine(taste_vec, pick_emb).

    taste_vec is the unit-norm averaged BGE embedding of user's high-rated
    films (R38-B). pick_embeddings is a list of unit-norm BGE vectors of
    top picks. Returns -1.0 if not computable.
    """
    if np is None or taste_vec is None or not pick_embeddings:
        return -1.0
    try:
        tv = np.asarray(taste_vec, dtype=np.float64)
        tn = float(np.linalg.norm(tv))
        if tn < 1e-12:
            return -1.0
        tv = tv / tn
        sims = []
        for e in pick_embeddings:
            ev = np.asarray(e, dtype=np.float64)
            en = float(np.linalg.norm(ev))
            if en < 1e-12:
                continue
            sims.append(float(np.dot(tv, ev / en)))
        if not sims:
            return -1.0
        return round(sum(sims) / len(sims), 4)
    except Exception as e:
        log.warning("R39-E compute_pss fail: %s", e)
        return -1.0


def compute_topk_subgenre_entropy(buckets: Iterable[str]) -> float:
    """Shannon entropy of subgenre distribution in top-K (bits)."""
    import math
    counts: dict = {}
    total = 0
    for b in buckets:
        if not b:
            continue
        counts[b] = counts.get(b, 0) + 1
        total += 1
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / total
        h -= p * math.log2(p) if p > 0 else 0
    return round(h, 4)


def log_request(
    *,
    user_id: Optional[str],
    intent_axis: Optional[str],
    intent_class: Optional[str],
    ab_bucket: str,
    pss: float,
    subgenre_entropy: float,
    latency_ms: Optional[int],
    n_final: int,
    extra: Optional[dict] = None,
) -> None:
    """Append a single jsonl event. Crash-safe: errors logged, never raised."""
    if (os.getenv("V2_ONLINE_PSS") or "1").strip() != "1":
        return
    path = os.getenv("V2_ONLINE_METRICS_PATH") or _DEFAULT_LOG_PATH
    rec = {
        "ts": round(time.time(), 3),
        "user_id": user_id or "",
        "intent_axis": intent_axis or "",
        "intent_class": intent_class or "",
        "ab_bucket": ab_bucket,
        "pss": pss,
        "subgenre_entropy": subgenre_entropy,
        "latency_ms": latency_ms,
        "n_final": n_final,
    }
    if extra:
        for k, v in extra.items():
            if k not in rec:
                rec[k] = v
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with _WRITE_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning("R39-E log_request fail (%s): %s", path, e)


# ─────────────────────────────────────────────────────────────────────────────
# R56-A — Per-recommendation impression logging.
# Sister jsonl to online_metrics.jsonl. One row per top-K pick emitted at the
# end of recommend_v2(), joins with /user/behavior events on rec_id to compute
# CTR / play_rate / completion_rate / save_rate per archetype. Required as
# upstream data source for R54 LightGBM LTR training (relevance labels =
# weighted combine of click/play/finish/save events on each rec_id).
# ─────────────────────────────────────────────────────────────────────────────

_IMPRESSION_LOG_PATH = os.path.join("Data", "online_impressions.jsonl")
_IMPRESSION_WRITE_LOCK = threading.Lock()


def make_rec_id(query: str, title: str) -> str:
    """Stable per-(query, title) join key for impression × behavior joining.
    SHA256[:12] gives ~2^48 keyspace — collision-safe for our catalog size.
    """
    blob = (str(query or "") + "|" + str(title or "")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def log_impressions(
    *,
    user_id: Optional[str],
    query: Optional[str],
    archetype: Optional[str],
    archetype_subtype: Optional[str],
    intent_class: Optional[str],
    ab_bucket: str,
    picks: Sequence[dict],
    feature_flags: Optional[List[str]] = None,
) -> None:
    """R56-A — emit one jsonl row per top-K pick into online_impressions.jsonl.

    Fields per row:
      ts, user_id, query, archetype, archetype_subtype, intent_class, ab_bucket,
      rec_id (sha256(query+title)[:12]), pos (1-indexed), title, tmdb_id,
      ranking_score, _personalization_score, _novelty, _diversity_contribution,
      _watchability, feature_flags
    Schema is additive — never break existing readers. New fields just appear.

    Crash-safe: errors logged, never raised. Gated by V2_IMPRESSION_LOG=1.
    """
    if (os.getenv("V2_IMPRESSION_LOG") or "1").strip() != "1":
        return
    if not picks:
        return
    path = os.getenv("V2_IMPRESSION_LOG_PATH") or _IMPRESSION_LOG_PATH
    ts = round(time.time(), 3)
    q = str(query or "")
    rows: List[str] = []
    for i, c in enumerate(picks, start=1):
        title = str(c.get("movie") or c.get("title") or "")
        rec_id = make_rec_id(q, title)
        row = {
            "ts": ts,
            "user_id": user_id or "",
            "query": q,
            "archetype": archetype or "",
            "archetype_subtype": archetype_subtype or "",
            "intent_class": intent_class or "",
            "ab_bucket": ab_bucket,
            "rec_id": rec_id,
            "pos": i,
            "title": title,
            "tmdb_id": c.get("tmdb_id") or c.get("id"),
            "ranking_score": c.get("ranking_score"),
            "_personalization_score": c.get("_personalization_score"),
            "_novelty": c.get("_novelty"),
            "_diversity_contribution": c.get("_diversity_contribution"),
            "_watchability": c.get("_watchability"),
        }
        if feature_flags:
            row["feature_flags"] = list(feature_flags)
        rows.append(json.dumps(row, ensure_ascii=False))
    if not rows:
        return
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with _IMPRESSION_WRITE_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(rows) + "\n")
    except Exception as e:
        log.warning("R56-A log_impressions fail (%s): %s", path, e)
