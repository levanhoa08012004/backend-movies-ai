"""
Rerank precision: cross-encoder (query phim/user + document synopsis/metadata).
Tách recall (vector Top-K rộng) khỏi precision (điểm cặp query–ứng viên).

Bật: CROSS_ENCODER_RERANK=1
Tuỳ: CROSS_ENCODER_MODEL, CE_RERANK_INPUT_K, CE_RERANK_BLEND, CE_BATCH
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

_MODEL: Any = None
_LOAD_FAILED = False


def _default_ce_model() -> str:
    """R33-D — single source of truth cho default CE model.

    Dùng chung giữa loader (line 38 trước R33) và trace label (line 145 trước R33)
    để trace luôn show actual loaded model, không drift.
    """
    return (os.getenv("CROSS_ENCODER_MODEL") or "").strip() or "BAAI/bge-reranker-base"


def cross_encoder_rerank_enabled() -> bool:
    return (os.getenv("CROSS_ENCODER_RERANK") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _load_cross_encoder():
    global _MODEL, _LOAD_FAILED
    if _LOAD_FAILED:
        return None
    if _MODEL is not None:
        return _MODEL
    # Round 33-D — Default rút xuống bge-reranker-base (278MB, ~2× faster CPU)
    # từ bge-reranker-v2-m3 (568MB). v2-m3 vẫn truy cập được qua env
    # CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3 nếu muốn quality tối đa.
    # Cold-load: base ~3-5s, v2-m3 ~25-50s lần đầu (model download trên CPU).
    mid = _default_ce_model()
    try:
        from sentence_transformers import CrossEncoder

        _MODEL = CrossEncoder(mid)
        logging.info("CrossEncoder rerank: đã tải %s", mid)
    except Exception as e:
        logging.warning("CrossEncoder rerank: không tải được model (%s): %s", mid, e)
        _LOAD_FAILED = True
        _MODEL = None
    return _MODEL


def preload_cross_encoder() -> bool:
    """R33-D — Eager-load CE model tại app startup để tránh cold-path 60s.

    Gọi từ main._app_lifespan. Trả về True nếu loaded, False nếu disabled/fail.
    Idempotent: nếu đã loaded thì noop.
    """
    if not cross_encoder_rerank_enabled():
        return False
    preload = (os.getenv("V2_CE_PRELOAD") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if not preload:
        return False
    model = _load_cross_encoder()
    return model is not None


def build_rerank_query(ctx: Dict[str, Any], title: Optional[str]) -> str:
    parts: List[str] = []
    if title and str(title).strip():
        parts.append(f"Query / phim neo: {str(title).strip()}")
    sig = ctx.get("behavior_signals") or {}
    kws = sig.get("top_liked_keywords") or []
    if kws:
        parts.append("Chủ đề / từ khoá gu: " + ", ".join(str(x) for x in kws[:22]))
    persona = ctx.get("persona") or {}
    tv = persona.get("taste_profile_vi") or ""
    if tv:
        parts.append(f"Gu (persona): {str(tv)[:520]}")
    sess = ctx.get("session_context") or {}
    mood = str(sess.get("mood") or "").strip()
    intent = str(sess.get("intent") or "").strip()
    if mood or intent:
        parts.append("Phiên: " + " | ".join(x for x in (mood, intent) if x))
    if not parts:
        return "Gợi ý phim chất lượng, đa dạng thể loại, phù hợp sở thích xem phim."
    return " ".join(parts)


def build_movie_document(item: Dict[str, Any]) -> str:
    meta = item.get("item_metadata") or {}
    syn = str(item.get("synopsis") or "")[:480]
    return (
        f"Title: {item.get('movie', '')}. "
        f"Genres: {meta.get('genres', '')}. "
        f"Keywords: {str(meta.get('keywords', ''))[:320]}. "
        f"Plot: {syn}"
    )


def _norm01(vals: List[float]) -> List[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [0.5] * len(vals)
    return [(x - lo) / (hi - lo) for x in vals]


def apply_cross_encoder_rerank(
    enriched_sorted: List[Dict[str, Any]],
    *,
    query_text: str,
    trace: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Rerank top CE_RERANK_INPUT_K theo blend(CE, ranking_score hiện tại), ghép lại với phần đuôi.
    """
    if not cross_encoder_rerank_enabled() or not enriched_sorted:
        if trace is not None:
            trace.setdefault("cross_encoder_rerank", {"enabled": False})
        return enriched_sorted

    model = _load_cross_encoder()
    if model is None:
        if trace is not None:
            trace["cross_encoder_rerank"] = {"enabled": True, "status": "model_unavailable"}
        return enriched_sorted

    try:
        inp_k = int(os.getenv("CE_RERANK_INPUT_K", "56") or 56)
    except ValueError:
        inp_k = 56
    inp_k = max(10, min(140, inp_k))
    try:
        blend = float(os.getenv("CE_RERANK_BLEND", "0.70") or 0.70)
    except ValueError:
        blend = 0.70
    blend = max(0.0, min(0.92, blend))
    try:
        bs = int(os.getenv("CE_BATCH", "20") or 20)
    except ValueError:
        bs = 20
    bs = max(4, min(64, bs))

    head = [dict(x) for x in enriched_sorted[:inp_k]]
    tail = [dict(x) for x in enriched_sorted[inp_k:]]
    pairs = [(query_text, build_movie_document(x)) for x in head]

    try:
        raw_scores = model.predict(pairs, batch_size=bs, show_progress_bar=False)
    except Exception as e:
        logging.warning("CrossEncoder predict lỗi: %s", e)
        if trace is not None:
            trace["cross_encoder_rerank"] = {"enabled": True, "status": "predict_failed", "error": str(e)}
        return enriched_sorted

    ce_list = [float(s) for s in raw_scores]
    rs = [float(x.get("ranking_score", 0.5) or 0.5) for x in head]
    n_ce = _norm01(ce_list)
    n_rs = _norm01(rs)
    mid = _default_ce_model()

    # R36-A — Honor canon protection: protected items (canon-injected wuxia
    # films) use gentler CE blend (default 0.30 thay vì 0.70). Lý do: BAAI/
    # bge-reranker-base train chủ yếu trên English. Phim Trung Quốc với
    # synopsis EN (do TMDB translate) thường mất context wuxia romance →
    # CE chấm thấp dù chủ đề đúng. Crouching Tiger 1.37→0.32 (-77%), HOFD
    # 1.35→0.15 (-89%) là evidence rõ ràng. Protected canon items deserve
    # rerank prior preservation.
    try:
        canon_blend = float(os.getenv("CE_RERANK_BLEND_CANON", "0.30") or 0.30)
    except ValueError:
        canon_blend = 0.30
    canon_blend = max(0.0, min(0.92, canon_blend))

    for i, it in enumerate(head):
        it["ranking_score_pre_cross_encoder"] = round(rs[i], 4)
        it["cross_encoder_score"] = round(ce_list[i], 4)
        # R36-A — sử dụng blend nhẹ hơn cho canon-protected items
        is_protected = bool(it.get("protected") or it.get("_protected_canon"))
        eff_blend = canon_blend if is_protected else blend
        comb = eff_blend * n_ce[i] + (1.0 - eff_blend) * n_rs[i]
        it["rerank_blend_score"] = round(comb, 4)
        it["ranking_score"] = round(max(0.02, min(0.9985, 0.10 + 0.90 * comb)), 4)
        if is_protected:
            it["_ce_blend_canon"] = True

    head.sort(key=lambda x: -float(x.get("rerank_blend_score", x.get("ranking_score", 0.0))))

    if trace is not None:
        trace["cross_encoder_rerank"] = {
            "enabled": True,
            "status": "ok",
            "model": mid,
            "input_k": inp_k,
            "blend_cross_encoder": round(blend, 4),
            "blend_ranking_prior": round(1.0 - blend, 4),
            "note_vi": "Recall (vector) rộng → cross-encoder chấm cặp (query, synopsis/metadata) → trộn với ranking trước đó.",
        }

    return head + tail
