"""
V2 LLM rerank (RankGPT-style).

Sau khi pipeline FAISS+axes+quality produce top-30 candidates, ta gửi 1 batch
call cho LLM yêu cầu rank lại theo archetype fit + reference_films overlap.

Trả về candidates được reorder, top_keep được nâng ranking_score; phần còn lại
giữ score gốc (vẫn nằm trong pool MMR).

Env: V2_LLM_RERANK=1 (off mặc định, cost ~600 tokens/request + 800ms).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


def enabled() -> bool:
    return (os.getenv("V2_LLM_RERANK") or "0").strip().lower() in ("1", "true", "yes", "on")


def _profile_brief(profile: Optional[Dict[str, Any]]) -> str:
    if not profile:
        return ""
    bits: List[str] = []
    arche = str(profile.get("archetype_class") or "").strip()
    if arche and arche != "mixed_eclectic":
        bits.append(f"archetype={arche}")
    for k, label in (("competence_axis", "competence"),
                     ("investigation_axis", "investigation"),
                     ("moral_complexity", "moral_complexity"),
                     ("realism_pref", "realism")):
        v = profile.get(k)
        if isinstance(v, (int, float)):
            bits.append(f"{label}={float(v):.2f}")
    refs = profile.get("reference_films") or []
    if refs:
        bits.append("ref_films=" + ", ".join(str(x) for x in refs[:6]))
    auts = profile.get("auteur_taste") or []
    if auts:
        bits.append("auteur_taste=" + ", ".join(str(x) for x in auts[:4]))
    avoid = profile.get("avoid_themes") or []
    if avoid:
        bits.append("avoid_themes=" + ", ".join(str(x) for x in avoid[:3]))
    sl = str(profile.get("summary_long") or "").strip()
    if sl:
        bits.append("summary=" + sl[:200])
    # 2026-06-14 — Lịch sử xem gần đây (top-8 theo recency decay) để LLM rerank
    # có thể bám hành vi thực tế: ưu tiên phim cùng director / theme với film
    # user vừa xem nhiều, tránh phim tương tự với film user đã bỏ giữa chừng.
    recent = profile.get("_recent_titles") or []
    if recent:
        bits.append("recent_watched=" + ", ".join(str(x) for x in recent[:8]))
    return " | ".join(bits)


def _trim(s: Any, n: int) -> str:
    s = str(s or "").strip().replace("\n", " ")
    if not s or s.lower() == "nan":
        return ""
    return s[:n]


_WARM_RE = re.compile(
    r"\b(ấm áp|am ap|cảm động|cam dong|nhẹ nhàng|nhe nhang|"
    r"ngọt ngào|ngot ngao|lãng mạn|lang man|tình cảm|tinh cam|"
    r"hài|hài hước|hai huoc|vui vẻ|vui ve|"
    r"warm|light|feel.?good|uplifting|heartwarming|romantic|"
    r"comedy|funny|wholesome|cozy|sweet|tender)\b",
    re.I,
)
_ANIMATION_RE = re.compile(r"hoạt\s*hình|hoat\s*hinh|\banimation\b|cartoon|anime|pixar|ghibli|disney", re.I)
_OSCAR_RE = re.compile(r"\boscar\b|academy\s*award|best.?picture|giải\s*oscar|giai\s*oscar", re.I)


def _build_rerank_prompt(query: str, profile_brief: str, candidates: List[Dict[str, Any]]) -> str:
    # Query mood overrides — khi user gõ rõ warm/animation/oscar, RULE thay đổi
    # để không bị profile (prestige_thriller) đẩy dark thriller lên top.
    is_warm = bool(_WARM_RE.search(query or ""))
    is_animation = bool(_ANIMATION_RE.search(query or ""))
    is_oscar = bool(_OSCAR_RE.search(query or ""))

    lines = [
        "Bạn rank phim theo độ HỢP với gu user — KHÔNG theo độ nổi tiếng / theo Korean-ness.",
        "Trả về JSON danh sách id phim từ TỐT NHẤT xuống tệ nhất theo archetype fit.",
        "",
        "QUY TẮC:",
    ]
    if is_warm:
        lines += [
            "★ QUERY MOOD: WARM/LIGHT/COMEDY/ROMANCE. Ưu tiên phim có tone ấm áp,",
            "  feel-good, uplifting, romantic, comedy, heartwarming. TUYỆT ĐỐI tránh",
            "  Mystic River, Clockwork Orange, Fight Club, dark thriller, violence,",
            "  bleak/grim/tragic. Profile thriller-bias bị OVERRIDE bởi query mood.",
            "1. Phim có aug_mood/themes thuộc warm/witty/hopeful/tender/feel-good → cao điểm.",
            "2. Phim dark/violent/morally-bleak → THẤP điểm, dù LLM-recurring trong pool.",
        ]
    elif is_animation:
        lines += [
            "★ QUERY GENRE: ANIMATION. Phim phải là HOẠT HÌNH (2D/3D/CGI/stop-motion).",
            "  Bỏ qua mọi phim live-action dù thriller-fit profile.",
            "1. Pixar/Disney/Ghibli/DreamWorks/Laika → cao điểm.",
            "2. Live-action thriller/drama → THẤP điểm.",
        ]
    elif is_oscar:
        lines += [
            "★ QUERY: OSCAR/Academy Award winners. Ưu tiên Best Picture winners hoặc",
            "  acclaimed nominees (Schindler's List, Godfather, Parasite, Spotlight,",
            "  Moonlight, Argo, Birdman, 12 Years a Slave, Shape of Water, Imitation Game).",
            "1. Bỏ qua action junk / random high-vote films (Putin/Awake/Activated Memory).",
        ]
    else:
        lines += [
            "1. Match theo archetype_class + competence/investigation axis: prestige_thriller user",
            "   ưu tiên investigation/heist/strategic-tension, KHÔNG ưu tiên healing/grief/romance.",
            "2. Phim có director/style trùng auteur_taste hoặc reference_films → cao điểm.",
            "3. Phim healing-drama / sentimental k-drama / fantasy-action → thấp điểm với prestige_thriller user.",
            "4. KHÔNG mention 'Korean' / 'Hàn Quốc' như tiêu chí — toàn pool đã là Hàn rồi.",
        ]
    lines += [
        "",
        f"USER GU: {profile_brief}",
        f"TRUY VẤN: {query}",
        "",
        "CANDIDATES (rank theo fit, KHÔNG theo thứ tự liệt kê):",
    ]
    for c in candidates:
        bits = [f"id={c.get('_idx')}: {c.get('movie', '')}"]
        if c.get("year"):
            bits[0] += f" ({c['year']})"
        g = _trim(c.get("genres"), 60)
        if g: bits.append(f"  genres: {g}")
        d = _trim(c.get("director"), 60)
        if d: bits.append(f"  director: {d}")
        th = _trim(c.get("aug_themes"), 100)
        if th: bits.append(f"  themes: {th}")
        md = _trim(c.get("aug_mood"), 60)
        if md: bits.append(f"  mood: {md}")
        plot = _trim(c.get("synopsis"), 130)
        if plot: bits.append(f"  plot: {plot}")
        lines.append("\n".join(bits))
    lines += [
        "",
        "Trả về JSON đúng format (KHÔNG giải thích, KHÔNG markdown):",
        '{"ranked_ids": [id_best, id_2nd, ..., id_worst]}',
        "Phải bao gồm TẤT CẢ id ở trên, không thêm id mới, không bỏ id nào.",
    ]
    return "\n".join(lines)


def _parse_ranked_ids(raw: str, valid_ids: List[int]) -> List[int]:
    if not raw:
        return []
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    valid_set = set(valid_ids)
    try:
        data = json.loads(s)
        ids = data.get("ranked_ids") if isinstance(data, dict) else None
        if isinstance(ids, list):
            out = []
            seen = set()
            for x in ids:
                try:
                    i = int(x)
                except (TypeError, ValueError):
                    continue
                if i in valid_set and i not in seen:
                    out.append(i)
                    seen.add(i)
            return out
    except Exception:
        pass
    # Fallback regex
    out = []
    seen = set()
    for m in re.finditer(r"\b(\d+)\b", s):
        try:
            i = int(m.group(1))
        except ValueError:
            continue
        if i in valid_set and i not in seen:
            out.append(i)
            seen.add(i)
    return out


def _rerank_impl(
    *,
    query: str,
    candidates: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    pool_size: int,
    top_keep: int,
    boost: float,
    timeout: float,
    max_tokens: int,
    breakdown: Dict[str, float],
    trace_breakdown: bool,
) -> Tuple[List[Dict[str, Any]], int]:
    """R33-E — Core rerank body. Wrapped trong wallclock-bounded executor.

    breakdown dict updated in-place with prep_ms / llm_ms / parse_ms / boost_ms
    nếu trace_breakdown=True. Caller responsible for outer hardcap.
    """
    import time as _t

    # ---- prep ----
    _p0 = _t.time()
    sorted_pool = sorted(candidates, key=lambda x: -float(x.get("ranking_score", 0.0)))
    pool = sorted_pool[:pool_size]
    if len(pool) < 3:
        return candidates, 0
    for i, c in enumerate(pool):
        c["_idx"] = i

    # R33-E — Hydrate ONLY pool titles (not whole 36k df). Previous full-df
    # tmap construction was ~3-6s per request, dominating wallclock.
    if movies_df is not None and "title" in movies_df.columns:
        cols = [c for c in ("aug_themes", "aug_mood", "director")
                if c in movies_df.columns]
        if cols:
            try:
                pool_titles_lower = {str(c.get("movie") or "").lower(): c for c in pool}
                if pool_titles_lower:
                    titles_series = movies_df["title"].astype(str).str.lower()
                    mask = titles_series.isin(pool_titles_lower.keys())
                    subset = movies_df.loc[mask, ["title"] + cols]
                    for _, row in subset.iterrows():
                        c = pool_titles_lower.get(str(row["title"]).lower())
                        if c is None:
                            continue
                        for col in cols:
                            if not c.get(col):
                                v = row[col]
                                if v is not None and str(v).strip() and str(v).strip().lower() != "nan":
                                    c[col] = v
            except Exception as _hye:
                log.debug("v2_llm_rerank hydrate fail: %s", _hye)

    profile_brief = _profile_brief(profile)
    prompt = _build_rerank_prompt(query, profile_brief, pool)
    if trace_breakdown:
        breakdown["prep_ms"] = round((_t.time() - _p0) * 1000.0, 1)

    # ---- llm ----
    _l0 = _t.time()
    try:
        from backend.conversational_search import _call_llm
        raw = _call_llm(prompt, "v2_llm_rerank",
                        timeout=timeout, max_tokens=max_tokens, max_retries=0)
    except Exception as e:
        log.warning("v2_llm_rerank call fail: %s", e)
        return candidates, 0
    if trace_breakdown:
        breakdown["llm_ms"] = round((_t.time() - _l0) * 1000.0, 1)

    # ---- parse ----
    _pa0 = _t.time()
    ranked_ids = _parse_ranked_ids(raw, [c["_idx"] for c in pool])
    if trace_breakdown:
        breakdown["parse_ms"] = round((_t.time() - _pa0) * 1000.0, 1)
    if not ranked_ids:
        log.warning("v2_llm_rerank: parse fail or empty — raw=%s", (raw or "")[:120])
        return candidates, 0

    # ---- boost apply ----
    _b0 = _t.time()
    by_idx = {c["_idx"]: c for c in pool}
    for rank, idx in enumerate(ranked_ids[:top_keep]):
        c = by_idx.get(idx)
        if c is None:
            continue
        decay = max(0.0, 1.0 - rank / max(1, top_keep - 1))
        c["llm_rerank_rank"] = rank + 1
        base = float(c.get("ranking_score", 0.5) or 0.5)
        c["ranking_score"] = round(base + boost * decay, 4)
    for c in pool:
        c.pop("_idx", None)
    if trace_breakdown:
        breakdown["boost_ms"] = round((_t.time() - _b0) * 1000.0, 1)

    log.info("v2_llm_rerank: applied to %d/%d candidates (top_keep=%d)",
             len(ranked_ids), len(pool), top_keep)
    return candidates, len(ranked_ids)


def rerank_with_llm(
    *,
    query: str,
    candidates: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    movies_df: Any = None,
    pool_size: int = 30,
    top_keep: int = 15,
    boost: float = 0.15,
    timeout: float = 8.0,
    max_tokens: int = 1000,
    trace: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """In-place reorder. Trả về (new_list, n_ranked).

    R33-E: TOÀN BỘ rerank logic (prep + LLM + parse + boost) wrapped trong
    single ThreadPoolExecutor với outer wallclock hardcap. Trước R33, hardcap
    chỉ bound LLM HTTP — prompt build + parse + boost ngoài bound khiến tổng
    wallclock vượt cap (13.6s vs 10s cap).
    """
    if not enabled() or not candidates:
        return candidates, 0
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return candidates, 0

    # R33-E — defaults retightened: 10s → 6s (3-sigma over warm Groq llama-3.3
    # ~2-3s; cold ~5-6s). Rollback: V2_LLM_RERANK_HARDCAP_SEC=10.
    import concurrent.futures as _cf
    import time as _t
    _hardcap_on = (os.getenv("V2_LLM_RERANK_HARDCAP") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    try:
        hard_cap = float(os.getenv("V2_LLM_RERANK_HARDCAP_SEC") or "6.0")
    except ValueError:
        hard_cap = 6.0
    _trace_bd = (os.getenv("V2_LLM_RERANK_TRACE_BREAKDOWN") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    breakdown: Dict[str, float] = {}
    _w0 = _t.time()

    if not _hardcap_on:
        result = _rerank_impl(
            query=query, candidates=candidates, profile=profile,
            movies_df=movies_df, pool_size=pool_size, top_keep=top_keep,
            boost=boost, timeout=timeout, max_tokens=max_tokens,
            breakdown=breakdown, trace_breakdown=_trace_bd,
        )
    else:
        try:
            with _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="v2rerank") as _ex:
                _fut = _ex.submit(
                    _rerank_impl,
                    query=query, candidates=candidates, profile=profile,
                    movies_df=movies_df, pool_size=pool_size, top_keep=top_keep,
                    boost=boost, timeout=timeout, max_tokens=max_tokens,
                    breakdown=breakdown, trace_breakdown=_trace_bd,
                )
                try:
                    result = _fut.result(timeout=hard_cap)
                except _cf.TimeoutError:
                    log.warning("v2_llm_rerank wallclock hardcap %.1fs exceeded — abort", hard_cap)
                    _fut.cancel()
                    if trace is not None:
                        trace["llm_rerank_breakdown"] = {
                            **breakdown,
                            "wallclock_ms": round((_t.time() - _w0) * 1000.0, 1),
                            "status": "hardcap_exceeded",
                            "hardcap_sec": hard_cap,
                        }
                    return candidates, 0
        except Exception as e:
            log.warning("v2_llm_rerank executor fail: %s", e)
            return candidates, 0

    if trace is not None and _trace_bd:
        trace["llm_rerank_breakdown"] = {
            **breakdown,
            "wallclock_ms": round((_t.time() - _w0) * 1000.0, 1),
            "status": "ok",
            "hardcap_sec": hard_cap,
        }

    return result
