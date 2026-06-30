"""
Conversational Search — biến câu hỏi tự nhiên của user thành RecommendationRequest có cấu trúc,
rồi sau khi có kết quả, sinh thêm 3 gợi ý refinement để user click tiếp (Perplexity-style).

Khác với generative_recommendation.py (LLM xếp/giải thích phim đã retrieve):
- extract_intent: LLM đọc query thô → JSON intent (mood, genres, era, similar_to, exclude...)
- suggest_refinements: LLM đọc query + tóm tắt kết quả → 3 câu refine ngắn
"""

from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from backend.generative_recommendation import _openai_chat_completion, _parse_json_from_text


_INTENT_SYSTEM = (
    "Bạn là bộ phân tích ý định xem phim. "
    "Đọc câu hỏi của người dùng (tiếng Việt hoặc Anh) và trả về JSON đúng schema, không markdown."
)


def _intent_prompt(
    query: str,
    history: List[Dict[str, str]],
    refinement: Optional[str],
    behavior_summary: Optional[str] = None,
    seed_vibes: Optional[List[str]] = None,
    session_state_text: Optional[str] = None,
) -> str:
    hist_text = ""
    if history:
        lines = []
        for turn in history[-4:]:
            role = turn.get("role", "user")
            content = str(turn.get("content") or "").strip()
            if content:
                lines.append(f"- {role}: {content}")
        if lines:
            hist_text = "\nHội thoại gần đây:\n" + "\n".join(lines)

    refine_text = f"\nTinh chỉnh mới nhất: {refinement}" if refinement else ""
    # Round 9 — đánh dấu behavior_summary là CONTEXT ONLY, không ghi đè mood
    # của query. Tránh: query "phim giải trí cuối tuần" + profile dark-cerebral
    # → LLM hallucinate mood="dark" (Limits of Control/Clockwork Orange leo top).
    behavior_text = (
        f"\nGu user (CONTEXT — chỉ dùng khi query mơ hồ, KHÔNG override mood/tone "
        f"đã rõ trong query): {behavior_summary}"
        if behavior_summary
        else ""
    )
    # Round 25-A — pre-seed regex-grounded vibes vào prompt để LLM expand từ
    # seed thay vì invent tự do (HyDE-Rethink anti-hallucination + ViHallu VN
    # grounding). Post-LLM validator strip vibe không có evidence.
    seed_text = (
        f"\nSEED_VIBES (đã regex-extract từ query — LLM CHỈ expand semantic-related"
        f" từ seed này, KHÔNG invent token ngoài chủ đề query): {seed_vibes}"
        if seed_vibes
        else ""
    )
    # Round 25-C — multi-turn session state (separate from behavior_summary).
    # Block CHÍNH NÓ đã có label "[SESSION STATE — context only ...]" + rules.
    session_text = f"\n{session_state_text}" if session_state_text else ""

    return f"""Hiểu yêu cầu xem phim, trả JSON đúng schema (không markdown):

{{
  "positive_themes": [string],
  "negative_themes": [string],
  "mood": string|null,
  "era": string|null,
  "similar_to": string|null,
  "themes": [string],            // theme cụ thể: reality, dream, memory, time, identity, time-loop, simulation, paradox, twist, heist, revenge, survival ...
  "narrative_devices": [string], // nonlinear, twist_ending, unreliable_narrator, multi_timeline, dream_within_dream, mind_palace
  "complexity_target": string|null,  // "easy" | "medium" | "hard" — user muốn mức độ phức tạp cốt truyện
  "hard_filters": {{
    "exclude_genres": [string],
    "include_genres": [string],
    "min_year": int|null,
    "max_year": int|null,
    "include_cast": [string],
    "prefer_languages": [string]
  }},
  "search_phrase": string,
  "vibe_pool": [string],          // 8-15 VN/EN vibe/mood/style descriptors mô tả CẢM GIÁC reason phải bám. Trộn từ TẤT CẢ axis của query.
  "anti_vibe_pool": [string]      // 4-10 descriptor reason CẤM dùng vì xung đột với query (vd query "võ thuật" → cấm "ngọt ngào/saccharine")
}}

Quy tắc:
- Thiếu thông tin → mảng rỗng / null. Đừng bịa.
- "search_phrase" BẮT BUỘC, tiếng Anh ngắn, GIỮ NGUYÊN mood/tone của query gốc. Gu user CHỈ bổ sung khi query mơ hồ.
- QUERY > PROFILE: nếu query có signal mood explicit (vui vẻ/giải trí/cuối tuần/nhẹ nhàng/lãng mạn HOẶC u ám/đen tối/tâm lý nặng/kinh dị), set "mood" theo query, TUYỆT ĐỐI không lấy mood ngược dấu từ gu user. Vd query "phim giải trí cuối tuần" + gu user "dark cerebral" → mood="light"/"fun", KHÔNG phải "dark".
- KHÔNG fill "hard_filters.prefer_languages" trừ khi CURRENT turn của user nhắc tên QUỐC GIA (hàn/nhật/trung/mỹ/pháp...) hoặc tên đạo diễn (kurosawa/nolan/wong kar-wai...). Lịch sử hội thoại chỉ để hiểu ngữ cảnh — TUYỆT ĐỐI KHÔNG copy ngôn ngữ/quốc gia từ turn cũ sang turn hiện tại. Vd turn cũ "phim Hàn Quốc", turn mới "Phim hành động lãng mạn" → prefer_languages=[] (KHÔNG kế thừa ko).
- KHÔNG bịa "themes" từ gu user. Chỉ extract theme từ TEXT của current turn.
- similar_to chỉ điền khi user nhắc tên phim.
- Khi user nói "dễ hiểu hơn X" / "easier than X": similar_to=X, complexity_target="easy", themes giữ theme của X nhưng KHÔNG copy plot device phức tạp.
- "mind-bending" / "đánh đố trí óc" → themes += ["reality","dream","memory","time"]; include_genres += ["Science Fiction","Mystery","Thriller"].
- Khi user nói "tránh", "đừng", "không thích" → đẩy vào negative_themes + exclude_genres tương ứng.

QUAN TRỌNG — vibe_pool + anti_vibe_pool:
- vibe_pool TRỘN từ TẤT CẢ axis của query. Vd query "phim hành động lãng mạn" → ["hành động","kinetic","võ thuật","intense","chemistry","lãng mạn","ấm áp","dí dỏm"]. Query "võ thuật cổ điển bi kịch" → ["võ thuật","kungfu","cổ trang","epic","bi kịch","tragic","melancholic","poetic"]. Query "anime ấm áp tình bạn" → ["wholesome","heartwarming","friendship","tình bạn","ấm áp","slice-of-life","tươi sáng"].
- TRỘN VN + EN — VN cho user-facing reason, EN cho LLM semantic. Output 8-15 token tổng cộng.
- KHÔNG dùng class taxonomy. Sinh theo CHÍNH NỘI DUNG query.
- anti_vibe_pool: descriptor reason CẤM dùng vì rõ ràng xung đột query. Vd query "võ thuật" → ["saccharine","ngọt ngào","whimsical","wholesome"]. Query "nhẹ nhàng" → ["bạo lực","graphic","brutal","nihilistic"]. Query KHÔNG có dấu hiệu rõ → trả [].

Query: {query}{behavior_text}{session_text}{seed_text}{hist_text}{refine_text}

Chỉ JSON."""


def _default_intent(query: str) -> Dict[str, Any]:
    return {
        "themes": [],
        "narrative_devices": [],
        "complexity_target": None,
        "intent_axes": {
            "theme": [],          # ['reality','dream','memory','time','mind_bending', ...]
            "genre": [],          # ['Science Fiction','Mystery','Thriller', ...]
            "complexity": None,   # 'easy' | 'medium' | 'hard'
        },
        "positive_themes": [],
        "negative_themes": [],
        "mood": None,
        "era": None,
        "similar_to": None,
        "hard_filters": {
            "exclude_genres": [],
            "include_genres": [],
            "min_year": None,
            "max_year": None,
            "include_cast": [],
            "prefer_languages": [],
        },
        "search_phrase": query.strip(),
    }


def _call_llm(
    prompt: str,
    log_tag: str,
    *,
    timeout: float = 5.0,
    max_tokens: int = 300,
    max_retries: int = 0,
) -> str:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return ""
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    try:
        return _openai_chat_completion(
            prompt,
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            log_tag=log_tag,
            max_retries=max_retries,
        )
    except Exception as e:
        logging.warning("%s: %s", log_tag, e)
        return ""

"""phase 1"""
def extract_intent(
    query: str,
    *,
    history: Optional[List[Dict[str, str]]] = None,
    refinement: Optional[str] = None,
    behavior_summary: Optional[str] = None,
    session_state_text: Optional[str] = None,
) -> Dict[str, Any]:
    query = (query or "").strip()
    if not query and not refinement:
        return _default_intent("")


    try:
        from backend import intent_cache as _ic
        _bs_combined = behavior_summary or ""
        if session_state_text:
            _bs_combined = (_bs_combined + "\n" + session_state_text).strip()
        _cache_key = _ic.make_key(
            query,
            refinement=refinement,
            behavior_summary=_bs_combined or None,
            history=history,
        )
        cached = _ic.get(_cache_key)
        if cached is not None:
            return cached
    except Exception as _e:
        _cache_key = None
        logging.warning("intent_cache lookup fail: %s", _e)


    _seeding_on = (os.getenv("V2_VIBE_SEEDING") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    _bridge_vocab: List[str] = []
    _seed_vibes: List[str] = []
    if _seeding_on:
        _bridge_vocab = _compute_bridge_vocab(query, refinement)
        _seed_vibes = _compute_seed_vibes(query, refinement, cap=8)

    prompt = _intent_prompt(
        query, history or [], refinement, behavior_summary,
        seed_vibes=_seed_vibes if _seeding_on else None,
        session_state_text=session_state_text,
    )
    raw = _call_llm(prompt, "conversational_intent")
    if not raw:
        base = _default_intent(query or refinement or "")
        _enrich_intent_heuristics(base, query, refinement)
        return base

    parsed = _parse_json_from_text(raw)
    if not isinstance(parsed, dict):
        base = _default_intent(query or refinement or "")
        _enrich_intent_heuristics(base, query, refinement)
        return base

    # Merge với default để chắc chắn đủ keys
    base = _default_intent(query or refinement or "")
    for k in ("positive_themes", "negative_themes"):
        v = parsed.get(k)
        if isinstance(v, list):
            base[k] = [str(x).strip() for x in v if str(x).strip()]
    for k in ("mood", "era", "similar_to"):
        v = parsed.get(k)
        if v is not None and str(v).strip().lower() not in ("null", "none", ""):
            base[k] = str(v).strip()
    sp = parsed.get("search_phrase")
    if isinstance(sp, str) and sp.strip():
        base["search_phrase"] = sp.strip()

    hf = parsed.get("hard_filters")
    if isinstance(hf, dict):
        for k in ("exclude_genres", "include_genres", "include_cast", "prefer_languages"):
            v = hf.get(k)
            if isinstance(v, list):
                base["hard_filters"][k] = [str(x).strip() for x in v if str(x).strip()]
        for k in ("min_year", "max_year"):
            v = hf.get(k)
            try:
                if v is not None:
                    base["hard_filters"][k] = int(v)
            except (TypeError, ValueError):
                pass

    for k in ("themes", "narrative_devices"):
        v = parsed.get(k)
        if isinstance(v, list):
            base[k] = [str(x).strip().lower() for x in v if str(x).strip()]

    ct = parsed.get("complexity_target")
    if isinstance(ct, str) and ct.strip().lower() in ("easy", "medium", "hard"):
        base["complexity_target"] = ct.strip().lower()

    # Round 23 — Query-derived vibe pool. LLM sinh per-query vibe descriptors
    # tránh dependency vào class taxonomy hardcode. Pool sẽ override class
    # allowed_dims downstream (llmrec_reasons._compute_reason_dimensions).
    for k in ("vibe_pool", "anti_vibe_pool"):
        v = parsed.get(k)
        if isinstance(v, list):
            seen: set = set()
            cleaned: List[str] = []
            cap = 18 if k == "vibe_pool" else 12
            for x in v:
                s = str(x or "").strip().strip(".,;:!?\"'")
                sl = s.lower()
                if not s or sl in seen or len(s) > 40:
                    continue
                seen.add(sl)
                cleaned.append(s)
                if len(cleaned) >= cap:
                    break
            base[k] = cleaned
        else:
            base[k] = []

    # Round 25-A — post-LLM vibe evidence validation. Strip tokens không có
    # evidence trong query / bridge_vocab. Backstop `_enrich_intent_heuristics`
    # sẽ refill bridge tokens nếu vibe_pool rỗng sau strip.
    if _seeding_on and base.get("vibe_pool"):
        kept, stripped_vibes = _validate_vibe_evidence(
            base["vibe_pool"], query, refinement, _bridge_vocab,
        )
        if stripped_vibes:
            base["_vibe_strip_count"] = len(stripped_vibes)
            base["_vibe_stripped"] = stripped_vibes[:8]
            logging.info(
                "vibe_evidence_strip n=%d sample=%s",
                len(stripped_vibes), stripped_vibes[:5],
            )
        base["vibe_pool"] = kept
        if _seed_vibes:
            base["_vibe_seeds"] = _seed_vibes

    _enrich_intent_heuristics(base, query, refinement)
    # Lưu vào cache sau khi đã enrich đầy đủ (caller dùng trực tiếp).
    if _cache_key:
        try:
            from backend import intent_cache as _ic
            _ic.put(_cache_key, base)
        except Exception as _e:
            logging.warning("intent_cache put fail: %s", _e)
    return base


# Map từ khoá → theme cụ thể (cả VN + EN). Dùng để bù khi LLM thiếu.
_THEME_KEYWORDS: Dict[str, List[str]] = {
    "reality": [
        "reality", "virtual", "simulation", "matrix", "ảo", "thực tại", "ảo giác",
        "không gian giả", "lập trình ý thức", "thế giới mô phỏng",
    ],
    "dream": [
        "dream", "lucid", "nightmare", "subconscious", "giấc mơ", "mơ", "tiềm thức",
        "trong mơ", "trong giấc mơ", "vô thức",
    ],
    "memory": [
        "memory", "amnesia", "remember", "forget", "trí nhớ", "ký ức", "mất trí nhớ",
        "quên", "ghi nhớ", "hồi tưởng",
    ],
    "time": [
        "time loop", "time travel", "rewind", "vòng lặp thời gian", "du hành thời gian",
        "quay ngược thời gian", "thời gian", "lặp lại",
    ],
    "identity": [
        "identity", "doppelganger", "split personality", "danh tính", "nhân cách",
        "đa nhân cách", "nhân vật song trùng",
    ],
    "mind_bending": [
        "mind-bend", "mind bend", "mindbender", "đánh đố", "đảo lộn tư duy",
        "hack não", "trí óc", "khó hiểu", "phức tạp tư duy", "rối não",
    ],
    "twist": ["twist", "plot twist", "shocking ending", "cú twist", "bất ngờ cuối phim"],
    "heist": ["heist", "robbery", "đánh cướp", "trộm cắp tinh vi", "ăn cắp"],
}

_COMPLEXITY_EASY_HINTS: List[str] = [
    "dễ hiểu", "dễ xem", "đơn giản", "không quá phức tạp", "không quá rối",
    "không quá nặng", "không cần suy nghĩ nhiều", "nhẹ đầu",
    "easier", "easy to follow", "simple", "accessible", "mainstream", "less complex",
    "không khó hiểu",
    "ngắn hơn", "ngắn gọn", "đỡ dài", "shorter",
    "nhẹ hơn", "nhẹ nhàng hơn", "đỡ nặng", "less heavy", "lighter",
]
_COMPLEXITY_HARD_HINTS: List[str] = [
    "phức tạp", "rối não", "khó hiểu", "nặng đầu", "đậm chất triết",
    "complex", "intricate", "challenging", "cerebral",
]


_VIBE_HEURISTIC_BRIDGE: List[Tuple[re.Pattern, List[str]]] = [
    # Round 23 — backstop khi LLM không sinh vibe_pool. Bridge VN→VN+EN vocab.
    # Generic — match keyword bất kỳ trong query rồi extend pool.
    (re.compile(r"\bhành động\b|\baction\b|\bvõ thuật\b|\bkungfu\b|\bkung fu\b", re.I),
     ["hành động", "kinetic", "intense", "tense", "võ thuật", "fast-paced", "thrilling"]),
    (re.compile(r"\blãng mạn\b|\btình cảm\b|\bromance\b|\bromantic\b|\btình yêu\b", re.I),
     ["lãng mạn", "tình yêu", "chemistry", "ấm áp", "ngọt ngào", "dịu dàng", "tender"]),
    (re.compile(r"\bhài\b|\bhài hước\b|\bvui\b|\bcomedy\b|\bfunny\b", re.I),
     ["hài hước", "vui nhộn", "dí dỏm", "tươi sáng", "playful", "witty", "lighthearted"]),
    (re.compile(r"\bkinh dị\b|\bhorror\b|\bma\b|\bquỷ\b|\bám ảnh\b", re.I),
     ["kinh dị", "rợn người", "ám ảnh", "creepy", "haunting", "macabre"]),
    (re.compile(r"\bthriller\b|\bcăng thẳng\b|\bhồi hộp\b|\bgiật gân\b", re.I),
     ["thriller", "căng thẳng", "hồi hộp", "suspenseful", "tense", "edge-of-seat"]),
    (re.compile(r"\bbí ẩn\b|\btrinh thám\b|\bmystery\b|\bdetective\b", re.I),
     ["bí ẩn", "trinh thám", "puzzle", "mystery", "intrigue"]),
    (re.compile(r"\bsci-fi\b|\bkhoa học viễn tưởng\b|\bviễn tưởng\b|\bcyberpunk\b", re.I),
     ["sci-fi", "futuristic", "khoa học viễn tưởng", "cyberpunk", "high-concept"]),
    (re.compile(r"\bphép thuật\b|\bfantasy\b|\bma thuật\b|\bsiêu nhiên\b", re.I),
     ["fantasy", "phép thuật", "magical", "mythic", "enchanted"]),
    (re.compile(r"\bphiêu lưu\b|\badventure\b|\bhành trình\b|\bquest\b", re.I),
     ["phiêu lưu", "adventure", "epic", "journey", "exploration"]),
    (re.compile(r"\bhoạt hình\b|\banime\b|\banimation\b|\bcartoon\b|\bpixar\b|\bghibli\b|\bdisney\b", re.I),
     ["hoạt hình", "animation", "imaginative", "playful", "wholesome"]),
    (re.compile(r"\bchiến tranh\b|\bwar\b|\btrận chiến\b|\bbattle\b", re.I),
     ["chiến tranh", "war", "battle", "intense", "harrowing", "epic"]),
    (re.compile(r"\bcổ trang\b|\bcổ điển\b|\bclassic\b|\bperiod\b|\blịch sử\b", re.I),
     ["cổ trang", "period", "epic", "classical", "stately"]),
    (re.compile(r"\bbi kịch\b|\btragic\b|\btragedy\b|\bxúc động\b|\bcảm động\b", re.I),
     ["bi kịch", "tragic", "melancholic", "poignant", "xúc động", "emotional"]),
    (re.compile(r"\bấm áp\b|\bdễ thương\b|\bfeel.?good\b|\bwarm\b|\bwholesome\b", re.I),
     ["ấm áp", "heartwarming", "wholesome", "feel-good", "tender", "warm"]),
    (re.compile(r"\bu ám\b|\btối tăm\b|\bđen tối\b|\bdark\b|\bbleak\b|\bnoir\b", re.I),
     ["dark", "u ám", "tăm tối", "bleak", "moody", "atmospheric"]),
    (re.compile(r"\bnhẹ nhàng\b|\blight\b|\beasy.?watch\b|\bbreezy\b", re.I),
     ["nhẹ nhàng", "lighthearted", "breezy", "easy-watch", "gentle"]),
    (re.compile(r"\btâm lý\b|\bdrama\b|\bdrama nặng\b|\bnhân văn\b", re.I),
     ["tâm lý", "drama", "character-driven", "contemplative", "intimate"]),
    (re.compile(r"\bcổ điển\b|\bkinh điển\b|\biconic\b|\btimeless\b", re.I),
     ["classic", "iconic", "timeless", "canonical"]),
    (re.compile(r"\btình bạn\b|\bfriendship\b|\bbạn bè\b", re.I),
     ["friendship", "tình bạn", "bonding", "camaraderie"]),
    (re.compile(r"\bsuper.?hero\b|\bsiêu anh hùng\b|\bmarvel\b|\bdc\b", re.I),
     ["superhero", "action-packed", "spectacle", "epic"]),
    (re.compile(r"\bheist\b|\bcướp\b|\btrộm\b", re.I),
     ["heist", "ensemble", "clever", "stylish", "cool"]),
    (re.compile(r"\bnoir\b|\bneo-noir\b|\bhardboiled\b", re.I),
     ["noir", "atmospheric", "moody", "stylish", "shadowy"]),
]


def _heuristic_vibe_pool(query: str, refinement: Optional[str]) -> List[str]:
    """Round 23 — Regex bridge fallback khi LLM vibe_pool rỗng. Generic.

    Match từ khoá trong query → extend pool với cluster vocab tương ứng.
    Cover ~22 cluster (action, romance, comedy, horror, sci-fi, fantasy,
    adventure, animation, war, period, tragedy, warm, dark, light, drama,
    classic, friendship, superhero, heist, noir, ...). Cap 18 tokens.
    """
    text = " ".join(filter(None, [str(query or ""), str(refinement or "")]))
    if not text.strip():
        return []
    out: List[str] = []
    seen: set = set()
    for pat, vocab in _VIBE_HEURISTIC_BRIDGE:
        if not pat.search(text):
            continue
        for v in vocab:
            vl = v.lower()
            if vl in seen:
                continue
            seen.add(vl)
            out.append(v)
            if len(out) >= 18:
                return out
    return out


def _strip_accents(s: str) -> str:
    """Normalize Vietnamese diacritics for accent-aware substring check."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(s or ""))
        if unicodedata.category(c) != "Mn"
    )


def _compute_bridge_vocab(query: str, refinement: Optional[str]) -> List[str]:
    """Round 25-A — full bridge vocab từ TẤT CẢ matched clusters.

    Khác `_heuristic_vibe_pool` (cap 18): không cap, dùng cho evidence
    validation. Mọi token EN/VN trong cluster matched → valid expansion
    của seed grounded vào query.
    """
    text = " ".join(filter(None, [str(query or ""), str(refinement or "")]))
    if not text.strip():
        return []
    out: List[str] = []
    seen: set = set()
    for pat, vocab in _VIBE_HEURISTIC_BRIDGE:
        if not pat.search(text):
            continue
        for v in vocab:
            vl = v.lower()
            if vl in seen:
                continue
            seen.add(vl)
            out.append(v)
    return out


def _compute_seed_vibes(
    query: str, refinement: Optional[str], cap: int = 8
) -> List[str]:
    """Round 25-A — seed vibes cho LLM prompt (cap để giữ prompt gọn).

    Subset của `_compute_bridge_vocab` — chọn đa dạng cluster (1 token đầu
    mỗi cluster matched) để LLM thấy bức tranh đa axis của query.
    """
    text = " ".join(filter(None, [str(query or ""), str(refinement or "")]))
    if not text.strip():
        return []
    out: List[str] = []
    seen: set = set()
    # First pass: 1 token đầu (VN-preferred) per cluster để đại diện đủ axis
    for pat, vocab in _VIBE_HEURISTIC_BRIDGE:
        if not pat.search(text):
            continue
        for v in vocab:
            vl = v.lower()
            if vl in seen:
                continue
            seen.add(vl)
            out.append(v)
            if len(out) >= cap:
                return out
            break  # next cluster
    # Second pass: fill remaining slots với token thứ 2+ của các cluster matched
    if len(out) < cap:
        for pat, vocab in _VIBE_HEURISTIC_BRIDGE:
            if not pat.search(text):
                continue
            for v in vocab:
                vl = v.lower()
                if vl in seen:
                    continue
                seen.add(vl)
                out.append(v)
                if len(out) >= cap:
                    return out
    return out


def _validate_vibe_evidence(
    vibes: List[str],
    query: str,
    refinement: Optional[str],
    bridge_vocab: List[str],
) -> Tuple[List[str], List[str]]:
    """Round 25-A — strip vibe tokens không có evidence.

    Vibe được giữ nếu:
    - substring (accent-aware, case-insensitive) của query/refinement, HOẶC
    - nằm trong bridge_vocab (matched cluster vocab — valid expansion).

    Ngược lại — LLM hallucinate ngoài chủ đề → strip.

    Returns (kept, stripped).
    """
    text = " ".join(filter(None, [str(query or ""), str(refinement or "")])).lower()
    text_stripped = _strip_accents(text)
    bridge_lower = {str(b).lower() for b in (bridge_vocab or [])}
    bridge_stripped = {_strip_accents(str(b).lower()) for b in (bridge_vocab or [])}
    kept: List[str] = []
    stripped: List[str] = []
    for v in vibes or []:
        vl = str(v or "").strip().lower()
        if not vl:
            continue
        vl_stripped = _strip_accents(vl)
        if vl in text or (vl_stripped and vl_stripped in text_stripped):
            kept.append(v)
            continue
        if vl in bridge_lower or vl_stripped in bridge_stripped:
            kept.append(v)
            continue
        stripped.append(v)
    return kept, stripped


def _enrich_intent_heuristics(
    intent: Dict[str, Any], query: str, refinement: Optional[str]
) -> None:
    """Bù theme/complexity từ raw text khi LLM trả thiếu — không ghi đè giá trị LLM đã có."""
    text = " ".join(filter(None, [str(query or ""), str(refinement or "")])).lower()
    if not text:
        return

    # Round 23 — Backstop vibe_pool nếu LLM trả rỗng (rate-limit/parse-fail).
    # Đảm bảo downstream luôn có pool query-derived dù LLM không tham gia.
    if not intent.get("vibe_pool"):
        h = _heuristic_vibe_pool(query, refinement)
        if h:
            intent["vibe_pool"] = h

    themes = set(intent.get("themes") or [])
    for theme, kws in _THEME_KEYWORDS.items():
        for kw in kws:
            if kw in text:
                themes.add(theme)
                break
    intent["themes"] = sorted(themes)

    if not intent.get("complexity_target"):
        # Phát hiện negation kiểu "không / đừng / tránh ... phức tạp / rối / khó"
        negated_hard = bool(
            re.search(
                r"(không|đừng|tránh|đỡ|bớt|less|not\s+too)\s+(?:cần\s+|quá\s+)?(phức\s*tạp|rối|khó\s*hiểu|nặng|complex|complicated|hard\s+to\s+follow)",
                text,
            )
        )
        if negated_hard or any(h in text for h in _COMPLEXITY_EASY_HINTS):
            intent["complexity_target"] = "easy"
        elif any(h in text for h in _COMPLEXITY_HARD_HINTS):
            intent["complexity_target"] = "hard"

    # Khi user nói "Giống X nhưng …" / "như X" / "easier than X" — extract X
    if not intent.get("similar_to"):
        patterns = [
            r"(?:giống|tương\s+tự|như|cùng\s+kiểu)\s+([A-Z][\w’'’ \-:]{2,40}?)(?=\s+(?:nhưng|nhung|mà|còn|but)\b|[.,!?]|$)",
            r"(?:like|similar\s+to)\s+([A-Z][\w’'’ \-:]{2,40}?)(?=\s+(?:but|yet|while)\b|[.,!?]|$)",
            r"(?:dễ\s+hiểu\s+hơn|easier\s+than|like\s+but\s+easier\s+than)\s+([A-Z][\w’'’ \-:]{2,40})",
        ]
        for pat in patterns:
            m = re.search(pat, query or "", flags=re.IGNORECASE)
            if m:
                cand = m.group(1).strip().rstrip(".,!?")
                # Loại stopwords thông dụng nếu pattern match nhầm
                if cand and cand.lower() not in ("the", "a", "an", "nhau", "vậy", "thế"):
                    intent["similar_to"] = cand
                    break

    # Khi đã có mind-bending theme + complexity=easy → bù include_genres mặc định
    hf = intent.setdefault("hard_filters", {})
    inc = list(hf.get("include_genres") or [])
    if {"reality", "dream", "memory", "time", "mind_bending"} & set(intent.get("themes") or []):
        for g in ("Science Fiction", "Mystery", "Thriller"):
            if g not in inc:
                inc.append(g)
        hf["include_genres"] = inc

    # Khi complexity=easy → đẩy heist/horror/war ra negative để tránh tone nặng/lệch
    if intent.get("complexity_target") == "easy":
        neg = set(intent.get("negative_themes") or [])
        neg.update(["overly complex", "heavy logic"])
        intent["negative_themes"] = sorted(neg)

    # Snapshot 3 trục vào intent_axes — luôn rõ ràng để rerank / debug dùng.
    intent["intent_axes"] = {
        "theme": list(intent.get("themes") or []),
        "genre": list(hf.get("include_genres") or []),
        "complexity": intent.get("complexity_target"),
    }


# TMDb canonical genres — dùng để split chuỗi "Action Science Fiction Adventure"
# (CSV không có delimiter giữa genres đơn — cần khớp substring theo list cố định).
_CANONICAL_GENRES: List[str] = [
    "Science Fiction", "Action", "Adventure", "Animation", "Comedy", "Crime",
    "Documentary", "Drama", "Family", "Fantasy", "History", "Horror", "Music",
    "Mystery", "Romance", "TV Movie", "Thriller", "War", "Western",
]


def _split_canonical_genres(raw: str) -> List[str]:
    """Trích genre từ chuỗi raw bằng cách quét canonical list theo độ dài giảm dần."""
    text = " " + (raw or "") + " "
    found: List[str] = []
    used_spans: List[tuple] = []
    for g in sorted(_CANONICAL_GENRES, key=lambda x: -len(x)):
        start = 0
        gl = g.lower()
        while True:
            idx = text.lower().find(gl, start)
            if idx < 0:
                break
            end = idx + len(g)
            # Tránh dính từ liền kề (e.g. "Action" không đứng giữa từ).
            left_ok = idx == 0 or not text[idx - 1].isalpha()
            right_ok = end >= len(text) or not text[end].isalpha()
            overlap = any(not (end <= s or idx >= e) for s, e in used_spans)
            if left_ok and right_ok and not overlap:
                found.append(g)
                used_spans.append((idx, end))
            start = end
    return found


_MOOD_TO_GENRES: Dict[str, List[str]] = {
    # English
    "thought-provoking": ["Science Fiction", "Mystery", "Thriller", "Drama"],
    "mind-bending": ["Science Fiction", "Mystery", "Thriller"],
    "mind-bender": ["Science Fiction", "Mystery", "Thriller"],
    "psychological": ["Thriller", "Drama", "Mystery"],
    "twist": ["Thriller", "Mystery"],
    "complex": ["Drama", "Mystery", "Thriller"],
    "light": ["Comedy", "Romance", "Animation"],
    "funny": ["Comedy"],
    "feel-good": ["Comedy", "Romance", "Animation"],
    "dark": ["Drama", "Thriller", "Crime"],
    "gloomy": ["Drama", "Thriller"],
    "romantic": ["Romance"],
    "scary": ["Horror", "Thriller"],
    "horror": ["Horror"],
    "action-packed": ["Action", "Thriller"],
    "action": ["Action"],
    "adventure": ["Adventure", "Action"],
    "epic": ["Adventure", "Action", "Drama"],
    "emotional": ["Drama", "Romance"],
    "nostalgic": ["Drama", "Romance"],
    "crime": ["Crime", "Thriller", "Mystery"],
    "investigation": ["Crime", "Mystery", "Thriller"],
    "detective": ["Crime", "Mystery"],
    "animation": ["Animation", "Family"],
    "family": ["Family", "Animation"],
    # Vietnamese
    "hài": ["Comedy"],
    "vui": ["Comedy", "Romance"],
    "nhẹ": ["Comedy", "Romance"],
    "giải trí": ["Comedy", "Action", "Adventure"],
    "lãng mạn": ["Romance"],
    "tình yêu": ["Romance", "Drama"],
    "tình cảm": ["Romance", "Drama"],
    "buồn": ["Drama", "Romance"],
    "đen tối": ["Drama", "Thriller", "Crime"],
    "tâm lý": ["Drama", "Thriller", "Mystery"],
    "hình sự": ["Crime", "Thriller", "Mystery"],
    "điều tra": ["Crime", "Mystery"],
    "hành động": ["Action"],
    "phiêu lưu": ["Adventure", "Action"],
    "viễn tưởng": ["Science Fiction"],
    "khoa học": ["Science Fiction"],
    "hoạt hình": ["Animation", "Family"],
    "gia đình": ["Family", "Animation", "Comedy"],
    "ấm áp": ["Family", "Romance", "Drama"],
    "kinh dị": ["Horror"],
    "ma": ["Horror"],
}


_VN_TO_EN_GENRE: Dict[str, str] = {
    "hài": "Comedy",
    "hành động": "Action",
    "lãng mạn": "Romance",
    "tình cảm": "Romance",
    "kinh dị": "Horror",
    "khoa học viễn tưởng": "Science Fiction",
    "viễn tưởng": "Science Fiction",
    "tâm lý": "Drama",
    "hình sự": "Crime",
    "phiêu lưu": "Adventure",
    "hoạt hình": "Animation",
    "gia đình": "Family",
    "chính kịch": "Drama",
    "tài liệu": "Documentary",
    "thần thoại": "Fantasy",
    "kỳ ảo": "Fantasy",
    "âm nhạc": "Music",
    "bí ẩn": "Mystery",
    "chiến tranh": "War",
    "phương tây": "Western",
}


def _normalize_genre_list(raw: List[str]) -> List[str]:
    """Chuẩn hoá list genre: dịch VN→EN, dedupe, giữ nguyên gốc nếu không có map."""
    seen = set()
    out: List[str] = []
    for g in raw or []:
        g = str(g or "").strip()
        if not g:
            continue
        en = _VN_TO_EN_GENRE.get(g.lower(), g)
        key = en.lower()
        if key not in seen:
            seen.add(key)
            out.append(en)
    return out


def _genres_from_intent(intent: Dict[str, Any]) -> List[str]:
    """Suy ra prefer_genres từ mood + search_phrase nếu intent chưa có include_genres."""
    out: set = set()
    for src in (intent.get("mood"), intent.get("search_phrase")):
        text = str(src or "").lower()
        if not text:
            continue
        for key, gs in _MOOD_TO_GENRES.items():
            if key in text:
                out.update(gs)
    # Themes -> ưu tiên genre tương ứng (mind-bending / dream / time / memory)
    themes = {str(t).lower() for t in (intent.get("themes") or [])}
    if themes & {"reality", "dream", "memory", "time", "mind_bending", "simulation", "paradox", "identity"}:
        out.update(["Science Fiction", "Mystery", "Thriller"])
    if "twist" in themes:
        out.update(["Mystery", "Thriller"])
    return sorted(out)


# Genre bị giảm điểm khi intent là mind-bending dễ hiểu (tránh "na ná" lệch tone).
_NEG_GENRES_FOR_MIND_BEND: List[str] = [
    "Comedy", "Horror", "War", "Western", "Music", "Documentary",
    "Animation", "Family",
]


def _enrich_search_phrase(intent: Dict[str, Any]) -> str:
    """Bù từ khoá tiếng Anh vào search_phrase để FAISS retrieval bám đúng theme.
    LLM trả search_phrase ngắn; nếu thiếu theme/complexity → ghép thêm.
    """
    sp = str(intent.get("search_phrase") or "").strip()
    themes = {str(t).lower() for t in (intent.get("themes") or [])}
    extras: List[str] = []
    if themes & {"reality", "mind_bending"}:
        extras.append("mind-bending reality bending")
    if "dream" in themes:
        extras.append("dream subconscious")
    if "time" in themes:
        extras.append("time loop time travel")
    if "memory" in themes:
        extras.append("memory amnesia identity")
    if "twist" in themes:
        extras.append("twist ending")
    if intent.get("complexity_target") == "easy":
        extras.append("accessible mainstream not too complex")
    if intent.get("complexity_target") == "hard":
        extras.append("intricate cerebral complex")
    if extras and not any(e.split()[0] in sp.lower() for e in extras):
        sp = (sp + " — " + ", ".join(extras)).strip(" —")
    return sp
