"""Intent class taxonomy — bậc policy trên intent + profile.

Mỗi class chứa policy bundle:
  - retrieval_policy: canon overrides + suppress_dislike_axes + alpha_query
  - rerank_policy: tone_match_required + tone_mismatch_penalty
  - reason_policy: allowed_dims_tier1 + blocked_dims + anti_plot + style_template

Pipeline đọc class qua intent_obj['_intent_class'] và áp policy ở mỗi stage.

Thiết kế MVP: 5 class chính + COLD_START fallback. Có thể mở rộng sau khi
verify FUN_ANIMATION end-to-end.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Class names — string constants để tránh typo.
# ─────────────────────────────────────────────────────────────────────────────
FUN_ANIMATION = "FUN_ANIMATION"
DARK_CEREBRAL = "DARK_CEREBRAL"
KOREAN_THRILLER = "KOREAN_THRILLER"
SIMILAR_TO_REF = "SIMILAR_TO_REF"
COLD_START = "COLD_START"
# Round 2 — 5 class mới (Phase 5)
LIGHT_ROMANCE = "LIGHT_ROMANCE"
COZY_FEELGOOD = "COZY_FEELGOOD"
NOIR_THRILLER = "NOIR_THRILLER"
CEREBRAL_SCI_FI = "CEREBRAL_SCI_FI"
HUMAN_DRAMA = "HUMAN_DRAMA"
# Round 3 Phase 10
CEREBRAL_ACTION = "CEREBRAL_ACTION"
# Round X — Korean romance pop/art-house (Architecture 101, Il Mare, Always)
KOREAN_ROMANCE = "KOREAN_ROMANCE"
# Round 24 — Hybrid multi-aspect (Action+Romance, Horror+Comedy, Sci-fi+Mystery,…)
# Generic class cho mọi multi-genre query — neutral policy, không bias 1 axis nào.
HYBRID_MULTI_ASPECT = "HYBRID_MULTI_ASPECT"


# ─────────────────────────────────────────────────────────────────────────────
# Token bags để classifier nhận diện class.
# ─────────────────────────────────────────────────────────────────────────────
_FUN_TOKENS = {
    "fun", "funny", "vui", "vui nhộn", "vui vẻ", "hài", "hài hước",
    "feel-good", "feel good", "ấm áp", "wholesome",
    "family", "gia đình", "trẻ em", "kid", "child",
    "uplifting", "heartwarming", "cảm động", "dễ thương", "cute",
    "ngộ nghĩnh", "đáng yêu", "tươi sáng", "lạc quan",
    # Round 9 — light/entertainment signal (fix profile bleed pull DARK_CEREBRAL
    # cho query "phim giải trí cuối tuần"). Để classify_intent has_fun=True →
    # rule 9 `has_dark and not has_fun` không fire dark cho query light explicit.
    "giải trí", "giai tri", "entertainment", "weekend", "cuối tuần", "cuoi tuan",
    "vui chơi", "vui choi", "popcorn", "easy-going", "chill",
}
_ANIMATION_TOKENS = {
    "animation", "animated", "cartoon", "hoạt hình",
    "pixar", "disney", "ghibli", "dreamworks", "miyazaki",
    "anime", "stop-motion", "2d", "3d", "cgi",
}
_DARK_CEREBRAL_TOKENS = {
    "cerebral", "philosophical", "triết", "trí tuệ", "tư duy",
    "existential", "psychological", "tâm lý",
    "mind-bending", "high-concept", "complex", "dense",
    "noir", "neo-noir", "dystopian", "cyberpunk",
    "twist", "non-linear", "puzzle",
    # Round 3 Phase 10 — fuzzy expansion (catch "dark drama" / "morally complex")
    "dark", "u ám", "bleak", "violent",
    "morally complex", "morally-complex", "moral complexity",
    "moral ambiguity", "moral-ambiguity",
    "institutional", "institutional failure", "institutional-failure",
    "layered", "phức tạp", "tragic", "bi kịch",
    "dark drama", "dark thriller",
}

# Round 3 Phase 10 — CEREBRAL_ACTION class (Nolan-style: dense action +
# moral complexity + non-linear). Token bag riêng để classify "action drama
# Christopher Nolan dark" → CEREBRAL_ACTION (không phải COLD_START).
_CEREBRAL_ACTION_TOKENS = {
    "christopher nolan", "nolan", "denis villeneuve", "villeneuve",
    "hans zimmer", "tenet", "interstellar",
    "dense action", "smart action", "high-concept action",
    "cerebral action", "intelligent action",
    "morally complex action", "thinking man's action",
    "action drama",
}
_THRILLER_TOKENS = {
    "thriller", "giật gân", "ly kỳ", "căng thẳng", "hồi hộp",
    "mystery", "bí ẩn", "investigation", "điều tra",
    "crime", "tội phạm",
}
_KOREAN_TOKENS = {
    "korean", "hàn quốc", "hàn", "k-drama", "kdrama",
    "korea", "ko",
}

# ─── Round 2 token bags ────────────────────────────────────────────────────
_ROMANCE_TOKENS = {
    "romance", "romcom", "rom-com", "romantic comedy", "romantic",
    "lãng mạn", "tình yêu", "love", "yêu", "tình cảm",
    "feel-good love", "valentine", "couple", "chemistry",
}

_COZY_TOKENS = {
    "cozy", "comfort", "comfort movie", "comfortable", "comforting",
    "easy watch", "easy-watch", "thư giãn", "thư gian", "dễ xem",
    "ấm cúng", "ấm cung", "comfy", "chill", "relaxing",
    # Round 9 — "giải trí cuối tuần" là tín hiệu cozy/light kinh điển VN.
    # Trước đây không match → fallthrough sang DARK_CEREBRAL khi profile dark.
    "giải trí", "giai tri", "entertainment", "weekend", "cuối tuần", "cuoi tuan",
    "vui chơi", "vui choi", "xem cuối tuần", "popcorn", "phim giải trí",
    "thư thái", "nhẹ nhàng", "nhe nhang",
}

_NOIR_TOKENS = {
    "noir", "neo-noir", "detective", "hard-boiled", "hardboiled",
    "private eye", "femme fatale", "trinh thám đen", "thám tử",
    "dark thriller", "dark detective",
}

_SCIFI_TOKENS = {
    "sci-fi", "scifi", "science fiction", "khoa học viễn tưởng",
    "viễn tưởng", "viễn-tưởng", "futuristic", "space",
}

_MINDBEND_TOKENS = {
    "mind-bending", "mind bending", "high-concept", "high concept",
    "time travel", "time loop", "simulation", "multiverse",
    "đa vũ trụ", "vòng lặp thời gian", "ảo giác", "paradox",
    "non-linear", "puzzle", "twist",
}

_HUMAN_DRAMA_TOKENS = {
    "emotional drama", "character drama", "character-driven",
    "slice of life", "indie drama", "intimate drama",
    "nhân văn", "đời thường", "đời", "tâm lý xã hội",
    "kitchen sink", "humanist", "slow burn drama",
}


_HAS_ANY_PATTERN_CACHE: Dict[int, "re.Pattern"] = {}


def _has_any(blob_lower: str, token_set) -> bool:
    """Word-boundary match thay vì naive substring.

    Round 19 — substring leak fix: token "hàn" (Korean) match được trong "hành"
    (action) bằng `t in blob`, gây KOREAN_ROMANCE misfire cho query "phim hành
    động lãng mạn". Dùng `\b` ở 2 đầu, escape token, fold sang lowercase. Cache
    compiled pattern theo id(token_set) để khỏi recompile mỗi call (token_set
    là frozenset/set module-level — id stable).
    """
    if not blob_lower or not token_set:
        return False
    key = id(token_set)
    pat = _HAS_ANY_PATTERN_CACHE.get(key)
    if pat is None:
        # Sort dài→ngắn để alternation ưu tiên multi-word token.
        tokens = sorted({str(t).strip().lower() for t in token_set if str(t).strip()},
                        key=len, reverse=True)
        if not tokens:
            return False
        # \b ở Python re với Unicode: dùng (?<!\w) ... (?!\w) thay vì \b để
        # work đúng với diacritics (ỹ, ạ, ố...). \w default include unicode.
        alt = "|".join(re.escape(t) for t in tokens)
        pat = re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.IGNORECASE | re.UNICODE)
        _HAS_ANY_PATTERN_CACHE[key] = pat
    return bool(pat.search(blob_lower))


def _collect_query_blob(
    intent_obj: Optional[Dict[str, Any]],
    raw_query: str = "",
    *,
    query_attributable_only: bool = False,
) -> str:
    """Gộp tất cả token quan trọng từ intent + raw query → 1 blob lowercase.

    Round 19 — `query_attributable_only=True` (defense-in-depth): skip các field
    dễ bị LLM history-bleed hoặc profile injection:
      - narrative_devices (LLM hay bịa từ context cũ)
      - hard_filters.prefer_languages (LLM hallucinate iso từ history)
      - search_phrase (LLM enrichment có thể bịa country/genre token)
    Caller có thể gọi `_build_query_attributable_intent` upstream để clean intent
    rồi pass thẳng vào đây — flag chỉ là safety net khi upstream chưa clean.
    """
    bits: List[str] = []
    if raw_query:
        bits.append(str(raw_query))
    if isinstance(intent_obj, dict):
        theme_fields = ("themes", "positive_themes") if query_attributable_only else (
            "themes", "positive_themes", "narrative_devices"
        )
        for fld in theme_fields:
            v = intent_obj.get(fld) or []
            if isinstance(v, list):
                bits.extend(str(x) for x in v if x)
        scalar_fields = ("mood", "similar_to") if query_attributable_only else (
            "mood", "similar_to", "search_phrase"
        )
        for fld in scalar_fields:
            v = intent_obj.get(fld)
            if v:
                bits.append(str(v))
        hf = intent_obj.get("hard_filters") or {}
        hf_fields = ("include_genres",) if query_attributable_only else (
            "include_genres", "prefer_languages"
        )
        for fld in hf_fields:
            v = hf.get(fld) or []
            if isinstance(v, list):
                bits.extend(str(x) for x in v if x)
    return " ".join(bits).lower()

"""phase 2"""
def classify_intent(
    intent_obj: Optional[Dict[str, Any]],
    raw_query: str = "",
    profile: Optional[Dict[str, Any]] = None,
) -> str:

    intent_obj = intent_obj if isinstance(intent_obj, dict) else {}
    blob = _collect_query_blob(intent_obj, raw_query)

    q_raw_lower = str(raw_query or "").lower()
    query_mood_explicit = intent_obj.get("_query_mood_explicit")

    if intent_obj.get("similar_to"):
        return SIMILAR_TO_REF


    _hf_early = intent_obj.get("hard_filters") or {}
    _inc_genres_early = [
        str(g).strip().lower() for g in (_hf_early.get("include_genres") or [])
        if str(g).strip()
    ]
    if len(_inc_genres_early) >= 2:
        _has_non_soft = any(
            g not in ("romance", "drama", "comedy") for g in _inc_genres_early
        )
        # Korean + Romance: ưu tiên KOREAN_ROMANCE (canon mạnh, single-axis OK)
        _is_korean_romance_pair = (
            _has_any(blob, _KOREAN_TOKENS)
            and "romance" in _inc_genres_early
            and len(_inc_genres_early) == 2
            and not _has_non_soft
        )
        if _has_non_soft and not _is_korean_romance_pair:
            return HYBRID_MULTI_ASPECT

    # 2. Korean thriller
    if _has_any(blob, _KOREAN_TOKENS) and _has_any(blob, _THRILLER_TOKENS):
        return KOREAN_THRILLER

    if (
        _has_any(blob, _KOREAN_TOKENS)
        and _has_any(blob, _ROMANCE_TOKENS)
        and not _has_any(blob, _DARK_CEREBRAL_TOKENS)
        and not _has_any(blob, _NOIR_TOKENS)
    ):
        return KOREAN_ROMANCE

    # Genre signal từ hard_filters
    hf = intent_obj.get("hard_filters") or {}
    inc_genres = [str(g).lower() for g in (hf.get("include_genres") or [])]
    has_animation_genre = any("animation" in g or "anime" in g for g in inc_genres)
    has_romance_genre = any("romance" in g for g in inc_genres)

    has_fun = _has_any(blob, _FUN_TOKENS)
    has_anim = has_animation_genre or _has_any(blob, _ANIMATION_TOKENS)
    has_dark = _has_any(blob, _DARK_CEREBRAL_TOKENS)
    has_romance = has_romance_genre or _has_any(blob, _ROMANCE_TOKENS)
    has_cozy = _has_any(blob, _COZY_TOKENS)
    has_noir = _has_any(blob, _NOIR_TOKENS)
    has_scifi = _has_any(blob, _SCIFI_TOKENS)
    has_mindbend = _has_any(blob, _MINDBEND_TOKENS)
    has_human_drama = _has_any(blob, _HUMAN_DRAMA_TOKENS)
    has_cerebral_action = _has_any(blob, _CEREBRAL_ACTION_TOKENS)
    # Action genre signal
    has_action_genre = any("action" in g or "adventure" in g for g in inc_genres)

    # 3. FUN_ANIMATION — animation + fun (default fun nếu không có dark)
    if has_anim and (has_fun or not has_dark):
        return FUN_ANIMATION

    # 4. LIGHT_ROMANCE — romance + (light/fun OR no dark signal)
    # Romance + dark/noir → fall through tới NOIR (vd "dark romance")
    if has_romance and not has_dark and not has_noir:
        return LIGHT_ROMANCE

    # 5. NOIR_THRILLER — noir/detective tokens
    if has_noir:
        return NOIR_THRILLER

    # 6. CEREBRAL_SCI_FI — mind-bending + sci-fi (hoặc 1 trong 2 với complexity_target=hard)
    if has_mindbend and has_scifi:
        return CEREBRAL_SCI_FI
    if has_mindbend and intent_obj.get("complexity_target") == "hard":
        return CEREBRAL_SCI_FI

    if has_cozy:
        return COZY_FEELGOOD

    if has_human_drama and not has_dark:
        return HUMAN_DRAMA

    if has_cerebral_action or (has_action_genre and has_dark and not has_fun):
        return CEREBRAL_ACTION


    if query_mood_explicit == "light":
        return COZY_FEELGOOD

    if has_fun and not has_dark and not has_human_drama:
        return COZY_FEELGOOD

    if has_dark and not has_fun:
        return DARK_CEREBRAL

    return COLD_START



_TIER1_FUN_VI = [
    "vui nhộn", "vui vẻ", "hài hước", "ấm áp", "ngọt ngào",
    "dễ thương", "đáng yêu", "tươi sáng", "ngộ nghĩnh", "lạc quan",
    "tình bạn", "phiêu lưu", "tưởng tượng", "sáng tạo",
    "feel-good", "heartwarming", "uplifting", "wholesome", "warm",
    "friendship", "adventure", "imagination", "creative",
    "colorful", "playful", "fun", "funny", "cute",
    "pixar", "disney", "ghibli", "anime", "hoạt hình", "animation",
]

_BLOCKED_FOR_FUN = [
    "identity-duality", "identity duality", "duality",
    "existential", "existentialism", "existential crisis",
    "institutional-fear", "institutional fear", "institutional",
    "psychological trauma", "psychological-trauma",
    "nihilistic", "nihilism", "bleak", "bi kịch",
    "moral ambiguity", "moral-ambiguity",
    "reality-bending", "dream-layer", "philosophical",
    "dystopian", "cyberpunk", "noir", "neo-noir",
    "dark", "tăm tối", "u ám", "đen tối",
    "tragic", "tragedy", "violent", "bạo lực",
    # Refs cũ của user mature — KHÔNG được mention trong FUN class
    "Fight Club", "Inception", "Shawshank", "The Matrix",
    "Paprika", "Memento", "Tenet",
]

_TIER1_DARK_VI = [
    "căng thẳng", "căng", "hồi hộp", "giật gân", "ly kỳ",
    "tăm tối", "u ám", "ngột ngạt", "bí ẩn",
    "mưu mô", "phản bội", "âm mưu", "đẫm máu",
    "châm biếm", "tàn bạo", "khốc liệt",
    "điều tra", "truy đuổi", "săn lùng",
    "tâm lý", "ám ảnh", "bế tắc",
    "philosophical", "triết", "cerebral", "trí tuệ",
    "moral ambiguity", "moral-ambiguity", "moral complexity",
    "existential", "existentialism",
    "psychological", "tense", "tension",
    "noir", "neo-noir", "dystopian", "cyberpunk",
    "non-linear", "twist", "puzzle",
]

_BLOCKED_FOR_DARK = [
    "vui nhộn", "vui vẻ", "hài hước", "dễ thương",
    "innocent", "wholesome", "feel-good", "heartwarming",
    "kid-friendly", "trẻ em",
]


# Style templates per class — LLM nhận để hướng dẫn voice/tone.
_STYLE_TEMPLATE_FUN = (
    "FUN_ANIMATION style: viết kiểu giới thiệu phim trên Netflix — "
    "tập trung vào VIBE (vui nhộn / ấm áp / sáng tạo / dễ thương / phiêu lưu) + "
    "1 anchor riêng (visual style, tone, hoặc 1 chi tiết unique của phim). "
    "KHÔNG tóm tắt diễn biến, KHÔNG kể plot từ A đến B. Reader cần biết "
    "'phim này cho cảm giác gì khi xem', không cần 'phim này kể chuyện gì'."
)

_STYLE_TEMPLATE_DARK = (
    "DARK_CEREBRAL style: tone analytical-cinephile (Letterboxd-ish). "
    "Nói được 1 vibe (tense / cerebral / bleak) + 1 anchor cụ thể "
    "(character + scene đặc trưng OK ở class này). Reader là cinephile."
)

_STYLE_TEMPLATE_KOREAN = (
    "KOREAN_THRILLER style: nhấn vibe procedural / class-warfare / institutional "
    "failure + 1 director/scene anchor đặc chất Hàn. Có thể mention tone darkly funny."
)

_STYLE_TEMPLATE_REF = (
    "SIMILAR_TO_REF style: bắt buộc bridge phim hiện tại với ref film trong "
    "intent.similar_to qua ≥1 trait cụ thể (director / narrative_device / theme). "
    "Format: 'Nếu thích <ref>, <title> đáng xem vì <trait>'."
)

_STYLE_TEMPLATE_COLD = (
    "COLD_START style: balanced — kể 1 vibe + 1 anchor cụ thể, không thiên về "
    "fun lẫn dark, ưu tiên tone thực của phim."
)

# ─── Round 2 — style templates per class ──────────────────────────────────
_STYLE_TEMPLATE_LIGHT_ROMANCE = (
    "LIGHT_ROMANCE style: viết Netflix-style romcom. Tập trung vào CHEMISTRY "
    "giữa 2 nhân vật + VIBE lãng mạn nhẹ + cảm giác cozy/feel-good. KHÔNG bao "
    "giờ nói 'tối tăm', 'căng thẳng', 'philosophical', 'dystopian'. Ưu tiên: "
    "'ấm áp', 'ngọt ngào', 'chemistry tự nhiên', 'dí dỏm', 'charming', "
    "'slow-burn nhẹ nhàng'. Tone target: warm + playful."
)

_STYLE_TEMPLATE_COZY_FEELGOOD = (
    "COZY_FEELGOOD style: viết như giới thiệu phim cuối ngày dài. Vibe 'pha "
    "cốc trà ngồi xem' — soft, comforting, không drama gắt. Ưu tiên: 'ấm cúng', "
    "'thư giãn', 'dễ chịu', 'mềm mại', 'dịu dàng'. KHÔNG dùng: 'căng thẳng', "
    "'bleak', 'brutal', 'philosophical'."
)

_STYLE_TEMPLATE_NOIR = (
    "NOIR_THRILLER style: viết như Criterion Collection note — atmospheric, "
    "moody. Tập trung vào tone neo-noir, ánh sáng/bóng tối, mưu mô, character "
    "trầm. Ưu tiên: 'tăm tối', 'mưu mô', 'lừa lọc', 'bí ẩn', 'hardboiled'. "
    "KHÔNG dùng: 'wholesome', 'cute', 'family', 'light'."
)

_STYLE_TEMPLATE_CEREBRAL_SCIFI = (
    "CEREBRAL_SCI_FI style: viết cho cinephile mê sci-fi puzzle. Nhấn high-"
    "concept + paradox + non-linear narrative + simulation theory. Ưu tiên: "
    "'mind-bending', 'twist', 'puzzle', 'paradox', 'philosophical', 'non-"
    "linear', 'simulation'. KHÔNG dùng: 'cute', 'family-friendly', "
    "'wholesome', 'feel-good'."
)

_STYLE_TEMPLATE_HUMAN_DRAMA = (
    "HUMAN_DRAMA style: viết kiểu A24 / indie drama recommendation. Nhấn "
    "character study, intimate emotional beats, observational pacing. Ưu tiên: "
    "'xúc động', 'lay động', 'intimate', 'contemplative', 'dịu dàng', "
    "'nhân văn', 'slow-burn'. KHÔNG dùng: 'spectacle', 'blockbuster', "
    "'slapstick', 'cyberpunk'."
)


# ─── Round 2 — token tier per class ───────────────────────────────────────
_TIER1_LIGHT_ROMANCE_VI = [
    "ấm áp", "ngọt ngào", "dễ chịu", "dễ thương", "charming",
    "chemistry", "chemistry tự nhiên", "slow-burn", "dí dỏm",
    "feel-good", "heartwarming", "warm", "romance nhẹ", "lãng mạn nhẹ",
    "playful", "witty", "lighthearted", "comforting", "tender",
    "ấm lòng", "đáng yêu", "tươi sáng", "dịu dàng",
    # Round 3 Phase 13 — subtone bittersweet cluster (Past Lives, About Time…)
    "bittersweet", "soft melancholic", "reflective", "tinh tế",
    "sâu lắng", "nhẹ nhàng", "êm dịu", "gentle", "restrained",
    "emotionally restrained", "wistful", "nostalgic", "soulful",
    "nhịp cảm xúc", "tinh tế", "êm",
]

# Round 22 — Per-genre vibe vocab. Dùng cho:
#   1. anchor.query_overlap: scan pick có vibe token nào của genre nào
#   2. allowed_dims hybrid overlay: union với class allowed_dims khi ≥2 genre
#   3. blocked_dims hybrid relax: bỏ token nào thực ra là vibe của secondary genre
# Khóa = TMDb genre lowercase. Vibe gồm VN + EN, descriptors + signature words.
_GENRE_VIBE_VI: Dict[str, List[str]] = {
    "action": [
        "hành động", "kinetic", "intense", "tense", "dồn dập", "căng thẳng",
        "võ thuật", "đối đầu", "chiến đấu", "bom tấn", "thrilling",
        "explosive", "high-stakes", "adrenaline", "fast-paced", "gritty",
        "combat", "fight", "chase", "showdown", "tactical",
    ],
    "romance": [
        "lãng mạn", "tình yêu", "tình cảm", "chemistry",
        "chemistry tự nhiên", "ấm áp", "ngọt ngào", "dịu dàng", "tender",
        "romance nhẹ", "tinh tế", "heartwarming", "warm",
    ],
    "comedy": [
        "hài", "hài hước", "vui nhộn", "dí dỏm", "tươi sáng",
        "lighthearted", "witty", "playful", "comedy", "funny",
    ],
    "drama": [
        "tâm lý", "sâu sắc", "nhân văn", "đời thường", "emotional",
        "intimate", "contemplative", "character-driven",
    ],
    "horror": [
        "kinh dị", "rợn người", "ám ảnh", "ghê rợn", "creepy",
        "haunting", "horror", "spine-chilling", "macabre",
    ],
    "thriller": [
        "thriller", "căng thẳng", "hồi hộp", "ly kỳ", "giật gân",
        "suspenseful", "tense", "edge-of-seat",
    ],
    "mystery": [
        "bí ẩn", "trinh thám", "ẩn số", "mystery", "puzzle",
        "uncovering", "intrigue",
    ],
    "crime": [
        "tội phạm", "băng đảng", "hình sự", "crime", "criminal",
        "underworld", "heist",
    ],
    "sci-fi": [
        "sci-fi", "khoa học viễn tưởng", "viễn tưởng", "futuristic",
        "cyberpunk", "dystopian", "space",
    ],
    "science fiction": [
        "sci-fi", "khoa học viễn tưởng", "viễn tưởng", "futuristic",
        "cyberpunk", "dystopian", "space",
    ],
    "fantasy": [
        "fantasy", "phép thuật", "thần thoại", "siêu nhiên", "magical",
        "mythic", "enchanted",
    ],
    "adventure": [
        "phiêu lưu", "adventure", "hành trình", "journey", "epic",
        "quest", "exploration",
    ],
    "animation": [
        "hoạt hình", "animation", "anime", "animated", "cartoon",
    ],
    "war": [
        "chiến tranh", "war", "trận chiến", "battle", "military",
        "combat-heavy",
    ],
    "western": [
        "western", "viễn tây", "cowboy", "frontier",
    ],
    "music": [
        "âm nhạc", "music", "ca nhạc", "musical",
    ],
    "family": [
        "gia đình", "family", "trẻ em", "wholesome",
    ],
    "documentary": [
        "tài liệu", "documentary", "real-life",
    ],
    "history": [
        "lịch sử", "history", "cổ trang", "period",
    ],
}


def get_genre_vibe(genre: str) -> List[str]:
    """Trả vibe pool của 1 genre. Empty list nếu unknown."""
    return list(_GENRE_VIBE_VI.get(str(genre).strip().lower(), []))


def apply_query_derived_overlay(
    class_allowed: List[str],
    class_blocked: List[str],
    query_vibe_pool: Optional[List[str]] = None,
    query_anti_pool: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Round 23 — Query-derived vibe overlay (generalizes hybrid genre overlay).

    Industry pattern (Spotify Aspect-Aware 2024, Netflix Item-Aware 2024,
    GenAspect ICML'25): class taxonomy = WEAK PRIOR, query-derived vocab =
    PRIMARY SOURCE. Class chỉ override khi query mơ hồ.

    Overlay rules:
      - allowed: query_vibe_pool ∪ class_allowed (query first, class as fallback)
      - blocked: (class_blocked − query_vibe_pool) ∪ query_anti_pool
        → class_blocked KHÔNG được chứa token mà query đã muốn (vd query
        "võ thuật" → "căng thẳng" không được blocked dù LIGHT_ROMANCE
        nói "căng thẳng" cấm).
        → anti_pool merged thêm vào blocked (query-specific anti-vibe).

    Khi query pools empty → behave như class config thuần (backward compat).
    """
    pool = [str(x).strip() for x in (query_vibe_pool or []) if str(x).strip()]
    anti = [str(x).strip() for x in (query_anti_pool or []) if str(x).strip()]

    if not pool and not anti:
        return list(class_allowed or []), list(class_blocked or [])

    anti_norm = {a.lower() for a in anti}
    pool_norm = {p.lower() for p in pool}

    # Allowed: pool first (query-anchored), then class as fallback. Strip token
    # nào nằm trong anti_pool (anti wins over class-allowed). Pool ALWAYS thắng
    # anti vì user đã rõ ràng trong query — anti_pool là LLM extra hint, không
    # được override explicit pool.
    out_allowed: List[str] = []
    seen_a: set = set()
    for p in pool:
        pl = p.lower()
        if pl and pl not in seen_a:
            seen_a.add(pl)
            out_allowed.append(p)
    for a in (class_allowed or []):
        al = str(a).strip().lower()
        if al and al not in seen_a and al not in anti_norm:
            seen_a.add(al)
            out_allowed.append(a)

    # Blocked: class_blocked minus pool (pool wins) plus anti_pool minus pool
    out_blocked: List[str] = []
    seen_b: set = set()
    for b in (class_blocked or []):
        bl = str(b).strip().lower()
        if bl and bl not in pool_norm and bl not in seen_b:
            seen_b.add(bl)
            out_blocked.append(b)
    for a in anti:
        al = a.lower()
        if al and al not in pool_norm and al not in seen_b:
            seen_b.add(al)
            out_blocked.append(a)
    return out_allowed, out_blocked


def apply_hybrid_dims_overlay(
    allowed: List[str],
    blocked: List[str],
    include_genres: List[str],
) -> Tuple[List[str], List[str]]:
    """Round 22 — Hybrid intent dim overlay.

    Khi user query có ≥2 explicit genre, single-class allowed_dims (vd
    LIGHT_ROMANCE) thiếu vocab của secondary genre (Action). Validator
    drop reason có "kinetic"/"võ thuật"/"căng thẳng" vì không nằm trong
    LIGHT_ROMANCE allowed_dims → 5/5 reasons no_entry.

    Overlay:
      - allowed: UNION class allowed_dims với từng genre's vibe pool
      - blocked: REMOVE token nào thực ra là vibe của BẤT KỲ secondary genre

    Generic cho mọi hybrid (Action+Romance, Horror+Comedy, Sci-fi+Drama...).
    """
    if not include_genres or len(include_genres) < 2:
        return allowed, blocked

    out_allowed = list(allowed or [])
    seen = {str(a).strip().lower() for a in out_allowed}
    union_vibe: List[str] = []
    for g in include_genres:
        for v in get_genre_vibe(g):
            vl = str(v).strip().lower()
            if vl and vl not in seen:
                seen.add(vl)
                out_allowed.append(v)
                union_vibe.append(vl)

    # Relax blocked: bỏ token nào appear trong vibe của bất kỳ genre nào
    out_blocked = [
        b for b in (blocked or [])
        if str(b).strip().lower() not in seen
    ]
    return out_allowed, out_blocked
_BLOCKED_FOR_LIGHT_ROMANCE = [
    "dark", "tối tăm", "tăm tối", "u ám", "đen tối",
    "căng thẳng", "tense", "ngột ngạt", "ám ảnh", "bế tắc",
    "bleak", "violent", "bạo lực", "dystopian", "cyberpunk",
    "philosophical", "existential", "twist-heavy", "twist nặng",
    "nihilistic", "nihilism", "noir", "neo-noir",
    "psychological trauma", "bi kịch",
]

_TIER1_COZY_VI = [
    "ấm cúng", "ấm áp", "dễ thương", "thư giãn", "thư gian",
    "dễ chịu", "mềm mại", "dịu dàng", "comforting", "cozy",
    "soft", "wholesome", "warm", "family-warm", "friendship",
    "feel-good", "easy watch", "dễ xem", "nhẹ nhàng",
    "đáng yêu", "ngọt ngào", "lành mạnh",
]
_BLOCKED_FOR_COZY = [
    "dark", "tối tăm", "intense", "căng thẳng", "bleak",
    "brutal", "tàn bạo", "depressing", "u ám", "bế tắc",
    "philosophical", "existential", "violent", "đẫm máu",
    "noir", "dystopian",
]

_TIER1_NOIR_VI = [
    "tăm tối", "u ám", "noir", "neo-noir", "hardboiled",
    "mưu mô", "lừa lọc", "phản bội", "âm mưu", "bí ẩn",
    "atmospheric", "moody", "shadow", "ngột ngạt",
    "procedural", "investigation", "điều tra", "truy đuổi",
    "femme fatale", "private eye", "thám tử", "smoking gun",
    "cynical", "morally grey", "moral grey", "ám ảnh",
    # Round 2 fix — mở rộng vocabulary tự nhiên LLM hay dùng
    "đen tối", "tội phạm", "manh mối", "lạnh lùng", "khôn ngoan",
    "khủng bố", "khốc liệt", "tàn nhẫn", "kẻ giết người",
    "bạo lực", "rủi ro", "nguy hiểm", "thông minh",
    "bí mật", "che giấu", "vạch trần", "hối hận",
    "Zodiac", "psychopath", "hit man", "sát thủ",
]
_BLOCKED_FOR_NOIR = [
    "wholesome", "cute", "dễ thương", "family-friendly", "gia đình",
    "feel-good", "heartwarming", "uplifting", "ngọt ngào", "ấm áp",
    "innocent", "playful", "light", "nhẹ nhàng", "fun",
]

_TIER1_CEREBRAL_SCIFI_VI = [
    "mind-bending", "high-concept", "non-linear", "twist", "puzzle",
    "paradox", "simulation", "multiverse", "đa vũ trụ",
    "philosophical", "existential", "triết", "cerebral", "trí tuệ",
    "time loop", "vòng lặp thời gian", "time travel",
    "metaphysical", "ontological", "consciousness",
    "speculative", "hard sci-fi",
    # Round 2 fix — mở rộng vocabulary tự nhiên
    "mơ", "phức tạp", "tâm linh", "ảo giác", "bất tử",
    "tương lai", "ký ức", "tiềm thức", "thực tại", "ảo",
    "utopia", "dystopia", "tận thế", "robot", "AI",
    "thông minh", "tinh vi", "sâu sắc", "khái niệm",
    "tầm nhìn", "kế hoạch", "phản đối", "xây dựng",
    "ranh giới", "giao thoa", "bản thân", "danh tính",
    "phi tuyến", "rủi ro", "cấy ý tưởng",
]
_BLOCKED_FOR_CEREBRAL_SCIFI = [
    "cute", "dễ thương", "kid-friendly", "family-friendly",
    "wholesome", "family-warm", "ấm cúng", "feel-good",
    "slapstick", "ngộ nghĩnh",
]

# Round 3 Phase 10 — CEREBRAL_ACTION vocab + style
_TIER1_CEREBRAL_ACTION_VI = [
    "căng não", "hack não", "nhiều lớp", "layered", "dense",
    "cerebral", "smart action", "high-concept", "high-stakes",
    "căng thẳng", "tense", "intense", "hồi hộp",
    "morally complex", "moral complexity", "moral ambiguity",
    "psychological", "tâm lý", "non-linear", "phi tuyến",
    "twist", "paranoia", "institutional", "high-octane",
    "reality-bending", "philosophical", "triết",
    "Nolan-style", "Villeneuve-style", "kinetic",
    "đa lớp", "ranh giới đạo đức", "thông minh",
    "phức tạp", "investigative",
]
_BLOCKED_FOR_CEREBRAL_ACTION = [
    "cute", "dễ thương", "wholesome", "family-friendly",
    "kid-friendly", "feel-good", "playful", "ngộ nghĩnh",
    "vui nhộn", "warm", "ấm áp", "ngọt ngào",
    "lighthearted", "innocent", "slapstick",
]
_STYLE_TEMPLATE_CEREBRAL_ACTION = (
    "CEREBRAL_ACTION style: viết cho người mê Nolan/Villeneuve. Nhấn intensity "
    "+ density + moral complexity. Ưu tiên 'căng não', 'nhiều lớp', 'hack não', "
    "'dense', 'layered', 'morally complex', 'high-stakes'. KHÔNG dùng: 'cute', "
    "'wholesome', 'feel-good', 'warm'. Reason mô tả CẢM GIÁC khi xem, không "
    "kể plot."
)


_TIER1_HUMAN_DRAMA_VI = [
    "xúc động", "lay động", "cảm động", "character study",
    "intimate", "contemplative", "dịu dàng", "nhân văn",
    "slow-burn", "observational", "đời thường", "đời",
    "human", "humanist", "tender", "quiet", "raw emotion",
    "honest", "subtle", "tinh tế", "tâm lý",
    # Round 2 fix — mở rộng vocabulary
    "khắc nghiệt", "thực tế", "hành trình", "ước mơ",
    "kiên nhẫn", "tình yêu", "hy vọng", "tổn thương",
    "mất mát", "tìm lại", "quá khứ", "ký ức",
    "đoàn kết", "sinh tồn", "vượt qua", "trưởng thành",
    "câu chuyện", "intense", "drama", "đối mặt",
    "lựa chọn", "lương tâm", "trách nhiệm",
]
_BLOCKED_FOR_HUMAN_DRAMA = [
    "spectacle", "blockbuster", "popcorn", "slapstick",
    "cyberpunk", "dystopian", "explosion", "high-octane",
    "kid-friendly", "cartoon", "cute",
]


# Round 11 — Adventure/awe/scale vocab. Dùng cho topic queries (space/war epic)
# nơi không có mood signal nhưng có content scale. KHÔNG trộn vào FUN/DARK pools
# — đây là spectrum thứ 3 (scale-driven thay vì mood-driven).
_TIER1_ADVENTURE_SCALE_VI = [
    "phiêu lưu", "kỳ vĩ", "hùng vĩ", "hoành tráng", "ngoạn mục",
    "rộng lớn", "bao la", "vô tận", "choáng ngợp", "kinh ngạc",
    "sâu thẳm", "khám phá", "vũ trụ", "không gian", "vô biên",
    "khoảng không", "bao trùm", "huyền bí", "kỳ ảo",
    "epic", "vast", "cosmic", "expansive", "sweeping",
    "adventure", "awe", "majestic", "grand", "magnificent",
    "boundless", "soaring", "breathtaking",
]

# Round 11 — Topic → narrow dim pool. Khi COLD_START + query_topic_explicit
# non-null, LLM chỉ thấy tier-1 dims phù hợp topic, tránh union 64 items.
_TIER1_TOPIC_DIMS: Dict[str, List[str]] = {
    "space": _TIER1_ADVENTURE_SCALE_VI,
    "war": _TIER1_ADVENTURE_SCALE_VI + [
        "bi tráng", "khốc liệt", "hy sinh", "tàn khốc", "tàn bạo",
        "đẫm máu", "chiến trường",
    ],
    "samurai": _TIER1_DARK_VI + [
        "danh dự", "bushido", "tĩnh lặng", "kiếm đạo", "võ sĩ",
    ],
    "kungfu": _TIER1_FUN_VI + [
        "đối kháng", "võ thuật", "nhanh nhẹn", "tốc độ", "kungfu",
    ],
    "horror": _TIER1_DARK_VI + [
        "ám ảnh", "rùng rợn", "ghê rợn", "lạnh sống lưng", "kinh dị",
    ],
    "zombie": _TIER1_DARK_VI + [
        "sống sót", "đẫm máu", "ngạt thở", "outbreak", "thây ma",
    ],
    "vampire": _TIER1_DARK_VI + [
        "gothic", "ám ảnh", "quyến rũ", "máu", "bất tử",
    ],
    "dinosaur": _TIER1_ADVENTURE_SCALE_VI + [
        "nguy hiểm", "hồi hộp", "săn lùng", "khổng lồ", "tiền sử",
    ],
    "heist": _TIER1_DARK_VI + [
        "mưu mô", "trí trá", "lừa lọc", "tinh vi", "tính toán",
    ],
    "courtroom": _TIER1_HUMAN_DRAMA_VI + [
        "công lý", "đạo đức", "tranh luận", "công bằng", "lương tâm",
    ],
}


def get_cold_start_dims(
    intent_mood: Optional[str] = None,
    query_topic: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Round 11 — Context-aware allowed/blocked dims cho COLD_START.

    Priority:
      1. query_topic explicit → topic-specific pool (~20-30 items)
      2. intent_mood = "light"/"warm" → _TIER1_FUN_VI (31 items)
      3. intent_mood = "dark"/"tense" → _TIER1_DARK_VI (33 items)
      4. fallback → legacy union (64 items)
    """
    if query_topic and query_topic in _TIER1_TOPIC_DIMS:
        # Horror/zombie/vampire → block warm tones; những topic khác để trống
        blocked = list(_BLOCKED_FOR_DARK) if query_topic in {"horror", "zombie", "vampire"} else []
        return list(_TIER1_TOPIC_DIMS[query_topic]), blocked
    mood_lc = str(intent_mood or "").lower()
    if mood_lc in {"light", "warm", "feel-good", "fun", "wholesome", "cozy"}:
        return list(_TIER1_FUN_VI), list(_BLOCKED_FOR_FUN)
    if mood_lc in {"dark", "tense", "bleak", "grim", "violent", "brutal"}:
        return list(_TIER1_DARK_VI), list(_BLOCKED_FOR_DARK)
    # Legacy union fallback — khi cả 2 signal absent
    return list(_TIER1_FUN_VI) + list(_TIER1_DARK_VI), []


INTENT_CLASS_CONFIGS: Dict[str, Dict[str, Any]] = {
    FUN_ANIMATION: {
        "retrieval_policy": {
            "force_family_canon": True,
            # R53-D — was unconditionally True. Audit found ml_23 (cerebral
            # profile, intel_density=0.80) on "animated comedy" missed all
            # cerebral animation (Anomalisa, Paprika, Mind Game, Perfect Blue,
            # Ghost in the Shell) because this skip was user-blind. New field
            # `skip_cerebral_canon_if_intel_lt`: skip ONLY when user's
            # intellectual_density is below threshold. ml_23 (0.80 >= 0.60)
            # → cerebral canon WILL inject. Generic family viewer (≤ 0.60)
            # → still skipped (original behavior). Existing skip_cerebral_canon
            # kept as False so the consumer reads the new field.
            "skip_cerebral_canon": False,
            "skip_cerebral_canon_if_intel_lt": 0.60,
            "skip_smartfun_canon": False,
            # Suppress dislike axes — query override profile dislike
            "suppress_dislike_axes": ["family_friendly", "whimsy", "spectacle"],
            "alpha_query": 0.85,
            # Boost include_genres
            "include_genres_boost": ["Animation", "Family"],
            # Round 13 — Hard cut candidates với aug_mood/themes match
            # dark/violent/abuse pattern. Animation cho trẻ em không được có
            # phim "Sausage Party"/"Anomalisa" tone trong top.
            "hard_mood_exclude": True,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.30,
            "tone_match_keywords": ["fun", "feel-good", "heartwarming", "playful", "warm"],
            "tone_clash_keywords": ["dystopian", "dark", "bleak", "violent", "nihilistic",
                                     "philosophical", "existential", "noir", "cyberpunk"],
        },
        # R44-A + R45-E
        "diversity_policy": {
            "dpp_lambda": 0.25,
            "mmr_lambda": 0.50,
            "finer_bucket_field": "aug_style|aug_themes|genres",
            "finer_bucket_cap": 2,
        },
        "reason_policy": {
            "allowed_dims": _TIER1_FUN_VI,
            "blocked_dims": _BLOCKED_FOR_FUN,
            "anti_plot": True,
            "style_template": _STYLE_TEMPLATE_FUN,
            "max_words": 32,
            "min_words": 18,
        },
    },
    DARK_CEREBRAL: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,  # smart-fun là cluster light-cerebral, không hợp dark
            "suppress_dislike_axes": [],  # respect profile
            "alpha_query": 0.70,
            "include_genres_boost": ["Thriller", "Mystery", "Drama"],
            # Round 10 — hard gate: chỉ giữ phim có concept score đủ cao.
            # Threshold 1.8 lỏng hơn CEREBRAL_ACTION (2.5) — drama cerebral cũng OK.
            "concept_density_min": 1.8,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.25,
            "tone_match_keywords": ["tense", "cerebral", "philosophical", "noir", "dystopian"],
            "tone_clash_keywords": ["whimsical", "playful", "kid-friendly", "wholesome"],
            # Round 10 — fill concept config (Round 5 chỉ làm CEREBRAL_ACTION).
            # Loại comedy/family/animation khỏi top-K dark thriller.
            "concept_boost_themes": [
                "moral-ambiguity", "morally-complex", "morally complex", "psychological",
                "philosophical", "existential", "nihilistic", "dystopian",
                "non-linear", "twist", "memory", "identity", "perception",
                "investigation", "institutional", "institutional-failure",
                "institutional-corruption", "manipulation",
            ],
            "concept_boost_styles": ["non-linear", "slow-burn", "contemplative"],
            "concept_boost_genres": ["Thriller", "Mystery", "Drama", "Science Fiction"],
            "concept_penalty_themes": [
                "slapstick", "buddy-cop", "wholesome", "family-friendly",
                "kid-friendly", "fairy-tale", "musical comedy", "feel-good comedy",
            ],
            "concept_penalty_genres": ["Family", "Animation"],
            "concept_require_cerebral_axis": True,
            "concept_popcorn_threshold": 0.70,
            "concept_min_intel_density": 0.55,
        },
        "reason_policy": {
            "allowed_dims": _TIER1_DARK_VI,
            "blocked_dims": _BLOCKED_FOR_DARK,
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot  # cinephile reader OK với plot anchor
            "style_template": _STYLE_TEMPLATE_DARK,
            "max_words": 40,
            "min_words": 25,
        },
    },
    KOREAN_THRILLER: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": [],
            "alpha_query": 0.70,
            "iso_lang_required": "ko",
            "include_genres_boost": ["Thriller", "Crime", "Mystery"],
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.20,
            "tone_match_keywords": ["tense", "darkly funny", "procedural", "noir"],
            "tone_clash_keywords": ["whimsical", "kid-friendly", "wholesome"],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_DARK_VI,
            "blocked_dims": _BLOCKED_FOR_DARK,
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_KOREAN,
            "max_words": 40,
            "min_words": 25,
        },
    },
    # Round X — Korean romance class (mirror KOREAN_THRILLER + LIGHT_ROMANCE tones).
    # iso_lang_required="ko" để hard_filter drop non-Korean. alpha_query=0.72
    # thấp hơn LIGHT_ROMANCE 0.80 để profile cinephile pull về art-house Hàn
    # (Il Mare/Christmas in August) thay vì pop-romcom Anglo (Bridget Jones).
    KOREAN_ROMANCE: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": True,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": ["family_friendly"],
            "alpha_query": 0.72,
            "iso_lang_required": "ko",
            "include_genres_boost": ["Romance", "Drama"],
            "hard_mood_exclude": True,
            "canon_key": "korean_romance",  # đọc bởi inject_romcom_canon
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.30,
            "tone_match_keywords": [
                "warm", "tender", "first-love", "slow-burn", "bittersweet",
                "wistful", "nostalgic", "melancholic", "soulful", "lyrical",
            ],
            "tone_clash_keywords": [
                "dystopian", "dark", "bleak", "violent", "nihilistic",
                "noir", "neo-noir", "cyberpunk", "psychological trauma",
            ],
            # Profile elevation: art-house Hàn được boost cho profile cinephile
            "concept_boost_styles": [
                "slow-burn", "contemplative", "lyrical", "auteur",
                "naturalistic", "minimalist",
            ],
            # Round 17 — Burning/Ballerina trap. Phim thriller/mystery/crime/
            # revenge/psychological-horror dù trong canon Korean cũng bị penalty
            # nặng vì KOREAN_ROMANCE = romance core, không phải art-house genre-mix.
            "concept_penalty_themes": [
                "sitcom", "broad-comedy", "wacky",
                "revenge", "vengeance", "assassination", "assassin",
                "serial-killer", "murder", "psychological-trauma",
                "psychological-thriller", "noir", "investigation",
                "crime-syndicate", "gang", "hitman", "vigilante",
                "war", "atrocity", "torture",
            ],
            "concept_penalty_genres": [
                "Thriller", "Mystery", "Crime", "Horror", "War",
                # Action vẫn để vì có romance-action (vd Daisy/Tidal Wave)
                # nhưng nếu Genre Action duy nhất + không Romance/Drama
                # thì sẽ rớt qua concept_alignment standard path.
            ],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_LIGHT_ROMANCE_VI,
            "blocked_dims": _BLOCKED_FOR_LIGHT_ROMANCE,
            "anti_plot": True,
            "style_template": _STYLE_TEMPLATE_LIGHT_ROMANCE,
            "max_words": 32,
            "min_words": 18,
        },
    },
    SIMILAR_TO_REF: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": False,
            "suppress_dislike_axes": [],
            "alpha_query": 0.50,  # profile cần thiết để hiểu "giống gì"
            "include_genres_boost": [],
        },
        "rerank_policy": {
            # No hard tone match — depends on ref film tone
            "tone_mismatch_penalty": 0.0,
            "tone_match_keywords": [],
            "tone_clash_keywords": [],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_FUN_VI + _TIER1_DARK_VI,  # both OK
            "blocked_dims": [],
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_REF,
            "max_words": 40,
            "min_words": 25,
        },
    },
    COLD_START: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": False,
            "suppress_dislike_axes": [],
            "alpha_query": 0.55,  # default
            "include_genres_boost": [],
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.0,
            "tone_match_keywords": [],
            "tone_clash_keywords": [],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_FUN_VI + _TIER1_DARK_VI,
            "blocked_dims": [],
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_COLD,
            "max_words": 40,
            "min_words": 20,
        },
    },
    # ─── Round 2 — 5 class mới ───────────────────────────────────────────
    LIGHT_ROMANCE: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": True,
            "skip_smartfun_canon": False,
            "suppress_dislike_axes": ["family_friendly"],
            "alpha_query": 0.80,
            "include_genres_boost": ["Romance", "Comedy"],
            # Round 13 — Hard cut Bad Guy (Kim Ki-duk dark romance) / Lars von
            # Trier / phim manipulation+abuse khỏi LIGHT_ROMANCE pool.
            "hard_mood_exclude": True,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.30,
            "tone_match_keywords": ["warm", "playful", "romantic", "feel-good", "heartwarming"],
            "tone_clash_keywords": [
                "dystopian", "dark", "bleak", "violent", "nihilistic",
                "noir", "neo-noir", "cyberpunk", "philosophical", "existential",
                "psychological trauma",
            ],
        },
        # R44-A: within-class diversity bump. Top-5 thường toàn romcom cùng
        # visual cluster → subgenre_entropy 0.72. Lower lambda → more weight
        # on diversity in DPP/MMR. finer_bucket_field discriminates by
        # aug_style when all candidates in same _cap_bucket.
        # R45-E: dpp_lambda 0.30→0.20 (heavier diversity weight), cap=2 HARD,
        # fallback chain aug_style → aug_themes → genres so cap always fires
        # even when aug_style is empty (catalog gaps).
        "diversity_policy": {
            "dpp_lambda": 0.20,
            "mmr_lambda": 0.45,
            "finer_bucket_field": "aug_style|aug_themes|genres",
            "finer_bucket_cap": 2,
        },
        "reason_policy": {
            "allowed_dims": _TIER1_LIGHT_ROMANCE_VI,
            "blocked_dims": _BLOCKED_FOR_LIGHT_ROMANCE,
            "anti_plot": True,
            "style_template": _STYLE_TEMPLATE_LIGHT_ROMANCE,
            "max_words": 32,
            "min_words": 18,
        },
    },
    COZY_FEELGOOD: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": True,
            "skip_smartfun_canon": False,
            "suppress_dislike_axes": ["whimsy", "family_friendly"],
            "alpha_query": 0.80,
            "include_genres_boost": ["Family", "Romance", "Comedy"],
            # Round 9 — profile chỉ contribute flavor (iso_lang, genre fallback),
            # KHÔNG inject dark axis tokens. Đọc bởi enrich_query_for_embedding.
            "profile_flavor_mode": True,
            # Round 13 — Hard cut Clockwork Orange / disturbing / abuse pool.
            "hard_mood_exclude": True,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.30,
            "tone_match_keywords": ["warm", "cozy", "wholesome", "feel-good", "soft"],
            "tone_clash_keywords": [
                "dark", "bleak", "brutal", "violent", "nihilistic",
                "noir", "dystopian", "depressing", "philosophical", "existential",
                # Round 9 — kill art-house extreme (Limits of Control) +
                # ultra-violence (Clockwork Orange) khỏi COZY top-K.
                "disturbing", "art-house", "ultra-violence", "harrowing",
                "minimalist", "experimental", "avant-garde", "slow cinema",
            ],
        },
        # R44-A + R45-E: diversity_policy with fallback chain to guarantee
        # cap activation even when primary finer field is empty in catalog.
        "diversity_policy": {
            "dpp_lambda": 0.20,
            "mmr_lambda": 0.45,
            "finer_bucket_field": "aug_themes|aug_style|genres",
            "finer_bucket_cap": 2,
        },
        "reason_policy": {
            "allowed_dims": _TIER1_COZY_VI,
            "blocked_dims": _BLOCKED_FOR_COZY,
            "anti_plot": True,
            "style_template": _STYLE_TEMPLATE_COZY_FEELGOOD,
            "max_words": 30,
            "min_words": 16,
        },
    },
    NOIR_THRILLER: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": [],
            "alpha_query": 0.70,
            "include_genres_boost": ["Thriller", "Crime", "Mystery"],
            # Round 10 — light gate cho noir (1.5: noir hardboiled procedural là OK)
            "concept_density_min": 1.5,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.25,
            "tone_match_keywords": ["noir", "moody", "atmospheric", "hardboiled", "tense"],
            "tone_clash_keywords": [
                "wholesome", "kid-friendly", "family-friendly", "cute",
                "playful", "ngộ nghĩnh", "feel-good",
            ],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_NOIR_VI,
            "blocked_dims": _BLOCKED_FOR_NOIR,
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_NOIR,
            "max_words": 40,
            "min_words": 22,
        },
    },
    CEREBRAL_SCI_FI: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": [],
            "alpha_query": 0.65,
            "include_genres_boost": ["Science Fiction", "Sci-Fi", "Mystery"],
            # Round 10 — gate vừa phải (2.2): puzzle/mind-bending sci-fi cần đậm concept.
            "concept_density_min": 2.2,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.25,
            "tone_match_keywords": ["cerebral", "puzzle", "high-concept", "non-linear", "philosophical"],
            "tone_clash_keywords": [
                "cute", "kid-friendly", "wholesome", "family-warm",
                "slapstick", "feel-good", "ngộ nghĩnh", "dễ thương",
            ],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_CEREBRAL_SCIFI_VI,
            "blocked_dims": _BLOCKED_FOR_CEREBRAL_SCIFI,
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_CEREBRAL_SCIFI,
            "max_words": 40,
            "min_words": 24,
        },
    },
    # Round 3 Phase 10 — CEREBRAL_ACTION
    CEREBRAL_ACTION: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": [],
            "alpha_query": 0.65,
            "include_genres_boost": ["Action", "Thriller", "Drama"],
            # Round 10 — gate cao nhất (2.5): Nolan-tier mới được lọt.
            "concept_density_min": 2.5,
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.30,
            "tone_match_keywords": ["intense", "dense", "cerebral", "morally complex", "tense"],
            "tone_clash_keywords": [
                "cute", "wholesome", "kid-friendly", "family-warm",
                "feel-good", "slapstick", "ngộ nghĩnh", "dễ thương",
                "playful", "light", "warm",
            ],
            # Round 5 Phase 19 — concept alignment để chặn Platoon/Chasing Dragon
            "concept_boost_themes": [
                "non-linear", "investigation", "identity", "memory",
                "mystery", "reality-bending", "time-loop", "simulation",
                "puzzle", "twist", "paradox", "consciousness",
                "perception", "manipulation", "psychological",
            ],
            # Round 5 — chỉ "non-linear" thực sự đặc trưng. "slow-burn"/"ensemble"
            # quá chung (HUMAN_DRAMA cũng có) → bỏ để không cancel War penalty cho Platoon.
            "concept_boost_styles": [
                "non-linear",
            ],
            "concept_boost_genres": [
                "Science Fiction", "Mystery",
            ],
            "concept_penalty_themes": [
                "crime action tension",  # generic HK crime
                "martial arts", "kung-fu", "buddy-cop",
                "hero-origin", "vigilante origin",
                # Round 6 — Medallion/Transfusion patterns
                "fantasy action", "fantasy humor", "action humor",
                "humor investigation", "trauma romance",
                "drama trauma romance", "crime action drama",
            ],
            "concept_penalty_genres": [
                "War",  # Platoon → War genre = wrong cluster
                "Horror",  # horror ≠ cerebral action
                # Round 6 — Medallion fix
                "Fantasy",  # Fantasy ≠ Nolan-style
                "Comedy",  # action-comedy ≠ cerebral
            ],
            "concept_require_cerebral_axis": True,  # axes cerebral|intel_density ≥ 0.65
            # Round 6 — popcorn axis penalty: ≥ 0.7 = popcorn-heavy (DKR=0.9, Medallion=0.8)
            "concept_popcorn_threshold": 0.7,
            # Round 6 — require intel_density (not just cerebral) — Transfusion intel=0.55
            "concept_min_intel_density": 0.65,
        },
        "reason_policy": {
            "allowed_dims": _TIER1_CEREBRAL_ACTION_VI,
            "blocked_dims": _BLOCKED_FOR_CEREBRAL_ACTION,
            "anti_plot": True,
            "style_template": _STYLE_TEMPLATE_CEREBRAL_ACTION,
            "max_words": 40,
            "min_words": 24,
        },
    },
    HUMAN_DRAMA: {
        "retrieval_policy": {
            "force_family_canon": False,
            "skip_cerebral_canon": False,
            "skip_smartfun_canon": True,
            "suppress_dislike_axes": [],
            "alpha_query": 0.55,
            "include_genres_boost": ["Drama"],
            # Round 2 fix — action/adventure films KHÔNG hợp HUMAN_DRAMA mood
            "exclude_genres_soft": ["Action", "Adventure", "War"],
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.55,  # tăng tiếp 0.35 → 0.55 ép action film rớt khỏi top
            "tone_match_keywords": ["intimate", "contemplative", "tender", "raw", "humanist"],
            "tone_clash_keywords": [
                "spectacle", "blockbuster", "popcorn", "slapstick",
                "cyberpunk", "dystopian", "kid-friendly",
                # Round 2 fix — action/explosion/spy → drop
                "action", "explosion", "high-octane", "espionage",
                "spy", "mạo hiểm", "phấn khích", "extreme",
                "exciting", "adventure", "stunt", "chase",
                "hành động", "phiêu lưu", "siêu anh hùng",
                "kung-fu", "fight", "combat", "martial arts",
            ],
        },
        "reason_policy": {
            "allowed_dims": _TIER1_HUMAN_DRAMA_VI,
            "blocked_dims": _BLOCKED_FOR_HUMAN_DRAMA,
            "anti_plot": True,  # Round 3 Phase 12 — universal anti-plot
            "style_template": _STYLE_TEMPLATE_HUMAN_DRAMA,
            "max_words": 40,
            "min_words": 24,
        },
    },
    # Round 24 — Hybrid multi-aspect: neutral policy. KHÔNG bias 1 axis.
    # allowed_dims rỗng để query-derived vibe_pool (R23) dominate fully.
    # blocked_dims minimal — chỉ chặn dạng filler/cliché, không cross-axis tone.
    # style_template neutral, anti_plot=False (cho phép plot anchor khi cần).
    HYBRID_MULTI_ASPECT: {
        "retrieval_policy": {
            "alpha_query": 0.55,  # cap alpha — strong-profile demote, R24-C
        },
        "rerank_policy": {
            "tone_mismatch_penalty": 0.0,
            "tone_clash_keywords": [],
            "tone_match_keywords": [],
            "concept_boost_themes": [],
            "concept_boost_styles": [],
            "concept_boost_genres": [],
            "concept_penalty_themes": [],
            "concept_penalty_genres": [],
        },
        "reason_policy": {
            "allowed_dims": [],  # query-derived vibe_pool sẽ fill toàn bộ
            "blocked_dims": [
                "filler", "generic", "cliché", "boring", "nhàm chán",
                "tầm thường",
            ],
            "anti_plot": False,
            "style_template": (
                "HYBRID_MULTI_ASPECT style: viết Netflix-style integrate "
                "TẤT CẢ axis của query trong 1 câu. KHÔNG bias 1 genre nào. "
                "Vd Action+Romance → 'chemistry căng thẳng giữa 2 điệp viên '"
                "'đối đầu kinetic' chứ KHÔNG phải 'romance ngọt ngào. Có thêm action'. "
                "Bám query attributes thực — KHÔNG copy tone class."
            ),
            "max_words": 38,
            "min_words": 18,
        },
    },
}


def get_class_config(class_name: Optional[str]) -> Dict[str, Any]:
    """Trả config của class. Fallback COLD_START nếu không match."""
    if not class_name or class_name not in INTENT_CLASS_CONFIGS:
        return INTENT_CLASS_CONFIGS[COLD_START]
    return INTENT_CLASS_CONFIGS[class_name]


# Round 12 — Topic-specific concept_boost augmentation. Khi query có topic
# explicit (space/war/samurai/...), thêm topic terms vào boost_themes của
# bất kỳ class nào — ngăn DARK_CEREBRAL chỉ boost "moral-ambiguity" cho
# space query, mà thêm "starship/galactic/exploration".
_TOPIC_CONCEPT_BOOST: Dict[str, List[str]] = {
    "space": [
        "space", "galaxy", "cosmic", "astronaut", "starship",
        "interstellar", "spaceship", "alien", "exploration",
        "galactic", "orbit", "outer space", "spacecraft",
    ],
    "war": [
        "war", "battle", "combat", "trench", "wwii", "wwi",
        "vietnam war", "soldier", "platoon", "battlefield",
    ],
    "samurai": [
        "samurai", "ronin", "bushido", "feudal japan", "katana",
        "kurosawa", "edo period",
    ],
    "kungfu": [
        "kung fu", "martial arts", "wushu", "hung ga", "wing chun",
        "tai chi", "fighter",
    ],
    "cyberpunk": [
        "cyberpunk", "dystopia", "neon", "hacker", "ai",
        "augmented", "implant", "neuro", "future noir",
    ],
    "mindbender": [
        "non-linear", "reality bending", "puzzle", "twist",
        "memory loop", "paradox", "simulation", "identity",
        "perception",
    ],
    "heist": [
        "heist", "robbery", "caper", "con job", "crew", "vault",
    ],
    "horror": ["horror", "haunted", "exorcism", "paranormal", "supernatural"],
    "zombie": ["zombie", "undead", "outbreak", "survival apocalypse"],
    "vampire": ["vampire", "dracula", "gothic", "blood"],
    "dinosaur": ["dinosaur", "jurassic", "prehistoric", "extinction"],
    "courtroom": ["courtroom", "trial", "attorney", "legal drama", "verdict"],
}


def compute_concept_alignment_penalty(
    aug_themes: str,
    aug_mood: str,
    aug_style: str,
    genres: str,
    aug_axes_raw: Any,
    class_name: Optional[str],
    *,
    query_topic: Optional[str] = None,
    explicit_include_genres: Optional[List[str]] = None,
) -> float:
    """Round 5 Phase 19 — Class-aware concept-alignment penalty.

    Bắt phim leo top vì query_overlap (action/dark) nhưng thiếu signals
    cụ thể của class. Ví dụ CEREBRAL_ACTION cần ≥1 trong: non-linear,
    investigation, identity, memory, mystery — KHÔNG chấp nhận generic
    war-drama (Platoon) hay HK-procedural (Chasing Dragon).

    Round 12 — `query_topic` (space/war/samurai...) augment boost_themes
    với topic-specific terms (KHÔNG replace class boost). Giúp phim đúng
    topic vẫn được trọng số dù không match class boost.

    Returns penalty 0..0.6 (multiplicative: score *= (1 - penalty)).
    """
    cfg = get_class_config(class_name).get("rerank_policy") or {}
    boost_themes = list(cfg.get("concept_boost_themes") or [])
    # Round 12 — Augment với topic-specific terms (chỉ extend, không replace)
    if query_topic and query_topic in _TOPIC_CONCEPT_BOOST:
        boost_themes.extend(_TOPIC_CONCEPT_BOOST[query_topic])
    boost_styles = cfg.get("concept_boost_styles") or []
    boost_genres = cfg.get("concept_boost_genres") or []
    penalty_themes = list(cfg.get("concept_penalty_themes") or [])
    penalty_genres = list(cfg.get("concept_penalty_genres") or [])
    require_cerebral = cfg.get("concept_require_cerebral_axis", False)

    # Round 18 — Suppress class penalty cho genres user explicit include.
    # KOREAN_ROMANCE penalize Thriller/Crime mặc định (chống Burning/Ballerina),
    # nhưng nếu user gõ "romantic action" với include_genres=[Action,Romance,Crime],
    # KHÔNG penalize Crime/Thriller (user explicit muốn). Tránh class config kill
    # legitimate hybrid intent.
    if explicit_include_genres:
        _explicit_lc = {str(g).strip().lower() for g in explicit_include_genres if g}
        penalty_genres = [g for g in penalty_genres
                          if str(g).strip().lower() not in _explicit_lc]
        # Themes cũng vậy: nếu user explicit "action" theme, không penalty "action" theme
        penalty_themes = [t for t in penalty_themes
                          if str(t).strip().lower() not in _explicit_lc]

    if not (boost_themes or penalty_themes or penalty_genres or require_cerebral):
        return 0.0

    themes_l = str(aug_themes or "").lower()
    styles_l = str(aug_style or "").lower()
    genres_l = str(genres or "").lower()

    boost_hits = 0
    for tok in boost_themes:
        if str(tok).lower() in themes_l:
            boost_hits += 1
    for tok in boost_styles:
        if str(tok).lower() in styles_l:
            boost_hits += 1
    for tok in boost_genres:
        if str(tok).lower() in genres_l:
            boost_hits += 1

    pen_hits = 0
    # Penalty themes (substring match — vd "crime action tension" exact phrase)
    for tok in penalty_themes:
        if str(tok).lower() in themes_l:
            pen_hits += 1
    # Penalty genres — match exact "War" / "Crime" alone but NOT "Crime Drama Thriller"
    # tokenize genres và check whole-word
    g_tokens = set(re.split(r"[\s,]+", genres_l))
    for tok in penalty_genres:
        if str(tok).lower() in g_tokens:
            pen_hits += 1

    # aug_axes cerebral signal — nếu class require và pick thiếu cerebral=high
    axis_miss = False
    popcorn_overshoot = 0.0
    intel_density_miss = False
    pop_threshold = cfg.get("concept_popcorn_threshold")
    min_intel = cfg.get("concept_min_intel_density")
    if require_cerebral or pop_threshold is not None or min_intel is not None:
        try:
            ax = (json.loads(aug_axes_raw) if isinstance(aug_axes_raw, str)
                  else dict(aug_axes_raw or {}))
            cerebral = float(ax.get("cerebral", 0) or 0)
            intel_density = float(ax.get("intellectual_density", 0) or 0)
            popcorn = float(ax.get("popcorn", 0) or 0)
            if require_cerebral:
                combined = max(cerebral, intel_density)
                if combined < 0.65:
                    axis_miss = True
            # Round 6 — popcorn axis penalty (Medallion 0.8, DKR 0.9, Transfusion 0.65)
            if pop_threshold is not None and popcorn >= float(pop_threshold):
                # Overshoot 0..0.5 mapped to penalty contribution 0..0.4
                popcorn_overshoot = min(popcorn - float(pop_threshold), 0.5) * 0.8
            # Round 6 — intel_density min check (Transfusion 0.55 → triggers)
            if min_intel is not None and intel_density < float(min_intel):
                intel_density_miss = True
        except (TypeError, ValueError):
            axis_miss = True

    # Score = boost - penalty - axis_miss - popcorn_overshoot - intel_miss
    score = (
        boost_hits * 0.15
        - pen_hits * 0.50
        - (0.3 if axis_miss else 0)
        - popcorn_overshoot
        - (0.2 if intel_density_miss else 0)
    )

    if score >= 0.3:
        return 0.0  # well-aligned, no penalty
    elif score >= 0:
        return 0.0  # neutral
    elif score >= -0.3:
        return 0.30  # mild misalignment (Platoon War-only → drop ~30%)
    elif score >= -0.6:
        return 0.50
    else:
        return 0.65  # severe misalignment (Chasing Dragon-like)


# ─────────────────────────────────────────────────────────────────────────────
# Round 10 — Weighted concept density score ("Nolan Score").
# Khác compute_concept_alignment_penalty (binary +0.15 per hit):
#   - Tag weights khác nhau (reality-bending=2.0, non-linear=1.5, philosophical=1.2)
#   - Trả về score [0, ~8], dùng để HARD GATE (cut candidates), không apply penalty
#   - Caller compare score >= concept_density_min (per-class config)
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_DENSITY_WEIGHTS: Dict[str, float] = {
    # Cerebral signals — heavy weight
    "reality-bending": 2.0,
    "reality bending": 2.0,
    "non-linear": 1.5,
    "non linear": 1.5,
    "nonlinear": 1.5,
    "time-loop": 1.3,
    "time loop": 1.3,
    "time inversion": 1.4,
    "paradox": 1.4,
    "philosophical": 1.2,
    "moral-ambiguity": 1.2,
    "moral ambiguity": 1.2,
    "morally complex": 1.2,
    "morally-complex": 1.2,
    "simulation": 1.2,
    "psychological": 1.0,
    "investigation": 1.0,
    "existential": 1.0,
    "consciousness": 1.1,
    "puzzle": 1.1,
    "identity": 0.9,
    "memory": 0.8,
    "perception": 0.9,
    "institutional": 0.9,
    "institutional-failure": 1.0,
    "institutional-corruption": 1.0,
    "manipulation": 0.8,
    "twist": 0.7,
    "amnesia": 0.9,
    "high-concept": 1.1,
    "high concept": 1.1,
}


def compute_concept_density_score(
    aug_themes: str,
    aug_axes_raw: Any,
    *,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Weighted multi-tag concept score (Round 10 "Nolan Score").

    score = sum(weight[tag] for tag in weights if tag in aug_themes)
            * (1 + 0.5 * max(cerebral, intellectual_density))

    Inception (non-linear, reality-bending, philosophical, dream layers) +
    cerebral=0.95 → score ≈ (2.0+1.5+1.2)*(1+0.5*0.95) ≈ 7.18.
    Grown Ups (comedy, friendship) + cerebral=0.15 → score ≈ 0.0.
    """
    w = weights or _DEFAULT_DENSITY_WEIGHTS
    th = str(aug_themes or "").lower()
    score = 0.0
    for tag, weight in w.items():
        if tag.lower() in th:
            score += weight
    # Axis multiplier — phim có cerebral/intel cao được boost lên 1.5x
    try:
        if isinstance(aug_axes_raw, str):
            ax = json.loads(aug_axes_raw) if aug_axes_raw else {}
        else:
            ax = dict(aug_axes_raw or {})
        cer = float(ax.get("cerebral", 0) or 0)
        intel = float(ax.get("intellectual_density", 0) or 0)
        score *= (1.0 + 0.5 * max(cer, intel))
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return score


def compute_tone_consistency_penalty(
    aug_mood: str,
    class_name: Optional[str],
) -> float:
    """Trả về penalty (0..1) cho pick có aug_mood clash với class.

    Áp dụng MULTIPLICATIVE: new_score = old_score * (1 - penalty).
    Animatrix aug_mood='dystopian dark' + class=FUN_ANIMATION → penalty=0.30.
    """
    cfg = get_class_config(class_name).get("rerank_policy", {})
    clash_kws = cfg.get("tone_clash_keywords") or []
    if not clash_kws:
        return 0.0
    mood_lower = str(aug_mood or "").lower()
    if not mood_lower:
        return 0.0
    hits = sum(1 for kw in clash_kws if str(kw).lower() in mood_lower)
    if hits == 0:
        return 0.0
    penalty = float(cfg.get("tone_mismatch_penalty") or 0.0)
    # Multi-hit chỉ cap tại penalty cấu hình (không cộng dồn vô tận)
    return min(penalty * (1.0 + 0.3 * (hits - 1)), penalty * 1.6)


# ─────────────────────────────────────────────────────────────────────────────
# R39-A — Intent Axis Router (fetch / explore / hybrid)
# Secondary axis trên 11 class taxonomy hiện tại. Drives per-axis weight policy
# ở Phase 2. Logic: spec + entity anchors → axis. Pure read-only signal trên
# intent dict — không mutate; caller stash kết quả vào intent["_intent_axis"].
# ─────────────────────────────────────────────────────────────────────────────

INTENT_AXIS_FETCH = "fetch"
INTENT_AXIS_EXPLORE = "explore"
INTENT_AXIS_HYBRID = "hybrid"


def derive_intent_axis(intent: Optional[Dict[str, Any]], spec_score: Optional[float]) -> str:
    """Trả về fetch/explore/hybrid dựa trên specificity + entity anchors.

    fetch — query rất cụ thể (similar_to / director / spec≥0.80 + entities)
    explore — query rất rộng (spec<0.45 + ít theme/genre)
    hybrid — mặc định (spec trung bình)

    R42-A — Explicit mood signal (`_query_mood_explicit` set to light/dark)
    forces axis=fetch regardless of spec. Rationale: "Phim hài hước vui nhộn"
    has unambiguous comedy intent but low spec_score (only 1 genre extracted)
    → was classified as explore → alpha capped 0.50 → profile (cerebral
    Inception/Fight Club) bleeds in. With explicit mood, query MUST dominate.
    """
    import os
    intent = intent or {}
    try:
        fetch_spec = float(os.getenv("V2_INTENT_AXIS_FETCH_SPEC") or "0.80")
    except ValueError:
        fetch_spec = 0.80
    try:
        explore_spec = float(os.getenv("V2_INTENT_AXIS_EXPLORE_SPEC") or "0.45")
    except ValueError:
        explore_spec = 0.45

    has_exact = bool(intent.get("similar_to") or intent.get("title_anchor"))
    has_director = bool(intent.get("directors"))
    has_year = bool(
        intent.get("year")
        or (intent.get("hard_filters") or {}).get("min_year")
        or (intent.get("hard_filters") or {}).get("max_year")
    )
    n_genres = len(intent.get("include_genres") or (intent.get("hard_filters") or {}).get("include_genres") or [])
    n_themes = len(intent.get("themes") or [])

    s = float(spec_score) if spec_score is not None else 0.5

    if has_exact or has_director:
        return INTENT_AXIS_FETCH
    # R42-A — Explicit query mood (light/dark/comedy) forces fetch axis.
    # Rule-based fix for "Phim hài hước vui nhộn" profile-bleed case.
    if (os.getenv("V2_EXPLICIT_MOOD_FORCES_FETCH") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        if intent.get("_query_mood_explicit") in ("light", "dark"):
            return INTENT_AXIS_FETCH
    if s >= fetch_spec and (has_year or n_genres >= 2):
        return INTENT_AXIS_FETCH
    if s < explore_spec and n_themes <= 1 and n_genres <= 1:
        return INTENT_AXIS_EXPLORE
    return INTENT_AXIS_HYBRID


# ─────────────────────────────────────────────────────────────────────────────
# R39-B — Per-Axis Weight Policy
# Per (intent_axis × signal) multiplier table. Applied ON TOP of existing
# V2_* weights — không thay thế. Stages multiply env weight by scale.
# alpha_floor/ceiling clamp alpha_query after piecewise curve.
# subgenre_hard_cap: max same-subgenre count in top-K (Phase 3).
# ─────────────────────────────────────────────────────────────────────────────

INTENT_AXIS_POLICY: Dict[str, Dict[str, float]] = {
    INTENT_AXIS_FETCH: {
        "alpha_floor": 0.70,
        "taste_vec_scale": 0.50,
        "cooccur_scale": 0.80,
        "axes_scale": 0.80,
        "user_taste_inject_scale": 0.35,
        "subgenre_hard_cap": 4,
        # R40-A: canon scales — fetch keeps canon at full strength.
        "canon_inject_scale": 1.00,
        "canon_boost_scale": 1.00,
    },
    INTENT_AXIS_HYBRID: {
        "alpha_floor": 0.50,
        "alpha_ceiling": 0.65,
        "taste_vec_scale": 1.00,
        "cooccur_scale": 1.00,
        "axes_scale": 1.00,
        "user_taste_inject_scale": 1.00,
        "subgenre_hard_cap": 2,
        # R41-B: canon further de-bias — hybrid query still showed 5/5 chinese
        # period despite R40 scaling 0.40/0.30. Lower to 0.20/0.15 + cap inject
        # count to 8 + cap existing-match boost count to 3. Combined with
        # dynamic shrink when axis pref ≥3 → effective scale 0.10/0.075.
        "canon_inject_scale": 0.20,
        "canon_boost_scale": 0.15,
        "canon_max_inject": 8,
        "canon_max_existing_boost": 3,
    },
    INTENT_AXIS_EXPLORE: {
        "alpha_floor": 0.35,
        "alpha_ceiling": 0.50,
        "taste_vec_scale": 1.40,
        "cooccur_scale": 1.20,
        "axes_scale": 1.20,
        "user_taste_inject_scale": 1.50,
        "subgenre_hard_cap": 2,
        # R40-A: explore axis essentially skips canon (≤epsilon → caller bypass).
        "canon_inject_scale": 0.10,
        "canon_boost_scale": 0.10,
    },
}


def get_axis_policy(axis: Optional[str]) -> Dict[str, float]:
    """Safe lookup — luôn trả về policy dict (default hybrid)."""
    if not axis or axis not in INTENT_AXIS_POLICY:
        return INTENT_AXIS_POLICY[INTENT_AXIS_HYBRID]
    return INTENT_AXIS_POLICY[axis]


# ─────────────────────────────────────────────────────────────────────────────
# R46-A — QUERY ARCHETYPE LAYER.
# Orthogonal classification with intent_class + intent_axis. Where:
#   - intent_class answers: "what GENRE/TONE does the user want?"
#   - intent_axis answers:  "how SPECIFIC is the intent?" (fetch/explore/hybrid)
#   - archetype answers:   "what STRUCTURAL job is the query doing?"
# Industry parallels: Netflix Query Mode, Spotify Query Archetype, Bing Query
# Intent Class. Modulates 7 strategy knobs from a single source of truth.
# ─────────────────────────────────────────────────────────────────────────────

ARCHETYPE_LOOKUP = "LOOKUP"
ARCHETYPE_MOOD_BROWSE = "MOOD_BROWSE"
ARCHETYPE_THEME_DEEP = "THEME_DEEP"
ARCHETYPE_DISCOVERY = "DISCOVERY"

QUERY_ARCHETYPES = (
    ARCHETYPE_LOOKUP, ARCHETYPE_MOOD_BROWSE, ARCHETYPE_THEME_DEEP, ARCHETYPE_DISCOVERY,
)


ARCHETYPE_POLICY: Dict[str, Dict[str, Any]] = {
    ARCHETYPE_LOOKUP: {
        # User typed specific title / director / similar_to. Honor it.
        "alpha_floor": 0.80,
        "diversity_lambda_scale": 1.25,
        "novelty_boost": 0.00,
        "watchability_weight": 0.06,
        "popular_floor_vote_count": 100,
        "canon_inject_scale_mult": 1.30,
        "aspect_slot_fill": False,
        "slot_template": None,
        # R47-C — ranking weights (multipliers on existing stages)
        "quality_weight": 0.05,
        "recency_weight": 0.00,
        "popularity_weight": 0.05,
        # R47-D — candidate bucket: minimum release year for retrieval filter
        "excluded_min_year": None,  # LOOKUP keeps all eras
        # R48-A — alpha CEILING (clamp from above so query never overwhelms
        # profile beyond a point appropriate for the archetype).
        "alpha_ceiling": 0.92,
        # R48-C → R52-A — user anchor (taste similarity) blend weight.
        # LOOKUP wants query to dominate; anchor 0.08 adds slight tie-break.
        # R52-A bumped 0.06→0.08 (envelope: V2_ANCHOR_WEIGHT_LOOKUP env override).
        "anchor_weight": 0.08,
    },
    ARCHETYPE_MOOD_BROWSE: {
        # User typed mood/genre, wants representative top-K of that vibe.
        # R48-A — floor lowered 0.65 → 0.45 (per live trace ml_23 "lãng mạn
        # giải trí": alpha 0.708 was killing profile, letting teen-romance
        # The Kissing Booth 2 outrank smart romcom for user with cerebral
        # taste anchor). Ceiling 0.62 caps any upstream curve from over-
        # weighting query when profile signal is strong.
        "alpha_floor": 0.45,
        "alpha_ceiling": 0.62,
        "diversity_lambda_scale": 0.85,
        "novelty_boost": 0.02,
        "watchability_weight": 0.10,
        "popular_floor_vote_count": 200,
        "canon_inject_scale_mult": 1.00,
        "aspect_slot_fill": False,
        "slot_template": ["popular", "fresh", "classic", "personalized", "wildcard"],
        "quality_weight": 0.12,
        "recency_weight": 0.20,
        "popularity_weight": 0.20,
        "excluded_min_year": 1980,  # drop Silent Hollywood / Classic-era
        # R48-C → R52-A — MOOD queries benefit most from anchor: query is
        # loose (light/dark/feel-good) so user's smartness/realism axis taste
        # provides the differentiator between teen and adult romance.
        # R52-A bumped 0.22→0.30 (user feedback: feels light). Env override:
        # V2_ANCHOR_WEIGHT_MOOD. MOOD_BROWSE_RELAX subtype (R52-B) overrides
        # this to 0.40 for explicit relax-mood queries (giải trí/thư giãn).
        "anchor_weight": 0.30,
    },
    ARCHETYPE_THEME_DEEP: {
        # Multi-genre / theme-rich query — coverage matters.
        "alpha_floor": 0.55,
        "alpha_ceiling": 0.78,
        "diversity_lambda_scale": 0.90,
        "novelty_boost": 0.03,
        "watchability_weight": 0.12,
        "popular_floor_vote_count": 300,
        "canon_inject_scale_mult": 0.80,
        "aspect_slot_fill": True,
        "slot_template": ["popular", "classic", "personalized", "fresh", "wildcard"],
        "quality_weight": 0.15,
        "recency_weight": 0.10,
        "popularity_weight": 0.10,
        "excluded_min_year": 1970,
        # R52-A bumped 0.18→0.24 (env V2_ANCHOR_WEIGHT_THEME).
        "anchor_weight": 0.24,
    },
    ARCHETYPE_DISCOVERY: {
        # Vague query. Lean on profile + popular safe picks.
        "alpha_floor": 0.40,
        "alpha_ceiling": 0.55,
        "diversity_lambda_scale": 0.70,
        "novelty_boost": 0.05,
        "watchability_weight": 0.15,
        "popular_floor_vote_count": 150,
        "canon_inject_scale_mult": 0.60,
        "aspect_slot_fill": True,
        "slot_template": ["popular", "fresh", "hidden_gem", "personalized", "wildcard"],
        "quality_weight": 0.18,
        "recency_weight": 0.15,
        "popularity_weight": 0.25,
        "excluded_min_year": 1990,  # DISCOVERY query, lean modern
        # R48-C → R52-A — DISCOVERY: profile/anchor IS the signal when
        # query is vague. R52-A bumped 0.30→0.38 (env V2_ANCHOR_WEIGHT_DISCOVERY).
        "anchor_weight": 0.38,
    },
}


# R52-B — Archetype SUB-TYPE overrides. Same shape as ARCHETYPE_POLICY but
# only the keys we want to override are set; consumers merge `{**base, **override}`.
# Subtype is determined by `derive_archetype_subtype()` below. Default: None.
ARCHETYPE_POLICY_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # User said "giải trí / thư giãn / nhẹ nhàng / cuối tuần / dễ xem" —
    # a tighter cap on query weight + heavier taste anchor for relax mode.
    # User wants curated modern feel-good, not 1980s classics.
    "MOOD_BROWSE_RELAX": {
        "alpha_ceiling": 0.50,      # base MOOD = 0.62 — clamp harder
        "anchor_weight": 0.40,      # base MOOD R52-A = 0.30 — lean into taste
        "quality_weight": 0.18,     # base MOOD = 0.12 — curated quality matters
        "excluded_min_year": 2000,  # base MOOD = 1980 — modern feel-good only
        # R53-F — bump inner taste_vec_blended weight 30% on top of base R53-F
        # 0.55 + axis multiplier. For relax queries on cerebral users, that
        # produces effective w in [0.36, 0.65] depending on axis.
        "taste_blend_boost": 1.30,
    },
}


def derive_archetype_subtype(
    archetype: Optional[str],
    intent: Optional[Dict[str, Any]],
    query_text: Optional[str] = None,
) -> Optional[str]:
    """R52-B — Annotate a MOOD_BROWSE query as MOOD_BROWSE_RELAX when explicit
    relaxation tokens are present (giải trí, thư giãn, nhẹ nhàng, dễ xem,
    cuối tuần). Returns None for other archetypes / no signal.

    Detection reuses the existing `_COZY_TOKENS` bag (Round 9 + R42-A) and the
    same `_collect_query_blob` + `_has_any` machinery used by the parent
    classifier so token coverage is consistent.
    """
    if archetype != ARCHETYPE_MOOD_BROWSE:
        return None
    if not intent and not query_text:
        return None
    try:
        blob = _collect_query_blob(intent or {}, query_text)
        if _has_any(blob, _COZY_TOKENS):
            return "MOOD_BROWSE_RELAX"
    except Exception:
        return None
    return None


def derive_query_archetype(
    intent: Optional[Dict[str, Any]],
    query_text: Optional[str] = None,
    clarity_info: Optional[Dict[str, Any]] = None,
) -> str:
    """R46-A — Classify a query by structural job (orthogonal to content class).

    Decision order:
      1. similar_to / title_anchor / directors → LOOKUP
      2. explicit mood + ≤1 genre              → MOOD_BROWSE
      3. ≥2 genres + clarity ≥ 0.55            → THEME_DEEP
      4. clarity < 0.40                        → DISCOVERY
      5. fallback                              → MOOD_BROWSE
    """
    intent = intent or {}
    clarity_info = clarity_info or {}
    if intent.get("similar_to") or intent.get("title_anchor") or intent.get("directors"):
        return ARCHETYPE_LOOKUP
    hf = intent.get("hard_filters") or {}
    n_genres = len(intent.get("include_genres") or hf.get("include_genres") or [])
    has_mood = bool(intent.get("_query_mood_explicit"))
    try:
        clarity = float(clarity_info.get("clarity") or 0.0)
    except (TypeError, ValueError):
        clarity = 0.0
    if has_mood and n_genres <= 1:
        return ARCHETYPE_MOOD_BROWSE
    if n_genres >= 2 and clarity >= 0.55:
        return ARCHETYPE_THEME_DEEP
    if clarity < 0.40:
        return ARCHETYPE_DISCOVERY
    return ARCHETYPE_MOOD_BROWSE


def get_archetype_policy(
    archetype: Optional[str],
    subtype: Optional[str] = None,
) -> Dict[str, Any]:
    """Safe lookup — returns MOOD_BROWSE policy when archetype unknown.

    R52-B — When `subtype` is set and has an entry in ARCHETYPE_POLICY_OVERRIDES,
    overlays the override fields onto the base archetype policy. Otherwise
    returns the base policy unchanged.
    """
    if not archetype or archetype not in ARCHETYPE_POLICY:
        base = ARCHETYPE_POLICY[ARCHETYPE_MOOD_BROWSE]
    else:
        base = ARCHETYPE_POLICY[archetype]
    if subtype and subtype in ARCHETYPE_POLICY_OVERRIDES:
        return {**base, **ARCHETYPE_POLICY_OVERRIDES[subtype]}
    return base


# ─────────────────────────────────────────────────────────────────────────────
# R40-C — Query→Axis preference extractor (rule-based, no LLM cost).
# Mở rộng `aspect_active_count` từ 3 (genres+mood+themes+langs) lên 5-8 bằng
# cách extract axis preferences từ query text. Output dict được stash vào
# intent["_query_axis_pref"] để stage scoring sau dùng làm signal khác biệt
# Dragon (action 0.85, slow 0.4) vs Hero (action 0.7, slow 0.8, cerebral 0.6).
# Axis names khớp với schema 8 axes trong final_metadata_augmented.csv `aug_axes`.
# ─────────────────────────────────────────────────────────────────────────────

AXIS_TOKEN_MAP: Dict[str, List[str]] = {
    "action_intensity": [
        "hành động", "cháy nổ", "đánh đấm", "kungfu", "võ thuật", "đấu võ",
        "action", "intense", "fight", "fighting", "martial arts", "kung fu", "explosive",
    ],
    "cerebral": [
        "thông minh", "đầu óc", "trí tuệ", "trí não", "ngược dòng thời gian",
        "cerebral", "mind-bending", "mindbending", "brainy", "intellectual",
        "puzzle", "twist",
    ],
    "slow_burn": [
        "chậm", "sâu lắng", "tâm trạng", "trầm", "buồn lặng",
        "slow", "contemplative", "character study", "slow burn", "slowburn", "meditative",
    ],
    "moral_complexity": [
        "đạo đức", "mâu thuẫn", "xám", "phản diện", "anti hero",
        "grey", "moral", "ambiguous", "morally", "ethics",
    ],
    "popcorn": [
        "giải trí", "nhẹ nhàng", "vui vẻ", "blockbuster",
        "popcorn", "fun", "easy-watch", "easywatch", "lighthearted", "feel-good",
    ],
    "realism": [
        "thực tế", "đời thường", "đời sống",
        "realistic", "grounded", "docudrama", "naturalistic", "true story", "based on",
    ],
    "emotional_temp": [
        "lãng mạn", "tình cảm", "ấm áp", "cảm động",
        "romance", "romantic", "warm", "cold", "melancholic", "emotional", "tender",
    ],
    "intellectual_density": [
        "sâu sắc", "triết học", "ý nghĩa", "hàm sâu",
        "philosophical", "dense", "layered", "thematic", "profound",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# R43-A — Query Semantic Profile (12-dim).
# Extends the 8-axis AXIS_TOKEN_MAP with mood/tone/genre signals for the wider
# semantic vector used by spec_tier (Phase 2) + profile dim suppression (Phase
# 3). Token bags cover both VN + EN.
# ─────────────────────────────────────────────────────────────────────────────

QUERY_SEMANTIC_AXES_12: List[str] = [
    # Tone (7)
    "feel_good", "dark", "fun", "emotional", "suspense", "melancholy", "nostalgic_retro",
    # Cognitive density (5)
    "cerebral", "intellectual", "popcorn", "mystery_puzzle", "surreal_absurd",
    # Pacing (2)
    "slow_burn", "action_intensity",
    # Visual style (3)
    "stylish_visual", "gritty_raw", "vibrant_colorful",
    # Theme/Genre — content type (8)
    "romance", "drama", "horror", "fantasy_magical",
    "crime_underworld", "war_military", "sports_competition", "musical_song",
    # Setting (3)
    "historical_period", "scifi_futuristic", "urban_modern",
    # Subject (5)
    "epic_scale", "family_friendly", "coming_of_age",
    "biographical_true", "political_social",
    # Motif (5)
    "heist_caper", "revenge_vengeance", "survival_wilderness",
    "courtroom_legal", "road_trip_journey",
    # Audience target / origin (3)
    "arthouse_prestige", "korean_kdrama", "anime_japanese",
    # R47-E: Experience / watch-context axes (4)
    "easy_watch", "weekend_relax", "watch_with_partner", "low_commitment",
]
# 45 axes (41 + R47-E 4 experience) — maximum coverage for universal query
# handling including HOW user wants to watch (not just what).

AXIS_TOKEN_MAP_12: Dict[str, List[str]] = {
    # ─── TONE ───
    "feel_good": [
        "ấm áp", "am ap", "nhẹ nhàng", "nhe nhang", "ngọt ngào", "ngot ngao",
        "tươi sáng", "tuoi sang", "lạc quan", "lac quan",
        "giải trí", "giai tri", "cuối tuần", "cuoi tuan", "thư giãn", "thu gian",
        "feel-good", "feel good", "warm", "uplifting", "heartwarming",
        "wholesome", "cozy", "easy-watch", "easywatch", "easy watch",
        "weekend", "entertainment", "chill", "relax",
    ],
    "dark": [
        "tăm tối", "tam toi", "u ám", "u am", "đen tối", "den toi",
        "nặng đô", "nang do", "đẫm máu", "dam mau",
        "dark", "bleak", "noir", "neo-noir", "grim", "harrowing",
        "depressing", "nihilistic", "disturbing", "brutal", "violent",
    ],
    "fun": [
        "hài", "hai", "hài hước", "hai huoc", "vui", "vui vẻ", "vui ve",
        "vui nhộn", "vui nhon", "ngộ nghĩnh", "ngo nghinh",
        "dí dỏm", "di dom", "dễ thương", "de thuong",
        "fun", "funny", "comedy", "comedic", "hilarious", "playful",
        "witty", "quirky", "cute", "cheerful",
    ],
    "emotional": [
        "cảm động", "cam dong", "xúc động", "xuc dong", "ấm lòng", "am long",
        "tear-jerker", "tear jerker", "heartfelt", "poignant", "moving",
        "emotional", "tender", "touching",
    ],
    "suspense": [
        "căng thẳng", "cang thang", "hồi hộp", "hoi hop", "giật gân", "giat gan",
        "ly kỳ", "ly ky", "ngột ngạt", "ngot ngat",
        "suspense", "suspenseful", "tense", "tension", "thriller", "edge-of-seat",
        "nail-biting", "thrilling", "intense",
    ],
    "melancholy": [
        "buồn", "buon", "u sầu", "u sau", "trầm buồn", "tram buon", "bi thương", "bi thuong",
        "melancholy", "melancholic", "bittersweet", "wistful", "sorrowful", "somber",
    ],

    # ─── COGNITIVE ───
    "cerebral": [
        "thông minh", "thong minh", "đầu óc", "dau oc", "trí tuệ", "tri tue",
        "cerebral", "mind-bending", "mindbending", "brainy",
        "twist", "thinking", "complex",
    ],
    "intellectual": [
        "sâu sắc", "sau sac", "triết học", "triet hoc", "ý nghĩa", "y nghia",
        "philosophical", "dense", "layered", "thematic", "profound",
        "metaphysical", "existential", "intellectual",
    ],
    "popcorn": [
        "blockbuster", "phim bom tấn", "phim bom tan",
        "popcorn", "mass appeal", "mainstream",
    ],
    "mystery_puzzle": [
        "bí ẩn", "bi an", "điều tra", "dieu tra", "án mạng", "an mang",
        "mystery", "detective", "whodunit", "puzzle", "investigation",
        "clue", "enigma", "unsolved",
    ],

    # ─── PACING ───
    "slow_burn": [
        "chậm rãi", "cham rai", "sâu lắng", "sau lang", "trầm", "tram",
        "slow", "slow-burn", "slow burn", "contemplative", "meditative",
        "character study", "slice of life",
    ],
    "action_intensity": [
        "hành động", "hanh dong", "cháy nổ", "chay no", "đánh đấm", "danh dam",
        "võ thuật", "vo thuat", "kungfu", "kung fu", "kung-fu", "đấu võ", "dau vo",
        "action", "fight", "fighting", "martial arts",
        "explosive", "chase", "shootout",
    ],

    # ─── VISUAL ───
    "stylish_visual": [
        "đẹp mắt", "dep mat", "hoành tráng", "hoanh trang", "lung linh", "lung linh",
        "stylish", "aesthetic", "visually stunning", "beautifully shot",
        "cinematic", "lush", "gorgeous", "atmospheric", "moody",
    ],
    "gritty_raw": [
        "trần trụi", "tran trui", "khắc nghiệt", "khac nghiet", "thô ráp", "tho rap",
        "gritty", "raw", "visceral", "unflinching", "uncompromising",
        "urban", "street-level", "rough",
    ],

    # ─── THEME / GENRE ───
    "romance": [
        "lãng mạn", "lang man", "tình cảm", "tinh cam", "yêu nhau", "yeu nhau",
        "tình yêu", "tinh yeu", "romance", "romantic", "love story",
        "rom-com", "romcom", "rom com",
    ],
    "drama": [
        "drama", "tâm lý", "tam ly", "character driven", "character-driven",
        "kịch tính", "kich tinh", "human drama",
    ],
    "horror": [
        "kinh dị", "kinh di", "ma quái", "ma quai", "ám ảnh", "am anh",
        "horror", "scary", "frightening", "terrifying", "haunting",
        "slasher", "gore", "supernatural",
    ],
    "fantasy_magical": [
        "phép thuật", "phep thuat", "ma thuật", "ma thuat", "thần thoại", "than thoai",
        "tiên cảnh", "tien canh",
        "fantasy", "magical", "mythical", "wizard", "dragon", "fairy",
        "enchanted", "spell", "magic", "sorcerer",
    ],

    # ─── SETTING ───
    "historical_period": [
        "cổ trang", "co trang", "lịch sử", "lich su", "thời xưa", "thoi xua",
        "historical", "period", "period piece", "medieval", "victorian",
        "ancient", "feudal", "renaissance", "regency", "edwardian",
    ],
    "scifi_futuristic": [
        "khoa học viễn tưởng", "khoa hoc vien tuong", "viễn tưởng", "vien tuong",
        "tương lai", "tuong lai", "vũ trụ", "vu tru", "ngoài hành tinh", "ngoai hanh tinh",
        "sci-fi", "scifi", "science fiction", "futuristic", "cyberpunk",
        "dystopian", "post-apocalyptic", "space opera", "alien", "robot",
        "artificial intelligence", "trí tuệ nhân tạo", "tri tue nhan tao",
        # R43-A: removed standalone "ai" — matches "kar-wai" inside auteur names.
    ],

    # ─── SUBJECT ───
    "epic_scale": [
        "sử thi", "su thi", "hoành tráng", "hoanh trang", "vĩ đại", "vi dai",
        "epic", "grand", "sweeping", "monumental", "majestic", "saga",
        "trilogy", "blockbuster", "spectacle",
    ],
    "family_friendly": [
        "trẻ em", "tre em", "gia đình", "gia dinh", "thiếu nhi", "thieu nhi",
        "family", "kid-friendly", "kids", "child", "children", "family-friendly",
        "wholesome", "all ages", "G-rated", "PG",
    ],

    # ─── TONE (added) ───
    "nostalgic_retro": [
        "hoài niệm", "hoai niem", "ngày xưa", "ngay xua", "kỷ niệm", "ky niem",
        "tuổi thơ", "tuoi tho", "thập niên 80", "thap nien 80",
        "thập niên 90", "thap nien 90",
        "nostalgic", "nostalgia", "retro", "vintage", "80s", "90s",
        "throwback", "yesteryear", "old-school", "classic-era",
    ],

    # ─── COGNITIVE (added) ───
    "surreal_absurd": [
        "siêu thực", "sieu thuc", "kỳ quặc", "ky quac", "lạ lùng", "la lung",
        "phi lý", "phi ly",
        "surreal", "surrealist", "absurd", "absurdist", "weird", "bizarre",
        "dreamlike", "abstract", "experimental", "avant-garde",
    ],

    # ─── VISUAL (added) ───
    "vibrant_colorful": [
        "đầy màu sắc", "day mau sac", "sống động", "song dong", "rực rỡ", "ruc ro",
        "tươi tắn", "tuoi tan",
        "vibrant", "colorful", "lush", "saturated", "kaleidoscopic",
        "vivid", "bright", "playful palette",
    ],

    # ─── THEME / GENRE (added) ───
    "crime_underworld": [
        "tội phạm", "toi pham", "giới ngầm", "gioi ngam", "mafia", "xã hội đen", "xa hoi den",
        "băng đảng", "bang dang", "trộm cướp", "trom cuop",
        "crime", "criminal", "gangster", "mob", "underworld", "yakuza",
        "cartel", "syndicate", "racketeer",
    ],
    "war_military": [
        "chiến tranh", "chien tranh", "trận chiến", "tran chien", "quân đội", "quan doi",
        "lính", "linh", "thế chiến", "the chien", "chiến trường", "chien truong",
        "war", "military", "battlefield", "soldier", "wwii", "wwi",
        "vietnam war", "civil war", "combat", "platoon",
    ],
    "sports_competition": [
        "thể thao", "the thao", "bóng đá", "bong da", "võ đài", "vo dai",
        "thi đấu", "thi dau", "quyền anh", "quyen anh",
        "sport", "sports", "boxing", "football", "basketball", "tennis",
        "wrestling", "mma", "olympic", "championship", "underdog",
    ],
    "musical_song": [
        "nhạc kịch", "nhac kich", "ca nhạc", "ca nhac", "âm nhạc", "am nhac",
        "ban nhạc", "ban nhac", "ca sĩ", "ca si",
        "musical", "music", "singing", "band", "song", "rock",
        "jazz", "broadway", "concert", "rhapsody",
    ],

    # ─── SETTING (added) ───
    "urban_modern": [
        "thành phố", "thanh pho", "đô thị", "do thi", "hiện đại", "hien dai",
        "đường phố", "duong pho",
        "urban", "city", "metropolis", "modern", "contemporary",
        "downtown", "street-level", "new york", "tokyo",
    ],

    # ─── SUBJECT (added) ───
    "coming_of_age": [
        "trưởng thành", "truong thanh", "tuổi mới lớn", "tuoi moi lon",
        "thiếu niên", "thieu nien", "thanh xuân", "thanh xuan",
        "coming-of-age", "coming of age", "teen", "teenage", "youth",
        "adolescence", "high school", "bildungsroman",
    ],
    "biographical_true": [
        "tiểu sử", "tieu su", "có thật", "co that", "dựa trên", "dua tren",
        "nhân vật thật", "nhan vat that", "đời thực", "doi thuc",
        "biopic", "biographical", "biography", "true story", "based on",
        "real-life", "docudrama", "non-fiction",
    ],
    "political_social": [
        "chính trị", "chinh tri", "xã hội", "xa hoi", "công lý", "cong ly",
        "đấu tranh", "dau tranh", "tham nhũng", "tham nhung",
        "political", "politics", "social", "social justice", "activism",
        "corruption", "government", "policy", "election", "protest",
    ],

    # ─── MOTIF (added) ───
    "heist_caper": [
        "vụ cướp", "vu cuop", "cướp ngân hàng", "cuop ngan hang",
        "trộm siêu đẳng", "trom sieu dang", "cướp tinh vi", "cuop tinh vi",
        "heist", "caper", "bank robbery", "con artist", "scam",
        "ocean's", "score", "the score",
    ],
    "revenge_vengeance": [
        "trả thù", "tra thu", "báo thù", "bao thu", "rửa hận", "rua han",
        "phục hận", "phuc han",
        "revenge", "vengeance", "vendetta", "retribution", "payback",
        "kill bill", "john wick", "avenged",
    ],
    "survival_wilderness": [
        "sinh tồn", "sinh ton", "hoang dã", "hoang da", "rừng sâu", "rung sau",
        "sa mạc", "sa mac", "đảo hoang", "dao hoang",
        "survival", "wilderness", "stranded", "castaway",
        "the revenant", "into the wild", "127 hours", "desert",
    ],
    "courtroom_legal": [
        "phiên tòa", "phien toa", "luật sư", "luat su", "tòa án", "toa an",
        "công tố", "cong to", "bào chữa", "bao chua",
        "courtroom", "lawyer", "legal", "trial", "attorney", "judge",
        "law firm", "verdict", "testimony", "12 angry men",
    ],
    "road_trip_journey": [
        "hành trình", "hanh trinh", "phiêu lưu", "phieu luu", "chuyến đi", "chuyen di",
        "đường xa", "duong xa",
        "road trip", "road-trip", "journey", "voyage", "expedition",
        "on the road", "thelma & louise", "wanderlust",
    ],

    # ─── AUDIENCE / ORIGIN (added) ───
    "arthouse_prestige": [
        "nghệ thuật", "nghe thuat", "phim nghệ thuật", "phim nghe thuat",
        "tác giả", "tac gia", "indie", "đạo diễn", "dao dien",
        "art-house", "arthouse", "art film", "auteur", "prestige",
        "festival", "cannes", "berlin", "venice", "criterion",
        "tarkovsky", "kubrick", "kar-wai", "haneke",
    ],
    "korean_kdrama": [
        "phim hàn", "phim han", "hàn quốc", "han quoc", "kdrama", "k-drama",
        "korean", "korea", "k-pop", "seoul", "park chan-wook",
        "bong joon-ho", "kim jee-woon",
    ],
    "anime_japanese": [
        "anime", "phim hoạt hình nhật", "phim hoat hinh nhat",
        "ghibli", "miyazaki", "shinkai", "manga",
        "japanese animation", "japan", "tokyo", "studio ghibli",
    ],

    # ─── R47-E: EXPERIENCE / WATCH-CONTEXT AXES ───
    # User trace insight: "phim lãng mạn giải trí" is NOT searching the
    # romance genre — it's searching the WATCHING EXPERIENCE. Add 4 axes that
    # describe HOW user wants to watch, not WHAT to watch.
    "easy_watch": [
        "dễ xem", "de xem", "đơn giản", "don gian", "nhẹ nhàng", "nhe nhang",
        "không cần suy nghĩ", "khong can suy nghi", "không tốn não", "khong ton nao",
        "thoải mái", "thoai mai",
        "easy watch", "easy-watch", "easywatch", "light watch",
        "no-brainer", "comfortable", "undemanding", "mindless fun",
    ],
    "weekend_relax": [
        "cuối tuần", "cuoi tuan", "thư giãn", "thu gian", "thư giản", "thu gian",
        "buổi tối", "buoi toi", "tối nay", "toi nay", "tối thứ bảy", "toi thu bay",
        "weekend", "saturday night", "friday night", "chill", "relax",
        "after work", "wind down", "downtime", "kick back",
    ],
    "watch_with_partner": [
        "xem cùng người yêu", "xem cung nguoi yeu", "hẹn hò", "hen ho",
        "phim hẹn hò", "phim hen ho", "tối lãng mạn", "toi lang man",
        "cùng bạn gái", "cung ban gai", "cùng bạn trai", "cung ban trai",
        "date night", "date movie", "with partner", "with girlfriend",
        "with boyfriend", "romantic night", "couples movie",
    ],
    "low_commitment": [
        "phim ngắn", "phim ngan", "không dài", "khong dai", "không phải xem hết",
        "khong phai xem het", "phim độc lập", "phim doc lap",
        "standalone", "self-contained", "no sequels", "no commitment",
        "short film", "under 2 hours", "single film",
    ],
}


def _count_axis_hits(query: Optional[str]) -> Dict[str, int]:
    """R43-B helper — raw hit count per axis (un-normalized, multi-hit allowed).
    Used by clarity scoring (vs. capped weight via compute_query_semantic_profile).
    """
    q = (query or "").lower()
    if not q:
        return {}
    out: Dict[str, int] = {}
    for axis, toks in AXIS_TOKEN_MAP_12.items():
        hits = sum(1 for t in toks if t in q)
        if hits:
            out[axis] = hits
    return out


# Axes that conflict semantically — having both active drops clarity.
_AXIS_CONFLICTS: List[Tuple[str, str]] = [
    ("feel_good", "dark"),
    ("fun", "dark"),
    ("fun", "melancholy"),
    ("family_friendly", "dark"),
    ("family_friendly", "horror"),
    ("popcorn", "arthouse_prestige"),
    ("popcorn", "slow_burn"),
    ("action_intensity", "slow_burn"),
]


def compute_query_clarity(
    query: Optional[str], intent: Optional[Dict[str, Any]],
    semantic_profile: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """R43-B — Continuous clarity score in [0, 1] for "how unambiguous is the query".

    Combines 4 sub-signals:
      1. dominance: max_axis_hits / total_hits (high when 1 concept dominates)
      2. volume: log scaling of total_hits (high when many reinforcing tokens)
      3. distinctness: explicit_mood + n_genres + has_similar_to/director
      4. cleanness: penalty when conflicting axes co-active (light + dark)

    Returns dict with: clarity, alpha, tier_name, breakdown.
    """
    intent = intent or {}
    semantic_profile = semantic_profile or {}
    hits = _count_axis_hits(query)
    total_hits = sum(hits.values())
    max_axis_hits = max(hits.values()) if hits else 0

    # Sub-1: dominance — how concentrated is the signal?
    if total_hits == 0:
        dominance = 0.0
    else:
        dominance = max_axis_hits / total_hits

    # Sub-2: volume — more reinforcing tokens = clearer intent. Log-saturating.
    # 0 hits→0, 1 hit→0.2, 4 hits→0.7, 8 hits→0.93, capped 1.0.
    import math
    volume = min(1.0, math.log(1 + total_hits) / math.log(9))

    # Sub-3: distinctness — extra signals beyond text tokens.
    distinctness = 0.0
    hf = intent.get("hard_filters") or {}
    if intent.get("_query_mood_explicit") in ("light", "dark"):
        distinctness += 0.30
    n_genres = len(intent.get("include_genres") or hf.get("include_genres") or [])
    distinctness += min(0.30, 0.15 * n_genres)
    if intent.get("similar_to") or intent.get("title_anchor"):
        distinctness += 0.35
    if intent.get("directors"):
        distinctness += 0.20
    iso = hf.get("prefer_languages") or intent.get("iso_langs") or []
    if iso:
        distinctness += 0.10
    distinctness = min(1.0, distinctness)

    # Sub-4: cleanness — penalty for conflicting axes.
    cleanness = 1.0
    if semantic_profile:
        for a, b in _AXIS_CONFLICTS:
            wa = semantic_profile.get(a, 0.0)
            wb = semantic_profile.get(b, 0.0)
            if wa >= 0.55 and wb >= 0.55:
                cleanness -= 0.25
    cleanness = max(0.0, cleanness)

    # ── Combine into clarity score ─────────────────────────────────────
    # Weights chosen so: pure mood query (4 hits, mood, 1 genre, no conflict)
    # reaches ~0.95; vague query (0 hits, no signal) drops to ~0.10.
    clarity = (
        0.30 * dominance
        + 0.25 * volume
        + 0.30 * distinctness
        + 0.15 * cleanness
    )
    clarity = max(0.0, min(1.0, clarity))

    # ── Alpha formula: continuous linear map ──────────────────────────
    # clarity 0.0 → alpha 0.40 (profile-dominant, exploring)
    # clarity 1.0 → alpha 0.95 (query-dominant, fetch)
    import os
    try:
        base = float(os.getenv("V2_CLARITY_ALPHA_BASE") or "0.40")
    except ValueError:
        base = 0.40
    try:
        span = float(os.getenv("V2_CLARITY_ALPHA_SPAN") or "0.55")
    except ValueError:
        span = 0.55
    alpha = round(base + span * clarity, 4)

    # Tier label (advisory — alpha is continuous, tier is for trace readability)
    if clarity >= 0.80:
        tier = "very_high"
    elif clarity >= 0.60:
        tier = "high"
    elif clarity >= 0.35:
        tier = "medium"
    else:
        tier = "low"

    return {
        "clarity": round(clarity, 4),
        "alpha": alpha,
        "tier": tier,
        "breakdown": {
            "dominance": round(dominance, 3),
            "volume": round(volume, 3),
            "distinctness": round(distinctness, 3),
            "cleanness": round(cleanness, 3),
            "total_hits": total_hits,
            "max_axis_hits": max_axis_hits,
        },
    }


def compute_query_semantic_profile(
    query: Optional[str], intent: Optional[Dict[str, Any]]
) -> Dict[str, float]:
    """R43-A — 41-dim semantic vector from (query text + intent fields).

    Per-axis: 0.5 base + 0.2/hit, capped 0.95. Genre/director/lang/period
    signals lift specific axes. Used by spec_tier (Phase 2) + profile dim
    suppression (Phase 3) + future per-axis scoring extension.

    Coverage of typical query types:
      - Pure mood: fun/feel_good/dark/melancholy axes
      - Pure genre: maps to corresponding theme/setting axis
      - Setting: historical_period/scifi_futuristic/urban_modern/...
      - Director: arthouse_prestige axis
      - Language: korean_kdrama/anime_japanese
      - Period: nostalgic_retro (80s/90s mention)
      - Topic/motif: heist/revenge/survival/courtroom/road_trip
      - Subject: family_friendly/coming_of_age/biographical/political

    Empty dict only when query AND intent are both empty.
    """
    q = (query or "").lower()
    intent = intent or {}
    out: Dict[str, float] = {}

    # ── Pass 1: token-bag hit counting per axis ────────────────────────
    for axis, toks in AXIS_TOKEN_MAP_12.items():
        hits = sum(1 for t in toks if t in q)
        if hits:
            out[axis] = round(min(0.95, 0.5 + 0.2 * hits), 4)

    # ── Pass 2: genre signals from extract_intent LLM output ──────────
    hf = intent.get("hard_filters") or {}
    genres = {
        str(g).lower().strip()
        for g in (intent.get("include_genres") or hf.get("include_genres") or [])
    }
    if "comedy" in genres:
        out["fun"] = max(out.get("fun", 0.0), 0.85)
        out["feel_good"] = max(out.get("feel_good", 0.0), 0.55)
    if "romance" in genres:
        out["romance"] = max(out.get("romance", 0.0), 0.80)
        out["emotional"] = max(out.get("emotional", 0.0), 0.60)
    if "drama" in genres:
        out["drama"] = max(out.get("drama", 0.0), 0.75)
        out["emotional"] = max(out.get("emotional", 0.0), 0.50)
    if "action" in genres:
        out["action_intensity"] = max(out.get("action_intensity", 0.0), 0.85)
    if "adventure" in genres:
        out["action_intensity"] = max(out.get("action_intensity", 0.0), 0.55)
        out["road_trip_journey"] = max(out.get("road_trip_journey", 0.0), 0.40)
        out["epic_scale"] = max(out.get("epic_scale", 0.0), 0.50)
    if "thriller" in genres:
        out["suspense"] = max(out.get("suspense", 0.0), 0.85)
        out["dark"] = max(out.get("dark", 0.0), 0.40)
    if "crime" in genres:
        out["crime_underworld"] = max(out.get("crime_underworld", 0.0), 0.85)
        out["dark"] = max(out.get("dark", 0.0), 0.45)
    if "mystery" in genres:
        out["mystery_puzzle"] = max(out.get("mystery_puzzle", 0.0), 0.85)
        out["suspense"] = max(out.get("suspense", 0.0), 0.55)
    if "sci-fi" in genres or "science fiction" in genres or "scifi" in genres:
        out["scifi_futuristic"] = max(out.get("scifi_futuristic", 0.0), 0.85)
        out["cerebral"] = max(out.get("cerebral", 0.0), 0.55)
    if "fantasy" in genres:
        out["fantasy_magical"] = max(out.get("fantasy_magical", 0.0), 0.85)
        out["epic_scale"] = max(out.get("epic_scale", 0.0), 0.45)
    if "horror" in genres:
        out["horror"] = max(out.get("horror", 0.0), 0.90)
        out["dark"] = max(out.get("dark", 0.0), 0.75)
        out["suspense"] = max(out.get("suspense", 0.0), 0.60)
    if "animation" in genres:
        out["family_friendly"] = max(out.get("family_friendly", 0.0), 0.65)
        out["feel_good"] = max(out.get("feel_good", 0.0), 0.50)
        out["fun"] = max(out.get("fun", 0.0), 0.55)
        out["vibrant_colorful"] = max(out.get("vibrant_colorful", 0.0), 0.55)
    if "family" in genres:
        out["family_friendly"] = max(out.get("family_friendly", 0.0), 0.90)
        out["feel_good"] = max(out.get("feel_good", 0.0), 0.65)
    if "war" in genres:
        out["war_military"] = max(out.get("war_military", 0.0), 0.90)
        out["epic_scale"] = max(out.get("epic_scale", 0.0), 0.50)
        out["dark"] = max(out.get("dark", 0.0), 0.45)
    if "history" in genres or "historical" in genres:
        out["historical_period"] = max(out.get("historical_period", 0.0), 0.80)
    if "biography" in genres or "biographical" in genres:
        out["biographical_true"] = max(out.get("biographical_true", 0.0), 0.85)
    if "documentary" in genres:
        out["biographical_true"] = max(out.get("biographical_true", 0.0), 0.85)
        out["realism"] = max(out.get("realism", 0.0) if "realism" in out else 0.0, 0.75)
    if "music" in genres or "musical" in genres:
        out["musical_song"] = max(out.get("musical_song", 0.0), 0.85)
    if "sport" in genres:
        out["sports_competition"] = max(out.get("sports_competition", 0.0), 0.85)
    if "western" in genres:
        out["historical_period"] = max(out.get("historical_period", 0.0), 0.50)
        out["epic_scale"] = max(out.get("epic_scale", 0.0), 0.40)

    # ── Pass 3: language / iso_lang signals ───────────────────────────
    iso = [
        str(x).lower() for x in (
            hf.get("prefer_languages") or intent.get("iso_langs") or []
        )
    ]
    if "ko" in iso:
        out["korean_kdrama"] = max(out.get("korean_kdrama", 0.0), 0.85)
    if "ja" in iso:
        out["anime_japanese"] = max(out.get("anime_japanese", 0.0), 0.55)

    # ── Pass 4: director / similar_to / year signals ─────────────────
    if intent.get("similar_to") or intent.get("title_anchor"):
        # Similar-to query already very specific — lift cerebral by default
        out["cerebral"] = max(out.get("cerebral", 0.0), 0.55)
    directors = intent.get("directors") or []
    if directors:
        dir_lower = " ".join(str(d).lower() for d in directors)
        # Auteur director name → arthouse prestige boost
        prestige_auteurs = (
            "tarkovsky", "kubrick", "kar-wai", "kar wai", "haneke", "lynch",
            "kurosawa", "bergman", "fellini", "godard", "antonioni",
            "kieslowski", "lars von trier", "bela tarr",
            "miyazaki", "kitano", "park chan-wook", "bong joon-ho",
        )
        if any(a in dir_lower for a in prestige_auteurs):
            out["arthouse_prestige"] = max(out.get("arthouse_prestige", 0.0), 0.85)
    # Period detection via year range
    yr_min = hf.get("min_year") or intent.get("min_year")
    yr_max = hf.get("max_year") or intent.get("max_year")
    try:
        if yr_min and int(yr_min) <= 1999:
            out["nostalgic_retro"] = max(out.get("nostalgic_retro", 0.0), 0.60)
        if yr_max and int(yr_max) <= 1980:
            out["historical_period"] = max(out.get("historical_period", 0.0), 0.55)
    except (TypeError, ValueError):
        pass

    # ── Pass 5: R45-D — Mood propagation across axes ───────────────────
    # When user explicitly says mood, semantically related axes co-activate.
    # Example: mood=light + romance signal → also imply fun (humor) +
    # vibrant_colorful (warmth) even if those tokens weren't typed.
    # Gated by V2_MOOD_AXIS_PROPAGATION (default ON). Floors only — never
    # downgrades an existing higher signal.
    import os
    _propagate_on = (os.getenv("V2_MOOD_AXIS_PROPAGATION") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if _propagate_on:
        mood_explicit = (intent.get("_query_mood_explicit") or "").strip().lower()
        if mood_explicit == "light":
            out["fun"] = max(out.get("fun", 0.0), 0.55)
            out["feel_good"] = max(out.get("feel_good", 0.0), 0.60)
            out["vibrant_colorful"] = max(out.get("vibrant_colorful", 0.0), 0.45)
            # Soft suppress conflicting dark axes when explicit light + no dark token
            if not out.get("dark"):
                out["melancholy"] = min(out.get("melancholy", 0.0), 0.30)
        elif mood_explicit == "dark":
            out["dark"] = max(out.get("dark", 0.0), 0.70)
            out["suspense"] = max(out.get("suspense", 0.0), 0.50)
            out["melancholy"] = max(out.get("melancholy", 0.0), 0.40)
            if not out.get("fun"):
                out["feel_good"] = min(out.get("feel_good", 0.0), 0.25)

    # ── Pass 6: R45-D — Co-activation rules (axis combos that imply siblings) ──
    # Romance + light/feel_good → humor (fun) + warmth (vibrant) co-emerge.
    # Captures "lãng mạn giải trí" → 3 axes → 6 axes case.
    _coact_on = (os.getenv("V2_SEMANTIC_PROFILE_EXPAND") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if _coact_on:
        rom = out.get("romance", 0.0)
        fg = out.get("feel_good", 0.0)
        emo = out.get("emotional", 0.0)
        if rom >= 0.55 and fg >= 0.45:
            # Romcom signature → boost humor + warmth siblings
            out["fun"] = max(out.get("fun", 0.0), 0.55)
            out["vibrant_colorful"] = max(out.get("vibrant_colorful", 0.0), 0.45)
        if rom >= 0.55 and emo >= 0.50:
            # Emotional romance → coming-of-age/melancholy soft co-emerge
            out["coming_of_age"] = max(out.get("coming_of_age", 0.0), 0.35)
        # Pure comedy signature → lift warmth + secondary feel_good
        if out.get("fun", 0.0) >= 0.80:
            out["feel_good"] = max(out.get("feel_good", 0.0), 0.55)
            out["vibrant_colorful"] = max(out.get("vibrant_colorful", 0.0), 0.50)
            out["family_friendly"] = max(out.get("family_friendly", 0.0), 0.40)
        # Family animation signature
        if out.get("family_friendly", 0.0) >= 0.6 and out.get("fun", 0.0) >= 0.5:
            out["vibrant_colorful"] = max(out.get("vibrant_colorful", 0.0), 0.60)
            out["feel_good"] = max(out.get("feel_good", 0.0), 0.70)
        # Action + crime signature
        if out.get("action_intensity", 0.0) >= 0.7 and out.get("crime_underworld", 0.0) >= 0.6:
            out["gritty_raw"] = max(out.get("gritty_raw", 0.0), 0.50)
            out["urban_modern"] = max(out.get("urban_modern", 0.0), 0.45)
        # Thriller + cerebral signature
        if out.get("suspense", 0.0) >= 0.6 and out.get("cerebral", 0.0) >= 0.55:
            out["mystery_puzzle"] = max(out.get("mystery_puzzle", 0.0), 0.55)

        # R47-E: experience-axis co-activation
        # Romance + light vibe → date_night / weekend_relax / easy_watch
        rom = out.get("romance", 0.0)
        fg = out.get("feel_good", 0.0)
        fun = out.get("fun", 0.0)
        if rom >= 0.55 and fg >= 0.50:
            out["watch_with_partner"] = max(out.get("watch_with_partner", 0.0), 0.55)
            out["weekend_relax"] = max(out.get("weekend_relax", 0.0), 0.50)
            out["easy_watch"] = max(out.get("easy_watch", 0.0), 0.50)
        # Pure fun comedy → weekend_relax + easy_watch
        if fun >= 0.70 and out.get("cerebral", 0.0) < 0.45:
            out["weekend_relax"] = max(out.get("weekend_relax", 0.0), 0.45)
            out["easy_watch"] = max(out.get("easy_watch", 0.0), 0.55)
        # Family + feel_good → weekend_relax (family movie night)
        if out.get("family_friendly", 0.0) >= 0.6 and fg >= 0.5:
            out["weekend_relax"] = max(out.get("weekend_relax", 0.0), 0.50)
            out["watch_with_partner"] = max(out.get("watch_with_partner", 0.0), 0.40)
        # Heavy cognitive / arthouse → NOT easy_watch (negative signal handled
        # by clarity formula's cleanness sub-score automatically)

    return out


def extract_axis_preferences(query: Optional[str], intent: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """R40-C — Returns axis name → weight in [0, 0.9] từ query text + intent genres.

    Token hit: 0.5 base + 0.2 per additional hit, capped 0.9.
    Genre boost: include_genres=Action → action_intensity bumped to ≥0.8;
                 Romance → emotional_temp ≥0.7;
                 Drama/Thriller → cerebral ≥0.5.

    Empty dict nếu không có signal — caller bỏ qua per-axis scoring.
    """
    q = (query or "").lower()
    intent = intent or {}
    out: Dict[str, float] = {}
    for axis, toks in AXIS_TOKEN_MAP.items():
        hits = sum(1 for t in toks if t in q)
        if hits:
            out[axis] = round(min(0.9, 0.5 + 0.2 * hits), 4)
    # Genre boosts — even khi query không chứa axis token VN/EN, include_genres
    # vẫn capture được rõ intent (e.g. user gõ "phim Trung Quốc romance" → genre
    # set sẽ có Action/Romance qua extract_intent LLM).
    genres = {str(g).lower() for g in (intent.get("include_genres") or (intent.get("hard_filters") or {}).get("include_genres") or [])}
    if "action" in genres:
        out["action_intensity"] = max(out.get("action_intensity", 0.0), 0.8)
    if "romance" in genres:
        out["emotional_temp"] = max(out.get("emotional_temp", 0.0), 0.7)
    if "drama" in genres or "thriller" in genres:
        out["cerebral"] = max(out.get("cerebral", 0.0), 0.5)
    if "comedy" in genres:
        out["popcorn"] = max(out.get("popcorn", 0.0), 0.7)
    return out
