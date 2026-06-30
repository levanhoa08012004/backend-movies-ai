"""
LLMRec-style recommendation pipeline (v2).

Khác mô hình cũ:
- Bỏ luồng `generate_movies_recommendations.get_recommendations` (~22s scoring per-candidate
  + ~205s MMR cũ). Thay bằng: query embedding → FAISS top-N → CF blend → CE rerank → MMR.
- User signal lấy từ `Data/user_profiles.json:llm_profile` (offline) thay vì
  re-derive 57 behaviors mỗi request.
- Language filter chuyển từ soft preference → hard filter sau khi map VN → ISO.
- Intent vẫn dùng `extract_intent` (Phase 4 cache) nhưng KHÔNG nhồi behavior_summary
  để cache không bị polluted bởi user khác.

Target: <1s end-to-end.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# R37-G2 — LRU cache cho query embedding. Primary hot path (~50-200ms BGE-base
# /CPU mỗi query). Repeated queries trong eval / popular queries trong production
# → cache hit ~10-50μs. Cache key = full search_text. Capacity 1000 entries
# (mặc định) chiếm ~3MB RAM (768-dim float64).
_QUERY_EMB_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_QUERY_EMB_CACHE_LOCK = threading.Lock()
_QUERY_EMB_CACHE_HITS = 0
_QUERY_EMB_CACHE_MISSES = 0


def _embed_query_cached(embedder: Any, text: str) -> np.ndarray:
    """LRU-cached embed_query. Capacity từ env V2_QUERY_EMB_CACHE (default 1000,
    0 = disable). Trả về np.float64 array — caller phải clone nếu mutate.

    R45-B: check disk cache (backend.embed_cache) AFTER in-mem LRU miss but
    BEFORE calling embedder.embed_query. Persists across restarts → cold-start
    hot queries return ~50ms instead of 3.8s.
    """
    global _QUERY_EMB_CACHE_HITS, _QUERY_EMB_CACHE_MISSES
    try:
        cap = int(os.getenv("V2_QUERY_EMB_CACHE") or "1000")
    except ValueError:
        cap = 1000
    if cap <= 0 or not text:
        return np.asarray(embedder.embed_query(text), dtype=np.float64)
    key = text
    with _QUERY_EMB_CACHE_LOCK:
        if key in _QUERY_EMB_CACHE:
            _QUERY_EMB_CACHE.move_to_end(key)
            _QUERY_EMB_CACHE_HITS += 1
            return _QUERY_EMB_CACHE[key]
    # R45-B: disk cache lookup (survives process restart)
    try:
        from backend import embed_cache as _disk_cache
        _disk_hit = _disk_cache.get(text)
    except Exception:
        _disk_hit = None
    if _disk_hit is not None:
        arr = np.asarray(_disk_hit, dtype=np.float64)
        with _QUERY_EMB_CACHE_LOCK:
            _QUERY_EMB_CACHE[key] = arr
            _QUERY_EMB_CACHE.move_to_end(key)
            _QUERY_EMB_CACHE_HITS += 1
            while len(_QUERY_EMB_CACHE) > cap:
                _QUERY_EMB_CACHE.popitem(last=False)
        return arr
    vec = embedder.embed_query(text)
    arr = np.asarray(vec, dtype=np.float64)
    with _QUERY_EMB_CACHE_LOCK:
        _QUERY_EMB_CACHE_MISSES += 1
        _QUERY_EMB_CACHE[key] = arr
        _QUERY_EMB_CACHE.move_to_end(key)
        while len(_QUERY_EMB_CACHE) > cap:
            _QUERY_EMB_CACHE.popitem(last=False)
    # R45-B: write-through to disk so next process gets warm start
    try:
        from backend import embed_cache as _disk_cache
        _disk_cache.put(text, vec if isinstance(vec, list) else list(vec))
    except Exception:
        pass
    return arr


def query_emb_cache_stats() -> Dict[str, int]:
    with _QUERY_EMB_CACHE_LOCK:
        total = _QUERY_EMB_CACHE_HITS + _QUERY_EMB_CACHE_MISSES
        return {
            "size": len(_QUERY_EMB_CACHE),
            "hits": _QUERY_EMB_CACHE_HITS,
            "misses": _QUERY_EMB_CACHE_MISSES,
            "hit_rate_pct": int(100 * _QUERY_EMB_CACHE_HITS / max(1, total)),
        }

_ROOT = Path(__file__).resolve().parents[1]
_PROFILES_PATH = _ROOT / "Data" / "user_profiles.json"


# ---------------------------------------------------------------------------
# Language: Vietnamese label → ISO 639-1 code.
# Áp dụng hard filter trên cột `original_language` của final_metadata.csv.
# ---------------------------------------------------------------------------
_LANG_VN_TO_ISO: Dict[str, str] = {
    # tiếng việt
    "tiếng hàn": "ko", "tieng han": "ko", "hàn": "ko", "han": "ko",
    "hàn quốc": "ko", "han quoc": "ko", "korea": "ko", "korean": "ko",
    "tiếng anh": "en", "tieng anh": "en", "anh": "en", "english": "en", "mỹ": "en",
    "tiếng pháp": "fr", "pháp": "fr", "french": "fr", "france": "fr",
    "tiếng nhật": "ja", "nhật": "ja", "nhật bản": "ja", "japanese": "ja", "japan": "ja",
    "tiếng trung": "zh", "trung": "zh", "trung quốc": "zh", "chinese": "zh", "china": "zh",
    "tiếng tây ban nha": "es", "tay ban nha": "es", "spanish": "es", "spain": "es",
    "tiếng đức": "de", "đức": "de", "german": "de", "germany": "de",
    "tiếng ý": "it", "ý": "it", "italian": "it", "italy": "it",
    "tiếng nga": "ru", "nga": "ru", "russian": "ru", "russia": "ru",
    "tiếng thái": "th", "thái": "th", "thái lan": "th", "thai": "th", "thailand": "th",
    "tiếng ấn": "hi", "ấn độ": "hi", "ấn": "hi", "hindi": "hi", "india": "hi",
    "tiếng việt": "vi", "việt": "vi", "việt nam": "vi", "vietnamese": "vi",
    "tiếng bồ": "pt", "bồ đào nha": "pt", "portuguese": "pt",
}


def _to_iso_lang(label: str) -> Optional[str]:
    if not label:
        return None
    s = str(label).strip().lower()
    if len(s) == 2 and s.isalpha():
        return s
    return _LANG_VN_TO_ISO.get(s)


_QUERY_LANG_DETECT: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"hàn\s*quốc|han\s*quoc|\bhàn\b|\bhan\b|korea|korean|k-?drama", re.I), "ko"),
    (re.compile(r"nhật\s*bản|nhat\s*ban|\bnhật\b|\bnhat\b|japan|japanese|anime", re.I), "ja"),
    (re.compile(r"trung\s*quốc|trung\s*quoc|china|chinese|tàu", re.I), "zh"),
    (re.compile(r"thái\s*lan|thai\s*lan|thailand|\bthai\b", re.I), "th"),
    (re.compile(r"ấn\s*độ|an\s*do|bollywood|hindi|india", re.I), "hi"),
    (re.compile(r"việt\s*nam|viet\s*nam|vietnam|vietnamese", re.I), "vi"),
    (re.compile(r"pháp|\bphap\b|france|french", re.I), "fr"),
    (re.compile(r"\bý\b|italy|italian|ý-lan", re.I), "it"),
    (re.compile(r"đức|germany|german", re.I), "de"),
    (re.compile(r"nga\b|russia|russian", re.I), "ru"),
    (re.compile(r"tây\s*ban\s*nha|spain|spanish", re.I), "es"),
    (re.compile(r"\bmỹ\b|hollywood|american(?!a)|\busa\b", re.I), "en"),
]


_GENRE_KEYWORDS_VN_EN: Dict[str, str] = {
    "hành động": "Action", "action": "Action",
    "phiêu lưu": "Adventure", "adventure": "Adventure",
    "kinh dị": "Horror", "horror": "Horror",
    "lãng mạn": "Romance", "tình cảm": "Romance", "romance": "Romance",
    "hài": "Comedy", "comedy": "Comedy",
    "tâm lý": "Drama", "chính kịch": "Drama", "drama": "Drama",
    "hoạt hình": "Animation", "animation": "Animation",
    "tài liệu": "Documentary", "documentary": "Documentary",
    "khoa học viễn tưởng": "Science Fiction", "sci-fi": "Science Fiction",
    "viễn tưởng": "Science Fiction", "sci fi": "Science Fiction",
    "giả tưởng": "Fantasy", "fantasy": "Fantasy",
    "trinh thám": "Mystery", "mystery": "Mystery", "bí ẩn": "Mystery",
    "giật gân": "Thriller", "căng thẳng": "Thriller", "thriller": "Thriller",
    "tội phạm": "Crime", "crime": "Crime", "noir": "Crime",
    "chiến tranh": "War", "war": "War",
    "lịch sử": "History", "history": "History",
    "âm nhạc": "Music", "music": "Music",
    "viễn tây": "Western", "western": "Western",
    "gia đình": "Family", "family": "Family",
}


def explicit_genres_in_query(query: str, refinement: Optional[str] = None) -> List[str]:
    """Chỉ giữ genre xuất hiện literal trong query / refinement.

    Fix A++: LLM intent hay tự thêm Action/Adventure cho mọi query → đập bay
    crime/drama auteur films. Chỉ tin genre khi user *gõ rõ* trong query.
    """
    text = " ".join(t for t in (query, refinement) if t).lower()
    if not text:
        return []
    seen: List[str] = []
    for kw, canon in _GENRE_KEYWORDS_VN_EN.items():
        if kw in text and canon not in seen:
            seen.append(canon)
    return seen


# Director → ISO mapping. Khi query nêu rõ tên director, infer country để filter
# correctly. Vd "phim akira kurosawa" → iso=ja; "phim wong kar-wai" → zh.
_DIRECTOR_TO_ISO: Dict[str, str] = {
    # Japanese
    "akira kurosawa": "ja", "kurosawa": "ja", "hayao miyazaki": "ja", "miyazaki": "ja",
    "kore-eda": "ja", "koreeda": "ja", "takeshi kitano": "ja", "kitano": "ja",
    "ghibli": "ja", "shinkai": "ja", "makoto shinkai": "ja", "satoshi kon": "ja",
    "ozu": "ja", "ozu yasujiro": "ja", "naomi kawase": "ja",
    # Korean
    "park chan-wook": "ko", "park chan wook": "ko", "bong joon-ho": "ko",
    "bong joon ho": "ko", "lee chang-dong": "ko", "kim jee-woon": "ko",
    "hong sang-soo": "ko",
    # Chinese / HK / TW
    "wong kar-wai": "zh", "wong kar wai": "zh", "zhang yimou": "zh",
    "ang lee": "zh", "edward yang": "zh", "hou hsiao-hsien": "zh",
    "jia zhangke": "zh", "tsai ming-liang": "zh", "chen kaige": "zh",
    "john woo": "zh", "johnnie to": "zh", "stephen chow": "zh",
    # French
    "godard": "fr", "jean-luc godard": "fr", "truffaut": "fr",
    "leos carax": "fr", "jacques tati": "fr", "agnès varda": "fr",
    "michael haneke": "de", "fritz lang": "de",
    # Italian
    "fellini": "it", "sergio leone": "it", "paolo sorrentino": "it",
    "luca guadagnino": "it", "rossellini": "it",
    # Spanish
    "almodóvar": "es", "almodovar": "es",
    # Indian
    "satyajit ray": "hi", "anurag kashyap": "hi", "ritwik ghatak": "hi",
    # English (Hollywood + UK + Australia + Canada)
    "christopher nolan": "en", "nolan": "en", "quentin tarantino": "en",
    "tarantino": "en", "martin scorsese": "en", "scorsese": "en",
    "steven spielberg": "en", "spielberg": "en", "stanley kubrick": "en",
    "kubrick": "en", "david fincher": "en", "fincher": "en",
    "denis villeneuve": "en", "villeneuve": "en", "wes anderson": "en",
    "anderson": "en", "paul thomas anderson": "en", "coen": "en",
    "coen brothers": "en", "spike lee": "en", "ridley scott": "en",
    "james cameron": "en", "peter jackson": "en", "guillermo del toro": "en",
    "del toro": "en", "tim burton": "en", "darren aronofsky": "en",
    "ari aster": "en", "jordan peele": "en", "yorgos lanthimos": "en",
    "lanthimos": "en", "alfred hitchcock": "en", "hitchcock": "en",
}


def detect_directors_in_query(query: str, refinement: Optional[str] = None) -> List[str]:
    """Return list director full-name detected trong query (lowercased)."""
    text = " ".join(t for t in (query, refinement) if t).lower()
    out: List[str] = []
    seen = set()
    for name in _DIRECTOR_TO_ISO.keys():
        if name in text and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def detect_language_from_query(query: str, refinement: Optional[str] = None) -> List[str]:
    """Cứng — regex VN/EN keywords + director name lookup để rút iso lang."""
    text = " ".join(t for t in (query, refinement) if t)
    if not text:
        return []
    text_low = text.lower()
    seen = set()
    out: List[str] = []
    # Director lookup priority (cụ thể hơn country keyword chung)
    for name, iso in _DIRECTOR_TO_ISO.items():
        if name in text_low and iso not in seen:
            seen.add(iso)
            out.append(iso)
    # Country regex
    for pat, iso in _QUERY_LANG_DETECT:
        if pat.search(text) and iso not in seen:
            seen.add(iso)
            out.append(iso)
    return out


def normalize_prefer_languages(labels: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for lab in labels or []:
        iso = _to_iso_lang(lab)
        if iso and iso not in seen:
            seen.add(iso)
            out.append(iso)
    return out


# ---------------------------------------------------------------------------
# Vietnamese → English keyword bridge (giúp query VN match embedding EN).
# Chỉ append, không thay thế — giữ nguyên semantic gốc.
# ---------------------------------------------------------------------------
# Country-specific notable directors. Khi query xác định quốc gia (iso_langs),
# inject auteurs phù hợp thay vì profile.auteur_taste (Hollywood-centric).
# Mục đích: pull masterpieces của country's notable directors lên top.
# Top-2 auteur mỗi country — inject quá nhiều director name (4+) dilute query
# embedding + over-personalize (system tự suy đoán user thích auteur user chưa
# explicit nêu). 2 director đầu = signal strong nhất (Cannes/Oscar/canon).
_COUNTRY_AUTEURS: Dict[str, List[str]] = {
    "ko": ["park chan-wook", "bong joon-ho"],
    "ja": ["akira kurosawa", "hayao miyazaki"],
    "zh": ["wong kar-wai", "zhang yimou"],
    "cn": ["wong kar-wai", "zhang yimou"],
    "fr": ["jean-luc godard", "françois truffaut"],
    "es": ["pedro almodóvar", "guillermo del toro"],
    "it": ["federico fellini", "sergio leone"],
    "in": ["satyajit ray", "anurag kashyap"],
}

_QUERY_VN_BRIDGE: List[Tuple[re.Pattern, str]] = [
    # "k-drama" gây bias kéo retrieval về TV series (Vincenzo, Extraordinary
    # Attorney Woo…) thay vì cinema masterpieces. Ưu tiên "korean cinema film"
    # để pull Memories of Murder/Parasite/Oldboy/Decision to Leave.
    (re.compile(r"hàn\s*quốc|han\s*quoc|\bhàn\b|\bhan\b|korea|korean", re.I), "korean korea cinema film"),
    (re.compile(r"nhật\s*bản|nhat\s*ban|\bnhật\b|\bnhat\b|japan|japanese|anime", re.I), "japanese japan"),
    (re.compile(r"trung\s*quốc|trung\s*quoc|china|chinese", re.I), "chinese china"),
    (re.compile(r"hong\s*kong|hồng\s*kông|hong\s*kong|\bhk\b", re.I), "hong-kong hk cinema john-woo johnnie-to wong-kar-wai"),
    (re.compile(r"pháp|\bphap\b|france|french", re.I), "french france cinema"),
    (re.compile(r"\bmỹ\b|hollywood", re.I), "american hollywood"),
    (re.compile(r"thái\s*lan|thai\s*lan|thailand|\bthai\b", re.I), "thai thailand"),
    (re.compile(r"ấn\s*độ|an\s*do|bollywood|india|hindi", re.I), "indian bollywood"),
    (re.compile(r"\bhành động\b", re.I), "action"),
    (re.compile(r"\btình cảm\b|\blãng mạn\b", re.I), "romance romantic"),
    (re.compile(r"\bkinh dị\b", re.I), "horror"),
    (re.compile(r"\bhài\b", re.I), "comedy funny"),
    (re.compile(r"\bchiến tranh\b", re.I), "war military"),
    (re.compile(r"\bphiêu lưu\b", re.I), "adventure"),
    (re.compile(r"\bgia đình\b", re.I), "family"),
    (re.compile(r"\btài liệu\b", re.I), "documentary"),
    (re.compile(r"\bcổ trang\b|\blịch sử\b", re.I), "historical period"),
    (re.compile(r"\bphim hay\b", re.I), "great best top-rated"),
    (re.compile(r"\bnoir\b|đen tối|den toi|neo-noir", re.I), "noir film-noir dark crime stylized shadows"),
    (re.compile(r"\bbiopic\b|tiểu sử|tieu su|based on real|true.?story", re.I), "biopic biography based-on-true-story biographical"),
    (re.compile(r"\bheist\b|cướp ngân hàng|cuop ngan hang", re.I), "heist robbery crime-network ensemble"),
    (re.compile(r"viễn tây|vien tay|cowboy|\bwestern\b", re.I), "western cowboy frontier"),
    # Single-word VN emotion → EN mood tokens cho short query
    (re.compile(r"\bbuồn\b|\bbuon\b", re.I), "sad melancholy somber bittersweet"),
    (re.compile(r"\bvui\b|\bhạnh phúc\b|\bhanh phuc\b", re.I), "happy joyful uplifting"),
    (re.compile(r"\bsợ\b|\bso\b", re.I), "scary horror thrilling"),
    (re.compile(r"\bcăng thẳng\b|\bcang thang\b", re.I), "tense gripping suspense"),
    (re.compile(r"\bsâu sắc\b|\bsau sac\b", re.I), "deep profound thought-provoking"),
]


# Module-level explicit-mood regex — dùng chung giữa enrich_query_for_embedding
# và recommend_v2 để 1 nguồn sự thật. Mục đích: phát hiện tín hiệu mood RÕ RÀNG
# trong query → bảo vệ ý định user khỏi bị profile (gu cố hữu) lấn át.
# Khi có signal explicit:
#   - alpha_query nâng lên 0.80 (query dominate embedding blend)
#   - merge_profile_into_intent KHÔNG override mood
#   - classify_intent có thể flip class theo signal
_LIGHT_QUERY_SIGNALS = re.compile(
    # Round 24 — REMOVED genre tokens to prevent "lãng mạn" → light leak from
    # "hành động lãng mạn" (action-romance hybrid). Mood requires explicit
    # signal, never inferred from genre. Industry: Spotify Mood Detection
    # (ISMIR'23).
    # R42-A — RE-ADD comedy mood tokens (hài hước/vui nhộn/funny/comedy) since
    # these ARE mood markers, not genre-ambiguous like lãng mạn. Live trace
    # showed "Phim hài hước vui nhộn" → no light signal → COLD_START → profile
    # bleed (chinese period top-5 for ml_23). User feedback: "query-first,
    # profile-second" — explicit comedy mood must dominate retrieval.
    r"\b(ấm áp|am ap|cảm động|cam dong|nhẹ nhàng|nhe nhang|"
    r"ngọt ngào|ngot ngao|"
    r"vui vẻ|vui ve|vui chơi|vui choi|vui nhộn|vui nhon|"
    r"hài hước|hai huoc|hài|hai|ngộ nghĩnh|ngo nghinh|dí dỏm|di dom|"
    r"giải trí|giai tri|cuối tuần|cuoi tuan|thư giãn|thu gian|"
    r"dễ xem|de xem|xem chill|xem nhẹ|"
    r"weekend|entertainment|relax|easy.?watch|easy.?going|chill|"
    r"warm|light|feel.?good|uplifting|heartwarming|"
    r"funny|comedy|comedic|hilarious|"
    r"wholesome|cozy|popcorn)\b",
    re.I,
)
_DARK_QUERY_SIGNALS = re.compile(
    r"\b(u ám|u am|tăm tối|tam toi|đen tối|den toi|"
    r"tâm lý nặng|tam ly nang|tâm lý nặng đô|kinh dị|kinh di|"
    r"đáng sợ|dang so|ám ảnh|am anh|nặng đô|nang do|"
    r"dark|bleak|noir|psychological|horror|disturbing|grim|brutal|"
    r"depressing|harrowing|nihilistic|gritty)\b",
    re.I,
)


def compute_query_mood_explicit(query: str, refinement: str = "") -> Optional[str]:
    """Trả về 'light' | 'dark' | None dựa trên signal trong query.

    Khi cả 2 signal cùng có (vd "dark comedy") → None để fallthrough sang
    profile/LLM logic. Khi chỉ 1 → respect query intent.
    """
    blob = f"{query or ''} {refinement or ''}".lower()
    has_light = bool(_LIGHT_QUERY_SIGNALS.search(blob))
    has_dark = bool(_DARK_QUERY_SIGNALS.search(blob))
    if has_light and not has_dark:
        return "light"
    if has_dark and not has_light:
        return "dark"
    return None


# Round 11 — Topic anchors. Khác mood (light/dark) ở chỗ topic là CONTENT
# (space/war/samurai/...), không phải tone. Khi match → alpha 0.85, subtype
# canon boost x3, COLD_START.allowed_dims narrow theo topic.
_TOPIC_ANCHORS: List[Tuple[str, "re.Pattern"]] = [
    ("space", re.compile(
        r"\b(space|vũ\s*trụ|vu\s*tru|không\s*gian|khong\s*gian|"
        r"galaxy|thiên\s*hà|thien\s*ha|phi\s*thuyền|phi\s*thuyen|"
        r"spaceship|astronaut|phi\s*hành\s*gia|phi\s*hanh\s*gia|"
        r"ngoài\s*hành\s*tinh|ngoai\s*hanh\s*tinh|alien|cosmic|"
        r"interstellar|orbit|space\s*opera)\b",
        re.I,
    )),
    ("war", re.compile(
        r"\b(chiến\s*tranh|chien\s*tranh|war\s*movie|war\s*film|"
        r"battlefield|trận\s*đánh|tran\s*danh|vietnam\s*war|"
        r"world\s*war|wwii|wwi|thế\s*chiến|the\s*chien)\b",
        re.I,
    )),
    ("samurai", re.compile(
        r"\b(samurai|ronin|kiếm\s*sĩ|kiem\s*si|võ\s*sĩ\s*đạo|"
        r"võ\s*sỹ\s*đạo|vo\s*si\s*dao|bushido|kurosawa)\b",
        re.I,
    )),
    ("kungfu", re.compile(
        r"\b(kung\s*fu|kungfu|kung-fu|võ\s*thuật|vo\s*thuat|"
        r"wushu|martial\s*arts|đấu\s*võ|dau\s*vo)\b",
        re.I,
    )),
    ("horror", re.compile(
        r"\b(horror|kinh\s*dị|kinh\s*di|ma\s*quái|ma\s*quai|"
        r"slasher|gore|paranormal|exorcism|haunted)\b",
        re.I,
    )),
    ("zombie", re.compile(
        r"\b(zombie|xác\s*sống|xac\s*song|undead|virus\s*outbreak)\b",
        re.I,
    )),
    ("vampire", re.compile(
        r"\b(vampire|ma\s*cà\s*rồng|ma\s*ca\s*rong|nosferatu|dracula)\b",
        re.I,
    )),
    ("dinosaur", re.compile(
        r"\b(dinosaur|khủng\s*long|khung\s*long|jurassic)\b",
        re.I,
    )),
    ("heist", re.compile(
        r"\b(heist|cướp\s*nhà\s*băng|cuop\s*nha\s*bang|"
        r"trộm\s*siêu\s*đẳng|vụ\s*cướp|vu\s*cuop|"
        r"ocean'?s\s*\d|bank\s*robbery)\b",
        re.I,
    )),
    ("courtroom", re.compile(
        r"\b(courtroom|phiên\s*tòa|phien\s*toa|legal\s*drama|"
        r"tòa\s*án|toa\s*an)\b",
        re.I,
    )),
]


def compute_query_topic_explicit(query: str, refinement: str = "") -> Optional[str]:
    """Trả về topic name (first match) hoặc None.

    Khác `compute_query_mood_explicit` (light/dark mood) — topic là CONTENT.
    Khi non-null → alpha_query upscale 0.85, subtype_canon boost x3,
    COLD_START.allowed_dims narrow theo topic, topic-mismatch penalty -30%.
    """
    blob = f"{query or ''} {refinement or ''}".lower()
    for topic, pat in _TOPIC_ANCHORS:
        if pat.search(blob):
            return topic
    return None


# Round 11 — Topic → (aug_themes regex, acceptable genres). Phim không match
# CẢ HAI (themes pattern OR genre in list) → multiplicative penalty 0.70 (−30%).
_TOPIC_BOOST_TAGS: Dict[str, Tuple[str, List[str]]] = {
    "space": (
        r"space|galaxy|cosmic|astronaut|interstellar|spaceship|alien|orbit|"
        r"space\s*opera|sci-fi\s*space|outer\s*space",
        ["Science Fiction", "Sci-Fi"],
    ),
    "war": (
        r"war|battle|combat|wwii|wwi|vietnam\s*war|world\s*war|trench",
        ["War", "History"],
    ),
    "samurai": (
        r"samurai|ronin|bushido|feudal\s*japan|edo\s*period|katana",
        ["Drama", "Action", "History"],
    ),
    "kungfu": (
        r"kung\s*fu|martial\s*arts|wushu|tai\s*chi|hung\s*ga",
        ["Action"],
    ),
    "horror": (
        r"horror|haunted|exorcism|slasher|gore|paranormal|cursed|demonic",
        ["Horror"],
    ),
    "zombie": (
        r"zombie|undead|outbreak|virus\s*apocalypse|infected",
        ["Horror", "Action"],
    ),
    "vampire": (
        r"vampire|dracula|nosferatu|blood\s*sucker",
        ["Horror", "Fantasy"],
    ),
    "dinosaur": (
        r"dinosaur|jurassic|t-rex|prehistoric",
        ["Adventure", "Science Fiction", "Sci-Fi"],
    ),
    "heist": (
        r"heist|robbery|caper|theft|burglary|con\s*job",
        ["Thriller", "Crime"],
    ),
    "courtroom": (
        r"courtroom|legal\s*drama|trial|attorney|prosecution|defense\s*attorney",
        ["Drama"],
    ),
}


# ─── Round 16 — Multi-knob personalization (α/β/γ) ─────────────────────────
# Replace single `alpha_query` (coupling retrieval+penalty+axes) bằng 3 knob
# orthogonal điều khiển bởi continuous specificity score.
#   - α_embed   : query↔profile vector blend trước FAISS
#   - β_penalty : strength của profile dislike/negative/mood penalty
#   - γ_axes    : weight của 5-axis affinity blend
# Research: DAT (arxiv 2503.23013), QDAP (MAKE 2024), RALI@TREC iKAT 2024.
# Class floor: dù 3 signal đo specificity, mỗi class có baseline tối thiểu để
# guarantee FUN_ANIMATION không bao giờ specificity=0 (vague comedy still
# query-led, không để profile dark pull về thriller).
_CLASS_SPECIFICITY_FLOOR: Dict[str, float] = {
    "COLD_START":       0.00,
    "HUMAN_DRAMA":      0.30,
    "SIMILAR_TO_REF":   0.40,
    "COZY_FEELGOOD":    0.50,
    "LIGHT_ROMANCE":    0.55,
    "DARK_CEREBRAL":    0.55,
    "NOIR_THRILLER":    0.60,
    "CEREBRAL_SCI_FI":  0.65,
    "CEREBRAL_ACTION":  0.65,
    "FUN_ANIMATION":    0.65,
    "KOREAN_THRILLER":  0.70,
    "KOREAN_ROMANCE":   0.70,
}


def compute_query_specificity(
    query: str,
    intent_obj: Optional[Dict[str, Any]],
    intent_class: str,
    refinement: str = "",
) -> float:
    """Trả về specificity ∈ [0,1] từ 3 tín hiệu (đã chốt qua user):

    S1. Explicit category count — đếm 5 detector hiện có (lang/mood/topic/genre/director).
        Cap tại 4 signal = max specificity. Mood/topic mỗi cái coi như 1.
    S3. LLM intent JSON richness — đếm field non-empty (themes/mood/complexity/
        similar_to + 5 hard_filter fields). Chia /6 để cap [0,1].
    S4. Class floor — fallback guarantee dùng `_CLASS_SPECIFICITY_FLOOR`.

    Aggregate: `max(s1, s3)` rồi clamp xuống floor (s4 là lower bound).
    Result drives `map_specificity_to_knobs`.
    """
    intent_obj = intent_obj if isinstance(intent_obj, dict) else {}
    # S1 — explicit signals
    n = (
        len(detect_language_from_query(query or "", refinement or ""))
        + (1 if compute_query_mood_explicit(query or "", refinement or "") else 0)
        + (1 if compute_query_topic_explicit(query or "", refinement or "") else 0)
        + len(explicit_genres_in_query(query or "", refinement or ""))
        + len(detect_directors_in_query(query or "", refinement or ""))
    )
    s1 = min(n / 4.0, 1.0)
    # S3 — LLM intent richness
    _fields = ("themes", "mood", "complexity", "similar_to")
    n_f = sum(1 for f in _fields if intent_obj.get(f))
    hf = intent_obj.get("hard_filters") or {}
    _hf_fields = ("prefer_languages", "include_genres", "exclude_genres",
                  "min_year", "max_year")
    n_hf = sum(1 for f in _hf_fields if hf.get(f))
    s3 = min((n_f + n_hf) / 6.0, 1.0)
    # S4 — class floor
    s4 = _CLASS_SPECIFICITY_FLOOR.get(str(intent_class or ""), 0.30)
    return max(min(max(s1, s3), 1.0), s4)


def map_specificity_to_knobs(
    s: float,
    has_rich_profile: bool = False,
) -> Dict[str, float]:
    """Map specificity score → 3 orthogonal knobs.

    Linear interpolation:
      - α: 0.45 (vague) → 0.90 (max specific). Query càng cụ thể → query lead.
      - β: 1.00 → 0.30. Penalty giảm khi query cụ thể (đừng kill phim
            chỉ vì profile dislike yếu).
      - γ: 0.30 → 0.20. Axes affinity giảm nhẹ nhưng KHÔNG biến mất (profile
            vẫn pick winners giữa candidate đã query-relevant).

    Rich-profile override: nếu profile đủ giàu (summary_long + reference_films)
    VÀ query vague (s < 0.30), bật legacy behavior — profile dominate.
    """
    try:
        s = float(s)
    except (TypeError, ValueError):
        s = 0.0
    s = max(0.0, min(1.0, s))

    # Env-tunable anchors (rollback safety)
    try:
        beta_max = float(os.getenv("V2_PROFILE_PENALTY_MAX_BETA", "1.0"))
    except ValueError:
        beta_max = 1.0
    try:
        beta_min = float(os.getenv("V2_PROFILE_PENALTY_MIN_BETA", "0.30"))
    except ValueError:
        beta_min = 0.30
    try:
        gamma_max = float(os.getenv("V2_PROFILE_AXES_MAX_GAMMA", "0.35"))
    except ValueError:
        gamma_max = 0.35
    try:
        gamma_min = float(os.getenv("V2_PROFILE_AXES_MIN_GAMMA", "0.20"))
    except ValueError:
        gamma_min = 0.20

    # R38-A1: piecewise alpha curve (Teevan SIGIR 2008 — broad queries need more
    # profile, narrow queries less). Replaces linear 0.45 + 0.45*s with a flat-
    # interp-flat shape: spec<vague_thresh → vague_cap (profile dominant),
    # spec>specific_thresh → specific_floor (query dominant), linear between.
    _alpha_curve = (os.getenv("V2_ALPHA_CURVE") or "piecewise").strip().lower()
    if _alpha_curve == "piecewise":
        try:
            vague_thresh = float(os.getenv("V2_ALPHA_VAGUE_SPEC") or "0.50")
            specific_thresh = float(os.getenv("V2_ALPHA_SPECIFIC_SPEC") or "0.80")
            vague_cap = float(os.getenv("V2_ALPHA_VAGUE_CAP") or "0.45")
            specific_floor = float(os.getenv("V2_ALPHA_SPECIFIC_FLOOR") or "0.80")
        except ValueError:
            vague_thresh, specific_thresh = 0.50, 0.80
            vague_cap, specific_floor = 0.45, 0.80
        if s < vague_thresh:
            alpha = vague_cap
            _alpha_seg = "vague"
        elif s > specific_thresh:
            alpha = specific_floor
            _alpha_seg = "specific"
        else:
            span = max(1e-6, specific_thresh - vague_thresh)
            alpha = vague_cap + (specific_floor - vague_cap) * ((s - vague_thresh) / span)
            _alpha_seg = "interp"
    else:
        alpha = 0.45 + 0.45 * s
        _alpha_seg = "linear"
    beta = beta_max - (beta_max - beta_min) * s
    gamma = gamma_max - (gamma_max - gamma_min) * s

    rich_override = False
    if has_rich_profile and s < 0.30:
        alpha = min(alpha, 0.35)
        gamma = max(gamma, gamma_max)
        rich_override = True

    return {
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "gamma": round(gamma, 4),
        "_rich_override": rich_override,
        "_alpha_curve": _alpha_curve,
        "_alpha_seg": _alpha_seg,
    }


# ═══ Round 18 — Generic multi-aspect coverage scoring ═══════════════════
# Vấn đề: hybrid query ("romantic action", "horror comedy") fall vào 1 class
# duy nhất → component thứ hai mất. Canon per-combination không scale
# (~900 combos). Solution: generic per-aspect coverage scorer, class-agnostic,
# áp dụng cho mọi query — boost films covering ALL aspects, demote single-
# aspect-only. Reference: Vargas et al. RecSys 2014 binomial framework.

def count_active_aspects(intent: Dict[str, Any]) -> int:
    """Đếm số aspect có signal trong intent. ≥2 → multi-aspect mode.

    R40-C: include query→axis preferences (action_intensity, cerebral, etc.)
    when present. Hybrid query "hành động lãng mạn" jumps from 3 (genres+langs)
    to 5 (+action_intensity +emotional_temp), giving downstream stages more
    differentiating signal."""
    if not isinstance(intent, dict):
        return 0
    hf = intent.get("hard_filters") or {}
    n = 0
    if hf.get("include_genres"):
        n += 1
    if intent.get("mood") or intent.get("_query_mood_explicit"):
        n += 1
    if intent.get("themes") and isinstance(intent["themes"], list) and len(intent["themes"]) > 0:
        n += 1
    if hf.get("prefer_languages"):
        n += 1
    # R40-C: count distinct query→axis preferences as active aspects.
    _qax = intent.get("_query_axis_pref")
    if isinstance(_qax, dict) and _qax:
        n += len(_qax)
    return n


def compute_aspect_coverage_score(
    candidate: Dict[str, Any],
    *,
    required_genres: Optional[List[str]] = None,
    required_themes: Optional[List[str]] = None,
    required_mood: Optional[str] = None,
    required_langs: Optional[List[str]] = None,
    aug_themes_lookup: Optional[Dict[Tuple[str, str], str]] = None,
    aug_mood_lookup: Optional[Tuple[str, str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Generic per-aspect coverage scoring (Vargas RecSys 2014 binomial-style).

    Returns (overall_coverage ∈ [0,1], per-aspect breakdown).

    Per-aspect:
      - genres: |candidate_genres ∩ required_genres| / |required_genres|
      - themes: |aug_themes ∩ required_themes| / |required_themes|
      - mood: 1.0 match / 0.5 trung tính / 0.0 clash
      - lang: 1.0 nếu khớp, 0.0 ngược lại

    Aggregate: mean(active aspects). Aspect rỗng (None / []) bỏ qua.
    Class-agnostic — không đọc intent_class.
    """
    breakdown: Dict[str, float] = {}
    title_lc = str(candidate.get("movie") or "").strip().lower()
    lang_lc = str(candidate.get("language") or "").strip().lower()
    key = (title_lc, lang_lc)

    # 1. Genres coverage — R27-D: tag salience weighting
    # Genres list positional weight: position 1-2 = 1.0, position 3+ = 0.5.
    # Boost ×1.2 nếu aug_themes (LLM-derived) cũng mention genre (high salience).
    # Mục đích: phân biệt Golden Lotus (Action ở position 4-5) khỏi Brotherhood
    # of Blades (Action position 1).
    if required_genres:
        cg_raw = str(candidate.get("genres") or "")
        if cg_raw:
            # Parse ordered list: split bằng comma | semi | "/" | whitespace cluster
            cg_tokens_ordered = [
                g.strip().lower() for g in re.split(r"[,;/]+|\s{2,}", cg_raw)
                if g.strip()
            ]
            if not cg_tokens_ordered:
                # Fallback split bằng single whitespace nếu vẫn rỗng
                cg_tokens_ordered = [
                    g.strip().lower() for g in cg_raw.split()
                    if g.strip()
                ]
            # Position-weighted match
            cg_pos: Dict[str, int] = {}
            for i, g in enumerate(cg_tokens_ordered):
                if g not in cg_pos:
                    cg_pos[g] = i
            # aug_themes for salience boost
            aug_th_blob = ""
            if aug_themes_lookup is not None:
                aug_th_blob = aug_themes_lookup.get(key, "") or ""
            if not aug_th_blob:
                aug_th_blob = str(candidate.get("aug_themes") or "")
            aug_th_blob_lc = aug_th_blob.lower()
            total_weight = 0.0
            for g in required_genres:
                gl = str(g).lower()
                # Position weight
                if gl in cg_pos:
                    pos = cg_pos[gl]
                    pos_w = 1.0 if pos < 2 else 0.5
                else:
                    # Substring fallback (multi-word genres like "Science Fiction")
                    cg_concat = " ".join(cg_tokens_ordered)
                    if gl in cg_concat:
                        # Approx position từ index trong concat
                        idx = cg_concat.find(gl)
                        prefix_words = cg_concat[:idx].count(" ")
                        pos_w = 1.0 if prefix_words < 2 else 0.5
                    else:
                        pos_w = 0.0
                # Salience boost từ aug_themes
                if pos_w > 0 and aug_th_blob_lc and gl in aug_th_blob_lc:
                    pos_w *= 1.2
                total_weight += min(1.0, pos_w)
            breakdown["genres"] = round(
                total_weight / max(len(required_genres), 1), 4
            )
        else:
            breakdown["genres"] = 0.0

    # 2. Themes coverage (sử dụng aug_themes nếu có)
    if required_themes:
        aug_themes = ""
        if aug_themes_lookup is not None:
            aug_themes = aug_themes_lookup.get(key, "")
        if not aug_themes:
            aug_themes = str(candidate.get("aug_themes") or "")
        aug_themes_lc = aug_themes.lower()
        themes_blob = aug_themes_lc + " " + str(candidate.get("synopsis") or "").lower()
        if themes_blob.strip():
            n_match = sum(1 for t in required_themes
                          if str(t).lower() in themes_blob)
            breakdown["themes"] = n_match / max(len(required_themes), 1)
        else:
            breakdown["themes"] = 0.0

    # 3. Mood (light/dark) tone match
    if required_mood:
        aug_mood = ""
        if aug_mood_lookup is not None:
            aug_mood = aug_mood_lookup.get(key, "") if isinstance(aug_mood_lookup, dict) else ""
        if not aug_mood:
            aug_mood = str(candidate.get("aug_mood") or "")
        aug_mood_lc = aug_mood.lower()
        req_lc = required_mood.lower()
        # Simple token presence; mở rộng nếu cần
        _LIGHT_TONES = {"warm", "playful", "uplifting", "light", "witty",
                        "wholesome", "cozy", "feel-good", "tender", "sweet"}
        _DARK_TONES = {"dark", "tense", "bleak", "violent", "grim",
                       "psychological", "noir", "brutal", "harrowing"}
        tokens = set(re.findall(r"[a-z\-]+", aug_mood_lc))
        if req_lc == "light":
            if tokens & _LIGHT_TONES:
                breakdown["mood"] = 1.0
            elif tokens & _DARK_TONES:
                breakdown["mood"] = 0.0
            else:
                breakdown["mood"] = 0.5  # neutral
        elif req_lc == "dark":
            if tokens & _DARK_TONES:
                breakdown["mood"] = 1.0
            elif tokens & _LIGHT_TONES:
                breakdown["mood"] = 0.0
            else:
                breakdown["mood"] = 0.5
        else:
            breakdown["mood"] = 0.5

    # 4. Language hard-match (đã filter ở hard_filter, đây là double-check)
    if required_langs:
        req_set = {str(x).lower() for x in required_langs}
        breakdown["langs"] = 1.0 if lang_lc in req_set else 0.0

    if not breakdown:
        return 1.0, breakdown  # no aspects → trivially full coverage
    overall = sum(breakdown.values()) / len(breakdown)
    return round(overall, 4), breakdown


# ---------------------------------------------------------------------------
# R34-A — Per-candidate score instrumentation (research/debug only).
# Off by default (V2_TRACE_PER_ITEM=0). Khi on, ghi score progression của
# từng candidate qua từng stage vào trace["per_item"][title][stage] = {...}.
# Non-intrusive: snapshot fields đã được populate sẵn trên candidate dict
# bởi mỗi stage. Không modify stage logic.
# ---------------------------------------------------------------------------
_PER_ITEM_TRACE_ENABLED_CACHE: Optional[bool] = None


def _per_item_trace_enabled() -> bool:
    global _PER_ITEM_TRACE_ENABLED_CACHE
    if _PER_ITEM_TRACE_ENABLED_CACHE is None:
        v = (os.getenv("V2_TRACE_PER_ITEM") or "0").strip().lower()
        _PER_ITEM_TRACE_ENABLED_CACHE = v in ("1", "true", "yes", "on")
    return bool(_PER_ITEM_TRACE_ENABLED_CACHE)


def _reset_per_item_trace_cache() -> None:
    """Test helper — clear env-cache so tests can toggle flag at runtime."""
    global _PER_ITEM_TRACE_ENABLED_CACHE
    _PER_ITEM_TRACE_ENABLED_CACHE = None


def _round_field_value(v: Any, ndigits: int = 4) -> Any:
    if isinstance(v, float):
        if v != v:  # NaN
            return None
        return round(v, ndigits)
    if isinstance(v, dict):
        return {k: _round_field_value(vv, ndigits) for k, vv in v.items()}
    if isinstance(v, list):
        return [_round_field_value(x, ndigits) for x in v]
    return v


def _record_item_score(
    trace: Optional[Dict[str, Any]],
    title: Any,
    stage: str,
    **fields: Any,
) -> None:
    """R34-A — Record per-candidate fields for one stage.

    No-op nếu env flag V2_TRACE_PER_ITEM=0, trace None, hoặc title rỗng.
    Idempotent: gọi lại same (title, stage) sẽ overwrite. None fields stripped.
    """
    if not _per_item_trace_enabled() or trace is None:
        return
    t = str(title or "").strip()
    if not t:
        return
    payload = {k: _round_field_value(v) for k, v in fields.items()}
    payload = {k: v for k, v in payload.items() if v is not None}
    if not payload:
        return
    per_item = trace.setdefault("per_item", {})
    item = per_item.setdefault(t, {})
    item[stage] = payload


def _snapshot_stage_fields(
    trace: Optional[Dict[str, Any]],
    candidates: Iterable[Dict[str, Any]],
    stage: str,
    *,
    fields: List[str],
    title_key: str = "movie",
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """R34-A — Snapshot a list of candidates after a stage emits trace.

    Reads `fields` from each candidate dict (fields already populated bởi
    stage code) và ghi vào per_item. Pass `extra` dict cho metadata không
    đến từ candidate (vd intent_class).
    """
    if not _per_item_trace_enabled() or trace is None or not candidates:
        return
    for c in candidates:
        title = c.get(title_key) or c.get("title")
        if not title:
            continue
        payload: Dict[str, Any] = {}
        for f in fields:
            v = c.get(f)
            if v is not None:
                payload[f] = v
        if extra:
            for k, v in extra.items():
                if v is not None:
                    payload[k] = v
        if payload:
            _record_item_score(trace, title, stage, **payload)


def apply_aspect_coverage_boost(
    filtered: List[Dict[str, Any]],
    *,
    intent: Dict[str, Any],
    movies_df: Any,
    boost_per_coverage: Optional[float] = None,
    single_aspect_penalty: Optional[float] = None,
    min_aspects: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Apply coverage-aware boost/penalty.

    Returns (n_boosted, n_penalized, n_active_aspects).

    Skip nếu n_active_aspects < min_aspects (single-aspect query → existing
    pipeline đủ tốt, không can thiệp).
    """
    if not filtered:
        return 0, 0, 0
    try:
        bpc = float(boost_per_coverage if boost_per_coverage is not None
                    else os.getenv("V2_COVERAGE_BOOST", "0.18"))
    except ValueError:
        bpc = 0.18
    try:
        sap = float(single_aspect_penalty if single_aspect_penalty is not None
                    else os.getenv("V2_COVERAGE_PENALTY", "0.25"))
    except ValueError:
        sap = 0.25
    try:
        min_a = int(min_aspects if min_aspects is not None
                    else os.getenv("V2_COVERAGE_MIN_ASPECTS", "2"))
    except ValueError:
        min_a = 2

    n_active = count_active_aspects(intent)
    if n_active < min_a:
        return 0, 0, n_active

    hf = intent.get("hard_filters") or {}
    req_genres = [str(g) for g in (hf.get("include_genres") or [])]
    req_themes = [str(t) for t in (intent.get("themes") or [])]
    req_mood = intent.get("_query_mood_explicit") or intent.get("mood")
    req_langs = [str(l) for l in (hf.get("prefer_languages") or [])]
    req_mood = str(req_mood) if req_mood else None

    # Composite-key lookups (avoid title collision bug)
    aug_themes_lookup: Dict[Tuple[str, str], str] = {}
    aug_mood_lookup: Dict[Tuple[str, str], str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        _titles = movies_df["title"].astype(str)
        _langs = (movies_df["original_language"].astype(str)
                  if "original_language" in movies_df.columns
                  else [""] * len(movies_df))
        _keys = [(str(t).strip().lower(), str(l).strip().lower())
                 for t, l in zip(_titles, _langs)]
        if "aug_themes" in movies_df.columns:
            aug_themes_lookup = dict(zip(_keys, movies_df["aug_themes"].astype(str)))
        if "aug_mood" in movies_df.columns:
            aug_mood_lookup = dict(zip(_keys, movies_df["aug_mood"].astype(str)))

    # Round 18 — Hybrid mode: ≥2 explicit genres require FULL genres coverage.
    # Films missing ANY required genre → strong penalty (-40%). Films covering
    # ALL required genres → max boost (+0.30). Prevents pure-romance dominating
    # when query is "romantic action".
    hybrid_mode = bool(req_genres and len(req_genres) >= 2)

    n_boost = 0
    n_pen = 0
    for c in filtered:
        cov, breakdown = compute_aspect_coverage_score(
            c,
            required_genres=req_genres or None,
            required_themes=req_themes or None,
            required_mood=req_mood,
            required_langs=req_langs or None,
            aug_themes_lookup=aug_themes_lookup,
            aug_mood_lookup=aug_mood_lookup,
        )
        c["_aspect_coverage"] = cov
        c["_aspect_breakdown"] = breakdown
        base = float(c.get("ranking_score", 0.5) or 0.5)

        if hybrid_mode:
            # Strict mode: chỉ boost khi genres-coverage = 1.0 (cover all).
            # Round 21 — bump multiplier 1.6→2.0 (pen) và 1.7→2.0 (boost) cho
            # hybrid intent. Configurable qua env. Bảo vệ khi LLM rerank
            # rate-limited (`llm_rerank=0`) — heuristic phải cover đủ mạnh.
            try:
                _boost_mult = float(os.getenv("V2_COVERAGE_HYBRID_BOOST_MULT") or "2.0")
            except ValueError:
                _boost_mult = 2.0
            try:
                _pen_mult = float(os.getenv("V2_COVERAGE_HYBRID_PENALTY_MULT") or "2.0")
            except ValueError:
                _pen_mult = 2.0
            # R36-B — Exempt canon-protected items from hybrid penalty. Canon
            # items đã pre-vetted as appropriate cho query (wuxia romance-action
            # films chỉ tag Action genre vì TMDB không tag romance subplot).
            # Without exemption: Hero/HOFD/Reign genres_cov=0.5 (Action có,
            # Romance không) → penalty *0.50 → suppressed. Boost vẫn áp dụng
            # nếu full coverage.
            _is_canon_protected = bool(
                c.get("protected") or c.get("_query_canon")
            )
            genres_cov = breakdown.get("genres", 0.0)
            if genres_cov >= 0.99:  # covered all
                c["ranking_score"] = round(base + (bpc * _boost_mult) * cov, 4)
                n_boost += 1
            elif genres_cov < 0.51 and not _is_canon_protected:
                c["ranking_score"] = round(max(0.0, base * (1.0 - sap * _pen_mult)), 4)
                n_pen += 1
            # genres_cov ∈ [0.51, 0.99) — middle, no adjustment
            # Canon-protected items với genres_cov < 0.51: NO adjustment.
        else:
            # Standard mode (single-aspect or non-genre multi-aspect)
            if cov >= 0.70:
                c["ranking_score"] = round(base + bpc * cov, 4)
                n_boost += 1
            elif cov < 0.50:
                c["ranking_score"] = round(max(0.0, base * (1.0 - sap)), 4)
                n_pen += 1
    return n_boost, n_pen, n_active


# Round 13 — Hard mood exclusion regex cho light classes. Phim có aug_mood/themes
# match → DROP. Tách rõ "violent/abuse/nihilistic" (hard block) khỏi
# "melancholic/contemplative" (KHÔNG block — vẫn nằm trong light pool legitimate).
# Round 14 — Expand: tense/ám ảnh/obsession/deception/betrayal/cathartic
# (Decision to Leave aug_mood="tense emotional cathartic" lọt vì regex cũ thiếu).
_HARD_MOOD_EXCLUDE_LIGHT = re.compile(
    r"\b(dark\b|tăm tối|tối tăm|bleak|brutal|tàn bạo|đẫm máu|"
    r"violent|bạo lực|disturbing|nhiễu loạn|abuse|lạm dụng|"
    r"manipulation|thao túng|trauma|sang chấn|nihilistic|vô vọng|"
    r"depressing|harrowing|nightmare|ác mộng|grim|"
    r"horror\b|kinh dị|gore|slasher|"
    r"ultra-violence|war crime|sexual assault|rape|"
    # Round 14 additions — tone tense/dark drama mismatch với light romance
    r"tense\b|căng thẳng|căng não|"
    r"ám ảnh|ngột ngạt|bế tắc|"
    r"obsession|deception|betrayal|"
    r"cathartic|tragic|toxic|"
    r"power-corruption|crime\b)\b",
    re.I,
)


# Round 14 — Director blacklist cho light classes. Đạo diễn sau làm phim
# romance/drama nhưng tone CỐ HỮU dark/abuse/manipulation — không phù hợp
# LIGHT_ROMANCE / COZY_FEELGOOD / FUN_ANIMATION dù aug_themes/mood không
# thể hiện đủ darkness. (Aug data sparse là root cause; director-level
# guard là defense-in-depth.)
_DIRECTOR_HARD_EXCLUDE_LIGHT: set = {
    "kim ki-duk",  # Bad Guy, The Isle, Pieta — dark abuse romance
    "park chan-wook",  # Decision to Leave, The Handmaiden — noir romance
    "lars von trier",  # Antichrist, Nymphomaniac, Dogville
    "gaspar noé",  # Irreversible, Love
    "gaspar noe",
    "michael haneke",  # Funny Games, Amour, The White Ribbon
    "yorgos lanthimos",  # The Lobster, Killing of a Sacred Deer
    "todd solondz",  # Happiness, Welcome to the Dollhouse
    "harmony korine",  # Spring Breakers, Gummo
    "catherine breillat",  # Romance, Fat Girl
    "kim jee-woon",  # I Saw the Devil, A Bittersweet Life — dark thrillers
}


# Round 14 — Plot/overview hard-negative tokens. Aug_themes sparse không catch
# Bad Guy ("pimp/prostitution"). Scan overview text trực tiếp.
_OVERVIEW_HARD_EXCLUDE_LIGHT = re.compile(
    r"\b(pimp|prostitut(?:e|ion)|brothel|sex worker|"
    r"rape|raping|raped|sexual assault|"
    r"abuse|abusive|abuser|domestic violence|"
    r"torture|tortured|"
    r"incest|pedophile|pedophilia|"
    r"human trafficking|sex trafficking|trafficked|"
    r"hostage|kidnap(?:ped|ping)?|"
    r"serial killer|murderer|massacre|genocide|"
    r"suicide|self-harm|"
    r"heroin|meth(?:amphetamine)?|crack cocaine|drug addict)\b",
    re.I,
)


# ── Round 17 Phase 3 — Raunchy/standup/shock-comedy keyword guard ─────
# Phim Jackass/Movie 43/Harold Kumar/Bill Burr standup lọt vào COZY_FEELGOOD
# vì aug_mood='light witty' generic. Keywords field (TMDB) chứa signals tinh
# hơn: stand-upcomedy / pain / stunt / sexualdeviants / stoner / laxative.
# Token "standupcomedy" và "stand-up" cùng pattern (TMDB inconsistent spacing).
_RAUNCHY_KEYWORDS_PATTERN = re.compile(
    r"(?:\bstand[\s-]?up(?:comedy)?\b|\bstandup(?:comedy)?\b|\bconcert\s*film\b|"
    r"\bcomedy\s*special\b|\bsexualdeviants?\b|\bsexual\s*deviants?\b|"
    r"\blaxative\b|\bgross[\s-]?out\b|\bgrossout\b|"
    r"\bstoner\b|\bcannabis\b|\bweed\b|\bdrunken\b|"
    r"\bprank(?:s|ster)?\b|\bstunt(?:s|man)?\b|\bstupidity\b|"
    r"\braunchy\b|\bvulgar\b|\bcrude\s*humor\b|\bshock\s*humor\b|"
    r"\bnudity\b|\bmasturb\w+\b|\borgy\b|\bsexploit\w+\b|"
    r"\bfart\s*humor\b|\bbathroom\s*humor\b|\btoilet\s*humor\b)",
    re.I,
)

# Genre signal: TMDB "TV Movie" tag — phim made-for-TV. Bill Burr standup
# có genres='Comedy TV Movie'. Drop khi class hard_mood_exclude=True.
_TVMOVIE_GENRE_PATTERN = re.compile(r"\bTV\s*Movie\b", re.I)


def apply_hard_mood_exclusion(
    filtered: List[Dict[str, Any]],
    *,
    intent_class_config: Dict[str, Any],
    movies_df: Any,
    top_k: int,
) -> int:
    """Round 13/14 — Hard drop dark/violent/abuse candidates cho light classes.

    3 layers of detection (Round 14):
      L1: aug_mood/themes/style regex match (_HARD_MOOD_EXCLUDE_LIGHT)
      L2: director blacklist (_DIRECTOR_HARD_EXCLUDE_LIGHT)
      L3: overview/synopsis plot tokens (_OVERVIEW_HARD_EXCLUDE_LIGHT)

    Bad Guy (Kim Ki-duk, overview="pimp...prostitution") → drop via L2+L3.
    Decision to Leave (mood="tense emotional cathartic") → drop via L1
    (tense+cathartic both in expanded regex).

    Skip nếu retrieval_policy.hard_mood_exclude=False.
    Safety: revert nếu after_n < top_k * 2.
    """
    rp = (intent_class_config or {}).get("retrieval_policy") or {}
    if not rp.get("hard_mood_exclude"):
        return 0
    if not filtered:
        return 0
    pat = _HARD_MOOD_EXCLUDE_LIGHT
    overview_pat = _OVERVIEW_HARD_EXCLUDE_LIGHT
    dir_blacklist = _DIRECTOR_HARD_EXCLUDE_LIGHT

    # Round 17 — Title collision fix. 3+ films cùng tên "Ballerina" (ko action
    # thriller, en Animation, en John Wick spinoff). dict(zip(title, …)) chỉ
    # keep last value → lookup trả về phim sai → Ballerina ko escape filter.
    # Composite key (title_lower, lang_lower) tránh collision.
    def _comp_key(title: str, lang: str) -> Tuple[str, str]:
        return (str(title or "").strip().lower(), str(lang or "").strip().lower())

    mood_by_tl: Dict[Tuple[str, str], str] = {}
    themes_by_tl: Dict[Tuple[str, str], str] = {}
    style_by_tl: Dict[Tuple[str, str], str] = {}
    director_by_tl: Dict[Tuple[str, str], str] = {}
    overview_by_tl: Dict[Tuple[str, str], str] = {}
    # Round 17 Phase 3 — L4/L5 lookups (keywords + genres) cho raunchy/standup filter
    keywords_by_tl: Dict[Tuple[str, str], str] = {}
    genres_by_tl: Dict[Tuple[str, str], str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        _titles = movies_df["title"].astype(str)
        _langs = movies_df["original_language"].astype(str) if "original_language" in movies_df.columns else [""] * len(movies_df)
        _keys = [_comp_key(t, l) for t, l in zip(_titles, _langs)]
        if "aug_mood" in movies_df.columns:
            mood_by_tl = dict(zip(_keys, movies_df["aug_mood"].astype(str)))
        if "aug_themes" in movies_df.columns:
            themes_by_tl = dict(zip(_keys, movies_df["aug_themes"].astype(str)))
        if "aug_style" in movies_df.columns:
            style_by_tl = dict(zip(_keys, movies_df["aug_style"].astype(str)))
        if "director" in movies_df.columns:
            director_by_tl = dict(zip(_keys, movies_df["director"].astype(str)))
        if "overview" in movies_df.columns:
            overview_by_tl = dict(zip(_keys, movies_df["overview"].astype(str)))
        if "keywords" in movies_df.columns:
            keywords_by_tl = dict(zip(_keys, movies_df["keywords"].astype(str)))
        if "genres" in movies_df.columns:
            genres_by_tl = dict(zip(_keys, movies_df["genres"].astype(str)))

    to_drop_ids: set = set()
    drop_reasons: Dict[int, str] = {}  # for debug
    for c in filtered:
        title = str(c.get("movie") or "")
        lang = str(c.get("language") or "")
        key = _comp_key(title, lang)
        # L1 — aug fields
        blob = (
            mood_by_tl.get(key, "")
            + " " + themes_by_tl.get(key, "")
            + " " + style_by_tl.get(key, "")
        ).lower()
        if pat.search(blob):
            to_drop_ids.add(id(c))
            drop_reasons[id(c)] = "aug_mood"
            continue
        # L2 — director blacklist
        director = director_by_tl.get(key, "").lower().strip()
        if director:
            # director field may be "Park Chan-wook, Park So-hyun" — split + check
            for d in re.split(r"[,;]+", director):
                if d.strip() in dir_blacklist:
                    to_drop_ids.add(id(c))
                    drop_reasons[id(c)] = f"director({d.strip()})"
                    break
        if id(c) in to_drop_ids:
            continue
        # L3 — overview/synopsis hard tokens
        overview = overview_by_tl.get(key, "") or str(c.get("synopsis") or "")
        if overview and overview_pat.search(overview):
            to_drop_ids.add(id(c))
            drop_reasons[id(c)] = "overview"
            continue
        # L4 — TMDB keywords raunchy/standup/shock signals
        kw = keywords_by_tl.get(key, "")
        if kw:
            m_raunchy = _RAUNCHY_KEYWORDS_PATTERN.search(kw)
            if m_raunchy:
                to_drop_ids.add(id(c))
                drop_reasons[id(c)] = f"keyword({m_raunchy.group(0)})"
                continue
        # L5 — Genre "TV Movie" (standup specials, made-for-TV)
        gen = genres_by_tl.get(key, "") or str(c.get("genres") or "")
        if gen and _TVMOVIE_GENRE_PATTERN.search(gen):
            to_drop_ids.add(id(c))
            drop_reasons[id(c)] = "genre(TV Movie)"
    after_n = len(filtered) - len(to_drop_ids)
    if after_n < max(top_k * 2, 8):
        return -1  # signal safety revert
    if not to_drop_ids:
        return 0
    # Annotate dropped for trace visibility (optional debug)
    for c in filtered:
        if id(c) in drop_reasons:
            c["_hard_mood_drop_reason"] = drop_reasons[id(c)]
    filtered[:] = [c for c in filtered if id(c) not in to_drop_ids]
    return len(to_drop_ids)


def apply_topic_mismatch_penalty(
    filtered: List[Dict[str, Any]],
    *,
    query_topic: str,
    movies_df: Any,
    top_k: int,
    hard_cut: bool = True,
) -> int:
    """Round 11/13 — topic-mismatch filter.

    Pattern check trên (aug_themes + aug_style + genres). Nếu mismatch:
      - Phim thuộc subtype_canon (đã được force-inject) → SKIP (trust canon)
      - Còn lại → (Round 13) HARD CUT mặc định, fallback multiplicative
        penalty -30% nếu pool sẽ quá nhỏ (< top_k*2).

    Returns:
      - n_drop >= 0: số phim bị cut (hard) hoặc penalty
      - -1: revert do coverage poor (>80% candidates sẽ bị penalize)
    """
    spec = _TOPIC_BOOST_TAGS.get(query_topic)
    if not spec or not filtered:
        return 0
    theme_re, ok_genres = spec
    pat = re.compile(theme_re, re.I)
    ok_genres_lc = [g.lower() for g in ok_genres]

    # Build aug fields lookup (cùng pattern Round 10 density gate)
    _themes_by_title: Dict[str, str] = {}
    _style_by_title: Dict[str, str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        _tcol = movies_df["title"].astype(str)
        if "aug_themes" in movies_df.columns:
            _themes_by_title = dict(zip(_tcol, movies_df["aug_themes"].astype(str)))
        if "aug_style" in movies_df.columns:
            _style_by_title = dict(zip(_tcol, movies_df["aug_style"].astype(str)))

    to_action: List[Dict[str, Any]] = []
    for c in filtered:
        if c.get("_subtype_canon"):
            continue  # trust canon
        title = str(c.get("movie") or "")
        themes = (_themes_by_title.get(title, "") + " "
                  + _style_by_title.get(title, "")).lower()
        genres = str(c.get("genres") or "").lower()
        theme_hit = bool(pat.search(themes))
        genre_hit = any(g in genres for g in ok_genres_lc)
        if not (theme_hit or genre_hit):
            to_action.append(c)

    # Safety: nếu sẽ penalize ≥80% pool → coverage data nghèo, revert hết.
    if len(to_action) >= max(int(len(filtered) * 0.80), 1):
        return -1

    if hard_cut:
        # Round 13 — HARD CUT. Fallback to multiplicative nếu pool còn lại nhỏ.
        after_n = len(filtered) - len(to_action)
        if after_n < max(top_k * 2, 8):
            # Pool too small → revert sang penalty mode
            for c in to_action:
                base = float(c.get("ranking_score", 0.5) or 0.5)
                c["ranking_score"] = round(max(0.0, base * 0.70), 4)
                c["_topic_mismatch_penalty"] = 0.30
            return -len(to_action)  # negative magnitude = revert-to-penalty
        # Hard cut path
        drop_ids = {id(c) for c in to_action}
        filtered[:] = [c for c in filtered if id(c) not in drop_ids]
        return len(to_action)

    # Multiplicative penalty (legacy path)
    n_pen = 0
    for c in to_action:
        base = float(c.get("ranking_score", 0.5) or 0.5)
        c["ranking_score"] = round(max(0.0, base * 0.70), 4)
        c["_topic_mismatch_penalty"] = 0.30
        n_pen += 1
    return n_pen


# Round 12 — Topic-specific lexicon injected vào retrieval query (KHÔNG dùng
# profile axis tokens). Khi user gõ topic explicit, BGE embedding cần token
# liên quan content (galaxy/astronaut...) chứ không phải profile axes
# (morally-complex/intelligent/...). Map giữ ngắn (~8 tokens) để không dilute.
_TOPIC_QUERY_LEXICON: Dict[str, List[str]] = {
    "space": ["space", "galaxy", "astronaut", "interstellar", "cosmic",
              "alien", "spaceship", "outer space"],
    "war": ["war", "battle", "combat", "soldier", "battlefield",
            "wwii", "trench"],
    "samurai": ["samurai", "ronin", "bushido", "katana", "feudal japan",
                "kurosawa"],
    "kungfu": ["kung fu", "martial arts", "wushu", "kungfu", "fighter"],
    "horror": ["horror", "haunted", "supernatural", "demonic", "exorcism"],
    "zombie": ["zombie", "undead", "outbreak", "survival apocalypse"],
    "vampire": ["vampire", "dracula", "gothic", "blood"],
    "dinosaur": ["dinosaur", "jurassic", "prehistoric"],
    "heist": ["heist", "robbery", "caper", "crew", "vault"],
    "courtroom": ["courtroom", "trial", "attorney", "legal drama"],
}


def enrich_query_for_embedding(
    query: str,
    intent: Dict[str, Any],
    *,
    profile: Optional[Dict[str, Any]] = None,
    query_topic_hint: Optional[str] = None,
    intent_class_hint: Optional[str] = None,
    spec_score: Optional[float] = None,
) -> str:
    """Append English bridge phrases so MiniLM matches EN-trained embeddings.

    Round 12 — Khi `query_topic_hint` set (HOẶC is_warm_query/is_genre_locked),
    QUERY EXPLICIT path: chỉ append topic-specific lexicon + iso_lang bridge.
    KHÔNG inject profile axis tokens / archetype lex / auteur taste / themes_pref
    — profile vẫn contribute qua embedding blend (alpha=0.85) ở caller, KHÔNG
    qua textual contamination. Vague queries (no signal) giữ behavior cũ.

    Append:
      - VN→EN bridge tokens (Hàn → korean, etc.)
      - genres user gõ explicit (Fix A++)
      - **PROFILE-FIRST**: nếu query ngắn (<= 6 từ) và profile có themes_pref/
        narrative_style → ưu tiên signal user, BỎ intent.themes (LLM hay bịa
        themes generic từ query vague, làm pollute retrieval).
      - mood (intent hoặc profile)
    """
    parts: List[str] = [query.strip()]
    seen_tail: set = set()
    for pat, en in _QUERY_VN_BRIDGE:
        if pat.search(query) and en not in seen_tail:
            parts.append(en)
            seen_tail.add(en)

    # Warm-mood detection — khi query có signal warm/light/romance/comedy →
    # SUPPRESS dark thriller axis tokens (morally-complex institutional dark)
    # và inject warm tokens. Tránh profile prestige_thriller pollute query
    # "phim cảm động ấm áp" → dội về Fight Club/Inception/Clockwork Orange.
    # Dùng _LIGHT_QUERY_SIGNALS module-level — đã mở rộng cho "giải trí",
    # "cuối tuần", "entertainment", "weekend" (Round 9 fix profile bleed).
    is_warm_query = bool(_LIGHT_QUERY_SIGNALS.search(query or ""))

    # Genre-locked queries: animation / oscar / classic → SUPPRESS profile signal.
    # Lý do: ml_15 profile (heavy thriller) cho query "phim hoạt hình hay" →
    # FAISS top-2000 retrieve 0 Animation vì query bị thriller-pollute. Khi
    # user gõ rõ genre/era marker, ưu tiên genre signal trên profile.
    _q_low_full = (query or "").lower()
    is_animation_query = bool(re.search(r"hoạt\s*hình|hoat\s*hinh|\banimation\b|cartoon|anime|pixar|ghibli|disney", _q_low_full))
    is_oscar_query = bool(re.search(r"\boscar\b|academy\s*award|best.?picture|giải\s*oscar|giai\s*oscar", _q_low_full))
    is_classic_query = bool(re.search(r"kinh\s*điển|kinh\s*dien|cổ\s*điển|co\s*dien|\bclassic\b|kinh\s*điển", _q_low_full))
    is_genre_locked = is_animation_query or is_oscar_query
    # Inject genre-specific lex
    if is_animation_query:
        for tok in "animated cartoon pixar ghibli disney dreamworks 2d 3d cgi stop-motion".split():
            if tok.lower() not in seen_tail:
                parts.append(tok)
                seen_tail.add(tok.lower())
    if is_oscar_query:
        for tok in "oscar academy-award best-picture acclaimed prestige award-winning critically-praised".split():
            if tok.lower() not in seen_tail:
                parts.append(tok)
                seen_tail.add(tok.lower())
    if is_classic_query:
        for tok in "classic golden-age iconic legendary timeless influential canonical".split():
            if tok.lower() not in seen_tail:
                parts.append(tok)
                seen_tail.add(tok.lower())
    hf = intent.get("hard_filters") or {}
    for g in hf.get("include_genres") or []:
        s = str(g).strip()
        if s and s.lower() not in seen_tail:
            parts.append(s)
            seen_tail.add(s.lower())

    # Round 12 — Query Purity short-circuit. Khi query có topic explicit,
    # CHỈ inject topic-specific lexicon (8 tokens) + đã có genre/oscar/classic
    # lex ở trên. KHÔNG inject profile axes/archetype/auteur — profile vẫn
    # contribute qua embedding blend (alpha=0.85) ở caller. Vague queries
    # (không topic, không warm/light/genre-locked) giữ behavior cũ (PROFILE-FIRST).
    # Round 14 — Class-aware purity: nếu intent_class resolve cụ thể
    # (LIGHT_ROMANCE/COZY_FEELGOOD/FUN_ANIMATION/KOREAN_THRILLER/NOIR_THRILLER/
    # HUMAN_DRAMA/CEREBRAL_SCI_FI/CEREBRAL_ACTION/DARK_CEREBRAL), treat như
    # explicit signal — query "korean romance" → LIGHT_ROMANCE → skip profile
    # axis pollution (morally-complex/intelligent/cerebral/etc.).
    _CLASS_TRIGGERS_PURITY = {
        "LIGHT_ROMANCE", "COZY_FEELGOOD", "FUN_ANIMATION",
        "KOREAN_THRILLER", "NOIR_THRILLER", "HUMAN_DRAMA",
        "CEREBRAL_SCI_FI", "CEREBRAL_ACTION", "DARK_CEREBRAL",
    }
    _class_explicit = bool(intent_class_hint and intent_class_hint in _CLASS_TRIGGERS_PURITY)
    # Round 32-C — High query specificity → treat as explicit, skip profile bleed.
    # Citation: Teevan SIGIR 2008, Bennett 2012. Threshold via env (default 0.70).
    _spec_explicit = False
    if spec_score is not None and (
        os.getenv("V2_PROFILE_STRIP_ON_HIGH_SPEC") or "1"
    ).strip().lower() in ("1", "true", "yes", "on"):
        try:
            _spec_thr_r32 = float(os.getenv("V2_PROFILE_STRIP_SPEC") or "0.70")
        except ValueError:
            _spec_thr_r32 = 0.70
        _spec_explicit = float(spec_score) >= _spec_thr_r32
    _query_explicit = (bool(query_topic_hint) or is_warm_query
                       or is_genre_locked or _class_explicit
                       or _spec_explicit)
    if query_topic_hint and query_topic_hint in _TOPIC_QUERY_LEXICON:
        for tok in _TOPIC_QUERY_LEXICON[query_topic_hint]:
            tk = tok.lower()
            if tk not in seen_tail:
                parts.append(tok)
                seen_tail.add(tk)
    if _query_explicit:
        # iso_lang bridge — language preference vẫn relevant (Korean user vẫn
        # muốn Korean comedy cho "phim vui vẻ cuối tuần" + Korean profile)
        if profile:
            for iso in (profile.get("iso_langs_pref") or [])[:1]:
                tk = str(iso).strip().lower()
                if tk and tk not in seen_tail:
                    parts.append(tk)
                    seen_tail.add(tk)
        return _dedupe_tokens_join(parts)

    # Query ngắn + có profile → ưu tiên signal taste user. Ưu tiên thứ tự:
    # narrative_style + auteur_taste (style markers stable) >> themes_pref
    # (themes hay overfit "memory/grief" pull melodrama).
    _MELODRAMA_THEMES = {"memory", "grief", "loss", "healing", "trauma", "love",
                          "family", "romance", "friendship", "nostalgia"}
    # Archetype → static lexicon expand. Khi profile có archetype + competence/
    # investigation axis cao, inject explicit markers vào query để retrieval
    # tách prestige_thriller khỏi prestige_drama (cả hai cùng slow-burn).
    _ARCHETYPE_LEX = {
        "prestige_thriller": "investigation procedural crime-network institutional-corruption competence strategic-tension",
        "prestige_drama": "character-study contemplative meditative grief memory introspection",
        "arthouse_festival": "auteur formal-experimentation slow-cinema festival",
        "popcorn_genre": "entertainment plot-driven action",
        # mixed_eclectic: KHÔNG inject thriller-lex để không đè bias một cluster lên cluster khác.
        # Thay vào đó dùng axes (competence/intellectual_density) + multi-mood để cover diverse taste.
        "mixed_eclectic": "",
    }
    # Numeric axes → text tokens. Cap top-2 axes ≥0.7 STRICT để không dilute.
    # Khi auteur cap 4→2 đã free 4 token, có chỗ cho 1 axis bổ sung từ
    # competence/investigation (≥0.6) — pull được institutional cinema (1987,
    # A Taxi Driver, Default, Inside Men) thay vì chỉ thriller thuần.
    def _axis_tokens(prof: Dict[str, Any]) -> List[str]:
        candidates: List[Tuple[float, str]] = []
        intel = prof.get("intellectual_density")
        if isinstance(intel, (int, float)) and intel >= 0.7:
            candidates.append((float(intel), "intelligent cerebral"))
        moral = prof.get("moral_complexity")
        if isinstance(moral, (int, float)) and moral >= 0.7:
            candidates.append((float(moral), "morally-complex"))
        realism = prof.get("realism_pref")
        if isinstance(realism, (int, float)) and realism >= 0.7:
            candidates.append((float(realism), "grounded-realism"))
        candidates.sort(key=lambda x: -x[0])
        out: List[str] = []
        for _, phrase in candidates[:2]:
            out.extend(phrase.split())
        # Bonus axis: competence/investigation ≥0.6 → institutional/procedural lex.
        # Pull whistleblower/political/financial-crisis cinema khi user latent
        # taste có competence+investigation (≥0.6 nhưng chưa qua 0.7).
        comp = prof.get("competence_axis")
        inv = prof.get("investigation_axis")
        if (isinstance(comp, (int, float)) and comp >= 0.6) or \
           (isinstance(inv, (int, float)) and inv >= 0.6):
            out.extend("institutional procedural".split())
        return out

    query_word_n = len([w for w in re.split(r"\s+", query.strip()) if w])
    use_profile_themes = (
        query_word_n <= 6
        and profile
        and (profile.get("themes_pref") or profile.get("narrative_style"))
    )
    if use_profile_themes:
        arche = str(profile.get("archetype_class") or "").lower()
        is_eclectic = arche == "mixed_eclectic"
        # Cap số terms khi eclectic — phải CHẶT (giảm hơn nữa) để query không bị dilute.
        # Lý do: short query "phim hay han quoc" + enrichment thành toàn nội dung →
        # nếu enrichment >12 tokens, BGE embedding mất focus → non-Korean cùng tone
        # lên top, masterpiece Korean (Memories of Murder) bị đẩy ra khỏi top-400.
        cap_ns = 2 if is_eclectic else 4
        cap_au = 1 if is_eclectic else 3
        cap_th = 2 if is_eclectic else 4
        cap_mood = 1 if is_eclectic else 2

        # Warm / genre-locked query → suppress dark archetype lex + dark axis tokens.
        # Profile của ml_23/15 (prestige_thriller-lean) inject institutional/dark
        # cho query "phim ấm áp" → kéo Inception/Clockwork Orange lên top, hoặc
        # "phim hoạt hình hay" → FAISS retrieve 0 Animation vì query thriller-heavy.
        suppress_dark = is_warm_query or is_genre_locked
        if is_warm_query:
            for tok in "heartwarming uplifting hopeful tender feel-good".split():
                if tok.lower() not in seen_tail:
                    parts.append(tok)
                    seen_tail.add(tok.lower())
        if suppress_dark and not is_warm_query:
            # Genre-locked nhưng không warm → vẫn cần inject genre-relevant axis,
            # nhưng skip dark archetype lex. Không thêm warm tokens.
            pass
        if not suppress_dark:
            # Archetype expansion đầu (skip nếu eclectic)
            lex = _ARCHETYPE_LEX.get(arche, "")
            if lex:
                for tok in lex.split():
                    if tok and tok.lower() not in seen_tail:
                        parts.append(tok)
                        seen_tail.add(tok.lower())
            # Numeric axes → tokens (đặc biệt quan trọng với eclectic — bù lại
            # archetype lex bị skip, vẫn pull được competence/intellectual cluster)
            for tok in _axis_tokens(profile):
                if tok.lower() not in seen_tail:
                    parts.append(tok)
                    seen_tail.add(tok.lower())
        # narrative_style — markers ổn định (slow-burn, dialogue-driven).
        # Skip cho genre-locked queries (animation/oscar) vì slow-burn không phù
        # hợp với hoạt hình Disney/Pixar và Oscar có nhiều thể loại đa dạng.
        if not is_genre_locked:
            for ns in (profile.get("narrative_style") or [])[:cap_ns]:
                s = str(ns).strip()
                if s and s.lower() not in seen_tail:
                    parts.append(s)
                    seen_tail.add(s.lower())
        # auteur_taste signal mạnh hơn theme adjectives chung.
        # Country-aware: nếu query xác định iso_langs (Hàn/Nhật/…), inject
        # auteur của country đó (Park Chan-wook, Bong Joon-ho cho ko) THAY VÌ
        # profile.auteur_taste (Hollywood-centric Nolan/Fincher). Profile auteur
        # vẫn dùng nếu không có country match. Skip cho genre-locked.
        iso_langs_q = [str(x).lower() for x in (hf.get("prefer_languages") or [])]
        country_auteurs: List[str] = []
        if not is_genre_locked:
            for iso in iso_langs_q:
                if iso in _COUNTRY_AUTEURS:
                    country_auteurs = _COUNTRY_AUTEURS[iso]
                    break
        if country_auteurs:
            # Cap 2 director — over-injection (4+ tên) dilute embedding + over-personalize.
            for full_name in country_auteurs[:2]:
                for tok in full_name.split():
                    if tok and tok.lower() not in seen_tail:
                        parts.append(tok)
                        seen_tail.add(tok.lower())
        elif not is_genre_locked and not is_warm_query:
            # Skip auteur injection khi warm query — Nolan/Fincher (dark cerebral)
            # bias query "phim nhẹ nhàng lãng mạn" sang existential thriller.
            for at in (profile.get("auteur_taste") or [])[:cap_au]:
                s = str(at).strip()
                if s and s.lower() not in seen_tail:
                    parts.append(s)
                    seen_tail.add(s.lower())
        # themes_pref — filter bỏ melodrama themes nếu archetype thuộc thriller
        thriller_lean = arche in {"prestige_thriller", "popcorn_genre"}
        # Dark theme markers loại khi is_warm_query / is_genre_locked.
        _dark_themes = {"moral-ambiguity", "institutional-failure", "institutional-corruption",
                         "survival-against-odds", "revenge", "betrayal", "violence",
                         "power-dynamics", "existential", "investigation"}
        # Eclectic + có mood_clusters → sample 1 theme từ cluster phù hợp mood query.
        # Warm query → ưu tiên cluster có tones warm/witty/hopeful. Default → top-2 cluster.
        # Genre-locked (animation/oscar) → skip cluster sampling entirely.
        clusters = profile.get("mood_clusters") if is_eclectic else None
        if is_genre_locked:
            clusters = None
        if clusters and isinstance(clusters, list):
            def _is_warm_cluster(c: Dict[str, Any]) -> bool:
                tones = " ".join(str(t).lower() for t in (c.get("tones") or []))
                return any(w in tones for w in ("warm", "witty", "hopeful", "tender", "uplift", "feel-good", "cozy"))

            if is_warm_query:
                warm_clusters = [c for c in clusters if isinstance(c, dict) and _is_warm_cluster(c)]
                pool = warm_clusters[:2] if warm_clusters else clusters[:1]
            else:
                pool = clusters[:2]
            for cluster in pool:
                if not isinstance(cluster, dict):
                    continue
                for th in (cluster.get("themes") or [])[:1]:
                    s = str(th).strip()
                    sl = s.lower()
                    if not s or sl in seen_tail:
                        continue
                    if (is_warm_query or is_genre_locked) and sl in _dark_themes:
                        continue
                    parts.append(s)
                    seen_tail.add(sl)
        elif not is_genre_locked:
            for th in (profile.get("themes_pref") or [])[:cap_th]:
                s = str(th).strip()
                sl = s.lower()
                if not s or sl in seen_tail:
                    continue
                if thriller_lean and sl in _MELODRAMA_THEMES:
                    continue
                if (is_warm_query or is_genre_locked) and sl in _dark_themes:
                    continue
                parts.append(s)
                seen_tail.add(sl)
    else:
        for th in (intent.get("themes") or [])[:3]:
            s = str(th).strip()
            if s and s.lower() not in seen_tail:
                parts.append(s)
                seen_tail.add(s.lower())
        cap_mood = 2
    mood = intent.get("mood")
    _dark_tones = {"dark", "tense", "bleak", "grim", "melancholy", "violent", "brutal"}
    if mood:
        ml = str(mood).lower()
        if not (is_warm_query and ml in _dark_tones):
            parts.append(str(mood))
    elif profile:
        # Eclectic + clusters → 1 tone từ TOP-2 cluster (compact). Nếu không có
        # clusters thì fallback mood_pref với cap_mood.
        arche_local = str(profile.get("archetype_class") or "").lower()
        clusters_local = profile.get("mood_clusters") if arche_local == "mixed_eclectic" else None
        if clusters_local and isinstance(clusters_local, list):
            for cluster in clusters_local[:2]:
                if not isinstance(cluster, dict):
                    continue
                for tn in (cluster.get("tones") or [])[:1]:
                    s = str(tn).strip()
                    sl = s.lower()
                    if not s or sl in seen_tail:
                        continue
                    if is_warm_query and sl in _dark_tones:
                        continue
                    parts.append(s)
                    seen_tail.add(sl)
        else:
            for m in (profile.get("mood_pref") or [])[:cap_mood]:
                s = str(m).strip()
                sl = s.lower()
                if not s or sl in seen_tail:
                    continue
                if is_warm_query and sl in _dark_tones:
                    continue
                parts.append(s)
                seen_tail.add(sl)
    return _dedupe_tokens_join(parts)


def _dedupe_tokens_join(parts: List[str]) -> str:
    """Token-level dedupe trước khi join. `seen_tail` cũ track theo full-string
    ("romance romantic") nên include_genres "Romance" vẫn được append lần 2 →
    query_text duplicate "Action Romance Action Romance". Generic cho mọi
    multi-token bridge phrase. Round 21.
    """
    final_tokens: List[str] = []
    final_seen: set = set()
    for p in parts:
        for tok in str(p).split():
            tlow = tok.lower().strip(",.:;!?()[]{}\"'")
            if not tlow or tlow in final_seen:
                continue
            final_seen.add(tlow)
            final_tokens.append(tok)
    return " ".join(final_tokens)


# ---------------------------------------------------------------------------
# Quality gate — loại phim noise (vote_count thấp / score thấp / metadata sparse)
# khi pool còn nhiều. Bảo toàn pool >= top_k * 2 sau khi cắt.
# ---------------------------------------------------------------------------
def apply_quality_gate(
    candidates: List[Dict[str, Any]],
    *,
    min_votes: int = 50,
    min_score: float = 25.0,
    keep_at_least: int = 10,
) -> List[Dict[str, Any]]:
    if not candidates or (min_votes <= 0 and min_score <= 0):
        return candidates
    def _ok(c: Dict[str, Any]) -> bool:
        try:
            v = int(c.get("vote_count") or 0)
        except (TypeError, ValueError):
            v = 0
        try:
            s = float(c.get("score") or 0.0)
        except (TypeError, ValueError):
            s = 0.0
        return (v >= min_votes) and (s >= min_score)
    passed = [c for c in candidates if _ok(c)]
    # Relax tier 1: chỉ vote_count
    if len(passed) < keep_at_least:
        relaxed = [c for c in candidates
                   if int(c.get("vote_count") or 0) >= max(10, min_votes // 5)]
        if len(relaxed) > len(passed):
            passed = relaxed
    # Last resort: trả nguyên (không phá pool)
    if len(passed) < keep_at_least:
        return candidates
    return passed


# ---------------------------------------------------------------------------
# Offline user profile loader (Data/user_profiles.json:llm_profile).
# ---------------------------------------------------------------------------
def load_llm_profile(user_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not user_id:
        return None
    try:
        data = json.loads(_PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    prof = (data.get("profiles") or {}).get(str(user_id)) or {}
    llm = prof.get("llm_profile")
    if isinstance(llm, dict):
        return llm
    return None


_DARK_MOOD_VOCAB = {
    "dark", "tense", "bleak", "grim", "melancholy", "violent", "brutal",
    "heavy", "psychological", "noir", "dystopian", "disturbing", "harrowing",
    "nihilistic", "gritty", "u ám", "tăm tối", "đen tối", "tâm lý nặng",
}
_LIGHT_MOOD_VOCAB = {
    "warm", "light", "feel-good", "feel good", "uplifting", "heartwarming",
    "wholesome", "cozy", "sweet", "tender", "romantic", "playful", "joyful",
    "ấm áp", "vui vẻ", "nhẹ nhàng", "lãng mạn",
}


def merge_profile_into_intent(
    intent: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
    *,
    query_mood_explicit: Optional[str] = None,
) -> None:
    """Soft merge — TUYỆT ĐỐI không bơm liked_genres của profile thành hard filter.

    Lý do (Fix A): nếu profile có liked_genres=[action, drama, thriller, sci-fi] thì
    `apply_hard_filters` sẽ loại sạch phim Crime/Mystery/War thuần (Memories of Murder,
    Burning, Joint Security Area...) — đập bay luôn nhóm phim chất lượng nhất hợp với gu
    cerebral của user. Genre chỉ vào hard filter khi user **gõ rõ** trong query
    (extract_intent đã handle).

    - disliked_genres → exclude_genres: GIỮ (user nói không thích thì cứ tránh).
    - mood / themes → soft signal cho reason & query enrichment, KHÔNG hard filter.
    - query_mood_explicit (Round 9): nếu query có signal "light"/"dark" rõ ràng,
      bảo vệ mood của query khỏi bị profile/LLM override theo hướng ngược.
    """
    if not profile:
        # Vẫn cần sửa mood conflict (LLM đôi khi hallucinate mood ngược query)
        cur_mood = str(intent.get("mood") or "").strip().lower()
        if query_mood_explicit == "light" and cur_mood in _DARK_MOOD_VOCAB:
            intent["mood"] = "light"
        elif query_mood_explicit == "dark" and cur_mood in _LIGHT_MOOD_VOCAB:
            intent["mood"] = "dark"
        return
    hf = intent.setdefault("hard_filters", {})
    if not hf.get("exclude_genres") and profile.get("disliked_genres"):
        hf["exclude_genres"] = [str(g).title() for g in profile["disliked_genres"] if str(g).strip()]

    # Mood merge — gard bằng query_mood_explicit để query không bị profile/LLM
    # bleed cuốn theo. Vd profile mood_pref=["dark"] + query "vui vẻ cuối tuần"
    # → KHÔNG fill mood="dark". Nếu LLM đã set mood="dark" do behavior_summary,
    # ép lại về "light".
    cur_mood = str(intent.get("mood") or "").strip().lower()
    # Round 19 — Query-Attribution Gate. Profile mood/themes KHÔNG còn được phép
    # write vào intent.mood / intent.themes (top-level fields mà classifier đọc).
    # Chỉ profile mood được giữ ở top-level KHI:
    #   - query_mood_explicit RÕ ràng (light/dark) → bảo vệ ý định query
    # Còn lại đẩy sang _profile_soft để retrieval/MMR/ranking dùng riêng.
    if query_mood_explicit == "light":
        if not cur_mood or cur_mood in _DARK_MOOD_VOCAB:
            intent["mood"] = "light"
    elif query_mood_explicit == "dark":
        if not cur_mood or cur_mood in _LIGHT_MOOD_VOCAB:
            intent["mood"] = "dark"
    # KHÔNG còn else-branch backfill mood từ profile vào intent.mood — profile
    # mood pref đẩy hết xuống _profile_soft (consumers như alpha_query blend).
    # Stash genre + auteur cues vào field riêng để query enrichment có thể trộn nhẹ,
    # nhưng KHÔNG để hard filter chạm tới.
    soft = intent.setdefault("_profile_soft", {})
    if profile.get("liked_genres"):
        soft["liked_genres"] = [str(g).strip() for g in profile["liked_genres"] if str(g).strip()]
    if profile.get("narrative_style"):
        soft["narrative_style"] = profile["narrative_style"]
    if profile.get("auteur_taste"):
        soft["auteur_taste"] = profile["auteur_taste"]
    # Round 19 — quarantine profile.themes_pref + mood_pref vào _profile_soft
    # thay vì write thẳng vào intent.themes / intent.mood. Closes CLAUDE.md §11
    # "merge_profile_into_intent inject profile.themes_pref… open Round 9".
    if profile.get("themes_pref"):
        soft["themes_pref"] = [
            str(t).strip().lower() for t in profile["themes_pref"] if str(t).strip()
        ]
    if profile.get("mood_pref"):
        mp = profile["mood_pref"]
        soft["mood_pref"] = (
            [str(m).strip().lower() for m in mp if str(m).strip()]
            if isinstance(mp, list)
            else [str(mp).strip().lower()]
        )


# ---------------------------------------------------------------------------
# Round 28-A — Hard Evidence Gate. Bổ sung tầng filter trước rerank cho phép
# loại bỏ candidates có genre tag khớp intent.include_genres NHƯNG content
# thực (overview + aug_themes) không hỗ trợ. Mục đích: chặn false positive
# kiểu Golden Lotus (CSV tag "Action" nhưng overview = erotic drama merchant).
#
# Per-genre evidence score chấm từ 4 nguồn (max wins):
#   (a) aug_themes mention genre → 1.0 (LLM-derived signal, mạnh nhất)
#   (b) overview match _GENRE_EVIDENCE_RX → 0.8
#   (c) genres list, position 0..1 → 0.6
#   (d) genres list, position 2+ → 0.3
#   else 0.0
# evidence_score = mean(per_genre_score for g in intent.include_genres).
# Drop nếu < threshold UNLESS candidate.protected = True (from canon/ref).
# Soft relax: nếu kept < top_k*4 → relax threshold xuống 0.25.
# ---------------------------------------------------------------------------
_GENRE_EVIDENCE_RX: Dict[str, "re.Pattern[str]"] = {
    "action": re.compile(
        r"\b(?:battle|fight|combat|attack|assault|raid|chase|sword|gun|"
        r"explosion|war(?:rior|fare)?|kill(?:s|ed|er|ing)?|punch|kick|"
        r"shoot(?:s|ing|out)?|escape|hunt|enemy|enemies|martial[-\s]art|"
        r"kungfu|kung[-\s]fu|wuxia|samurai|ninja|raider|soldier|army|"
        r"mission|operation|guard|bomb|terrorist|gangster|hitman|assassin|"
        r"agent|spy|criminal|police|cop|detective|fugitive|chasing|"
        r"fleeing|hostage|rescue|defend|defeat|conquer|invasion|siege|"
        r"infiltrate|action)\b",
        re.I,
    ),
    "romance": re.compile(
        r"\b(?:love(?:r|rs|s)?|romance|romantic|kiss(?:es|ed|ing)?|"
        r"wedding|marriage|marry|husband|wife|spouse|lover|affair|"
        r"heartbreak|girlfriend|boyfriend|chemistry|crush|date|dating|"
        r"attraction|seduce|courtship|woo(?:s|ed|ing)?|relationship|"
        r"infatuated|enamored|sweetheart|fiance|fiancee|engaged|"
        r"engagement|partner|beloved|honeymoon|propose|proposal)\b",
        re.I,
    ),
    "crime": re.compile(
        r"\b(?:crime|criminal|mob(?:ster)?|mafia|gang(?:ster)?|"
        r"underworld|smuggl(?:e|er|ing)|drug(?:s|\sdeal)?|cartel|"
        r"heist|rob(?:bery|ber|s|bing|bed)?|burglar(?:y|s)?|theft|"
        r"steal(?:ing)?|murder|homicide|assassin|hitman|conspirac(?:y|ies)|"
        r"corruption|extortion|kidnap(?:ping)?|investigation|detective|"
        r"prison|prisoner|jail|inmate|fugitive|fraud|racket|"
        r"infiltrate|undercover|witness)\b",
        re.I,
    ),
    "thriller": re.compile(
        r"\b(?:thriller|suspense|conspirac(?:y|ies)|investigation|"
        r"detective|chase|hunt|pursuit|paranoi(?:a|d)|mystery|"
        r"uncov(?:er|ers|ering)|reveal(?:s|ed|ing)?|cover[-\s]?up|"
        r"secret(?:s)?|hidden|deceiv(?:e|ed|ing)|deception|betray(?:al)?|"
        r"high[-\s]?stakes|race[-\s]against|countdown|deadline|"
        r"surveillance|stalk(?:er|ing)?|witness|escape|fugitive|"
        r"survive|survival|trap(?:ped)?)\b",
        re.I,
    ),
    "horror": re.compile(
        r"\b(?:horror|terror|haunt(?:ed|ing)?|ghost|demon|monster|"
        r"creature|killer|slasher|psycho|supernatural|paranormal|"
        r"posses(?:s|sion|sed)|exorcis(?:t|m)|curse|cursed|witch|"
        r"vampire|zombie|werewolf|nightmare|scream(?:s|ing)?|"
        r"fear|terrify(?:ing)?|gore|blood(?:y)?|massacre|slaughter|"
        r"victims?|stalk(?:er|ing)?|disturbing)\b",
        re.I,
    ),
    "comedy": re.compile(
        r"\b(?:comedy|comedic|comic|funny|hilarious|laugh(?:s|ing)?|"
        r"joke(?:s|r)?|prank|silly|absurd|wacky|quirky|witty|wit|"
        r"satir(?:e|ical)|parody|spoof|farce|gag(?:s)?|amusing|"
        r"humor(?:ous)?|slapstick|gag|chuckle|grin|smile|outrageous|"
        r"ridiculous)\b",
        re.I,
    ),
    "drama": re.compile(
        r"\b(?:drama|dramatic|emotional|struggle|family|relationship|"
        r"life|grief|loss|loneliness|hope|despair|conflict|journey|"
        r"coming[-\s]of[-\s]age|self[-\s]discovery|identity|memory|"
        r"forgiveness|redemption|sacrifice|tragedy|triumph|trauma|"
        r"heart(?:break|broken|warming)?|tear(?:s|ful|jerker)?|"
        r"poignant|moving|powerful|character[-\s]driven)\b",
        re.I,
    ),
    "science fiction": re.compile(
        r"\b(?:sci[-\s]?fi|science[-\s]fiction|space|spaceship|"
        r"spacecraft|alien|extraterrestrial|robot|android|cyborg|"
        r"AI|artificial[-\s]intelligence|cybernetic|future|futuristic|"
        r"dystopi(?:a|an)|utopi(?:a|an)|post[-\s]apocaly(?:pse|ptic)|"
        r"time[-\s]travel|parallel|dimension|multiverse|virtual|"
        r"simulation|cyberpunk|technology|genetic|clone|mutation|"
        r"interstellar|galaxy|planet|colony)\b",
        re.I,
    ),
    "sci-fi": re.compile(
        r"\b(?:sci[-\s]?fi|science[-\s]fiction|space|spaceship|alien|"
        r"robot|android|cyborg|AI|future|futuristic|dystopi(?:a|an)|"
        r"time[-\s]travel|parallel|dimension|multiverse|virtual|"
        r"cyberpunk|interstellar|galaxy|planet)\b",
        re.I,
    ),
    "fantasy": re.compile(
        r"\b(?:fantasy|magic(?:al)?|wizard|witch|sorcer(?:y|er)|"
        r"dragon|elf|elves|dwarf|dwarves|troll|orc|fairy|fairies|"
        r"mythical|legend(?:ary)?|enchant(?:ed|ment)|quest|kingdom|"
        r"realm|spell|potion|prophecy|chosen[-\s]one|epic|heroic)\b",
        re.I,
    ),
    "adventure": re.compile(
        r"\b(?:adventure|expedition|journey|quest|explore(?:r|ation)?|"
        r"voyage|discover(?:y|ies)?|treasure|map|ancient|tomb|"
        r"jungle|wilderness|island|sea(?:s)?|ocean|mountain|"
        r"survival|escape|rescue)\b",
        re.I,
    ),
    "war": re.compile(
        r"\b(?:war|battle|battlefield|soldier|army|military|combat|"
        r"front[-\s]line|trench|invasion|occupation|resistance|"
        r"WWI|WWII|world\s*war|vietnam|korea|civil[-\s]war|"
        r"siege|bombing|conquest|liberation|surrender|veteran)\b",
        re.I,
    ),
    "mystery": re.compile(
        r"\b(?:mystery|mysterious|detective|investigation|investigate|"
        r"clue(?:s)?|puzzle|enigma|whodunit|crime[-\s]scene|"
        r"witness|suspect|alibi|sleuth|case|riddle|secret|hidden|"
        r"uncover|reveal|conspirac(?:y|ies))\b",
        re.I,
    ),
    "animation": re.compile(
        r"\b(?:animat(?:ed|ion)|cartoon|anime|pixar|disney|ghibli|"
        r"dreamworks|stop[-\s]motion|hand[-\s]drawn|cgi|3d|"
        r"voice(?:d|s|over)?\s*(?:by|cast)?)\b",
        re.I,
    ),
}


# Anti-pattern: erotic/sexual content KHÔNG fit conventional romance/action
# query. Khi user asks "Romance" họ mong love story, không phải erotica
# (Golden Lotus = "erotic novel adaptation"). Demote romance evidence cho
# candidates có erotic/sexual aug signal.
_EROTIC_ANTI_PATTERN_RX = re.compile(
    r"\b(?:erotic|erotica|sexual(?:ly)?|sensual|pornograph(?:y|ic)|"
    r"explicit|salacious|carnal|seduction)\b",
    re.I,
)


# Round 30-A — map genre intent token → precomputed strength column.
# Generic 8 aspects covered; queries cho genre ngoài list này fallback regex.
_GENRE_STRENGTH_COL: Dict[str, str] = {
    "romance": "romance_strength",
    "action": "action_strength",
    "crime": "crime_strength",
    "thriller": "thriller_strength",
    "horror": "horror_strength",
    "comedy": "comedy_strength",
    "drama": "drama_strength",
    "scifi": "scifi_strength",
    "sci-fi": "scifi_strength",
    "science fiction": "scifi_strength",
}


def _candidate_evidence_score(
    candidate: Dict[str, Any],
    include_genres: List[str],
) -> Tuple[float, Dict[str, float]]:
    """Trả (overall_score ∈ [0,1], per-genre breakdown).

    Round 30-A fast-path: nếu candidate có column `{genre}_strength` (precomputed
    LLM judgment) và env V2_USE_PRECOMPUTED_STRENGTH=1 → return strength trực
    tiếp, skip regex + caps. LLM continuous score chính xác hơn keyword count.

    Fallback (rows chưa precompute, hoặc flag OFF):
    Per-genre: max(s_aug=1.0 if genre in aug_themes/mood,
                   s_overview=0.8 if regex match overview,
                   s_csv=0.6/0.3 by CSV position).

    Anti-pattern adjustments (chỉ áp dụng cho regex path — LLM strength đã
    nội tại hiểu erotic ≠ romance vv):
    - erotic/sexual aug signal + romance query → romance score capped 0.4
      (erotic ≠ conventional romance).
    - genre evidence from CSV tag ONLY (no aug/overview corroboration) → cap 0.4
      (genre tag noise common in TMDB metadata).
    """
    if not include_genres:
        return 1.0, {}

    # ---- Round 30-A: fast-path qua precomputed strength columns.
    _strength_on = (os.getenv("V2_USE_PRECOMPUTED_STRENGTH") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if _strength_on:
        breakdown_s: Dict[str, float] = {}
        all_have_strength = True
        for g in include_genres:
            gl = str(g).lower().strip()
            if not gl:
                continue
            col = _GENRE_STRENGTH_COL.get(gl)
            if not col:
                all_have_strength = False
                break
            v = candidate.get(col)
            if v is None:
                all_have_strength = False
                break
            try:
                fv = float(v)
            except (TypeError, ValueError):
                all_have_strength = False
                break
            # pandas NaN check: NaN != NaN
            if fv != fv:
                all_have_strength = False
                break
            breakdown_s[gl] = round(max(0.0, min(1.0, fv)), 3)
        if all_have_strength and breakdown_s:
            overall = sum(breakdown_s.values()) / len(breakdown_s)
            return round(overall, 4), breakdown_s
        # else fall through to regex path (some rows not precomputed yet)
    overview = str(
        candidate.get("synopsis") or candidate.get("overview") or ""
    )
    aug_themes = str(candidate.get("aug_themes") or "").lower()
    aug_mood = str(candidate.get("aug_mood") or "").lower()
    aug_blob = (aug_themes + " " + aug_mood).strip()
    has_erotic = bool(
        _EROTIC_ANTI_PATTERN_RX.search(aug_blob)
        or _EROTIC_ANTI_PATTERN_RX.search(overview)
    )
    genres_raw = str(candidate.get("genres") or "")
    genres_ordered = [
        g.strip().lower() for g in re.split(r"[,;/]+|\s{2,}", genres_raw)
        if g.strip()
    ]
    if not genres_ordered and genres_raw:
        genres_ordered = [g.strip().lower() for g in genres_raw.split() if g.strip()]
    genre_pos: Dict[str, int] = {}
    for i, g in enumerate(genres_ordered):
        if g not in genre_pos:
            genre_pos[g] = i
    genres_concat = " ".join(genres_ordered)

    breakdown: Dict[str, float] = {}
    scores: List[float] = []
    for g in include_genres:
        gl = str(g).lower().strip()
        if not gl:
            continue
        s_aug = 0.0
        s_overview = 0.0
        s_csv = 0.0
        if aug_blob and gl in aug_blob:
            s_aug = 1.0
        rx = _GENRE_EVIDENCE_RX.get(gl)
        if rx and overview and rx.search(overview):
            s_overview = 0.8
        if gl in genre_pos:
            pos = genre_pos[gl]
            s_csv = 0.6 if pos < 2 else 0.3
        elif genres_concat and gl in genres_concat:
            idx = genres_concat.find(gl)
            prefix_words = genres_concat[:idx].count(" ")
            s_csv = 0.6 if prefix_words < 2 else 0.3
        per = max(s_aug, s_overview, s_csv)
        # Apply caps to per (final score) ─────────────────────────────────
        # (1) CSV-tag-only evidence (no aug/overview corroboration) → cap 0.4.
        # TMDB genre tags noisy — Golden Lotus "Action" tag with no action
        # verb in overview = false positive. Real action films have aug_themes
        # or overview match.
        if s_aug == 0 and s_overview == 0 and s_csv > 0:
            per = min(per, 0.4)
        # (2) Erotic anti-pattern: erotic/sexual aug + romance query → cap 0.4.
        if has_erotic and gl == "romance":
            per = min(per, 0.4)
        # (3) Mood-genre consistency: action claim needs intense/dark/exciting
        # mood. Aug "warm/slow/emotional" + action aug_theme = LLM augment
        # hallucination. Golden Lotus aug_themes "love action drama" +
        # aug_mood "warm emotional" → action signal bogus → cap per at 0.4
        # regardless of which source (s_aug, s_csv) it came from.
        if gl == "action":
            action_moods = {
                "tense", "intense", "exciting", "thrilling", "dark",
                "violent", "kinetic", "fast", "explosive", "raw",
                "gritty", "harsh", "brutal", "intense exciting",
            }
            mood_tokens = set(re.split(r"[\s,;/]+", aug_mood))
            if aug_mood and not (mood_tokens & action_moods):
                per = min(per, 0.4)
        # (4) Erotic + action: erotic films với action tag = guaranteed
        # mislabeling (Golden Lotus "love action drama" cho erotic novel).
        if has_erotic and gl == "action":
            per = min(per, 0.3)
        breakdown[gl] = round(per, 3)
        scores.append(per)
    if not scores:
        return 1.0, breakdown
    return round(sum(scores) / len(scores), 4), breakdown


def apply_hard_evidence_gate(
    candidates: List[Dict[str, Any]],
    intent: Dict[str, Any],
    *,
    min_evidence_score: float = 0.40,
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Lọc candidates không có evidence cho intent.include_genres.

    Returns (kept, info_dict). Generic — chạy cho mọi query có include_genres.
    Bypass nếu intent.include_genres rỗng (no constraint).

    Round 29-B — MIN aggregation cho HYBRID multi-aspect queries:
      Khi `len(include_genres) >= 2` (intent compositional, e.g., Action AND
      Romance), dùng `min(per_aspect_evidence)` thay vì `mean`. Threshold giảm
      xuống `V2_EVIDENCE_MIN_PER_ASPECT` (default 0.25). Lý do: query Action
      AND Romance phải có evidence cho CẢ HAI; phim 100% action 0% romance
      (Wolf Warrior 2: action=0.9, romance=0.0) bị mean cover up (mean=0.45)
      nhưng min=0 expose đúng. Source: xQuAD/PM-2 aspect coverage (Santos
      2010, Dang & Croft 2012), Multi-Intent Attribute-Aware Matching
      (WSDM 2024).

    Soft relax: nếu kept < max(top_k * 4, 12), giảm threshold xuống 0.25
    (legacy mean) hoặc 0.15 (R29-B min) để đảm bảo enough candidates.

    Protected candidates: nếu candidate.get("protected") hoặc
    candidate.get("from_ref") = True → giữ luôn (đã pre-vetted bởi
    canon/ref expansion).
    """
    info: Dict[str, Any] = {
        "in": len(candidates), "drop": 0, "relaxed": 0,
        "kept": 0, "threshold_used": float(min_evidence_score),
        "aggregation": "mean",
    }
    # include_genres lives inside `hard_filters` (canonical pipeline schema).
    # Top-level `include_genres` fallback giữ tương thích test offline.
    _hf = intent.get("hard_filters") or {}
    include_genres = list(
        intent.get("include_genres")
        or _hf.get("include_genres")
        or []
    )
    # Fallback inference từ themes (vd "hành động"→Action, "lãng mạn"→Romance)
    # khi LLM intent không populate include_genres explicit.
    if not include_genres:
        _theme_to_genre = {
            "hành động": "Action", "hanh dong": "Action", "action": "Action",
            "võ thuật": "Action", "vo thuat": "Action", "martial arts": "Action",
            "lãng mạn": "Romance", "lang man": "Romance", "romance": "Romance",
            "tình yêu": "Romance", "tinh yeu": "Romance", "love story": "Romance",
            "tội phạm": "Crime", "toi pham": "Crime", "crime": "Crime",
            "kinh dị": "Horror", "kinh di": "Horror", "horror": "Horror",
            "hài": "Comedy", "hai huoc": "Comedy", "comedy": "Comedy",
            "khoa học viễn tưởng": "Science Fiction", "sci-fi": "Science Fiction",
            "khoa hoc vien tuong": "Science Fiction",
            "kỳ ảo": "Fantasy", "ky ao": "Fantasy", "fantasy": "Fantasy",
            "phiêu lưu": "Adventure", "phieu luu": "Adventure", "adventure": "Adventure",
            "chiến tranh": "War", "chien tranh": "War", "war": "War",
            "thriller": "Thriller", "căng thẳng": "Thriller",
            "bí ẩn": "Mystery", "bi an": "Mystery", "mystery": "Mystery",
            "hoạt hình": "Animation", "hoat hinh": "Animation", "animation": "Animation",
            "tâm lý": "Drama", "tam ly": "Drama", "drama": "Drama",
        }
        _seen: set = set()
        for _t in (intent.get("themes") or []):
            _tl = str(_t).strip().lower()
            for _kw, _g in _theme_to_genre.items():
                if _kw in _tl and _g not in _seen:
                    include_genres.append(_g)
                    _seen.add(_g)
        if not include_genres:
            _sp = str(intent.get("search_phrase") or "").lower()
            for _kw, _g in _theme_to_genre.items():
                if _kw in _sp and _g not in _seen:
                    include_genres.append(_g)
                    _seen.add(_g)
    if not candidates or not include_genres:
        info["kept"] = len(candidates)
        return candidates, info

    # R29-B — Determine aggregation mode. For hybrid multi-aspect intent
    # (≥2 include_genres), use per-aspect MIN — each required aspect must
    # individually pass `min_per_aspect`. For single-aspect, keep legacy
    # MEAN behavior (no change).
    use_min_agg = len(include_genres) >= 2 and (
        os.getenv("V2_EVIDENCE_MIN_FOR_HYBRID", "1") == "1"
    )
    try:
        min_per_aspect = float(os.getenv("V2_EVIDENCE_MIN_PER_ASPECT", "0.25"))
    except ValueError:
        min_per_aspect = 0.25
    if use_min_agg:
        info["aggregation"] = "min"
        info["threshold_used"] = min_per_aspect

    # Pass 1: score all candidates, drop those below threshold.
    # Protected = `c.get("protected")` ONLY (canon-injected, class-verified).
    # `from_ref` (R26-A FAISS neighbor of reference film) KHÔNG bảo vệ —
    # FAISS neighbors có thể noisy (Golden Lotus là FAISS neighbor của một
    # ref film nhưng evidence không match query).
    # Round 31-C — switch aggregation mode for hybrid:
    #   MIN was too strict: House of Flying Daggers (rom=0.25 act=0.85) MIN=0.25
    #   dropped at threshold 0.40 even though it's a canonical Chinese action+
    #   romance film. Geometric mean √(rom·act) = 0.46 → passes.
    #   Wolf Warrior 2 (rom=0.12 act=0.75): √=0.30 → still drops.
    #   Golden Lotus (rom=0.43 act=0.37): √=0.40 → drops at 0.45 threshold.
    # Default: V2_EVIDENCE_AGG=geomean (was min). Rollback with V2_EVIDENCE_AGG=min.
    agg_mode_env = (os.getenv("V2_EVIDENCE_AGG") or "geomean").strip().lower()
    if not use_min_agg:
        agg_mode_env = "mean"  # single-aspect legacy
    if agg_mode_env == "geomean":
        info["aggregation"] = "geomean"
    elif agg_mode_env == "min":
        info["aggregation"] = "min"

    kept: List[Dict[str, Any]] = []
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for c in candidates:
        es, bd = _candidate_evidence_score(c, include_genres)
        c["_evidence_score"] = es
        c["_evidence_breakdown"] = bd
        # Round 31-C — pick aggregator per env mode.
        if use_min_agg and bd:
            if agg_mode_env == "geomean":
                vals = list(bd.values())
                # Guard against zeros eating the product: floor at 1e-3 (so
                # one perfectly-zero aspect still yields very low score but not 0).
                prod = 1.0
                for v in vals:
                    prod *= max(1e-3, float(v))
                agg_val = prod ** (1.0 / len(vals))
            else:  # min
                agg_val = min(bd.values())
            c["_evidence_min"] = round(min(bd.values()), 4)
            c["_evidence_agg"] = round(agg_val, 4)
            threshold = min_per_aspect
        else:
            agg_val = es
            threshold = min_evidence_score
        scored.append((agg_val, c))
        protected = bool(c.get("protected"))
        if agg_val >= threshold or protected:
            kept.append(c)
    info["kept"] = len(kept)
    info["drop"] = info["in"] - info["kept"]

    # Soft relax if too few. Geomean relaxes to 0.30 (vs min 0.15) — same
    # philosophy that the per-aspect bar is already principled.
    min_pool = max(top_k * 4, 12)
    if len(kept) < min_pool and len(candidates) >= min_pool:
        if use_min_agg and agg_mode_env == "geomean":
            relaxed_threshold = 0.30
        elif use_min_agg:
            relaxed_threshold = 0.15
        else:
            relaxed_threshold = 0.25
        kept = []
        for agg_val, c in scored:
            protected = bool(c.get("protected"))
            if agg_val >= relaxed_threshold or protected:
                kept.append(c)
        info["relaxed"] = 1
        info["threshold_used"] = relaxed_threshold
        info["kept"] = len(kept)
        info["drop"] = info["in"] - info["kept"]

    return kept, info


# ---------------------------------------------------------------------------
# Hard filter — áp lên enriched FAISS result.
# ---------------------------------------------------------------------------
def apply_hard_filters(
    candidates: List[Dict[str, Any]],
    *,
    iso_langs: List[str],
    exclude_genres_lower: List[str],
    include_genres_lower: List[str],
    min_year: Optional[int],
    max_year: Optional[int],
    exclude_kinds: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    out: List[Dict[str, Any]] = []
    iso_set = set(iso_langs)
    excl = set(g for g in exclude_genres_lower if g)
    incl = set(g for g in include_genres_lower if g)
    excl_kinds = set(str(k).strip().lower() for k in (exclude_kinds or []) if k)

    for c in candidates:
        lang = str(c.get("language") or "").strip().lower()
        # Round X — strict hard cut: drop cả khi lang rỗng vì candidate ambiguous
        # không khớp được iso_langs explicit user yêu cầu. Trước đây `lang and...`
        # bypass empty-lang rows → Bridget Jones (lang="") lọt qua khi user query
        # "Korean Romantic". User chọn behavior strict.
        if iso_set and lang not in iso_set:
            continue
        if excl_kinds:
            kind = str(c.get("media_kind") or "").strip().lower()
            if kind and kind in excl_kinds:
                continue
        genres_str = str(c.get("genres") or "").lower()
        if excl and any(g in genres_str for g in excl):
            continue
        if incl and not any(g in genres_str for g in incl):
            continue
        y = c.get("year")
        if min_year is not None and y and y < min_year:
            continue
        if max_year is not None and y and y > max_year:
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Latent axes affinity (Fix F) — đo cosine giữa profile axes & item axes.
# Profile axes lấy từ llm_profile (intellectual_density, realism_pref,
# moral_complexity). Item axes lấy từ aug_axes (JSON string parsed).
# ---------------------------------------------------------------------------
_AXIS_PROFILE_TO_ITEM = {
    "intellectual_density": "intellectual_density",
    "realism_pref": "realism",
    "moral_complexity": "moral_complexity",
    "competence_axis": "competence",
    "investigation_axis": "investigation",
}


def _profile_axes_vec(profile: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if not profile:
        return None
    vals: List[float] = []
    for src in _AXIS_PROFILE_TO_ITEM.keys():
        v = profile.get(src)
        if isinstance(v, (int, float)):
            vals.append(float(v))
        else:
            return None  # cần đủ trục mới score được
    return np.asarray(vals, dtype=np.float64)


def _item_axes_vec(aug_axes_str: Any) -> Optional[np.ndarray]:
    if aug_axes_str is None:
        return None
    s = str(aug_axes_str).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        d = json.loads(s)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    vals: List[float] = []
    n_known = 0
    for src, tgt in _AXIS_PROFILE_TO_ITEM.items():
        v = d.get(tgt)
        try:
            vals.append(float(v))
            n_known += 1
        except (TypeError, ValueError):
            vals.append(0.5)  # axis missing → neutral default (backward compat)
    if n_known == 0:
        return None
    return np.asarray(vals, dtype=np.float64)


# Lexicon-based synthesis when aug_axes missing. Output 3 axes ∈ [0,1] mapped to
# (intellectual_density, realism, moral_complexity) — same order as
# _AXIS_PROFILE_TO_ITEM.
_GENRE_INTEL_POS = {"drama", "mystery", "documentary", "history", "science fiction", "sci-fi"}
_GENRE_INTEL_NEG = {"family", "animation"}
_GENRE_REAL_POS = {"drama", "documentary", "history", "war", "crime", "biography"}
_GENRE_REAL_NEG = {"fantasy", "animation", "science fiction", "sci-fi"}
_GENRE_MORAL_POS = {"crime", "drama", "thriller", "war", "mystery"}
_GENRE_MORAL_NEG = {"family"}

_THEME_INTEL = {"memory", "identity", "philosophy", "philosophical", "consciousness",
                "time", "ai", "simulation", "alien-contact", "science", "investigation",
                "puzzle", "mind", "psychological", "systemic", "ethics", "existential"}
_THEME_REAL = {"historical", "real-events", "true-story", "documentary", "social-issues",
               "systemic-collapse", "class", "poverty", "grief", "war", "biographical"}
_THEME_MORAL = {"moral-ambiguity", "betrayal", "revenge", "redemption", "corruption",
                "guilt", "sacrifice", "survival-ethics", "moral", "vengeance"}

_MOOD_INTEL = {"cerebral", "thought-provoking", "meditative", "contemplative", "slow-burn"}
_MOOD_REAL = {"grounded", "realistic", "gritty", "sober"}
_MOOD_MORAL = {"dark", "morally-grey", "ambiguous", "troubled", "bleak"}

# Competence — high-agency strategists, heist, tactical, hackers, chess
_GENRE_COMP_POS = {"crime", "thriller", "action", "mystery", "war"}
_GENRE_COMP_NEG = {"romance", "comedy", "family"}
_THEME_COMP = {"heist", "spy", "hacker", "tactical", "strategy", "strategic-conflict",
               "investigation", "competence", "expert", "chess", "con", "scheme",
               "espionage", "infiltration", "operation", "mission", "planning",
               "negotiation", "high-stakes"}
_MOOD_COMP = {"tense", "calculated", "methodical", "high-stakes"}

# Investigation — procedural, detective, journalism, cold-case, conspiracy
_GENRE_INV_POS = {"mystery", "crime", "thriller"}
_GENRE_INV_NEG = {"comedy", "romance", "family", "animation"}
_THEME_INV = {"investigation", "detective", "journalism", "cold-case", "conspiracy",
              "procedural", "interrogation", "forensic", "whodunit", "newsroom",
              "expose", "wiretap", "stakeout", "case", "evidence", "manhunt",
              "institutional-corruption", "police"}
_MOOD_INV = {"procedural", "methodical", "investigative", "noir"}


def _tokens(raw: Any) -> List[str]:
    if raw is None:
        return []
    s = str(raw).strip().lower()
    if not s or s == "nan":
        return []
    return [t.strip(" .,;:|/") for t in re.split(r"[,;|/]+", s) if t.strip()]


def _synth_axes_from_meta(genres: Any, aug_themes: Any, aug_mood: Any) -> Optional[np.ndarray]:
    """Derive 3 trục từ genres/aug_themes/aug_mood khi item không có aug_axes."""
    g = set(_tokens(genres))
    th = set(_tokens(aug_themes))
    md = set(_tokens(aug_mood))
    if not g and not th and not md:
        return None
    def _score(g_pos, g_neg, t_set, m_set, base=0.45) -> float:
        s = base
        s += 0.20 * len(g & g_pos) - 0.25 * len(g & g_neg)
        s += 0.12 * len(th & t_set)
        s += 0.08 * len(md & m_set)
        return max(0.0, min(1.0, s))
    intel = _score(_GENRE_INTEL_POS, _GENRE_INTEL_NEG, _THEME_INTEL, _MOOD_INTEL, base=0.40)
    real = _score(_GENRE_REAL_POS, _GENRE_REAL_NEG, _THEME_REAL, _MOOD_REAL, base=0.50)
    moral = _score(_GENRE_MORAL_POS, _GENRE_MORAL_NEG, _THEME_MORAL, _MOOD_MORAL, base=0.40)
    comp = _score(_GENRE_COMP_POS, _GENRE_COMP_NEG, _THEME_COMP, _MOOD_COMP, base=0.35)
    inv = _score(_GENRE_INV_POS, _GENRE_INV_NEG, _THEME_INV, _MOOD_INV, base=0.30)
    return np.asarray([intel, real, moral, comp, inv], dtype=np.float64)


# ---------------------------------------------------------------------------
# Round 27-A — Cross-Domain Stylistic Axes Transfer.
# Khi iso_lang filter narrow pool sang country user chưa từng watch (Chinese
# pool cho Hollywood-centric user), profile-vec blend mất tác dụng vì subset
# có ít overlap với user gu. Fix: explicit boost theo axes cosine similarity
# (intellectual_density/moral_complexity/realism/competence/investigation)
# để dark/cerebral Chinese films (Shadow, Cliff Walkers, The Message) thắng
# whimsy/fantasy films (Knight of Shadows, Green Snake).
# ---------------------------------------------------------------------------
def _user_has_history_in_iso(
    user_id: Optional[str], iso_langs: Optional[List[str]],
    behavior_store: Any = None, movies_df: Any = None,
) -> bool:
    """Trả True nếu user có ≥1 watched film thuộc iso language nào trong list."""
    if not user_id or not iso_langs or movies_df is None:
        return False
    iso_set = {str(x).lower() for x in iso_langs}
    try:
        from backend.user_behavior_store import store as _bs
        store_obj = behavior_store or _bs
        prof = store_obj.get_profile(user_id)
        behaviors = prof.get("behaviors") or []
        watched_titles = {
            str(b.get("movie") or "").strip().lower()
            for b in behaviors if b.get("movie")
        }
    except Exception:
        return False
    if not watched_titles:
        return False
    # Lookup watched titles' languages từ movies_df
    if "title" not in movies_df.columns or "original_language" not in movies_df.columns:
        return False
    title_to_lang = dict(zip(
        movies_df["title"].astype(str).str.strip().str.lower(),
        movies_df["original_language"].astype(str).str.strip().str.lower(),
    ))
    for wt in watched_titles:
        lang = title_to_lang.get(wt, "")
        if lang in iso_set:
            return True
    return False


def apply_cross_domain_axes_transfer(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    user_id: Optional[str],
    iso_langs: Optional[List[str]],
    boost_max: float = 0.08,
    cos_threshold: float = 0.7,
) -> int:
    """Boost candidates trong language-filtered pool nếu axes match user profile.

    Áp dụng khi: iso_langs set + user CHƯA TỪNG watch phim thuộc iso đó.
    Mục đích: cross-language stylistic transfer — Hollywood gu → cerebral
    Chinese films thay vì fantasy/erotic period.

    Returns số candidates được boost.
    """
    if not candidates or not iso_langs or not profile:
        return 0
    p_vec = _profile_axes_vec(profile)
    if p_vec is None:
        return 0  # profile thiếu axes → skip
    if _user_has_history_in_iso(user_id, iso_langs, movies_df=movies_df):
        return 0  # user đã có signal trong iso này → để normal blend handle

    # Build aug_axes lookup once
    aug_axes_by_title: Dict[str, str] = {}
    genres_by_title: Dict[str, str] = {}
    themes_by_title: Dict[str, str] = {}
    mood_by_title: Dict[str, str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        titles_col = movies_df["title"].astype(str)
        if "aug_axes" in movies_df.columns:
            aug_axes_by_title = dict(zip(titles_col, movies_df["aug_axes"].astype(str)))
        if "genres" in movies_df.columns:
            genres_by_title = dict(zip(titles_col, movies_df["genres"].astype(str)))
        if "aug_themes" in movies_df.columns:
            themes_by_title = dict(zip(titles_col, movies_df["aug_themes"].astype(str)))
        if "aug_mood" in movies_df.columns:
            mood_by_title = dict(zip(titles_col, movies_df["aug_mood"].astype(str)))

    # Mean-center axes vector (subtract 0.5 neutral baseline) → cosine giờ
    # phân biệt hướng "cao-cao" vs "thấp-thấp" thay vì chỉ direction. Profile
    # (all axes ≥0.7) vs Golden Lotus (all ≤0.4) → cosine NEGATIVE thay vì +.
    p_centered = p_vec - 0.5
    p_norm = float(np.linalg.norm(p_centered))
    if p_norm <= 1e-9:
        return 0
    n_boosted = 0
    n_penalized = 0
    for c in candidates:
        title = str(c.get("movie") or "")
        if not title:
            continue
        aug_axes_str = aug_axes_by_title.get(title) or c.get("aug_axes")
        item_vec = _item_axes_vec(aug_axes_str)
        if item_vec is None:
            # Fall back to synth axes
            item_vec = _synth_axes_from_meta(
                genres_by_title.get(title, "") or c.get("genres", ""),
                themes_by_title.get(title, "") or c.get("aug_themes", ""),
                mood_by_title.get(title, "") or c.get("aug_mood", ""),
            )
        if item_vec is None or item_vec.shape != p_vec.shape:
            continue
        i_centered = item_vec - 0.5
        i_norm = float(np.linalg.norm(i_centered))
        if i_norm <= 1e-9:
            continue
        cos = float(np.dot(p_centered, i_centered) / (p_norm * i_norm))
        if cos >= cos_threshold:
            bonus = boost_max * cos
            try:
                base = float(c.get("ranking_score") or 0.5)
                c["ranking_score"] = round(base + bonus, 4)
            except (TypeError, ValueError):
                continue
            c["_cross_domain_axes_cos"] = round(cos, 4)
            c["_cross_domain_axes_boost"] = round(bonus, 4)
            n_boosted += 1
        elif cos <= -cos_threshold:
            # Strong opposite axes (popcorn/whimsy for cerebral user) → soft penalty.
            # Boost_max/2 ensures penalty smaller than boost (asymmetric — boost
            # primary signal, penalty secondary).
            penalty = -boost_max * 0.5 * abs(cos)
            try:
                base = float(c.get("ranking_score") or 0.5)
                c["ranking_score"] = round(max(0.0, base + penalty), 4)
            except (TypeError, ValueError):
                continue
            c["_cross_domain_axes_cos"] = round(cos, 4)
            c["_cross_domain_axes_penalty"] = round(penalty, 4)
            n_penalized += 1
    return n_boosted + n_penalized


# ---------------------------------------------------------------------------
# Round 27-B — Auteur-Direct Boost.
# profile.auteur_taste (vd Zhang Yimou, Wong Kar-wai, Nolan) currently chỉ
# inject token vào query_text — FAISS signal yếu. Add direct rerank boost:
# nếu candidate.director match → +0.10 ranking_score. Áp dụng cho mọi user
# có auteur_taste, mọi query.
# ---------------------------------------------------------------------------
def apply_auteur_boost(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    boost: float = 0.10,
) -> int:
    """Direct boost candidates có director khớp profile.auteur_taste.

    Generic — chỉ cần profile có auteur_taste non-empty.
    """
    if not candidates or not profile:
        return 0
    auteurs = profile.get("auteur_taste") or []
    if not auteurs:
        return 0
    auteur_lower = [str(a).strip().lower() for a in auteurs if str(a).strip()]
    if not auteur_lower:
        return 0
    n_boost = 0
    for c in candidates:
        director = str(c.get("director") or "").strip().lower()
        if not director:
            continue
        matched = None
        for a in auteur_lower:
            if a in director or director in a:
                matched = a
                break
        if matched:
            try:
                base = float(c.get("ranking_score") or 0.5)
                c["ranking_score"] = round(base + boost, 4)
                c["_auteur_boost"] = matched
                n_boost += 1
            except (TypeError, ValueError):
                continue
    return n_boost


# ---------------------------------------------------------------------------
# Round 27-C — Whimsy/Fantasy Penalty cho Cerebral Profile.
# Cerebral user (popcorn<0.5 OR intellectual_density>0.7) không thích
# fantasy/whimsy/spectacle. Knight of Shadows (demon hunter) + Green Snake
# (mythical) lọt top vì query có "lãng mạn" + genre Action+Romance match.
# Soft penalty -0.08 cho fantasy + spectacle/family_friendly/whimsy combo.
# ---------------------------------------------------------------------------
_FANTASY_GENRE_TOKENS = {"fantasy", "animation", "family"}
# Dark/serious markers — nếu PRESENT, Fantasy/Animation film vẫn match cerebral
# gu (vd Pan's Labyrinth, Spirited Away, dark animated drama). NO penalty.
_DARK_RESCUE_TOKENS = {
    "dark", "grim", "bleak", "noir", "horror", "tragic", "tragedy",
    "violent", "brutal", "harrowing", "nihilistic", "u ám", "tăm tối",
    "psychological", "haunting", "macabre", "disturbing", "morally-grey",
    "war", "wartime", "bi kịch", "chiến tranh", "death", "loss", "grief",
    "atmospheric", "cerebral", "slow-burn", "contemplative", "philosophical",
}


def apply_fantasy_penalty_for_cerebral(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    penalty: float = 0.08,
) -> int:
    """Soft penalty cho fantasy/animation candidates khi user gu cerebral.

    Gate: profile.popcorn < 0.5 OR profile.intellectual_density > 0.7 OR
    profile.moral_complexity > 0.7.

    Penalty: -penalty nếu Fantasy/Animation/Family trong genres VÀ overview/
    aug không có dark/serious rescue markers. Áp dụng cho whimsy/spectacle
    fantasy (Knight of Shadows, Green Snake) nhưng EXEMPT dark fantasy như
    Pan's Labyrinth, Spirited Away, dark animated drama.
    """
    if not candidates or not profile:
        return 0
    popcorn = profile.get("popcorn")
    intel = profile.get("intellectual_density")
    moral = profile.get("moral_complexity")
    is_cerebral = False
    try:
        if isinstance(popcorn, (int, float)) and float(popcorn) < 0.5:
            is_cerebral = True
        if isinstance(intel, (int, float)) and float(intel) > 0.7:
            is_cerebral = True
        if isinstance(moral, (int, float)) and float(moral) > 0.7:
            is_cerebral = True
    except (TypeError, ValueError):
        pass
    if not is_cerebral:
        return 0

    # Build lookup once
    themes_map: Dict[str, str] = {}
    mood_map: Dict[str, str] = {}
    genres_map: Dict[str, str] = {}
    overview_map: Dict[str, str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        titles_col = movies_df["title"].astype(str)
        if "aug_themes" in movies_df.columns:
            themes_map = dict(zip(titles_col, movies_df["aug_themes"].astype(str)))
        if "aug_mood" in movies_df.columns:
            mood_map = dict(zip(titles_col, movies_df["aug_mood"].astype(str)))
        if "genres" in movies_df.columns:
            genres_map = dict(zip(titles_col, movies_df["genres"].astype(str)))
        if "overview" in movies_df.columns:
            overview_map = dict(zip(titles_col, movies_df["overview"].astype(str)))

    n_pen = 0
    for c in candidates:
        title = str(c.get("movie") or "")
        cand_genres = (genres_map.get(title) or c.get("genres") or "").lower()
        if not any(g in cand_genres for g in _FANTASY_GENRE_TOKENS):
            continue
        themes = (themes_map.get(title) or c.get("aug_themes") or "").lower()
        mood = (mood_map.get(title) or c.get("aug_mood") or "").lower()
        overview = (overview_map.get(title) or c.get("synopsis") or "").lower()
        rescue_blob = themes + " " + mood + " " + overview
        # Dark rescue: nếu có dark/serious marker → NO penalty (vd Pan's
        # Labyrinth = Fantasy + dark + WWII → fits cerebral gu).
        if any(tok in rescue_blob for tok in _DARK_RESCUE_TOKENS):
            continue
        try:
            base = float(c.get("ranking_score") or 0.5)
            c["ranking_score"] = round(max(0.0, base - penalty), 4)
            c["_fantasy_cerebral_penalty"] = True
            n_pen += 1
        except (TypeError, ValueError):
            continue
    return n_pen


# ---------------------------------------------------------------------------
# Round 28-D — Profile Anchor Boost.
# Khi user profile có archetype dark/crime/cerebral + query là HYBRID multi-
# aspect (không pure light), boost candidates có overview/aug_themes chứa
# crime/underworld/conspiracy/procedural anchor tokens. Áp dụng cho mọi user
# thuộc dark archetype, không hard-code user_id.
# ---------------------------------------------------------------------------
_PROFILE_ANCHOR_TOKENS_DARK: frozenset = frozenset({
    "crime", "criminal", "underworld", "mafia", "mobster", "gangster",
    "prison", "inmate", "corruption", "betrayal", "betray", "revenge",
    "vengeance", "investigation", "investigate", "procedural", "detective",
    "morally", "ambiguous", "gritty", "noir", "conspiracy", "conspirator",
    "assassination", "assassin", "hitman", "espionage", "spy", "infiltrate",
    "undercover", "fugitive", "manhunt", "heist", "smuggle", "syndicate",
})

_DARK_ARCHETYPE_CLASSES: frozenset = frozenset({
    "DARK_CEREBRAL", "NOIR_THRILLER", "KOREAN_THRILLER",
    "CEREBRAL_ACTION", "CRIME_THRILLER",
})

_LIGHT_INTENT_CLASSES_NO_BOOST: frozenset = frozenset({
    "LIGHT_ROMANCE", "COZY_FEELGOOD", "FUN_ANIMATION",
})


def _is_dark_profile(profile: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect dark/crime profile via archetype enum OR profile signals.

    Returns (is_dark, label). 3-tier eligibility:
    1. archetype_class trong DARK enum → True (label = arch)
    2. (intellectual_density > 0.6 OR moral_complexity > 0.6) AND
       'dark' in mood_pref → True (label = "DARK_INFERRED_AXES")
    3. archetype_ratios.prestige_thriller > 0.3 OR
       archetype_ratios.prestige_drama > 0.3 → True (label =
       "DARK_INFERRED_RATIO")
    """
    if not profile:
        return False, ""
    arch = str(profile.get("archetype_class") or "").upper().strip()
    if arch in _DARK_ARCHETYPE_CLASSES:
        return True, arch
    # Tier 2: signal-based
    try:
        intel = float(profile.get("intellectual_density") or 0)
    except (TypeError, ValueError):
        intel = 0.0
    try:
        moral = float(profile.get("moral_complexity") or 0)
    except (TypeError, ValueError):
        moral = 0.0
    mood_pref = profile.get("mood_pref") or []
    if isinstance(mood_pref, str):
        mood_pref = [mood_pref]
    mood_set = {str(m).lower().strip() for m in mood_pref if m}
    themes = profile.get("themes_pref") or []
    if isinstance(themes, str):
        themes = [themes]
    themes_set = {str(t).lower().strip() for t in themes if t}
    has_dark_mood = bool(mood_set & {"dark", "tense", "noir", "gritty", "brooding"})
    has_morally_themes = bool(themes_set & {
        "moral-ambiguity", "morally-ambiguous", "institutional-failure",
        "corruption", "betrayal", "investigation", "crime",
        "competence-under-pressure",
    })
    if (intel > 0.6 or moral > 0.6) and (has_dark_mood or has_morally_themes):
        return True, "DARK_INFERRED_SIGNALS"
    # Tier 3: archetype_ratios
    ar = profile.get("archetype_ratios") or {}
    if isinstance(ar, dict):
        try:
            thr = float(ar.get("prestige_thriller") or 0)
            drm = float(ar.get("prestige_drama") or 0)
            if thr > 0.3 or drm > 0.3:
                if has_dark_mood or has_morally_themes:
                    return True, "DARK_INFERRED_RATIO"
        except (TypeError, ValueError):
            pass
    return False, arch


def apply_profile_anchor_boost(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    intent: Dict[str, Any],
    boost_max: float = 0.10,
) -> Tuple[int, str]:
    """Boost candidates matching profile's crime/dark anchor tokens.

    Returns (count_boosted, label_used). Skip nếu profile không dark
    HOẶC intent_class warm/light.

    Boost per candidate: `bonus = min(boost_max, 0.04 * n_matches)`. Cap 0.10.
    Generic — applies to any user with dark profile signal + non-light query.
    """
    if not candidates or not profile or boost_max <= 0:
        return 0, ""
    is_dark, label = _is_dark_profile(profile)
    if not is_dark:
        return 0, label or ""
    intent_class = str(intent.get("intent_class") or "").upper().strip()
    if intent_class in _LIGHT_INTENT_CLASSES_NO_BOOST:
        return 0, label
    n_boosted = 0
    for c in candidates:
        overview = str(
            c.get("synopsis") or c.get("overview") or ""
        ).lower()
        aug_blob = (
            str(c.get("aug_themes") or "") + " "
            + str(c.get("aug_mood") or "")
        ).lower()
        blob = overview + " " + aug_blob
        if not blob.strip():
            continue
        n_matches = 0
        for tok in _PROFILE_ANCHOR_TOKENS_DARK:
            if tok in blob:
                n_matches += 1
                if n_matches >= 5:
                    break
        if n_matches < 2:
            continue
        try:
            base = float(c.get("ranking_score") or 0.5)
        except (TypeError, ValueError):
            base = 0.5
        bonus = min(boost_max, 0.04 * n_matches)
        c["ranking_score"] = round(base + bonus, 4)
        c["_profile_anchor_matches"] = n_matches
        c["_profile_anchor_bonus"] = round(bonus, 4)
        n_boosted += 1
    return n_boosted, label


def apply_aspect_balance_bonus(
    candidates: List[Dict[str, Any]],
    intent: Dict[str, Any],
    *,
    boost_max: float = 0.15,
) -> Tuple[int, int]:
    """R29-D — Reward candidates với evidence trải đều across aspects;
    penalize one-sided (strong-one + zero-other).

    Returns (n_boosted, n_penalized). Only fires khi ≥2 include_genres.
    Reads `c["_evidence_breakdown"]` populated by `apply_hard_evidence_gate`.

    Algorithm (per candidate):
      vals = list(_evidence_breakdown.values())
      mu = mean(vals); spread = max(vals) - min(vals)
      balance ∈ [0,1] = 1 - spread (higher = balanced)
      bonus = boost_max * balance * mu  (cap ~ +boost_max khi mu high & balanced)
      penalty: nếu mu < 0.20 (very weak both) → −0.05.

    Wolf Warrior 2 ví dụ: action=0.9, romance=0.0 → mu=0.45, spread=0.9,
    balance=0.10 → bonus ≈ 0.007 (≈ 0, no help).
    Lust, Caution: action=0.4, romance=0.9 → mu=0.65, spread=0.5,
    balance=0.50 → bonus ≈ 0.049 (clear lift).

    Source: aspect coverage diversification literature (xQuAD/PM-2,
    Multi-Intent Attribute-Aware Matching WSDM 2024).
    """
    if not candidates:
        return 0, 0
    hf = intent.get("hard_filters") or {}
    include_genres = list(
        intent.get("include_genres") or hf.get("include_genres") or []
    )
    if len(include_genres) < 2:
        return 0, 0
    n_boost = 0
    n_pen = 0
    for c in candidates:
        bd = c.get("_evidence_breakdown") or {}
        if not bd:
            continue
        vals = list(bd.values())
        if not vals:
            continue
        mu = sum(vals) / len(vals)
        spread = max(vals) - min(vals)
        try:
            base = float(c.get("ranking_score") or 0.5)
        except (TypeError, ValueError):
            base = 0.5
        if mu < 0.20:
            # very weak across all aspects → small penalty
            c["ranking_score"] = round(max(0.0, base - 0.05), 4)
            c["_aspect_balance_penalty"] = -0.05
            n_pen += 1
            continue
        balance = max(0.0, 1.0 - spread)
        bonus = boost_max * balance * mu
        bonus = min(boost_max, bonus)
        if bonus >= 0.005:
            c["ranking_score"] = round(base + bonus, 4)
            c["_aspect_balance_bonus"] = round(bonus, 4)
            n_boost += 1
    return n_boost, n_pen


def blend_axes_affinity(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    weight: float = 0.25,
) -> Tuple[int, int]:
    """In-place: nâng/giảm ranking_score theo cosine axes profile vs item.

    Trả về (n_real_axes, n_synth_axes) — phim có aug_axes thật + phim phải synth.
    """
    if not profile or weight <= 0 or movies_df is None:
        return 0, 0
    p_vec = _profile_axes_vec(profile)
    if p_vec is None:
        return 0, 0
    has_aug = "aug_axes" in movies_df.columns
    axes_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_axes"].astype(str)))
        if has_aug else {}
    )
    genres_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["genres"].astype(str)))
        if "genres" in movies_df.columns else {}
    )
    themes_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_themes"].astype(str)))
        if "aug_themes" in movies_df.columns else {}
    )
    mood_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_mood"].astype(str)))
        if "aug_mood" in movies_df.columns else {}
    )
    n_real = n_synth = 0
    for c in candidates:
        title = c.get("movie", "")
        ax = _item_axes_vec(axes_by_title.get(title, "")) if has_aug else None
        is_synth = False
        if ax is None:
            ax = _synth_axes_from_meta(
                genres_by_title.get(title, ""),
                themes_by_title.get(title, ""),
                mood_by_title.get(title, ""),
            )
            is_synth = ax is not None
        if ax is None:
            continue
        if is_synth:
            n_synth += 1
        else:
            n_real += 1
        # L2 distance trên 3 trục đã chuẩn 0..1. similarity = 1 - dist/sqrt(3).
        dist = float(np.linalg.norm(ax - p_vec))
        sim = max(0.0, 1.0 - dist / np.sqrt(len(p_vec)))
        # Synthetic axes có noise hơn → trọng số nhẹ hơn 40%.
        w_eff = weight * (0.6 if is_synth else 1.0)
        c["axes_score"] = round(sim, 4)
        c["axes_source"] = "synth" if is_synth else "aug"
        base = float(c.get("ranking_score", 0.5) or 0.5)
        c["ranking_score"] = round((1.0 - w_eff) * base + w_eff * sim, 4)
    return n_real, n_synth


# ---------------------------------------------------------------------------
# Negative penalty — token overlap giữa item.aug_themes/mood/style và profile
# .avoid_themes/avoid_tones/avoid_style_markers. Bù cho positive-only embedding:
# user prestige_thriller (ml_23) thấy 'warm' trong mood_pref → Deep Sea (warm
# playful family-fantasy) lọt qua positive match. Penalty kéo nó xuống.
# ---------------------------------------------------------------------------
def _ntokens(s: Any) -> set:
    if s is None:
        return set()
    txt = str(s).lower()
    return {t.strip() for t in re.split(r"[,;|/\s]+", txt) if t.strip()}


def compute_negative_penalty(
    candidate: Dict[str, Any],
    profile: Dict[str, Any],
    *,
    item_themes: str = "",
    item_mood: str = "",
    item_style: str = "",
) -> float:
    """Return penalty ∈ [0, 0.6]. 0 = perfect match; 0.6 = max negative."""
    avoid_th = set(str(x).lower() for x in (profile.get("avoid_themes") or []))
    avoid_tn = set(str(x).lower() for x in (profile.get("avoid_tones") or []))
    avoid_st = set(str(x).lower() for x in (profile.get("avoid_style_markers") or []))
    if not (avoid_th or avoid_tn or avoid_st):
        return 0.0
    th_set = _ntokens(item_themes)
    mo_set = _ntokens(item_mood)
    st_set = _ntokens(item_style)
    theme_hits = len(th_set & avoid_th)
    tone_hits = len(mo_set & avoid_tn)
    style_hits = len(st_set & avoid_st)
    pen = 0.20 * theme_hits + 0.15 * tone_hits + 0.12 * style_hits
    return max(0.0, min(0.6, pen))


# ---------------------------------------------------------------------------
# AUG_MOOD overrides — hardcode mood cho phim mà HEURISTIC aug script (97% items)
# classify sai. Heuristic dựa genre+keywords nên không nhận biết existential/
# nightmare/satire tone. Override ưu tiên hơn aug_mood thật khi classify cluster.
# ---------------------------------------------------------------------------
_AUG_MOOD_OVERRIDES: Dict[str, str] = {
    "anomalisa": "melancholy existential somber",
    "beau is afraid": "intense melancholy nightmare bleak",
    "synecdoche, new york": "melancholy existential bleak",
    "synecdoche new york": "melancholy existential bleak",
    "eternal sunshine of the spotless mind": "melancholy bittersweet",
    "her": "melancholy emotional contemplative",
    "lost in translation": "melancholy contemplative tender",
    "the lobster": "bleak satirical absurd",
    "mother!": "intense nightmare bleak",
    "swiss army man": "absurd melancholy",
    "i'm thinking of ending things": "melancholy existential bleak",
    "the holy mountain": "surreal bleak",
    # Animation mis-classified bởi heuristic — fix để mood penalty hoạt động đúng
    "princess mononoke": "dark violent epic eco-mythic",
    "the animatrix": "dark cyberpunk dystopian philosophical",
    "akira": "dark cyberpunk dystopian violent",
    "ghost in the shell": "contemplative cyberpunk philosophical",
    "ghost in the shell 2: innocence": "contemplative cyberpunk philosophical",
    "grave of the fireflies": "tragic melancholy haunting",
    "perfect blue": "tense psychological dark surreal",
    "paprika": "surreal psychological philosophical",
    # Doraemon family-friendly (cần "light" trong mood để penalty bắt)
    "doraemon: nobita and the space heroes": "light playful warm kid-friendly",
    "doraemon": "light playful warm kid-friendly",
    # Finding Dory family-friendly
    "finding dory": "warm playful heartwarming feel-good",
    "finding nemo": "warm playful heartwarming feel-good",
    # ─── Round 3 Phase 9 — warm-romance / bittersweet mis-labeled ─────────
    # About Time labeled "dark tense cathartic" → wrong. Fix → warm.
    "about time": "warm bittersweet feel-good reflective",
    "past lives": "bittersweet reflective gentle restrained tender",
    "the holiday": "warm playful charming heartfelt feel-good",
    "the proposal": "warm playful witty feel-good",
    "13 going on 30": "playful warm whimsical feel-good",
    "forrest gump": "warm bittersweet uplifting heartfelt",
    "meet cute": "warm playful witty feel-good",
    "a dog named palma": "warm tender heartfelt",
    "labor day": "tender reflective slow-burn warm",
    "people we meet on vacation": "warm playful feel-good",
    "upside down": "playful warm whimsical romantic",
    "notting hill": "warm playful charming feel-good",
    "love actually": "warm playful heartfelt feel-good",
    "when harry met sally": "warm playful witty charming",
    "you've got mail": "warm playful charming feel-good",
    "amélie": "warm playful whimsical charming",
    "amelie": "warm playful whimsical charming",
    "begin again": "warm uplifting tender",
    "once": "warm bittersweet tender reflective",
    "la la land": "warm bittersweet playful musical",
    "before sunrise": "warm intimate slow-burn romantic",
    "before sunset": "warm intimate slow-burn romantic",
    "before midnight": "warm intimate slow-burn bittersweet",
    "the family man": "warm bittersweet heartfelt feel-good",
    "groundhog day": "warm playful witty heartwarming",
    "while you were sleeping": "warm playful charming feel-good",
    "sleepless in seattle": "warm playful tender feel-good",
    "you've got mail": "warm playful charming feel-good",
    "how to lose a guy in 10 days": "playful witty warm",
    "27 dresses": "playful warm charming",
    "the wedding planner": "playful warm charming",
    "the lake house": "tender slow-burn bittersweet",
    # COZY_FEELGOOD targets
    "paddington 2": "warm whimsical playful heartwarming",
    "paddington": "warm whimsical playful heartwarming",
    "chef": "warm playful uplifting feel-good",
    "the secret life of walter mitty": "warm uplifting reflective",
    "julie & julia": "warm playful tender",
    "the holiday": "warm playful charming heartfelt feel-good",
    # NOIR_THRILLER — confirm dark for noir titles
    "chinatown": "noir tense bleak atmospheric",
    "the big sleep": "noir tense atmospheric",
    "double indemnity": "noir tense bleak",
    "la confidential": "noir tense morally-complex",
    "blade runner": "noir cyberpunk philosophical",
    "blade runner 2049": "noir cyberpunk philosophical melancholy",
}


def _resolve_aug_mood(title: str, aug_mood: str) -> str:
    """Override aug_mood nếu title trong _AUG_MOOD_OVERRIDES (heuristic mis-classify)."""
    if not title:
        return aug_mood or ""
    return _AUG_MOOD_OVERRIDES.get(title.strip().lower(), aug_mood or "")


# ---------------------------------------------------------------------------
# Tone cluster — 5 cluster định nghĩa intersection (mood × style) để phân biệt
# cerebral adult drama vs whimsy-fantasy spectacle. Bù cho mood vector match
# generic (warm overlap giữa Deep Sea family-fantasy và profile prestige_thriller).
# Mỗi film classify thành primary cluster (overlap score cao nhất).
# ---------------------------------------------------------------------------
# Cluster định nghĩa với 'core_styles' / 'core_moods' — required markers. Nếu
# core_styles non-empty, film phải có ít nhất 1 core_style mới được classified
# vào cluster. Tránh "warm" overlap kéo Deep Sea (family-fantasy) vào light-romance
# cluster user (warmth-humanity) làm boost thay vì penalty.
_TONE_CLUSTERS: Dict[str, Dict[str, set]] = {
    "cerebral-cinema": {
        "moods": {"dark", "tense", "contemplative", "cerebral", "melancholy", "gripping",
                   "somber", "bleak", "brutal", "intense"},
        "styles": {"character-study", "slow-burn", "dialogue-driven", "non-linear",
                    "observational", "procedural"},
        "core_moods": {"dark", "tense", "cerebral", "bleak"},
        "core_styles": set(),
    },
    "whimsy-fantasy": {
        # Bỏ "warm" — overlap quá rộng. Whimsy đòi core_style spectacle/epic.
        "moods": {"playful", "light", "wonder", "magical", "epic"},
        "styles": {"family-friendly", "spectacle", "epic-fantasy", "epic", "fantasy",
                    "plot-driven"},
        "core_moods": set(),  # không cần required mood
        "core_styles": {"family-friendly", "spectacle", "epic-fantasy", "fantasy"},
    },
    "spectacle-action": {
        "moods": {"intense", "exciting", "epic", "rugged"},
        "styles": {"action-driven", "fast-paced", "epic", "spectacle"},
        "core_moods": {"intense", "exciting"},
        "core_styles": {"action-driven", "spectacle"},
    },
    "warmth-uplifting": {
        # Split #58: emotional valence POSITIVE — Forrest Gump (heartwarming),
        # Knockin' on Heaven's Door (warm uplifting), Cinema Paradiso (nostalgia
        # warm), Green Book, Big Fish. Loại melancholy/existential.
        # FIX #61: REMOVE "warm" from core_moods — Anomalisa heuristic aug_mood
        # = "warm playful" (false positive) hit core qua "warm" alone, leak.
        # Yêu cầu STRONG marker (heartwarming/uplifting/feel-good/hopeful/joyful).
        "moods": {"warm", "heartwarming", "inspiring", "uplifting", "light",
                   "witty", "playful", "feel-good", "tender", "hopeful", "joyful"},
        "styles": {"romance", "comedy", "character-study", "ensemble", "dialogue-driven"},
        "core_moods": {"heartwarming", "uplifting", "feel-good", "hopeful", "joyful", "inspiring"},
        "core_styles": {"romance", "comedy"},  # romance/comedy style cũng đủ
    },
    "melancholy-drama": {
        # Split #58: emotional valence NEGATIVE — Anomalisa (existential loneliness),
        # Manchester by the Sea (somber grief), Paris Texas (bleak). Penalize khi
        # query warm — không match feel-good intent dù share character-study style.
        "moods": {"melancholy", "somber", "cathartic", "existential", "sober",
                   "bleak", "grim", "contemplative"},
        "styles": {"character-study", "slow-burn", "dialogue-driven", "ensemble"},
        "core_moods": {"melancholy", "somber", "existential", "bleak"},
        "core_styles": set(),
    },
    "prestige-drama": {
        "moods": {"contemplative", "emotional", "grounded", "sober"},
        "styles": {"character-study", "ensemble", "dialogue-driven", "drama"},
        "core_moods": set(),
        "core_styles": {"character-study", "ensemble", "dialogue-driven"},
    },
    # Fix #67: light-romance phân biệt với warmth-uplifting. "Nhẹ nhàng" intent
    # cần phim fast-paced/light, không phải slow-burn epic. Forrest Gump (slow-
    # burn character-study) thuộc warmth-uplifting nhưng KHÔNG light-romance.
    "light-romance": {
        "moods": {"light", "playful", "witty", "feel-good", "uplifting", "hopeful", "warm"},
        "styles": {"romance", "comedy", "dialogue-driven"},
        "core_moods": {"light", "playful", "witty", "feel-good"},
        "core_styles": {"romance", "comedy"},
    },
}


def classify_film_clusters(aug_mood: str, aug_style: str) -> List[Tuple[str, float]]:
    """Trả về list (cluster_name, score) sorted desc, chỉ giữ score ≥ 0.20.

    Cluster định nghĩa có 'core_styles'/'core_moods' — nếu cluster có core sets
    non-empty, film phải có ít nhất 1 core_marker (style hoặc mood). Tránh false
    positives khi chỉ 1 token chung mood.
    """
    mset = _ntokens(aug_mood)
    sset = _ntokens(aug_style)
    if not (mset or sset):
        return []
    out: List[Tuple[str, float]] = []
    for name, defn in _TONE_CLUSTERS.items():
        # Required core check: nếu cluster định nghĩa cores, film phải intersect ≥1.
        core_st = defn.get("core_styles") or set()
        core_md = defn.get("core_moods") or set()
        if core_st or core_md:
            has_core = bool((sset & core_st) or (mset & core_md))
            if not has_core:
                continue
        mh = len(mset & defn["moods"]) / 3.0
        sh = len(sset & defn["styles"]) / 3.0
        score = (mh + sh) / 2.0
        if score >= 0.20:
            out.append((name, round(score, 3)))
    out.sort(key=lambda x: -x[1])
    return out


_ARCHETYPE_ANTI_CLUSTERS: Dict[str, set] = {
    "prestige_thriller": {"whimsy-fantasy", "spectacle-action", "warmth-uplifting"},
    "prestige_drama":    {"whimsy-fantasy", "spectacle-action"},
    "arthouse_festival": {"whimsy-fantasy", "spectacle-action", "warmth-uplifting"},
    "popcorn_genre":     {"cerebral-cinema", "prestige-drama", "melancholy-drama"},
}


def classify_user_clusters(profile: Dict[str, Any]) -> Tuple[set, set]:
    """Trả về (user_clusters, anti_clusters).

    user_clusters: derived từ profile.mood_clusters tones; bổ sung match qua
    profile.archetype_class → mặc định khi mood_clusters thiếu.
    anti_clusters: từ profile.archetype_class lookup (deterministic) — KHÔNG
    chỉ dựa avoid_tones (vốn không đủ specific để phân biệt cluster).
    """
    if not profile:
        return set(), set()
    mcs = profile.get("mood_clusters") or []
    user_clusters: set = set()
    for c in mcs:
        if not isinstance(c, dict):
            continue
        c_tones = _ntokens(",".join(str(x) for x in (c.get("tones") or [])))
        for name, defn in _TONE_CLUSTERS.items():
            overlap = len(c_tones & defn["moods"])
            # Cần ≥2 mood overlap để gán cluster — tránh "warm" lap cluster nhầm.
            if overlap >= 2:
                user_clusters.add(name)
    # Fallback nếu mood_clusters trống → derive từ mood_pref
    if not user_clusters:
        mp = _ntokens(",".join(str(x) for x in (profile.get("mood_pref") or [])))
        for name, defn in _TONE_CLUSTERS.items():
            if len(mp & defn["moods"]) >= 2:
                user_clusters.add(name)
    # Anti-clusters: từ archetype lookup (deterministic). User_clusters bị strip
    # ra (không thể vừa user vừa anti).
    arche = str(profile.get("archetype_class") or "").lower()
    # Eclectic — fallback dùng archetype_ratios dominant
    if arche == "mixed_eclectic":
        ratios = profile.get("archetype_ratios") or {}
        dom = max(((k, v) for k, v in ratios.items() if k != "mixed_eclectic"),
                   key=lambda kv: kv[1], default=(None, 0))
        if dom[0] and dom[1] >= 0.30:
            arche = dom[0]
    anti_clusters = set(_ARCHETYPE_ANTI_CLUSTERS.get(arche, set())) - user_clusters
    return user_clusters, anti_clusters


def apply_tone_cluster_score(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    boost: float = 0.08,
    penalty: float = 0.12,
    is_warm_query: bool = False,
    is_light_query: bool = False,
) -> Tuple[int, int]:
    """In-place: boost nếu film cluster ∈ user_clusters, penalty nếu ∈ anti_clusters.

    Return (n_boosted, n_penalized).
    """
    if not profile or not candidates:
        return 0, 0
    if is_light_query:
        # Fix #67: light query → prioritize light-romance (fast/short), penalize
        # slow-burn warmth-uplifting (Forrest Gump epic).
        user_c = {"light-romance"}
        anti_c = {"melancholy-drama", "cerebral-cinema", "spectacle-action",
                   "whimsy-fantasy", "prestige-drama"}
        boost = max(boost, 0.20)
        penalty = max(penalty, 0.25)
    elif is_warm_query:
        # Fix #58: warm-uplifting (no "light" specifier) — Cinema Paradiso/Forrest
        # Gump OK (heartwarming epic). Anomalisa (melancholy) still anti.
        user_c = {"warmth-uplifting", "light-romance"}
        anti_c = {"melancholy-drama", "cerebral-cinema", "spectacle-action", "whimsy-fantasy"}
        boost = max(boost, 0.18)
        penalty = max(penalty, 0.25)
    else:
        user_c, anti_c = classify_user_clusters(profile)
        # Cerebral/prestige/thriller archetype (hoặc intellectual_density cao) →
        # tăng strength để áp đảo canon (sau khi đã giảm canon ở Fix 1).
        # NB: profile flat (từ load_llm_profile), không nested.
        _src = profile if isinstance(profile, dict) else {}
        if isinstance(_src.get("llm_profile"), dict):
            _src = _src["llm_profile"]
        _arche = str(_src.get("archetype_class") or "").lower()
        try:
            _intellect = float(_src.get("intellectual_density", 0) or 0)
        except (TypeError, ValueError):
            _intellect = 0.0
        # mixed_eclectic + có cluster cerebral-ish trong mood_clusters cũng counts
        _clusters = _src.get("mood_clusters") or []
        has_cerebral_cluster = any(
            re.search(r"cerebral|thriller|prestige|melancholy", str(c.get("name") or ""), re.I)
            for c in _clusters if isinstance(c, dict)
        )
        is_cerebral_user = bool(
            re.search(r"cerebral|prestige|thriller", _arche)
            or _intellect >= 0.7
            or has_cerebral_cluster
        )
        if is_cerebral_user:
            boost = max(boost, 0.20)
            penalty = max(penalty, 0.30)
    if not (user_c or anti_c):
        return 0, 0
    mood_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_mood"].astype(str)))
        if movies_df is not None and "aug_mood" in movies_df.columns else {}
    )
    style_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_style"].astype(str)))
        if movies_df is not None and "aug_style" in movies_df.columns else {}
    )
    n_boost = n_pen = 0
    for c in candidates:
        title = c.get("movie", "")
        # Apply mood override cho phim heuristic aug mis-classify (Anomalisa, Beau Is Afraid…)
        eff_mood = _resolve_aug_mood(title, mood_by_title.get(title, ""))
        clusters = classify_film_clusters(
            eff_mood, style_by_title.get(title, "")
        )
        if not clusters:
            continue
        primary, _score = clusters[0]
        c["tone_cluster"] = primary
        base = float(c.get("ranking_score", 0.5) or 0.5)
        if primary in user_c:
            c["ranking_score"] = round(base * (1.0 + boost), 4)
            n_boost += 1
        elif primary in anti_c:
            c["ranking_score"] = round(base * (1.0 - penalty), 4)
            n_pen += 1
    return n_boost, n_pen


_DISLIKE_AXIS_TONE_MAP: Dict[str, set] = {
    "whimsy": {"whimsical", "playful", "heartwarming", "warm", "cheerful",
               "comedic", "lighthearted", "light-hearted", "light",
               "feel-good", "cute", "sweet", "kid-friendly", "innocent",
               "joyful", "fun", "funny", "exciting"},
    "spectacle": {"spectacle", "bombastic", "explosive", "blockbuster"},
    "family_friendly": {"heartwarming", "warm", "uplifting", "playful",
                        "cheerful", "lighthearted", "light-hearted", "light",
                        "wholesome", "kid-friendly", "innocent", "sweet",
                        "fun", "funny", "family"},
}


def apply_mood_axis_penalty(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    weight: float = 0.15,
) -> int:
    """Penalize candidates có aug_mood mâu thuẫn với dislike_axes của user.

    Vd user ml_23 có dislike_axes.whimsy=0.7, family_friendly=0.65 → phim
    Sing/Inside Out 2/Coco (aug_mood='heartwarming warm playful') bị giảm ~25%
    ranking_score, đẩy xuống dưới Akira/Paprika.

    Khác `apply_tone_cluster_score`: cluster check chỉ classify thành 5-6 nhóm
    rộng (cerebral, prestige, whimsy-fantasy…), nhiều phim light fall through
    không vào anti_cluster (vd Sing: Thriller cluster=warmth-uplifting → light-romance
    cluster nhưng user ml_23 không có anti light-romance specific).
    Hàm này check tone TOKEN-level cụ thể hơn.
    """
    if not profile or weight <= 0 or not candidates or movies_df is None:
        return 0
    if "aug_mood" not in movies_df.columns:
        return 0
    llm = profile.get("llm_profile") if isinstance(profile.get("llm_profile"), dict) else profile
    if not isinstance(llm, dict):
        return 0
    dislike_axes = llm.get("dislike_axes") or {}
    if not isinstance(dislike_axes, dict):
        return 0

    # Build tone → max axis weight map (chỉ axis ≥ 0.5)
    tone_penalties: Dict[str, float] = {}
    for axis, tones in _DISLIKE_AXIS_TONE_MAP.items():
        try:
            ax_w = float(dislike_axes.get(axis, 0) or 0)
        except (TypeError, ValueError):
            continue
        if ax_w < 0.5:
            continue
        for t in tones:
            tone_penalties[t] = max(tone_penalties.get(t, 0.0), ax_w)
    if not tone_penalties:
        return 0

    mood_by_title = dict(zip(
        movies_df["title"].astype(str),
        movies_df["aug_mood"].astype(str),
    ))
    n_pen = 0
    for c in candidates:
        # Smart-fun canon bridge cluster — IMMUNE với mood penalty (vì THỰC SỰ
        # smart-fun, dùng penalty sẽ đánh sai chỉ vì aug_mood="warm uplifting").
        if c.get("_smartfun_anim_canon"):
            continue
        title = c.get("movie", "")
        raw_mood = str(mood_by_title.get(title, ""))
        # Áp dụng override (Mononoke/Animatrix/Doraemon… mis-classified bởi heuristic)
        mood = _resolve_aug_mood(title, raw_mood).lower()
        if not mood or mood == "nan":
            continue
        matched = [(t, w) for t, w in tone_penalties.items() if t in mood]
        if not matched:
            continue
        max_axis = max(w for _, w in matched)
        # Penalty: weight × axis_strength × match_count, cap 0.55
        pen_factor = min(weight * max_axis * len(matched), 0.55)
        base = float(c.get("ranking_score", 0.5) or 0.5)
        c["ranking_score"] = round(base * (1.0 - pen_factor), 4)
        c["_mood_axis_penalty"] = round(pen_factor, 3)
        n_pen += 1
    return n_pen


def apply_negative_penalty(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    weight: float = 0.15,
) -> int:
    """In-place: ranking_score *= (1 - weight * penalty). Trả về số phim bị penalize > 0."""
    if not profile or weight <= 0 or not candidates:
        return 0
    avoid_any = (profile.get("avoid_themes") or profile.get("avoid_tones")
                  or profile.get("avoid_style_markers"))
    if not avoid_any:
        return 0
    themes_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_themes"].astype(str)))
        if movies_df is not None and "aug_themes" in movies_df.columns else {}
    )
    mood_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_mood"].astype(str)))
        if movies_df is not None and "aug_mood" in movies_df.columns else {}
    )
    style_by_title: Dict[str, str] = (
        dict(zip(movies_df["title"].astype(str), movies_df["aug_style"].astype(str)))
        if movies_df is not None and "aug_style" in movies_df.columns else {}
    )
    n_pen = 0
    for c in candidates:
        title = c.get("movie", "")
        pen = compute_negative_penalty(
            c, profile,
            item_themes=themes_by_title.get(title, ""),
            item_mood=mood_by_title.get(title, ""),
            item_style=style_by_title.get(title, ""),
        )
        if pen > 0:
            c["neg_penalty"] = round(pen, 4)
            base = float(c.get("ranking_score", 0.5) or 0.5)
            c["ranking_score"] = round(base * (1.0 - weight * pen), 4)
            n_pen += 1
    return n_pen


# ---------------------------------------------------------------------------
# Oscar Best Picture canon (hardcoded list — pulled high-impact Best Picture
# winners + critically acclaimed nominees from 1970-2024). Boost mạnh ranking
# khi query là Oscar để né noise (Putin / Activated Memory II / Harry Potter
# anniversaries) leak qua min_votes=5000 filter.
# Match case-insensitive by title — covers ~50 films present in our dataset.
# ---------------------------------------------------------------------------
_OSCAR_BEST_PICTURE_CANON: frozenset = frozenset(s.lower() for s in (
    # Best Picture winners
    "Parasite", "Moonlight", "Spotlight", "12 Years a Slave",
    "The King's Speech", "The Artist", "Argo", "Birdman",
    "The Shape of Water", "Green Book", "Nomadland", "CODA",
    "Everything Everywhere All at Once", "Oppenheimer", "Anora",
    "Schindler's List", "Forrest Gump", "Titanic", "The Departed",
    "No Country for Old Men", "Slumdog Millionaire", "The Hurt Locker",
    "Crash", "A Beautiful Mind", "Gladiator", "American Beauty",
    "Shakespeare in Love", "Braveheart", "Million Dollar Baby",
    "Chicago", "The Lord of the Rings: The Return of the King",
    "Driving Miss Daisy", "Dances with Wolves", "Rain Man",
    "Unforgiven", "The Silence of the Lambs", "Out of Africa",
    "Amadeus", "Terms of Endearment", "Gandhi", "Chariots of Fire",
    "Ordinary People", "Kramer vs. Kramer", "The Deer Hunter",
    "Annie Hall", "Rocky", "One Flew Over the Cuckoo's Nest",
    "The Godfather", "The Godfather Part II", "The French Connection",
    # Acclaimed BP nominees / Foreign Lang winners worth surfacing
    "The Imitation Game", "La La Land", "Boyhood", "Whiplash",
    "The Wolf of Wall Street", "Gravity", "Lincoln", "Les Misérables",
    "Inception", "Black Swan", "The Social Network", "True Grit",
    "Get Out", "Lady Bird", "Three Billboards Outside Ebbing, Missouri",
    "Roma", "BlacKkKlansman", "Drive My Car", "The Power of the Dog",
    "Tár", "The Banshees of Inisherin", "All Quiet on the Western Front",
    "Top Gun: Maverick", "Killers of the Flower Moon", "Poor Things",
    "The Holdovers", "Past Lives", "American Fiction", "The Zone of Interest",
    "Cinema Paradiso", "Life Is Beautiful", "Amour", "Ida",
    "Son of Saul",
))


# ---------------------------------------------------------------------------
# Trending canon 2024 — box-office hits/buzzed-about films per country.
# Force-inject khi `is_freshness_q AND iso_langs` để bypass FAISS limitation
# (BGE chỉ semantic, không track box-office). User report "phim hay trung quốc
# mới nhất" cần Article 20/Pegasus 2/YOLO thay vì obscure Brother/Octopus.
# ---------------------------------------------------------------------------
_TRENDING_CANON_2024: Dict[str, frozenset] = {
    "zh": frozenset(s.lower() for s in (
        "Article 20", "Pegasus 2", "YOLO",
        "Creation of the Gods II: Demon Force",
        "The Wandering Earth 2", "Twilight of the Warriors: Walled In",
        "Successor", "Endless Journey", "The Last Frenzy",
        "Operation Hadal", "Boonie Bears: Time Twist",
        "Tiger Wolf Rabbit", "Cesium Fallout", "The Lychee Road",
        "Full River Red", "Hidden Blade", "Lost in the Stars",
        "Better Days", "Sheep Without a Shepherd",
    )),
    "ko": frozenset(s.lower() for s in (
        "Exhuma", "12.12: The Day", "The Roundup: Punishment",
        "Pilot", "Wonderland", "Land of Happiness", "Escape",
        "Sleep", "Cobweb", "Smugglers", "Concrete Utopia",
        "The Roundup: No Way Out", "Phantom",
    )),
    "en": frozenset(s.lower() for s in (
        "Inside Out 2", "Dune: Part Two", "Wicked", "The Wild Robot",
        "Anora", "Conclave", "A Real Pain", "Challengers",
        "Civil War", "Furiosa: A Mad Max Saga", "Deadpool & Wolverine",
        "Twisters", "It Ends with Us", "Longlegs",
        "Oppenheimer", "Barbie", "Killers of the Flower Moon",
        "Poor Things", "The Holdovers", "Past Lives",
    )),
    "ja": frozenset(s.lower() for s in (
        "Look Back", "Cells at Work!", "Trap House",
        "Godzilla Minus One", "The Boy and the Heron",
        "Haikyu!! The Dumpster Battle",
    )),
    "fr": frozenset(s.lower() for s in (
        "Anatomy of a Fall", "The Taste of Things", "The Three Musketeers: D'Artagnan",
        "The Animal Kingdom", "All to Play For",
    )),
}


# ---------------------------------------------------------------------------
# Romcom canon — Force-inject cho query "nhẹ nhàng lãng mạn" / light romance.
# "Phim nhẹ nhàng" implicit = mainstream feel-good rom-com, không phải epic
# warmth slow-burn (Forrest Gump) hay existential intimacy (Anomalisa).
# ---------------------------------------------------------------------------
_ROMCOM_CANON: frozenset = frozenset(s.lower() for s in (
    # English mainstream rom-com
    "About Time", "Notting Hill", "Love Actually", "When Harry Met Sally...",
    "Crazy Rich Asians", "To All the Boys I've Loved Before",
    "Four Weddings and a Funeral", "10 Things I Hate About You",
    "Bridget Jones's Diary", "Bridget Jones: The Edge of Reason",
    "How to Lose a Guy in 10 Days", "13 Going on 30",
    "The Holiday", "500 Days of Summer", "Before Sunrise",
    "Set It Up", "Always Be My Maybe", "Anyone But You",
    "The Proposal", "27 Dresses", "He's Just Not That Into You",
    "Pretty Woman", "Sleepless in Seattle", "You've Got Mail",
    # Asian rom-com
    "My Sassy Girl", "Be With You", "A Werewolf Boy", "Always",
    "Tune in for Love", "Architecture 101", "Love 911",
    "On Your Wedding Day", "The Witch: Part 1. The Subversion",
    # Romance drama mainstream
    "La La Land", "Past Lives", "The Notebook", "P.S. I Love You",
    "A Walk to Remember",
))


# Round X — Korean romance canon (art-house + popular). Dùng khi class
# = KOREAN_ROMANCE hoặc iso_langs=["ko"] để inject thay anglo romcom.
_KOREAN_ROMANCE_CANON: frozenset = frozenset(s.lower() for s in (
    # Iconic art-house Korean romance (Hur Jin-ho/Heo Jin-ho style)
    # Removed Burning (psychological thriller, not romance) + Tidal Wave
    # (disaster film) — they violated romance semantics.
    "Il Mare", "Christmas in August", "One Fine Spring Day", "April Snow",
    "A Moment to Remember", "The Classic", "Spring in My Hometown",
    # Popular Korean romance
    "Architecture 101", "Always", "Tune in for Love", "My Sassy Girl",
    "Be With You", "On Your Wedding Day", "Love 911", "Hello Ghost",
    "The Beauty Inside", "A Werewolf Boy",
    # Prestige romance drama (genuinely romance, not thriller)
    "Past Lives", "Right Now, Wrong Then",
))


# R29-F — Query-driven canon expansion. Triggered by intent signature
# (iso_lang + include_genres tuple). Provides canonical films covering
# multi-aspect hybrid intents not surfaced reliably by FAISS+rerank alone.
_CHINESE_WUXIA_ROMANCE_ACTION_CANON: frozenset = frozenset(s.lower() for s in (
    # Wuxia romance-action classics (zh+Action+Romance)
    "House of Flying Daggers", "Crouching Tiger, Hidden Dragon", "Hero",
    "The Promise", "The Banquet", "Curse of the Golden Flower",
    "Painted Skin", "Painted Skin: The Resurrection", "Red Cliff",
    "Red Cliff II", "The Assassin", "Reign of Assassins",
    "An Empress and the Warriors", "True Legend", "White Vengeance",
    "Dragon", "Sword Master", "Brotherhood of Blades",
    "Brotherhood of Blades II", "The Sorcerer and the White Snake",
    "A Chinese Ghost Story", "The Bride with White Hair",
    "Once Upon a Time in China", "Detective Dee",
    "Detective Dee and the Mystery of the Phantom Flame",
    # Romance-tinted action / espionage-romance (CHỈ những phim có romance thực)
    "Lust, Caution", "The Grandmaster",
    # Modern wuxia / xianxia romance-action
    "The Yin-Yang Master: Dream of Eternity", "The Yin-Yang Master",
    "Eternal Love", "Once Upon a Time", "Legend of the Demon Cat",
    "Empires of the Deep", "The Knight of Shadows: Between Yin and Yang",
    "Love and Destiny",
))

_CHINESE_CRIME_ROMANCE_CANON: frozenset = frozenset(s.lower() for s in (
    "Lust, Caution", "Ash Is Purest White", "Mountains May Depart",
    "A Touch of Sin", "Black Coal Thin Ice", "Wild Goose Lake",
    "Long Day's Journey Into Night", "Spring Fever",
    "Suzhou River", "In the Mood for Love", "2046",
    "Days of Being Wild", "Happy Together",
))

_CANON_REGISTRY: Dict[str, frozenset] = {
    "anglo_romcom": _ROMCOM_CANON,
    "korean_romance": _KOREAN_ROMANCE_CANON,
    "chinese_wuxia_romance_action": _CHINESE_WUXIA_ROMANCE_ACTION_CANON,
    "chinese_crime_romance": _CHINESE_CRIME_ROMANCE_CANON,
}


_MODERN_CUE_RX = re.compile(
    r"\b(?:hi[eệ]n\s*đại|đương\s*đại|đời\s*sống|cu[oộ]c\s*s[oố]ng|"
    r"modern|contemporary|present[-\s]day|"
    r"\d{4}s|201\d|202\d)\b",
    re.IGNORECASE | re.UNICODE,
)


def detect_modern_cue(query: str) -> bool:
    """R33-F — Phát hiện modern/contemporary cue trong query gốc.

    Khi fire, downstream sẽ downgrade canon protection thành soft hint —
    canon items (vd wuxia cổ trang) vẫn được inject làm seed nhưng phải qua
    evidence_gate. Cho phép modern Chinese romance-action lọt top thay vì bị
    wuxia canon nuốt chỗ.
    """
    if not query:
        return False
    try:
        return bool(_MODERN_CUE_RX.search(str(query)))
    except Exception:
        return False


def pick_query_canon_key(intent: Dict[str, Any]) -> Optional[str]:
    """R29-F — Map intent signature → canon registry key.

    Trigger logic:
      - iso=zh + Action + Romance → chinese_wuxia_romance_action
      - iso=zh + Crime + Romance  → chinese_crime_romance
      - iso=ko + Romance (any)     → korean_romance (existing)
      - else → None (no canon)

    Generic: dựa intent.hard_filters.{iso_langs,include_genres} canonical
    schema. Returns key for `_CANON_REGISTRY` lookup hoặc None.
    """
    hf = intent.get("hard_filters") or {}
    # Canonical pipeline schema: iso langs live in `hf.prefer_languages`
    # (normalized by `normalize_prefer_languages`). Fall back to other names
    # for test-time use.
    iso_langs = [str(x).lower() for x in (
        hf.get("prefer_languages")
        or intent.get("iso_langs")
        or hf.get("iso_langs")
        or []
    )]
    genres = {
        str(g).lower().strip() for g in
        (intent.get("include_genres") or hf.get("include_genres") or [])
    }
    if "zh" in iso_langs:
        if "action" in genres and "romance" in genres:
            return "chinese_wuxia_romance_action"
        if "crime" in genres and "romance" in genres:
            return "chinese_crime_romance"
    if "ko" in iso_langs and "romance" in genres:
        return "korean_romance"
    return None


def _filter_matches_by_iso(matches, iso_langs: Optional[List[str]]):
    """Drop rows whose `original_language` không nằm trong iso_langs set.

    Generic helper cho mọi canon injection — tránh inject phim Anglo khi user
    yêu cầu phim Trung/Nhật/Pháp/etc. iso_langs rỗng → bypass (no-op).
    """
    if not iso_langs or matches is None or "original_language" not in matches.columns:
        return matches
    iso_set = {str(x).lower() for x in iso_langs if x}
    if not iso_set:
        return matches
    return matches[matches["original_language"].astype(str).str.lower().isin(iso_set)]


def _sort_matches_by_archetype(matches, archetype_styles: Optional[frozenset]):
    """Round 16 Phase 2 — reorder canon matches so archetype-preferred films lead.

    Khi canon có nhiều entries hơn cap (vd korean_romance 21 phim, cap 25 nhưng
    sẽ inject all), order quan trọng vì subsequent stages (LLM rerank, MMR)
    cap top-N. Đẩy art-house lên cho cinephile, mass-appeal cho popcorn user.
    Sort stable: candidate match archetype trước (preserve original order
    trong từng nhóm).
    """
    if matches is None or matches.empty or not archetype_styles:
        return matches
    if "aug_style" not in matches.columns:
        return matches
    def _score_row(s: str) -> int:
        toks = set(re.findall(r"[a-z][a-z\-]+", str(s or "").lower()))
        return 1 if (toks & archetype_styles) else 0
    # Pandas stable sort: archetype-match=1 trước, =0 sau
    return matches.assign(_arch_match=matches["aug_style"].astype(str).map(_score_row)) \
        .sort_values("_arch_match", ascending=False, kind="stable") \
        .drop(columns=["_arch_match"])


def inject_romcom_canon(
    filtered: List[Dict[str, Any]],
    *,
    movies_df: Any,
    exclude_kinds: Optional[List[str]],
    canon_key: str = "anglo_romcom",
    iso_langs: Optional[List[str]] = None,
    profile: Optional[Dict[str, Any]] = None,
    inject_score_scale: float = 1.0,
    boost_score_scale: float = 1.0,
    max_inject: Optional[int] = None,
    max_existing_boost: Optional[int] = None,
) -> int:
    """Force-inject romcom canon + boost existing matches. Returns total matches.

    Round X — `canon_key` chọn `_CANON_REGISTRY` (anglo_romcom mặc định,
    korean_romance cho query Korean). `iso_langs` filter mọi match phải
    có `original_language` trong set (strict hard filter, không bypass).

    R40-A: `inject_score_scale` multiplies the 0.95 baseline for NEW injections.
    `boost_score_scale` multiplies the +0.50 bump for EXISTING matches. Both
    default 1.0 (backward compat). Caller (recommend_v2) passes scales from
    intent._axis_policy so hybrid/explore queries don't get canon overwhelm.

    R41-B: `max_inject` caps NEW injections (e.g., hybrid=8 instead of full 25
    canon set). `max_existing_boost` caps boosts to existing pool matches
    (e.g., hybrid=3). Combined with axis scaling, prevents canon dominance."""
    if movies_df is None or "title" not in movies_df.columns:
        return 0
    canon_set = _CANON_REGISTRY.get(canon_key, _ROMCOM_CANON)
    matches = movies_df[movies_df["title"].astype(str).str.lower().isin(canon_set)]
    if matches.empty:
        return 0
    matches = _filter_matches_by_iso(matches, iso_langs)
    if matches.empty:
        return 0
    # Round 16 Phase 2 — archetype-aware ordering. Cinephile/prestige users
    # thấy art-house (Burning/Past Lives) lên đầu canon; popcorn users thấy
    # mass-appeal (My Sassy Girl/Hello Ghost) lên đầu.
    matches = _sort_matches_by_archetype(matches, _archetype_style_set(profile))
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already_titles = {str(c.get("movie") or "").strip().lower() for c in filtered}
    n_canon = 0
    # R41-B: separate counters so max_inject + max_existing_boost can cap each
    # path independently (e.g., hybrid axis: inject ≤8, boost ≤3).
    n_existing_boosted = 0
    n_new_injected = 0
    for _, row in matches.iterrows():
        title = str(row.get("title", "")).strip()
        tl = title.lower()
        if not title:
            continue
        mk = str(row.get("media_kind", "") or "").strip().lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already_titles:
            # R41-B: cap existing-match boosts (hybrid axis = 3)
            if max_existing_boost is not None and n_existing_boosted >= max_existing_boost:
                continue
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + 0.50 * boost_score_scale, 4)
                    c["_romcom_canon"] = True
                    if boost_score_scale != 1.0:
                        c["_canon_boost_scale"] = round(float(boost_score_scale), 4)
                    n_canon += 1
                    n_existing_boosted += 1
                    break
        else:
            # R41-B: cap NEW injections (hybrid axis = 8 instead of full 25)
            if max_inject is not None and n_new_injected >= max_inject:
                continue
            _yr = row.get("year")
            try:
                _yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                _yr_int = None
            new_rec = {
                "movie": title,
                "language": str(row.get("original_language") or ""),
                "year": _yr_int,
                "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": str(row.get("overview") or ""),
                "poster_path": str(row.get("poster_path") or ""),
                "ranking_score": round(0.95 * inject_score_scale, 4),
                "retrieval_score": 0.5,
                "genres": str(row.get("genres") or ""),
                "vote_count": int(row.get("vote_count") or 0),
                "director": str(row.get("director") or ""),
                "media_kind": mk,
                "_romcom_canon": True,
                "_canon_inject_scale": round(float(inject_score_scale), 4),
            }
            filtered.append(new_rec)
            already_titles.add(tl)
            n_canon += 1
            n_new_injected += 1
        if n_canon >= 25:
            break
    return n_canon


# ---------------------------------------------------------------------------
# Genre Subtype Taxonomy — Mỗi genre chính có 4-9 subtype với canon list riêng.
# Detect subtype từ VN/EN keyword trong query, force-inject canon matching.
# Fix "phim hài ngộ nghĩnh" → wholesome (Paddington/School of Rock) thay vì
# raunchy (Hangover) hoặc trauma comedy (Demolition).
# ---------------------------------------------------------------------------
_GENRE_SUBTYPE_TAXONOMY: Dict[str, frozenset] = {
    # === COMEDY (9 subtypes) ===
    "comedy_wholesome": frozenset(s.lower() for s in (
        "Paddington", "Paddington 2", "Chef", "School of Rock",
        "Little Miss Sunshine", "Sing Street", "Begin Again",
        "The Intouchables", "Hunt for the Wilderpeople", "Captain Fantastic",
        "Mr. Bean's Holiday", "Babe", "Matilda", "Amélie",
    )),
    "comedy_quirky_indie": frozenset(s.lower() for s in (
        "The Grand Budapest Hotel", "Moonrise Kingdom", "Juno",
        "Napoleon Dynamite", "Eagle vs Shark", "Garden State",
        "Frances Ha", "Lady Bird", "Asteroid City",
    )),
    "comedy_raunchy": frozenset(s.lower() for s in (
        "Superbad", "The Hangover", "Step Brothers", "Bridesmaids",
        "Knocked Up", "21 Jump Street", "Booksmart", "Game Night",
        "Anchorman", "Old School", "Wedding Crashers",
    )),
    "comedy_dark": frozenset(s.lower() for s in (
        "In Bruges", "Burn After Reading", "The Death of Stalin",
        "Three Billboards Outside Ebbing, Missouri", "Fargo",
        "The Lobster", "Parasite",
    )),
    "comedy_satirical": frozenset(s.lower() for s in (
        "Don't Look Up", "The Big Short", "Vice", "Idiocracy",
        "Wag the Dog", "Network", "Sorry to Bother You",
    )),
    "comedy_absurdist": frozenset(s.lower() for s in (
        "Swiss Army Man", "Everything Everywhere All at Once",
        "Being John Malkovich", "Adaptation.",
    )),
    "comedy_romantic": frozenset(s.lower() for s in (
        "About Time", "Notting Hill", "When Harry Met Sally...",
        "Crazy Rich Asians", "Anyone But You", "The Holiday",
    )),
    "comedy_action": frozenset(s.lower() for s in (
        "Deadpool", "Deadpool 2", "Deadpool & Wolverine",
        "Free Guy", "Bullet Train", "The Nice Guys", "Kingsman: The Secret Service",
    )),
    "comedy_family": frozenset(s.lower() for s in (
        "Home Alone", "Mrs. Doubtfire", "Mr. Bean's Holiday",
        "Despicable Me", "Toy Story", "The Princess Bride",
    )),

    # === DRAMA (6 subtypes) ===
    "drama_coming_of_age": frozenset(s.lower() for s in (
        "Boyhood", "Lady Bird", "The Edge of Seventeen", "Eighth Grade",
        "Call Me By Your Name", "Moonlight", "Stand by Me",
    )),
    "drama_historical_epic": frozenset(s.lower() for s in (
        "Schindler's List", "Lawrence of Arabia", "Gandhi",
        "Braveheart", "Gladiator", "The Last Emperor", "1917",
    )),
    "drama_biopic": frozenset(s.lower() for s in (
        "Oppenheimer", "The Imitation Game", "A Beautiful Mind",
        "The Social Network", "Bohemian Rhapsody", "Rocketman", "Steve Jobs",
    )),
    "drama_social_justice": frozenset(s.lower() for s in (
        "12 Years a Slave", "Spotlight", "The Trial of the Chicago 7",
        "Silenced", "A Taxi Driver", "Selma", "Just Mercy",
    )),
    "drama_psychological": frozenset(s.lower() for s in (
        "Black Swan", "Whiplash", "Marriage Story", "Manchester by the Sea",
        "Mystic River", "There Will Be Blood",
    )),
    "drama_family": frozenset(s.lower() for s in (
        "Little Women", "Kramer vs. Kramer", "The Squid and the Whale",
        "Ordinary People", "August: Osage County",
    )),

    # === THRILLER (5 subtypes) ===
    "thriller_psychological": frozenset(s.lower() for s in (
        "Shutter Island", "Gone Girl", "Prisoners",
        "Memento", "Mulholland Drive", "Mr. Brooks",
    )),
    "thriller_procedural": frozenset(s.lower() for s in (
        "Zodiac", "Se7en", "Memories of Murder", "The Silence of the Lambs",
        "No Country for Old Men", "Only the River Flows", "The Chaser",
    )),
    "thriller_spy_conspiracy": frozenset(s.lower() for s in (
        "Tinker Tailor Soldier Spy", "The Bourne Identity", "Munich",
        "Mission: Impossible - Fallout", "Skyfall", "Casino Royale",
    )),
    "thriller_political": frozenset(s.lower() for s in (
        "The Insider", "Spotlight", "All the President's Men",
        "The Manchurian Candidate", "Argo", "The Post",
    )),
    "thriller_action": frozenset(s.lower() for s in (
        "Heat", "John Wick", "Mad Max: Fury Road", "The Dark Knight",
        "Bullitt", "Speed", "Die Hard",
    )),

    # === SCI-FI (5 subtypes) ===
    "scifi_cerebral": frozenset(s.lower() for s in (
        "Inception", "Interstellar", "Arrival", "Blade Runner 2049",
        "Ex Machina", "Predestination", "Primer", "Annihilation",
    )),
    "scifi_space_opera": frozenset(s.lower() for s in (
        "Star Wars: A New Hope", "The Empire Strikes Back",
        "Return of the Jedi", "Star Wars: Episode III - Revenge of the Sith",
        "Guardians of the Galaxy", "Guardians of the Galaxy Vol. 2",
        "Star Trek", "Star Trek Into Darkness", "Star Trek Beyond",
        "Dune", "Dune: Part Two",
        # Round 11 — expand cho topic explicit "space" coverage
        "Interstellar", "Gravity", "The Martian", "Apollo 13",
        "Alien", "Aliens", "Avatar", "Ad Astra", "Sunshine",
        "Moon", "First Man", "Arrival", "2001: A Space Odyssey",
        "Rogue One: A Star Wars Story", "Solo: A Star Wars Story",
    )),
    "scifi_dystopian": frozenset(s.lower() for s in (
        "Blade Runner", "Children of Men", "Snowpiercer",
        "The Matrix", "Mad Max: Fury Road",
    )),
    "scifi_ai": frozenset(s.lower() for s in (
        "Ex Machina", "Her", "Blade Runner 2049", "I, Robot", "2001: A Space Odyssey",
    )),
    "scifi_time_travel": frozenset(s.lower() for s in (
        "Predestination", "Looper", "12 Monkeys", "Primer",
        "Back to the Future", "About Time", "Edge of Tomorrow",
    )),

    # === HORROR (4 subtypes) ===
    "horror_psychological": frozenset(s.lower() for s in (
        "Hereditary", "Midsommar", "The Witch", "It Follows",
        "Get Out", "Us",
    )),
    "horror_supernatural": frozenset(s.lower() for s in (
        "The Conjuring", "The Babadook", "Insidious", "Sinister",
        "Smile", "Talk to Me", "The Ring",
    )),
    "horror_slasher": frozenset(s.lower() for s in (
        "Halloween", "Scream", "A Nightmare on Elm Street",
        "Friday the 13th",
    )),
    "horror_folk": frozenset(s.lower() for s in (
        "The Witch", "Midsommar", "The Wicker Man", "Apostle",
    )),

    # === ROMANCE (6 subtypes) ===
    "romance_classic": frozenset(s.lower() for s in (
        "Casablanca", "Roman Holiday", "Breakfast at Tiffany's",
        "Pride & Prejudice",
    )),
    "romance_modern": frozenset(s.lower() for s in (
        "La La Land", "Past Lives", "Before Sunrise",
        "Eternal Sunshine of the Spotless Mind",
        "(500) Days of Summer", "About Time",
    )),
    "romance_tragic": frozenset(s.lower() for s in (
        "The Notebook", "A Walk to Remember", "Me Before You",
        "Brokeback Mountain", "Moulin Rouge!",
    )),
    "romance_period": frozenset(s.lower() for s in (
        "Pride & Prejudice", "Atonement", "Portrait of a Lady on Fire",
        "Sense and Sensibility",
    )),
    # R43-D: NEW romance subtypes for "lãng mạn giải trí / nhẹ nhàng" queries.
    # Without these, romance + feel-good queries got no canon → profile bleed.
    "romance_easywatch": frozenset(s.lower() for s in (
        "Notting Hill", "Crazy, Stupid, Love.", "Crazy Stupid Love",
        "Easy A", "10 Things I Hate About You", "When Harry Met Sally...",
        "When Harry Met Sally", "You've Got Mail", "Sweet Home Alabama",
        "50 First Dates", "How to Lose a Guy in 10 Days", "27 Dresses",
        "The Proposal", "Bridget Jones's Diary", "13 Going on 30",
        "She's All That", "Pretty Woman", "My Best Friend's Wedding",
        "Hitch", "Just Like Heaven",
    )),
    "romance_feelgood": frozenset(s.lower() for s in (
        "La La Land", "About Time", "Begin Again", "The Holiday",
        "Letters to Juliet", "Definitely, Maybe", "Definitely Maybe",
        "Friends with Benefits", "No Strings Attached", "Silver Linings Playbook",
        "Amélie", "Amelie", "Chocolat", "Dan in Real Life", "The Big Sick",
        "Always Be My Maybe", "To All the Boys I've Loved Before",
        "Set It Up", "Long Shot", "Plus One",
    )),

    # === ACTION (5 subtypes) ===
    "action_martial_arts": frozenset(s.lower() for s in (
        "Enter the Dragon", "Drunken Master", "Ip Man", "The Raid",
        "Crouching Tiger, Hidden Dragon", "Hero", "House of Flying Daggers",
    )),
    "action_heist": frozenset(s.lower() for s in (
        "Ocean's Eleven", "Heat", "The Italian Job", "Reservoir Dogs",
        "Inside Man", "Now You See Me", "Logan Lucky",
    )),
    "action_war": frozenset(s.lower() for s in (
        "Saving Private Ryan", "Apocalypse Now", "Platoon",
        "Black Hawk Down", "1917", "Dunkirk", "Full Metal Jacket",
    )),
    "action_superhero": frozenset(s.lower() for s in (
        "The Dark Knight", "Avengers: Endgame", "Logan",
        "Spider-Man: Into the Spider-Verse", "Black Panther",
    )),
    "action_thriller_modern": frozenset(s.lower() for s in (
        "John Wick", "Mad Max: Fury Road", "Sicario",
        "Mission: Impossible - Fallout", "Bullet Train",
    )),
}


_SUBTYPE_KEYWORDS_VN: List[Tuple[re.Pattern, str]] = [
    # Comedy subtypes — wholesome first vì "ngộ nghĩnh" implicit wholesome
    # R42-B: include standalone "hài hước"/"vui nhộn"/"funny"/"comedy" → wholesome
    # canon (Paddington/School of Rock/Game Night). Without this, query "hài hước
    # vui nhộn" returns no canon → profile-bleed (cerebral wuxia for ml_23).
    # The dark/raunchy subtypes below still take precedence when modifier matches.
    (re.compile(r"hài\s*(ngộ\s*nghĩnh|ngo\s*nghinh|dễ\s*thương|de\s*thuong|vui\s*vẻ|vui\s*ve|hước|huoc|wholesome)|wholesome\s*comedy|vui\s*nhộn|vui\s*nhon|ngộ\s*nghĩnh|ngo\s*nghinh|dí\s*dỏm|di\s*dom", re.I), "comedy_wholesome"),
    (re.compile(r"hài\s*(lầy|lay|bựa|bua|raunchy|18\+)|raunchy", re.I), "comedy_raunchy"),
    (re.compile(r"hài\s*(đen|den|dark)|dark\s*comedy|black\s*comedy", re.I), "comedy_dark"),
    (re.compile(r"hài\s*(châm\s*biếm|cham\s*biem|chính\s*trị|chinh\s*tri)|satire|satirical", re.I), "comedy_satirical"),
    (re.compile(r"hài\s*(siêu\s*thực|sieu\s*thuc|kỳ\s*quặc|ky\s*quac)|absurdist|surreal\s*comedy", re.I), "comedy_absurdist"),
    (re.compile(r"hài\s*(lãng\s*mạn|lang\s*man|tình\s*cảm|tinh\s*cam)|rom.?com|romantic\s*comedy", re.I), "comedy_romantic"),
    (re.compile(r"hài\s*(hành\s*động|hanh\s*dong|action)|action.?comedy", re.I), "comedy_action"),
    (re.compile(r"hài\s*(gia\s*đình|gia\s*dinh|family)|family\s*comedy", re.I), "comedy_family"),
    (re.compile(r"hài\s*(indie|quirky)|quirky.?comedy", re.I), "comedy_quirky_indie"),
    # Drama subtypes
    (re.compile(r"trưởng\s*thành|truong\s*thanh|coming.?of.?age", re.I), "drama_coming_of_age"),
    (re.compile(r"sử\s*thi|su\s*thi|epic\s*drama|lịch\s*sử\s*sử\s*thi|lich\s*su\s*su\s*thi", re.I), "drama_historical_epic"),
    (re.compile(r"tiểu\s*sử|tieu\s*su|biopic|biography", re.I), "drama_biopic"),
    (re.compile(r"công\s*lý|cong\s*ly|social\s*justice|xã\s*hội|xa\s*hoi", re.I), "drama_social_justice"),
    (re.compile(r"tâm\s*lý\s*sâu|tam\s*ly\s*sau|psychological\s*drama", re.I), "drama_psychological"),
    (re.compile(r"gia\s*đình|gia\s*dinh|family\s*drama", re.I), "drama_family"),
    # Thriller subtypes
    (re.compile(r"thriller\s*tâm\s*lý|tam\s*ly|psychological\s*thriller", re.I), "thriller_psychological"),
    (re.compile(r"thám\s*tử|tham\s*tu|procedural|detective", re.I), "thriller_procedural"),
    (re.compile(r"điệp\s*viên|diep\s*vien|spy|conspiracy", re.I), "thriller_spy_conspiracy"),
    (re.compile(r"chính\s*trị|chinh\s*tri|political\s*thriller", re.I), "thriller_political"),
    # Sci-fi subtypes
    (re.compile(r"sci.?fi\s*(cerebral|trí\s*tuệ|tri\s*tue|hard)|hard\s*sci.?fi", re.I), "scifi_cerebral"),
    (re.compile(r"space\s*opera|vũ\s*trụ|vu\s*tru|không\s*gian|khong\s*gian|"
                r"space\s*action|space\s*film|space\s*movie|space\s*adventure|"
                r"galaxy|astronaut|phi\s*hành\s*gia|interstellar", re.I), "scifi_space_opera"),
    (re.compile(r"dystopia|hậu\s*tận\s*thế|hau\s*tan\s*the|tận\s*thế|tan\s*the", re.I), "scifi_dystopian"),
    (re.compile(r"\bai\b|trí\s*tuệ\s*nhân\s*tạo|tri\s*tue\s*nhan\s*tao", re.I), "scifi_ai"),
    (re.compile(r"du\s*hành\s*thời\s*gian|du\s*hanh\s*thoi\s*gian|time.?travel", re.I), "scifi_time_travel"),
    # Horror subtypes
    (re.compile(r"kinh\s*dị\s*tâm\s*lý|kinh\s*di\s*tam\s*ly|psychological\s*horror", re.I), "horror_psychological"),
    (re.compile(r"siêu\s*nhiên|sieu\s*nhien|supernatural|ma\s*quái|ma\s*quai", re.I), "horror_supernatural"),
    (re.compile(r"slasher|giết\s*người\s*hàng\s*loạt|giet\s*nguoi\s*hang\s*loat", re.I), "horror_slasher"),
    (re.compile(r"folk\s*horror|dân\s*gian|dan\s*gian\s*kinh\s*dị", re.I), "horror_folk"),
    # Romance subtypes
    # R43-D: easywatch + feelgood subtypes — fire BEFORE generic classic/modern
    # so "lãng mạn giải trí" routes to anglo romcom canon (was → None in R42).
    (re.compile(r"lãng\s*mạn\s*(giải\s*trí|giai\s*tri|nhẹ\s*nhàng|nhe\s*nhang|easy|easy.?watch|feel.?good)|easy.?watch\s*romance|feel.?good\s*romance|rom.?com\s*(giải\s*trí|giai\s*tri)|romance\s*(giải\s*trí|giai\s*tri|nhẹ)", re.I), "romance_easywatch"),
    (re.compile(r"lãng\s*mạn\s*(ngọt\s*ngào|ngot\s*ngao|warm|tươi\s*sáng|tuoi\s*sang|uplifting|heartwarming|ấm\s*áp|am\s*ap)|warm\s*romance|heartwarming\s*romance", re.I), "romance_feelgood"),
    (re.compile(r"lãng\s*mạn\s*cổ\s*điển|lang\s*man\s*co\s*dien|classic\s*romance", re.I), "romance_classic"),
    (re.compile(r"lãng\s*mạn\s*hiện\s*đại|lang\s*man\s*hien\s*dai|modern\s*romance", re.I), "romance_modern"),
    (re.compile(r"bi\s*kịch\s*tình\s*yêu|bi\s*kich\s*tinh\s*yeu|tragic\s*romance", re.I), "romance_tragic"),
    (re.compile(r"cổ\s*trang\s*tình\s*yêu|co\s*trang\s*tinh\s*yeu|period\s*romance", re.I), "romance_period"),
    # Action subtypes
    (re.compile(r"võ\s*thuật|vo\s*thuat|kung\s*fu|martial\s*arts", re.I), "action_martial_arts"),
    (re.compile(r"heist|cướp\s*ngân\s*hàng|cuop\s*ngan\s*hang", re.I), "action_heist"),
    (re.compile(r"chiến\s*tranh|chien\s*tranh|war\s*film", re.I), "action_war"),
    (re.compile(r"siêu\s*anh\s*hùng|sieu\s*anh\s*hung|superhero", re.I), "action_superhero"),
]


def detect_genre_subtype(query: str) -> Optional[str]:
    """Trả về subtype key đầu tiên match được trong query."""
    if not query:
        return None
    q_low = query.lower()
    for pat, sub_key in _SUBTYPE_KEYWORDS_VN:
        if pat.search(q_low):
            return sub_key
    return None


def inject_subtype_canon(
    filtered: List[Dict[str, Any]],
    *,
    subtype_key: str,
    movies_df: Any,
    exclude_kinds: Optional[List[str]],
    topic_explicit: bool = False,
    verify_aug_themes: Optional[str] = None,
    iso_langs: Optional[List[str]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> int:
    """Force-inject canon của subtype + boost matches.

    Round 11: khi `topic_explicit=True` (query có signal "space"/"war"/...),
    boost +1.50 thay vì +0.50 — đủ để override profile bleed kéo phim sai topic.

    Round 13: `verify_aug_themes` regex — disambiguate phim trùng tên trong DB
    (vd 4 phim cùng tên "Sunshine": chỉ inject phim có aug_themes match regex).
    """
    canon = _GENRE_SUBTYPE_TAXONOMY.get(subtype_key)
    if not canon or movies_df is None or "title" not in movies_df.columns:
        return 0
    matches = movies_df[movies_df["title"].astype(str).str.lower().isin(canon)]
    if matches.empty:
        return 0
    matches = _filter_matches_by_iso(matches, iso_langs)
    if matches.empty:
        return 0
    matches = _sort_matches_by_archetype(matches, _archetype_style_set(profile))
    # Round 13 — aug_themes verification để disambiguate same-title films
    if verify_aug_themes and "aug_themes" in matches.columns:
        try:
            pat = re.compile(verify_aug_themes, re.I)
            # Genre fallback: nếu aug_themes sparse, accept khi genre match
            ok_genre_re = re.compile(r"\b(science fiction|sci-fi)\b", re.I) \
                if subtype_key == "scifi_space_opera" else None
            def _row_ok(row):
                t = str(row.get("aug_themes") or "")
                if pat.search(t):
                    return True
                if ok_genre_re is not None:
                    g = str(row.get("genres") or "")
                    return bool(ok_genre_re.search(g))
                return False
            matches = matches[matches.apply(_row_ok, axis=1)]
        except Exception:
            pass
        if matches.empty:
            return 0
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already = {str(c.get("movie") or "").strip().lower() for c in filtered}
    boost = 1.50 if topic_explicit else 0.50
    n = 0
    for _, row in matches.iterrows():
        title = str(row.get("title", "")).strip()
        tl = title.lower()
        if not title:
            continue
        mk = str(row.get("media_kind", "") or "").strip().lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already:
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + boost, 4)
                    c["_subtype_canon"] = subtype_key
                    n += 1
                    break
        else:
            _yr = row.get("year")
            try:
                yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                yr_int = None
            new_rec = {
                "movie": title, "language": str(row.get("original_language") or ""),
                "year": yr_int, "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": str(row.get("overview") or ""),
                "poster_path": str(row.get("poster_path") or ""),
                "ranking_score": 0.95, "retrieval_score": 0.5,
                "genres": str(row.get("genres") or ""),
                "vote_count": int(row.get("vote_count") or 0),
                "director": str(row.get("director") or ""),
                "media_kind": mk, "_subtype_canon": subtype_key,
            }
            filtered.append(new_rec)
            already.add(tl)
            n += 1
        if n >= 20:
            break
    return n


# ---------------------------------------------------------------------------
# Audience age — preschool/toddler vs family/mainstream animation.
# Vietnamese "vui nhộn" mong đợi mainstream family entertainment, không phải
# Super Monsters/Cocomelon/Boss Baby. Discriminate bằng hardcode list.
# ---------------------------------------------------------------------------
_PRESCHOOL_TITLES = frozenset(s.lower() for s in (
    "Super Monsters: Once Upon a Rhyme", "Super Monsters: Furever Friends",
    "Super Monsters and the Wish Star", "Super Monsters Save Halloween",
    "Dragons: Rescue Riders: Heroes of the Sky",
    "Dragons: Rescue Riders: Secrets of the Songwing",
    "Dragons: Rescue Riders: Hunt for the Hidden Dragon",
    "The Boss Baby: Family Business", "Boss Baby: Back in Business",
    "Cocomelon", "Blippi Wonders", "Paw Patrol",
    "Spirit Untamed", "Spirit Riding Free",
    "Trolls World Tour", "Trolls: The Beat Goes On",
    "Vampirina", "Doc McStuffins",
    "Mighty Express", "Ada Twist, Scientist",
    "Word Party", "Llama Llama",
))

# Cerebral / mature / auteur animation — inject khi user có taste cerebral
# (đối lập với family canon). Bao gồm: cult anime, philosophical, cyberpunk,
# auteur (Satoshi Kon, Mamoru Oshii, Masaaki Yuasa), prestige Pixar (WALL·E,
# Inside Out — chấp nhận overlap với family canon vì có depth).
_CEREBRAL_ANIMATION_CANON = frozenset(s.lower() for s in (
    # Satoshi Kon (auteur psychological)
    "Paprika", "Perfect Blue", "Millennium Actress", "Tokyo Godfathers",
    # Mamoru Oshii / Ghost in the Shell
    "Ghost in the Shell", "Ghost in the Shell 2: Innocence",
    "Ghost in the Shell: SAC_2045 Sustainable War",
    "Ghost in the Shell: Stand Alone Complex - The Laughing Man",
    # Akira & cyberpunk
    "Akira", "Metropolis", "Redline", "Tekkonkinkreet", "Vexille",
    # Mamoru Hosoda (cerebral coming-of-age)
    "The Girl Who Leapt Through Time", "Summer Wars", "Wolf Children",
    "Mirai",
    # Masaaki Yuasa (surreal/avant-garde)
    "Mind Game", "Lu Over the Wall", "The Night Is Short, Walk On Girl",
    "Inu-Oh",
    # Ghibli Miyazaki (mature/dystopian, không phải light family Ghibli)
    "Princess Mononoke", "The Wind Rises", "Grave of the Fireflies",
    # Ghibli Takahata
    "Only Yesterday", "Pom Poko",
    # Western auteur animation
    "Waltz with Bashir", "Persepolis", "The Triplets of Belleville",
    "Anomalisa", "Mary and Max", "Waking Life", "A Scanner Darkly",
    # Spider-Verse (visual auteur + cerebral)
    "Spider-Man: Into the Spider-Verse", "Spider-Man: Across the Spider-Verse",
    # Pixar prestige (depth)
    "WALL·E", "Soul", "Up", "Inside Out", "Inside Out 2",
    # Sci-fi animated (philosophical)
    "Time of EVE: The Movie", "The Animatrix", "Steamboy",
    # Other cult
    "Angel's Egg", "Belladonna of Sadness",
))

# Smart-fun mature animation — vui có depth, hợp user cerebral mà KHÔNG cần
# "xin lỗi" về tone. Khác cerebral_canon (dark/auteur): Spider-Verse, Soul,
# WALL·E — uplifting nhưng intelligent. Khác family_canon: không Frozen/Minions
# generic. Cluster cầu nối giữa "fun" và "cerebral".
_SMARTFUN_ANIMATION_CANON = frozenset(s.lower() for s in (
    # Spider-Verse (visual auteur + smart)
    "Spider-Man: Into the Spider-Verse",
    "Spider-Man: Across the Spider-Verse",
    # Pixar prestige (emotional intelligence + fun)
    "WALL·E", "Soul", "Inside Out", "Inside Out 2", "Up",
    "Ratatouille", "The Incredibles", "Incredibles 2", "Coco",
    "Onward", "Luca", "Finding Nemo",
    # DreamWorks smart-fun
    "Megamind", "The Mitchells vs. the Machines",
    "Puss in Boots: The Last Wish", "Kung Fu Panda",
    # Laika (auteur stop-motion với fun tone)
    "Kubo and the Two Strings", "Coraline", "ParaNorman",
    # Other auteur smart-fun
    "Klaus", "Nimona", "The Lego Movie", "The Lego Batman Movie",
    "Wreck-It Ralph", "The Iron Giant",
    # Ghibli smart-fun (không dark)
    "Castle in the Sky", "Kiki's Delivery Service",
    "Whisper of the Heart", "From Up on Poppy Hill",
))


_FAMILY_ANIMATION_CANON = frozenset(s.lower() for s in (
    # Pixar
    "Toy Story", "Toy Story 2", "Toy Story 3", "Toy Story 4",
    "Finding Nemo", "Finding Dory", "The Incredibles", "Incredibles 2",
    "Monsters, Inc.", "Monsters University", "Inside Out", "Inside Out 2",
    "WALL·E", "Up", "Ratatouille", "Coco", "Soul", "Onward", "Luca",
    # Disney
    "Zootopia", "Moana", "Frozen", "Frozen II", "Tangled", "Encanto",
    "Big Hero 6", "Wreck-It Ralph", "Ralph Breaks the Internet",
    "Aladdin", "The Lion King", "Beauty and the Beast", "Mulan",
    # DreamWorks / Illumination
    "Kung Fu Panda", "Kung Fu Panda 2", "Kung Fu Panda 3", "Kung Fu Panda 4",
    "Shrek", "Shrek 2", "How to Train Your Dragon", "How to Train Your Dragon 2",
    "Despicable Me", "Despicable Me 2", "Minions", "The Lego Movie",
    "The Lego Batman Movie", "The Mitchells vs. the Machines",
    "Puss in Boots: The Last Wish", "The Wild Robot",
    # Sony / Spider-Verse
    "Spider-Man: Into the Spider-Verse", "Spider-Man: Across the Spider-Verse",
    # Studio Ghibli (family Miyazaki)
    "My Neighbor Totoro", "Spirited Away", "Howl's Moving Castle",
    "Castle in the Sky", "Kiki's Delivery Service", "Ponyo",
    "The Boy and the Heron", "Nausicaä of the Valley of the Wind",
    # Other family
    "Klaus", "The Book of Life", "Coraline",
    "Turning Red", "Nimona",
))


def _user_avoids_family_canon(profile: Optional[Dict[str, Any]]) -> bool:
    """Trả True nếu profile cho thấy user mature/cerebral KHÔNG hợp gu family canon.

    Tín hiệu (bất kỳ trùng → skip canon):
      - llm_profile.dislike_axes.family_friendly / whimsy / spectacle  >= 0.5
      - avoid_tones chứa cartoonish / campy / saccharine
      - intellectual_density / moral_complexity >= 0.7
    """
    if not profile:
        return False
    llm = profile.get("llm_profile") if isinstance(profile.get("llm_profile"), dict) else profile
    if not isinstance(llm, dict):
        return False
    dislike_axes = llm.get("dislike_axes") or {}
    for axis in ("family_friendly", "whimsy", "spectacle"):
        try:
            if float(dislike_axes.get(axis, 0) or 0) >= 0.5:
                return True
        except (TypeError, ValueError):
            pass
    avoid_tones = [str(t).lower() for t in (llm.get("avoid_tones") or [])]
    if any(t in avoid_tones for t in ("cartoonish", "campy", "saccharine")):
        return True
    try:
        if float(llm.get("intellectual_density", 0) or 0) >= 0.7:
            return True
    except (TypeError, ValueError):
        pass
    try:
        if float(llm.get("moral_complexity", 0) or 0) >= 0.7:
            return True
    except (TypeError, ValueError):
        pass
    return False


def _clean_nan(v: Any) -> str:
    """Trả "" cho pandas NaN/literal "nan"/empty; ngược lại trả str đã strip."""
    s = str(v if v is not None else "").strip()
    if not s or s.lower() == "nan":
        return ""
    return s


def inject_family_animation_canon(
    filtered: List[Dict[str, Any]],
    *,
    movies_df: Any,
    exclude_kinds: Optional[List[str]],
    profile: Optional[Dict[str, Any]] = None,
    iso_langs: Optional[List[str]] = None,
) -> int:
    """Force-inject family animation canon (Pixar/Disney/DreamWorks/Ghibli).

    SKIP hoàn toàn nếu profile chỉ ra user mature/cerebral
    (xem `_user_avoids_family_canon`). Đối với user normal, giảm cap 30→12
    và boost +0.50 → +0.20 để không đè bẹp profile signal.
    """
    if movies_df is None or "title" not in movies_df.columns:
        return 0
    if _user_avoids_family_canon(profile):
        return 0
    matches = movies_df[movies_df["title"].astype(str).str.lower().isin(_FAMILY_ANIMATION_CANON)]
    if matches.empty:
        return 0
    matches = _filter_matches_by_iso(matches, iso_langs)
    if matches.empty:
        return 0
    matches = _sort_matches_by_archetype(matches, _archetype_style_set(profile))
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already = {str(c.get("movie") or "").strip().lower() for c in filtered}
    n = 0
    CANON_CAP = 12
    CANON_BOOST = 0.20
    CANON_SCORE = 0.78
    for _, row in matches.iterrows():
        title = _clean_nan(row.get("title"))
        tl = title.lower()
        if not title:
            continue
        mk = _clean_nan(row.get("media_kind")).lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already:
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + CANON_BOOST, 4)
                    c["_family_anim_canon"] = True
                    n += 1
                    break
        else:
            _yr = row.get("year")
            try:
                yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                yr_int = None
            new_rec = {
                "movie": title,
                "language": _clean_nan(row.get("original_language")),
                "year": yr_int,
                "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": _clean_nan(row.get("overview")),
                "poster_path": _clean_nan(row.get("poster_path")),
                "ranking_score": CANON_SCORE, "retrieval_score": 0.5,
                "genres": _clean_nan(row.get("genres")),
                "vote_count": int(row.get("vote_count") or 0),
                "director": _clean_nan(row.get("director")),
                "media_kind": mk, "_family_anim_canon": True,
            }
            filtered.append(new_rec)
            already.add(tl)
            n += 1
        if n >= CANON_CAP:
            break
    return n


def inject_smartfun_animation_canon(
    filtered: List[Dict[str, Any]],
    *,
    movies_df: Any,
    exclude_kinds: Optional[List[str]],
    profile: Optional[Dict[str, Any]] = None,
    iso_langs: Optional[List[str]] = None,
) -> int:
    """Force-inject smart-fun animation canon (Spider-Verse, WALL·E, Soul…)
    khi user có taste cerebral. Bridge cluster: uplifting + intelligent.

    Mục đích: tránh pipeline "xin lỗi" — phim smart-fun không cần "tuy không
    vui nhộn nhưng…" vì THỰC SỰ vui-mà-có-depth, fit cả query và profile.
    Cap 10, boost +0.22, score 0.80 (giữa cerebral 0.78 và family 0.78).
    """
    if movies_df is None or "title" not in movies_df.columns:
        return 0
    if not _user_avoids_family_canon(profile):
        return 0
    matches = movies_df[movies_df["title"].astype(str).str.lower().isin(_SMARTFUN_ANIMATION_CANON)]
    if matches.empty:
        return 0
    matches = _filter_matches_by_iso(matches, iso_langs)
    if matches.empty:
        return 0
    matches = _sort_matches_by_archetype(matches, _archetype_style_set(profile))
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already = {str(c.get("movie") or "").strip().lower() for c in filtered}
    n = 0
    # Smart-fun phải đủ mạnh để chiếm top — vì bridge cluster quan trọng nhất
    # cho UX (giải quyết apology pattern). Score cao hơn cerebral 0.82 → 0.86.
    CANON_CAP = 10
    CANON_BOOST = 0.30
    CANON_SCORE = 0.86
    for _, row in matches.iterrows():
        title = _clean_nan(row.get("title"))
        tl = title.lower()
        if not title:
            continue
        mk = _clean_nan(row.get("media_kind")).lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already:
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + CANON_BOOST, 4)
                    c["_smartfun_anim_canon"] = True
                    n += 1
                    break
        else:
            _yr = row.get("year")
            try:
                yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                yr_int = None
            new_rec = {
                "movie": title,
                "language": _clean_nan(row.get("original_language")),
                "year": yr_int,
                "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": _clean_nan(row.get("overview")),
                "poster_path": _clean_nan(row.get("poster_path")),
                "ranking_score": CANON_SCORE, "retrieval_score": 0.5,
                "genres": _clean_nan(row.get("genres")),
                "vote_count": int(row.get("vote_count") or 0),
                "director": _clean_nan(row.get("director")),
                "media_kind": mk, "_smartfun_anim_canon": True,
            }
            filtered.append(new_rec)
            already.add(tl)
            n += 1
        if n >= CANON_CAP:
            break
    return n


def inject_cerebral_animation_canon(
    filtered: List[Dict[str, Any]],
    *,
    movies_df: Any,
    exclude_kinds: Optional[List[str]],
    profile: Optional[Dict[str, Any]] = None,
    iso_langs: Optional[List[str]] = None,
) -> int:
    """Force-inject cerebral/auteur animation canon (Satoshi Kon, Mamoru Oshii,
    Akira, Spider-Verse, WALL·E…) khi user có taste mature/cerebral.

    Đối lập với family canon: chỉ chạy khi `_user_avoids_family_canon(profile)`
    trả True (nghĩa là user mature, không hợp family).
    Cap 15, boost +0.25 (mạnh hơn family canon +0.20 vì match profile hơn),
    score 0.82.
    """
    if movies_df is None or "title" not in movies_df.columns:
        return 0
    if not _user_avoids_family_canon(profile):
        return 0
    matches = movies_df[movies_df["title"].astype(str).str.lower().isin(_CEREBRAL_ANIMATION_CANON)]
    if matches.empty:
        return 0
    matches = _filter_matches_by_iso(matches, iso_langs)
    if matches.empty:
        return 0
    matches = _sort_matches_by_archetype(matches, _archetype_style_set(profile))
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already = {str(c.get("movie") or "").strip().lower() for c in filtered}
    n = 0
    CANON_CAP = 15
    CANON_BOOST = 0.25
    CANON_SCORE = 0.82
    for _, row in matches.iterrows():
        title = _clean_nan(row.get("title"))
        tl = title.lower()
        if not title:
            continue
        mk = _clean_nan(row.get("media_kind")).lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already:
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + CANON_BOOST, 4)
                    c["_cerebral_anim_canon"] = True
                    n += 1
                    break
        else:
            _yr = row.get("year")
            try:
                yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                yr_int = None
            new_rec = {
                "movie": title,
                "language": _clean_nan(row.get("original_language")),
                "year": yr_int,
                "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": _clean_nan(row.get("overview")),
                "poster_path": _clean_nan(row.get("poster_path")),
                "ranking_score": CANON_SCORE, "retrieval_score": 0.5,
                "genres": _clean_nan(row.get("genres")),
                "vote_count": int(row.get("vote_count") or 0),
                "director": _clean_nan(row.get("director")),
                "media_kind": mk, "_cerebral_anim_canon": True,
            }
            filtered.append(new_rec)
            already.add(tl)
            n += 1
        if n >= CANON_CAP:
            break
    return n


def inject_trending_canon(
    filtered: List[Dict[str, Any]],
    *,
    movies_df: Any,
    iso_langs: List[str],
    min_y: Optional[int],
    max_y: Optional[int],
    exclude_kinds: Optional[List[str]],
) -> int:
    """Force-inject trending canon films + boost existing matches.

    Returns total số phim canon (boost + inject). Cap 30 inject.
    """
    if movies_df is None:
        return 0
    # Union canon từ iso_langs nếu có; KHI iso_langs trống (pure-year query
    # "phim hay 2024"), union ALL country canons để cover cross-country hits.
    canon_union: set = set()
    if iso_langs:
        for iso in iso_langs:
            c = _TRENDING_CANON_2024.get(str(iso).lower())
            if c:
                canon_union |= c
    else:
        for c in _TRENDING_CANON_2024.values():
            canon_union |= c
    if not canon_union:
        return 0
    if "title" not in movies_df.columns:
        return 0
    # Year filter — chỉ inject phim trong year_range nếu user explicit
    df_view = movies_df
    if min_y:
        df_view = df_view[df_view["year"].fillna(0).astype(int) >= int(min_y)]
    if max_y:
        df_view = df_view[df_view["year"].fillna(0).astype(int) <= int(max_y)]
    matches = df_view[df_view["title"].astype(str).str.lower().isin(canon_union)]
    if matches.empty:
        return 0
    excl_kinds = {str(k).lower() for k in (exclude_kinds or [])}
    already_titles = {str(c.get("movie") or "").strip().lower() for c in filtered}
    n_canon = 0
    for _, row in matches.iterrows():
        title = str(row.get("title", "")).strip()
        tl = title.lower()
        if not title:
            continue
        mk = str(row.get("media_kind", "") or "").strip().lower()
        if mk and mk in excl_kinds:
            continue
        if tl in already_titles:
            # Already in pool — boost ranking_score
            for c in filtered:
                if str(c.get("movie") or "").strip().lower() == tl:
                    c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + 0.50, 4)
                    c["_trending_canon"] = True
                    n_canon += 1
                    break
        else:
            _yr = row.get("year")
            try:
                _yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
            except (TypeError, ValueError):
                _yr_int = None
            new_rec = {
                "movie": title,
                "language": str(row.get("original_language") or ""),
                "year": _yr_int,
                "popularity": float(row.get("popularity") or 0.0),
                "score": float(row.get("score") or 0.0),
                "synopsis": str(row.get("overview") or ""),
                "poster_path": str(row.get("poster_path") or ""),
                "ranking_score": 0.95,
                "retrieval_score": 0.5,
                "genres": str(row.get("genres") or ""),
                "vote_count": int(row.get("vote_count") or 0),
                "director": str(row.get("director") or ""),
                "media_kind": mk,
                "_trending_canon": True,
            }
            filtered.append(new_rec)
            already_titles.add(tl)
            n_canon += 1
        if n_canon >= 30:
            break
    return n_canon


# ---------------------------------------------------------------------------
# Quality bias — TMDB weighted `score` blend khi pool đã thu hẹp bởi language
# filter. Giúp ưu tiên Parasite/Oldboy/Memories of Murder hơn Twelve/Echoes
# trong cùng iso_langs=ko.
# ---------------------------------------------------------------------------
def blend_quality_score(candidates: List[Dict[str, Any]], *, weight: float = 0.1) -> None:
    """Quality bias = 0.65 × normalized_score + 0.35 × log_votes_factor.

    Improvement: kết hợp cả vote_count để reward critically-acclaimed films
    (Memories of Murder, Oldboy có 4-9k votes vs deep cuts có 50-100 votes).
    log_votes_factor = log(votes+1)/log(10000) → clamped 0..1 — 10000 votes = 1.0.
    """
    if weight <= 0 or not candidates:
        return
    import math
    for c in candidates:
        s = c.get("score")
        try:
            ns = max(0.0, min(1.0, float(s) / 100.0)) if s is not None else 0.5
        except (TypeError, ValueError):
            ns = 0.5
        v = c.get("vote_count")
        try:
            v_int = int(v) if v is not None else 0
        except (TypeError, ValueError):
            v_int = 0
        # log(1)/log(10000)=0, log(10001)/log(10000)~1.0
        nv = math.log(max(v_int, 0) + 1) / math.log(10000)
        nv = max(0.0, min(1.0, nv))
        qs = 0.65 * ns + 0.35 * nv
        c["quality_score"] = round(qs, 4)
        base = float(c.get("ranking_score", 0.5) or 0.5)
        c["ranking_score"] = round((1.0 - weight) * base + weight * qs, 4)


def compute_watchability_score(c: Dict[str, Any], current_year: int) -> float:
    """R46-B — Composite Watchability Score in [0, 1].

    W = 0.40 × Q + 0.25 × P + 0.20 × F + 0.15 × A

      Q (Quality)    = vote_average × log_sat(vote_count, 50000)
      P (Popularity) = log_sat(tmdb_popularity, 200)
      F (Freshness)  = 1 / (1 + age_years / 8)  — half-life ~8 years
      A (Audience completion proxy) = (1-slow_burn)×0.5 + popcorn×0.3
                                      + (1 - intel_density×0.5)×0.2

    Uses existing aug_axes (popcorn/slow_burn/intellectual_density from R40-C).
    Profile-agnostic — measures GLOBAL watch quality, NOT personalized.
    """
    import math
    # vote_average comes as 0-10 from TMDB; some upstream callers normalize to
    # 0-100 in "score" field — both supported.
    va = c.get("vote_average")
    if va is None:
        sc = c.get("score")
        try:
            va_f = float(sc) / 10.0 if sc is not None else 0.0
        except (TypeError, ValueError):
            va_f = 0.0
    else:
        try:
            va_f = float(va)
        except (TypeError, ValueError):
            va_f = 0.0
    if va_f > 10.0:
        va_f = va_f / 10.0  # safety: handle 0-100 inputs
    va_f = max(0.0, min(10.0, va_f)) / 10.0  # → [0, 1]

    try:
        vc = max(0, int(c.get("vote_count") or 0))
    except (TypeError, ValueError):
        vc = 0
    try:
        pop = max(0.0, float(c.get("popularity") or 0.0))
    except (TypeError, ValueError):
        pop = 0.0

    yr_raw = c.get("year") or c.get("release_year")
    try:
        yr = int(yr_raw) if yr_raw is not None else current_year
    except (TypeError, ValueError):
        yr = current_year
    age = max(0, current_year - yr)

    aug_axes = c.get("aug_axes") or {}
    if not isinstance(aug_axes, dict):
        aug_axes = {}
    try:
        pcn = float(aug_axes.get("popcorn") or 0.5)
        slb = float(aug_axes.get("slow_burn") or 0.5)
        ind = float(aug_axes.get("intellectual_density") or 0.5)
    except (TypeError, ValueError):
        pcn, slb, ind = 0.5, 0.5, 0.5
    pcn = max(0.0, min(1.0, pcn))
    slb = max(0.0, min(1.0, slb))
    ind = max(0.0, min(1.0, ind))

    Q = va_f * min(1.0, math.log10(vc + 1) / math.log10(50000)) if vc > 0 else va_f * 0.0
    P = min(1.0, math.log10(pop + 1) / math.log10(200)) if pop > 0 else 0.0
    F = 1.0 / (1.0 + age / 8.0)
    A = (1.0 - slb) * 0.5 + pcn * 0.3 + (1.0 - ind * 0.5) * 0.2

    w = 0.40 * Q + 0.25 * P + 0.20 * F + 0.15 * A
    return round(max(0.0, min(1.0, w)), 4)


# ---------------------------------------------------------------------------
# Round 25-B — Ambiguous Query HyDE-Lite Rewriting.
# Query ≤3 token hoặc match patterns ("phim hay", "có gì xem") → generate 2
# hypothetical expansions grounded vào profile + trending → average embedding
# cho FAISS retrieve. PBR (arxiv 2510.08935) + HyDE (arxiv 2212.10496) lite.
# ---------------------------------------------------------------------------
_AMBIGUOUS_PATTERNS: List[re.Pattern] = [
    re.compile(r"^\s*phim\s*(hay|nào|gì|chill|cuối\s*tuần|tối\s*nay|hôm\s*nay)?\s*[?]?\s*$", re.I),
    re.compile(r"^\s*có\s*(gì|phim\s*gì)\s*(xem|hay)?\s*[?]?\s*$", re.I),
    re.compile(r"^\s*gợi\s*ý\s*(cho\s*tôi\s*)?(phim|movie|something)?\s*[?]?\s*$", re.I),
    re.compile(r"^\s*tôi\s*(muốn|cần)\s*xem\s*phim\s*$", re.I),
    re.compile(r"^\s*tối\s*nay\s*xem\s*(gì|phim\s*gì)\s*[?]?\s*$", re.I),
    re.compile(r"^\s*recommend\s*(me|a|some)?\s*(movie|movies|something)?\s*[?]?\s*$", re.I),
    re.compile(r"^\s*what\s*(should\s*i|to)\s*watch\s*[?]?\s*$", re.I),
    re.compile(r"^\s*surprise\s*me\s*[?!]?\s*$", re.I),
    re.compile(r"^\s*phim\s*ạ?\s*[?]?\s*$", re.I),
    re.compile(r"^\s*movie\s*[?]?\s*$", re.I),
]
_MIN_QUERY_TOKENS_FOR_DIRECT = 4

# In-memory cache {(user_id, sha8(query)): (expansions, ts)}, TTL 1h, cap 200.
_AMBIGUOUS_EXPAND_CACHE: Dict[Tuple[str, str], Tuple[List[str], float]] = {}
_AMBIGUOUS_CACHE_TTL = 3600.0


def _is_ambiguous_query(query: str) -> bool:
    """Round 25-B — detect vague queries needing HyDE expansion.

    Order of authority:
    1. Pattern match — explicit ambiguous phrases ALWAYS ambiguous (regardless token count).
    2. Token count ≤2 → ambiguous (too short to have meaningful signal).
    3. Else → specific enough, skip rewrite.

    Generic — không hard-code response per query.
    """
    q = (query or "").strip()
    if not q:
        return False
    for pat in _AMBIGUOUS_PATTERNS:
        if pat.search(q):
            return True
    tokens = re.findall(r"\w+", q, re.UNICODE)
    if len(tokens) <= 2:
        return True
    return False


def _get_trending_titles_flat(max_n: int = 20) -> List[str]:
    """Flatten `_TRENDING_CANON_2024` across languages for HyDE variant B grounding."""
    out: List[str] = []
    try:
        for _iso, frozen in _TRENDING_CANON_2024.items():
            for t in frozen:
                # frozen entries already lowercased — titlecase cho prompt readability
                out.append(str(t).title())
                if len(out) >= max_n:
                    return out
    except NameError:
        pass
    return out


def _expand_ambiguous_query(
    query: str,
    profile: Optional[Dict[str, Any]],
    trending_titles: List[str],
    *,
    user_id: Optional[str] = None,
) -> List[str]:
    """Round 25-B — HyDE-lite: 2 hypothetical query expansions.

    Variant A: grounded vào profile reference_films + mood_pref.
    Variant B: grounded vào trending + genre balance.

    Cached 1h per (user_id, query). Fallback template nếu LLM fail.
    Generic — không curate per-query.
    """
    cache_key = (
        str(user_id or "").strip(),
        hashlib.sha256((query or "").encode("utf-8")).hexdigest()[:8],
    )
    now = time.time()
    cached = _AMBIGUOUS_EXPAND_CACHE.get(cache_key)
    if cached and (now - cached[1]) < _AMBIGUOUS_CACHE_TTL:
        return cached[0]

    ref_films = (profile or {}).get("reference_films") or []
    mood_pref = (profile or {}).get("mood_pref") or []
    if isinstance(mood_pref, str):
        mood_pref = [mood_pref]
    liked_genres = (profile or {}).get("liked_genres") or []

    ref_text = ", ".join(str(r) for r in ref_films[:5]) if ref_films else "(none)"
    mood_text = ", ".join(str(m) for m in mood_pref[:3]) if mood_pref else "(none)"
    genre_text = ", ".join(str(g) for g in liked_genres[:3]) if liked_genres else "(none)"
    trend_text = ", ".join(trending_titles[:10]) if trending_titles else "(none)"

    prompt = (
        f"User vague query: \"{query}\". Generate exactly 2 hypothetical movie "
        f"search queries the user might mean. Return JSON "
        f"{{\"expansions\": [\"variant A\", \"variant B\"]}}.\n"
        f"- Variant A (TASTE): grounded in user's taste. Reference films: {ref_text}; "
        f"mood: {mood_text}; liked genres: {genre_text}. 6-12 EN words.\n"
        f"- Variant B (TRENDING): grounded in current trending. Trending: {trend_text}. "
        f"6-12 EN words mixing 1-2 trending titles with genre/mood.\n"
        f"Each expansion describes genre+mood+narrative archetype. Output JSON only."
    )

    raw = ""
    try:
        from backend.conversational_search import _call_llm
        raw = _call_llm(prompt, "ambiguous_expand", timeout=3.0, max_tokens=200)
    except Exception as e:
        log.warning("R25-B LLM call fail: %s", e)

    expansions: List[str] = []
    if raw:
        try:
            from backend.generative_recommendation import _parse_json_from_text
            parsed = _parse_json_from_text(raw)
            if isinstance(parsed, dict):
                exps = parsed.get("expansions")
                if isinstance(exps, list):
                    for e in exps:
                        s = str(e or "").strip().strip("\"'")
                        if s and 5 <= len(s) <= 200:
                            expansions.append(s)
                        if len(expansions) >= 2:
                            break
        except Exception as e:
            log.warning("R25-B JSON parse fail: %s", e)

    # Fallback template nếu LLM unavailable hoặc parse fail
    if len(expansions) < 2:
        if ref_films:
            expansions.append(
                f"movie similar to {ref_films[0]} engaging evening entertainment"
            )
        if trending_titles:
            trend_pair = " ".join(trending_titles[:2])
            expansions.append(
                f"recent popular movie like {trend_pair} acclaimed mainstream"
            )
        while len(expansions) < 2:
            expansions.append("engaging movie evening entertainment popular")
    expansions = expansions[:2]

    _AMBIGUOUS_EXPAND_CACHE[cache_key] = (expansions, now)
    if len(_AMBIGUOUS_EXPAND_CACHE) > 200:
        items = sorted(_AMBIGUOUS_EXPAND_CACHE.items(), key=lambda kv: kv[1][1])
        for k, _ in items[:50]:
            _AMBIGUOUS_EXPAND_CACHE.pop(k, None)
    return expansions


def _average_embeddings(texts: List[str], embedder: Any) -> Optional[np.ndarray]:
    """Embed each text, L2-normalize, return mean vector (normalized)."""
    if not texts:
        return None
    vecs: List[np.ndarray] = []
    for t in texts:
        try:
            v = np.asarray(embedder.embed_query(t), dtype=np.float64)
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                v = v / n
            vecs.append(v)
        except Exception as e:
            log.warning("R25-B embed fail (text=%r): %s", t[:50], e)
    if not vecs:
        return None
    mean = np.mean(np.stack(vecs), axis=0)
    n = float(np.linalg.norm(mean))
    if n > 1e-12:
        mean = mean / n
    return mean


# ---------------------------------------------------------------------------
# Round 26-A — Reference-Films FAISS Expansion.
# Broaden recall qua FAISS lookup từ profile.reference_films. Generic — áp dụng
# cho mọi user có ≥2 reference_films, không curate per-genre.
# ---------------------------------------------------------------------------
def _expand_via_reference_films(
    profile: Optional[Dict[str, Any]],
    *,
    embeddings: Any,
    vector_db: Any,
    movies_df: Any,
    base_pool: List[Dict[str, Any]],
    top_k_per_ref: int = 50,
    max_refs: int = 6,
    max_inject: int = 25,
    social_refs: Optional[List[Tuple[str, float]]] = None,
    social_discount: float = 0.5,
    iso_langs: Optional[List[str]] = None,
    exclude_kinds: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Mutate base_pool in-place: inject ref-similar candidates + boost overlaps.

    Áp dụng HYDRA black-box personalization (arxiv 2406.02888) +
    TransAct V2 lifelong sequence pattern: history films làm anchor cho retrieval.

    Round 26-D: `social_refs` (related users' top films) optionally augment
    refs list với discount factor để inject collab signal.

    Returns trace info {refs, injected, overlap_boosted, social_added}.
    """
    info = {"refs": 0, "injected": 0, "overlap_boosted": 0, "social_added": 0, "iso_filtered": 0}
    if not profile:
        return info
    own_refs = [str(r).strip() for r in (profile.get("reference_films") or []) if str(r).strip()]
    # Build weighted ref list: own_refs full weight 1.0; social_refs discount.
    # Format: List[Tuple[title, weight_multiplier]]
    weighted_refs: List[Tuple[str, float]] = [(r, 1.0) for r in own_refs[:max_refs]]
    if social_refs:
        own_set = {r.lower() for r in own_refs}
        added = 0
        for t, sw in social_refs:
            tl = str(t).strip()
            if not tl or tl.lower() in own_set:
                continue
            weighted_refs.append((tl, max(0.0, min(1.0, float(sw))) * social_discount))
            added += 1
            if added >= 4:  # cap social additions
                break
        info["social_added"] = added
    if len(weighted_refs) < 2:
        return info
    refs = weighted_refs[: max_refs + info["social_added"]]
    info["refs"] = len(refs)

    # Build base lookup + exclusions
    base_by_title: Dict[str, Dict[str, Any]] = {}
    for c in base_pool:
        t = str(c.get("movie") or "").strip().lower()
        if t and t not in base_by_title:
            base_by_title[t] = c
    excluded_titles = {r[0].lower() for r in refs}  # don't re-suggest ref films themselves

    # Build df lookups ONCE (avoid per-candidate dict rebuilds)
    g_map: Dict[str, str] = {}
    v_map: Dict[str, Any] = {}
    d_map: Dict[str, str] = {}
    k_map: Dict[str, str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        titles = movies_df["title"].astype(str)
        if "genres" in movies_df.columns:
            g_map = dict(zip(titles, movies_df["genres"].astype(str)))
        if "vote_count" in movies_df.columns:
            v_map = dict(zip(titles, movies_df["vote_count"]))
        if "director" in movies_df.columns:
            d_map = dict(zip(titles, movies_df["director"].astype(str)))
        if "media_kind" in movies_df.columns:
            k_map = dict(zip(titles, movies_df["media_kind"].astype(str)))

    # Per-ref FAISS lookup → aggregate weighted hits.
    # R27 patch — respect iso_langs filter: nếu user query specified country
    # (vd "Trung Quốc"), KHÔNG inject Hollywood/Korean neighbors của Hollywood
    # reference films. Maintain query country intent.
    iso_set = {str(x).lower() for x in (iso_langs or []) if str(x).strip()}
    exclude_kinds_set = {str(x).lower() for x in (exclude_kinds or []) if str(x).strip()}
    aggregated: Dict[str, Dict[str, Any]] = {}
    for rank_ref, (ref_title, ref_multiplier) in enumerate(refs):
        try:
            vec = embeddings.embed_query(ref_title)
            docs_scored = vector_db.similarity_search_with_score_by_vector(
                vec, k=top_k_per_ref,
            )
        except Exception as e:
            log.warning("R26-A FAISS lookup fail (ref=%r): %s", ref_title, e)
            continue
        for rank_in, (doc, dist) in enumerate(docs_scored):
            m = doc.metadata or {}
            title = str(m.get("movie") or "").strip()
            if not title:
                continue
            tl = title.lower()
            if tl in excluded_titles:
                continue
            # R27 — iso_lang filter: skip injected candidates không thuộc iso
            # query yêu cầu (giữ "Trung Quốc" → chỉ inject Chinese films).
            if iso_set:
                cand_lang = str(m.get("language") or "").strip().lower()
                if cand_lang and cand_lang not in iso_set:
                    info["iso_filtered"] += 1
                    continue
            # weight: per-ref inverse * FAISS rank inverse * ref_multiplier
            # (R26-D: social refs có multiplier discount thấp hơn)
            w = (1.0 / (rank_ref + 1)) * (1.0 / (rank_in + 1)) * float(ref_multiplier)
            entry = aggregated.setdefault(tl, {
                "weight": 0.0, "ref_hits": 0, "doc": doc, "dist": dist,
            })
            entry["weight"] += w
            entry["ref_hits"] += 1

    # Inject sorted by weight desc
    inj_sorted = sorted(aggregated.items(), key=lambda kv: -kv[1]["weight"])
    n_inj = 0
    n_overlap = 0
    for tl, entry in inj_sorted:
        weight = entry["weight"]
        ref_hits = entry["ref_hits"]
        if tl in base_by_title:
            # Boost existing — bonus capped 0.20
            bonus = min(0.20, 0.10 * weight)
            cand = base_by_title[tl]
            try:
                cand["ranking_score"] = round(
                    float(cand.get("ranking_score") or 0.0) + bonus, 4
                )
            except (TypeError, ValueError):
                pass
            cand["_from_ref_overlap"] = ref_hits
            if ref_hits >= 2:
                n_overlap += 1
        else:
            if n_inj >= max_inject:
                continue
            doc = entry["doc"]
            dist = entry["dist"]
            m = doc.metadata or {}
            try:
                sim = float(np.exp(-float(dist) / 2.0))
            except Exception:
                sim = 0.5
            ref_bonus = min(0.10, 0.04 * weight)
            new_cand: Dict[str, Any] = {
                "movie": m.get("movie") or "",
                "language": m.get("language") or "",
                "year": m.get("year"),
                "popularity": m.get("popularity"),
                "score": m.get("score"),
                "synopsis": m.get("synopsis"),
                "poster_path": m.get("poster_path"),
                "ranking_score": round(sim + ref_bonus, 4),
                "retrieval_score": round(sim, 4),
                "_doc_text": doc.page_content,
                "from_ref": True,
                "_from_ref_overlap": ref_hits,
            }
            title = new_cand["movie"]
            g = g_map.get(title, "")
            if g and g.strip().lower() != "nan":
                new_cand["genres"] = g
            v = v_map.get(title)
            try:
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    new_cand["vote_count"] = int(v)
                else:
                    new_cand["vote_count"] = 0
            except (TypeError, ValueError):
                new_cand["vote_count"] = 0
            d = d_map.get(title, "")
            if d and d.strip().lower() != "nan":
                new_cand["director"] = d
            k = k_map.get(title, "")
            if k and k.strip().lower() != "nan":
                new_cand["media_kind"] = k.strip().lower()
            base_pool.append(new_cand)
            n_inj += 1
            if ref_hits >= 2:
                n_overlap += 1

    info["injected"] = n_inj
    info["overlap_boosted"] = n_overlap
    return info


# ---------------------------------------------------------------------------
# R38-C — User-history candidate retrieval via taste vector.
# ---------------------------------------------------------------------------
def _expand_via_user_taste(
    user_id: Optional[str],
    *,
    embeddings: Any,
    vector_db: Any,
    movies_df: Any,
    base_pool: List[Dict[str, Any]],
    top_k: int = 1000,
    max_inject: int = 150,
    iso_langs: Optional[List[str]] = None,
    exclude_kinds: Optional[List[str]] = None,
    boost_overlap: float = 0.08,
    inject_scale: float = 0.55,
) -> Dict[str, int]:
    """Parallel retrieval source: FAISS top-k against averaged user-taste vector.

    Boost candidates already in pool whose vec aligns với taste; inject
    new candidates (capped at `max_inject`) at moderate ranking_score so they
    don't trample query relevance. Cross-language friendly because taste vec
    is built from titles user ACTUALLY rated highly.
    """
    info = {
        "taste_vec_ok": False, "injected": 0, "boosted": 0, "iso_filtered": 0,
    }
    if not user_id:
        return info
    try:
        from backend.user_taste_vector import get_cached_taste_vector
        from backend.user_behavior_store import store as _bstore_ut
        taste_vec = get_cached_taste_vector(user_id, embeddings, _bstore_ut)
    except Exception as e:
        log.warning("v2 user_taste vec fetch fail: %s", e)
        return info
    if taste_vec is None:
        return info
    info["taste_vec_ok"] = True

    try:
        tvec_list = taste_vec.tolist() if hasattr(taste_vec, "tolist") else list(taste_vec)
        docs_scored = vector_db.similarity_search_with_score_by_vector(
            tvec_list, k=int(top_k),
        )
    except Exception as e:
        log.warning("v2 user_taste faiss fail: %s", e)
        return info

    iso_set = {str(x).lower() for x in (iso_langs or []) if str(x).strip()}
    exclude_kinds_set = {str(x).lower() for x in (exclude_kinds or []) if str(x).strip()}
    pool_by_title: Dict[str, Dict[str, Any]] = {}
    for c in base_pool:
        tl = str(c.get("movie") or "").strip().lower()
        if tl and tl not in pool_by_title:
            pool_by_title[tl] = c

    # Pre-build df lookups
    g_map: Dict[str, str] = {}
    v_map: Dict[str, Any] = {}
    k_map: Dict[str, str] = {}
    if movies_df is not None and "title" in movies_df.columns:
        titles = movies_df["title"].astype(str)
        if "genres" in movies_df.columns:
            g_map = dict(zip(titles, movies_df["genres"].astype(str)))
        if "vote_count" in movies_df.columns:
            v_map = dict(zip(titles, movies_df["vote_count"]))
        if "media_kind" in movies_df.columns:
            k_map = dict(zip(titles, movies_df["media_kind"].astype(str)))

    injected = 0
    boosted = 0
    for doc, dist in docs_scored:
        m = doc.metadata or {}
        title = str(m.get("movie") or "").strip()
        tl = title.lower()
        if not title:
            continue
        try:
            sim = float(np.exp(-float(dist) / 2.0))
        except Exception:
            sim = 0.5
        if tl in pool_by_title:
            c = pool_by_title[tl]
            cur = float(c.get("ranking_score") or 0.0)
            c["ranking_score"] = round(min(0.9999, cur + boost_overlap * sim), 4)
            c["_taste_boost"] = round(sim, 4)
            # R53-A — also propagate `_taste_similarity` to BOOSTED candidates
            # so the downstream user_anchor_score stage (which reads this field
            # with a 0.30 noise floor) can lift the broader pool, not just the
            # narrow set of injected candidates. Audit found touched:1 because
            # boosted candidates were invisible to user_anchor_score.
            c["_taste_similarity"] = round(sim, 4)
            boosted += 1
            continue
        if injected >= max_inject:
            continue
        cand_lang = str(m.get("language") or "").lower()
        if iso_set and cand_lang and cand_lang not in iso_set:
            info["iso_filtered"] += 1
            continue
        kind = (k_map.get(title) or "").strip().lower()
        if exclude_kinds_set and kind and kind in exclude_kinds_set:
            continue
        new_cand: Dict[str, Any] = {
            "movie": title,
            "language": cand_lang,
            "year": m.get("year"),
            "popularity": m.get("popularity"),
            "score": m.get("score"),
            "synopsis": m.get("synopsis"),
            "poster_path": m.get("poster_path"),
            "ranking_score": round(sim * float(inject_scale), 4),
            "retrieval_score": round(sim, 4),
            "_doc_text": getattr(doc, "page_content", ""),
            "_user_taste_injected": True,
            "_taste_similarity": round(sim, 4),
        }
        g = g_map.get(title, "")
        if g and g.strip().lower() != "nan":
            new_cand["genres"] = g
        v = v_map.get(title)
        try:
            new_cand["vote_count"] = int(v) if v is not None else 0
        except (TypeError, ValueError):
            new_cand["vote_count"] = 0
        if kind:
            new_cand["media_kind"] = kind
        base_pool.append(new_cand)
        pool_by_title[tl] = new_cand
        injected += 1

    info["injected"] = injected
    info["boosted"] = boosted
    return info


# ---------------------------------------------------------------------------
# CF blend — LightGCN user×item cosine into final ranking.
# ---------------------------------------------------------------------------
def blend_cf_score(
    candidates: List[Dict[str, Any]],
    *,
    user_id: Optional[str],
    weight: float = 0.35,
) -> None:
    """In-place: candidates[i]['ranking_score'] = (1-w)*base + w*cf."""
    if not user_id or not candidates or weight <= 0:
        return
    try:
        from backend.cf_model import get_cf
    except Exception as e:
        log.warning("cf_model import fail: %s", e)
        return
    cf = get_cf()
    if not cf.available() or not cf.has_user(user_id):
        return
    titles = [c.get("movie", "") for c in candidates]
    sc = cf.score(user_id, titles)
    for c in candidates:
        base = float(c.get("ranking_score", 0.5) or 0.5)
        cfs = float(sc.get(c.get("movie", ""), 0.0))
        c["cf_score"] = round(cfs, 4)
        c["ranking_score"] = round((1.0 - weight) * base + weight * cfs, 4)


# ---------------------------------------------------------------------------
# MMR diversity — picks top-K from a small pool. O(K * pool).
# ---------------------------------------------------------------------------
# Round 12 — Franchise detection heuristic. Avoid Star Trek + Star Trek Into
# Darkness + Star Trek Beyond chiếm 3/5 slot. Lấy 2 content tokens (loại
# stopwords + sequel markers) làm key. "Star Trek Into Darkness" → "star trek".
_FRANCHISE_STOPWORDS = {"the", "a", "an", "of", "and"}
_FRANCHISE_SEQ_MARKERS = {
    "part", "ii", "iii", "iv", "v", "vi", "vii", "viii",
    "2", "3", "4", "5", "6", "7", "8", "9", "vol", "vols",
    "episode", "chapter", "returns", "rises", "begins", "reloaded",
    "revolutions", "darkness", "beyond", "forever",
    "one", "two", "three", "four", "five", "six", "seven",
    "first", "second", "third", "fourth", "final",
}


def _franchise_key(title: str) -> str:
    """Trả về franchise key (2 content tokens) hoặc 1-token fallback.

    Examples:
      'Star Trek Into Darkness' → 'star trek'
      'Star Trek Beyond' → 'star trek'
      'Mission: Impossible - Fallout' → 'mission impossible'
      'The Dark Knight Rises' → 'dark knight'
      'Avatar' → 'avatar'
      'Dune: Part Two' → 'dune'
    """
    if not title:
        return ""
    t = re.sub(r"[:\-]", " ", str(title).lower())
    tokens = [w for w in re.findall(r"\w+", t)
              if w and w not in _FRANCHISE_STOPWORDS and w not in _FRANCHISE_SEQ_MARKERS]
    if not tokens:
        return ""
    return " ".join(tokens[:2]) if len(tokens) >= 2 else tokens[0]


# Round 16 Phase 2 — Archetype style mapping. Mỗi archetype tương ứng với set
# style tokens xuất hiện trong `aug_style` của candidate. Match → bonus nhỏ
# ở MMR (không đè query relevance, chỉ phá tie cùng score).
_ARCHETYPE_PREFERRED_STYLES: Dict[str, frozenset] = {
    "prestige_thriller": frozenset({
        "auteur", "slow-burn", "minimalist", "contemplative", "naturalistic",
        "art-house", "psychological", "non-linear", "neo-noir",
    }),
    "prestige_drama": frozenset({
        "auteur", "slow-burn", "minimalist", "contemplative", "naturalistic",
        "art-house", "lyrical", "intimate", "character-driven",
    }),
    "mixed_eclectic": frozenset({
        # mixed taste — boost cả art-house lẫn smartfun, slightly cerebral lean
        "auteur", "slow-burn", "lyrical", "stylized", "non-linear",
    }),
    "popcorn_genre": frozenset({
        # popcorn user → boost crowd-pleaser/blockbuster/wholesome
        "blockbuster", "spectacle", "crowd-pleaser", "wholesome", "fun",
        "playful", "kinetic", "action-packed", "high-energy",
    }),
}


def _archetype_style_set(profile: Optional[Dict[str, Any]]) -> frozenset:
    """Resolve archetype → preferred style token set, empty nếu unknown."""
    if not isinstance(profile, dict):
        return frozenset()
    flat = profile.get("llm_profile") if isinstance(profile.get("llm_profile"), dict) else profile
    if not isinstance(flat, dict):
        return frozenset()
    archetype = str(flat.get("archetype_class") or "").strip().lower()
    return _ARCHETYPE_PREFERRED_STYLES.get(archetype, frozenset())


def attach_archetype_bonus(
    candidates: List[Dict[str, Any]],
    *,
    profile: Optional[Dict[str, Any]],
    movies_df: Any,
    bonus: float = 0.05,
) -> int:
    """Mutate `candidates` to add `_archetype_bonus` field based on aug_style match.

    Returns count of candidates that received bonus. No-op nếu archetype unknown
    hoặc bonus <= 0. Bonus nhỏ (default 0.05) để không đè ranking_score query —
    chỉ tie-break giữa các candidate cùng-class.
    """
    if not candidates or bonus <= 0 or movies_df is None or "aug_style" not in movies_df.columns:
        return 0
    style_set = _archetype_style_set(profile)
    if not style_set:
        return 0
    title_to_style: Dict[str, str] = dict(zip(
        movies_df["title"].astype(str), movies_df["aug_style"].astype(str)
    ))
    n = 0
    for c in candidates:
        title = str(c.get("movie") or "").strip()
        if not title:
            continue
        styles_str = title_to_style.get(title, "").lower()
        if not styles_str:
            continue
        # token-level match (aug_style là space/comma-separated tokens)
        toks = set(re.findall(r"[a-z][a-z\-]+", styles_str))
        if toks & style_set:
            c["_archetype_bonus"] = round(float(bonus), 4)
            n += 1
    return n


def _calibrate_ranking_scores(
    final: List[Dict[str, Any]],
    raw_rank_of: Dict[int, int],
    *,
    trace: Optional[Dict[str, Any]] = None,
) -> None:
    """Round 28-E — rank-based linear calibration với raw tiebreak.

    In-place: ghi `rec["ranking_score"]` cho mọi rec trong final.

    Mục đích: spread mượt, gradient ~0.10 mỗi rank. Tránh cliff
    1.0→0.83→0.56 từ legacy clamp+rank-step formula chỉ áp dụng khi rs>1.0.

    Algorithm:
      1) base_top=0.97 (tránh false confidence 1.0)
      2) base_bot=0.65 (FIXED floor) — bottom film đã pass evidence gate
         + LLM rerank + reason grounding = "good match", không nên hiện
         như rejected (0.45). Floor 0.65 = clearly "good match" tier.
      3) base_bot ADAPTIVE LIFT: nếu raw spread tight (sigma/mu nhỏ),
         all candidates parity → lift base_bot thêm tới 0.75
         (tight = high consensus all-good, wide = clear winner-loser).
      4) gradient = (base_top - base_bot) / max(1, n-1) (~0.06-0.08)
      5) base_rank = base_top - rank * gradient (linear)
      6) raw tiebreak: ε = clip((raw - μ_raw)/σ_raw * 0.02, -0.025, +0.025)
      7) pop tiebreak: ≤0.003 cho high vote_count
      8) clamp [0.05, 0.99]

    Note: rank-based primary + raw tiebreak preserves user-readable smooth
    gradient mà vẫn giữ relative raw info. Outlier raw (như top-1 raw=1.5
    vs others 0.5) KHÔNG tạo cliff — base_rank đảm bảo uniform spread.
    """
    if not final:
        return
    n = len(final)
    raw_scores = [
        float(r.get("_raw_ranking_score") or 0.5) for r in final
    ]
    mu_raw = sum(raw_scores) / n
    if n >= 2:
        var = sum((x - mu_raw) ** 2 for x in raw_scores) / (n - 1)
        sigma_raw = max(math.sqrt(var), 0.01)
    else:
        sigma_raw = 0.01
    raw_top_val = max(raw_scores) if raw_scores else 0.5
    # Floor fixed 0.65 — bottom film đã pass mọi gate, là "good match" thực.
    # Lift floor lên tới 0.75 khi raw spread tight (all candidates parity).
    # Coefficient of variation = sigma/abs(mu) low → tight spread.
    _cv = sigma_raw / max(abs(mu_raw), 0.01)
    # _cv ≤ 0.10 → tight (lift 0.10); _cv ≥ 0.40 → wide (lift 0)
    _tight_lift = max(0.0, min(0.10, 0.10 * (0.40 - _cv) / 0.30))
    base_bot = 0.65 + _tight_lift
    base_top = 0.97
    gradient = (base_top - base_bot) / max(1, n - 1)
    # Use display position (idx in final[]) for monotonic ranking_score in
    # response. raw_rank_of may differ from display order after MMR reorder
    # (MMR reorders for diversity); user sees final[] order so calibrated
    # scores must descend with display position.
    for idx, rec in enumerate(final):
        base_rank = base_top - idx * gradient
        raw = float(rec.get("_raw_ranking_score") or 0.5)
        z = (raw - mu_raw) / sigma_raw
        raw_tiebreak = max(-0.025, min(0.025, z * 0.02))
        try:
            vc = int(rec.get("vote_count") or 0)
        except (TypeError, ValueError):
            vc = 0
        pop_tiebreak = min(0.003, math.log1p(max(vc, 0)) / 4000.0)
        calibrated = base_rank + raw_tiebreak + pop_tiebreak
        calibrated = max(0.05, min(0.99, calibrated))
        rec["ranking_score"] = round(calibrated, 4)
    if trace is not None:
        try:
            top1 = max(r.get("ranking_score", 0.0) for r in final)
            botn = min(r.get("ranking_score", 0.0) for r in final)
            trace["stages"].append(
                f"score_calibrated(formula:rank_linear_adaptive,n:{n},"
                f"top:{top1:.3f},bot:{botn:.3f},"
                f"raw_top:{raw_top_val:.2f},base_bot:{base_bot:.2f})"
            )
        except Exception:
            pass


_DUAL_ASPECT_STRENGTH_COLS: Dict[str, str] = {
    "Action": "action_strength",
    "Romance": "romance_strength",
    "Crime": "crime_strength",
    "Thriller": "thriller_strength",
    "Horror": "horror_strength",
    "Comedy": "comedy_strength",
    "Drama": "drama_strength",
    "Sci-Fi": "scifi_strength",
    "Science Fiction": "scifi_strength",
}


# Genre keyword sets for aspect demote. Lowercase substring match.
_ASPECT_GENRE_KEYWORDS: Dict[str, List[str]] = {
    # R35-A2 strict: KHÔNG include "adventure" — Adventure tag xuất hiện trên
    # family/fantasy films không phải action thật (vd Legend of the Demon Cat
    # genres "Fantasy Adventure Family"). Hero/HOFD/Reign tất cả có "action"
    # tag rõ ràng nên không cần adventure proxy.
    "Action":   ["action", "war", "martial arts"],
    "Romance":  ["romance", "love"],
    "Crime":    ["crime"],
    "Thriller": ["thriller"],
    "Horror":   ["horror"],
    "Comedy":   ["comedy"],
    "Drama":    ["drama"],
    "Sci-Fi":           ["science fiction", "sci-fi", "scifi"],
    "Science Fiction":  ["science fiction", "sci-fi", "scifi"],
}


def apply_genre_aware_aspect_demote(
    final: List[Dict[str, Any]],
    intent: Optional[Dict[str, Any]] = None,
    *,
    strength_threshold: float = 0.45,
    demote_factor: float = 0.50,
    primary_genre: Optional[str] = None,
    filtered_pool: Optional[List[Dict[str, Any]]] = None,
    swap_replacement: bool = True,
    max_swaps: int = 2,
    swap_rel_margin: float = 0.30,
    hm_gate: float = 0.55,
    hm_bonus_weight: float = 0.10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """R35-A2 + R37-C — Genre-aware asymmetric demote with HM-balanced bonus.

    R37-C consolidation: absorbs `apply_aspect_harmonic_mean_gate` (deleted).
    Cùng stage (post-MMR), cùng input (final top-K), cùng signal source
    (`*_strength` columns) → single function thay vì 2 stages liên tiếp.

    Phase B audit cho thấy catalog romance_strength bị under-tagged cho wuxia
    films (Reign of Assassins romance=0.152 dù film có romance subplot rõ ràng;
    TMDB chỉ tag "Action Adventure"). Một symmetric strength gate sẽ kill
    user-gold list. Asymmetric strategy:

    Cho hybrid query [Action + Romance + ...], chỉ demote items mà:
      - KHÔNG có `primary_genre` (default Action) trong genre tags
      - AND strength tương ứng < `strength_threshold`

    Tức là: chỉ catch films LACKING Action genre + có low action_strength
    (= films không-action thực sự). Bỏ qua Romance-axis check vì catalog
    romance tags bị thiếu cho wuxia.

    HM bonus (R37-C absorbed from harmonic_mean_gate):
      - HM = harmonic mean của *_strength values theo include_genres
      - Nếu HM ≥ hm_gate: ranking_score += hm_bonus_weight * HM
      - Soft additive — KHÔNG ảnh hưởng pass/demote decision (vẫn dựa
        primary genre tag + threshold). Reward balanced wuxia (Brotherhood
        HM=0.74, Dragon HM=0.73) trên unbalanced (Wolf Warrior 2 HM≈0.18).

    Test cases (`include_genres=[Action, Romance]`, threshold=0.45):
      Love is Not Blind  (Drama Romance Comedy, action=0.403)  → demoted ✓
      Us and Them        (Drama Romance, action=0.305)         → demoted ✓
      Hero               (Action..., romance=0.359)            → pass (has Action) ✓
      HOFD               (Action..., romance=0.248)            → pass (has Action) ✓
      Reign of Assassins (Action..., romance=0.152)            → pass (has Action) ✓
      Brotherhood        (Action Romance Drama, both)          → pass + HM boost ✓
      Wolf Warrior 2     (Action War, romance=0.115)           → pass (has Action) ✓
    """
    info: Dict[str, Any] = {
        "demoted": 0, "passed": 0, "threshold": strength_threshold,
        "demoted_titles": [], "primary_genre": primary_genre or "Action",
        "swapped": [],
        "hm_boosted": 0, "hm_below_gate": 0, "hm_gate": hm_gate,
        "hm_boosted_titles": [],
    }
    if not final or not intent:
        return final, info
    include_genres = list(
        intent.get("include_genres")
        or (intent.get("hard_filters") or {}).get("include_genres")
        or []
    )
    if len(include_genres) < 2:
        return final, info

    primary = primary_genre or "Action"
    if primary not in include_genres:
        return final, info

    primary_col = _DUAL_ASPECT_STRENGTH_COLS.get(primary)
    if not primary_col:
        return final, info
    primary_keywords = _ASPECT_GENRE_KEYWORDS.get(primary) or [primary.lower()]

    # R37-C: aspect cols for HM computation (all include_genres → strength cols)
    aspect_cols: List[str] = []
    for g in include_genres:
        col = _DUAL_ASPECT_STRENGTH_COLS.get(str(g))
        if col and col not in aspect_cols:
            aspect_cols.append(col)

    def _has_primary(c: Dict[str, Any]) -> bool:
        return any(kw in str(c.get("genres") or "").lower()
                   for kw in primary_keywords)

    def _strength(c: Dict[str, Any]) -> float:
        try:
            v = float(c.get(primary_col) or 0.0)
            return 0.0 if v != v else v
        except (TypeError, ValueError):
            return 0.0

    def _safe_float(v: Any) -> float:
        try:
            f = float(v) if v is not None else 0.0
            return 0.0 if f != f else f
        except (TypeError, ValueError):
            return 0.0

    def _harmonic_mean(vals: List[float]) -> float:
        if not vals:
            return 0.0
        denom = 0.0
        for v in vals:
            denom += 1.0 / max(1e-3, v)
        return len(vals) / denom

    # R37-C Pass 0: compute HM + soft bonus for balanced items (pre-demote)
    if len(aspect_cols) >= 2 and hm_bonus_weight > 0:
        for c in final:
            strengths = [_safe_float(c.get(col)) for col in aspect_cols]
            hm = _harmonic_mean(strengths)
            c["_aspect_hm"] = round(hm, 4)
            if hm >= hm_gate:
                try:
                    base = float(c.get("ranking_score") or 0.5)
                except (TypeError, ValueError):
                    base = 0.5
                bonus = hm_bonus_weight * hm
                c["ranking_score"] = round(min(0.9999, base + bonus), 4)
                c["_aspect_hm_action"] = "boosted"
                info["hm_boosted"] += 1
                info["hm_boosted_titles"].append(
                    str(c.get("movie") or c.get("title") or "")
                )
            else:
                c["_aspect_hm_action"] = "below_gate"
                info["hm_below_gate"] += 1

    # Pass 1: tag + demote
    demoted_indices: List[int] = []
    for i, c in enumerate(final):
        title = str(c.get("movie") or c.get("title") or "")
        if _has_primary(c) or _strength(c) >= strength_threshold:
            info["passed"] += 1
            c["_genre_aware_action"] = "passed"
        else:
            try:
                base = float(c.get("ranking_score") or 0.5)
            except (TypeError, ValueError):
                base = 0.5
            c["ranking_score"] = round(max(0.0, base * demote_factor), 4)
            c["_genre_aware_action"] = "demoted"
            c["_genre_aware_reason"] = (
                f"no_{primary}_tag(strength={_strength(c):.3f}<{strength_threshold:.2f})"
            )
            info["demoted"] += 1
            info["demoted_titles"].append(title)
            demoted_indices.append(i)

    # Pass 2: swap demoted items với replacement từ filtered pool nếu có
    if not swap_replacement or not filtered_pool or not demoted_indices:
        return final, info

    final_titles = {str(c.get("movie") or "").lower() for c in final}
    # Sort filtered desc by ranking_score, find replacements that pass gate
    sorted_pool = sorted(
        filtered_pool,
        key=lambda x: -float(x.get("ranking_score") or 0.0),
    )
    n_swaps = 0
    for idx in demoted_indices:
        if n_swaps >= max_swaps:
            break
        out_c = final[idx]
        out_score = float(out_c.get("ranking_score") or 0.0)
        replacement: Optional[Dict[str, Any]] = None
        for cand in sorted_pool:
            t = str(cand.get("movie") or "").lower()
            if not t or t in final_titles:
                continue
            if not (_has_primary(cand) or _strength(cand) >= strength_threshold):
                continue
            cand_score = float(cand.get("ranking_score") or 0.0)
            # Replacement phải đủ relevance (cho phép drop ranking nhẹ vì
            # demoted item đã *0.50, replacement KHÔNG cần beat pre-demote)
            if cand_score < out_score - swap_rel_margin:
                break  # sorted desc, no further candidate will qualify
            replacement = cand
            break
        if replacement is None:
            continue
        info["swapped"].append({
            "out": out_c.get("movie"),
            "in": replacement.get("movie"),
            "out_score": round(out_score, 3),
            "in_score": round(float(replacement.get("ranking_score") or 0.0), 3),
        })
        final[idx] = replacement
        final_titles.discard(str(out_c.get("movie") or "").lower())
        final_titles.add(str(replacement.get("movie") or "").lower())
        n_swaps += 1

    return final, info


def apply_dual_aspect_floor(
    final: List[Dict[str, Any]],
    filtered: List[Dict[str, Any]],
    intent: Optional[Dict[str, Any]] = None,
    *,
    floor: float = 0.30,
    rel_margin: float = 0.08,
    max_swaps: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """R33-B — Single-aspect leakage guard cho hybrid multi-aspect queries.

    Cho query Action + Romance, mỗi item trong top-K phải có min(strengths) ≥
    floor. Item single-aspect (e.g. Us and Them: action≈0.30, romance≈0.62 →
    min≈0.30 ngay biên) hoặc Hero (action≈0.85, romance≈0.18 → min≈0.18) bị
    mark.

    Swap với filtered pool: replacement có min(strengths) ≥ floor AND
    ranking_score ≥ swap_out_score − rel_margin. Cap max_swaps per call.

    Returns:
      (new_final_list, info_dict). info_dict chứa: marked, swapped, kept.
    """
    info: Dict[str, Any] = {"marked": [], "swapped": [], "kept_low": []}
    if not final or not intent:
        return final, info
    include_genres = list(intent.get("include_genres")
                         or (intent.get("hard_filters") or {}).get("include_genres")
                         or [])
    if len(include_genres) < 2:
        return final, info

    aspect_cols: List[str] = []
    for g in include_genres:
        col = _DUAL_ASPECT_STRENGTH_COLS.get(str(g))
        if col and col not in aspect_cols:
            aspect_cols.append(col)
    if len(aspect_cols) < 2:
        return final, info

    def _min_strength(c: Dict[str, Any]) -> float:
        vals: List[float] = []
        for col in aspect_cols:
            v = c.get(col)
            try:
                fv = float(v) if v is not None else 0.0
                if fv != fv:
                    fv = 0.0
            except (TypeError, ValueError):
                fv = 0.0
            vals.append(fv)
        return min(vals) if vals else 0.0

    n_swapped = 0
    new_final = list(final)
    final_titles = {str(c.get("movie") or "").lower() for c in new_final}
    # Sort filtered by ranking_score desc once
    sorted_filtered = sorted(
        filtered,
        key=lambda x: -float(x.get("ranking_score") or 0.0),
    )

    for idx, c in enumerate(list(new_final)):
        if n_swapped >= max_swaps:
            break
        cur_min = _min_strength(c)
        if cur_min >= floor:
            continue
        info["marked"].append({
            "title": c.get("movie"),
            "min_strength": round(cur_min, 3),
        })
        swap_out_score = float(c.get("ranking_score") or 0.0)
        replacement: Optional[Dict[str, Any]] = None
        for cand in sorted_filtered:
            t = str(cand.get("movie") or "").lower()
            if not t or t in final_titles:
                continue
            cand_min = _min_strength(cand)
            if cand_min < floor:
                continue
            cand_score = float(cand.get("ranking_score") or 0.0)
            if cand_score < swap_out_score - rel_margin:
                # ranking too low — won't help, break (sorted)
                break
            replacement = cand
            break
        if replacement is None:
            info["kept_low"].append(c.get("movie"))
            continue
        info["swapped"].append({
            "out": c.get("movie"),
            "in": replacement.get("movie"),
            "out_min": round(cur_min, 3),
            "in_min": round(_min_strength(replacement), 3),
            "rel_Δ": round(float(replacement.get("ranking_score") or 0.0) - swap_out_score, 3),
        })
        new_final[idx] = replacement
        final_titles.discard(str(c.get("movie") or "").lower())
        final_titles.add(str(replacement.get("movie") or "").lower())
        n_swapped += 1
    return new_final, info


def _pm2_swap_relevance_ok(
    swap_in_score: float,
    swap_out_score: float,
    *,
    margin: float = 0.05,
) -> bool:
    """R33-A — Gate PM-2 swap by relevance delta.

    Reject swap nếu swap_in kéo ranking_score xuống quá `margin`. Tránh case
    R32 swap Reign of Assassins (score 0.85) → Us and Them (score 0.71) chỉ
    để bù romance distribution. Relevance phải là hard gate, balancing chỉ
    là soft rerank trong tập đã đạt relevance.

    Args:
      swap_in_score: ranking_score của candidate dự định swap vào top-K.
      swap_out_score: ranking_score của candidate hiện đang ở top-K bị thay.
      margin: ngưỡng tổn thất relevance tối đa được phép (default 0.05).

    Returns:
      True nếu được phép swap (relevance loss ≤ margin); False nếu reject.
    """
    try:
        rel_delta = float(swap_in_score) - float(swap_out_score)
    except (TypeError, ValueError):
        return False
    return rel_delta >= -float(margin)


def dpp_pick(
    candidates: List[Dict[str, Any]],
    *,
    top_k: int,
    embedder: Any = None,
    movies_df: Any = None,
    lambda_relevance: float = 0.5,
    franchise_hard_limit: int = 1,
    subgenre_hard_cap: Optional[int] = None,
    finer_bucket_field: Optional[str] = None,
    finer_bucket_cap: int = 2,
    taste_quadrant_lambda: float = 0.0,
) -> List[Dict[str, Any]]:
    """Round 32-A — Determinantal Point Process diversification.

    Citation: Wilhelm 2018 RecSys "Practical Diversified Recommendations on
    YouTube with DPP". Production-proven: +10x diversity, -1% CTR vs MMR.

    Algorithm (greedy DPP, Wilhelm §3.2):
      1. Build kernel L_ii = q_i (relevance ∈ [0,1]),
                    L_ij = q_i · q_j · S(i,j) where S is BGE cosine.
      2. Iteratively pick item maximizing marginal `det(L_{S+i}) / det(L_S)`,
         which simplifies to: maximize q_i² · (1 - prev_similarity²) cumulative.
      3. Lambda_relevance interpolates: 0.0 = pure diversity, 1.0 = pure relevance.

    Embedding source: title + overview[:200] + aug_themes → BGE encode (cached
    per call). Fallback to mmr_pick if embedder unavailable.
    """
    if not candidates:
        return []
    # R39-C: subgenre hard cap (also propagate to MMR fallback)
    if subgenre_hard_cap is None:
        try:
            subgenre_hard_cap = int(os.getenv("V2_DPP_SUBGENRE_HARD_CAP") or "99")
        except ValueError:
            subgenre_hard_cap = 99
    subgenre_hard_cap = max(1, int(subgenre_hard_cap))
    if embedder is None:
        return mmr_pick(
            candidates, top_k=top_k, lambda_=lambda_relevance,
            subgenre_hard_cap=subgenre_hard_cap,
            finer_bucket_field=finer_bucket_field,
            finer_bucket_cap=finer_bucket_cap,
        )

    # Take pool, sort by ranking_score desc, cap at top_k*8 for compute
    pool = sorted(candidates, key=lambda x: -float(x.get("ranking_score", 0.0)))[
        : max(top_k * 8, 30)
    ]
    n = len(pool)
    if n <= top_k:
        return pool[:top_k]

    # Build text for embedding (compact, BGE 512 token cap → ~250 chars OK)
    # R45-C: include year in cache key so two films sharing a title get
    # distinct entries; doc cache is shared across requests and persists to
    # disk, so the BGE compute is paid once per movie ever.
    texts: List[str] = []
    cache_keys: List[str] = []
    for c in pool:
        t = str(c.get("movie") or c.get("title") or "")
        ov = str(c.get("synopsis") or c.get("overview") or "")[:200]
        themes = str(c.get("aug_themes") or "")[:80]
        texts.append(f"{t}. {ov}. {themes}")
        yr = str(c.get("year") or c.get("release_year") or "")
        cache_keys.append(f"{t}|{yr}")

    # R45-C: doc embedding cache lookup. Movies are stable identifiers so
    # cache hit rate approaches 100% after first traffic. Only cold candidates
    # go through embed_documents — saves ~2.5s on warm requests.
    try:
        from backend import embed_cache as _doc_ec
        _cache_hits = _doc_ec.doc_get_many(cache_keys)
    except Exception:
        _cache_hits = {}
    # Embed (cached one batch). BGE-base returns L2-normalized vectors.
    try:
        import numpy as _np
        miss_idx = [i for i, k in enumerate(cache_keys) if k not in _cache_hits]
        if miss_idx:
            miss_texts = [texts[i] for i in miss_idx]
            new_embs = embedder.embed_documents(miss_texts)
            new_map: Dict[str, List[float]] = {}
            for j, i in enumerate(miss_idx):
                v = list(new_embs[j]) if not isinstance(new_embs[j], list) else new_embs[j]
                new_map[cache_keys[i]] = v
            try:
                _doc_ec.doc_put_many(new_map)
            except Exception:
                pass
            _cache_hits.update(new_map)
        emb_arr = _np.asarray([_cache_hits[k] for k in cache_keys], dtype=_np.float32)
        # Ensure normalized
        _norms = _np.linalg.norm(emb_arr, axis=1, keepdims=True) + 1e-9
        emb_arr = emb_arr / _norms
        # Pairwise cosine = dot product (normalized)
        # Similarity scaled to [0, 1] via (cos+1)/2 — cos in [-1,1] for general embeddings,
        # but BGE typically [0.4, 0.9] so this works.
        sim_matrix = (emb_arr @ emb_arr.T + 1.0) / 2.0
    except Exception as e:
        log.warning("v2 dpp_pick embed fail (%s) — fallback MMR", e)
        return mmr_pick(
            candidates, top_k=top_k, lambda_=lambda_relevance,
            subgenre_hard_cap=subgenre_hard_cap,
        )

    # Relevance scores normalized to [0, 1]
    rels = [float(c.get("ranking_score", 0.0)) for c in pool]
    _rmax = max(rels) if rels else 1.0
    if _rmax > 0:
        rels_norm = [r / _rmax for r in rels]
    else:
        rels_norm = [1.0] * n

    # Greedy DPP selection. State = max_sim_with_selected per remaining item.
    selected: List[int] = []
    selected_set: set = set()
    franchise_count: Dict[str, int] = {}
    subgenre_count: Dict[str, int] = {}  # R39-C
    finer_count: Dict[str, int] = {}  # R44-A
    cap_hits = 0  # R39-C
    finer_cap_hits = 0  # R44-A
    # max_sim_state[i] = max cosine sim of item i với any item đã chọn.
    max_sim_state = [0.0] * n
    # R51-B — taste-quadrant SOFT penalty in DPP score. Decoupled from the
    # hard subgenre cap which counts visual_cluster; quadrant counts smartness×
    # emotion balance so even within the same subgenre (e.g., all romance) we
    # avoid 5 smart_emotional in a row when smart_popcorn / shallow_emotional
    # would broaden the user's experience. Default lambda = 0.0 → no effect.
    quadrant_count: Dict[str, int] = {}
    quadrant_per_item: List[str] = [_taste_quadrant(pool[i]) for i in range(n)] if taste_quadrant_lambda > 0.0 else []

    while len(selected) < top_k:
        best_i = -1
        best_score = -1e9
        for i in range(n):
            if i in selected_set:
                continue
            fkey = _franchise_key(pool[i].get("movie", ""))
            if fkey and franchise_count.get(fkey, 0) >= franchise_hard_limit:
                continue
            # R44-A: secondary finer-bucket cap
            if finer_bucket_field:
                fb_i = _finer_diversity_bucket(pool[i], finer_bucket_field)
                if fb_i and finer_count.get(fb_i, 0) >= finer_bucket_cap:
                    finer_cap_hits += 1
                    continue
            # R39-C: subgenre HARD CAP — R40-D uses visual cluster aggregator
            # so wuxia+action_romance+drama (all zh classic) cap together.
            sub_i = _cap_bucket(pool[i])
            if sub_i and subgenre_count.get(sub_i, 0) >= subgenre_hard_cap:
                cap_hits += 1
                continue
            # Marginal gain (Wilhelm 2018 §3.2 simplified):
            # score = lambda · rel² + (1-lambda) · (1 - max_sim_state²)
            rel_term = lambda_relevance * (rels_norm[i] ** 2)
            div_term = (1.0 - lambda_relevance) * (1.0 - max_sim_state[i] ** 2)
            score = rel_term + div_term
            # R51-B — quadrant SOFT penalty when lambda > 0
            if taste_quadrant_lambda > 0.0 and quadrant_per_item:
                _qi = quadrant_per_item[i]
                if _qi:
                    score -= taste_quadrant_lambda * float(quadrant_count.get(_qi, 0))
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            # franchise/subgenre quota exhausted — relax: pick highest remaining
            remaining = [i for i in range(n) if i not in selected_set]
            if not remaining:
                break
            best_i = max(remaining, key=lambda i: rels_norm[i])
        # R51-C — annotate diversity contribution per pick. max_sim_state[best_i]
        # reflects max cos-sim of this pick against any ALREADY-selected item
        # (state BEFORE current selection update). Contribution = 1 - max_sim
        # in [0,1] where 1.0 = no overlap with prior picks, 0.0 = duplicate.
        # First pick has all-zero state → contribution = 1.0. R50-B composite F
        # consumer (the "div" sub-score in F = rel+pers+div+watch+nov).
        try:
            _ms = float(max_sim_state[best_i])
        except (TypeError, ValueError):
            _ms = 0.0
        pool[best_i]["_diversity_contribution"] = round(max(0.0, 1.0 - _ms), 3)
        selected.append(best_i)
        selected_set.add(best_i)
        fk = _franchise_key(pool[best_i].get("movie", ""))
        if fk:
            franchise_count[fk] = franchise_count.get(fk, 0) + 1
        sub_chosen = _cap_bucket(pool[best_i])
        if sub_chosen:
            subgenre_count[sub_chosen] = subgenre_count.get(sub_chosen, 0) + 1
        # R44-A: bump finer counter
        if finer_bucket_field:
            fb_chosen = _finer_diversity_bucket(pool[best_i], finer_bucket_field)
            if fb_chosen:
                finer_count[fb_chosen] = finer_count.get(fb_chosen, 0) + 1
        # R51-B: bump quadrant counter
        if taste_quadrant_lambda > 0.0 and quadrant_per_item:
            _qchosen = quadrant_per_item[best_i]
            if _qchosen:
                quadrant_count[_qchosen] = quadrant_count.get(_qchosen, 0) + 1
        # Update max_sim_state for remaining items
        for j in range(n):
            if j not in selected_set:
                _s = sim_matrix[best_i, j]
                if _s > max_sim_state[j]:
                    max_sim_state[j] = float(_s)

    out = [pool[i] for i in selected]
    if out:
        out[-1]["_dpp_subgenre_cap_hits"] = cap_hits
        if finer_bucket_field:
            out[-1]["_dpp_finer_cap_hits"] = finer_cap_hits
        if taste_quadrant_lambda > 0.0:
            out[-1]["_dpp_quadrant_count"] = dict(quadrant_count)
    return out


def _period_bucket(c: Dict[str, Any]) -> str:
    """R38-E1: coarse period bucket (classic/modern/current) for diversity penalty."""
    y = c.get("year")
    try:
        yi = int(y) if y is not None else 0
    except (TypeError, ValueError):
        yi = 0
    if yi >= 2010:
        return "current"
    if yi >= 1980:
        return "modern"
    if yi > 0:
        return "classic"
    return ""


def _taste_quadrant(c: Dict[str, Any]) -> str:
    """R51-B — taste quadrant classifier on aug_axes.intellectual_density ×
    aug_axes.moral_complexity. Four buckets balance smart-vs-shallow against
    emotional-vs-popcorn so DPP can prevent top-5 collapsing to a single
    quadrant (e.g., all smart-emotional dramas when user has cerebral profile)
    even when subgenre cap and franchise cap have already been satisfied.

    moral_complexity is the emotion proxy reused from R49-A user_axis_vector
    where 'emotion' axis directly reads moral_complexity from llm_profile + aug_axes.
    Returns "" when aug_axes is absent so missing-data candidates don't all
    collapse to a single bucket (which would mis-trigger the penalty).
    """
    aug = c.get("aug_axes")
    if not isinstance(aug, dict) or not aug:
        return ""
    if "intellectual_density" not in aug or "moral_complexity" not in aug:
        return ""
    try:
        _intel = float(aug.get("intellectual_density"))
        _emo = float(aug.get("moral_complexity"))
    except (TypeError, ValueError):
        return ""
    smart = _intel >= 0.5
    emo = _emo >= 0.5
    if smart and emo:
        return "smart_emotional"
    if smart and not emo:
        return "smart_popcorn"
    if not smart and emo:
        return "shallow_emotional"
    return "shallow_popcorn"


_WUXIA_HINTS = ("wuxia", "martial", "kungfu", "kung-fu", "kung fu", "swordsman", "swordplay")


def _subgenre_bucket(c: Dict[str, Any]) -> str:
    """R38-E1: heuristic subgenre tag — distinguish wuxia vs modern_crime vs
    cerebral_thriller etc within same headline genre. Combines language +
    primary genre + year + aug_themes signal.
    """
    lang = str(c.get("language") or "").lower()
    genres_str = str(c.get("genres") or "").lower()
    themes = str(c.get("aug_themes") or c.get("_doc_text") or "").lower()
    period = _period_bucket(c)
    is_wuxia_hint = any(h in themes for h in _WUXIA_HINTS)
    has_action = "action" in genres_str
    has_crime = "crime" in genres_str
    has_thriller = "thriller" in genres_str
    has_romance = "romance" in genres_str
    has_drama = "drama" in genres_str
    has_scifi = ("science fiction" in genres_str) or ("sci-fi" in genres_str)
    # Combination rules (most specific first). Wuxia: explicit hint wins;
    # otherwise must be zh + action + (classic period OR no crime/thriller).
    if lang == "zh" and has_action and is_wuxia_hint:
        return "wuxia"
    if lang == "zh" and has_action and period == "classic" and not (has_crime or has_thriller):
        return "wuxia"
    if lang == "zh" and (has_crime or has_thriller):
        return "zh_modern_crime"
    if has_scifi and (has_action or has_thriller):
        return "sci_thriller"
    if has_scifi:
        return "sci_drama"
    if has_action and has_crime:
        return "crime_action"
    if has_action and has_romance:
        return "action_romance"
    if has_action:
        return "action"
    if has_crime or has_thriller:
        return "crime_thriller"
    if has_romance and has_drama:
        return "romance_drama"
    if has_drama:
        return "drama"
    if has_romance:
        return "romance"
    return ""


# R40-D — Visual cluster bucket: coarser layer above _subgenre_bucket().
# Problem (post R39-C): subgenre cap=2 in dpp_pick/mmr_pick still let 5/5
# wuxia-feeling films into top-5 because _subgenre_bucket splits them across
# multiple narrow buckets (wuxia, action_romance, drama, zh_modern_crime).
# Solution: aggregate same-language same-era films into ONE cluster so cap=2
# actually enforces 2 visually-similar films max.
# 10 clusters, fallback to raw subgenre when no rule fires.
_VISUAL_CLUSTER_RULES: List[Tuple[str, List[str]]] = [
    # cluster_name, member sub-bucket substrings
    ("period_china",   ["wuxia", "action_romance", "romance_drama"]),
    ("zh_crime",       ["zh_modern_crime"]),
    ("sci_thriller",   ["sci_thriller"]),
    ("sci_drama",      ["sci_drama"]),
    ("crime_action",   ["crime_action"]),
    ("crime_thriller", ["crime_thriller"]),
    ("action",         ["action"]),
    ("drama",          ["drama"]),
    ("romance",        ["romance"]),
]


def _visual_cluster_bucket(c: Dict[str, Any]) -> str:
    """R40-D — Coarse visual cluster (10 buckets) on top of _subgenre_bucket.

    Critical aggregation: Chinese-language period films (wuxia + action_romance
    + romance_drama) merge into single `period_china` so subgenre cap=2 caps
    them collectively. Korean thrillers → `crime_thriller` regardless of sub.

    Returns "" when no rule matches → caller falls back to raw subgenre.
    """
    sub = _subgenre_bucket(c)
    if not sub:
        return ""
    lang = str(c.get("language") or "").lower()
    # Strong rule: zh + classical-feel sub-buckets → period_china cluster.
    if lang == "zh" and sub in ("wuxia", "action_romance", "romance_drama", "drama", "romance"):
        return "period_china"
    if lang == "zh" and sub in ("crime_action", "crime_thriller", "zh_modern_crime"):
        return "zh_crime"
    # Default rule lookup
    for cluster, members in _VISUAL_CLUSTER_RULES:
        if any(m == sub for m in members):
            return cluster
    return sub


def _cap_bucket(c: Dict[str, Any]) -> str:
    """R40-D — Choose bucket source for subgenre HARD cap based on env.

    V2_VISUAL_CLUSTER_CAP=1 (default) → use coarse cluster, fixing 5/5 wuxia.
    V2_VISUAL_CLUSTER_CAP=0 → fallback to raw subgenre (R39 behavior).
    """
    if (os.getenv("V2_VISUAL_CLUSTER_CAP") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        b = _visual_cluster_bucket(c)
        return b or (_subgenre_bucket(c) or "")
    return _subgenre_bucket(c) or ""


# ---------------------------------------------------------------------------
# R46-C — Slot Template Ranking (Bucket-aware composition).
# Industry parallels: Netflix Home Row composition, Spotify Shelf algorithm,
# Airbnb Search diversification. Each archetype has a 5-slot template; each
# slot pulls from `filtered` using a criterion (popular / fresh / classic /
# personalized / hidden_gem / wildcard). Falls back to top-score for empty
# slots and any remaining slots after template exhausts.
# ---------------------------------------------------------------------------


def _slot_popular(
    pool: List[Dict[str, Any]], exclude_ids: set, *,
    vote_count_floor: int = 1000, **_kw,
) -> Optional[Dict[str, Any]]:
    cands = [
        c for c in pool
        if id(c) not in exclude_ids
        and int(c.get("vote_count") or 0) >= vote_count_floor
    ]
    if not cands:
        cands = [c for c in pool if id(c) not in exclude_ids]
    return max(cands, key=lambda c: float(c.get("ranking_score") or 0.0)) if cands else None


def _slot_fresh(
    pool: List[Dict[str, Any]], exclude_ids: set, *,
    current_year: int, max_age: int = 3, **_kw,
) -> Optional[Dict[str, Any]]:
    def _age(c):
        try:
            return current_year - int(c.get("year") or 1900)
        except (TypeError, ValueError):
            return 999
    cands = [c for c in pool if id(c) not in exclude_ids and _age(c) <= max_age]
    if not cands:
        cands = [c for c in pool if id(c) not in exclude_ids and _age(c) <= 6]
    if not cands:
        cands = [c for c in pool if id(c) not in exclude_ids]
    return max(cands, key=lambda c: float(c.get("ranking_score") or 0.0)) if cands else None


def _slot_classic(
    pool: List[Dict[str, Any]], exclude_ids: set, **_kw,
) -> Optional[Dict[str, Any]]:
    cands = [
        c for c in pool
        if id(c) not in exclude_ids
        and float(c.get("vote_average") or 0.0) >= 7.5
        and int(c.get("vote_count") or 0) >= 5000
    ]
    if not cands:
        cands = [
            c for c in pool
            if id(c) not in exclude_ids
            and float(c.get("vote_average") or 0.0) >= 7.0
        ]
    return max(cands, key=lambda c: float(c.get("ranking_score") or 0.0)) if cands else None


def _slot_personalized(
    pool: List[Dict[str, Any]], exclude_ids: set, **_kw,
) -> Optional[Dict[str, Any]]:
    cands = [
        c for c in pool
        if id(c) not in exclude_ids
        and float(c.get("_taste_similarity") or 0.0) >= 0.55
    ]
    if not cands:
        cands = [
            c for c in pool
            if id(c) not in exclude_ids
            and float(c.get("_taste_similarity") or 0.0) > 0.0
        ]
    if not cands:
        return None
    return max(cands, key=lambda c: float(c.get("_taste_similarity") or 0.0))


def _slot_hidden_gem(
    pool: List[Dict[str, Any]], exclude_ids: set, **_kw,
) -> Optional[Dict[str, Any]]:
    cands = [
        c for c in pool
        if id(c) not in exclude_ids
        and float(c.get("vote_average") or 0.0) >= 7.0
        and int(c.get("vote_count") or 0) < 1000
        and int(c.get("vote_count") or 0) >= 50
    ]
    if not cands:
        return None
    return max(cands, key=lambda c: float(c.get("ranking_score") or 0.0))


def _slot_wildcard(
    pool: List[Dict[str, Any]], exclude_ids: set, **_kw,
) -> Optional[Dict[str, Any]]:
    # Wildcard = pick from already-selected diversity (DPP would help but
    # post-blending we just pick next highest non-clashing candidate).
    cands = [c for c in pool if id(c) not in exclude_ids]
    return cands[0] if cands else None


SLOT_FUNCTIONS: Dict[str, Any] = {
    "popular": _slot_popular,
    "fresh": _slot_fresh,
    "classic": _slot_classic,
    "personalized": _slot_personalized,
    "hidden_gem": _slot_hidden_gem,
    "wildcard": _slot_wildcard,
}


def apply_slot_template(
    filtered: List[Dict[str, Any]],
    *,
    top_k: int,
    archetype: str,
    template: List[str],
    intent: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """R46-C — Compose top-K according to slot template.

    Each slot picks one candidate matching its criterion (with fallback).
    Remaining slots fill with highest-ranking_score from leftover pool.
    Annotates `_slot` field on selected items for telemetry.
    """
    if not filtered or top_k <= 0:
        return filtered[:top_k]
    if not template:
        return sorted(
            filtered, key=lambda c: -float(c.get("ranking_score") or 0.0)
        )[:top_k]
    import datetime as _dt_s
    current_year = _dt_s.datetime.now().year
    pool = sorted(filtered, key=lambda c: -float(c.get("ranking_score") or 0.0))
    selected: List[Dict[str, Any]] = []
    excluded: set = set()
    # Per-archetype tunable vote-count floor for popular slot
    _pop_floor = 1000
    if intent and isinstance(intent.get("_archetype_policy"), dict):
        _pop_floor = int(
            (intent.get("_archetype_policy") or {}).get(
                "popular_floor_vote_count", 1000
            )
        )
    for slot_name in template:
        if len(selected) >= top_k:
            break
        fn = SLOT_FUNCTIONS.get(slot_name)
        if fn is None:
            continue
        pick = fn(
            pool, excluded,
            current_year=current_year,
            vote_count_floor=_pop_floor,
        )
        if pick is not None:
            selected.append(pick)
            excluded.add(id(pick))
            pick["_slot"] = slot_name
    # Fill remaining slots with top-score from pool
    for c in pool:
        if len(selected) >= top_k:
            break
        if id(c) not in excluded:
            c.setdefault("_slot", "fill")
            selected.append(c)
            excluded.add(id(c))
    return selected


def _finer_diversity_bucket(c: Dict[str, Any], field: str = "aug_style") -> str:
    """R44-A + R45-E — Finer bucket fallback for within-class diversity.

    Problem: when all top-K candidates land in same _cap_bucket (e.g., all
    `romance` for LIGHT_ROMANCE query), subgenre_hard_cap doesn't fire because
    there's only 1 bucket. Result: entropy ≤0.72 — top-5 feels samey.

    Solution: secondary bucket from aug_style or aug_themes top-2 tokens.
    Hash to "tok1+tok2" for separate buckets like "satirical+modern" vs
    "earnest+modern" vs "indie+contemporary".

    R45-E: field can be a pipe-separated fallback chain ("aug_style|aug_themes
    |genres"). First non-empty wins. Guarantees cap fires even when primary
    aug_style is missing in catalog rows.
    """
    if not field:
        return ""
    field_chain = [f.strip() for f in field.split("|") if f.strip()] or [field]
    for f in field_chain:
        val = str(c.get(f) or "").lower()
        if not val or val == "nan":
            continue
        toks = re.findall(r"[a-z][a-z\-]+", val)[:2]
        if toks:
            return "+".join(toks)
    return ""


def mmr_pick(
    candidates: List[Dict[str, Any]],
    *,
    top_k: int,
    lambda_: float = 0.7,
    franchise_penalty: float = 0.40,
    franchise_hard_limit: int = 1,
    subgenre_hard_cap: Optional[int] = None,
    finer_bucket_field: Optional[str] = None,
    finer_bucket_cap: int = 2,
) -> List[Dict[str, Any]]:
    """Round 13 — Franchise hard limit (default 1 per franchise in top_k).

    R38-E2: extend với subgenre + period penalty để tránh top-K cùng cụm
    (5/5 wuxia period action). Default subgenre_pen=0.15, period_pen=0.05;
    env-tunable. Effective penalty = sim_genre + sub_overlap + period_overlap.

    R39-C: subgenre_hard_cap — HARD LIMIT trên số phim cùng subgenre bucket
    trong top-K (default từ V2_MMR_SUBGENRE_HARD_CAP env = 99 = unlimited).
    Caller (recommend_v2) passes from axis policy: hybrid/explore=2, fetch=4.
    """
    if not candidates:
        return []
    # R38-E3: env-tunable diversity penalties
    try:
        sub_pen = float(os.getenv("V2_MMR_SUBGENRE_PENALTY") or "0.15")
        per_pen = float(os.getenv("V2_MMR_PERIOD_PENALTY") or "0.05")
    except ValueError:
        sub_pen, per_pen = 0.15, 0.05
    sub_pen = max(0.0, min(1.0, sub_pen))
    per_pen = max(0.0, min(1.0, per_pen))
    # R39-C: subgenre hard cap. None → read env (default 99 = no cap).
    if subgenre_hard_cap is None:
        try:
            subgenre_hard_cap = int(os.getenv("V2_MMR_SUBGENRE_HARD_CAP") or "99")
        except ValueError:
            subgenre_hard_cap = 99
    subgenre_hard_cap = max(1, int(subgenre_hard_cap))

    pool = sorted(candidates, key=lambda x: -float(x.get("ranking_score", 0.0)))[: max(top_k * 4, 12)]
    selected: List[Dict[str, Any]] = []
    selected_genres: List[set] = []
    selected_subs: List[str] = []
    selected_periods: List[str] = []
    franchise_count: Dict[str, int] = {}
    subgenre_count: Dict[str, int] = {}
    # R44-A: secondary finer-bucket counter (e.g., aug_style/aug_themes)
    finer_count: Dict[str, int] = {}
    cap_hits = 0
    finer_cap_hits = 0
    while pool and len(selected) < top_k:
        best_idx = None
        best_score = -1e9
        for i, c in enumerate(pool):
            fkey = _franchise_key(c.get("movie", ""))
            # Round 13 — HARD LIMIT: skip if franchise quota exceeded
            if fkey and franchise_count.get(fkey, 0) >= franchise_hard_limit:
                continue
            # R44-A: secondary finer-bucket cap fires when caller passes a
            # field — ensures within-class diversity (LIGHT_ROMANCE: aug_style).
            if finer_bucket_field:
                fb = _finer_diversity_bucket(c, finer_bucket_field)
                if fb and finer_count.get(fb, 0) >= finer_bucket_cap:
                    finer_cap_hits += 1
                    continue
            # R39-C: subgenre HARD CAP — R40-D coarse cluster level so wuxia
            # + action_romance + drama (zh classic) all cap together.
            cap_b = _cap_bucket(c)
            if cap_b and subgenre_count.get(cap_b, 0) >= subgenre_hard_cap:
                cap_hits += 1
                continue
            # Soft penalty still uses raw subgenre for fine-grained gradient.
            sub_pre = _subgenre_bucket(c)
            # Round 16 Phase 2 — archetype bonus tie-break (default +0.05 khi match).
            # KHÔNG đè query relevance vì bonus nhỏ — chỉ tách 2 candidate cùng score.
            rel = float(c.get("ranking_score", 0.0)) + float(c.get("_archetype_bonus", 0.0))
            g = set(str(c.get("genres") or "").lower().split())
            sim = 0.0
            if selected_genres:
                sim = max((len(g & sg) / max(1, len(g | sg))) for sg in selected_genres)
            # R38-E2: subgenre + period overlap penalty
            sub = sub_pre
            per = _period_bucket(c)
            sub_overlap = 0.0
            if sub and selected_subs:
                sub_overlap = sum(1 for s in selected_subs if s == sub) / float(len(selected_subs))
            per_overlap = 0.0
            if per and selected_periods:
                per_overlap = sum(1 for p in selected_periods if p == per) / float(len(selected_periods))
            # Round 12 — secondary franchise penalty (cùng key 0 over quota but
            # bonus de-dup ranking). Mostly redundant với hard_limit ở trên
            # nhưng giữ cho edge case empty key.
            fr_pen = franchise_penalty if fkey and fkey in franchise_count else 0.0
            score = (
                lambda_ * rel
                - (1.0 - lambda_) * sim
                - sub_pen * sub_overlap
                - per_pen * per_overlap
                - fr_pen
            )
            if score > best_score:
                best_score = score
                best_idx = i
        # Round 13 — Fallback: nếu tất cả candidate over quota → relax limit
        if best_idx is None:
            best_idx = max(
                range(len(pool)),
                key=lambda i: float(pool[i].get("ranking_score", 0.0)),
            )
        chosen = pool.pop(best_idx)
        selected.append(chosen)
        selected_genres.append(set(str(chosen.get("genres") or "").lower().split()))
        chosen_sub = _subgenre_bucket(chosen)
        selected_subs.append(chosen_sub)
        selected_periods.append(_period_bucket(chosen))
        fk = _franchise_key(chosen.get("movie", ""))
        if fk:
            franchise_count[fk] = franchise_count.get(fk, 0) + 1
        # R40-D: HARD cap counter uses visual cluster (R39-C subgenre cap fixed)
        chosen_cap = _cap_bucket(chosen)
        if chosen_cap:
            subgenre_count[chosen_cap] = subgenre_count.get(chosen_cap, 0) + 1
        # R44-A: bump finer counter when secondary cap is active
        if finer_bucket_field:
            chosen_fb = _finer_diversity_bucket(chosen, finer_bucket_field)
            if chosen_fb:
                finer_count[chosen_fb] = finer_count.get(chosen_fb, 0) + 1
    # Attach cap_hits to last element as a stash so caller can log if needed.
    if selected:
        selected[-1]["_mmr_subgenre_cap_hits"] = cap_hits
        if finer_bucket_field:
            selected[-1]["_mmr_finer_cap_hits"] = finer_cap_hits
    return selected


# ---------------------------------------------------------------------------
# Round 19 — Query-Attribution Gate.
# ---------------------------------------------------------------------------
def select_with_query_intent_calibration(
    candidates: List[Dict[str, Any]],
    intent: Dict[str, Any],
    *,
    top_k: int,
    lambda_kl: float = 0.30,
) -> List[Dict[str, Any]]:
    """R29-C — Greedy KL-min selection: minimize KL divergence giữa target
    distribution (uniform over intent.include_genres) và realized distribution
    (per-aspect evidence sum) trong top-K.

    Novel application: Steck calibration target = user history. Here target
    = QUERY INTENT distribution (uniform over required genres). Source:
    Calibrated Recommendations Survey 2025 (arxiv 2507.02643) — query-intent
    calibration noted as unexplored direction.

    Algorithm (greedy):
      for k in range(top_k):
        for each remaining candidate:
          trial = selected + [cand]
          KL(target || realized(trial))
          obj = (1-λ) * rel - λ * KL
        pick max obj

    Lambda balance: λ=0.30 (relevance dominant, calibration corrects).
    """
    if not candidates:
        return []
    hf = intent.get("hard_filters") or {}
    include_genres = [
        str(g).lower().strip() for g in
        (intent.get("include_genres") or hf.get("include_genres") or [])
        if str(g or "").strip()
    ]
    if len(include_genres) < 2:
        # No multi-aspect target → fall back to plain top-K by score
        return sorted(
            candidates, key=lambda x: -float(x.get("ranking_score", 0.0) or 0.0)
        )[:top_k]

    target_p = 1.0 / len(include_genres)

    def _kl_for(picks: List[Dict[str, Any]]) -> float:
        if not picks:
            return 0.0
        realized_raw = {g: 0.0 for g in include_genres}
        for c in picks:
            bd = c.get("_evidence_breakdown") or {}
            for g in include_genres:
                realized_raw[g] += float(bd.get(g, 0.0))
        total = sum(realized_raw.values())
        if total <= 0:
            return 1.0  # degenerate
        kl = 0.0
        for g in include_genres:
            q = realized_raw[g] / total
            q = max(q, 0.01)
            kl += target_p * math.log(target_p / q)
        return kl

    pool = list(candidates)
    selected: List[Dict[str, Any]] = []
    # Franchise hard limit (parity with mmr_pick R13). Tránh top-K
    # toàn series cùng franchise (Brotherhood I + II + III).
    franchise_count: Dict[str, int] = {}
    franchise_hard_limit = 1
    while pool and len(selected) < top_k:
        best, best_obj, best_relax = None, -float("inf"), None
        relax_best, relax_best_obj = None, -float("inf")
        for cand in pool:
            fkey = _franchise_key(cand.get("movie", ""))
            over_quota = bool(
                fkey and franchise_count.get(fkey, 0) >= franchise_hard_limit
            )
            trial = selected + [cand]
            rel = float(cand.get("ranking_score", 0.0) or 0.0)
            kl = _kl_for(trial)
            obj = (1.0 - lambda_kl) * rel - lambda_kl * kl
            if over_quota:
                if obj > relax_best_obj:
                    relax_best_obj = obj
                    relax_best = cand
                continue
            if obj > best_obj:
                best_obj = obj
                best = cand
        if best is None:
            best = relax_best  # all over quota → relax
        if best is None:
            break
        selected.append(best)
        pool.remove(best)
        fk = _franchise_key(best.get("movie", ""))
        if fk:
            franchise_count[fk] = franchise_count.get(fk, 0) + 1
    return selected


def apply_aspect_slot_fill(
    final: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
    intent: Dict[str, Any],
    *,
    top_k: int,
    strong_threshold: float = 0.50,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """R29-G — PM-2 / xQuAD-style aspect coverage slot fill.

    Guarantee: top-K phải có ≥1 STRONG-evidence candidate cho MỖI required
    aspect trong `intent.include_genres`. Nếu missing, swap-in best-scoring
    candidate from `pool` that covers the missing aspect.

    Returns (new_final, info) với info = {"swapped": N, "missing": N}.

    Algorithm:
      1. Tính coverage per aspect g: count(c in final với _evidence_breakdown[g] ≥ strong)
      2. Với mỗi aspect g missing (count = 0):
         - Tìm best candidate in pool với evidence[g] ≥ strong, KHÔNG đã trong final
         - Swap out worst-scoring final candidate có aspect g WEAKEST
      3. Return reordered final

    Source: PM-2 (Dang & Croft SIGIR 2012), xQuAD (Santos 2010),
    Querywise Fair LTR (Mahapatra/Amazon KDD 2023).
    """
    info: Dict[str, int] = {"swapped": 0, "missing": 0}
    if not final or not pool:
        return final, info
    hf = intent.get("hard_filters") or {}
    include_genres = [
        str(g).lower().strip() for g in
        (intent.get("include_genres") or hf.get("include_genres") or [])
        if str(g or "").strip()
    ]
    if len(include_genres) < 2:
        return final, info

    def _strong(cand: Dict[str, Any], g: str) -> bool:
        bd = cand.get("_evidence_breakdown") or {}
        return float(bd.get(g, 0.0)) >= strong_threshold

    # Coverage count per aspect
    coverage: Dict[str, int] = {g: 0 for g in include_genres}
    for c in final:
        for g in include_genres:
            if _strong(c, g):
                coverage[g] += 1

    new_final = list(final)
    final_titles_lower = {
        str(c.get("movie") or "").strip().lower() for c in new_final
    }
    for g in include_genres:
        if coverage[g] > 0:
            continue
        info["missing"] += 1
        # Find best replacement in pool with strong evidence for g
        replacement: Optional[Dict[str, Any]] = None
        for cand in sorted(
            pool, key=lambda x: -float(x.get("ranking_score", 0.0) or 0.0)
        ):
            tl = str(cand.get("movie") or "").strip().lower()
            if not tl or tl in final_titles_lower:
                continue
            if _strong(cand, g):
                replacement = cand
                break
        if replacement is None:
            continue
        # Swap out the final candidate that's WEAKEST overall + WEAKEST for g
        # We do not remove rank-1 (top result) to avoid disrupting flagship.
        worst_idx = None
        worst_score = float("inf")
        for idx in range(1, len(new_final)):
            cc = new_final[idx]
            bd = cc.get("_evidence_breakdown") or {}
            g_score = float(bd.get(g, 0.0))
            rs = float(cc.get("ranking_score", 0.0) or 0.0)
            composite = g_score * 1000.0 + rs
            if composite < worst_score:
                worst_score = composite
                worst_idx = idx
        if worst_idx is None:
            continue
        removed = new_final[worst_idx]
        removed_tl = str(removed.get("movie") or "").strip().lower()
        new_final[worst_idx] = replacement
        replacement["_slot_fill_aspect"] = g
        replacement["_slot_fill_replaced"] = removed_tl
        final_titles_lower.discard(removed_tl)
        final_titles_lower.add(str(replacement.get("movie") or "").strip().lower())
        info["swapped"] += 1
        # Recompute coverage
        for gg in include_genres:
            if _strong(replacement, gg):
                coverage[gg] += 1
            if _strong(removed, gg):
                coverage[gg] = max(0, coverage[gg] - 1)
    return new_final[:top_k], info


def _build_query_attributable_intent(
    intent: Dict[str, Any],
    query: str,
    refinement: Optional[str],
) -> Dict[str, Any]:
    """Return shallow-copy intent stripped to ONLY query-attributable signals.

    Mục đích: feed cho classifier + iso_lang_required override mà KHÔNG bị
    profile.themes_pref / LLM history-bleed prefer_languages / search_phrase
    enrichment làm sai class. CLAUDE.md §8 nguyên tắc 5: Query > Profile.

    Quy tắc strip:
      - themes: chỉ giữ item present (substring) trong raw_query+refinement
      - positive_themes: tương tự
      - narrative_devices: clear hoàn toàn (LLM hay bịa từ history)
      - mood: chỉ giữ nếu regex `compute_query_mood_explicit` xác nhận
      - search_phrase: replace bằng raw_query (LLM enrichment dropped)
      - hard_filters.prefer_languages: chỉ giữ iso confirmed bởi regex /
        director lookup trong query
      - hard_filters.include_genres: replace bằng `explicit_genres_in_query`
    """
    qa: Dict[str, Any] = dict(intent)
    qa_hf: Dict[str, Any] = dict(intent.get("hard_filters") or {})
    qa["hard_filters"] = qa_hf

    q_low = f"{query or ''} {refinement or ''}".lower()

    raw_themes = intent.get("themes") or []
    qa["themes"] = [t for t in raw_themes if isinstance(t, str) and t.strip() and t.lower() in q_low]
    raw_pos = intent.get("positive_themes") or []
    qa["positive_themes"] = [
        t for t in raw_pos if isinstance(t, str) and t.strip() and t.lower() in q_low
    ]
    qa["narrative_devices"] = []

    qa["mood"] = compute_query_mood_explicit(query or "", refinement or "") or None

    qa["search_phrase"] = query or ""

    # prefer_languages: dùng `detect_language_from_query` làm GROUND TRUTH (regex
    # + director lookup). Align với pipeline downstream tại 3626-3628 (đã overwrite
    # hf.prefer_languages khi detected non-empty). Nếu detected rỗng → giữ rỗng
    # (KHÔNG trust LLM list vì có thể là history-bleed hallucination).
    detected = detect_language_from_query(query, refinement) or []
    qa_hf["prefer_languages"] = list(detected)

    qa_hf["include_genres"] = explicit_genres_in_query(query, refinement)

    qa.pop("_profile_soft", None)
    return qa


# ---------------------------------------------------------------------------
# Core pipeline.
# ---------------------------------------------------------------------------
def run_v2(
    *,
    query: str,
    user_id: Optional[str],
    top_k: int,
    embeddings: Any,
    vector_db: Any,
    movies_df: Any,
    refinement: Optional[str] = None,
    ui_filters: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    retrieval_k: int = 80,
    cf_weight: Optional[float] = None,
    session_id: Optional[str] = None,
    rejected_titles: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Returns (recommendations, trace)."""
    from backend.conversational_search import extract_intent
    from backend.cross_encoder_rerank import (
        apply_cross_encoder_rerank,
        cross_encoder_rerank_enabled,
    )

    trace: Dict[str, Any] = {"timings_ms": {}, "stages": []}
    t0 = time.time()

    # ---- 0. Round 25-C — Load session state (multi-turn context).
    _session_on = (os.getenv("V2_SESSION_STATE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    _session_state = None
    _session_state_block = ""
    if _session_on and session_id:
        try:
            from backend.session_state_store import get_session_store
            _session_state = get_session_store().get(session_id)
            # Bump rejected_titles from request (frontend gửi mỗi turn nếu user skip)
            if rejected_titles:
                _session_state = get_session_store().add_rejected(
                    session_id, list(rejected_titles)
                )
            if _session_state is not None and _session_state.turn_count > 0:
                _session_state_block = get_session_store().render_for_prompt(_session_state)
        except Exception as e:
            log.warning("v2 R25-C session state load fail: %s", e)

    # ---- 1. Intent (LLM call cached via Phase-4 intent cache).
    #     Không nhồi behavior_summary → cache key chỉ phụ thuộc (query, refinement, history)
    #     → tránh ô nhiễm cross-user.
    # Round 25-C — session_state_text passed riêng (separate prompt block + cache key).
    t = time.time()
    intent = extract_intent(
        query, history=history, refinement=refinement,
        behavior_summary=None,
        session_state_text=(_session_state_block or None),
    )
    trace["timings_ms"]["intent"] = int((time.time() - t) * 1000)
    if _session_state_block:
        trace["stages"].append(
            f"session_state(turn:{_session_state.turn_count},"
            f"rejected:{len(_session_state.rejected_films)},"
            f"drift:{_session_state.session_genre_drift:.2f})"
        )

    # ---- 2. Merge UI filters + offline llm_profile (soft, không override).
    if ui_filters:
        hf = intent.setdefault("hard_filters", {})
        for key in ("exclude_genres", "include_genres", "include_cast", "prefer_languages"):
            v = ui_filters.get(key)
            if isinstance(v, list) and v:
                merged = list({*(hf.get(key) or []), *(str(x).strip() for x in v if str(x).strip())})
                hf[key] = merged
        for key in ("min_year", "max_year"):
            v = ui_filters.get(key)
            if v is not None:
                try:
                    hf[key] = int(v)
                except (TypeError, ValueError):
                    pass
        if ui_filters.get("mood"):
            intent["mood"] = str(ui_filters["mood"]).strip()

    profile = load_llm_profile(user_id)
    # 2026-06-14 — Enrich profile với lịch sử xem gần đây để LLM rerank + reasons
    # có thể bám vào hành vi thực tế thay vì chỉ archetype tổng quát. Top-8 phim
    # weighted theo SASRec-style recency decay (tau=14 ngày, R26-B).
    # Field `_recent_titles` được consumer trong _profile_brief() + _profile_one_liner()
    # render vào prompt — không can thiệp các stage cũ.
    if profile is None:
        profile = {}
    if user_id and isinstance(profile, dict):
        try:
            from backend.user_behavior_store import get_store as _get_bstore
            _bstore = _get_bstore()
            _recent = _bstore.get_recent_weighted_titles(
                user_id=user_id, tau_days=14.0, top_n=8,
            )
            if _recent:
                profile["_recent_titles"] = [t for t, _w in _recent]
                trace["stages"].append(
                    f"recent_history(top_n={len(_recent)},tau_days=14)"
                )
        except Exception as _e:
            # Behavior store lỗi không được làm fail pipeline chính.
            log = __import__("logging").getLogger(__name__)
            log.warning("recent_history fetch failed: %s", _e)

    # Round 9 — compute query_mood_explicit SỚM (trước classify_intent) để
    # merge_profile_into_intent có thể bảo vệ mood của query.
    query_mood_explicit = compute_query_mood_explicit(query or "", refinement or "")
    merge_profile_into_intent(intent, profile, query_mood_explicit=query_mood_explicit)
    intent["_query_mood_explicit"] = query_mood_explicit
    # Round 11 — compute query_topic_explicit (space/war/samurai/...) sớm để
    # alpha escalation, subtype canon boost x3, COLD_START dims narrow.
    query_topic_explicit = compute_query_topic_explicit(query or "", refinement or "")
    intent["_query_topic_explicit"] = query_topic_explicit

    # ---- 2.1. Intent class — bậc policy trên intent + profile.
    # Quyết định: canon override / suppress dislike / tone penalty / reason policy.
    # Đọc qua intent['_intent_class'] ở mọi stage downstream.
    # Round 19 — Query-Attribution Gate: classifier chỉ thấy intent view đã
    # strip profile/history bleed. Generic cho mọi country × genre × mood.
    try:
        from backend.intent_classes import classify_intent, get_class_config
        if (os.getenv("V2_QUERY_ATTRIBUTABLE_CLASSIFY") or "1").strip() == "1":
            classify_input = _build_query_attributable_intent(intent, query, refinement)
            trace["stages"].append("query_attributable_classify=1")
        else:
            classify_input = intent
        intent_class = classify_intent(classify_input, query, profile)
        intent["_intent_class"] = intent_class
        intent["_intent_class_config"] = get_class_config(intent_class)
        trace["intent_class"] = intent_class
        # Round 24 — HYBRID_MULTI_ASPECT: nuke LLM-hallucinated mood. Industry
        # pattern (Spotify Mood Detection ISMIR'23): mood requires EXPLICIT
        # query signal. LLM gặp "Phim hành động lãng mạn" → bịa mood="light"
        # vì có "lãng mạn"; nhưng query không có warm-marker rõ. Khi hybrid
        # multi-aspect, mood chỉ giữ khi compute_query_mood_explicit (regex
        # strict) xác nhận. Else clear.
        if intent_class == "HYBRID_MULTI_ASPECT" and not query_mood_explicit:
            if intent.get("mood"):
                trace["stages"].append(
                    f"hybrid_mood_nuked(was:{intent['mood']})"
                )
                intent["mood"] = None
    except Exception as e:
        log.warning("v2 classify_intent fail: %s", e)
        intent["_intent_class"] = "COLD_START"
        intent["_intent_class_config"] = {}
        trace["intent_class"] = "COLD_START"

    hf = intent.get("hard_filters") or {}
    # Auto-detect language từ query — ưu tiên hơn LLM intent vì LLM hay thêm "en"
    # mặc định và làm hỏng filter "phim hàn quốc" / "phim nhật".
    detected = detect_language_from_query(query, refinement)
    if detected:
        hf["prefer_languages"] = detected
    iso_langs = normalize_prefer_languages(hf.get("prefer_languages") or [])

    # Round X — Class iso_lang_required override. Khi class config require ngôn
    # ngữ cụ thể (KOREAN_THRILLER/KOREAN_ROMANCE), force vào iso_langs để
    # apply_hard_filters drop non-matching. LLM extract đôi khi trả rỗng dù
    # query rõ "Korean" → class invariant đảm bảo hard filter chạy.
    # Round 19 — gate by query evidence. Nếu query KHÔNG có language signal
    # (regex/director), KHÔNG force iso — tránh case classifier misfire từ
    # history-bleed kéo theo iso filter sai (vd "Phim hành động lãng mạn"
    # bị nhồi iso=ko vì KOREAN_ROMANCE elected sai). Generic cho mọi
    # class có iso_lang_required (ko/ja/zh/...).
    _cls_cfg = intent.get("_intent_class_config") or {}
    _cls_rp = _cls_cfg.get("retrieval_policy") or {}
    _required_iso = _cls_rp.get("iso_lang_required")
    if _required_iso:
        _required_norm = str(_required_iso).strip().lower()
        _detected_now = set(detect_language_from_query(query, refinement) or [])
        _force_override = (os.getenv("V2_FORCE_CLASS_ISO") or "0").strip() == "1"
        if _required_norm in _detected_now or _force_override:
            if _required_norm and _required_norm not in iso_langs:
                iso_langs = [_required_norm] + [x for x in iso_langs if x != _required_norm]
                hf["prefer_languages"] = iso_langs
        else:
            trace["stages"].append(
                f"iso_lang_required_skipped({_required_norm}:no_query_evidence)"
            )

    # Fix A++ — chỉ giữ include_genres khi user *gõ rõ* genre trong query.
    # LLM intent + profile đều có xu hướng nhồi Action/Adventure → cắt sạch
    # crime/drama/mystery masterpieces. Soft signal vẫn có qua query enrichment.
    explicit_g = explicit_genres_in_query(query, refinement)
    hf["include_genres"] = explicit_g  # rỗng nếu user không gõ genre word
    exclude_g = [str(g).lower() for g in (hf.get("exclude_genres") or [])]
    include_g = [str(g).lower() for g in (hf.get("include_genres") or [])]
    min_y = hf.get("min_year")
    max_y = hf.get("max_year")

    # ---- Era filter — parse "kinh điển", "thập niên 90", "2024" ----
    _q_low_era = f"{query or ''} {refinement or ''}".lower()
    if not max_y:
        # "Kinh điển"/classic → cap max_year=2000 (golden age)
        if re.search(r"kinh\s*điển|kinh\s*dien|cổ\s*điển|co\s*dien|\bclassic\b|cổ\s*xưa|co\s*xua", _q_low_era):
            max_y = 2000
            hf["max_year"] = 2000
    # "Thập niên 90" / "90s" / "thập kỷ 90" → 1990-1999
    _decade_m = re.search(r"th(ập|ap)\s*(niên|nien|kỷ|ky)\s*(\d{2,4})|\b(\d{2})s\b|\b(19|20)(\d0)s\b", _q_low_era)
    if _decade_m and not (min_y or max_y):
        # Group parsing: VN "thập niên 90" or "1990s" or "90s"
        if _decade_m.group(3):  # "thập niên 90" / "thập niên 1990"
            d = int(_decade_m.group(3))
            decade_start = (1900 + d) if d < 100 else (d // 10 * 10)
        elif _decade_m.group(4):  # "90s"
            d = int(_decade_m.group(4))
            decade_start = 1900 + d if d >= 50 else 2000 + d
        else:  # "1990s"
            decade_start = int(_decade_m.group(5) + _decade_m.group(6))
        min_y, max_y = decade_start, decade_start + 9
        hf["min_year"], hf["max_year"] = min_y, max_y
    # "phim 2024" / "phim năm 2024" → min_year=2024 (recent)
    if not (min_y or max_y):
        _year_m = re.search(r"\bnăm\s*(20\d{2})\b|\b(20\d{2})\b", _q_low_era)
        if _year_m:
            yr = int(_year_m.group(1) or _year_m.group(2))
            if 2020 <= yr <= 2030:  # cap reasonable range
                min_y = yr
                hf["min_year"] = yr

    # "Mới"/"mới nhất"/"recent"/"latest" → min_year = current_year - 2
    # Catch fresh-intent query không có year literal. Vd "phim mới nhất",
    # "phim trung quốc mới nhất" → min_year=2024 (relative to current_year=2026).
    # Also: pure-year query "phim hay 2024"/"phim 2025" → treat as freshness.
    import datetime as _dt
    cur_year = _dt.datetime.now().year
    is_freshness_q = bool(re.search(
        r"\bmới\s*nhất\b|\bmoi\s*nhat\b|\bmới\b|\bmoi\b|"
        r"\brecent\b|\blatest\b|\bgần\s*đây\b|\bgan\s*day\b|\bnew\b",
        _q_low_era,
    ))
    # Year literal ≥ cur_year - 2 → cũng treat freshness (ngay cả khi không có "mới")
    if not is_freshness_q and min_y and isinstance(min_y, int) and min_y >= cur_year - 2:
        is_freshness_q = True
    if is_freshness_q and not min_y:
        min_y = cur_year - 2
        hf["min_year"] = min_y

    # ---- Query mood/genre flags (sync với enrich_query_for_embedding) ----
    _q_lower_full = f"{query or ''} {refinement or ''}".lower()
    is_oscar_q = bool(re.search(r"\boscar\b|academy\s*award|best.?picture|giải\s*oscar|giai\s*oscar", _q_lower_full))
    is_animation_q = bool(re.search(r"hoạt\s*hình|hoat\s*hinh|\banimation\b|cartoon|anime|pixar|ghibli|disney", _q_lower_full))
    is_warm_q = bool(_LIGHT_QUERY_SIGNALS.search(_q_lower_full))
    # query_mood_explicit đã được compute sớm hơn (trước merge_profile_into_intent)
    # để bảo vệ mood query khỏi bị profile bleed. Tham chiếu lại biến đó ở dưới.
    # Light-specific: "nhẹ nhàng"/"nhẹ" → fast-paced, KHÔNG slow-burn epic.
    # Forrest Gump (slow-burn) sẽ bị anti khi is_light_q=True dù warmth-uplifting.
    is_light_q = bool(re.search(
        r"\bnhẹ\s*nhàng\b|\bnhe\s*nhang\b|\bnhẹ\b|\bbreezy\b|\blight.?hearted\b|"
        r"\bromantic\s*comedy\b|\brom.?com\b",
        _q_lower_full,
    ))

    # ---- TV/Series filter ----
    # Dataset (~38% Korean rows là drama TV: Vincenzo, Sweet Home, Marry My
    # Husband...) làm TV nhồi top-20 cho profile chỉ thích movies. Mặc định
    # exclude TV; chỉ giữ khi user gõ rõ "phim bộ"/"series"/"truyền hình".
    _q_low = f"{query or ''} {refinement or ''}".lower()
    _wants_tv = any(kw in _q_low for kw in (
        "phim bộ", "phim bo", "series", "tv show", "truyền hình", "truyen hinh",
        "k-drama", "kdrama", "drama hàn", "drama han",
    ))
    exclude_kinds = [] if _wants_tv else ["tv"]

    trace["intent_summary"] = {
        "search_phrase": intent.get("search_phrase"),
        "iso_langs": iso_langs,
        "include_genres": hf.get("include_genres"),
        "exclude_genres": hf.get("exclude_genres"),
        "themes": intent.get("themes"),
        "mood": intent.get("mood"),
        "min_year": min_y, "max_year": max_y,
        "profile_used": bool(profile),
    }
    trace["stages"].append("intent+profile_merged")

    # ---- 3. Build query text → embed → FAISS top-N.
    # Round 12 — pass query_topic_hint để enrich short-circuit profile injection
    # khi query có topic/mood/genre signal explicit (query purity).
    # Round 14 — pass intent_class_hint: nếu class đã resolve cụ thể (LIGHT_ROMANCE,
    # KOREAN_THRILLER, ...) → cũng skip profile bleed dù raw query không có signal.
    # Round 32-C — early spec_score compute. Khi spec ≥ 0.70 → force explicit
    # path để strip profile mood/themes leak khỏi query_text (vd "tense hopeful"
    # nhồi từ profile.mood_pref vào query "Phim trung quốc hành động lãng mạn").
    _r32c_spec: Optional[float] = None
    try:
        _r32c_spec = float(compute_query_specificity(
            query or "", intent, intent.get("_intent_class") or "", refinement or "",
        ))
    except Exception:
        _r32c_spec = None
    search_text = enrich_query_for_embedding(
        intent.get("search_phrase") or query, intent, profile=profile,
        query_topic_hint=query_topic_explicit,
        intent_class_hint=intent.get("_intent_class"),
        spec_score=_r32c_spec,
    )
    trace["query_text"] = search_text
    if _r32c_spec is not None:
        try:
            _spec_thr = float(os.getenv("V2_PROFILE_STRIP_SPEC") or "0.70")
        except ValueError:
            _spec_thr = 0.70
        if (os.getenv("V2_PROFILE_STRIP_ON_HIGH_SPEC") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        ) and _r32c_spec >= _spec_thr:
            trace["stages"].append(
                f"query_text_profile_stripped(spec:{_r32c_spec:.2f}≥{_spec_thr:.2f})"
            )
    t = time.time()
    # R37-G2 — LRU cache hit: ~10μs vs CPU embed ~50-200ms.
    q_arr = _embed_query_cached(embeddings, search_text).copy()
    q_norm = float(np.linalg.norm(q_arr))
    if q_norm > 1e-12:
        q_arr = q_arr / q_norm
    trace["timings_ms"]["embed_query"] = int((time.time() - t) * 1000)
    _qec = query_emb_cache_stats()
    if _qec["hits"] + _qec["misses"] > 0:
        trace.setdefault("caches", {})["query_emb"] = _qec

    # ---- 3a. Round 25-B — HyDE-lite ambiguous query rewriting.
    # Query vague ("phim hay", "có gì xem") → generate 2 hypothetical
    # expansions grounded vào profile + trending → average embedding override
    # q_arr. Cold-start guard: skip nếu profile không có signal.
    if (os.getenv("V2_AMBIGUOUS_REWRITE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        if _is_ambiguous_query(query):
            _has_profile_signal = bool(
                isinstance(profile, dict)
                and ((profile.get("reference_films") or [])
                     or (profile.get("mood_pref") or [])
                     or (profile.get("liked_genres") or []))
            )
            if _has_profile_signal:
                t_hyde = time.time()
                try:
                    _trending = _get_trending_titles_flat(20)
                    _expansions = _expand_ambiguous_query(
                        query, profile, _trending, user_id=user_id,
                    )
                    if _expansions:
                        _avg_vec = _average_embeddings(_expansions, embeddings)
                        if _avg_vec is not None and _avg_vec.shape == q_arr.shape:
                            q_arr = _avg_vec
                            trace["stages"].append(
                                f"hyde_lite_expanded("
                                f"refs:{len(profile.get('reference_films') or [])},"
                                f"trending:{len(_trending)},"
                                f"expansions:{len(_expansions)})"
                            )
                            trace["hyde_expansions"] = _expansions
                    trace["timings_ms"]["hyde_lite"] = int((time.time() - t_hyde) * 1000)
                except Exception as e:
                    log.warning("v2 R25-B hyde_lite fail: %s", e)
            else:
                trace["stages"].append("hyde_lite_skipped(cold_start)")

    # Fix C — blend taste embedding (LLMRec-style). Skip nếu profile thiếu summary_long.
    try:
        base_alpha = float(os.getenv("V2_PROFILE_BLEND", "0.55"))
    except ValueError:
        base_alpha = 0.55
    base_alpha = max(0.0, min(1.0, base_alpha))
    # NB: load_llm_profile() trả flat dict (không nested), nên check trực tiếp.
    if isinstance(profile, dict):
        _flat = profile.get("llm_profile") if isinstance(profile.get("llm_profile"), dict) else profile
    else:
        _flat = None
    has_rich_profile = bool(
        isinstance(_flat, dict)
        and (str(_flat.get("summary_long") or "").strip()
             or (_flat.get("reference_films") or []))
    )

    _use_multiknob = os.getenv("V2_USE_MULTIKNOB", "1") == "1"
    spec_score: Optional[float] = None
    beta_penalty: float = 1.0
    gamma_axes: Optional[float] = None
    rich_override_applied = False

    if _use_multiknob:
        # Round 16 — Multi-knob path. Single specificity score [0,1] drives 3
        # orthogonal knobs (α/β/γ). Bỏ 5 step-function rules vì step-functions
        # = suboptimal (DAT arxiv 2503.23013). Continuous adaptation cho phép
        # query specific giảm alpha+beta nhưng giữ gamma → profile pick winners.
        spec_score = compute_query_specificity(
            query or "", intent, intent.get("_intent_class") or "", refinement or "",
        )
        knobs = map_specificity_to_knobs(spec_score, has_rich_profile=has_rich_profile)
        alpha = knobs["alpha"]
        beta_penalty = knobs["beta"]
        gamma_axes = knobs["gamma"]
        rich_override_applied = bool(knobs.get("_rich_override"))
        # Round 24 — Adaptive alpha cap for strong-profile hybrid queries.
        # Netflix CLEAR pattern (RecSys'24): profile mạnh + query rõ → cap
        # alpha xuống 0.55-0.60 để mid-tier (Crouching Tiger, Brotherhood of
        # Blades) thắng late-release thin-metadata (Art of Love 2024).
        # Industry consensus: strong-profile user (≥3 axis ≥0.7 OR ≥3
        # reference_films) cần balanced alpha cho hybrid query.
        #
        # Round 29-A — Skip cap khi query specificity very high (≥0.70).
        # Source: Teevan SIGIR 2008 "To Personalize or Not to Personalize" —
        # specific queries cần *less* personalization. Dou WWW 2007: profile
        # uniformly degrades >35% queries. Bennett SIGIR 2012: short-term
        # signals dominate khi query rich. Khi user explicit 2+ genres +
        # iso_lang + themes, query IS the signal — profile chỉ là tie-breaker.
        if (os.getenv("V2_HYBRID_ALPHA_DEMOTE") or "1").strip() == "1":
            _ic_cur = intent.get("_intent_class") or ""
            _is_hybrid_class = (_ic_cur == "HYBRID_MULTI_ASPECT")
            try:
                _spec_skip = float(os.getenv("V2_ALPHA_CAP_SPEC_SKIP", "0.70"))
            except ValueError:
                _spec_skip = 0.70
            _query_too_explicit = (
                spec_score is not None and float(spec_score) >= _spec_skip
            )
            if _is_hybrid_class and has_rich_profile and isinstance(_flat, dict):
                _ref_n = len(_flat.get("reference_films") or [])
                _has_axes = sum(1 for ax in ("intellectual_density","moral_complexity","realism_pref")
                                if isinstance(_flat.get(ax), (int, float)) and _flat.get(ax) >= 0.7)
                _is_strong = (_ref_n >= 3) or (_has_axes >= 2)
                if _is_strong and not _query_too_explicit:
                    try:
                        _alpha_cap = float(os.getenv("V2_HYBRID_STRONG_ALPHA_CAP") or "0.58")
                    except ValueError:
                        _alpha_cap = 0.58
                    if alpha > _alpha_cap:
                        alpha = _alpha_cap
                        trace["stages"].append(
                            f"hybrid_alpha_capped({_alpha_cap:.2f}:strong_profile)"
                        )
                elif _is_strong and _query_too_explicit:
                    trace["stages"].append(
                        f"hybrid_alpha_cap_skipped(spec:{spec_score:.2f}≥{_spec_skip:.2f})"
                    )
    else:
        # Legacy single-alpha path — kept for V2_USE_MULTIKNOB=0 rollback.
        if has_rich_profile:
            alpha = min(base_alpha, 0.35)
        else:
            alpha = base_alpha
        if is_freshness_q:
            alpha = max(alpha, 0.80)
        if query_mood_explicit is not None:
            alpha = max(alpha, 0.80)
        if query_topic_explicit is not None:
            alpha = max(alpha, 0.85)
        _ic_for_alpha = intent.get("_intent_class") or ""
        _CLASS_ALPHA_BUMP = {
            "LIGHT_ROMANCE", "COZY_FEELGOOD", "FUN_ANIMATION",
            "KOREAN_THRILLER", "NOIR_THRILLER", "HUMAN_DRAMA",
            "CEREBRAL_SCI_FI", "CEREBRAL_ACTION", "DARK_CEREBRAL",
        }
        if _ic_for_alpha in _CLASS_ALPHA_BUMP and query_topic_explicit is None and query_mood_explicit is None:
            alpha = max(alpha, 0.75)

    # ─── R39-A: Intent Axis Router ─────────────────────────────────────────
    # Derive fetch/explore/hybrid axis from spec + entity anchors. Stashed on
    # intent for downstream stages (Phase 2 weight policy, Phase 3 hard cap,
    # Phase 4 HyDE gate).
    if (os.getenv("V2_INTENT_AXIS") or "1").strip() == "1":
        try:
            from backend.intent_classes import derive_intent_axis as _derive_axis
            _intent_axis = _derive_axis(intent, spec_score)
        except Exception as _ax_e:
            log.warning("R39-A derive_intent_axis fail: %s", _ax_e)
            _intent_axis = "hybrid"
    else:
        _intent_axis = "hybrid"
    intent["_intent_axis"] = _intent_axis

    # ─── R39-B: Per-Axis Weight Policy — alpha floor/ceiling ──────────────
    # Apply SCALING factor ON TOP of piecewise alpha. Floor lifts alpha for
    # fetch (query dominant); ceiling caps alpha for hybrid/explore (don't
    # let query overwhelm profile when intent is exploratory).
    _axis_policy_applied = False
    if (os.getenv("V2_AXIS_POLICY") or "1").strip() == "1":
        try:
            from backend.intent_classes import get_axis_policy as _get_pol
            _pol = _get_pol(_intent_axis)
            _alpha_before = alpha
            _af = _pol.get("alpha_floor")
            if _af is not None:
                alpha = max(float(_af), alpha)
            _ac = _pol.get("alpha_ceiling")
            if _ac is not None:
                alpha = min(float(_ac), alpha)
            if abs(alpha - _alpha_before) > 1e-6:
                trace["stages"].append(
                    f"axis_alpha_clamp({_intent_axis}:{_alpha_before:.3f}->{alpha:.3f})"
                )
            _axis_policy_applied = True
            # Stash policy on intent for downstream stages
            intent["_axis_policy"] = dict(_pol)
        except Exception as _ax_pol_e:
            log.warning("R39-B axis policy fail: %s", _ax_pol_e)
    if not _axis_policy_applied:
        intent["_axis_policy"] = {}

    # ─── R40-C: Query→Axis preference extraction ──────────────────────────
    # Rule-based extractor produces axis weights from query text + genres.
    # Stashed on intent for: (a) count_active_aspects boost, (b) per-axis
    # scoring stage right after cooccur. Empty dict = no signal, skip stage.
    if (os.getenv("V2_QUERY_AXIS_SCORING") or "1").strip() == "1":
        try:
            from backend.intent_classes import extract_axis_preferences as _extract_axes
            _qax_pref = _extract_axes(query, intent)
            if _qax_pref:
                intent["_query_axis_pref"] = _qax_pref
                trace["query_axis_pref"] = {k: round(v, 3) for k, v in _qax_pref.items()}
        except Exception as _qax_e:
            log.warning("R40-C extract_axis_preferences fail: %s", _qax_e)

    # ─── R43-A: Query Semantic Profile (41-axis vector) ───────────────────
    # Maximum-coverage profile across tone/cognitive/pacing/visual/theme/
    # setting/motif/audience axes. Drives R43-B spec_tier (continuous alpha)
    # + R43-C profile dim suppression. Token bags VN + EN ensure universal
    # query coverage without LLM cost.
    if (os.getenv("V2_QUERY_SEMANTIC_PROFILE") or "1").strip() == "1":
        try:
            from backend.intent_classes import compute_query_semantic_profile as _qsp_fn
            _qsp = _qsp_fn(query, intent)
            if _qsp:
                intent["_query_semantic_profile"] = _qsp
                trace["query_semantic_profile"] = {
                    k: round(v, 3) for k, v in sorted(_qsp.items(), key=lambda kv: -kv[1])[:8]
                }
        except Exception as _qsp_e:
            log.warning("R43-A query_semantic_profile fail: %s", _qsp_e)

    # ─── R43-B: Continuous clarity-based alpha (replaces R38-A piecewise) ─
    # Universal handler: every query (high spec / medium / vague) gets alpha
    # via continuous formula based on dominance + volume + distinctness +
    # cleanness. Respects R39-B axis policy floor (fetch ≥0.70) as backstop.
    # When V2_CLARITY_ALPHA=0, falls back to R38-A piecewise + R39-B clamp.
    if (os.getenv("V2_CLARITY_ALPHA") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            from backend.intent_classes import compute_query_clarity as _qc_fn
            _qsp_dict = intent.get("_query_semantic_profile") or {}
            _qc = _qc_fn(query, intent, _qsp_dict)
            _clarity_alpha = float(_qc["alpha"])
            # Respect R39-B axis policy floor as backstop (fetch should not drop
            # below 0.70 even if clarity is low).
            _ax_pol_for_floor = intent.get("_axis_policy") or {}
            _af2 = _ax_pol_for_floor.get("alpha_floor")
            if _af2 is not None and _clarity_alpha < float(_af2):
                _clarity_alpha = float(_af2)
            _alpha_pre_clarity = alpha
            alpha = _clarity_alpha
            intent["_query_clarity"] = _qc
            trace["query_clarity"] = {
                "clarity": _qc["clarity"], "alpha": _qc["alpha"],
                "tier": _qc["tier"], "breakdown": _qc["breakdown"],
            }
            if abs(alpha - _alpha_pre_clarity) > 1e-6:
                trace["stages"].append(
                    f"clarity_alpha({_qc['tier']}:{_alpha_pre_clarity:.3f}->{alpha:.3f})"
                )
        except Exception as _qc_e:
            log.warning("R43-B clarity_alpha fail: %s", _qc_e)

    # R46-A — Query Archetype layer (orthogonal to intent_class + intent_axis).
    # Modulates 7 strategy knobs (alpha_floor, diversity_lambda_scale,
    # watchability_weight, etc.) from a single source of truth.
    if (os.getenv("V2_QUERY_ARCHETYPE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            from backend.intent_classes import (
                derive_query_archetype as _derive_archetype,
                derive_archetype_subtype as _derive_subtype,
                get_archetype_policy as _get_archetype_policy,
            )
            _archetype = _derive_archetype(
                intent, query, intent.get("_query_clarity") or {}
            )
            intent["_query_archetype"] = _archetype
            # R52-B — annotate sub-archetype (MOOD_BROWSE_RELAX when query
            # carries explicit relaxation tokens). Merged policy gives tighter
            # alpha ceiling + heavier anchor + curated quality + modern era.
            _mood_soft_on = (
                os.getenv("V2_MOOD_SOFT_SUBTYPE") or "1"
            ).strip().lower() in ("1", "true", "yes", "on")
            _subtype = (
                _derive_subtype(_archetype, intent, query) if _mood_soft_on else None
            )
            intent["_archetype_subtype"] = _subtype
            intent["_archetype_policy"] = _get_archetype_policy(_archetype, _subtype)
            if _subtype:
                trace["stages"].append(
                    f"query_archetype={_archetype}→{_subtype}"
                )
            else:
                trace["stages"].append(f"query_archetype={_archetype}")
            # Re-clamp alpha against archetype floor (LOOKUP=0.80 etc.)
            _arc_floor = intent["_archetype_policy"].get("alpha_floor")
            if _arc_floor is not None and alpha < float(_arc_floor):
                _alpha_pre_arc = alpha
                alpha = float(_arc_floor)
                trace["stages"].append(
                    f"archetype_alpha_floor({_archetype}:{_alpha_pre_arc:.3f}->{alpha:.3f})"
                )
            # R48-A — alpha CEILING per archetype. Floor lifts vague queries
            # toward query (so we don't drown in profile); ceiling caps mood/
            # discovery queries so query never crushes profile. Both clamps
            # apply, in this order: floor first, then ceiling.
            if (os.getenv("V2_ARCHETYPE_ALPHA_RANGE") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            ):
                _arc_ceiling = intent["_archetype_policy"].get("alpha_ceiling")
                if _arc_ceiling is not None and alpha > float(_arc_ceiling):
                    _alpha_pre_ceil = alpha
                    alpha = float(_arc_ceiling)
                    trace["stages"].append(
                        f"archetype_alpha_ceiling({_archetype}:{_alpha_pre_ceil:.3f}->{alpha:.3f})"
                    )
        except Exception as _arc_e:
            log.warning("R46-A query_archetype fail: %s", _arc_e)
            intent["_query_archetype"] = None
            intent["_archetype_policy"] = {}

    p_vec_used = False
    recent_used = False
    drift_score: Optional[float] = None
    gamma_recent: Optional[float] = None
    if user_id and alpha < 1.0:
        try:
            from backend.profile_embedding import get_store
            _emb_store = get_store(embeddings)
            p_vec = _emb_store.get(user_id)
        except Exception as e:
            log.warning("v2 profile_embedding fail: %s", e)
            p_vec = None
            _emb_store = None
        # Round 26-B — Sequential recent_intent vector (SASRec-lite).
        # Compose profile_side = γ_profile * p_vec + (1-γ_profile) * recent_vec
        # where γ_profile tunes từ drift score (cosine distance).
        rec_vec = None
        if (os.getenv("V2_RECENT_INTENT") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        ) and _emb_store is not None:
            try:
                from backend.user_behavior_store import store as _bstore
                rec_vec = _emb_store.compute_recent_intent_vector(
                    user_id, _bstore,
                    tau_days=float(os.getenv("V2_RECENT_TAU_DAYS") or "14.0"),
                    top_n=int(os.getenv("V2_RECENT_TOP_N") or "10"),
                    min_events=int(os.getenv("V2_RECENT_MIN_EVENTS") or "3"),
                )
                if rec_vec is not None and p_vec is not None:
                    try:
                        cos = float(np.dot(rec_vec, p_vec))
                        drift_score = max(0.0, 1.0 - cos)
                    except Exception:
                        drift_score = None
                    # γ_profile tune từ drift: drift>0.4 → γ=0.3 (recent dom),
                    # drift<0.2 → γ=0.7 (profile dom). Linear interp giữa.
                    if drift_score is not None:
                        if drift_score >= 0.4:
                            gamma_recent = 0.7  # recent_weight
                        elif drift_score <= 0.2:
                            gamma_recent = 0.3
                        else:
                            # interp [0.2, 0.4] → [0.3, 0.7]
                            gamma_recent = 0.3 + (drift_score - 0.2) * 2.0
            except Exception as e:
                log.warning("v2 R26-B recent_intent fail: %s", e)
                rec_vec = None

        # Compose profile_side vector
        profile_side = None
        if p_vec is not None and rec_vec is not None and gamma_recent is not None:
            gp = 1.0 - gamma_recent  # profile weight
            ps = gp * p_vec + gamma_recent * rec_vec
            psn = float(np.linalg.norm(ps))
            if psn > 1e-12:
                profile_side = ps / psn
                recent_used = True
        elif p_vec is not None:
            profile_side = p_vec
        elif rec_vec is not None:
            profile_side = rec_vec
            recent_used = True

        # R38-B3: blend user taste vector (averaged BGE embed of high-rated
        # films) vào profile_side. Captures user's *watched* preferences
        # (Fight Club / Inception / Shawshank vibe) beyond LLM-summary text.
        taste_used = False
        taste_w_eff = 0.0
        if (os.getenv("V2_TASTE_VECTOR") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        ):
            try:
                # R53-F — base default 0.40 → 0.55. Audit confirmed taste
                # vector influence was muted by intent_axis multiplier (fetch
                # scale=0.50 yielded effective w=0.20 on "animated comedy").
                # Bumping base lifts that to 0.275 with fetch, 0.358 hybrid,
                # 0.77 explore (capped). Personalization gains directly.
                taste_w_eff = float(os.getenv("V2_TASTE_VECTOR_WEIGHT") or "0.55")
            except ValueError:
                taste_w_eff = 0.55
            # R39-B: axis policy multiplier
            _ax_pol = intent.get("_axis_policy") or {}
            _tv_scale = float(_ax_pol.get("taste_vec_scale", 1.0))
            taste_w_eff = max(0.0, min(1.0, taste_w_eff * _tv_scale))
            # R53-F — subtype override (e.g., MOOD_BROWSE_RELAX wants stronger
            # taste lean). ARCHETYPE_POLICY_OVERRIDES dict adds taste_blend_boost
            # multiplier on top of the axis-scaled value. Default 1.0 = no change.
            _ap_tv = intent.get("_archetype_policy") or {}
            _tb_boost = float(_ap_tv.get("taste_blend_boost") or 1.0)
            taste_w_eff = max(0.0, min(1.0, taste_w_eff * _tb_boost))
        if taste_w_eff > 0 and user_id:
            try:
                from backend.user_taste_vector import get_cached_taste_vector
                from backend.user_behavior_store import store as _bstore_t
                t_vec = get_cached_taste_vector(user_id, embeddings, _bstore_t)
                if t_vec is not None and profile_side is not None and t_vec.shape == profile_side.shape:
                    mix = (1.0 - taste_w_eff) * profile_side + taste_w_eff * t_vec
                    mn = float(np.linalg.norm(mix))
                    if mn > 1e-12:
                        profile_side = mix / mn
                        taste_used = True
                elif t_vec is not None and profile_side is None:
                    # No profile vec → use taste alone as profile_side.
                    profile_side = t_vec
                    taste_used = True
            except Exception as e:
                log.warning("v2 taste_vec blend fail: %s", e)

        # ─── R43-C: Profile Dim Suppression on explicit mood ──────────
        # When query has explicit light/dark mood AND zero opposing signal,
        # blend profile_side toward query direction BEFORE final alpha-blend.
        # Prevents ml_23 cerebral profile pulling Inception/Fight Club
        # semantics into "Phim hài hước vui nhộn" comedy query.
        if profile_side is not None and (
            os.getenv("V2_PROFILE_DIM_SUPPRESS") or "1"
        ).strip().lower() in ("1", "true", "yes", "on"):
            try:
                _mood_exp = intent.get("_query_mood_explicit")
                _sem = intent.get("_query_semantic_profile") or {}
                _suppress = False
                if _mood_exp == "light":
                    # Query is light; suppress when query has no dark/cerebral signal
                    if (_sem.get("dark", 0) < 0.20
                            and _sem.get("cerebral", 0) < 0.20
                            and _sem.get("melancholy", 0) < 0.20):
                        _suppress = True
                elif _mood_exp == "dark":
                    if (_sem.get("feel_good", 0) < 0.20
                            and _sem.get("fun", 0) < 0.20
                            and _sem.get("family_friendly", 0) < 0.20):
                        _suppress = True
                if _suppress:
                    # R48-B — Axis-aware reweight replaces the global
                    # `profile_suppress factor:0.40` hammer. The old behavior
                    # blended ALL of profile_side toward q_arr at 40%, which
                    # killed BOTH conflicting axes (dark for a light query —
                    # correct) AND aligned ones (smartness/realism/taste-
                    # anchor — wrong: we want them to keep teen-romance out of
                    # top-5 for users like ml_23). New behavior: only attenuate
                    # the AXIS COMPONENT of profile_side that conflicts with
                    # the explicit mood, keep the orthogonal-to-mood component
                    # intact. Implementation: project profile_side onto q_arr
                    # for the mood-conflict component, scale that projection,
                    # add back the residual unchanged.
                    _reweight_on = (
                        os.getenv("V2_PROFILE_AXIS_REWEIGHT") or "1"
                    ).strip().lower() in ("1", "true", "yes", "on")
                    try:
                        _supp_factor = float(os.getenv("V2_PROFILE_SUPPRESS_FACTOR") or "0.40")
                    except ValueError:
                        _supp_factor = 0.40
                    if _reweight_on:
                        try:
                            _conflict_scale = float(
                                os.getenv("V2_PROFILE_REWEIGHT_CONFLICT") or "0.45"
                            )
                        except ValueError:
                            _conflict_scale = 0.45
                        # Decompose: proj = (profile · q_hat) * q_hat is the
                        # "facing-query" part of profile. The residual orthogonal
                        # to q carries smartness/realism/taste flavor that does
                        # NOT conflict with the mood direction. We attenuate the
                        # CONFLICTING side (negative projection — i.e. profile
                        # points away from query) while leaving orthogonal +
                        # aligned components untouched.
                        _qn = float(np.linalg.norm(q_arr))
                        if _qn > 1e-12:
                            _q_hat = q_arr / _qn
                            _proj_scalar = float(np.dot(profile_side, _q_hat))
                            _proj = _proj_scalar * _q_hat
                            _ortho = profile_side - _proj
                            # If profile points AWAY from query (negative
                            # projection) on a mood-explicit query, that
                            # negative component is the conflicting half —
                            # attenuate it. Aligned positive projection +
                            # orthogonal axes pass through.
                            if _proj_scalar < 0:
                                _proj = _proj * _conflict_scale
                            _reweighted = _proj + _ortho
                            _pn = float(np.linalg.norm(_reweighted))
                            if _pn > 1e-12:
                                profile_side = _reweighted / _pn
                                trace["stages"].append(
                                    f"profile_axis_reweight(mood:{_mood_exp},"
                                    f"conflict_scale:{_conflict_scale:.2f},"
                                    f"proj:{_proj_scalar:.3f})"
                                )
                    else:
                        # Legacy R43-C behavior — kept for rollback.
                        _profile_pulled = (1.0 - _supp_factor) * profile_side + _supp_factor * q_arr
                        _pn = float(np.linalg.norm(_profile_pulled))
                        if _pn > 1e-12:
                            profile_side = _profile_pulled / _pn
                            trace["stages"].append(
                                f"profile_suppress(mood:{_mood_exp},factor:{_supp_factor:.2f})"
                            )
            except Exception as _ps_e:
                log.warning("R43-C/R48-B profile_reweight fail: %s", _ps_e)

        if profile_side is not None:
            blended = alpha * q_arr + (1.0 - alpha) * profile_side
            bn = float(np.linalg.norm(blended))
            if bn > 1e-12:
                q_arr = blended / bn
                p_vec_used = (p_vec is not None)
        if recent_used and drift_score is not None and gamma_recent is not None:
            trace["stages"].append(
                f"recent_intent(drift:{drift_score:.2f},gamma_recent:{gamma_recent:.2f})"
            )
        elif recent_used:
            trace["stages"].append("recent_intent(profile_unavailable)")
        if taste_used:
            trace["stages"].append(f"taste_vec_blended(w:{taste_w_eff:.2f})")
    q_vec = q_arr.tolist()
    trace["profile_blend"] = {
        "alpha_query": round(alpha, 3),
        "applied": p_vec_used,
        "adaptive": has_rich_profile,
        "base_alpha": base_alpha,
        "query_dominant": (bool(query_mood_explicit) or bool(query_topic_explicit)
                           or is_freshness_q),
        "query_mood_explicit": query_mood_explicit,
        "query_topic_explicit": query_topic_explicit,
        # Round 16 — multi-knob telemetry
        "multiknob": _use_multiknob,
        "spec_score": (round(spec_score, 3) if spec_score is not None else None),
        "beta_penalty": round(beta_penalty, 3),
        "gamma_axes": (round(gamma_axes, 3) if gamma_axes is not None else None),
        "rich_override": rich_override_applied,
        # R38-A: piecewise curve telemetry
        "alpha_curve": (knobs.get("_alpha_curve") if _use_multiknob and isinstance(knobs, dict) else "n/a"),
        "alpha_seg": (knobs.get("_alpha_seg") if _use_multiknob and isinstance(knobs, dict) else "n/a"),
        # R39-A: intent axis (fetch / explore / hybrid)
        "intent_axis": _intent_axis,
        # R39-B: axis policy applied?
        "axis_policy_applied": _axis_policy_applied,
    }
    # Stash knobs on intent for downstream stages (penalty, axes blend).
    intent["_knob_beta"] = beta_penalty
    intent["_knob_gamma"] = gamma_axes

    t = time.time()
    # Pre-filter by iso_langs nếu user gõ rõ ngôn ngữ (vd "phim hay han quoc" → ko).
    # Lý do: query enriched bằng themes/auteur EN có thể pull non-Korean lên rank cao,
    # khiến top-K bị non-Korean dominate. Hard_filter post-retrieve loại 60-70%
    # candidates → masterpieces Korean (Memories of Murder rank 87 toàn cục) bị
    # cắt khỏi pool. Pre-filter qua FAISS metadata cho phép trả về retrieval_k
    # ứng viên CHỈ ngôn ngữ user muốn → masterpieces được nhường chỗ.
    if iso_langs:
        iso_set = {str(x).lower() for x in iso_langs}
        meta_filter = lambda md: str(md.get("language", "")).lower() in iso_set
        # Khi pre-filter theo language, pool ngôn ngữ thường nhỏ (~2k phim Hàn).
        # Cosine BGE rank masterpieces thấp (Memories of Murder rank 945/1798)
        # vì keywords field highly specific (Hwaseong+1986+serial-killer). Để
        # masterpieces có cơ hội surface, retrieve sâu hơn (k=2000) — quality_gate
        # + axes_blend + LLM rerank phía sau sẽ chọn ra masterpieces từ pool.
        deep_k = max(int(retrieval_k) * 5, 2000)
        docs_scored = vector_db.similarity_search_with_score_by_vector(
            q_vec,
            k=deep_k,
            filter=meta_filter,
            fetch_k=max(deep_k * 10, 20000),
        )
    else:
        docs_scored = vector_db.similarity_search_with_score_by_vector(
            q_vec, k=int(retrieval_k)
        )
    trace["timings_ms"]["faiss_search"] = int((time.time() - t) * 1000)

    # FAISS L2 distance → lower is better. Convert to similarity 0..1 với exp(-d/2).
    raw: List[Dict[str, Any]] = []
    for doc, dist in docs_scored:
        m = doc.metadata or {}
        try:
            sim = float(np.exp(-float(dist) / 2.0))
        except Exception:
            sim = 0.5
        raw.append({
            "movie": m.get("movie") or "",
            "language": m.get("language") or "",
            "year": m.get("year"),
            "popularity": m.get("popularity"),
            "score": m.get("score"),
            "synopsis": m.get("synopsis"),
            "poster_path": m.get("poster_path"),
            "ranking_score": round(sim, 4),
            "retrieval_score": round(sim, 4),
            "_doc_text": doc.page_content,
        })

    # ─── R39-D: Hybrid HyDE pool relaxation ─────────────────────────────────
    # For hybrid axis only — pool bị canon-locked vào 1 cluster (ml_23 gold case:
    # "chinese_wuxia_romance_action"). HyDE-lite generates 2 alt phrasings →
    # FAISS retrieve top-60 each → UNION với main pool. Broader retrieval
    # surfaces phim đúng taste nhưng outside canon registry (Infernal Affairs,
    # Shadow, The Assassin cho ml_23). Cached 1h per (user, query) — không
    # tốn LLM repeat. fetch/explore axis skip (fetch: explicit, explore:
    # Round 25-B path already runs).
    if (
        _intent_axis == "hybrid"
        and (os.getenv("V2_HYBRID_HYDE") or "1").strip() == "1"
    ):
        _hyde_top_k = int(os.getenv("V2_HYBRID_HYDE_TOP_K") or "60")
        _hyde_scale = float(os.getenv("V2_HYBRID_HYDE_INJECT_SCALE") or "0.85")
        try:
            _hyde_variants = _expand_ambiguous_query(
                query or "", profile, [], user_id=user_id,
            )[:2]
        except Exception as _hyde_e:
            log.warning("R39-D hyde generate fail: %s", _hyde_e)
            _hyde_variants = []
        _hyde_added = 0
        if _hyde_variants:
            _seen_titles = {str(c.get("movie") or "").lower() for c in raw}
            for _hx in _hyde_variants:
                if not _hx:
                    continue
                try:
                    _hx_vec = _embed_query_cached(embeddings, str(_hx)).tolist()
                    if iso_langs:
                        _iso_set = {str(x).lower() for x in iso_langs}
                        _mf = lambda md, _s=_iso_set: str(md.get("language", "")).lower() in _s
                        _hx_docs = vector_db.similarity_search_with_score_by_vector(
                            _hx_vec, k=_hyde_top_k, filter=_mf,
                            fetch_k=max(_hyde_top_k * 10, 600),
                        )
                    else:
                        _hx_docs = vector_db.similarity_search_with_score_by_vector(
                            _hx_vec, k=_hyde_top_k,
                        )
                except Exception as _hx_e:
                    log.warning("R39-D hyde retrieve fail: %s", _hx_e)
                    continue
                for _hd, _hdist in _hx_docs:
                    _hm = _hd.metadata or {}
                    _ht = str(_hm.get("movie") or "").strip()
                    if not _ht or _ht.lower() in _seen_titles:
                        continue
                    try:
                        _hsim = float(np.exp(-float(_hdist) / 2.0))
                    except Exception:
                        _hsim = 0.5
                    _hscaled = round(_hsim * _hyde_scale, 4)
                    raw.append({
                        "movie": _ht,
                        "language": _hm.get("language") or "",
                        "year": _hm.get("year"),
                        "popularity": _hm.get("popularity"),
                        "score": _hm.get("score"),
                        "synopsis": _hm.get("synopsis"),
                        "poster_path": _hm.get("poster_path"),
                        "ranking_score": _hscaled,
                        "retrieval_score": _hscaled,
                        "_doc_text": _hd.page_content,
                        "_hyde_injected": True,
                    })
                    _seen_titles.add(_ht.lower())
                    _hyde_added += 1
            trace["stages"].append(
                f"hybrid_hyde(variants:{len(_hyde_variants)},added:{_hyde_added})"
            )

    # Đính kèm genres từ df để filter & MMR
    if movies_df is not None and "genres" in movies_df.columns:
        title_to_genres = dict(zip(movies_df["title"].astype(str), movies_df["genres"].astype(str)))
        for c in raw:
            c["genres"] = title_to_genres.get(c["movie"], "")
    # vote_count (không có trong FAISS metadata, lookup từ movies_df cho quality gate)
    if movies_df is not None and "vote_count" in movies_df.columns:
        title_to_votes = dict(zip(movies_df["title"].astype(str), movies_df["vote_count"]))
        for c in raw:
            v = title_to_votes.get(c["movie"])
            try:
                c["vote_count"] = int(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0
            except (TypeError, ValueError):
                c["vote_count"] = 0
    # director (lookup để LLM reason không phải bịa khi missing)
    if movies_df is not None and "director" in movies_df.columns:
        title_to_dir = dict(zip(movies_df["title"].astype(str), movies_df["director"].astype(str)))
        for c in raw:
            d = title_to_dir.get(c["movie"], "")
            if d and d.strip().lower() != "nan":
                c["director"] = d
    # media_kind (FAISS metadata chưa carry trường này → lookup từ df để filter
    # TV series cho movie-only profile mà không phải rebuild FAISS).
    # Round 17 — Title-collision fix (same root cause as Ballerina trap).
    # "Home Alone" có 2 entries: KO id=1000065282 (kind=tv, reality show "I Live
    # Alone") + EN id=771 (kind=movie, classic 1990). dict(zip(title, kind))
    # keep LAST → trả về 'movie' cho cả 2 → KO TV escape excl_tv filter →
    # reality show lọt vào MOVIE recommendations. Fix: composite key (title, lang).
    if movies_df is not None and "media_kind" in movies_df.columns:
        _titles = movies_df["title"].astype(str)
        _langs = (movies_df["original_language"].astype(str)
                  if "original_language" in movies_df.columns
                  else [""] * len(movies_df))
        _keys = [(str(t).strip().lower(), str(l).strip().lower()) for t, l in zip(_titles, _langs)]
        kind_by_tl = dict(zip(_keys, movies_df["media_kind"].astype(str)))
        # Fallback dict by title-only cho candidate có language="" (FAISS missing lang).
        title_to_kind = dict(zip(_titles, movies_df["media_kind"].astype(str)))
        for c in raw:
            t = str(c.get("movie") or "").strip().lower()
            l = str(c.get("language") or "").strip().lower()
            k = kind_by_tl.get((t, l)) or title_to_kind.get(c.get("movie") or "", "")
            c["media_kind"] = str(k).strip().lower() if k else ""

    trace["stages"].append(f"faiss_retrieved={len(raw)}")

    # ---- 3z. Round 32-G — BM25 sparse retrieval + RRF fusion.
    # Citation: Cormack 2009 RRF (SIGIR). Dense+sparse complementary —
    # keyword-explicit queries (director, character, exact title) underperform
    # in pure FAISS. BM25 catches lexical, RRF merges rankings.
    # Effect: boost candidates strong in BOTH retrievers ahead of dense-only.
    if (os.getenv("V2_BM25_ENABLE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and raw:
        try:
            from backend.bm25_retrieval import get_bm25_retriever, rrf_fuse
            _bm25 = get_bm25_retriever()
            if _bm25.is_built():
                try:
                    _bm25_topk = int(os.getenv("V2_BM25_TOP_K") or "240")
                    _rrf_k = int(os.getenv("V2_BM25_RRF_K") or "60")
                except ValueError:
                    _bm25_topk, _rrf_k = 240, 60
                # Use enriched query_text for BM25 (matches FAISS input semantics)
                _bm25_results = _bm25.search(search_text, top_k=_bm25_topk)
                # Build df-index for FAISS results from raw[i].id
                _faiss_id_to_idx: Dict[int, int] = {}
                for i_local, c in enumerate(raw):
                    try:
                        _id = int(c.get("id") or c.get("movie_id") or 0)
                        if _id:
                            _faiss_id_to_idx[_id] = i_local
                    except (TypeError, ValueError):
                        pass
                # Map BM25 df_idx → film id → check overlap with raw
                _bm25_overlapped_titles: set = set()
                _bm25_new_count = 0
                for _df_i, _bm_s in _bm25_results[:_bm25_topk]:
                    _bm_id = _bm25.lookup_id(_df_i)
                    _bm_title = _bm25.lookup_title(_df_i)
                    if _bm_id in _faiss_id_to_idx:
                        _bm25_overlapped_titles.add(_bm_title.lower())
                    elif _bm_title and movies_df is not None:
                        # Add to raw pool nếu không trùng (chỉ top-50 BM25-only để không inflate)
                        if _bm25_new_count >= 50:
                            continue
                        # Lookup row in movies_df by id
                        try:
                            _new_rows = movies_df[movies_df["id"] == _bm_id]
                            if not _new_rows.empty:
                                _row = _new_rows.iloc[0]
                                raw.append({
                                    "id": int(_row.get("id") or 0),
                                    "movie": str(_row.get("title") or ""),
                                    "language": str(_row.get("original_language") or ""),
                                    "year": _row.get("year"),
                                    "genres": str(_row.get("genres") or ""),
                                    "popularity": float(_row.get("popularity") or 0),
                                    "ranking_score": 0.4,  # mid-tier base
                                    "_bm25_only": True,
                                    "_bm25_score": float(_bm_s),
                                })
                                _bm25_new_count += 1
                        except Exception:
                            pass
                # RRF fusion bonus on candidates that overlap both
                if _bm25_overlapped_titles:
                    for c in raw:
                        _ct = str(c.get("movie") or "").lower()
                        if _ct in _bm25_overlapped_titles:
                            c["ranking_score"] = round(
                                float(c.get("ranking_score") or 0.0) + 0.04, 4
                            )
                            c["_rrf_overlap"] = 1
                trace["stages"].append(
                    f"bm25_retrieved={len(_bm25_results)},"
                    f"rrf_fused(both:{len(_bm25_overlapped_titles)},"
                    f"bm25_only:{_bm25_new_count})"
                )
            else:
                trace["stages"].append("bm25_skipped(index_not_built)")
        except Exception as e:
            log.warning("v2 R32-G BM25 fail: %s", e)

    # ---- 4. Hard filters.
    t = time.time()
    filtered = apply_hard_filters(
        raw,
        iso_langs=iso_langs,
        exclude_genres_lower=exclude_g,
        include_genres_lower=include_g,
        min_year=min_y if isinstance(min_y, int) else None,
        max_year=max_y if isinstance(max_y, int) else None,
        exclude_kinds=exclude_kinds,
    )
    trace["timings_ms"]["hard_filter"] = int((time.time() - t) * 1000)
    trace["stages"].append(
        f"after_hard_filter={len(filtered)}"
        + (" (excl_tv)" if exclude_kinds else " (incl_tv)")
    )

    # Fallback: filter loại sạch → nới iso/year để không trả rỗng.
    if not filtered:
        log.info("v2: hard filter loại hết %d candidates — fallback bỏ iso/year.", len(raw))
        filtered = apply_hard_filters(
            raw, iso_langs=[], exclude_genres_lower=exclude_g,
            include_genres_lower=include_g, min_year=None, max_year=None,
            exclude_kinds=exclude_kinds,
        )
        trace["stages"].append(f"fallback_relaxed={len(filtered)}")

    # Animation force-inject từ movies_df khi pool quá nhỏ (genre-locked,
    # FAISS retrieve không pull animation vì query có tokens "dark" pollute).
    # Tương tự cơ chế Oscar canon — bypass FAISS limitation bằng df direct.
    if is_animation_q and len(filtered) < top_k * 4 and movies_df is not None:
        gcol = "genres" if "genres" in movies_df.columns else None
        if gcol is not None:
            anim_mask = movies_df[gcol].astype(str).str.lower().str.contains("animation", na=False)
            anim_rows = movies_df[anim_mask].copy()
            # Sort by quality: vote_count desc then score desc
            if "vote_count" in anim_rows.columns and "score" in anim_rows.columns:
                anim_rows = anim_rows.sort_values(by=["vote_count", "score"], ascending=False)
            already_titles = {str(c.get("movie") or "").strip().lower() for c in filtered}
            cap = max(top_k * 5, 50)
            n_inj = 0
            for _, row in anim_rows.head(cap * 2).iterrows():  # iterate more, filter by media_kind
                title = str(row.get("title", "")).strip()
                tl = title.lower()
                if not title or tl in already_titles:
                    continue
                # Skip TV unless TV explicitly requested
                mk = str(row.get("media_kind", "") or "").strip().lower()
                if exclude_kinds and mk in {str(k).lower() for k in exclude_kinds}:
                    continue
                _yr = row.get("year")
                try:
                    _yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
                except (TypeError, ValueError):
                    _yr_int = None
                new_rec = {
                    "movie": title,
                    "language": str(row.get("original_language") or ""),
                    "year": _yr_int,
                    "popularity": float(row.get("popularity") or 0.0),
                    "score": float(row.get("score") or 0.0),
                    "synopsis": str(row.get("overview") or ""),
                    "poster_path": str(row.get("poster_path") or ""),
                    "ranking_score": 0.75,
                    "retrieval_score": 0.5,
                    "genres": str(row.get(gcol) or ""),
                    "vote_count": int(row.get("vote_count") or 0),
                    "director": str(row.get("director") or ""),
                    "media_kind": mk,
                    "_force_anim": True,
                }
                filtered.append(new_rec)
                already_titles.add(tl)
                n_inj += 1
                if n_inj >= cap:
                    break
            trace["stages"].append(f"anim_force_inject={n_inj}")

    # Family animation canon + preschool penalty — fire CHO MỌI animation query
    # (không chỉ khi pool nhỏ). Move ra khỏi `if filtered < top_k * 4` block.
    if is_animation_q and movies_df is not None and filtered:
        # Intent class overrides — force family canon, skip cerebral/smartfun cho
        # FUN_ANIMATION class dù profile mature (query > profile cho retrieval cũng).
        _ic_cfg = intent.get("_intent_class_config") or {}
        _ret_pol = _ic_cfg.get("retrieval_policy") or {}
        _force_family = bool(_ret_pol.get("force_family_canon"))
        _skip_cerebral = bool(_ret_pol.get("skip_cerebral_canon"))
        # R53-D — profile-conditional cerebral canon skip. When the class
        # policy sets `skip_cerebral_canon_if_intel_lt: T`, the skip only
        # fires for users below intel threshold T. This lets us preserve
        # the family-default behavior while letting cerebral users
        # (intel_density >= T) see Anomalisa / Paprika / Perfect Blue / etc.
        # injected on FUN_ANIMATION queries. Reuses existing intel_density
        # numeric in llm_profile (R49-A axis vector also reads it).
        _intel_thresh = _ret_pol.get("skip_cerebral_canon_if_intel_lt")
        if _intel_thresh is not None and not _skip_cerebral:
            try:
                _llm_p_d = profile.get("llm_profile") if isinstance(profile, dict) else None
                _llm_p_d = _llm_p_d if isinstance(_llm_p_d, dict) else (profile or {})
                _u_intel_for_skip = float(_llm_p_d.get("intellectual_density") or 0.0)
            except (TypeError, ValueError):
                _u_intel_for_skip = 0.0
            try:
                _intel_thresh_f = float(_intel_thresh)
            except (TypeError, ValueError):
                _intel_thresh_f = 0.60
            if _u_intel_for_skip < _intel_thresh_f:
                _skip_cerebral = True
            else:
                # Annotate so the trace stage can show user passed threshold
                intent["_cerebral_canon_unlocked"] = round(_u_intel_for_skip, 2)
        _skip_smartfun = bool(_ret_pol.get("skip_smartfun_canon"))
        _suppress_axes = list(_ret_pol.get("suppress_dislike_axes") or [])
        # Build effective_profile để bypass _user_avoids_family_canon khi cần.
        if _force_family or _suppress_axes:
            _effective_profile = dict(profile or {})
            _llm = _effective_profile.get("llm_profile") if isinstance(
                _effective_profile.get("llm_profile"), dict) else _effective_profile
            if isinstance(_llm, dict):
                _llm_copy = dict(_llm)
                _dislike = dict(_llm_copy.get("dislike_axes") or {})
                for ax in _suppress_axes:
                    _dislike[ax] = 0.0
                _llm_copy["dislike_axes"] = _dislike
                # Cũng giảm 2 trục density / moral_complexity (signal mature thứ 2)
                if _force_family:
                    _llm_copy["intellectual_density"] = min(
                        float(_llm_copy.get("intellectual_density", 0.5) or 0.5), 0.5)
                    _llm_copy["moral_complexity"] = min(
                        float(_llm_copy.get("moral_complexity", 0.5) or 0.5), 0.5)
                _llm_copy["avoid_tones"] = []
                if _effective_profile.get("llm_profile"):
                    _effective_profile["llm_profile"] = _llm_copy
                else:
                    _effective_profile = _llm_copy
            _canon_profile = _effective_profile
        else:
            _canon_profile = profile

        n_fam = inject_family_animation_canon(
            filtered, movies_df=movies_df, exclude_kinds=exclude_kinds,
            profile=_canon_profile,
            iso_langs=iso_langs or None,
        )
        if n_fam:
            trace["stages"].append(f"family_animation_canon={n_fam}")
        else:
            reason = "profile_mature" if not _force_family else "no_inject_needed"
            trace["stages"].append(f"family_animation_canon=skipped({reason})")
        # Cerebral animation canon — chạy song song (chỉ inject khi profile mature)
        # SKIP nếu class.skip_cerebral_canon (FUN_ANIMATION) trừ khi R53-D
        # profile-conditional unlock (user intellectual_density >= threshold).
        if _skip_cerebral:
            trace["stages"].append("cerebral_animation_canon=skipped(class_policy)")
        else:
            _unlock_intel = intent.get("_cerebral_canon_unlocked")
            n_cer = inject_cerebral_animation_canon(
                filtered, movies_df=movies_df, exclude_kinds=exclude_kinds,
                profile=profile,
                iso_langs=iso_langs or None,
            )
            if n_cer:
                if _unlock_intel is not None:
                    trace["stages"].append(
                        f"cerebral_animation_canon={n_cer}(unlocked_intel:{_unlock_intel})"
                    )
                else:
                    trace["stages"].append(f"cerebral_animation_canon={n_cer}")
        # Smart-fun animation canon — bridge cluster (vui-có-depth) cho user mature
        if _skip_smartfun:
            trace["stages"].append("smartfun_animation_canon=skipped(class_policy)")
        else:
            n_sf = inject_smartfun_animation_canon(
                filtered, movies_df=movies_df, exclude_kinds=exclude_kinds,
                profile=profile,
                iso_langs=iso_langs or None,
            )
            if n_sf:
                trace["stages"].append(f"smartfun_animation_canon={n_sf}")

        # Preschool penalty — skip nếu user explicit "trẻ em"/"thiếu nhi"/"em bé"
        _is_kids_intent = bool(re.search(
            r"trẻ\s*em|tre\s*em|thiếu\s*nhi|thieu\s*nhi|em\s*bé|em\s*be|"
            r"preschool|toddler|kids?\b|cho\s*trẻ|cho\s*tre|mầm\s*non|mam\s*non",
            (query or "").lower() + " " + (refinement or "").lower(),
        ))
        if not _is_kids_intent:
            n_preschool = 0
            for c in filtered:
                title_low = str(c.get("movie", "")).strip().lower()
                if title_low in _PRESCHOOL_TITLES:
                    base = float(c.get("ranking_score", 0.5) or 0.5)
                    c["ranking_score"] = round(base * 0.40, 4)  # -60%
                    c["_preschool_penalty"] = True
                    n_preschool += 1
            if n_preschool:
                trace["stages"].append(f"preschool_penalty={n_preschool}")

    # Director force-inject — query mention director name → lookup df.director
    # và inject phim của director đó với high ranking. Bypass FAISS limitation
    # khi query "phim christopher nolan" KHÔNG retrieve Inception/Tenet/Dunkirk.
    _detected_dirs = detect_directors_in_query(query, refinement)
    if _detected_dirs and movies_df is not None and "director" in movies_df.columns:
        already_titles = {str(c.get("movie") or "").strip().lower() for c in filtered}
        n_dir_inj = 0
        for dname in _detected_dirs[:3]:  # cap 3 directors
            dmask = movies_df["director"].astype(str).str.lower().str.contains(
                dname.replace("-", " ").replace(" ", "[- ]?"), na=False, regex=True,
            )
            dir_rows = movies_df[dmask].copy()
            if "vote_count" in dir_rows.columns and "score" in dir_rows.columns:
                dir_rows = dir_rows.sort_values(by=["vote_count", "score"], ascending=False)
            for _, row in dir_rows.head(20).iterrows():
                title = str(row.get("title", "")).strip()
                tl = title.lower()
                if not title or tl in already_titles:
                    continue
                mk = str(row.get("media_kind", "") or "").strip().lower()
                if exclude_kinds and mk in {str(k).lower() for k in exclude_kinds}:
                    continue
                _yr = row.get("year")
                try:
                    _yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
                except (TypeError, ValueError):
                    _yr_int = None
                new_rec = {
                    "movie": title,
                    "language": str(row.get("original_language") or ""),
                    "year": _yr_int,
                    "popularity": float(row.get("popularity") or 0.0),
                    "score": float(row.get("score") or 0.0),
                    "synopsis": str(row.get("overview") or ""),
                    "poster_path": str(row.get("poster_path") or ""),
                    "ranking_score": 0.90,  # high — director match cực mạnh
                    "retrieval_score": 0.5,
                    "genres": str(row.get("genres") or ""),
                    "vote_count": int(row.get("vote_count") or 0),
                    "director": str(row.get("director") or ""),
                    "media_kind": mk,
                    "_force_director": dname,
                }
                filtered.append(new_rec)
                already_titles.add(tl)
                n_dir_inj += 1
        if n_dir_inj:
            trace["stages"].append(f"director_force_inject={n_dir_inj}({','.join(_detected_dirs[:3])})")

    if not filtered:
        filtered = raw  # absolute last resort

    # ---- 4b. Quality gate (loại noise titles: Putin/xXx/Persona/Echoes/Twelve).
    # Áp dụng khi pool còn lớn (> top_k * 4) bất kể iso_langs — query EN không
    # có country (psychological thriller, sci-fi) vẫn cần lọc noise. Ngưỡng
    # mềm hơn (votes>=20 score>=20) khi không có iso để không cắt phim ngoại
    # ngữ tốt mà ít vote như Cure, Sonatine.
    # Asymmetric relax v2: chỉ relax mv (votes) ở tier 1; tier 2 nới cả ms (score)
    # nhưng KHÔNG bao giờ dưới floor 20/20 cho iso queries. Thay vì halve cả 2,
    # ưu tiên FAISS expansion trước.
    _QGATE_VOTE_FLOOR_ISO = 30
    _QGATE_SCORE_FLOOR_ISO = 20.0
    # R37-G4 — Skip gate khi pool đã nhỏ (hard filter đã đủ constraint).
    # Default giữ logic cũ (top_k * 4 ≈ 20); env override để bump threshold cao
    # hơn nếu user thấy gate cắt quá nhiều niche films.
    try:
        _qgate_min_pool = int(os.getenv("V2_QUALITY_GATE_MIN_POOL") or str(top_k * 4))
    except ValueError:
        _qgate_min_pool = top_k * 4
    if len(filtered) > _qgate_min_pool:
        if is_oscar_q:
            # Oscar query → ngưỡng cao bắt acclaimed films (Schindler's List,
            # Forrest Gump, Parasite, Godfather, Birdman, Spotlight, Moonlight)
            mv = 5000
            ms = 65.0
        elif iso_langs:
            try:
                mv = int(os.getenv("V2_MIN_VOTES", "50"))
            except ValueError:
                mv = 50
            try:
                ms = float(os.getenv("V2_MIN_SCORE", "25"))
            except ValueError:
                ms = 25.0
        else:
            mv = 20
            ms = 20.0
        # Freshness query → tighten gate (user yêu cầu mainstream/best, không
        # phải niche film). Min votes cao hơn để lọc obscure films như Enemy.
        if is_freshness_q and iso_langs:
            mv = max(mv, 100)
            ms = max(ms, 30.0)
        gate_tier = 0
        # Adaptive relax — asymmetric: tier 1 chỉ relax votes (giữ score floor),
        # tier 2 mới relax cả 2. Vote thấp = audience reach thấp, không sao;
        # score thấp = critically weak, dễ là noise → giữ floor 20 cứng.
        # R53-C — also trigger relax for pool collapse cases without strict
        # filters (iso_langs / year). Audit found "animated comedy" had 49
        # post-gate which is just below target_pool=60 → without strict
        # filters, the relax was previously skipped → cerebral indie animation
        # (Mind Game, Paprika tier) was permanently dropped.
        _r53_pool_min_floor = (
            os.getenv("V2_POOL_MIN_FLOOR_RELAX") or "1"
        ).strip().lower() in ("1", "true", "yes", "on")
        _relax_trigger = (min_y or max_y or iso_langs) or _r53_pool_min_floor
        if not is_oscar_q and _relax_trigger:
            preview = apply_quality_gate(filtered, min_votes=mv, min_score=ms,
                                          keep_at_least=0)
            target_pool = max(top_k * 8, 60)
            if len(preview) < target_pool:
                # Tier 1: chỉ relax votes
                floor_mv = _QGATE_VOTE_FLOOR_ISO if iso_langs else 10
                mv = max(mv // 2, floor_mv)
                gate_tier = 1
                preview2 = apply_quality_gate(filtered, min_votes=mv, min_score=ms,
                                               keep_at_least=0)
                # Tier 2: relax cả ms nhưng giữ floor 20 cho iso
                if len(preview2) < max(top_k * 6, 40):
                    floor_ms = _QGATE_SCORE_FLOOR_ISO if iso_langs else 12.0
                    ms = max(ms * 0.75, floor_ms)
                    gate_tier = 2
        before = len(filtered)
        filtered = apply_quality_gate(filtered, min_votes=mv, min_score=ms,
                                       keep_at_least=max(top_k * 2, 8))
        trace["stages"].append(
            f"quality_gate={before}->{len(filtered)} (votes>={mv} score>={ms:.1f}"
            + (f" tier={gate_tier}" if gate_tier else "")
            + ")"
        )

    # ---- 4a-0. Round 26-A — Reference-Films FAISS Expansion.
    # Broaden recall qua FAISS lookup từ profile.reference_films. Áp dụng
    # HYDRA black-box personalization (arxiv 2406.02888) + TransAct V2
    # lifelong sequence pattern. Inject AFTER quality_gate nhưng TRƯỚC
    # hard_mood/concept_density/topic_mismatch để injected films vẫn pass
    # mood/topic guards (giữ ý định query primary).
    # Round 26-D — Social CF: aggregate top films từ related users, augment
    # reference_films với discount ×0.5 (default OFF — V2_SOCIAL_CF=0).
    if (os.getenv("V2_REF_FILM_EXPANSION") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            _ref_top_k = int(os.getenv("V2_REF_FILM_TOP_K") or "50")
            _ref_max = int(os.getenv("V2_REF_FILM_MAX") or "6")
            _ref_inject = int(os.getenv("V2_REF_FILM_INJECT") or "25")
        except ValueError:
            _ref_top_k, _ref_max, _ref_inject = 50, 6, 25
        _social_refs: Optional[List[Tuple[str, float]]] = None
        if (os.getenv("V2_SOCIAL_CF") or "0").strip().lower() in (
            "1", "true", "yes", "on"
        ) and user_id:
            try:
                from backend.user_behavior_store import store as _bstore_sc
                _social_refs = _bstore_sc.get_related_top_films(
                    user_id, top_per_user=3, max_users=5,
                )
            except Exception as e:
                log.warning("v2 R26-D social_refs load fail: %s", e)
                _social_refs = None
        try:
            _ref_info = _expand_via_reference_films(
                profile=profile,
                embeddings=embeddings,
                vector_db=vector_db,
                movies_df=movies_df,
                base_pool=filtered,
                top_k_per_ref=_ref_top_k,
                max_refs=_ref_max,
                max_inject=_ref_inject,
                social_refs=_social_refs,
                social_discount=float(os.getenv("V2_SOCIAL_DISCOUNT") or "0.5"),
                iso_langs=iso_langs,
                exclude_kinds=exclude_kinds,
            )
            if _ref_info.get("refs"):
                trace["stages"].append(
                    f"ref_film_expansion(refs:{_ref_info['refs']},"
                    f"injected:{_ref_info['injected']},"
                    f"overlap_boosted:{_ref_info['overlap_boosted']},"
                    f"social_added:{_ref_info.get('social_added', 0)},"
                    f"iso_filtered:{_ref_info.get('iso_filtered', 0)})"
                )
        except Exception as e:
            log.warning("v2 ref_film_expansion fail: %s", e)

    # ---- 4a-0a. R38-C — User taste-vector candidate retrieval.
    # Parallel path: aggregate user's high-rated films → taste vector → FAISS
    # top-k. Surface candidates matching user TASTE (cerebral / realistic /
    # character-driven) even when query says "Chinese action romance". Ref_film
    # expansion is narrow (5-6 explicit films); taste-vector is broad (15-film
    # avg). Both contribute orthogonally. Inject at scale 0.55x so query
    # relevance still wins on ties.
    if (
        (os.getenv("V2_USER_TASTE_RETRIEVAL") or "1").strip().lower()
        in ("1", "true", "yes", "on")
        and user_id
    ):
        try:
            _ut_top_k = int(os.getenv("V2_USER_TASTE_TOP_K") or "1000")
            _ut_inject = int(os.getenv("V2_USER_TASTE_INJECT") or "150")
            _ut_overlap = float(os.getenv("V2_USER_TASTE_OVERLAP_BOOST") or "0.08")
            _ut_scale = float(os.getenv("V2_USER_TASTE_INJECT_SCALE") or "0.55")
        except ValueError:
            _ut_top_k, _ut_inject, _ut_overlap, _ut_scale = 1000, 150, 0.08, 0.55
        # R39-B: axis policy multiplier — explore lifts inject, fetch dampens
        _axp = intent.get("_axis_policy") or {}
        _ut_axis_mul = float(_axp.get("user_taste_inject_scale", 1.0))
        _ut_inject = max(0, int(_ut_inject * _ut_axis_mul))
        _ut_scale = max(0.0, min(1.0, _ut_scale * _ut_axis_mul))
        try:
            _ut_info = _expand_via_user_taste(
                user_id,
                embeddings=embeddings,
                vector_db=vector_db,
                movies_df=movies_df,
                base_pool=filtered,
                top_k=_ut_top_k,
                max_inject=_ut_inject,
                iso_langs=iso_langs,
                exclude_kinds=exclude_kinds,
                boost_overlap=_ut_overlap,
                inject_scale=_ut_scale,
            )
            if _ut_info.get("taste_vec_ok"):
                trace["stages"].append(
                    f"user_taste_retrieval(injected:{_ut_info['injected']},"
                    f"boosted:{_ut_info['boosted']},"
                    f"iso_filtered:{_ut_info['iso_filtered']})"
                )
        except Exception as e:
            log.warning("v2 user_taste_retrieval fail: %s", e)

    # ---- 4a-0b. R29-F — Query-driven canon expansion.
    # Inject canonical films matching intent signature (e.g., zh+Action+Romance
    # → wuxia canon: House of Flying Daggers, Crouching Tiger, Hero, etc.).
    # Generic via `pick_query_canon_key` lookup. Canon films marked protected
    # → survive evidence_gate downstream. Source: query-based canonical
    # injection (analog Amazon "Implicit Query Parsing" SIGIR 2023).
    if (os.getenv("V2_QUERY_CANON") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and movies_df is not None:
        try:
            _qc_key = pick_query_canon_key(intent)
            if _qc_key:
                # R33-F — detect modern cue trong query gốc; nếu fire, log warning
                # và downgrade canon protection thành soft hint. Evidence_gate
                # vẫn drop được canon items không match intent thực.
                _is_modern_query = detect_modern_cue(query)
                _canon_soft = (os.getenv("V2_CANON_PROTECT_SOFT") or "1").strip().lower() in (
                    "1", "true", "yes", "on"
                )
                # R40-A — axis-aware canon weighting. Hybrid query "trung quốc
                # hành động lãng mạn" KHÔNG cho 25 wuxia anchors lấn pool
                # (0.95 baseline → 0.38, +0.50 boost → +0.15). Fetch query
                # "Hero Zhang Yimou wuxia" giữ canon full strength. Explore
                # query skips canon entirely (≤epsilon both sides).
                _canon_axis_on = (os.getenv("V2_CANON_AXIS_POLICY") or "1").strip().lower() in (
                    "1", "true", "yes", "on"
                )
                _axis_pol_canon = intent.get("_axis_policy") or {}
                _canon_max_inject_eff: Optional[int] = None
                _canon_max_boost_eff: Optional[int] = None
                if _canon_axis_on:
                    # Allow per-axis env overrides for tuning without touching policy dict.
                    _axis_name = intent.get("_intent_axis") or "hybrid"
                    _env_inject_key = f"V2_CANON_{_axis_name.upper()}_INJECT_SCALE"
                    _env_boost_key = f"V2_CANON_{_axis_name.upper()}_BOOST_SCALE"
                    try:
                        _inj_scale = float(os.getenv(_env_inject_key) or _axis_pol_canon.get("canon_inject_scale", 1.0))
                    except ValueError:
                        _inj_scale = float(_axis_pol_canon.get("canon_inject_scale", 1.0))
                    try:
                        _boost_scale = float(os.getenv(_env_boost_key) or _axis_pol_canon.get("canon_boost_scale", 1.0))
                    except ValueError:
                        _boost_scale = float(_axis_pol_canon.get("canon_boost_scale", 1.0))
                    # R41-B: hard caps from policy (hybrid: max_inject=8, max_boost=3).
                    _mi_pol = _axis_pol_canon.get("canon_max_inject")
                    if isinstance(_mi_pol, (int, float)) and _mi_pol > 0:
                        _canon_max_inject_eff = int(_mi_pol)
                    _mb_pol = _axis_pol_canon.get("canon_max_existing_boost")
                    if isinstance(_mb_pol, (int, float)) and _mb_pol > 0:
                        _canon_max_boost_eff = int(_mb_pol)
                    # R41-B3: dynamic shrink — when query has rich axis prefs (≥3),
                    # user is in explore mindset, canon contributes less.
                    if (os.getenv("V2_CANON_DYNAMIC_SHRINK") or "1").strip().lower() in (
                        "1", "true", "yes", "on"
                    ):
                        _qax_n = len(intent.get("_query_axis_pref") or {})
                        if _qax_n >= 3:
                            _inj_scale *= 0.5
                            _boost_scale *= 0.5
                            if _canon_max_inject_eff:
                                _canon_max_inject_eff = max(1, _canon_max_inject_eff // 2)
                            if _canon_max_boost_eff:
                                _canon_max_boost_eff = max(1, _canon_max_boost_eff // 2)
                            trace.setdefault("canon_dynamic_shrink", {})["axes"] = _qax_n
                            trace["canon_dynamic_shrink"]["factor"] = 0.5
                else:
                    _inj_scale = 1.0
                    _boost_scale = 1.0
                # Explore axis: both scales tiny → skip canon entirely to free
                # pool slots for taste/HyDE candidates.
                if _inj_scale < 0.05 and _boost_scale < 0.05:
                    trace["stages"].append(
                        f"query_canon(skipped,axis:{intent.get('_intent_axis')})"
                    )
                else:
                    n_qc = inject_romcom_canon(
                        filtered,
                        movies_df=movies_df,
                        exclude_kinds=exclude_kinds,
                        canon_key=_qc_key,
                        iso_langs=iso_langs or None,
                        profile=profile,
                        inject_score_scale=_inj_scale,
                        boost_score_scale=_boost_scale,
                        max_inject=_canon_max_inject_eff,
                        max_existing_boost=_canon_max_boost_eff,
                    )
                    # Mark all injected as protected so evidence_gate keeps them
                    # (unless modern cue + soft mode → keep as hint only).
                    # R40-A: when canon scaled down for hybrid axis, DON'T hard-protect
                    # — let evidence_gate drop weak canon matches.
                    _qc_set_lower = {s.lower() for s in _CANON_REGISTRY.get(_qc_key, frozenset())}
                    _hard_protect = (
                        not (_is_modern_query and _canon_soft)
                        and _inj_scale >= 0.80
                    )
                    for _c_qc in filtered:
                        _ttl = str(_c_qc.get("movie") or "").strip().lower()
                        if _ttl in _qc_set_lower:
                            if _hard_protect:
                                _c_qc["protected"] = True
                            _c_qc["_query_canon"] = _qc_key
                    if n_qc:
                        _stage_msg = f"query_canon({_qc_key}:{n_qc}"
                        if _is_modern_query:
                            _stage_msg += ",modern_cue:protect_soft"
                        if _canon_axis_on and (_inj_scale != 1.0 or _boost_scale != 1.0):
                            _stage_msg += f",axis:{intent.get('_intent_axis')},inj:{_inj_scale:.2f},boost:{_boost_scale:.2f}"
                        _stage_msg += ")"
                        trace["stages"].append(_stage_msg)
        except Exception as e:
            log.warning("v2 query_canon fail: %s", e)

    # ---- 4a-1. Hard mood exclusion (Round 13) cho light classes.
    # LIGHT_ROMANCE / COZY_FEELGOOD / FUN_ANIMATION reject candidates có aug_mood
    # match dark/violent/abuse/manipulation. Bad Guy / Anomalisa / Sausage Party
    # bị drop khỏi pool.
    try:
        _ic_cfg_hme = intent.get("_intent_class_config") or {}
        n_hme = apply_hard_mood_exclusion(
            filtered, intent_class_config=_ic_cfg_hme,
            movies_df=movies_df, top_k=top_k,
        )
        if n_hme > 0:
            trace["stages"].append(f"hard_mood_exclude={n_hme}")
        elif n_hme == -1:
            trace["stages"].append("hard_mood_exclude=reverted_pool_small")
    except Exception as e:
        log.warning("v2 hard_mood_exclude fail: %s", e)

    # ---- 4a-1b. R47-D — Archetype-driven era filter.
    # MOOD_BROWSE excludes pre-1980 (Silent / Classic Hollywood era unlikely
    # to match modern "phim lãng mạn giải trí" vibe). DISCOVERY excludes
    # pre-1990 (lean modern). LOOKUP keeps all eras (user typed specific
    # title). Safety: revert if drop would push pool < top_k*4.
    # Protected canon items + user.similar_to references are exempted.
    if (os.getenv("V2_ARCHETYPE_ERA_FILTER") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            _ap_era = intent.get("_archetype_policy") or {}
            _min_yr_raw = _ap_era.get("excluded_min_year")
            if _min_yr_raw is not None and filtered:
                _min_yr_arc = int(_min_yr_raw)
                _safe_min_era = max(top_k * 4, 20)
                _filt_post: List[Dict[str, Any]] = []
                _drop_era = 0
                for _c_e in filtered:
                    if _c_e.get("protected") or _c_e.get("_protected_canon") or _c_e.get("_oscar_canon"):
                        _filt_post.append(_c_e)
                        continue
                    _yr_e = _c_e.get("year") or _c_e.get("release_year")
                    try:
                        _yr_e_int = int(_yr_e) if _yr_e is not None else 9999
                    except (TypeError, ValueError):
                        _yr_e_int = 9999
                    if _yr_e_int < _min_yr_arc:
                        _drop_era += 1
                    else:
                        _filt_post.append(_c_e)
                if _drop_era > 0 and len(_filt_post) >= _safe_min_era:
                    filtered = _filt_post
                    _arc_for_era = intent.get("_query_archetype") or "?"
                    trace["stages"].append(
                        f"archetype_era_filter({_arc_for_era},yr<{_min_yr_arc},drop:{_drop_era})"
                    )
                elif _drop_era > 0:
                    trace["stages"].append(
                        f"archetype_era_filter=reverted(drop:{_drop_era},safe:{_safe_min_era})"
                    )
        except Exception as _era_e:
            log.warning("R47-D archetype_era_filter fail: %s", _era_e)

    # ---- 4a-2. Round 28-A — Hard Evidence Gate.
    # Drop candidates không có evidence cho intent.include_genres trong
    # overview + aug_themes + aug_mood. Bypass nếu include_genres rỗng.
    # Bypass nếu V2_EVIDENCE_GATE=0.
    # Mục đích: chặn Golden Lotus (CSV tag Action nhưng overview erotic
    # drama) khỏi top-5.
    #
    # Pre-populate aug_themes/aug_mood/genres on candidates trước khi gate
    # (chúng chưa được attach ở pipeline stage này — chỉ có ở LLM rerank prep).
    if (os.getenv("V2_EVIDENCE_GATE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered:
        try:
            _evgate_threshold = float(
                os.getenv("V2_EVIDENCE_THRESHOLD") or "0.40"
            )
            # Pre-populate aug fields from movies_df
            if movies_df is not None:
                try:
                    _tcol_eg = movies_df["title"].astype(str)
                    _ath_eg = (
                        dict(zip(_tcol_eg, movies_df["aug_themes"].astype(str)))
                        if "aug_themes" in movies_df.columns else {}
                    )
                    _amd_eg = (
                        dict(zip(_tcol_eg, movies_df["aug_mood"].astype(str)))
                        if "aug_mood" in movies_df.columns else {}
                    )
                    _gen_eg = (
                        dict(zip(_tcol_eg, movies_df["genres"].astype(str)))
                        if "genres" in movies_df.columns else {}
                    )
                    _ov_eg = (
                        dict(zip(_tcol_eg, movies_df["overview"].astype(str)))
                        if "overview" in movies_df.columns else {}
                    )
                    # Round 30-A — pre-populate precomputed strength columns
                    # cho fast-path trong _candidate_evidence_score. Mỗi col
                    # là pandas Series có thể NaN cho rows chưa precompute.
                    _strength_maps: Dict[str, Dict[str, Any]] = {}
                    for _scol in (
                        "romance_strength", "action_strength", "crime_strength",
                        "thriller_strength", "horror_strength", "comedy_strength",
                        "drama_strength", "scifi_strength",
                    ):
                        if _scol in movies_df.columns:
                            _strength_maps[_scol] = dict(zip(_tcol_eg, movies_df[_scol]))
                    for _c_eg in filtered:
                        _t_eg = str(_c_eg.get("movie") or "")
                        if not _c_eg.get("aug_themes"):
                            _c_eg["aug_themes"] = _ath_eg.get(_t_eg, "")
                        if not _c_eg.get("aug_mood"):
                            _c_eg["aug_mood"] = _amd_eg.get(_t_eg, "")
                        if not _c_eg.get("genres"):
                            _c_eg["genres"] = _gen_eg.get(_t_eg, "")
                        if not _c_eg.get("overview") and not _c_eg.get("synopsis"):
                            _c_eg["overview"] = _ov_eg.get(_t_eg, "")
                        for _scol, _smap in _strength_maps.items():
                            if _c_eg.get(_scol) is None:
                                _v = _smap.get(_t_eg)
                                if _v is not None:
                                    _c_eg[_scol] = _v
                except Exception as _ee:
                    log.warning("v2 evidence_gate prepop fail: %s", _ee)
            filtered, _evgate_info = apply_hard_evidence_gate(
                filtered, intent,
                min_evidence_score=_evgate_threshold,
                top_k=top_k,
            )
            trace["stages"].append(
                f"evidence_gate(in:{_evgate_info['in']},"
                f"drop:{_evgate_info['drop']},"
                f"kept:{_evgate_info['kept']},"
                f"agg:{_evgate_info.get('aggregation', 'mean')},"
                f"thresh:{_evgate_info['threshold_used']},"
                f"relaxed:{_evgate_info['relaxed']})"
            )
            # R34-A — per-item snapshot post evidence_gate
            _snapshot_stage_fields(
                trace, filtered, "evidence_gate",
                fields=[
                    "_evidence_score", "_evidence_breakdown",
                    "_evidence_agg", "_evidence_min", "ranking_score",
                ],
                extra={"agg_mode": _evgate_info.get("aggregation", "mean")},
            )
        except Exception as e:
            log.warning("v2 evidence_gate fail: %s", e)

    # R29-D — Aspect balance bonus. Reward candidates với evidence trải đều
    # across required aspects; penalize one-sided. Cần `_evidence_breakdown`
    # đã populate bởi evidence_gate ngay trên. Generic.
    if (os.getenv("V2_ASPECT_BALANCE_BONUS") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered:
        try:
            try:
                _abb_max = float(os.getenv("V2_ASPECT_BALANCE_MAX") or "0.15")
            except ValueError:
                _abb_max = 0.15
            n_abb, n_abp = apply_aspect_balance_bonus(
                filtered, intent, boost_max=_abb_max,
            )
            if n_abb or n_abp:
                trace["stages"].append(
                    f"aspect_balance(boost:{n_abb},pen:{n_abp},max:{_abb_max:.2f})"
                )
            # R34-A — per-item snapshot post aspect_balance
            _snapshot_stage_fields(
                trace, filtered, "aspect_balance",
                fields=[
                    "_aspect_balance_bonus", "_aspect_balance_penalty",
                    "ranking_score",
                ],
            )
        except Exception as e:
            log.warning("v2 aspect_balance_bonus fail: %s", e)

    # ---- 4b. Concept density hard gate (Round 10).
    # Cut candidates với weighted Nolan-score < class.concept_density_min.
    # Áp dụng trước rerank để LLM không call lãng phí. Chỉ class cerebral set
    # min (DARK_CEREBRAL=1.8, CEREBRAL_SCI_FI=2.2, CEREBRAL_ACTION=2.5, NOIR=1.5).
    # COZY/FUN/LIGHT_ROMANCE/HUMAN_DRAMA: KHÔNG set → skip gate.
    # Fallback: nếu cut quá nhiều (after_n < top_k*2), revert sort by density desc.
    if os.getenv("V2_CONCEPT_DENSITY_GATE", "1") == "1":
        try:
            from backend.intent_classes import compute_concept_density_score
            _ic_density = intent.get("_intent_class")
            _ic_cfg_density = intent.get("_intent_class_config") or {}
            _min_density = (_ic_cfg_density.get("retrieval_policy") or {}).get("concept_density_min")
            if _min_density is not None and filtered:
                # Build aug_themes/aug_axes lookup từ movies_df (cùng pattern với
                # concept_alignment_penalty ở line 3406).
                _density_themes: Dict[str, str] = {}
                _density_axes: Dict[str, str] = {}
                if movies_df is not None:
                    _tcol = movies_df["title"].astype(str)
                    if "aug_themes" in movies_df.columns:
                        _density_themes = dict(zip(_tcol, movies_df["aug_themes"].astype(str)))
                    if "aug_axes" in movies_df.columns:
                        _density_axes = dict(zip(_tcol, movies_df["aug_axes"].astype(str)))
                scored: List[Tuple[float, Dict[str, Any]]] = []
                for c in filtered:
                    title = str(c.get("movie") or "")
                    th = _density_themes.get(title, "") or ""
                    ax = _density_axes.get(title, "") or ""
                    s = compute_concept_density_score(th, ax)
                    c["_concept_density"] = round(s, 3)
                    scored.append((s, c))
                before_g = len(filtered)
                passed = [c for s, c in scored if s >= float(_min_density)]
                # Safety: pool quá nhỏ → revert (giữ top N theo density desc).
                if len(passed) < max(top_k * 2, 8):
                    backup_n = max(top_k * 4, 20)
                    filtered = [c for _, c in sorted(scored, key=lambda kv: -kv[0])][:backup_n]
                    trace["stages"].append(
                        f"concept_density_gate={before_g}->{len(filtered)}({_ic_density},"
                        f"min={_min_density},reverted_pool_small)"
                    )
                else:
                    filtered = passed
                    trace["stages"].append(
                        f"concept_density_gate={before_g}->{len(filtered)}({_ic_density},min={_min_density})"
                    )
        except Exception as e:
            log.warning("v2 concept_density_gate fail: %s", e)

    # ---- 4c. Topic-mismatch filter (Round 11/13).
    # Round 13: HARD CUT mặc định (drop candidate). Fallback sang penalty -30%
    # nếu pool sẽ < top_k*2. Subtype canon được skip (trust canon disambiguated).
    if (query_topic_explicit
        and os.getenv("V2_TOPIC_EXPLICIT_GATE", "1") == "1"
        and filtered):
        try:
            n_topic = apply_topic_mismatch_penalty(
                filtered, query_topic=query_topic_explicit,
                movies_df=movies_df, top_k=top_k,
                hard_cut=True,
            )
            if n_topic == -1:
                trace["stages"].append(
                    f"topic_mismatch=reverted_coverage_low({query_topic_explicit})"
                )
            elif n_topic > 0:
                trace["stages"].append(
                    f"topic_mismatch_hard_cut={n_topic}({query_topic_explicit})"
                )
            elif n_topic < 0:
                trace["stages"].append(
                    f"topic_mismatch_penalty={-n_topic}({query_topic_explicit},fallback_small_pool)"
                )
        except Exception as e:
            log.warning("v2 topic_mismatch_penalty fail: %s", e)

    # ---- 5. CF blend (or R26-C co-occurrence backstop).
    cfw = cf_weight
    if cfw is None:
        try:
            cfw = float(os.getenv("V2_CF_WEIGHT", "0.35"))
        except ValueError:
            cfw = 0.35
    _cooccur_on = (os.getenv("V2_COOCCUR") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    t = time.time()
    _cooccur_avg_signal: float = 0.0  # Round 30-C — telemetry surface
    if _cooccur_on:
        # Round 26-C — Item-item co-occurrence boost thay LightGCN underfit.
        # Round 30-C — Fallback `reference_films` → `liked_items` khi empty,
        # tiered weight (strong vs weak overlap), diagnostic trace, telemetry.
        # NOTE: cooccur_store hiện chứa VN titles (built từ user_behavior_history
        # VN slugs) — candidate titles EN gặp title-mismatch. Bilingual mapping
        # defer R31; R30-C chỉ surface signal để debug.
        try:
            from backend.cooccur_store import get_cooccur_store
            _cstore = get_cooccur_store()
            _ref_titles = list((profile or {}).get("reference_films") or [])[:10]
            _ref_source = "reference_films"
            if not _ref_titles:
                _fallback_on = (os.getenv("V2_COOCCUR_FALLBACK_RECENT") or "1").strip().lower() in (
                    "1", "true", "yes", "on"
                )
                if _fallback_on:
                    # liked_items có shape {movie: weight}; lấy top-5 by weight.
                    _liked = (profile or {}).get("liked_items") or {}
                    if isinstance(_liked, dict) and _liked:
                        _ref_titles = [
                            t for t, _ in sorted(_liked.items(), key=lambda kv: -float(kv[1] or 0))
                        ][:10]
                        _ref_source = "liked_items_fallback"
            if _ref_titles and filtered:
                try:
                    _cw = float(os.getenv("V2_COOCCUR_WEIGHT") or "0.12")
                except ValueError:
                    _cw = 0.12
                # R39-B: axis policy multiplier
                _cw = _cw * float((intent.get("_axis_policy") or {}).get("cooccur_scale", 1.0))
                _tiered_on = (os.getenv("V2_COOCCUR_WEIGHT_TIERED") or "1").strip().lower() in (
                    "1", "true", "yes", "on"
                )
                try:
                    _thr_hi = float(os.getenv("V2_COOCCUR_THRESH_HIGH") or "0.30")
                    _thr_lo = float(os.getenv("V2_COOCCUR_THRESH_LOW") or "0.10")
                except ValueError:
                    _thr_hi, _thr_lo = 0.30, 0.10
                _n_boost = 0
                _n_matched = 0  # any cs>0, even sub-threshold
                _sum_score = 0.0
                for c in filtered:
                    title = str(c.get("movie") or "")
                    if not title:
                        continue
                    cs = _cstore.co_score(title, _ref_titles)
                    if cs > 0:
                        _n_matched += 1
                        # Tiered: strong overlap = full weight, weak = half. Avoids
                        # micro-boost noise from coincidental co-watch.
                        if _tiered_on:
                            if cs >= _thr_hi:
                                eff_w = _cw
                            elif cs >= _thr_lo:
                                eff_w = _cw * 0.5
                            else:
                                eff_w = 0.0  # below floor — skip
                        else:
                            eff_w = _cw
                        if eff_w > 0:
                            base = float(c.get("ranking_score") or 0.5)
                            c["ranking_score"] = round(base + eff_w * cs, 4)
                            c["_cooccur_score"] = round(cs, 4)
                            _n_boost += 1
                            _sum_score += cs
                if _n_boost:
                    avg = _sum_score / max(1, _n_boost)
                    _cooccur_avg_signal = float(avg)
                    trace["stages"].append(
                        f"cooccur_boost(touched:{_n_boost},avg:{avg:.3f},src:{_ref_source})"
                    )
                else:
                    # Round 32-D — Content cooccur fallback. Behavior signal=0
                    # (cold-start user OR sparse data). Try BGE film-film
                    # similarity matrix (precomputed via build_content_cooccur.py).
                    _content_fallback_on = (
                        os.getenv("V2_CONTENT_COOCCUR_FALLBACK") or "1"
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if _content_fallback_on:
                        try:
                            from backend.cooccur_store import get_content_cooccur_store
                            _ccstore = get_content_cooccur_store()
                            try:
                                _ccw = float(
                                    os.getenv("V2_CONTENT_COOCCUR_WEIGHT") or "0.08"
                                )
                            except ValueError:
                                _ccw = 0.08
                            _n_content = 0
                            _sum_content = 0.0
                            # R40-B: content threshold env-configurable (was hardcoded 0.30).
                            # Default 0.15 in .env unlocks weaker semantic matches when
                            # behavior cooccur silent (cold-start / Asian catalog gap).
                            try:
                                _cc_thresh = float(os.getenv("V2_CONTENT_COOCCUR_THRESH") or "0.30")
                            except ValueError:
                                _cc_thresh = 0.30
                            for c in filtered:
                                title = str(c.get("movie") or "")
                                if not title:
                                    continue
                                cs = _ccstore.co_score(title, _ref_titles)
                                if cs > _cc_thresh:
                                    base = float(c.get("ranking_score") or 0.5)
                                    c["ranking_score"] = round(base + _ccw * cs, 4)
                                    c["_content_cooccur_score"] = round(cs, 4)
                                    _n_content += 1
                                    _sum_content += cs
                            if _n_content:
                                _avg_content = _sum_content / _n_content
                                _cooccur_avg_signal = float(_avg_content)
                                trace["stages"].append(
                                    f"cooccur_boost(src:content_fallback,"
                                    f"touched:{_n_content},avg:{_avg_content:.3f})"
                                )
                            else:
                                trace["stages"].append(
                                    f"cooccur_boost=0(content_also_0,src:{_ref_source})"
                                )
                        except Exception as _ee:
                            log.warning("v2 R32-D content cooccur fail: %s", _ee)
                            trace["stages"].append(
                                f"cooccur_boost=0(no_overlap,src:{_ref_source})"
                            )
                    else:
                        trace["stages"].append(
                            f"cooccur_boost=0(no_overlap,src:{_ref_source})"
                        )
                # Round 30-C — always emit diag for future debug, regardless of outcome.
                trace["stages"].append(
                    f"cooccur_diag(refs:{len(_ref_titles)},matched:{_n_matched},boosted:{_n_boost})"
                )
                # R40-B: structured verbose dump for one-shot debugging.
                if (os.getenv("V2_COOCCUR_VERBOSE") or "0").strip().lower() in (
                    "1", "true", "yes", "on"
                ):
                    try:
                        _store_sample = list(_cstore._matrix.keys())[:5] if hasattr(_cstore, "_matrix") else []
                        _cc_size = 0
                        _cc_sample: List[str] = []
                        try:
                            _cc_size = len(_ccstore._matrix) if "_ccstore" in dir() else 0
                            _cc_sample = list(_ccstore._matrix.keys())[:5] if "_ccstore" in dir() else []
                        except Exception:
                            pass
                        trace["cooccur_debug"] = {
                            "refs": _ref_titles[:5],
                            "refs_source": _ref_source,
                            "filtered_count": len(filtered),
                            "filtered_sample": [c.get("movie") for c in filtered[:5]],
                            "behavior_store_size": len(_cstore._matrix) if hasattr(_cstore, "_matrix") else 0,
                            "behavior_store_sample": _store_sample,
                            "content_store_size": _cc_size,
                            "content_store_sample": _cc_sample,
                            "matched_n": _n_matched,
                            "boosted_n": _n_boost,
                            "weight_eff": round(_cw, 4),
                        }
                    except Exception as _ve:
                        log.warning("R40-B verbose dump fail: %s", _ve)
            else:
                trace["stages"].append("cooccur_boost=skipped(no_ref_or_pool)")
        except Exception as e:
            log.warning("v2 R26-C cooccur fail: %s, falling back to CF blend", e)
            blend_cf_score(filtered, user_id=user_id, weight=cfw)
            trace["stages"].append("cf_blended(cooccur_fallback)")
    else:
        blend_cf_score(filtered, user_id=user_id, weight=cfw)
        trace["stages"].append("cf_blended")
    trace["timings_ms"]["cf_blend"] = int((time.time() - t) * 1000)

    # ─── R40-C: Per-axis scoring from query→axis preferences ──────────────
    # Apply weighted-cosine score against candidate's `aug_axes` (8 axes
    # already populated in 35k catalog). Differentiates Dragon (action 0.85,
    # slow 0.4) vs Hero (action 0.7, slow 0.8, cerebral 0.6) when query says
    # "trung quốc hành động lãng mạn". Scaled by axis policy axes_scale.
    _qax_pref_active = intent.get("_query_axis_pref") or {}
    if _qax_pref_active and filtered and (os.getenv("V2_QUERY_AXIS_SCORING") or "1").strip() == "1":
        try:
            _qaxs_w = float(os.getenv("V2_QUERY_AXIS_WEIGHT") or "0.10")
        except ValueError:
            _qaxs_w = 0.10
        # Apply axis policy axes_scale (R39-B path)
        _qaxs_w *= float((intent.get("_axis_policy") or {}).get("axes_scale", 1.0))
        _n_qax_t = 0
        _max_qax_sim = 0.0
        _den_q = sum(_qax_pref_active.values()) or 1.0
        for c in filtered:
            try:
                _c_axes_raw = c.get("aug_axes")
                if isinstance(_c_axes_raw, str):
                    try:
                        _c_axes_raw = json.loads(_c_axes_raw)
                    except (ValueError, TypeError):
                        _c_axes_raw = None
                if not isinstance(_c_axes_raw, dict) or not _c_axes_raw:
                    continue
                _num = sum(
                    float(v) * float(_c_axes_raw.get(k, 0) or 0)
                    for k, v in _qax_pref_active.items()
                )
                _axis_sim = _num / _den_q
                if _axis_sim > 0.2:
                    _base = float(c.get("ranking_score") or 0.5)
                    c["ranking_score"] = round(_base + _qaxs_w * _axis_sim, 4)
                    c["_query_axis_sim"] = round(_axis_sim, 4)
                    _n_qax_t += 1
                    if _axis_sim > _max_qax_sim:
                        _max_qax_sim = _axis_sim
            except Exception:
                continue
        if _n_qax_t:
            trace["stages"].append(
                f"query_axis_score(axes:{len(_qax_pref_active)},touched:{_n_qax_t},"
                f"w:{_qaxs_w:.3f},max_sim:{_max_qax_sim:.3f})"
            )

    # ─── R44-D: Semantic Profile 41-axis Scoring (token presence boost) ───
    # Complements R40-C numeric aug_axes scoring. The 41-axis semantic profile
    # (R43-A) has tone/setting/motif/audience axes NOT in aug_axes — score by
    # token-presence on candidate's aug_themes + aug_mood + aug_style. Per
    # active query axis (weight ≥0.5), add small boost when candidate has any
    # token from that axis's bag.
    _qsp_for_score = intent.get("_query_semantic_profile") or {}
    if (_qsp_for_score and filtered
            and (os.getenv("V2_SEMANTIC_SCORING") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            )):
        try:
            from backend.intent_classes import AXIS_TOKEN_MAP_12 as _ATM
            _sem_w_base = float(os.getenv("V2_SEMANTIC_SCORING_WEIGHT") or "0.05")
        except (ValueError, ImportError):
            _ATM = {}
            _sem_w_base = 0.05
        # Scale by axis_policy axes_scale
        _sem_w = _sem_w_base * float((intent.get("_axis_policy") or {}).get("axes_scale", 1.0))
        # Only score axes with weight ≥0.5 (strong query intent)
        _active_qsp = {k: v for k, v in _qsp_for_score.items() if v >= 0.5 and k in _ATM}
        _n_sem_t = 0
        _sum_sem = 0.0
        for c in filtered:
            try:
                _aug_blob = " ".join((
                    str(c.get("aug_themes") or "").lower(),
                    str(c.get("aug_mood") or "").lower(),
                    str(c.get("aug_style") or "").lower(),
                    str(c.get("genres") or "").lower(),
                )).strip()
                if not _aug_blob:
                    continue
                _matched_axes_w = 0.0
                _matched_count = 0
                for ax, qw in _active_qsp.items():
                    toks = _ATM.get(ax) or []
                    # Use first 6 tokens for speed (top of each axis token bag)
                    if any(t in _aug_blob for t in toks[:6]):
                        _matched_axes_w += qw
                        _matched_count += 1
                if _matched_count:
                    _base = float(c.get("ranking_score") or 0.5)
                    # Normalize by total active weight for max boost ~= _sem_w
                    _norm = _matched_axes_w / max(0.1, sum(_active_qsp.values()))
                    c["ranking_score"] = round(_base + _sem_w * _norm, 4)
                    c["_semantic_axis_match"] = _matched_count
                    _n_sem_t += 1
                    _sum_sem += _norm
            except Exception:
                continue
        if _n_sem_t:
            trace["stages"].append(
                f"semantic_score(active:{len(_active_qsp)},touched:{_n_sem_t},"
                f"w:{_sem_w:.3f},avg_match:{_sum_sem/_n_sem_t:.2f})"
            )

    # ─── R41-A: User Anchor Score Blend ───────────────────────────────────
    # Boost candidates whose BGE embedding aligns with user_taste_vec (R38-B
    # average of user's liked films). Reuses `_taste_similarity` field set by
    # R38-C `_expand_via_user_taste` — no extra embedding compute. Default
    # weight 0.20 × axis taste_vec_scale. Profile-driven scoring, complement
    # to R40-C query-driven query_axis_score.
    # Why this exists: even with canon de-bias + query axes + visual cluster,
    # scoring stayed query-dominant for ml_23. User anchor lifts candidates
    # semantically close to user's taste centroid (cerebral/realistic for ml_23).
    if (os.getenv("V2_USER_ANCHOR_SCORE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered and user_id:
        try:
            _ua_w_env = float(os.getenv("V2_USER_ANCHOR_WEIGHT") or "0.20")
        except ValueError:
            _ua_w_env = 0.20
        _ua_w_eff = _ua_w_env * float((intent.get("_axis_policy") or {}).get("taste_vec_scale", 1.0))
        # R48-C — archetype-aware anchor weight. Live trace ml_23 "lãng mạn
        # giải trí" had user_anchor_score(avg_sim:0.798, w:0.100) — anchor
        # similarity was strong (0.798) but blend weight was a constant 0.10,
        # so the smart-romcom signal couldn't outrank teen-romance noise. The
        # archetype dispatches a better weight per query mode: LOOKUP=0.06
        # (query dominates), MOOD_BROWSE=0.22 (profile differentiates within
        # mood), DISCOVERY=0.30 (profile IS the signal).
        _arc_anchor_on = (
            os.getenv("V2_ARCHETYPE_ANCHOR_WEIGHT") or "1"
        ).strip().lower() in ("1", "true", "yes", "on")
        if _arc_anchor_on:
            _ap_anc = intent.get("_archetype_policy") or {}
            _arc_anchor_w = _ap_anc.get("anchor_weight")
            # R52-A — per-archetype env override takes precedence over both
            # the policy default and the global V2_USER_ANCHOR_WEIGHT. Lets
            # ops tune individual archetypes without code change.
            # R53-A — but ONLY when no sub-archetype is active. Sub-archetypes
            # (e.g., MOOD_BROWSE_RELAX) have already merged their override into
            # _archetype_policy via get_archetype_policy(arch, subtype), so the
            # subtype's anchor_weight (e.g., 0.40) MUST NOT be silently shadowed
            # by the per-archetype env (V2_ANCHOR_WEIGHT_MOOD=0.30). Audit found
            # this exact bug: subtype 0.40 → env shadow 0.30 → ×0.50 taste scale
            # = w:0.150 on live trace. Subtype wins precedence post-R53-A.
            _subtype = intent.get("_archetype_subtype")
            _arc_label = (intent.get("_query_archetype") or "").upper()
            if _arc_label and not _subtype:
                _env_key = f"V2_ANCHOR_WEIGHT_{_arc_label.replace('MOOD_BROWSE','MOOD').replace('THEME_DEEP','THEME')}"
                _env_anc = os.getenv(_env_key)
                if _env_anc:
                    try:
                        _arc_anchor_w = float(_env_anc)
                    except ValueError:
                        pass
            if _arc_anchor_w is not None:
                try:
                    _ua_w_eff = float(_arc_anchor_w) * float(
                        (intent.get("_axis_policy") or {}).get("taste_vec_scale", 1.0)
                    )
                except (TypeError, ValueError):
                    pass
        _n_ua = 0
        _sum_ua = 0.0
        for c in filtered:
            ts = c.get("_taste_similarity")
            if ts is None:
                continue
            try:
                tsf = float(ts)
            except (TypeError, ValueError):
                continue
            if tsf > 0.3:  # noise floor — weak taste alignment skipped
                base = float(c.get("ranking_score") or 0.5)
                c["ranking_score"] = round(base + _ua_w_eff * tsf, 4)
                c["_user_anchor_sim"] = round(tsf, 4)
                _n_ua += 1
                _sum_ua += tsf
        if _n_ua:
            trace["stages"].append(
                f"user_anchor_score(touched:{_n_ua},avg_sim:{_sum_ua/_n_ua:.3f},w:{_ua_w_eff:.3f})"
            )

    # ─── R53-E: Session recency boost — last-N watched anchor ──────────────
    # Audit found session signals only feed LLM extract_intent, never reach
    # ranking. Wire a lightweight recency anchor (BGE mean of last-N watched)
    # and boost candidates by cos(candidate_emb, recent_anchor) × small weight.
    # Independent of all-time taste_vec (which captures stable taste over
    # months); session recency captures "what user is in the mood for THIS
    # week". For ml_23 binging cerebral content recently → cerebral animation
    # in animation queries climbs further.
    if (os.getenv("V2_SESSION_RECENCY") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered and user_id:
        try:
            _sess_top_n = int(os.getenv("V2_SESSION_RECENT_N") or "20")
            _sess_boost_w = float(os.getenv("V2_SESSION_BOOST") or "0.08")
            _sess_tau_days = float(os.getenv("V2_SESSION_TAU_DAYS") or "14")
        except ValueError:
            _sess_top_n, _sess_boost_w, _sess_tau_days = 20, 0.08, 14.0
        try:
            _recent_titles = _bstore_t.get_recent_weighted_titles(
                user_id, tau_days=_sess_tau_days, top_n=_sess_top_n,
            )
        except Exception:
            _recent_titles = []
        if _recent_titles and embeddings is not None:
            try:
                import numpy as _np_sr
                from backend import embed_cache as _doc_ec_sr
                _rec_keys: List[str] = []
                _rec_titles_list: List[str] = []
                _rec_weights: List[float] = []
                for _ttl, _w in _recent_titles:
                    _ttl_s = str(_ttl or "").strip()
                    if not _ttl_s:
                        continue
                    _rec_titles_list.append(_ttl_s)
                    _rec_weights.append(float(_w))
                    _rec_keys.append(f"{_ttl_s}|")  # year unknown for behavior store
                _hits = _doc_ec_sr.doc_get_many(_rec_keys)
                _hit_embs: List[Any] = []
                _hit_weights: List[float] = []
                for _i_h, _k_h in enumerate(_rec_keys):
                    _v_h = _hits.get(_k_h)
                    if _v_h is not None:
                        _hit_embs.append(_v_h)
                        _hit_weights.append(_rec_weights[_i_h])
                if len(_hit_embs) >= 3:
                    _emb_arr = _np_sr.asarray(_hit_embs, dtype=_np_sr.float32)
                    _w_arr = _np_sr.asarray(_hit_weights, dtype=_np_sr.float32).reshape(-1, 1)
                    _w_arr = _w_arr / (_w_arr.sum() + 1e-9)
                    _recent_anchor = (_emb_arr * _w_arr).sum(axis=0)
                    _ra_norm = float(_np_sr.linalg.norm(_recent_anchor)) + 1e-9
                    _recent_anchor = _recent_anchor / _ra_norm
                    # Boost candidates with cached doc embeddings
                    _cand_keys: List[str] = []
                    _cand_refs: List[Dict[str, Any]] = []
                    for _c_sr in filtered:
                        _t_sr = str(_c_sr.get("movie") or "").strip()
                        _y_sr = str(_c_sr.get("year") or _c_sr.get("release_year") or "")
                        if _t_sr:
                            _cand_keys.append(f"{_t_sr}|{_y_sr}")
                            _cand_refs.append(_c_sr)
                    _cand_hits = _doc_ec_sr.doc_get_many(_cand_keys)
                    _n_boosted_sr = 0
                    _lift_sr = 0.0
                    for _key_sr, _cref in zip(_cand_keys, _cand_refs):
                        _emb_h = _cand_hits.get(_key_sr)
                        if _emb_h is None:
                            continue
                        _e_h = _np_sr.asarray(_emb_h, dtype=_np_sr.float32)
                        _en = float(_np_sr.linalg.norm(_e_h)) + 1e-9
                        _e_h = _e_h / _en
                        _cos_sr = float(_np_sr.dot(_e_h, _recent_anchor))
                        if _cos_sr > 0.0:
                            _base_sr = float(_cref.get("ranking_score") or 0.5)
                            _delta_sr = _sess_boost_w * _cos_sr
                            _cref["ranking_score"] = round(_base_sr + _delta_sr, 4)
                            _cref["_session_recency_boost"] = round(_cos_sr, 4)
                            _lift_sr += _delta_sr
                            _n_boosted_sr += 1
                    if _n_boosted_sr:
                        trace["stages"].append(
                            f"session_recency(top_n:{_sess_top_n},"
                            f"anchored:{len(_hit_embs)},boosted:{_n_boosted_sr},"
                            f"avg_lift:{(_lift_sr/_n_boosted_sr):.4f},w:{_sess_boost_w:.3f})"
                        )
            except Exception as _sr_e:
                log.warning("R53-E session_recency fail: %s", _sr_e)

    # ─── R49-C → R52-C: Personalization Score (explicit sub-score export) ─
    # Composite per-candidate score in [0,1] from 4 sources. R52-C re-tunes
    # the blend toward stronger axis signal (7-dim interpretable per R49
    # smoke ml_23 shows clear separation) and away from archetype_match
    # (string-contains heuristic, noisy). Default blend now:
    #   0.45 × cos(user_axis_vec, item_axis_vec)   # 7-axis fit (R49-A)  [+5pp]
    #   0.30 × _taste_similarity                    # BGE anchor (R41-A)
    #   0.20 × implicit_feedback_score(title)       # weighted history (R49-B)
    #   0.05 × archetype_match(user_arc, item_arc)  # llm_profile.archetype_class [-5pp]
    # All weights env-tunable via V2_PERS_W_AXIS / V2_PERS_W_TASTE /
    # V2_PERS_W_IMPLICIT / V2_PERS_W_ARCH. Sum normalized at runtime if drifted.
    # Annotates c["_personalization_score"] for composite-F consumption.
    # Standalone stage — does NOT mutate ranking_score (sort key stays
    # ranking_score until composite F wire flips it).
    if (os.getenv("V2_PERSONALIZATION_SCORE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered and user_id:
        try:
            # R52-C — read blend weights from env with R49-C re-tuned defaults
            try:
                _pw_axis = float(os.getenv("V2_PERS_W_AXIS") or "0.45")
                _pw_taste = float(os.getenv("V2_PERS_W_TASTE") or "0.30")
                _pw_imp = float(os.getenv("V2_PERS_W_IMPLICIT") or "0.20")
                _pw_arc = float(os.getenv("V2_PERS_W_ARCH") or "0.05")
            except ValueError:
                _pw_axis, _pw_taste, _pw_imp, _pw_arc = 0.45, 0.30, 0.20, 0.05
            _pw_sum = _pw_axis + _pw_taste + _pw_imp + _pw_arc
            if _pw_sum <= 0:
                _pw_axis, _pw_taste, _pw_imp, _pw_arc = 0.45, 0.30, 0.20, 0.05
                _pw_sum = 1.0
            if abs(_pw_sum - 1.0) > 0.02:
                # Renormalize silently (one-line warning) if env drift
                log.warning(
                    "R52-C pers weights sum=%.3f (drift>0.02); renormalizing",
                    _pw_sum,
                )
                _pw_axis /= _pw_sum
                _pw_taste /= _pw_sum
                _pw_imp /= _pw_sum
                _pw_arc /= _pw_sum
            from backend.user_axis_vector import (
                get_cached_axis_vector as _get_axis_vec,
                USER_AXES as _USER_AXES,
            )
            _ax_vec = _get_axis_vec(user_id, profile or {}, _bstore_t)
            intent["_user_axis_vec"] = _ax_vec
            # Precompute implicit feedback lookup once per request
            _imp_map = _bstore_t.compute_implicit_feedback_map(user_id) if hasattr(_bstore_t, "compute_implicit_feedback_map") else {}
            intent["_implicit_feedback_map"] = _imp_map
            # User archetype class from llm_profile (e.g. mixed_eclectic)
            _u_arc = str((profile or {}).get("archetype_class") or "").strip().lower()
            _user_ax_arr = [float(_ax_vec.get(k, 0.5)) for k in _USER_AXES]
            _u_norm = math.sqrt(sum(v * v for v in _user_ax_arr)) or 1.0
            _n_pers = 0
            _sum_pers = 0.0
            _top5_pers: List[float] = []
            for _c_p in filtered:
                # 1. Axis cosine
                _aug_p = _c_p.get("aug_axes") or {}
                if isinstance(_aug_p, str):
                    # already parsed elsewhere usually; defensive parse
                    try:
                        import ast as _ast_p
                        _aug_p = _ast_p.literal_eval(_aug_p) if _aug_p.strip() else {}
                    except Exception:
                        _aug_p = {}
                # Map item aug_axes (8 fields) → 7 user axes using same rule as user_axis_vector
                _intel_c = float(_aug_p.get("intellectual_density", 0.5) or 0.5)
                _realism_c = float(_aug_p.get("realism", 0.5) or 0.5)
                _popcorn_c = float(_aug_p.get("popcorn", 0.5) or 0.5)
                _slow_c = float(_aug_p.get("slow_burn", 0.5) or 0.5)
                _cerebral_c = float(_aug_p.get("cerebral", 0.5) or 0.5)
                _moral_c = float(_aug_p.get("moral_complexity", 0.5) or 0.5)
                _dialogue_c = float(_aug_p.get("dialogue_weight", 0.5) or 0.5)
                _action_c = float(_aug_p.get("action_intensity", 0.5) or 0.5)
                _themes_p = str(_c_p.get("aug_themes") or "").lower()
                _has_romance = any(
                    t in _themes_p for t in ("love", "romance", "lãng mạn", "lang man", "tình yêu", "tinh yeu")
                )
                _item_ax = [
                    _intel_c,                                              # smartness
                    _realism_c,                                            # realism
                    min(1.0, _popcorn_c * 0.6 + (1.0 - _slow_c) * 0.4),    # humor
                    min(1.0, _cerebral_c * 0.5 + (1.0 - _popcorn_c) * 0.5),# darkness
                    0.80 if _has_romance else 0.30,                        # romance
                    _action_c,                                             # action
                    min(1.0, _moral_c * 0.5 + _dialogue_c * 0.5),          # emotion
                ]
                _i_norm = math.sqrt(sum(v * v for v in _item_ax)) or 1.0
                _dot = sum(_user_ax_arr[i] * _item_ax[i] for i in range(len(_USER_AXES)))
                _axis_cos = _dot / (_u_norm * _i_norm)  # [0,1] for non-negative vecs

                # 2. Taste similarity (BGE anchor, R41-A field)
                _taste = float(_c_p.get("_taste_similarity") or 0.0)
                _taste = max(0.0, min(1.0, _taste))

                # 3. Implicit feedback for THIS title (likely 0 for fresh recs)
                _t_low = str(_c_p.get("movie") or "").strip().lower()
                _imp_v = float(_imp_map.get(_t_low, 0.0))

                # 4. Archetype match — fuzzy: shared archetype label or shared
                # primary genre family. Best-effort no-llm string compare.
                _arc_match = 0.0
                if _u_arc:
                    # Use existing intent class as item-side proxy
                    _i_arc = str(_c_p.get("_intent_class") or intent.get("_intent_class") or "").lower()
                    if _u_arc in _i_arc or _i_arc in _u_arc:
                        _arc_match = 1.0
                    elif (
                        ("prestige" in _u_arc and ("cerebral" in _i_arc or "drama" in _i_arc))
                        or ("popcorn" in _u_arc and "fun" in _i_arc)
                        or ("arthouse" in _u_arc and "noir" in _i_arc)
                    ):
                        _arc_match = 0.6

                _pers = (
                    _pw_axis * _axis_cos
                    + _pw_taste * _taste
                    + _pw_imp * _imp_v
                    + _pw_arc * _arc_match
                )
                _pers = max(0.0, min(1.0, _pers))
                _c_p["_personalization_score"] = round(_pers, 4)
                _n_pers += 1
                _sum_pers += _pers
            # Telemetry: median + top-5
            if _n_pers:
                _all_p = sorted(
                    [float(c.get("_personalization_score") or 0.0) for c in filtered if "_personalization_score" in c],
                    reverse=True,
                )
                _med_p = _all_p[len(_all_p) // 2] if _all_p else 0.0
                _top5_mean = sum(_all_p[:5]) / max(1, len(_all_p[:5]))
                trace["stages"].append(
                    f"personalization_score(touched:{_n_pers},median:{_med_p:.3f},"
                    f"top5_mean:{_top5_mean:.3f})"
                )
        except Exception as _pers_e:
            log.warning("R49-C personalization_score fail: %s", _pers_e)

    # ---- 5b. Latent axes affinity (Fix F + synth fallback)
    # Round 16 — γ knob từ specificity overrides V2_AXES_WEIGHT khi multi-knob
    # bật. Gamma giữ profile pick winners ngay cả khi query rất specific.
    try:
        axw_env = float(os.getenv("V2_AXES_WEIGHT", "0.25"))
    except ValueError:
        axw_env = 0.25
    _gamma_intent = intent.get("_knob_gamma")
    if os.getenv("V2_USE_MULTIKNOB", "1") == "1" and _gamma_intent is not None:
        axw = float(_gamma_intent)
    else:
        axw = axw_env
    # R39-B: axis policy multiplier
    axw = axw * float((intent.get("_axis_policy") or {}).get("axes_scale", 1.0))
    t = time.time()
    n_real, n_synth = blend_axes_affinity(filtered, profile=profile, movies_df=movies_df, weight=axw)
    trace["timings_ms"]["axes_blend"] = int((time.time() - t) * 1000)
    trace["stages"].append(f"axes_blended=real:{n_real}+synth:{n_synth} γ={axw:.2f}")

    # ---- 5c. Round 27-A — Cross-Domain Stylistic Axes Transfer.
    # Gate: iso_lang set + user CHƯA TỪNG watch trong iso đó. Boost candidates
    # match user axes (cerebral/dark Chinese films cho Hollywood-centric user).
    _flat_for_axes = _flat if isinstance(_flat, dict) else profile
    if (os.getenv("V2_CROSS_DOMAIN_AXES") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and iso_langs:
        try:
            _cd_boost = float(os.getenv("V2_CROSS_DOMAIN_BOOST_MAX") or "0.08")
            _cd_thresh = float(os.getenv("V2_CROSS_DOMAIN_COS_THRESHOLD") or "0.4")
            _n_cd = apply_cross_domain_axes_transfer(
                filtered, profile=_flat_for_axes, movies_df=movies_df,
                user_id=user_id, iso_langs=iso_langs,
                boost_max=_cd_boost, cos_threshold=_cd_thresh,
            )
            trace["stages"].append(
                f"cross_domain_axes(modified:{_n_cd},iso:{','.join(iso_langs)},"
                f"thresh:{_cd_thresh:.2f})"
            )
        except Exception as e:
            log.warning("v2 R27-A cross_domain_axes fail: %s", e)
            trace["stages"].append(f"cross_domain_axes=fail({type(e).__name__})")

    # ---- 5d. Round 27-B — Auteur-Direct Boost.
    if (os.getenv("V2_AUTEUR_BOOST_ON") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            _au_boost = float(os.getenv("V2_AUTEUR_BOOST") or "0.10")
            _n_au = apply_auteur_boost(
                filtered, profile=_flat_for_axes, boost=_au_boost,
            )
            if _n_au > 0:
                trace["stages"].append(
                    f"auteur_boost(matched:{_n_au},bonus:{_au_boost:.2f})"
                )
        except Exception as e:
            log.warning("v2 R27-B auteur_boost fail: %s", e)

    # ---- 5e. Round 27-C — Whimsy/Fantasy penalty cho cerebral profile.
    if (os.getenv("V2_FANTASY_CEREBRAL_PENALTY") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            _fp = float(os.getenv("V2_FANTASY_PENALTY") or "0.08")
            _n_fp = apply_fantasy_penalty_for_cerebral(
                filtered, profile=_flat_for_axes, movies_df=movies_df,
                penalty=_fp,
            )
            if _n_fp > 0:
                trace["stages"].append(
                    f"fantasy_cerebral_penalty(n:{_n_fp},penalty:{_fp:.2f})"
                )
        except Exception as e:
            log.warning("v2 R27-C fantasy_cerebral_penalty fail: %s", e)

    # Round 12 — query_explicit helper: khi user gõ topic/mood explicit, demote
    # profile-driven penalties về ~30% strength. Avatar/Star Trek (correct
    # space targets) sẽ không bị bóp xuống bởi profile dark-cerebral.
    # Round 14 — class-resolved cũng counts: LIGHT_ROMANCE đã đủ tín hiệu để
    # demote profile bleed (Decision to Leave / Bad Guy không phải light).
    _CLASS_EXPLICIT_BUMP = {
        "LIGHT_ROMANCE", "COZY_FEELGOOD", "FUN_ANIMATION",
        "KOREAN_THRILLER", "NOIR_THRILLER", "HUMAN_DRAMA",
        "CEREBRAL_SCI_FI", "CEREBRAL_ACTION", "DARK_CEREBRAL",
    }
    _class_resolved = (intent.get("_intent_class") or "") in _CLASS_EXPLICIT_BUMP
    query_explicit = bool(query_topic_explicit or query_mood_explicit or is_freshness_q or _class_resolved)

    # ---- 5b-2. Negative penalty (anti-preference). Skip Oscar (canon override).
    # Round 16 — Multi-knob β scales penalty CONTINUOUSLY. Replaces binary
    # dampen-33% block (luôn 33% khi query_explicit, không adapt). Mới: β từ
    # specificity, scale từ 1.0 (vague) xuống 0.30 (max specific) → smooth.
    _beta = float(intent.get("_knob_beta") or 1.0) if os.getenv("V2_USE_MULTIKNOB", "1") == "1" else (0.33 if query_explicit else 1.0)
    if not is_oscar_q:
        try:
            nw = float(os.getenv("V2_NEG_WEIGHT", "0.15"))
        except ValueError:
            nw = 0.15
        nw_eff = nw * _beta
        n_neg = apply_negative_penalty(filtered, profile=profile, movies_df=movies_df, weight=nw_eff)
        if n_neg:
            trace["stages"].append(
                f"neg_penalty={n_neg} w={nw_eff:.3f}(β={_beta:.2f})"
            )

    # ---- 5b-3. Tone cluster scoring (boost matching cluster, penalty anti-cluster).
    if not is_oscar_q:
        # Round 16 — scale boost & penalty by β. Vague query (β=1.0) keeps
        # full profile flavor; specific query (β=0.30) reduces to ~30%.
        _tb = 0.08 * _beta
        _tp = 0.12 * _beta
        # Round 21 — Gate warm/light-override khi hybrid intent (≥2 explicit
        # genre, có genre non-romance/drama/comedy). "phim hành động lãng mạn"
        # có is_warm_q=True (vì "lãng mạn") nhưng đáp ứng cả Action — warm
        # override cluster boost sẽ kéo whimsy films lên. Generic cho mọi
        # hybrid combination (sci-fi+comedy, horror+romance...).
        _hybrid_tone_skip = bool(
            include_g and len(include_g) >= 2
            and any(g.lower() not in ("romance", "drama", "comedy") for g in include_g)
            and (os.getenv("V2_HYBRID_WARM_OVERRIDE_GATE") or "1").strip() == "1"
        )
        _eff_warm_q = is_warm_q and not _hybrid_tone_skip
        _eff_light_q = is_light_q and not _hybrid_tone_skip
        n_tb, n_tp = apply_tone_cluster_score(
            filtered, profile=profile, movies_df=movies_df,
            boost=_tb, penalty=_tp,
            is_warm_query=_eff_warm_q,
            is_light_query=_eff_light_q,
        )
        if n_tb or n_tp:
            tag = " (light-override)" if _eff_light_q else (
                " (warm-override)" if _eff_warm_q else "")
            trace["stages"].append(
                f"tone_cluster=boost:{n_tb},pen:{n_tp}{tag} β={_beta:.2f}"
            )
        if _hybrid_tone_skip and (is_warm_q or is_light_q):
            trace["stages"].append(
                f"tone_override_skipped(hybrid:{','.join(include_g)})"
            )

    # Tone consistency penalty — token-level: phim aug_mood chứa tone mà user
    # explicit dislike (whimsy/spectacle/family_friendly >= 0.5) bị giảm score.
    # Skip cho warm/light query vì user explicit muốn light.
    if not is_oscar_q and not is_warm_q and not is_light_q and filtered:
        # Round 16 — β-scaled. Base 0.30, scale theo β (1.0 → 0.30).
        _mood_w = 0.30 * _beta
        n_mood_pen = apply_mood_axis_penalty(
            filtered, profile=profile, movies_df=movies_df, weight=_mood_w,
        )
        if n_mood_pen:
            trace["stages"].append(
                f"mood_axis_penalty={n_mood_pen} w={_mood_w:.3f}(β={_beta:.2f})"
            )

    # ---- 5b-3d. Round 28-D — Profile Anchor Boost.
    # User profile dark/crime archetype + non-light query → boost candidates
    # có crime/conspiracy/underworld anchor tokens. Generic — eligible cho
    # mọi user thuộc DARK_CEREBRAL/NOIR_THRILLER/KOREAN_THRILLER/CEREBRAL_ACTION.
    #
    # Round 29-E — Eligibility gate: suppress khi query specificity ≥ 0.70.
    # Profile anchor is a profile-side signal; on highly explicit queries
    # (e.g., "Chinese action romance" với 2+ genres + iso_lang), profile
    # should be tie-breaker only. Source: Dou WWW 2007 (uniform profile
    # degrades >35% queries) + Teevan SIGIR 2008 (personalize-or-not).
    _spec_for_anchor = (
        trace.get("profile_blend", {}).get("spec_score")
        if isinstance(trace.get("profile_blend"), dict) else None
    )
    try:
        # R38-A2: raise default từ 0.70 → 0.80. Lý do: R38-A1 piecewise alpha
        # đã cap alpha tại 0.80 chỉ cho spec≥0.80. Với spec ∈ [0.70, 0.80],
        # profile_anchor vẫn nên active (tránh double-kill profile signal).
        _anchor_spec_skip = float(
            os.getenv("V2_PROFILE_ANCHOR_SPEC_SKIP", "0.80")
        )
    except ValueError:
        _anchor_spec_skip = 0.80
    _anchor_query_too_explicit = (
        isinstance(_spec_for_anchor, (int, float))
        and float(_spec_for_anchor) >= _anchor_spec_skip
    )
    if (os.getenv("V2_PROFILE_ANCHOR_BOOST") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered and not _anchor_query_too_explicit:
        try:
            _anchor_boost_max = float(
                os.getenv("V2_PROFILE_ANCHOR_BOOST_MAX") or "0.10"
            )
            _intent_for_anchor = dict(intent)
            _intent_for_anchor["intent_class"] = intent.get("_intent_class") or ""
            n_anchor, label_used = apply_profile_anchor_boost(
                filtered, profile=profile, intent=_intent_for_anchor,
                boost_max=_anchor_boost_max,
            )
            if n_anchor > 0:
                trace["stages"].append(
                    f"profile_anchor_boost(label:{label_used},n:{n_anchor},"
                    f"max:{_anchor_boost_max:.2f})"
                )
        except Exception as e:
            log.warning("v2 profile_anchor_boost fail: %s", e)
    elif _anchor_query_too_explicit and filtered:
        trace["stages"].append(
            f"profile_anchor_skipped(spec:{_spec_for_anchor:.2f}≥{_anchor_spec_skip:.2f})"
        )

    # ---- 5b-3b. Romcom canon force-inject — light romance query.
    # Khi user explicit "nhẹ nhàng lãng mạn", inject canonical romcom
    # (About Time / Notting Hill / Crazy Rich Asians …) bypass FAISS limitation.
    # Korean-aware: KOREAN_ROMANCE / iso=ko → dùng korean_romance canon.
    # Generic: bất kể class, luôn pass iso_langs xuống để filter canon theo
    # ngôn ngữ user yêu cầu (vd "phim Trung tình cảm" → anglo canon ∩ zh = 0,
    # không inject Anglo).
    # Round 18 — Skip canon force-boost khi hybrid intent (≥2 explicit genres
    # với non-romance secondary). Canon romance pure (Tune in for Love score 0.95)
    # sẽ đè bẹp legitimate Action+Romance hybrids (A Company Man, Tidal Wave).
    # Coverage scorer + FAISS retrieval đủ cho hybrid; canon chỉ help single-aspect.
    _has_non_romance_genre = any(
        g.lower() not in ("romance", "drama", "comedy")
        for g in include_g
    )
    _hybrid_intent_skip_canon = (
        len(include_g) >= 2 and _has_non_romance_genre
    )
    if ((is_light_q and is_warm_q) or intent_class == "KOREAN_ROMANCE") and not _hybrid_intent_skip_canon:
        _canon_key = "anglo_romcom"
        if intent_class == "KOREAN_ROMANCE" or (iso_langs and "ko" in iso_langs):
            _canon_key = "korean_romance"
        n_romcom = inject_romcom_canon(
            filtered,
            movies_df=movies_df,
            exclude_kinds=exclude_kinds,
            canon_key=_canon_key,
            iso_langs=iso_langs or None,
            profile=profile,
        )
        if n_romcom:
            trace["stages"].append(
                f"romcom_canon_boost={n_romcom}({_canon_key})"
            )
    elif _hybrid_intent_skip_canon:
        trace["stages"].append(
            f"romcom_canon_skipped(hybrid:{','.join(include_g)})"
        )

    # ---- 5b-3c. Light-query anti-style hard penalty.
    # Forrest Gump (slow-burn + ensemble) hit warmth-uplifting → cần penalty
    # mạnh hơn (-40%) cho phim mang 2+ anti markers khi query là "nhẹ nhàng".
    if is_light_q and filtered and movies_df is not None:
        _LIGHT_ANTI_STYLES = {"epic", "biopic", "war", "ensemble", "slow-burn",
                               "historical", "non-linear"}
        _LIGHT_ANTI_GENRES = {"war", "history", "biography", "epic"}
        style_lookup: Dict[str, str] = (
            dict(zip(movies_df["title"].astype(str), movies_df["aug_style"].astype(str)))
            if "aug_style" in movies_df.columns else {}
        )
        n_anti_style = 0
        for c in filtered:
            title = c.get("movie", "")
            sset = _ntokens(style_lookup.get(title, ""))
            gset = _ntokens(c.get("genres", ""))
            anti_hits = len(sset & _LIGHT_ANTI_STYLES) + len(gset & _LIGHT_ANTI_GENRES)
            if anti_hits >= 2:
                base = float(c.get("ranking_score", 0.5) or 0.5)
                c["ranking_score"] = round(base * 0.60, 4)  # -40%
                c["_light_anti_style_penalty"] = anti_hits
                n_anti_style += 1
        if n_anti_style:
            trace["stages"].append(f"light_anti_style={n_anti_style}")

    # ---- 5b-3e. Genre subtype force-inject + heaviness + epic-life penalty.
    # Detect specific subtype (comedy_wholesome, thriller_procedural, scifi_cerebral...)
    # → force-inject canonical phim của subtype đó để pipeline không phụ thuộc
    # vào FAISS retrieval (subtype-specific phim thường ngoài top-2000 FAISS).
    subtype_key = detect_genre_subtype(query)
    if subtype_key and filtered:
        # Round 13 — verify_aug_themes disambiguation cho topic queries.
        # Sunshine drama (themes="drama coming-of-age") sẽ bị reject khỏi
        # scifi_space_opera canon vì regex space không match.
        _verify_re = None
        if query_topic_explicit and query_topic_explicit in _TOPIC_BOOST_TAGS:
            _verify_re = _TOPIC_BOOST_TAGS[query_topic_explicit][0]
        n_sub = inject_subtype_canon(
            filtered, subtype_key=subtype_key,
            movies_df=movies_df, exclude_kinds=exclude_kinds,
            topic_explicit=(query_topic_explicit is not None),
            verify_aug_themes=_verify_re,
            iso_langs=iso_langs or None,
            profile=profile,
        )
        if n_sub:
            trace["stages"].append(
                f"subtype_canon[{subtype_key}]={n_sub}"
                + ("[boost+1.5]" if query_topic_explicit else "")
            )

    # Round 17 Phase 3 — Force comedy_wholesome canon cho COZY_FEELGOOD +
    # Comedy intent generic. "funny movies"/"hài hước" không match
    # _GENRE_SUBTYPE_REGEX cho "comedy_wholesome" (cần "hài ngộ nghĩnh"
    # explicit) → subtype_key=None → embedding pulls Jackass/Movie 43.
    # Inject Paddington/Chef/Intouchables/Little Miss Sunshine để top được
    # anchor về wholesome canon thay vì shock-comedy.
    if (
        intent_class == "COZY_FEELGOOD"
        and not subtype_key  # chưa inject canon nào ở trên
        and filtered and movies_df is not None
    ):
        _has_comedy_signal = (
            "comedy" in [str(g).lower() for g in include_g]
            or "comedy" in (query or "").lower()
            or any("comedy" in str(t).lower() or "hài" in str(t).lower()
                   for t in (intent.get("themes") or []))
        )
        if _has_comedy_signal:
            n_cw = inject_subtype_canon(
                filtered, subtype_key="comedy_wholesome",
                movies_df=movies_df, exclude_kinds=exclude_kinds,
                topic_explicit=False,
                verify_aug_themes=None,
                iso_langs=iso_langs or None,
                profile=profile,
            )
            if n_cw:
                trace["stages"].append(f"cozy_wholesome_force={n_cw}")

    # Heaviness anti-themes — comedy_light query không nên match trauma/grief
    _HEAVINESS_ANTI_THEMES = {
        "trauma", "grief", "depression", "suicide", "addiction",
        "terminal-illness", "abuse", "war-trauma",
        "ptsd", "dementia", "mourning",
    }
    _COMEDY_LIGHT_TRIGGERS = {
        "comedy_wholesome", "comedy_family", "comedy_romantic",
        "comedy_quirky_indie", "comedy_action",
    }
    if (subtype_key in _COMEDY_LIGHT_TRIGGERS or is_light_q) and filtered and movies_df is not None:
        themes_lookup_h = (
            dict(zip(movies_df["title"].astype(str), movies_df["aug_themes"].astype(str)))
            if "aug_themes" in movies_df.columns else {}
        )
        n_heavy = 0
        for c in filtered:
            item_th = _ntokens(themes_lookup_h.get(c.get("movie", ""), ""))
            if len(item_th & _HEAVINESS_ANTI_THEMES) >= 1:
                base = float(c.get("ranking_score", 0.5) or 0.5)
                c["ranking_score"] = round(base * 0.50, 4)  # -50%
                c["_heaviness_penalty"] = True
                n_heavy += 1
        if n_heavy:
            trace["stages"].append(f"heaviness_penalty={n_heavy}")

    # Anti-epic-life-drama — fix "Forrest Gump everywhere".
    # Khi query specific subtype KHÔNG phải biopic/historical/coming-of-age,
    # phim ensemble+slow-burn epic life narrative (Forrest Gump, Lawrence of
    # Arabia, Schindler's List) sẽ bị penalize.
    _EPIC_LIFE_STYLE = {"ensemble", "slow-burn", "epic", "biopic", "historical"}
    _EPIC_LIFE_PROTECTED = {
        "drama_historical_epic", "drama_biopic", "drama_coming_of_age",
        "drama_psychological", "action_war",
    }
    if subtype_key and subtype_key not in _EPIC_LIFE_PROTECTED and filtered and movies_df is not None:
        style_lookup_e = (
            dict(zip(movies_df["title"].astype(str), movies_df["aug_style"].astype(str)))
            if "aug_style" in movies_df.columns else {}
        )
        n_epic = 0
        for c in filtered:
            sty = _ntokens(style_lookup_e.get(c.get("movie", ""), ""))
            if len(sty & _EPIC_LIFE_STYLE) >= 2:
                base = float(c.get("ranking_score", 0.5) or 0.5)
                c["ranking_score"] = round(base * 0.65, 4)  # -35%
                c["_epic_life_penalty"] = True
                n_epic += 1
        if n_epic:
            trace["stages"].append(f"epic_life_penalty={n_epic}")

    # ---- 5b-4. Popularity-tier boost cho freshness query.
    # TMDB `popularity` field skewed (median 2.33) → log-scale boost ineffective.
    # Dùng `vote_count` (median 38, max 39k) reliable hơn để rank box-office hits.
    # Tier: high (≥1000) +20%; mid (200-999) +5%; low (50-199) no-op; obscure (<50) -25%.
    # Apply universally cho freshness query — không yêu cầu iso_langs nữa (cho
    # phép "phim hay 2024" pure-year query cũng được pop-tier filter).
    # Extend: warm/light query cũng cần pop-tier để filter arthouse niche
    # (Vertical Ray of the Sun) khỏi top results.
    if (is_freshness_q or is_warm_q) and filtered:
        tier_count = {"high": 0, "mid": 0, "low": 0, "obscure": 0}
        for c in filtered:
            try:
                vc = int(c.get("vote_count") or 0)
            except (TypeError, ValueError):
                vc = 0
            base = float(c.get("ranking_score", 0.5) or 0.5)
            if vc >= 1000:
                mult = 1.20
                tier_count["high"] += 1
                tier = "high"
            elif vc >= 200:
                mult = 1.05
                tier_count["mid"] += 1
                tier = "mid"
            elif vc >= 50:
                mult = 1.00
                tier_count["low"] += 1
                tier = "low"
            else:
                mult = 0.75
                tier_count["obscure"] += 1
                tier = "obscure"
            # R47-C — archetype popularity_weight scales the tier multiplier
            # delta. Default policy = 0.20 for MOOD_BROWSE (slight emphasis),
            # 0.25 for DISCOVERY (mass appeal), 0.05 for LOOKUP. Negative
            # delta (obscure×0.75) gets amplified proportionally.
            _ap_ft = intent.get("_archetype_policy") or {}
            _pw_raw = _ap_ft.get("popularity_weight")
            if _pw_raw is not None:
                try:
                    _pw_scale = max(0.0, min(1.0, float(_pw_raw)))
                except (TypeError, ValueError):
                    _pw_scale = 0.20
                # delta = mult - 1.0 (e.g. high tier = +0.20, obscure = -0.25)
                _adj_mult = 1.0 + (mult - 1.0) * (_pw_scale / 0.20)
                mult = max(0.40, min(1.50, _adj_mult))
            c["ranking_score"] = round(base * mult, 4)
            c["pop_tier"] = tier
        trace["stages"].append(
            f"freshness_pop_tier=high:{tier_count['high']},"
            f"mid:{tier_count['mid']},low:{tier_count['low']},obscure:{tier_count['obscure']}"
        )
        # Trending canon force-inject — CHỈ khi freshness query (không phải warm).
        # Warm query bị canon contaminate: HAIKYU/Wild Robot/Creation of Gods II
        # lẫn vào "phim nhẹ nhàng lãng mạn" → sai intent.
        if is_freshness_q:
            n_canon = inject_trending_canon(
                filtered, movies_df=movies_df, iso_langs=iso_langs,
                min_y=min_y if isinstance(min_y, int) else None,
                max_y=max_y if isinstance(max_y, int) else None,
                exclude_kinds=exclude_kinds,
            )
            if n_canon:
                trace["stages"].append(f"trending_canon_boost={n_canon}")

    # ---- 5b-4b. R46-B — Watchability Score blend.
    # Composite holistic quality (Q×0.40 + P×0.25 + F×0.20 + A×0.15) using
    # vote_average + vote_count + tmdb_popularity + age + aug_axes
    # (popcorn/slow_burn/intel_density). Per-archetype weight: LOOKUP=0.06
    # (don't bias toward popular), MOOD_BROWSE=0.10, THEME_DEEP=0.12,
    # DISCOVERY=0.15. Optional floor drop for DISCOVERY only.
    if (os.getenv("V2_WATCHABILITY") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and filtered:
        try:
            import datetime as _dt_w
            _curr_yr_w = _dt_w.datetime.now().year
            _ap_w = intent.get("_archetype_policy") or {}
            _w_w_raw = _ap_w.get("watchability_weight")
            if _w_w_raw is None:
                try:
                    _w_w = float(os.getenv("V2_WATCHABILITY_WEIGHT") or "0.10")
                except ValueError:
                    _w_w = 0.10
            else:
                _w_w = float(_w_w_raw)
            _w_w = max(0.0, min(0.50, _w_w))
            _w_vals: List[float] = []
            for _c_w in filtered:
                _w = compute_watchability_score(_c_w, _curr_yr_w)
                _c_w["_watchability"] = _w
                _w_vals.append(_w)
                _base_w = float(_c_w.get("ranking_score", 0.5) or 0.5)
                _c_w["ranking_score"] = round(
                    (1.0 - _w_w) * _base_w + _w_w * _w, 4
                )
            _drop_n = 0
            if intent.get("_query_archetype") == "DISCOVERY":
                try:
                    _w_min = float(os.getenv("V2_WATCHABILITY_MIN") or "0.20")
                except ValueError:
                    _w_min = 0.20
                _safe_min = max(top_k * 4, 20)
                _post_w = [c for c in filtered if float(c.get("_watchability") or 0.0) >= _w_min]
                if len(_post_w) >= _safe_min:
                    _drop_n = len(filtered) - len(_post_w)
                    filtered = _post_w
            _med = 0.0
            if _w_vals:
                _w_vals.sort()
                _med = round(_w_vals[len(_w_vals) // 2], 3)
            trace["stages"].append(
                f"watchability(w:{_w_w:.2f},touched:{len(_w_vals)},drop:{_drop_n},median:{_med})"
            )

            # R47-B — Watchability GATE: multiplicative penalty for low-watch
            # candidates in MOOD_BROWSE/DISCOVERY archetypes. User trace showed
            # City Lights 1931 (W~0.25) still in top-5 because watchability
            # blend at w=0.10 wasn't strong enough to shift CE+semantic. Gate
            # applies year and watchability multipliers as HARD priors.
            _gate_on = (
                os.getenv("V2_WATCHABILITY_GATE") or "1"
            ).strip().lower() in ("1", "true", "yes", "on")
            _arc_for_gate = intent.get("_query_archetype") or ""
            if _gate_on and _arc_for_gate in ("MOOD_BROWSE", "DISCOVERY", "THEME_DEEP"):
                try:
                    _gate_year_cut = int(os.getenv("V2_WATCHABILITY_GATE_YEAR") or "1980")
                    _gate_year_mult = float(os.getenv("V2_WATCHABILITY_GATE_YEAR_MULT") or "0.65")
                    _gate_low_w_thresh = float(os.getenv("V2_WATCHABILITY_GATE_LOW_THRESH") or "0.25")
                    _gate_low_w_mult = float(os.getenv("V2_WATCHABILITY_GATE_LOW_MULT") or "0.80")
                except ValueError:
                    _gate_year_cut, _gate_year_mult = 1980, 0.65
                    _gate_low_w_thresh, _gate_low_w_mult = 0.25, 0.80
                _n_year_pen = 0
                _n_low_w_pen = 0
                for _c_g in filtered:
                    _yr_g = _c_g.get("year") or _c_g.get("release_year")
                    try:
                        _yr_g_int = int(_yr_g) if _yr_g is not None else 9999
                    except (TypeError, ValueError):
                        _yr_g_int = 9999
                    _base_g = float(_c_g.get("ranking_score", 0.5) or 0.5)
                    _mult = 1.0
                    if _yr_g_int < _gate_year_cut and not (
                        _c_g.get("protected") or _c_g.get("_protected_canon")
                    ):
                        _mult *= _gate_year_mult
                        _n_year_pen += 1
                    _w_g = float(_c_g.get("_watchability") or 0.0)
                    if _w_g < _gate_low_w_thresh:
                        _mult *= _gate_low_w_mult
                        _n_low_w_pen += 1
                    if _mult < 1.0:
                        _c_g["ranking_score"] = round(_base_g * _mult, 4)
                        _c_g["_watchability_gate_mult"] = round(_mult, 3)
                if _n_year_pen or _n_low_w_pen:
                    trace["stages"].append(
                        f"watchability_gate({_arc_for_gate},yr<{_gate_year_cut}:"
                        f"{_n_year_pen}×{_gate_year_mult},low_w<{_gate_low_w_thresh}:"
                        f"{_n_low_w_pen}×{_gate_low_w_mult})"
                    )

            # R48-D — Audience-mismatch demoter. Live trace ml_23 "Phim lãng
            # mạn giải trí" returned The Kissing Booth 2 in top-5 even with
            # R47-B/R47-C/R47-D guards because none of them check whether the
            # candidate audience profile matches the user's. Signature for
            # "teen-skew popcorn romance": aug_axes.intellectual_density ≤
            # 0.35 AND aug_axes.popcorn ≥ 0.75. User signature for "adult/
            # smart": profile.intellectual_density ≥ 0.65 OR realism_pref ≥
            # 0.65. When BOTH match on MOOD_BROWSE archetype → multiplicative
            # ×0.70 demote. Protected canon + similar_to anchors exempt.
            _mismatch_on = (
                os.getenv("V2_AUDIENCE_MISMATCH_DEMOTE") or "1"
            ).strip().lower() in ("1", "true", "yes", "on")
            _arc_for_mm = intent.get("_query_archetype") or ""
            if _mismatch_on and _arc_for_mm == "MOOD_BROWSE" and filtered:
                try:
                    _u_intel = float(profile.get("intellectual_density") or 0.0) if profile else 0.0
                    _u_realism = float(profile.get("realism_pref") or 0.0) if profile else 0.0
                except (TypeError, ValueError):
                    _u_intel, _u_realism = 0.0, 0.0
                _user_smart = (_u_intel >= 0.65) or (_u_realism >= 0.65)
                if _user_smart:
                    try:
                        _cand_intel_max = float(
                            os.getenv("V2_AUDIENCE_MM_CAND_INTEL_MAX") or "0.35"
                        )
                        _cand_popcorn_min = float(
                            os.getenv("V2_AUDIENCE_MM_CAND_POPCORN_MIN") or "0.75"
                        )
                        _mm_mult = float(
                            os.getenv("V2_AUDIENCE_MM_MULT") or "0.70"
                        )
                    except ValueError:
                        _cand_intel_max, _cand_popcorn_min, _mm_mult = 0.35, 0.75, 0.70
                    _n_mm = 0
                    for _c_mm in filtered:
                        if _c_mm.get("protected") or _c_mm.get("_protected_canon"):
                            continue
                        # similar_to anchor exempt — user asked for it
                        if _c_mm.get("_ref_anchor") or _c_mm.get("_similar_to_seed"):
                            continue
                        _aug_mm = _c_mm.get("aug_axes") or {}
                        try:
                            _intel_c = float(_aug_mm.get("intellectual_density") or 0.5)
                            _popcorn_c = float(_aug_mm.get("popcorn") or 0.5)
                        except (TypeError, ValueError):
                            continue
                        if _intel_c <= _cand_intel_max and _popcorn_c >= _cand_popcorn_min:
                            _base_mm = float(_c_mm.get("ranking_score", 0.5) or 0.5)
                            _c_mm["ranking_score"] = round(_base_mm * _mm_mult, 4)
                            _c_mm["_audience_mismatch_mult"] = round(_mm_mult, 3)
                            _n_mm += 1
                    if _n_mm:
                        trace["stages"].append(
                            f"audience_mismatch_demote("
                            f"u_intel:{_u_intel:.2f},u_realism:{_u_realism:.2f},"
                            f"cand_intel≤{_cand_intel_max},cand_popcorn≥{_cand_popcorn_min},"
                            f"n:{_n_mm}×{_mm_mult})"
                        )
        except Exception as _w_e:
            log.warning("R46-B/R47-B/R48-D watchability+mismatch fail: %s", _w_e)

    # ---- 5b-4d. R51-A — Novelty Engine wire.
    # Consumes the previously-unused ARCHETYPE_POLICY.novelty_boost field
    # (LOOKUP=0.00, MOOD_BROWSE=0.02, THEME_DEEP=0.03, DISCOVERY=0.05). Two
    # effects: (1) multiplicative lift on ranking_score for hidden-gem
    # candidates (vote_count<1000 AND vote_average>=7.0), scaled by archetype
    # novelty_boost — max +0.5% lift for DISCOVERY, +0.2% for MOOD_BROWSE;
    # (2) annotation c["_novelty"] in [0,1] — candidate-intrinsic noveltiness
    # bucketed by vote_count. R50-B composite F (rel+pers+div+watch+nov)
    # consumer. Annotation is archetype-INDEPENDENT so a film carries the same
    # _novelty across queries; archetype modulates only the ranking_score lift.
    _novelty_on = (
        os.getenv("V2_NOVELTY_BOOST") or "1"
    ).strip().lower() in ("1", "true", "yes", "on")
    if _novelty_on and filtered:
        try:
            _ap_nov = intent.get("_archetype_policy") or {}
            _arc_nov = intent.get("_query_archetype") or ""
            _nov_boost = float(_ap_nov.get("novelty_boost") or 0.0)
            _lifts: List[float] = []
            for _c_n in filtered:
                try:
                    _vc = float(_c_n.get("vote_count") or 0.0)
                    _va = float(_c_n.get("vote_average") or 0.0)
                except (TypeError, ValueError):
                    _vc, _va = 0.0, 0.0
                if _vc < 1000 and _va >= 7.0:
                    _nov_score = 0.90
                    _is_hidden = True
                elif _vc < 1000:
                    _nov_score = 0.65
                    _is_hidden = False
                elif _vc < 10000:
                    _nov_score = 0.35
                    _is_hidden = False
                else:
                    _nov_score = 0.10
                    _is_hidden = False
                _c_n["_novelty"] = round(_nov_score, 3)
                if _is_hidden and _nov_boost > 0.0:
                    if _c_n.get("protected") or _c_n.get("_protected_canon"):
                        continue
                    _base_n = float(_c_n.get("ranking_score", 0.5) or 0.5)
                    _lift = 1.0 + (_nov_boost * 0.10)
                    _c_n["ranking_score"] = round(_base_n * _lift, 4)
                    _c_n["_novelty_lift"] = round(_lift - 1.0, 4)
                    _lifts.append(_lift - 1.0)
            _n_lifted = len(_lifts)
            _lift_mean = (
                round(sum(_lifts) / _n_lifted, 4) if _lifts else 0.0
            )
            trace["stages"].append(
                f"novelty_boost(archetype:{_arc_nov},touched:{len(filtered)},"
                f"w:{_nov_boost:.3f},hidden:{_n_lifted},lift_mean:{_lift_mean:.4f})"
            )
        except Exception as _n_e:
            log.warning("R51-A novelty boost fail: %s", _n_e)

    # ---- 5b-5. Unreleased film penalty.
    # Phim chưa phát hành (year > current_year) không nên top-1 cho query generic
    # "phim hay". User chưa thể xem. Skip nếu query explicit upcoming/sắp ra mắt.
    _upcoming_intent = bool(re.search(
        r"sắp\s*ra|sap\s*ra|sắp\s*chiếu|sap\s*chieu|upcoming|coming\s*soon|sắp\s*tới|sap\s*toi",
        _q_lower_full,
    ))
    if not _upcoming_intent and filtered:
        import datetime as _dt2
        _cur_year = _dt2.datetime.now().year
        n_unreleased = 0
        for c in filtered:
            yr = c.get("year")
            try:
                yr_int = int(yr) if yr is not None else None
            except (TypeError, ValueError):
                yr_int = None
            if yr_int and yr_int > _cur_year:
                base = float(c.get("ranking_score", 0.5) or 0.5)
                c["ranking_score"] = round(base * 0.50, 4)  # -50% (was 0.65)
                c["_unreleased"] = True
                n_unreleased += 1
        if n_unreleased:
            trace["stages"].append(f"unreleased_penalty={n_unreleased}")

    # ---- 5c. Quality bias.
    # Oscar query → heavy quality bias (0.50) để Schindler's/Forrest/Parasite top.
    # iso_langs hẹp → bias mềm (0.22) né nâng phim Mỹ phổ thông khi search EN.
    if is_oscar_q:
        qw = 0.50
        blend_quality_score(filtered, weight=qw)
        trace["stages"].append(f"quality_blended_w={qw:.2f}_oscar")
        # Oscar canon force-inject + boost.
        # FAISS top-400 cho query "oscar" KHÔNG pull Schindler's List / Godfather
        # vì query khá generic → cần tra movies_df trực tiếp và INJECT vào pool
        # (bypass FAISS limitation). Boost ranking_score=1.0 - canon_idx*0.005.
        already_titles = {str(c.get("movie") or "").strip().lower() for c in filtered}
        n_canon = 0
        if movies_df is not None and "title" in movies_df.columns:
            canon_rows = movies_df[movies_df["title"].astype(str).str.lower().isin(_OSCAR_BEST_PICTURE_CANON)]
            for idx, (_, row) in enumerate(canon_rows.iterrows()):
                title = str(row.get("title", "")).strip()
                tl = title.lower()
                if not title:
                    continue
                if tl in already_titles:
                    # Already in pool — boost existing
                    for c in filtered:
                        if str(c.get("movie") or "").strip().lower() == tl:
                            c["ranking_score"] = round(float(c.get("ranking_score", 0.5)) + 0.50, 4)
                            c["_oscar_canon"] = True
                            n_canon += 1
                            break
                else:
                    # Inject into pool with high score
                    _yr = row.get("year")
                    try:
                        _yr_int = int(_yr) if _yr is not None and not (isinstance(_yr, float) and np.isnan(_yr)) else None
                    except (TypeError, ValueError):
                        _yr_int = None
                    new_rec = {
                        "movie": title,
                        "language": str(row.get("original_language") or ""),
                        "year": _yr_int,
                        "popularity": float(row.get("popularity") or 0.0),
                        "score": float(row.get("score") or 0.0),
                        "synopsis": str(row.get("overview") or ""),
                        "poster_path": str(row.get("poster_path") or ""),
                        "ranking_score": 0.95,
                        "retrieval_score": 0.5,
                        "genres": str(row.get("genres") or ""),
                        "vote_count": int(row.get("vote_count") or 0),
                        "director": str(row.get("director") or ""),
                        "media_kind": str(row.get("media_kind") or "").strip().lower(),
                        "_oscar_canon": True,
                    }
                    if new_rec.get("media_kind") == "tv":
                        continue  # skip TV mini-series Oscar canon
                    filtered.append(new_rec)
                    n_canon += 1
                if n_canon >= 30:
                    break  # cap inject
        trace["stages"].append(f"oscar_canon_boost={n_canon}")
    elif iso_langs:
        try:
            qw = float(os.getenv("V2_QUALITY_WEIGHT", "0.10"))
        except ValueError:
            qw = 0.10
        blend_quality_score(filtered, weight=qw)
        trace["stages"].append(f"quality_blended_w={qw:.2f}")

    # R47-C — Archetype-aware quality bias when iso_langs empty (covers
    # Vietnamese mood queries that previously skipped quality blend entirely).
    # ARCHETYPE_POLICY.quality_weight: LOOKUP 0.05, MOOD_BROWSE 0.12,
    # THEME_DEEP 0.15, DISCOVERY 0.18. Makes archetype actually shape the
    # ranking instead of being a passive label.
    elif (os.getenv("V2_ARCHETYPE_RANKING") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and not is_oscar_q:
        _ap_qr = intent.get("_archetype_policy") or {}
        _qw_arc_raw = _ap_qr.get("quality_weight")
        if _qw_arc_raw is not None:
            try:
                _qw_arc = float(_qw_arc_raw)
            except (TypeError, ValueError):
                _qw_arc = 0.10
            if _qw_arc > 0:
                blend_quality_score(filtered, weight=_qw_arc)
                _arc_for_q = intent.get("_query_archetype") or "?"
                trace["stages"].append(
                    f"archetype_quality_blend({_arc_for_q}:w={_qw_arc:.2f})"
                )

    # ---- 6. Cross-encoder rerank (distilled).
    # R37-B1 — Skip CE cho HYBRID_MULTI_ASPECT. R34 Phase A audit: BGE-reranker
    # English-biased phá wuxia/Chinese films (Dragon CE_raw=0.0006). HYBRID
    # đã có canon + multiple gate stages — CE redundant + harmful. Env
    # CE_SKIP_HYBRID=0 to disable skip (R36 behavior).
    _ce_skip_hybrid = (
        os.getenv("CE_SKIP_HYBRID") or "1"
    ).strip().lower() in ("1", "true", "yes", "on")
    _ic_for_ce = intent.get("_intent_class") or ""
    _ce_skip_this_query = _ce_skip_hybrid and _ic_for_ce == "HYBRID_MULTI_ASPECT"
    if cross_encoder_rerank_enabled() and not _ce_skip_this_query:
        # R45-F — Pre-CE tone-clash filter. Drop candidates whose aug fields
        # contain class.rerank_policy.tone_clash_keywords BEFORE CE rerank so
        # CE compute focuses on tone-compatible pool. `apply_hard_mood_exclusion`
        # uses a broad regex; this uses CLASS-SPECIFIC clash terms. Safety:
        # revert if drop would leave fewer than top_k*4 candidates.
        try:
            _icc_pre_ce = intent.get("_intent_class_config") or {}
            _clash_terms = (
                (_icc_pre_ce.get("rerank_policy") or {}).get("tone_clash_keywords") or []
            )
            _pre_ce_on = (os.getenv("V2_MOOD_HARD_FILTER_PRE_CE") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            )
            if _pre_ce_on and _clash_terms and filtered:
                _clash_lower = [str(t).lower().strip() for t in _clash_terms if t]
                _safe_min = max(top_k * 4, 20)
                _post: List[Dict[str, Any]] = []
                _dropped = 0
                for _c in filtered:
                    blob = (
                        str(_c.get("aug_mood") or "") + " "
                        + str(_c.get("aug_themes") or "") + " "
                        + str(_c.get("aug_style") or "")
                    ).lower()
                    if blob and any(t in blob for t in _clash_lower):
                        # Don't drop protected canon items (handled with gentler
                        # CE blend already by R36-A) — only soft candidates.
                        if _c.get("protected") or _c.get("_protected_canon"):
                            _post.append(_c)
                        else:
                            _dropped += 1
                            continue
                    else:
                        _post.append(_c)
                if _dropped > 0 and len(_post) >= _safe_min:
                    filtered = _post
                    trace["stages"].append(
                        f"pre_ce_tone_filter(class:{_ic_for_ce},drop:{_dropped},kept:{len(filtered)})"
                    )
                elif _dropped > 0:
                    trace["stages"].append(
                        f"pre_ce_tone_filter=reverted(drop:{_dropped},pool_below_safe:{_safe_min})"
                    )
        except Exception as e:
            log.warning("v2 pre_ce_tone_filter fail: %s", e)
        ce_input = sorted(filtered, key=lambda x: -float(x.get("ranking_score", 0.0)))
        # R45-A — Dynamic CE input_k by query clarity. CE is O(N) on CPU
        # (~270ms/pair BGE-base) so cutting N from 30→10 saves ~5.4s for clear
        # queries (Q2 trace shown 6.7s → ~2.7s expected). Tiers:
        #   clarity ≥ HIGH_THRESH (0.70) → top-10  (mood + genre + ≥1 dim)
        #   clarity ≥ MED_THRESH  (0.40) → top-15  (1-2 dims, some ambiguity)
        #   clarity <  MED_THRESH        → top-20  (vague, lean on CE coverage)
        # Env-flagged via V2_CE_DYNAMIC_INPUT_K; default falls back to top_k*6.
        _ce_top_n_default = max(top_k * 6, 30)
        _ce_dynamic_on = (os.getenv("V2_CE_DYNAMIC_INPUT_K") or "1").strip().lower() in ("1", "true", "yes", "on")
        if _ce_dynamic_on:
            try:
                _ce_high_n = int(os.getenv("V2_CE_INPUT_K_HIGH") or "10")
                _ce_med_n = int(os.getenv("V2_CE_INPUT_K_MED") or "15")
                _ce_low_n = int(os.getenv("V2_CE_INPUT_K_LOW") or "20")
                _ce_high_thresh = float(os.getenv("V2_CE_CLARITY_HIGH") or "0.70")
                _ce_med_thresh = float(os.getenv("V2_CE_CLARITY_MED") or "0.40")
            except ValueError:
                _ce_high_n, _ce_med_n, _ce_low_n = 10, 15, 20
                _ce_high_thresh, _ce_med_thresh = 0.70, 0.40
            _qc_dict = intent.get("_query_clarity") if isinstance(intent.get("_query_clarity"), dict) else None
            _clarity = float((_qc_dict or {}).get("clarity") or 0.0)
            if _clarity >= _ce_high_thresh:
                _ce_n = _ce_high_n
                _ce_tier = "high"
            elif _clarity >= _ce_med_thresh:
                _ce_n = _ce_med_n
                _ce_tier = "medium"
            else:
                _ce_n = _ce_low_n
                _ce_tier = "low"
            _ce_n = max(top_k, min(_ce_top_n_default, _ce_n))
            trace["stages"].append(
                f"ce_input_k_dynamic(clarity:{_clarity:.2f},tier:{_ce_tier},n:{_ce_n})"
            )
        else:
            _ce_n = _ce_top_n_default
        ce_input = [
            {**c, "item_metadata": {"genres": c.get("genres", ""), "keywords": ""}}
            for c in ce_input[:_ce_n]
        ]
        t = time.time()
        try:
            filtered = apply_cross_encoder_rerank(ce_input, query_text=search_text, trace=trace)
        except Exception as e:
            log.warning("v2 CE rerank fail: %s", e)
        trace["timings_ms"]["cross_encoder"] = int((time.time() - t) * 1000)
        trace["stages"].append("cross_encoder")
    elif _ce_skip_this_query:
        trace["stages"].append(f"cross_encoder_skipped(class:{_ic_for_ce})")
        # R34-A — per-item snapshot post cross_encoder
        _snapshot_stage_fields(
            trace, filtered, "cross_encoder",
            fields=[
                "cross_encoder_score", "rerank_blend_score",
                "ranking_score_pre_cross_encoder", "ranking_score",
                "protected", "_query_canon", "_ce_blend_canon",
            ],
        )

    # ---- 6b. LLM rerank (RankGPT-style) — strongest signal cho archetype.
    # R41-C1: PRE-CUT top-N (default 20) by ranking_score → LLM rerank on the
    # head only, leaves tail untouched. Replaces R40-E SKIP behavior — user
    # constraint: LLM must continue to understand query. Top-20 input keeps
    # LLM under 4s wallclock typically, avoiding the 6s hardcap timeout.
    try:
        _llm_pool_cut = int(os.getenv("V2_LLM_RERANK_POOL_CUT") or "20")
    except ValueError:
        _llm_pool_cut = 20
    # R44-C: per-class override — for LIGHT/FUN/COZY classes (good signal
    # already from canon + class policy), tighter cut to 10 cuts LLM wallclock
    # further without quality hit.
    _cls_name = intent.get("_intent_class") or ""
    if _cls_name in ("LIGHT_ROMANCE", "COZY_FEELGOOD", "FUN_ANIMATION"):
        try:
            _llm_pool_cut = int(os.getenv("V2_LLM_RERANK_POOL_CUT_LIGHT") or "10")
        except ValueError:
            _llm_pool_cut = 10
    try:
        from backend.llm_rerank_v2 import rerank_with_llm, enabled as _llm_rerank_enabled
        # R53-B — Conditional LLM rerank by query clarity.
        # Audit found LLM rerank ~910ms on every query, but for high-clarity
        # queries (clarity ≥ 0.55) the ranking_score from FAISS+CE+cooccur+
        # axes is already strong; LLM rerank adds marginal lift. Skip in those
        # cases to save ~900ms per request. Always invoke for low-clarity
        # (DISCOVERY/explore) where LLM understanding still adds value.
        # User constraint preserved: LLM 3 chức năng (extract_intent + rerank
        # PRE-CUT + signature anchor) still always-on. The 4th — RankGPT online
        # rerank — is now conditional.
        _llm_rerank_always = (
            os.getenv("V2_LLM_RERANK_ALWAYS") or "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        _llm_skip_by_clarity = False
        if not _llm_rerank_always:
            try:
                _clr_thresh = float(os.getenv("V2_LLM_RERANK_CLARITY_THRESH") or "0.55")
            except ValueError:
                _clr_thresh = 0.55
            _qc_info = intent.get("_query_clarity") or {}
            try:
                _q_clr = float((_qc_info or {}).get("clarity") or 0.0)
            except (TypeError, ValueError):
                _q_clr = 0.0
            _i_axis = str(intent.get("_intent_axis") or "").strip().lower()
            if _q_clr >= _clr_thresh and _i_axis in ("fetch", "hybrid"):
                _llm_skip_by_clarity = True
                trace["stages"].append(
                    f"llm_rerank_skipped(clarity:{_q_clr:.2f}>={_clr_thresh:.2f},axis:{_i_axis})"
                )
        if _llm_rerank_enabled() and not _llm_skip_by_clarity:
            # R41-C1: split pool — LLM only sees top-N by current ranking_score.
            _llm_input_n = len(filtered)
            _llm_tail: List[Dict[str, Any]] = []
            if _llm_pool_cut > 0 and _llm_input_n > _llm_pool_cut:
                _sorted_pool = sorted(
                    filtered, key=lambda c: -float(c.get("ranking_score") or 0.0)
                )
                filtered = _sorted_pool[:_llm_pool_cut]
                _llm_tail = _sorted_pool[_llm_pool_cut:]
                trace["stages"].append(
                    f"llm_rerank_precut(in:{_llm_input_n}->top:{_llm_pool_cut})"
                )
            t = time.time()
            try:
                _pool_env = int(os.getenv("LLM_RERANK_POOL", "30"))
            except ValueError:
                _pool_env = 30
            try:
                _keep_env = int(os.getenv("LLM_RERANK_TOP_KEEP", "10"))
            except ValueError:
                _keep_env = 10
            # After pre-cut, filtered is ≤ _llm_pool_cut. Limit pool_size accordingly.
            _eff_pool = max(3, min(_pool_env, len(filtered)))
            filtered, n_rr = rerank_with_llm(
                query=query, candidates=filtered, profile=profile,
                movies_df=movies_df,
                pool_size=_eff_pool,
                top_keep=max(3, min(_keep_env, _eff_pool)),
                trace=trace,  # R33-E breakdown injection
            )
            # R41-C1: re-merge tail so downstream MMR/DPP có pool đầy đủ
            if _llm_tail:
                filtered = filtered + _llm_tail
            trace["timings_ms"]["llm_rerank"] = int((time.time() - t) * 1000)
            # R33-E — trace_breakdown shows where wallclock goes (prep/llm/parse/boost)
            _bd = trace.get("llm_rerank_breakdown") or {}
            if _bd:
                trace["stages"].append(
                    f"llm_rerank={n_rr}(wall:{_bd.get('wallclock_ms', 0):.0f}ms,"
                    f"llm:{_bd.get('llm_ms', 0):.0f}ms,"
                    f"prep:{_bd.get('prep_ms', 0):.0f}ms,"
                    f"status:{_bd.get('status', 'ok')})"
                )
            else:
                trace["stages"].append(f"llm_rerank={n_rr}")
            # R34-A — per-item snapshot post llm_rerank (records rank position
            # + ranking_score after LLM boost decay applied)
            _snapshot_stage_fields(
                trace, filtered, "llm_rerank",
                fields=["llm_rerank_rank", "ranking_score"],
                extra={"n_reranked": n_rr},
            )
    except Exception as e:
        log.warning("v2 llm_rerank fail: %s", e)

    # ---- 6c-pre. Concept alignment penalty (Round 5 Phase 19+20).
    # Bắt phim leo top vì query_overlap (action+dark) mà thiếu signals cụ thể
    # của class (CEREBRAL_ACTION cần non-linear/investigation/identity…).
    # Penalize Platoon (War genre) + Chasing Dragon (crime action tension generic).
    try:
        from backend.intent_classes import compute_concept_alignment_penalty
        _ic_pre = intent.get("_intent_class")
        if _ic_pre:
            # Lookup aug fields từ movies_df
            _aug_themes_by_title: Dict[str, str] = {}
            _aug_style_by_title: Dict[str, str] = {}
            _aug_axes_by_title: Dict[str, str] = {}
            _genres_by_title: Dict[str, str] = {}
            if movies_df is not None:
                tcol = movies_df["title"].astype(str)
                if "aug_themes" in movies_df.columns:
                    _aug_themes_by_title = dict(zip(tcol, movies_df["aug_themes"].astype(str)))
                if "aug_style" in movies_df.columns:
                    _aug_style_by_title = dict(zip(tcol, movies_df["aug_style"].astype(str)))
                if "aug_axes" in movies_df.columns:
                    _aug_axes_by_title = dict(zip(tcol, movies_df["aug_axes"].astype(str)))
                if "genres" in movies_df.columns:
                    _genres_by_title = dict(zip(tcol, movies_df["genres"].astype(str)))
            n_concept_pen = 0
            for c in filtered:
                title = str(c.get("movie") or "")
                if not title:
                    continue
                aug_themes_v = _aug_themes_by_title.get(title, "") or ""
                aug_style_v = _aug_style_by_title.get(title, "") or ""
                aug_axes_v = _aug_axes_by_title.get(title, "") or ""
                genres_v = str(c.get("genres") or "") or _genres_by_title.get(title, "")
                aug_mood_v = str(c.get("aug_mood") or "")
                pen = compute_concept_alignment_penalty(
                    aug_themes_v, aug_mood_v, aug_style_v, genres_v, aug_axes_v, _ic_pre,
                    query_topic=query_topic_explicit,
                    explicit_include_genres=include_g,
                )
                if pen > 0:
                    base = float(c.get("ranking_score", 0.5) or 0.5)
                    c["ranking_score"] = round(max(0.0, base * (1.0 - pen)), 4)
                    c["_concept_alignment_penalty"] = round(pen, 3)
                    n_concept_pen += 1
            if n_concept_pen:
                trace["stages"].append(f"concept_alignment_penalty={n_concept_pen}({_ic_pre})")
    except Exception as e:
        log.warning("v2 concept_alignment_penalty fail: %s", e)

    # ---- 6c. Tone consistency penalty — class-aware.
    # Animatrix (aug_mood='dystopian dark') trong FUN_ANIMATION → -0.30.
    # Ngăn retrieval mature-biased lên top khi query light. Apply trước MMR
    # để MMR chọn từ scores đã correct.
    try:
        from backend.intent_classes import compute_tone_consistency_penalty
        _ic = intent.get("_intent_class")
        if _ic:
            # aug_mood không carry trong candidate dict → lookup từ movies_df
            _aug_mood_by_title: Dict[str, str] = {}
            if movies_df is not None and "aug_mood" in movies_df.columns:
                try:
                    _aug_mood_by_title = dict(zip(
                        movies_df["title"].astype(str),
                        movies_df["aug_mood"].astype(str),
                    ))
                except Exception:
                    _aug_mood_by_title = {}
            n_tone_pen = 0
            for c in filtered:
                title = str(c.get("movie") or "")
                aug_m = str(c.get("aug_mood") or _aug_mood_by_title.get(title, "") or "")
                if not aug_m or aug_m.lower() == "nan":
                    continue
                # Áp override (Mononoke/Animatrix/…)
                aug_m = _resolve_aug_mood(title, aug_m)
                pen = compute_tone_consistency_penalty(aug_m, _ic)
                if pen > 0:
                    base = float(c.get("ranking_score", 0.5) or 0.5)
                    c["ranking_score"] = round(max(0.0, base * (1.0 - pen)), 4)
                    c["_tone_consistency_penalty"] = round(pen, 3)
                    n_tone_pen += 1
            if n_tone_pen:
                trace["stages"].append(f"tone_consistency_penalty={n_tone_pen}({_ic})")
    except Exception as e:
        log.warning("v2 tone_consistency_penalty fail: %s", e)

    # ---- 6d. Generic multi-aspect coverage boost (Round 18).
    # Hybrid query ("romantic action") có ≥2 explicit aspects. Class taxonomy
    # picks 1 class → component thứ 2 mất. Coverage scorer reward films covering
    # all aspects (Action+Romance+ko), demote single-aspect-only.
    # Class-agnostic — không phụ thuộc intent_class. Skip nếu n_active<2.
    if os.getenv("V2_ASPECT_COVERAGE", "1") == "1" and filtered:
        try:
            n_cov_boost, n_cov_pen, n_cov_active = apply_aspect_coverage_boost(
                filtered, intent=intent, movies_df=movies_df,
            )
            if n_cov_active >= 2:
                trace["stages"].append(
                    f"aspect_coverage=boost:{n_cov_boost},pen:{n_cov_pen} active={n_cov_active}"
                )
                trace.setdefault("profile_blend", {})["aspect_active_count"] = n_cov_active
            # R34-A — per-item snapshot post aspect_coverage
            _snapshot_stage_fields(
                trace, filtered, "aspect_coverage",
                fields=[
                    "_aspect_coverage", "_aspect_breakdown", "ranking_score",
                ],
                extra={"n_active": n_cov_active},
            )
        except Exception as e:
            log.warning("v2 aspect_coverage fail: %s", e)

    # ---- 7. MMR diversity → top-K.
    # Round 16 Phase 2 — attach archetype bonus trước MMR. Bonus nhỏ (+0.05 default)
    # match aug_style với archetype preferred set (prestige → auteur/slow-burn,
    # popcorn → blockbuster/wholesome). Mục đích: tie-break giữa các candidate
    # cùng score, không đè query relevance.
    try:
        _mmr_bonus = float(os.getenv("V2_PERSONALIZED_MMR_BONUS", "0.05"))
    except ValueError:
        _mmr_bonus = 0.05
    n_arch = attach_archetype_bonus(
        filtered, profile=profile, movies_df=movies_df, bonus=_mmr_bonus,
    )
    if n_arch:
        _arch = (profile.get("llm_profile") or profile or {}).get("archetype_class") if isinstance(profile, dict) else None
        trace["stages"].append(f"archetype_bonus={n_arch}({_arch}) +{_mmr_bonus:.2f}")
    t = time.time()
    # R29-C — Query-intent calibration cho HYBRID multi-aspect queries.
    # Greedy KL-min vs uniform target over intent.include_genres. Replaces
    # MMR cho hybrid path; MMR vẫn dùng cho single-aspect query.
    _ic_for_qic = intent.get("_intent_class") or ""
    _qic_hf = intent.get("hard_filters") or {}
    _qic_ngenres = len(intent.get("include_genres") or _qic_hf.get("include_genres") or [])
    _qic_enabled = (
        (os.getenv("V2_QUERY_INTENT_CALIBRATE") or "1").strip().lower()
        in ("1", "true", "yes", "on")
    )
    _use_qic = (
        _qic_enabled
        and _qic_ngenres >= 2
        and _ic_for_qic == "HYBRID_MULTI_ASPECT"
    )
    if _use_qic:
        try:
            _qic_lambda = float(os.getenv("V2_QIC_LAMBDA") or "0.30")
        except ValueError:
            _qic_lambda = 0.30
        final = select_with_query_intent_calibration(
            filtered, intent, top_k=top_k, lambda_kl=_qic_lambda,
        )
        trace["stages"].append(
            f"query_intent_calibrate(λ:{_qic_lambda:.2f},n:{len(final)})"
        )
    else:
        # R46-C — Slot Template Ranking (opt-in via V2_SLOT_TEMPLATE).
        # For non-LOOKUP archetypes with a slot_template policy, compose top-K
        # deterministically from popular/fresh/classic/personalized/wildcard
        # slots BEFORE falling back to DPP. LOOKUP always uses greedy top-score.
        _slot_on = (os.getenv("V2_SLOT_TEMPLATE") or "0").strip().lower() in (
            "1", "true", "yes", "on"
        )
        _archetype_active = intent.get("_query_archetype") or ""
        _ap_for_slot = intent.get("_archetype_policy") or {}
        _slot_tpl = _ap_for_slot.get("slot_template") if isinstance(_ap_for_slot, dict) else None
        _arc_off_flag = (
            "V2_SLOT_TEMPLATE_" + str(_archetype_active or "X").replace("_", "")
        ).upper()  # e.g. V2_SLOT_TEMPLATE_MOODBROWSE
        # Per-archetype override (default ON when master flag ON)
        _arc_arc_on = (os.getenv(_arc_off_flag) or "1").strip().lower() in (
            "1", "true", "yes", "on"
        )
        if (
            _slot_on and _arc_arc_on and _slot_tpl
            and _archetype_active and _archetype_active != "LOOKUP"
        ):
            try:
                final = apply_slot_template(
                    filtered, top_k=top_k, archetype=_archetype_active,
                    template=_slot_tpl, intent=intent,
                )
                trace["stages"].append(
                    f"slot_template={_archetype_active}({','.join(_slot_tpl)})"
                )
                _comp: Dict[str, int] = {}
                for _cs in final:
                    _sn = _cs.get("_slot") or "fill"
                    _comp[_sn] = _comp.get(_sn, 0) + 1
                trace["stages"].append(f"slot_composition={_comp}")
                trace["timings_ms"]["mmr"] = int((time.time() - t) * 1000)
                # Skip the dpp/mmr block below
                _slot_done = True
            except Exception as _slot_e:
                log.warning("R46-C slot_template fail: %s — fallback DPP", _slot_e)
                _slot_done = False
        else:
            _slot_done = False
        # Round 32-A — DPP diversification (replaces MMR Jaccard-genres).
        # Citation: Wilhelm 2018 YouTube RecSys. Uses BGE pairwise similarity
        # to capture sub-style (wuxia vs spy thriller cùng genre tag = action).
        # Fallback mmr_pick khi embedder unavailable hoặc DPP flag off.
        _dpp_on = (os.getenv("V2_DPP_DIVERSIFY") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        )
        if _slot_done:
            pass
        elif _dpp_on:
            try:
                _dpp_lambda = float(os.getenv("V2_DPP_LAMBDA") or "0.50")
            except ValueError:
                _dpp_lambda = 0.50
            # R39-C: subgenre hard cap from axis policy
            _ax_pol_fin = intent.get("_axis_policy") or {}
            _sub_cap = _ax_pol_fin.get("subgenre_hard_cap")
            # R44-A: per-class diversity override (LIGHT_ROMANCE/COZY/FUN_ANIMATION
            # get lower lambda → more diversity weight + finer bucket fallback).
            _div_policy_on = (os.getenv("V2_CLASS_DIVERSITY_LAMBDA") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            )
            _finer_field: Optional[str] = None
            _finer_cap_val = 2  # R45-E default
            if _div_policy_on:
                try:
                    from backend.intent_classes import INTENT_CLASS_CONFIGS as _ICC
                    _cls_cfg = _ICC.get(intent.get("_intent_class") or "", {})
                    _div_pol = _cls_cfg.get("diversity_policy") or {}
                    if "dpp_lambda" in _div_pol:
                        _dpp_lambda = float(_div_pol["dpp_lambda"])
                    if (os.getenv("V2_FINER_BUCKET_FALLBACK") or "1").strip().lower() in (
                        "1", "true", "yes", "on"
                    ):
                        _finer_field = _div_pol.get("finer_bucket_field")
                        _finer_cap_val = int(_div_pol.get("finer_bucket_cap") or 2)
                except Exception:
                    pass
            # R51-B — opt-in taste-quadrant SOFT penalty for DPP. Master flag
            # OFF by default to keep regression-risk low. Set V2_TASTE_QUADRANT=1
            # to enable; lambda governs strength of same-quadrant penalty.
            _tq_master_on = (
                os.getenv("V2_TASTE_QUADRANT") or "0"
            ).strip().lower() in ("1", "true", "yes", "on")
            try:
                _tq_lambda = float(os.getenv("V2_TASTE_QUADRANT_LAMBDA") or "0.12") if _tq_master_on else 0.0
            except ValueError:
                _tq_lambda = 0.12 if _tq_master_on else 0.0
            try:
                final = dpp_pick(
                    filtered, top_k=top_k, embedder=embeddings,
                    movies_df=movies_df, lambda_relevance=_dpp_lambda,
                    subgenre_hard_cap=(int(_sub_cap) if _sub_cap is not None else None),
                    finer_bucket_field=_finer_field,
                    finer_bucket_cap=_finer_cap_val,
                    taste_quadrant_lambda=_tq_lambda,
                )
                # Compute diversity score for trace
                if final and len(final) >= 2:
                    _genres_sets = [
                        set(str(c.get("genres") or "").lower().split())
                        for c in final
                    ]
                    _div_pairs = 0
                    _div_sum = 0.0
                    for _i in range(len(_genres_sets)):
                        for _j in range(_i + 1, len(_genres_sets)):
                            _a, _b = _genres_sets[_i], _genres_sets[_j]
                            if _a and _b:
                                _div_sum += 1.0 - (
                                    len(_a & _b) / max(1, len(_a | _b))
                                )
                                _div_pairs += 1
                    _div_score = _div_sum / max(1, _div_pairs)
                    # R51-C — surface median diversity_contribution annotated per pick
                    _dc_vals = [
                        float(c.get("_diversity_contribution") or 0.0)
                        for c in final if c.get("_diversity_contribution") is not None
                    ]
                    _dc_med = 0.0
                    if _dc_vals:
                        _dc_vals.sort()
                        _dc_med = round(_dc_vals[len(_dc_vals) // 2], 3)
                    trace["stages"].append(
                        f"dpp_pick(n:{len(final)},div_score:{_div_score:.2f},"
                        f"lambda:{_dpp_lambda:.2f},diversity_median:{_dc_med})"
                    )
                else:
                    trace["stages"].append(f"dpp_pick(n:{len(final)},lambda:{_dpp_lambda:.2f})")
                # R51-B trace: surface quadrant distribution when penalty was active
                if _tq_lambda > 0.0 and final:
                    _qc_map = final[-1].pop("_dpp_quadrant_count", None) or {}
                    _q_seen = sum(1 for v in _qc_map.values() if v > 0)
                    trace["stages"].append(
                        f"taste_quadrant_diversity(quadrants_seen:{_q_seen}/4,"
                        f"lambda:{_tq_lambda:.2f},dist:{_qc_map})"
                    )
            except Exception as e:
                log.warning("v2 dpp_pick fail (%s) — fallback MMR", e)
                final = mmr_pick(
                    filtered, top_k=top_k, lambda_=0.72,
                    subgenre_hard_cap=(int(_sub_cap) if _sub_cap is not None else None),
                )
                trace["stages"].append("mmr_fallback_dpp_failed")
        else:
            _ax_pol_fin2 = intent.get("_axis_policy") or {}
            _sub_cap2 = _ax_pol_fin2.get("subgenre_hard_cap")
            final = mmr_pick(
                filtered, top_k=top_k, lambda_=0.72,
                subgenre_hard_cap=(int(_sub_cap2) if _sub_cap2 is not None else None),
            )
    # R39-C: telemetry — surface subgenre cap hits từ last selected
    if final:
        _ch = final[-1].pop("_mmr_subgenre_cap_hits", None)
        _dh = final[-1].pop("_dpp_subgenre_cap_hits", None)
        _hits_val = _dh if _dh is not None else _ch
        if _hits_val is not None and int(_hits_val) > 0:
            trace["stages"].append(f"subgenre_cap_hits:{int(_hits_val)}")
    trace["timings_ms"]["mmr"] = int((time.time() - t) * 1000)

    # R29-G — Aspect coverage slot fill (PM-2 / xQuAD post-rerank guarantee).
    # Ensure mỗi required aspect (intent.include_genres) có ≥1 strong-evidence
    # candidate trong top-K. Sửa Wolf Warrior 2 problem: top-5 toàn action,
    # 0 romance dù query yêu cầu cả hai.
    if (os.getenv("V2_ASPECT_SLOT_FILL") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and final:
        try:
            try:
                _slot_thresh = float(os.getenv("V2_ASPECT_SLOT_THRESHOLD") or "0.50")
            except ValueError:
                _slot_thresh = 0.50
            final, _slot_info = apply_aspect_slot_fill(
                final, filtered, intent,
                top_k=top_k, strong_threshold=_slot_thresh,
            )
            if _slot_info["missing"] or _slot_info["swapped"]:
                trace["stages"].append(
                    f"aspect_slot_fill(missing:{_slot_info['missing']},"
                    f"swapped:{_slot_info['swapped']},"
                    f"thresh:{_slot_thresh:.2f})"
                )
        except Exception as e:
            log.warning("v2 aspect_slot_fill fail: %s", e)

    # R37-C: apply_aspect_harmonic_mean_gate consolidated into
    # apply_genre_aware_aspect_demote (post-floor). HM bonus now computed
    # in-line trong genre-aware stage để giảm 1 pass + 3 env flags.

    # ---- 7b-bis. Round 33-B — Dual-aspect hard floor (pre-PM-2).
    # Cho hybrid multi-aspect query (Action + Romance), mỗi top-K item phải
    # có min(strengths) ≥ V2_DUAL_ASPECT_FLOOR. Bắt single-aspect leak (Hero
    # với romance≈0.18, Us and Them với action≈0.30) trước khi PM-2 fine-tune.
    if (os.getenv("V2_DUAL_ASPECT_FLOOR_ENABLE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and final and len(final) >= 3:
        try:
            _ic_for_floor = intent.get("_intent_class") or ""
            if _ic_for_floor == "HYBRID_MULTI_ASPECT":
                try:
                    _da_floor = float(os.getenv("V2_DUAL_ASPECT_FLOOR") or "0.30")
                except ValueError:
                    _da_floor = 0.30
                try:
                    _da_rel_margin = float(os.getenv("V2_DUAL_ASPECT_REL_MARGIN") or "0.08")
                except ValueError:
                    _da_rel_margin = 0.08
                try:
                    _da_max_swaps = int(os.getenv("V2_DUAL_ASPECT_MAX_SWAPS") or "1")
                except ValueError:
                    _da_max_swaps = 1
                final, _da_info = apply_dual_aspect_floor(
                    final, filtered, intent,
                    floor=_da_floor,
                    rel_margin=_da_rel_margin,
                    max_swaps=_da_max_swaps,
                )
                if _da_info["marked"] or _da_info["swapped"]:
                    marked_summary = ",".join(
                        f"{m['title']}(min:{m['min_strength']:.2f})"
                        for m in _da_info["marked"][:3]
                    )
                    swap_summary = ",".join(
                        f"{s['out']!r}→{s['in']!r}(Δ:{s['rel_Δ']:+.2f})"
                        for s in _da_info["swapped"][:2]
                    )
                    trace["stages"].append(
                        f"dual_aspect_floor(floor:{_da_floor:.2f},"
                        f"marked:[{marked_summary}],"
                        f"swap:[{swap_summary}])"
                    )
                # R34-A — per-item snapshot: dual_aspect_floor only acts on `final`.
                # Record marked + swapped actions per affected title. Also snapshot
                # min_strength + strength columns for every item in final so research
                # can see which items passed the floor silently.
                if _per_item_trace_enabled():
                    _marked_set = {
                        str(m.get("title") or "").lower()
                        for m in _da_info.get("marked", [])
                    }
                    _swap_in_set = {
                        str(s.get("in") or "").lower()
                        for s in _da_info.get("swapped", [])
                    }
                    for _c in final:
                        _t = str(_c.get("movie") or "")
                        if not _t:
                            continue
                        _action = float(_c.get("action_strength") or 0.0) if _c.get("action_strength") is not None else None
                        _romance = float(_c.get("romance_strength") or 0.0) if _c.get("romance_strength") is not None else None
                        _min_s = None
                        if _action is not None and _romance is not None:
                            _min_s = min(_action, _romance)
                        _flag = "passed"
                        if _t.lower() in _swap_in_set:
                            _flag = "swap_in"
                        elif _t.lower() in _marked_set:
                            _flag = "marked"
                        _record_item_score(
                            trace, _t, "dual_aspect_floor",
                            min_strength=_min_s,
                            action_strength=_action,
                            romance_strength=_romance,
                            floor=_da_floor,
                            flag=_flag,
                        )
        except Exception as e:
            log.warning("v2 dual_aspect_floor fail: %s", e)

    # ---- 7b-post. Round 35-A2 — Genre-aware aspect demote (post-floor).
    # Run AFTER dual_aspect_floor để catch items mà floor swap vào nhưng
    # lacking Action genre tag (vd dual_aspect_floor swap White Snake → Us
    # and Them khi Us and Them min ≥ 0.30 nhưng không có Action tag).
    # Asymmetric: protect Action-tagged user-gold list (Hero/HOFD/Reign/
    # Curse all có Action tag → pass), kill Romance-only leak.
    if (os.getenv("V2_GENRE_AWARE_DEMOTE_ENABLE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and final and len(final) >= 3:
        try:
            _ic_for_gad = intent.get("_intent_class") or ""
            if _ic_for_gad == "HYBRID_MULTI_ASPECT":
                try:
                    _gad_threshold = float(
                        os.getenv("V2_GENRE_AWARE_STRENGTH_THRESHOLD") or "0.45"
                    )
                except ValueError:
                    _gad_threshold = 0.45
                try:
                    _gad_demote = float(
                        os.getenv("V2_GENRE_AWARE_DEMOTE_FACTOR") or "0.50"
                    )
                except ValueError:
                    _gad_demote = 0.50
                _gad_primary = (
                    os.getenv("V2_GENRE_AWARE_PRIMARY") or "Action"
                ).strip() or "Action"
                # R37-C: HM bonus params merged from former apply_aspect_harmonic_mean_gate
                try:
                    _hm_gate_env = float(
                        os.getenv("V2_DUAL_ASPECT_HM_GATE") or "0.55"
                    )
                except ValueError:
                    _hm_gate_env = 0.55
                try:
                    _hm_bonus_env = float(
                        os.getenv("V2_DUAL_ASPECT_HM_BONUS") or "0.10"
                    )
                except ValueError:
                    _hm_bonus_env = 0.10
                final, _gad_info = apply_genre_aware_aspect_demote(
                    final, intent,
                    strength_threshold=_gad_threshold,
                    demote_factor=_gad_demote,
                    primary_genre=_gad_primary,
                    filtered_pool=filtered,
                    swap_replacement=True,
                    max_swaps=2,
                    hm_gate=_hm_gate_env,
                    hm_bonus_weight=_hm_bonus_env,
                )
                if _gad_info["demoted"] or _gad_info["passed"] or _gad_info.get("hm_boosted"):
                    demoted_summary = ",".join(_gad_info["demoted_titles"][:3])
                    swap_summary = ",".join(
                        f"{s['out']!r}→{s['in']!r}"
                        for s in _gad_info.get("swapped") or []
                    )
                    hm_summary = (
                        f",hm_boost:{_gad_info.get('hm_boosted', 0)}"
                        f"/below:{_gad_info.get('hm_below_gate', 0)}"
                        f"(gate:{_hm_gate_env:.2f})"
                    )
                    trace["stages"].append(
                        f"genre_aware_demote(primary:{_gad_info['primary_genre']},"
                        f"thresh:{_gad_threshold:.2f},"
                        f"demote:{_gad_info['demoted']},"
                        f"pass:{_gad_info['passed']}"
                        + (f",titles:[{demoted_summary}]"
                           if demoted_summary else "")
                        + (f",swap:[{swap_summary}]" if swap_summary else "")
                        + hm_summary
                        + ")"
                    )
                _snapshot_stage_fields(
                    trace, final, "genre_aware_demote",
                    fields=[
                        "_genre_aware_action", "_genre_aware_reason",
                        "_aspect_hm", "_aspect_hm_action",
                        "ranking_score",
                    ],
                    extra={"threshold": _gad_threshold, "hm_gate": _hm_gate_env},
                )
        except Exception as e:
            log.warning("v2 genre_aware_aspect_demote fail: %s", e)

    # ---- 7c. Round 32-H — PM-2 proportional aspect calibration.
    # Citation: Dang & Croft 2012 "Diversity by Proportionality" (SIGIR).
    # Distinct từ R29-G (binary "≥1 per aspect"): PM-2 ensure DISTRIBUTION matches
    # target. Query "Action + Romance" → target uniform 50/50. Hiện top-5 thường
    # action-heavy (avg 0.76) vs romance (avg 0.65). PM-2 swap weakest candidate
    # với deficit-aspect candidate trong filtered pool nếu gap > V2_PM2_GAP_THR.
    if (os.getenv("V2_PM2_CALIBRATE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ) and final and len(final) >= 3:
        try:
            _pm2_genres = list(intent.get("hard_filters", {}).get("include_genres") or [])
            if len(_pm2_genres) >= 2:
                try:
                    _pm2_gap_thr = float(os.getenv("V2_PM2_GAP_THR") or "0.18")
                except ValueError:
                    _pm2_gap_thr = 0.18
                # Compute current aspect averages
                _strength_cols_map = {
                    "Action": "action_strength", "Romance": "romance_strength",
                    "Crime": "crime_strength", "Thriller": "thriller_strength",
                    "Horror": "horror_strength", "Comedy": "comedy_strength",
                    "Drama": "drama_strength", "Sci-Fi": "scifi_strength",
                    "Science Fiction": "scifi_strength",
                }
                _aspect_avgs: Dict[str, float] = {}
                _aspect_cols: Dict[str, str] = {}
                for _g in _pm2_genres:
                    _col = _strength_cols_map.get(str(_g))
                    if not _col:
                        continue
                    _vals = []
                    for _c in final:
                        _v = _c.get(_col)
                        if _v is not None:
                            try:
                                _fv = float(_v)
                                if _fv == _fv:
                                    _vals.append(_fv)
                            except (TypeError, ValueError):
                                pass
                    if _vals:
                        _aspect_avgs[_g] = sum(_vals) / len(_vals)
                        _aspect_cols[_g] = _col
                if len(_aspect_avgs) >= 2:
                    # Find deficit aspect (lowest avg)
                    _deficit_g = min(_aspect_avgs.keys(), key=lambda x: _aspect_avgs[x])
                    _surplus_g = max(_aspect_avgs.keys(), key=lambda x: _aspect_avgs[x])
                    _gap = _aspect_avgs[_surplus_g] - _aspect_avgs[_deficit_g]
                    if _gap > _pm2_gap_thr:
                        # Find best candidate in filtered (not in final) with high deficit-aspect.
                        _final_titles = {str(c.get("movie") or "").lower() for c in final}
                        _deficit_col = _aspect_cols[_deficit_g]
                        _candidates_for_swap: List[Tuple[float, Dict[str, Any]]] = []
                        for _c in filtered:
                            _t = str(_c.get("movie") or "").lower()
                            if _t in _final_titles or not _t:
                                continue
                            _v = _c.get(_deficit_col)
                            if _v is None:
                                continue
                            try:
                                _fv = float(_v)
                                if _fv == _fv and _fv >= 0.55:
                                    # Also require minimum opposing aspect
                                    _surp_col = _aspect_cols[_surplus_g]
                                    _sv = _c.get(_surp_col)
                                    try:
                                        _sf = float(_sv) if _sv is not None else 0.0
                                        if _sf != _sf:
                                            _sf = 0.0
                                    except (TypeError, ValueError):
                                        _sf = 0.0
                                    # R33-A — bump surplus floor 0.30 → V2_PM2_SURPLUS_FLOOR
                                    # (default 0.45). Combined với deficit ≥ 0.55, swap-in
                                    # phải dual-aspect đủ mạnh — Us and Them (action≈0.30)
                                    # không còn lọt qua.
                                    try:
                                        _pm2_surp_floor = float(os.getenv("V2_PM2_SURPLUS_FLOOR") or "0.45")
                                    except ValueError:
                                        _pm2_surp_floor = 0.45
                                    if _sf >= _pm2_surp_floor:
                                        _candidates_for_swap.append((_fv, _c))
                            except (TypeError, ValueError):
                                pass
                        if _candidates_for_swap:
                            _candidates_for_swap.sort(key=lambda x: -x[0])
                            _swap_in = _candidates_for_swap[0][1]
                            # Swap out: weakest candidate by surplus-aspect (the one most
                            # over-represented). I.e. the one with high surplus + low deficit.
                            _surplus_col = _aspect_cols[_surplus_g]
                            _weakest_idx = -1
                            _weakest_score = float("-inf")
                            for _i, _c in enumerate(final):
                                _sv = _c.get(_surplus_col, 0.0)
                                _dv = _c.get(_deficit_col, 0.0)
                                try:
                                    _ss = float(_sv) if _sv is not None else 0.0
                                    _ds = float(_dv) if _dv is not None else 0.0
                                    if _ss != _ss:
                                        _ss = 0.0
                                    if _ds != _ds:
                                        _ds = 0.0
                                    # Score: more surplus + less deficit = swap candidate
                                    _swap_score = _ss - _ds
                                    if _swap_score > _weakest_score:
                                        _weakest_score = _swap_score
                                        _weakest_idx = _i
                                except (TypeError, ValueError):
                                    pass
                            if _weakest_idx >= 0:
                                _out_title = final[_weakest_idx].get("movie")
                                _in_title = _swap_in.get("movie")
                                # R33-A — relevance gate: từ chối swap nếu kéo ranking
                                # score xuống quá V2_PM2_REL_MARGIN. Fix Reign of
                                # Assassins → Us and Them regression (R32).
                                try:
                                    _pm2_rel_margin = float(os.getenv("V2_PM2_REL_MARGIN") or "0.05")
                                except ValueError:
                                    _pm2_rel_margin = 0.05
                                _swap_in_score = float(_swap_in.get("ranking_score") or 0.0)
                                _swap_out_score = float(
                                    final[_weakest_idx].get("ranking_score") or 0.0
                                )
                                if not _pm2_swap_relevance_ok(
                                    _swap_in_score,
                                    _swap_out_score,
                                    margin=_pm2_rel_margin,
                                ):
                                    _rel_loss = _swap_out_score - _swap_in_score
                                    trace["stages"].append(
                                        f"pm2_calibrate(deficit:{_deficit_g}={_aspect_avgs[_deficit_g]:.2f},"
                                        f"surplus:{_surplus_g}={_aspect_avgs[_surplus_g]:.2f},"
                                        f"gap:{_gap:.2f},"
                                        f"rejected:rel_loss={_rel_loss:.2f}>{_pm2_rel_margin:.2f},"
                                        f"kept:{_out_title!r})"
                                    )
                                else:
                                    final[_weakest_idx] = _swap_in
                                    _rel_delta = _swap_in_score - _swap_out_score
                                    trace["stages"].append(
                                        f"pm2_calibrate(deficit:{_deficit_g}={_aspect_avgs[_deficit_g]:.2f},"
                                        f"surplus:{_surplus_g}={_aspect_avgs[_surplus_g]:.2f},"
                                        f"gap:{_gap:.2f},swap:{_out_title!r}→{_in_title!r},"
                                        f"rel_Δ:{_rel_delta:+.2f})"
                                    )
                            else:
                                trace["stages"].append(
                                    f"pm2_calibrate(gap:{_gap:.2f},no_swap_target)"
                                )
                        else:
                            trace["stages"].append(
                                f"pm2_calibrate(gap:{_gap:.2f},no_swap_candidate)"
                            )
                    else:
                        trace["stages"].append(
                            f"pm2_calibrate(gap:{_gap:.2f}≤{_pm2_gap_thr:.2f},balanced)"
                        )
                # R34-A — per-item snapshot after PM-2 settles. Record final
                # aspect strengths + ranking_score per top-K item so research can
                # see whether PM-2 swapped or kept and the post-swap distribution.
                if _per_item_trace_enabled() and final:
                    for _c in final:
                        _t = str(_c.get("movie") or "")
                        if not _t:
                            continue
                        _payload: Dict[str, Any] = {
                            "ranking_score": _c.get("ranking_score"),
                        }
                        for _g, _col in _aspect_cols.items():
                            _payload[_col] = _c.get(_col)
                        _record_item_score(
                            trace, _t, "pm2_calibrate", **_payload
                        )
        except Exception as e:
            log.warning("v2 pm2_calibrate fail: %s", e)

    # ---- 8. Reasons — LLM batch (1 call) nếu V2_LLM_REASONS=1, fallback template.
    # R47-A: V2_REASONS_TEMPLATE_ONLY=1 short-circuits LLM entirely. Template
    # waterfall (Tier 2-5: signature.natural → _TAG_TO_NATURAL → raw signature
    # → class allowed_dims) ships 4-tier vibrant reasons in ~10ms instead of
    # 36s LLM wallclock. Major latency win.
    intent_summary = trace["intent_summary"]
    llm_reasons: Dict[int, str] = {}
    _reasons_template_only = (
        os.getenv("V2_REASONS_TEMPLATE_ONLY") or "0"
    ).strip().lower() in ("1", "true", "yes", "on")
    if _reasons_template_only:
        trace["stages"].append("reasons_template_only=1(llm_skipped)")
        trace["timings_ms"]["llm_reasons"] = 0
    else:
        try:
            from backend.llmrec_reasons import generate_reasons_for_picks, enabled as _llm_reasons_enabled
            if _llm_reasons_enabled():
                t = time.time()
                llm_reasons = generate_reasons_for_picks(
                    query=query, picks=final, profile=profile, movies_df=movies_df,
                    trace=trace, intent_obj=intent,
                )
                trace["timings_ms"]["llm_reasons"] = int((time.time() - t) * 1000)
                trace["stages"].append(f"llm_reasons={len(llm_reasons)}/{len(final)}")
        except Exception as e:
            log.warning("v2 llm_reasons fail: %s", e)
    # Attach reasons by TITLE (not position) — chống mismatch khi MMR reorder.
    # Fix #57: llm_reasons giờ trả Dict[title_lower, reason].
    for rec in final:
        pt = str(rec.get("movie") or "").strip().lower()
        r = llm_reasons.get(pt) if pt else None
        if r:
            rec["llm_reason"] = r
            rec["reason_source"] = "llm"
        else:
            # Pass full intent (chứa _intent_class_config) → template fallback
            # đọc class allowed_dims để pick vibe descriptors theo class. Round 2.
            rec["llm_reason"] = _build_reason(rec, intent, profile=profile, movies_df=movies_df)
            rec["reason_source"] = "template"
        # Round 21 — hybrid genre coverage guard. Áp dụng cho cả LLM path và
        # template fallback. Nếu intent có ≥2 explicit genre và reason chỉ
        # mention 1 axis → append soft phrase bridge sang genre còn lại.
        rec["llm_reason"] = _ensure_hybrid_genre_coverage(
            rec["llm_reason"], intent, candidate=rec,
        )

    # Score normalization. Round 28-E: tanh-based quantile calibration thay
    # legacy clamp+rank-step formula. Mục đích: spread mượt (gradient ~0.10
    # mỗi rank) thay cliff 1.0→0.83→0.56. Top-1 ≈ 0.95-0.99, gradient nhẹ
    # xuống đến ~0.40 cho rank cuối.
    #
    # Legacy formula bug: chỉ áp dụng tiebreak khi rs > 1.0; nếu top-1 raw=1.5
    # → clamp 1.0, top-2 raw=0.83 → giữ 0.83 → cliff 0.17.
    # Tanh formula: z = (raw - μ) / σ; calibrated = 0.5 + 0.45 * tanh(z/1.5).
    #
    # Rollback: V2_SCORE_CALIBRATE=0 → revert legacy formula.
    sorted_idx = sorted(
        range(len(final)),
        key=lambda i: -float(final[i].get("ranking_score", 0.5) or 0.5),
    )
    raw_rank_of: Dict[int, int] = {idx: rank for rank, idx in enumerate(sorted_idx)}
    for idx, rec in enumerate(final):
        try:
            rs = float(rec.get("ranking_score", 0.5) or 0.5)
        except (TypeError, ValueError):
            rs = 0.5
        rec["_raw_ranking_score"] = round(rs, 4)
        # Clean "nan"/None/empty metadata ra khỏi response cuối.
        for fld in ("language", "synopsis", "poster_path", "director", "genres"):
            v = rec.get(fld)
            if v is None:
                rec[fld] = ""
                continue
            s = str(v).strip()
            if not s or s.lower() in ("nan", "none"):
                rec[fld] = ""

    _calibrate_on = (os.getenv("V2_SCORE_CALIBRATE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if _calibrate_on and final:
        _calibrate_ranking_scores(final, raw_rank_of, trace=trace)
    else:
        # Legacy fallback: clamp + rank-step tiebreak cho raw > 1.0.
        for idx, rec in enumerate(final):
            try:
                rs = float(rec.get("_raw_ranking_score") or 0.5)
            except (TypeError, ValueError):
                rs = 0.5
            if rs <= 1.0:
                rec["ranking_score"] = round(max(0.0, rs), 4)
            else:
                rank = raw_rank_of.get(idx, 0)
                try:
                    vc = int(rec.get("vote_count") or 0)
                except (TypeError, ValueError):
                    vc = 0
                pop_bonus = math.log1p(max(vc, 0)) / 2400.0
                pop_bonus = min(pop_bonus, 0.005)
                score = 1.0 - rank * 0.01 + pop_bonus
                rec["ranking_score"] = round(max(0.0, min(1.0, score)), 4)

    # ---- Round 25-C — Post-rank exclude rejected films + update session state.
    if _session_on and session_id:
        try:
            from backend.session_state_store import get_session_store
            _ss = get_session_store()
            # Exclude rejected (post-rank guard — frontend cũng có thể đã filter,
            # nhưng defense-in-depth).
            _st_cur = _ss.get(session_id)
            if _st_cur and _st_cur.rejected_films:
                _rej_set = {t.lower() for t in _st_cur.rejected_films}
                _before = len(final)
                final = [r for r in final if str(r.get("movie", "")).lower() not in _rej_set]
                if _before != len(final):
                    trace["stages"].append(
                        f"session_state_excluded={_before - len(final)}"
                    )
            # Update session with current turn's intent_class + genres
            _ic_cur = intent.get("_intent_class") or ""
            _genres_cur: List[str] = []
            try:
                _hf_cur = intent.get("hard_filters") or {}
                _genres_cur = [str(g).strip().lower() for g in (_hf_cur.get("include_genres") or []) if str(g).strip()]
            except Exception:
                _genres_cur = []
            _ss.update(
                session_id,
                intent_class=_ic_cur or None,
                query=query,
                current_genres=_genres_cur,
            )
        except Exception as e:
            log.warning("v2 R25-C session post-update fail: %s", e)

    trace["timings_ms"]["total"] = int((time.time() - t0) * 1000)
    trace["stages"].append(f"final={len(final)}")
    # R34-A — per-item snapshot at final: rank position + ranking_score +
    # aspect strengths + min_strength + harmonic mean (proxy gold metric).
    if _per_item_trace_enabled() and final:
        for _i, _c in enumerate(final):
            _t = str(_c.get("movie") or "")
            if not _t:
                continue
            _action = None
            _romance = None
            try:
                if _c.get("action_strength") is not None:
                    _action = float(_c.get("action_strength"))
                    if _action != _action:
                        _action = None
            except (TypeError, ValueError):
                _action = None
            try:
                if _c.get("romance_strength") is not None:
                    _romance = float(_c.get("romance_strength"))
                    if _romance != _romance:
                        _romance = None
            except (TypeError, ValueError):
                _romance = None
            _min_s = None
            _harmonic = None
            if _action is not None and _romance is not None:
                _min_s = min(_action, _romance)
                if (_action + _romance) > 0:
                    _harmonic = (2.0 * _action * _romance) / (_action + _romance)
            _record_item_score(
                trace, _t, "final",
                rank=_i + 1,
                ranking_score=_c.get("ranking_score"),
                action_strength=_action,
                romance_strength=_romance,
                min_strength=_min_s,
                harmonic_mean=_harmonic,
            )

    # ---- Round 30-B — expose query_hash in trace so frontend can echo back to
    # /recommendations/feedback as the join key with v2_telemetry.
    try:
        from backend.v2_telemetry import _hash as _v2_hash
        trace["query_hash"] = _v2_hash(query or "", 10)
    except Exception:
        pass

    # ---- Round 26-F — v2 telemetry foundation (best-effort, async-safe).
    try:
        from backend.v2_telemetry import log_v2_decision
        _expansion_used: List[str] = []
        for st in trace.get("stages", []):
            ss = str(st)
            if ss.startswith("hyde_lite_expanded"):
                _expansion_used.append("hyde")
            elif ss.startswith("ref_film_expansion"):
                _expansion_used.append("ref_film")
            elif ss.startswith("recent_intent"):
                _expansion_used.append("recent_intent")
            elif ss.startswith("cooccur_boost"):
                _expansion_used.append("cooccur")
            elif ss.startswith("session_state("):
                _expansion_used.append("session_state")
        _top_ids: List[int] = []
        for r in (final or [])[:10]:
            try:
                _id = r.get("id") or r.get("movie_id") or 0
                _top_ids.append(int(_id) if _id else 0)
            except (TypeError, ValueError):
                _top_ids.append(0)
        log_v2_decision(
            user_id=user_id,
            session_id=session_id,
            query=query,
            intent_class=intent.get("_intent_class"),
            alpha=trace.get("profile_blend", {}).get("alpha_query"),
            beta=trace.get("profile_blend", {}).get("beta_penalty"),
            gamma=trace.get("profile_blend", {}).get("gamma_axes"),
            spec_score=trace.get("profile_blend", {}).get("spec_score"),
            expansion_used=_expansion_used,
            top_k_ids=_top_ids,
            extra={
                "latency_ms": trace["timings_ms"].get("total"),
                "n_final": len(final),
                # Round 30-C — track cooccur signal health across users; 0.0 if
                # store has no overlap (cold-start user or title-translation gap).
                "cooccur_signal": round(float(_cooccur_avg_signal), 4),
            },
        )
    except Exception as e:
        log.warning("v2 R26-F telemetry log fail: %s", e)

    # ─── R39-E: Online PSS + A/B bucket logging ────────────────────────────
    try:
        from backend.online_metrics import (
            assign_bucket as _ab_assign,
            compute_pss as _ab_pss,
            compute_topk_subgenre_entropy as _ab_entropy,
            log_request as _ab_log,
        )
        _ab_bucket = _ab_assign(user_id)
        # Taste vector (cached) for PSS
        _taste_v = None
        if user_id:
            try:
                from backend.user_taste_vector import get_cached_taste_vector
                from backend.user_behavior_store import store as _bs_pss
                _taste_v = get_cached_taste_vector(user_id, embeddings, _bs_pss)
            except Exception:
                _taste_v = None
        # Embed top picks for PSS (cheap — top-K usually 5-10)
        _pick_embs: List[Any] = []
        if _taste_v is not None and final:
            for _pk in final[:10]:
                _ptxt = str(_pk.get("movie") or "")
                if not _ptxt:
                    continue
                try:
                    _pick_embs.append(_embed_query_cached(embeddings, _ptxt))
                except Exception:
                    continue
        _pss_val = _ab_pss(_taste_v, _pick_embs)
        _ent_val = _ab_entropy(_subgenre_bucket(c) for c in (final or []))
        # R44-E: also capture cooccur health + clarity + class for per-class dashboard
        _r44_extra = {
            "cooccur_active": bool(_cooccur_avg_signal and _cooccur_avg_signal > 0),
            "cooccur_signal": round(float(_cooccur_avg_signal or 0.0), 4),
            "clarity": (intent.get("_query_clarity") or {}).get("clarity") if isinstance(intent.get("_query_clarity"), dict) else None,
            "alpha_query": (trace.get("profile_blend") or {}).get("alpha_query"),
        }
        _ab_log(
            user_id=user_id,
            intent_axis=intent.get("_intent_axis"),
            intent_class=intent.get("_intent_class"),
            ab_bucket=_ab_bucket,
            pss=_pss_val,
            subgenre_entropy=_ent_val,
            latency_ms=trace["timings_ms"].get("total"),
            n_final=len(final),
            extra=_r44_extra,
        )
        trace["online_pss"] = _pss_val
        trace["ab_bucket"] = _ab_bucket
        trace["subgenre_entropy"] = _ent_val

        # ─── R56-A: per-recommendation impression logging ──────────────────
        # Emit one jsonl row per top-K pick to online_impressions.jsonl.
        # Required upstream data source for R54 LightGBM LTR training (joins
        # with /user/behavior events on rec_id). Independent of PSS log.
        try:
            from backend.online_metrics import log_impressions as _r56_log_imp
            # Compute active feature flags for A/B segmentation downstream
            _r56_flags: List[str] = []
            for _flag in (
                "V2_USER_AXIS_VEC", "V2_PERSONALIZATION_SCORE", "V2_NOVELTY_BOOST",
                "V2_TASTE_QUADRANT", "V2_MOOD_SOFT_SUBTYPE",
            ):
                _v = (os.getenv(_flag) or "").strip().lower()
                if _v in ("1", "true", "yes", "on"):
                    _r56_flags.append(_flag)
            _r56_log_imp(
                user_id=user_id,
                query=query,
                archetype=intent.get("_query_archetype"),
                archetype_subtype=intent.get("_archetype_subtype"),
                intent_class=intent.get("_intent_class"),
                ab_bucket=_ab_bucket,
                picks=final or [],
                feature_flags=_r56_flags,
            )
        except Exception as _imp_e:
            log.warning("v2 R56-A log_impressions fail: %s", _imp_e)
    except Exception as _ab_e:
        log.warning("v2 R39-E online metrics fail: %s", _ab_e)

    # R44-C: latency breakdown — surface top hot stages + slice totals.
    # Helps diagnose 50s p50 by identifying which stage is dominant.
    if (os.getenv("V2_LATENCY_BREAKDOWN") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            _total_ms = int((time.time() - t0) * 1000)
            trace["timings_ms"]["total"] = _total_ms
            _tm = dict(trace.get("timings_ms") or {})
            # Sort stages by latency desc, take top-8
            _top_stages = sorted(_tm.items(), key=lambda kv: -kv[1])[:8]
            _llm_ms = (_tm.get("llm_rerank") or 0) + int(trace.get("llm_reasons_latency_ms") or 0)
            _retr_ms = (_tm.get("embed_query") or 0) + (_tm.get("faiss_search") or 0)
            _scoring_ms = sum(v for k, v in _tm.items()
                              if k in ("cf_blend", "axes_blend", "hard_filter",
                                       "cross_encoder", "mmr"))
            trace["latency_breakdown"] = {
                "total_ms": _total_ms,
                "top_stages": dict(_top_stages),
                "slice_llm_ms": _llm_ms,
                "slice_retrieval_ms": _retr_ms,
                "slice_scoring_ms": _scoring_ms,
            }
        except Exception as _lb_e:
            log.warning("R44-C latency_breakdown fail: %s", _lb_e)

    return final, trace


# ---------------------------------------------------------------------------
# Reason builder — deterministic VN sentence per pick.
# ---------------------------------------------------------------------------
_GENRE_VN: Dict[str, str] = {
    "action": "hành động", "adventure": "phiêu lưu", "animation": "hoạt hình",
    "comedy": "hài", "crime": "tội phạm", "documentary": "tài liệu",
    "drama": "tâm lý", "family": "gia đình", "fantasy": "giả tưởng",
    "history": "lịch sử", "horror": "kinh dị", "music": "âm nhạc",
    "mystery": "trinh thám", "romance": "lãng mạn", "science fiction": "khoa học viễn tưởng",
    "sci-fi": "khoa học viễn tưởng", "thriller": "giật gân", "war": "chiến tranh",
    "western": "viễn tây",
}

_LANG_ISO_VN: Dict[str, str] = {
    "ko": "Hàn Quốc", "en": "Mỹ/Anh", "ja": "Nhật", "zh": "Trung Quốc",
    "fr": "Pháp", "de": "Đức", "it": "Ý", "es": "Tây Ban Nha",
    "ru": "Nga", "th": "Thái", "hi": "Ấn Độ", "vi": "Việt Nam",
}


_GENRE_VI_MAP: Dict[str, str] = {
    "animation": "hoạt hình", "comedy": "hài", "action": "hành động",
    "adventure": "phiêu lưu", "drama": "tâm lý", "romance": "lãng mạn",
    "thriller": "giật gân", "mystery": "trinh thám", "crime": "tội phạm",
    "horror": "kinh dị", "fantasy": "kỳ ảo", "science fiction": "khoa học viễn tưởng",
    "sci-fi": "khoa học viễn tưởng", "family": "gia đình", "history": "lịch sử",
    "war": "chiến tranh", "music": "âm nhạc", "documentary": "tài liệu",
    "western": "miền tây", "tv movie": "phim truyền hình",
}


def _vi_genres(raw: str, limit: int = 3) -> List[str]:
    """Map chuỗi genres 'Animation Comedy Family' (hoặc cách bởi dấu phẩy) → list Việt."""
    s = str(raw or "").strip().lower()
    if not s or s == "nan":
        return []
    parts = re.split(r"[,/;\s]+", s)
    out: List[str] = []
    seen = set()
    for p in parts:
        if not p:
            continue
        # Ghép 2 từ cho "science fiction"
        vi = _GENRE_VI_MAP.get(p)
        if vi and vi not in seen:
            out.append(vi)
            seen.add(vi)
    # Bonus: science fiction (2 tokens)
    if "science fiction" in s and "khoa học viễn tưởng" not in seen:
        out.insert(0, "khoa học viễn tưởng")
    return out[:limit]


# Tone thật của phim (EN từ aug_mood) → tiếng Việt
_MOOD_VI_MAP: Dict[str, str] = {
    "dark": "tối tăm", "tense": "căng thẳng", "gritty": "khốc liệt",
    "violent": "bạo lực", "dystopian": "phản địa đàng",
    "philosophical": "triết lý", "cerebral": "trí tuệ",
    "psychological": "tâm lý", "surreal": "siêu thực",
    "existential": "hiện sinh", "melancholy": "u buồn",
    "contemplative": "suy ngẫm", "bleak": "u ám",
    "cyberpunk": "cyberpunk", "nihilistic": "hư vô",
    "warm": "ấm áp", "uplifting": "lạc quan", "heartwarming": "ấm lòng",
    "whimsical": "kỳ thú", "playful": "vui tươi", "witty": "dí dỏm",
    "comedic": "hài hước", "hopeful": "hy vọng",
    "bittersweet": "đắng-ngọt", "nostalgic": "hoài niệm",
    "romantic": "lãng mạn", "epic": "hùng tráng",
    "haunting": "ám ảnh", "intense": "căng",
}

# Phân loại light/dark để phát hiện mâu thuẫn intent vs film
_LIGHT_MOOD_KEYS_EN = {"warm", "uplifting", "heartwarming", "whimsical", "playful",
                       "witty", "comedic", "hopeful", "romantic"}
_DARK_MOOD_KEYS_EN = {"dark", "tense", "gritty", "violent", "dystopian",
                      "bleak", "nihilistic", "haunting", "melancholy", "cyberpunk"}
_LIGHT_MOOD_VI = {"vui vẻ", "vui nhộn", "ấm áp", "tươi sáng", "lạc quan",
                  "ấm lòng", "vui tươi", "dí dỏm", "hài hước", "hy vọng",
                  "lãng mạn", "kỳ thú", "nhẹ nhàng"}


def _vi_moods(raw: str, limit: int = 2) -> List[str]:
    """Map chuỗi aug_mood 'dark tense philosophical' → list Việt."""
    s = str(raw or "").strip().lower()
    if not s or s == "nan":
        return []
    parts = re.split(r"[,/;\s]+", s)
    out: List[str] = []
    seen = set()
    for p in parts:
        p = p.strip()
        if not p:
            continue
        vi = _MOOD_VI_MAP.get(p)
        if vi and vi not in seen:
            out.append(vi)
            seen.add(vi)
    return out[:limit]


def _is_dark_mood(aug_mood: str) -> bool:
    s = str(aug_mood or "").lower()
    return any(k in s for k in _DARK_MOOD_KEYS_EN)


_SEVERE_DARK_KEYS_EN = {"bleak", "violent", "nihilistic", "dystopian",
                        "nightmare", "tragic", "haunting", "gritty"}


def _is_severe_dark_mood(aug_mood: str) -> bool:
    """≥2 severe-dark keywords → mới được phép dùng 'tuy không X nhưng' apology."""
    s = str(aug_mood or "").lower()
    matched = sum(1 for k in _SEVERE_DARK_KEYS_EN if k in s)
    return matched >= 2


def _is_light_intent(mood_vi: str) -> bool:
    return str(mood_vi or "").strip().lower() in {m.lower() for m in _LIGHT_MOOD_VI}


# Round 21 — Genre VN bridge dùng cho reason coverage check. Map mỗi TMDb genre
# sang token-set VN — chỉ cần reason chứa ≥1 token trong set là coi như "cover".
_GENRE_REASON_TOKENS: Dict[str, List[str]] = {
    "action": ["hành động", "action", "võ thuật", "đối đầu", "chiến đấu", "bom tấn", "kinetic"],
    "romance": ["lãng mạn", "tình yêu", "chemistry", "romance", "tình cảm", "ấm áp"],
    "comedy": ["hài", "vui nhộn", "dí dỏm", "tươi sáng", "comedy"],
    "drama": ["tâm lý", "drama", "sâu sắc", "nhân văn"],
    "horror": ["kinh dị", "rợn người", "ám ảnh", "horror", "ghê rợn"],
    "thriller": ["thriller", "căng thẳng", "hồi hộp", "ly kỳ", "giật gân"],
    "mystery": ["bí ẩn", "mystery", "ẩn số", "trinh thám"],
    "crime": ["tội phạm", "crime", "băng đảng", "hình sự"],
    "sci-fi": ["sci-fi", "khoa học viễn tưởng", "viễn tưởng", "futuristic"],
    "science fiction": ["sci-fi", "khoa học viễn tưởng", "viễn tưởng", "futuristic"],
    "fantasy": ["fantasy", "phép thuật", "thần thoại", "siêu nhiên"],
    "adventure": ["phiêu lưu", "adventure", "hành trình"],
    "animation": ["hoạt hình", "animation", "anime"],
    "war": ["chiến tranh", "war", "trận chiến"],
    "western": ["western", "viễn tây", "cowboy"],
    "music": ["âm nhạc", "music", "ca nhạc"],
    "family": ["gia đình", "family", "trẻ em"],
    "documentary": ["tài liệu", "documentary"],
    "history": ["lịch sử", "history", "cổ trang"],
}


def _ensure_hybrid_genre_coverage(
    reason: str,
    intent: Dict[str, Any],
    candidate: Optional[Dict[str, Any]] = None,
) -> str:
    """Khi intent có ≥2 explicit genre, đảm bảo reason chạm vào CẢ 2 dimension.
    Nếu thiếu, append soft phrase. Generic cho mọi hybrid (action+romance,
    horror+comedy, sci-fi+drama...). Không curate per-pair.

    Round 28-B/A guard: nếu candidate được pass vào và missing genre KHÔNG
    có evidence (overview + aug_themes), KHÔNG append bridge phrase. Tránh
    hallucinate "Mang thêm chất lãng mạn" cho phim không có romance.
    """
    if not reason:
        return reason
    if (os.getenv("V2_REASON_GENRE_COVERAGE_GUARD") or "1").strip() != "1":
        return reason
    hf = intent.get("hard_filters") or {}
    include_g = [str(g).strip() for g in (hf.get("include_genres") or []) if str(g).strip()]
    if len(include_g) < 2:
        return reason
    reason_low = reason.lower()
    missing: List[str] = []
    for g in include_g:
        gl = g.lower()
        toks = _GENRE_REASON_TOKENS.get(gl, [gl])
        if not any(t in reason_low for t in toks):
            missing.append(g)
    if not missing:
        return reason
    g_mis = missing[0]
    # Round 28 — evidence guard: chỉ append nếu candidate thật sự support
    # genre này. Tránh "Mang thêm chất lãng mạn" cho thriller không romance.
    if candidate is not None:
        try:
            ev, bd = _candidate_evidence_score(candidate, [g_mis])
            if bd.get(g_mis.lower(), 0.0) < 0.5:
                return reason
        except Exception:
            pass
    bridge_tokens = _GENRE_REASON_TOKENS.get(g_mis.lower(), [g_mis.lower()])
    primary = bridge_tokens[0]
    sep = "." if not reason.rstrip().endswith((".", "!", "?")) else ""
    return f"{reason}{sep} Mang thêm chất {primary}."


def _build_reason(
    rec: Dict[str, Any],
    intent: Dict[str, Any],
    *,
    profile: Optional[Dict[str, Any]] = None,
    movies_df: Any = None,
) -> str:
    """Template fallback — EXPERIENTIAL, class-aware (Round 2 Phase 6b).

    Format mới: '<title> mang vibe <2 allowed_dim từ class>, [film tone từ aug_mood].
    Hợp cho ai thích <intent.themes hoặc class friendly name>.'

    KHÔNG dump metadata (quốc gia / năm / genres / đạo diễn) — đó là root cause
    leak template-style. Vibe descriptors lấy từ class.allowed_dims để đảm bảo
    tone alignment với current query (LIGHT_ROMANCE → ấm áp/chemistry, NOIR_THRILLER
    → tăm tối/mưu mô…).
    """
    title = str(rec.get("movie") or "").strip()
    if not title:
        return "Gợi ý theo gu của bạn."

    # ---- Lấy aug_mood + class config ----
    aug_mood_raw = ""
    if movies_df is not None:
        try:
            idx = movies_df.index[movies_df["title"].astype(str) == title]
            if len(idx) > 0 and "aug_mood" in movies_df.columns:
                row = movies_df.iloc[idx[0]]
                v_mood = row.get("aug_mood") if hasattr(row, "get") else None
                if v_mood is not None and str(v_mood).strip() and str(v_mood).strip().lower() != "nan":
                    aug_mood_raw = str(v_mood).strip()
        except Exception:
            pass
    aug_mood_raw = _resolve_aug_mood(title, aug_mood_raw)
    film_moods_vi = _vi_moods(aug_mood_raw, limit=2)

    # Class config — đọc allowed_dims để pick vibe descriptors khớp intent class.
    class_cfg = (intent.get("_intent_class_config") or {}) if isinstance(intent, dict) else {}
    reason_pol = class_cfg.get("reason_policy") or {}
    allowed_dims = list(reason_pol.get("allowed_dims") or [])
    blocked_dims = list(reason_pol.get("blocked_dims") or [])
    blocked_lower = {str(b).lower() for b in blocked_dims if b}
    class_name = str(intent.get("_intent_class") or "") if isinstance(intent, dict) else ""

    # Round 3 Phase 11 — filter film_moods_vi qua blocked_dims để không leak
    # tone mâu thuẫn class (About Time + LIGHT_ROMANCE không được append "tối tăm").
    if blocked_lower and film_moods_vi:
        def _mood_clash(mood_vi: str) -> bool:
            ml = mood_vi.lower()
            for b in blocked_lower:
                if not b:
                    continue
                if b in ml or ml in b:
                    return True
            return False
        film_moods_vi = [m for m in film_moods_vi if not _mood_clash(m)]

    # Round 8 Phase 25 — Natural phrasing layer.
    # Priority: per-movie `natural` field > translated signature > raw signature
    # > allowed_dims pool. Goal: user-facing reasons KHÔNG còn retrieval-tag
    # stuffing như "fear architecture" / "memory instability".
    import hashlib as _h
    seed = int(_h.md5(title.encode("utf-8", errors="ignore")).hexdigest()[:6], 16)
    vibe_dims: List[str] = []
    natural_phrase: str = ""  # if set, use directly as full reason body
    sig_pool: List[str] = []
    try:
        from backend.llmrec_reasons import _get_signature, _translate_signature_tokens
        sig_data = _get_signature(title)
        if sig_data:
            # Round 8 Phase 27 — Tier 1: per-movie `natural` field
            nat = str(sig_data.get("natural") or "").strip()
            if nat:
                natural_phrase = nat
            else:
                sig_tokens = list(sig_data.get("signature") or [])
                # Filter qua blocked_dims (safety)
                sig_pool_raw = [
                    s for s in sig_tokens
                    if not (
                        blocked_lower and any(
                            b in s.lower() or s.lower() in b
                            for b in blocked_lower if b
                        )
                    )
                ]
                # Tier 2 — translate signature tokens qua _TAG_TO_NATURAL
                sig_pool = _translate_signature_tokens(sig_pool_raw) if sig_pool_raw else []
    except Exception:
        sig_pool = []

    if natural_phrase:
        # Tier 1 — per-movie natural phrasing (premium). KHÔNG cần vibe_dims.
        vibe_dims = []
    elif sig_pool:
        # Tier 2/3 — translated signature pool
        if len(sig_pool) == 1:
            vibe_dims = [sig_pool[0]]
        else:
            i1 = seed % len(sig_pool)
            i2 = (seed // 7 + 3) % len(sig_pool)
            if i2 == i1:
                i2 = (i1 + 1) % len(sig_pool)
            vibe_dims = [sig_pool[i1], sig_pool[i2]]
    else:
        # Round 28-G — Grounded template fallback (BEFORE Tier 4 allowed_dims).
        # Sinh reason VN từ evidence verified — KHÔNG hallucinate. Zero LLM.
        if (os.getenv("V2_GROUNDED_TEMPLATE") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        ):
            try:
                from backend.llmrec_reasons import build_grounded_template_reason
                cand_for_template = dict(rec)
                if movies_df is not None:
                    try:
                        idx2 = movies_df.index[movies_df["title"].astype(str) == title]
                        if len(idx2) > 0:
                            row2 = movies_df.iloc[idx2[0]]
                            if "aug_themes" in movies_df.columns:
                                cand_for_template["aug_themes"] = str(
                                    row2.get("aug_themes") or ""
                                )
                            if aug_mood_raw:
                                cand_for_template["aug_mood"] = aug_mood_raw
                            if "genres" in movies_df.columns:
                                cand_for_template["genres"] = str(
                                    row2.get("genres") or ""
                                )
                            if "synopsis" in movies_df.columns:
                                cand_for_template["synopsis"] = str(
                                    row2.get("synopsis") or ""
                                )
                    except Exception:
                        pass
                grounded = build_grounded_template_reason(
                    cand_for_template, intent=intent, profile=profile,
                )
                if grounded and len(grounded.split()) >= 6:
                    return grounded
            except Exception:
                pass
    if not natural_phrase and not vibe_dims and allowed_dims:
        # Tier 4 — class allowed_dims pool fallback (last resort)
        vi_dims = [d for d in allowed_dims if any(ord(c) > 127 for c in str(d))]
        pool = vi_dims if vi_dims else allowed_dims
        i1 = seed % len(pool)
        i2 = (seed // 7 + 3) % len(pool)
        if i2 == i1:
            i2 = (i1 + 1) % len(pool)
        d1, d2 = str(pool[i1]), str(pool[i2])
        # Round 12 — contradiction-aware sampling: nếu 2 dim tạo intra
        # contradiction (vd "tàn bạo" + "tưởng tượng"), thay d2 bằng item kế.
        try:
            from backend.llmrec_reasons import _INTRA_CONTRADICTION_PAIRS
            d1_l, d2_l = d1.lower(), d2.lower()
            is_contra = any(
                (p in d1_l and q in d2_l) or (p in d2_l and q in d1_l)
                for p, q in _INTRA_CONTRADICTION_PAIRS
            )
            if is_contra and len(pool) >= 3:
                for k in range(1, len(pool)):
                    cand = str(pool[(i2 + k) % len(pool)])
                    cl = cand.lower()
                    if not any(
                        (p in d1_l and q in cl) or (p in cl and q in d1_l)
                        for p, q in _INTRA_CONTRADICTION_PAIRS
                    ):
                        d2 = cand
                        break
        except Exception:
            pass
        vibe_dims = [d1, d2]

    # Class → friendly target audience description
    _CLASS_FRIENDLY = {
        "FUN_ANIMATION": "hoạt hình feel-good",
        "LIGHT_ROMANCE": "romance nhẹ nhàng",
        "COZY_FEELGOOD": "phim cozy comfort",
        "NOIR_THRILLER": "thriller noir tăm tối",
        "CEREBRAL_SCI_FI": "sci-fi mind-bending",
        "HUMAN_DRAMA": "character drama nhân văn",
        "DARK_CEREBRAL": "phim cerebral dark",
        "KOREAN_THRILLER": "thriller Hàn căng thẳng",
        "SIMILAR_TO_REF": "phim tương tự gu hiện tại",
        "COLD_START": "đa dạng gu",
    }
    audience = _CLASS_FRIENDLY.get(class_name, "")

    # Round 13/14 — Tier 0 OVERLAP-DRIVEN. Nếu anchor.query_overlap có items
    # CÓ TRANSLATION trong _TAG_TO_NATURAL (Round 14 thêm category names),
    # build reason quanh evidence. Round 14 SKIP nếu mọi item chỉ là bare
    # category name không có translation (tránh "phù hợp nhờ romance" generic).
    anchor = rec.get("_anchor") or {}
    qo_items = [str(x) for x in (anchor.get("query_overlap") or []) if x]
    overlap_phrase = ""
    if qo_items and not natural_phrase:
        try:
            from backend.llmrec_reasons import _TAG_TO_NATURAL
            overlap_nat: List[str] = []
            seen_ov = set()
            for item in qo_items[:3]:
                key = str(item).lower().strip()
                nat = _TAG_TO_NATURAL.get(key, "")
                # Round 14 — KHÔNG fallback raw key. Chỉ accept item có translation
                # trong _TAG_TO_NATURAL (Round 14 đã thêm category-level entries
                # romance/light/warm/korean/...). Item không translate được → skip.
                if not nat:
                    continue
                phrase = nat
                if phrase and phrase not in seen_ov:
                    # skip nếu phrase clash blocked_dims
                    if blocked_lower and any(b in phrase.lower() for b in blocked_lower if b):
                        continue
                    overlap_nat.append(phrase)
                    seen_ov.add(phrase)
                if len(overlap_nat) >= 2:
                    break
            if overlap_nat:
                overlap_phrase = " và ".join(overlap_nat)
        except Exception:
            pass

    # Round 8 Phase 25+26 — Output assembly + closing diversity.
    parts: List[str] = []
    if natural_phrase:
        # Tier 1 — graceful single sentence (premium per-movie).
        # KHÔNG cần vibe rotation, KHÔNG append tone (natural đã convey vibe).
        parts.append(f"{title} {natural_phrase}")
    elif overlap_phrase:
        # Round 13 Tier 0 — overlap-driven template (4 rotations chống lặp).
        fmt_idx = seed % 4
        mood_close = ""
        if vibe_dims:
            mood_close = vibe_dims[0]
        elif allowed_dims:
            vi_d = next(
                (d for d in allowed_dims if any(ord(c) > 127 for c in str(d))),
                "",
            )
            mood_close = str(vi_d)
        if fmt_idx == 0:
            body = f"{title} phù hợp nhờ {overlap_phrase}"
        elif fmt_idx == 1:
            body = f"{title} chạm đúng gu với {overlap_phrase}"
        elif fmt_idx == 2:
            body = f"Đúng tinh thần {overlap_phrase}, {title} là lựa chọn ổn"
        else:
            body = f"{title} ghi điểm bởi {overlap_phrase}"
        if mood_close:
            body += f", mang cảm giác {mood_close}"
        parts.append(body)
    elif vibe_dims:
        # Format rotation 4-variant đầu câu chống lặp.
        fmt_idx = seed % 4
        vibe_phrase = " và ".join(vibe_dims)
        if fmt_idx == 0:
            parts.append(f"{title} mang vibe {vibe_phrase}")
        elif fmt_idx == 1:
            parts.append(f"{title} có không khí {vibe_phrase}")
        elif fmt_idx == 2:
            parts.append(f"Vibe {vibe_phrase} của {title}")
        else:
            parts.append(f"{title} để lại cảm giác {vibe_phrase}")
    else:
        parts.append(f"{title} phù hợp với gu hiện tại")

    # Round 8 Phase 26 — Drop universal "tone X" suffix.
    # ONLY append film_moods_vi if reason BODY doesn't already convey tone.
    # Plus: rotate 4 closing variants per title seed.
    # Round 13 — skip nếu Tier 0 overlap-driven (đã có mood_close trong body).
    if film_moods_vi and not natural_phrase and not overlap_phrase:
        body_lower = " ".join(parts).lower()
        # Check if mood already covered in body (vd reason có "noir" → skip "tone noir")
        mood_already_in_body = any(
            m.lower() in body_lower for m in film_moods_vi
        )
        if not mood_already_in_body:
            # Closing rotation — 5 variants by seed % 5
            close_idx = (seed // 11) % 5
            mood_joined = ", ".join(film_moods_vi)
            if close_idx == 0:
                parts.append(f"tone {mood_joined}")
            elif close_idx == 1:
                parts.append(f"với cảm giác {mood_joined}")
            elif close_idx == 2:
                parts.append(f"đậm chất {mood_joined}")
            elif close_idx == 3:
                parts.append(f"giữ không khí {mood_joined}")
            # close_idx == 4 → no closing (drop tone, variety)

    if audience and not vibe_dims and not natural_phrase and not overlap_phrase:
        parts.append(f"hợp cho ai mê {audience}")

    sentence = ", ".join(parts).strip(", ")
    if not sentence.endswith("."):
        sentence += "."
    return sentence
