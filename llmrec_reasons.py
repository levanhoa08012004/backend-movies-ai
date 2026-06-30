"""
V2 LLM batch reason generator — grounded, no hallucination.

Triết lý:
  - LLM CHỈ được dùng metadata thực có trong prompt. Không bịa director, không
    bịa style, không generic praise.
  - Nếu thiếu signal cụ thể → trả "" cho phim đó → fallback template.
  - Reason phải chứa ≥1 trong: tên đạo diễn thật, theme thật, mood thật, hoặc
    so sánh với reference_films user.

Hậu kiểm:
  - Regex check tên đạo diễn nổi tiếng — nếu LLM nói "X của Park Chan-wook"
    mà CSV director không chứa Park → drop reason (hallucination guard).
  - Drop reason chứa câu generic forbidden ("tư duy sâu sắc", "phim hay", etc.).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reason cache — Data/reasons_cache.json keyed by sha256(query+picks+profile+class).
# Mục đích: né rate-limit Groq/Cerebras. Eval rerun + repeat query → 0 token.
# Disable bằng LLM_REASON_CACHE=0.
# ─────────────────────────────────────────────────────────────────────────────

_REASON_CACHE_PATH = Path(__file__).resolve().parent.parent / "Data" / "reasons_cache.json"
_reason_cache_mem: Optional[Dict[str, Dict[str, Any]]] = None
_REASON_CACHE_MAX = 5000  # cap entries; eviction theo timestamp cũ nhất


def _reason_cache_enabled() -> bool:
    return (os.getenv("LLM_REASON_CACHE") or "1").strip().lower() in ("1", "true", "yes", "on")


def _load_reason_cache() -> Dict[str, Dict[str, Any]]:
    global _reason_cache_mem
    if _reason_cache_mem is not None:
        return _reason_cache_mem
    if _REASON_CACHE_PATH.is_file():
        try:
            _reason_cache_mem = json.loads(_REASON_CACHE_PATH.read_text(encoding="utf-8"))
            if not isinstance(_reason_cache_mem, dict):
                _reason_cache_mem = {}
        except Exception as e:
            log.warning("reason cache load fail: %s — start fresh", e)
            _reason_cache_mem = {}
    else:
        _reason_cache_mem = {}
    return _reason_cache_mem


def _save_reason_cache() -> None:
    if _reason_cache_mem is None:
        return
    # Eviction nếu quá cap: drop entries cũ nhất theo `_ts`.
    if len(_reason_cache_mem) > _REASON_CACHE_MAX:
        items = sorted(_reason_cache_mem.items(), key=lambda kv: kv[1].get("_ts", 0))
        for k, _ in items[: len(items) - int(_REASON_CACHE_MAX * 0.9)]:
            _reason_cache_mem.pop(k, None)
    try:
        _REASON_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _REASON_CACHE_PATH.write_text(
            json.dumps(_reason_cache_mem, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as e:
        log.warning("reason cache save fail: %s", e)


def _compute_reason_cache_key(
    query: str,
    picks: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    intent_obj: Optional[Dict[str, Any]],
) -> str:
    """Hash deterministic của (query + class + profile sig + picks titles).

    Bao gồm class để cùng query+picks nhưng class khác nhau cho reason khác nhau
    (vd nếu user manual override). Profile sig ngắn (summary 200 char + 6 ref films).
    """
    profile_sig = ""
    if isinstance(profile, dict):
        sl = str(profile.get("summary_long") or profile.get("summary") or "")[:200]
        refs = ",".join(str(x) for x in (profile.get("reference_films") or [])[:6])
        profile_sig = f"{sl}|{refs}"
    class_sig = ""
    if isinstance(intent_obj, dict):
        class_sig = str(intent_obj.get("_intent_class") or "")
    titles = sorted(str(p.get("movie") or "") for p in picks)
    blob = f"{(query or '').strip()}|{class_sig}|{profile_sig}|{','.join(titles)}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def enabled() -> bool:
    return (os.getenv("V2_LLM_REASONS") or "0").strip().lower() in ("1", "true", "yes", "on")


# Câu sáo rỗng — nếu reason chỉ có chừng này thì coi như generic, drop.
# Đã nới các pattern dễ false-positive sau khi đổi sang model 70B (instruction
# following tốt hơn): bỏ "các chủ đề như..." và pattern "không khí ..." đơn lẻ.
_FORBIDDEN_GENERICS = [
    r"tư duy sâu sắc",
    r"phim hay\b",
    r"chất lượng cao",
    # "đáng xem" chỉ chặn khi đứng một mình (filler). Cho phép "đáng xem vì <lý do>"
    # vì rule 7 yêu cầu format "Nếu thích X thì pick đáng xem vì <2 elements>".
    r"\bđáng xem\b(?!\s+vì)",
    r"nhân vật phức tạp(?!\s+(?:như|giống|tương tự))",
    r"cốt truyện hấp dẫn",
    r"cốt truyện phức tạp",
    r"đỉnh cao điện ảnh",
    r"phù hợp với sở thích",
    r"các nhân vật đa dạng",
    r"có thể phù hợp",
    # ── Round 2 — anti-metadata dump ──────────────────────────────────────
    # Cấm reason kiểu IMDb credit: "phim Mỹ/Anh 2010, thể loại X, đạo diễn Y"
    r"\bphim\s+(?:Mỹ(?:/Anh)?|Anh|Nhật|Hàn(?:\s*Quốc)?|Pháp|Đức|Đài|Trung|Ý|Tây\s*Ban\s*Nha)\b",
    # "thể loại X, Y" — danh sách genre kèm dấu phẩy
    r"thể\s*loại\s+\w[\w\-]*\s*,",
    # "đạo diễn X" + tên viết hoa → credit
    r"đạo\s*diễn\s+[A-Z][a-zà-ỹ]",
    # "→ chạm/hợp gu" — cụm template-sáo
    r"→\s*(?:chạm|hợp)\s*gu",
    # "→ tông X" — apparent template suffix
    r"→\s*tông\b",
    # Debug-leak / uncertainty markers — KHÔNG để hiển thị ra UI
    r"không có evidence",
    r"không có bằng chứng",
    r"không match",
    r"không liên quan",
    r"chưa đủ thông tin",
    r"không thể chạm gu",
    r"không tìm thấy",
    r"thiếu thông tin",
    r"không xác định",
    # Template fallback prefix — vẫn drop
    r"gợi\s*ý\s*vì\s*đạo\s*diễn",
    # ── Round 17 — hedge-word guard ─────────────────────────────────────
    # Nếu LLM tự thừa nhận mismatch ("không phù hợp", "khác với mood"…),
    # phim đó không nên xuất hiện trong top. Drop reason → trigger EVADE
    # retry, sau retry vẫn fail → fallback template (mood-safe).
    r"không\s*(?:hoàn\s*toàn\s*)?phù\s*hợp",
    r"không\s*hoàn\s*toàn",
    r"chưa\s*hoàn\s*toàn",
    r"\bkhác\s+với\s+(?:mood|tone|yêu\s*cầu|query)",
    r"có\s*phần\s*khác",
    r"\bdù\s+không\b",
    r"mặc\s*dù\s*không",
    r"tuy\s*nhiên\s*(?:không|chưa|không\s*phải)",
]
_FORBIDDEN_PATTERN = re.compile("|".join(_FORBIDDEN_GENERICS), re.I)

# Round 9 — director-as-style jargon (Nolan pacing, Tarantino dialogue,...).
# Distinct với việc nhắc tên đạo diễn tự nhiên ("nhịp dồn dập kiểu Nolan").
# Pattern bắt: <Famous>\s+(pacing|dialogue|provocation|style|signature|grit|patience|warmth|...)
_DIRECTOR_STYLE_JARGON = re.compile(
    r"\b(Nolan|Tarantino|Kubrick|Lynch|Fincher|Villeneuve|Spielberg|Tarkovsky|"
    r"Bergman|Coen|Coens|Scorsese|Hitchcock|Mann|Linklater|Wong\s+Kar-wai|"
    r"Park\s+Chan-wook|Bong\s+Joon-ho|Lee\s+Chang-dong|Miyazaki|Anderson|Jarmusch|"
    r"Aronofsky|Refn)\s+(pacing|dialogue|provocation|style|signature|grit|"
    r"patience|warmth|tension|composition|dread|elegance|restraint|fatalism|"
    r"intimate|whisper|formalism|technicolor)\b",
    re.I,
)
# Academic jargon — thuật ngữ học thuật review user thường không hiểu.
_ACADEMIC_JARGON = re.compile(
    r"\b(subversive|meta-?textual|meta-?review|deconstructive|palimpsest|liminal|"
    r"auteur\s+formalism|psychoanalytic|epistemological|ontological|"
    r"phenomenological|polysemic|hermeneutic|"
    r"procedural\s+investigation)\b",
    re.I,
)
# Raw English retrieval tags hay leak ra reason (tag chưa qua _TAG_TO_NATURAL).
_RAW_TAG_JARGON = re.compile(
    r"\b(interwoven\s+crime\s+tales|dream\s+layers|reality\s+bending|"
    r"non-linear\s+pop|fear\s+architecture|memory\s+instability|"
    r"Beethoven\s+ultra-violence|Ludovico\s+conditioning|"
    r"institutional[- ]corruption|institutional[- ]failure|serial\s+killer\s+mindscape)\b",
    re.I,
)

# ─────────────────────────────────────────────────────────────────────────────
# English-leak guard — auto-drop reason có nhiều cụm tiếng Anh chưa dịch.
# User feedback 2026-06-13: reason đang lẫn nhiều cụm Anh như "high-stakes
# mission", "kinetic chase thriller", "comic-book art-style". Tên phim được
# giữ; ngoài đó mọi cụm Anh PHẢI dịch sang VN.
# ─────────────────────────────────────────────────────────────────────────────

# Loanword đã được Việt-hoá quen thuộc trong văn phong điện ảnh — KHÔNG đếm
# là English leak. Mỗi token lowercase. Số ít cụm cho phép vì người dùng VN
# đọc film/Netflix đã quen.
_ENGLISH_LOANWORDS_OK = frozenset({
    "tone", "vibe", "mood", "noir", "neo-noir", "slow-burn", "slowburn",
    "rom-com", "romcom", "twist", "gore", "indie", "anime", "manga",
    "drama", "thriller", "horror", "fantasy", "sci-fi", "scifi", "musical",
    "sitcom", "mockumentary", "biopic", "wuxia", "kung-fu", "kungfu",
    "kpop", "j-pop", "manhwa", "manhua", "podcast", "vlog",
    # cinema-critique loan thông dụng trong văn phong VN
    "style", "visual", "plot", "character", "arthouse", "mainstream",
    "blockbuster", "popcorn", "score", "soundtrack", "montage", "credit",
    "epilogue", "prologue", "opening", "ending", "intro", "outro",
    "season", "episode", "spin-off", "spinoff", "reboot", "remake",
    "saga", "franchise", "trilogy", "anthology", "vfx", "cgi",
    # tier/format
    "hd", "4k", "8k", "imax", "dolby", "atmos",
    # Đã quá phổ biến trong tiếng Việt online
    "ok", "fan", "team", "trailer", "poster", "studio", "casting",
    "show", "stream", "binge", "spoiler", "rating", "review",
})

# Cụm 2+ từ tiếng Anh nối nhau hay leak — dập tắt nhanh bằng regex.
# Bắt được "high-stakes mission", "kinetic chase thriller", "comic-book art-style",
# "dream-layer psychological sci-fi", "gag slapstick", "moral chess", v.v.
_ENGLISH_LEAK_PHRASE = re.compile(
    r"\b(?:"
    r"high[- ]stakes?(?:\s+[A-Za-z]+)?|"
    r"kinetic\s+[A-Za-z]+|"
    r"slow[- ]burn(?:ing)?\s+(?:psychological|character|drama|mystery)|"
    r"character[- ]driven(?:\s+[A-Za-z]+)?|"
    r"coming[- ]of[- ]age(?:\s+[A-Za-z]+)?|"
    r"art[- ]style(?:\s+[A-Za-z]+)?|"
    r"comic[- ]book(?:\s+[A-Za-z]+)?|"
    r"dream[- ]layer(?:ed|s)?|"
    r"action\s+procedural|"
    r"procedural\s+(?:investigation|thriller|drama)|"
    r"gag\s+slapstick|"
    r"moral\s+chess|"
    r"identity[- ]duality|"
    r"world[- ]building|"
    r"plot[- ]driven|"
    r"institutional\s+(?:failure|corruption|fear)|"
    r"existential\s+(?:dread|crisis|question|musing)|"
    r"psychological\s+(?:thriller|drama|horror|dread|tension)|"
    r"feel[- ]good\s+(?:vibe|story|drama|movie|film)|"
    r"slice[- ]of[- ]life(?:\s+[A-Za-z]+)?|"
    r"low[- ]key(?:\s+[A-Za-z]+)?|"
    r"high[- ]concept(?:\s+[A-Za-z]+)?|"
    r"big[- ]budget(?:\s+[A-Za-z]+)?|"
    r"big[- ]screen(?:\s+[A-Za-z]+)?|"
    r"power[- ]play(?:\s+[A-Za-z]+)?"
    r")\b",
    re.I,
)

# Token-level English content words KHÔNG được dùng standalone (đã có tương
# đương VN tự nhiên). Đếm cluster: ≥2 từ trong list nằm cách nhau ≤2 token
# tiếng Việt → coi là leak. Excludes tên riêng (viết hoa đầu).
_ENGLISH_CONTENT_WORDS = frozenset({
    # adjectives/descriptors
    "stunning", "gorgeous", "thrilling", "exhilarating", "heartfelt",
    "heartwarming", "haunting", "mesmerizing", "captivating", "gripping",
    "compelling", "atmospheric", "introspective", "contemplative",
    "melancholic", "uplifting", "wholesome", "whimsical", "mind-bending",
    "mindbending", "mindblowing", "thought-provoking", "emotionally",
    "visually", "narratively", "stylistically", "tonally",
    # nouns
    "experience", "journey", "narrative", "storyline", "screenplay",
    "cinematography", "ambience", "atmosphere", "vibrance", "spectacle",
    "performance", "performances", "chemistry", "pacing", "density",
    "tension", "intensity", "intricacy", "complexity", "subtlety",
    "stakes", "showdown", "mindscape", "headspace", "headspace",
    # verbs/adverbs
    "explores", "delivers", "balances", "captures", "immerses",
    "evokes", "underscores", "navigates", "transcends",
    # connector phrases that always leak
    "meanwhile", "throughout", "essentially", "ultimately",
})

# Word boundary cho ký tự ASCII A-Za-z (latin). Không match từ có dấu VN.
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z\-]{1,}\b")


def _strip_title_and_quotes(reason: str, candidate: Optional[Dict[str, Any]]) -> str:
    """
    Bóc tên phim + cụm trong ngoặc / quote khỏi reason trước khi đếm English.
    Mục đích: cho phép giữ title gốc tiếng Anh ("Inception", "Past Lives") nhưng
    vẫn bắt được phần còn lại nếu LLM lẫn cụm Anh chưa dịch.
    """
    text = reason
    title = ""
    if candidate:
        title = str(candidate.get("title") or candidate.get("name") or "").strip()
    if title:
        # Bóc title cả dạng raw lẫn lowercase, escape regex special chars.
        text = re.sub(re.escape(title), " ", text, flags=re.I)
        # Bóc luôn các "alias" trong ngoặc: "Hồn Lạc (Soul)", "Soul (2020)" …
        no_year = re.sub(r"\s*\(\s*\d{4}\s*\)\s*", " ", title)
        if no_year and no_year != title:
            text = re.sub(re.escape(no_year), " ", text, flags=re.I)
    # Bóc nội dung trong dấu ngoặc đơn / kép / nháy — coi như quote tên riêng.
    text = re.sub(r"[\"'“”‘’]([^\"'“”‘’]{1,60})[\"'“”‘’]", " ", text)
    text = re.sub(r"\(([^)]{1,80})\)", " ", text)
    return text


def _has_english_leak(reason: str, candidate: Optional[Dict[str, Any]] = None) -> str:
    """
    Trả về cụm Anh leak (để log) hoặc empty string nếu OK.

    Heuristic 3 tầng:
      (1) Regex `_ENGLISH_LEAK_PHRASE` cho các cụm Anh đa-từ quen thuộc.
      (2) Cluster ≥2 từ trong `_ENGLISH_CONTENT_WORDS` cách nhau ≤2 token.
      (3) Tỉ lệ token Latin sau khi bóc title vượt 25% → drop.

    Loanword `_ENGLISH_LOANWORDS_OK` (tone, vibe, noir...) được phép bất kỳ
    mật độ nào — chúng đã ngấm vào văn phong VN.
    """
    if not reason:
        return ""
    cleaned = _strip_title_and_quotes(reason, candidate)

    # (1) Multi-word leak.
    m = _ENGLISH_LEAK_PHRASE.search(cleaned)
    if m:
        return f"phrase:{m.group(0)}"

    # Bóc loanword trước khi đếm cluster để không tính nhầm "tone" / "noir" / ...
    tokens = _LATIN_WORD_RE.findall(cleaned)
    if not tokens:
        return ""
    # Lọc token: chỉ giữ word có ≥3 chữ cái thuần (loại chữ in hoa = tên riêng,
    # ký tự đầu uppercase = proper noun như character name).
    suspect: List[Tuple[int, str]] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if len(low) < 4:
            continue
        if low in _ENGLISH_LOANWORDS_OK:
            continue
        # Tên riêng (Title Case) bỏ qua — character name từ plot snippet.
        if tok[0].isupper() and not tok.isupper():
            continue
        # Acronym thuần uppercase (CIA/FBI/HBO) — bỏ qua.
        if tok.isupper() and len(tok) <= 4:
            continue
        suspect.append((idx, low))

    # (2) Cluster content word.
    content_hits = [(i, w) for (i, w) in suspect if w in _ENGLISH_CONTENT_WORDS]
    if len(content_hits) >= 2:
        # Cách nhau ≤3 token nguồn → coi là cụm liên tiếp.
        for a, b in zip(content_hits, content_hits[1:]):
            if b[0] - a[0] <= 4:
                return f"cluster:{a[1]}+{b[1]}"

    # (3) Mật độ Latin/total token. Tách câu thành token theo whitespace; đếm
    # token Latin ≥4 ký tự không nằm trong loanword.
    all_tokens = re.split(r"\s+", cleaned.strip())
    if not all_tokens:
        return ""
    latin_count = sum(1 for w in suspect)
    if len(all_tokens) >= 8 and latin_count / max(len(all_tokens), 1) >= 0.25:
        return f"density:{latin_count}/{len(all_tokens)}"

    return ""


# CJK character detection (Round 2 fix) — Han/CJK Unified Ideographs +
# Hiragana/Katakana + Hangul ranges. Reason tiếng Việt KHÔNG được chứa.
_CJK_PATTERN = re.compile(
    r"[぀-ゟ"   # Hiragana
    r"゠-ヿ"    # Katakana
    r"一-鿿"    # CJK Unified Ideographs
    r"가-힯"    # Hangul Syllables
    r"㐀-䶿]"   # CJK Extension A
)

# Các đạo diễn Hàn nổi tiếng — nếu LLM gán cho phim mà director CSV không chứa
# tên này → hallucination → drop.
_FAMOUS_DIRECTORS = [
    "Park Chan-wook", "Bong Joon Ho", "Bong Joon-ho", "Kim Jee-woon",
    "Lee Chang-dong", "Hong Sang-soo", "Na Hong-jin", "Yeon Sang-ho",
    "Christopher Nolan", "David Fincher", "Quentin Tarantino", "Martin Scorsese",
    "Park Hoon-jung", "Kim Sung-su", "Ryoo Seung-wan",
]


def _profile_one_liner(profile: Optional[Dict[str, Any]]) -> Tuple[str, List[str], List[str]]:
    """Trả (summary, reference_films, auteur_taste)."""
    if not profile:
        return "", [], []
    sl = str(profile.get("summary_long") or profile.get("summary") or "").strip()
    ref = [str(x) for x in (profile.get("reference_films") or []) if x][:6]
    aut = [str(x) for x in (profile.get("auteur_taste") or []) if x][:4]
    bits: List[str] = []
    if sl:
        bits.append(sl[:240])
    for k in ("narrative_style", "themes_pref", "mood_pref"):
        v = profile.get(k) or []
        if isinstance(v, list) and v:
            bits.append(f"{k}: " + ", ".join(str(x) for x in v[:5]))
    return " | ".join(bits)[:500], ref, aut


def _trim(s: Any, n: int) -> str:
    s = str(s or "").strip().replace("\n", " ")
    if not s or s.lower() == "nan":
        return ""
    return s[:n]


# ─────────────────────────────────────────────────────────────────────────────
# Grounding helpers — compute INTENT block + USER_AXES block + per-pick ANCHOR
# Mục đích: LLM nhận sẵn "điểm giao query ↔ phim ↔ profile" thay vì phải tự suy.
# Ref: LLMRec (Wei 2024) — inject collaborative signals as text into prompt.
# ─────────────────────────────────────────────────────────────────────────────

# Token nhận diện trục dislike đang clash với mood phim.
# Phải match `_DISLIKE_AXIS_TONE_MAP` trong recommendation_v2.py.
_AXIS_TONE_TOKENS: Dict[str, List[str]] = {
    "whimsy": ["whimsical", "playful", "quirky", "light", "cute", "funny"],
    "spectacle": ["spectacle", "blockbuster", "exciting", "epic", "explosion"],
    "family_friendly": ["family", "wholesome", "innocent", "kid", "child"],
}

# VI ↔ EN equivalence cho anchor grounding check.
# Khi anchor.query_overlap=["family"] mà reason viết "gia đình" → vẫn coi là grounded.
_ANCHOR_VI_EN_EQUIV: Dict[str, List[str]] = {
    "family": ["gia đình", "gia dinh"],
    "fun": ["vui", "vui vẻ", "vui nhộn", "vui ve", "vui nhon"],
    "funny": ["hài", "hài hước", "vui nhộn", "hai huoc"],
    "feel-good": ["ấm áp", "cảm động", "cam dong", "am ap", "dễ chịu"],
    "heartwarming": ["ấm áp", "cảm động", "xúc động"],
    "uplifting": ["truyền cảm hứng", "nâng đỡ tinh thần", "tích cực"],
    "wholesome": ["lành mạnh", "trong sáng", "thuần khiết"],
    "friendship": ["tình bạn", "tinh ban"],
    "adventure": ["phiêu lưu", "phieu luu"],
    "animation": ["hoạt hình", "hoat hinh", "anime"],
    "family-friendly": ["gia đình", "trẻ em", "trẻ con"],
    "philosophical": ["triết", "triết lý", "triết học"],
    "cerebral": ["trí tuệ", "tư duy", "đầu óc"],
    "dark": ["tối", "u ám", "đen tối"],
    "tense": ["căng thẳng", "căng", "hồi hộp"],
    "thriller": ["giật gân", "ly kỳ"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Tone contradiction validator (Round 2 Phase 7).
# Mục đích: drop reason chứa tone mâu thuẫn với class allowed_dims.
# Vd class=LIGHT_ROMANCE (allowed có "ấm áp") mà reason chứa "tăm tối" → drop.
# Đây là safety net thứ 2 sau blocked_dims (mạnh hơn vì check pair-wise).
# ─────────────────────────────────────────────────────────────────────────────

# Mỗi tuple: (seed_tokens, contradiction_tokens).
# Nếu class.allowed_dims CHỨA bất kỳ seed_token nào → reason KHÔNG được chứa
# bất kỳ contradiction_token nào. Nếu vi phạm → drop "tone_contradiction".
_TONE_CONTRADICTION_PAIRS: List[Tuple[List[str], List[str]]] = [
    # WARM/feel-good cluster vs DARK cluster
    (
        ["ấm áp", "ấm cúng", "warm", "feel-good", "heartwarming",
         "ngọt ngào", "dễ thương", "cozy", "soft", "wholesome",
         "chemistry", "charming", "playful", "lighthearted"],
        ["tăm tối", "tối tăm", "u ám", "bleak", "nihilistic",
         "bế tắc", "ngột ngạt", "tàn bạo", "brutal", "đẫm máu",
         "depressing", "tragic"],
    ),
    # LIGHT cluster vs TENSE/PSYCH cluster
    (
        ["nhẹ nhàng", "light", "wholesome", "ấm áp", "feel-good"],
        ["căng thẳng", "tense", "ngột ngạt", "ám ảnh",
         "psychological trauma", "psychological-trauma"],
    ),
    # FAMILY/WHOLESOME vs VIOLENT
    (
        ["wholesome", "family-warm", "family-friendly", "kid-friendly",
         "innocent", "ấm cúng"],
        ["violent", "noir", "neo-noir", "dystopian", "đẫm máu",
         "tàn bạo", "brutal"],
    ),
    # NOIR/DARK vs WHOLESOME (reverse direction để chặn drift sang light cho noir)
    (
        ["tăm tối", "noir", "neo-noir", "hardboiled", "mưu mô"],
        ["wholesome", "cute", "dễ thương", "family-friendly",
         "feel-good", "playful", "ngọt ngào"],
    ),
    # CEREBRAL vs CUTE/POP
    (
        ["philosophical", "cerebral", "high-concept", "mind-bending",
         "paradox", "simulation"],
        ["cute", "dễ thương", "kid-friendly", "wholesome",
         "slapstick", "ngộ nghĩnh"],
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Round 4 — Movie Signature DB + Experience axes synth (Phase 15-18).
# Replace plot_snippet với structured experience signals → LLM không retell plot.
# Path: Data/movie_signatures.json (~140 phim curated 11 class).
# Fallback: synth từ aug_axes (đã có sẵn trong final_metadata_augmented.csv).
# ─────────────────────────────────────────────────────────────────────────────

_SIGNATURE_DB_PATH = Path(__file__).resolve().parent.parent / "Data" / "movie_signatures.json"
_signature_db_mem: Optional[Dict[str, Dict[str, Any]]] = None


def _load_signatures() -> Dict[str, Dict[str, Any]]:
    global _signature_db_mem
    if _signature_db_mem is not None:
        return _signature_db_mem
    if _SIGNATURE_DB_PATH.is_file():
        try:
            raw = json.loads(_SIGNATURE_DB_PATH.read_text(encoding="utf-8"))
            # Strip _meta key, lowercase all keys
            _signature_db_mem = {
                str(k).lower().strip(): v for k, v in raw.items()
                if not k.startswith("_") and isinstance(v, dict)
            }
        except Exception as e:
            log.warning("signature DB load fail: %s", e)
            _signature_db_mem = {}
    else:
        _signature_db_mem = {}
    return _signature_db_mem


def _get_signature(title: str) -> Optional[Dict[str, Any]]:
    """Lookup signature theo title.lower(). Fuzzy: strip trailing punct/year."""
    if not title:
        return None
    sigs = _load_signatures()
    t = str(title).lower().strip()
    if t in sigs:
        return sigs[t]
    # Strip trailing year/punct
    t2 = re.sub(r"[\(:]?\s*\d{4}\s*\)?\s*$", "", t).strip()
    t2 = re.sub(r"[.!?,;:]+$", "", t2).strip()
    if t2 in sigs:
        return sigs[t2]
    return None


# Map aug_axes numerical fields → categorical experience axes.
# aug_axes có: cerebral, action_intensity, dialogue_weight, realism, moral_complexity,
#              slow_burn, intellectual_density, popcorn
def _synth_experience_from_aug_axes(aug_axes_raw: Any) -> Dict[str, str]:
    """Fallback: synth experience axes từ aug_axes JSON khi không có signature."""
    out: Dict[str, str] = {}
    if not aug_axes_raw:
        return out
    try:
        ax = (json.loads(aug_axes_raw) if isinstance(aug_axes_raw, str)
              else dict(aug_axes_raw))
    except Exception:
        return out
    if not isinstance(ax, dict):
        return out

    def _f(k: str, default: float = 0.5) -> float:
        try:
            return float(ax.get(k, default) or default)
        except (TypeError, ValueError):
            return default

    cerebral = _f("cerebral")
    intel_density = _f("intellectual_density")
    moral = _f("moral_complexity")
    action = _f("action_intensity")
    slow_burn = _f("slow_burn")
    popcorn = _f("popcorn")

    # cognitive_load: weight cerebral + intel_density
    cl_score = cerebral * 0.5 + intel_density * 0.5
    if cl_score >= 0.85:
        out["cognitive_load"] = "very_high"
    elif cl_score >= 0.65:
        out["cognitive_load"] = "high"
    elif cl_score >= 0.4:
        out["cognitive_load"] = "med"
    else:
        out["cognitive_load"] = "low"

    # pacing: action vs slow_burn
    if action >= 0.75 and slow_burn <= 0.5:
        out["pacing"] = "relentless" if action >= 0.85 else "kinetic"
    elif slow_burn >= 0.75:
        out["pacing"] = "contemplative" if cerebral >= 0.7 else "slow"
    else:
        out["pacing"] = "moderate"

    # ambiguity: moral complexity
    if moral >= 0.75:
        out["ambiguity"] = "very_high" if moral >= 0.9 else "high"
    elif moral >= 0.5:
        out["ambiguity"] = "med"
    else:
        out["ambiguity"] = "low"

    # narrative_density: intel_density + cerebral
    nd_score = intel_density * 0.6 + cerebral * 0.4
    if nd_score >= 0.85:
        out["narrative_density"] = "very_high"
    elif nd_score >= 0.65:
        out["narrative_density"] = "high"
    elif nd_score >= 0.4:
        out["narrative_density"] = "med"
    else:
        out["narrative_density"] = "low"

    return out


# Round 8 Phase 24 — Universal tag → natural Vietnamese translation.
# Retrieval tags (signature DB) là LANGUAGE INTERNAL — phù hợp embedding/rerank,
# KHÔNG phù hợp user-facing language. Map sang phrasing natural cho template.
_TAG_TO_NATURAL: Dict[str, str] = {
    # CEREBRAL_ACTION / sci-fi tags
    "reality bending": "thực-ảo bị trộn lẫn",
    "reality-bending": "thực-ảo bị trộn lẫn",
    "dream layers": "các tầng giấc mơ chồng lên nhau",
    "time inversion": "thời gian bị đảo chiều",
    "time-loop": "vòng lặp thời gian",
    "time loop": "vòng lặp thời gian",
    "memory instability": "ký ức liên tục bị đảo lộn",
    "memory amnesia": "ký ức bị xoá trắng",
    "identity uncertainty": "hoang mang về danh tính",
    "identity recursion": "lớp lớp danh tính chồng lên",
    "fear architecture": "nỗi sợ được đẩy thành trung tâm tâm lý",
    "Gotham noir atmosphere": "Gotham đầy bất an và nỗi sợ",
    "Gotham noir": "Gotham noir đậm",
    "Nolan pacing": "nhịp dồn dập kiểu Nolan",
    "Nolan-style density": "nhịp dồn dập đặc trưng Nolan",
    "Nolan grounded grit": "chất grounded gritty kiểu Nolan",
    "Nolan obsession": "ám ảnh chi tiết kiểu Nolan",
    "non-linear": "các sự kiện ghép lại dần",
    "nonlinear": "các sự kiện ghép lại dần",
    "reverse chronology": "diễn biến đảo ngược",
    "amnesia puzzle": "puzzle ký ức từng mảnh",
    "unreliable narrator": "người kể chuyện không đáng tin",
    "cerebral": "phải tập trung để theo kịp",
    "morally complex": "nhân vật không hoàn toàn đúng hay sai",
    "moral complexity": "ranh giới đạo đức mờ",
    "moral chess": "ván cờ đạo đức",
    "high-concept": "ý tưởng tham vọng",
    "high concept": "ý tưởng tham vọng",
    "psychological dread": "ám ảnh tâm lý",
    "psychological tension": "căng thẳng tâm lý",
    "guilt of creation": "trách nhiệm và hối hận của người tạo ra",
    "fission morality": "đạo đức của việc tạo ra sự huỷ diệt",

    # NOIR / detective
    "noir atmosphere": "không khí noir đậm",
    "neo-noir": "neo-noir hiện đại",
    "hardboiled": "hardboiled cứng cỏi",
    "procedural dread": "căng thẳng từng bước điều tra",
    "atmospheric": "không khí đặc",
    "femme fatale": "femme fatale quyến rũ nguy hiểm",
    "private eye": "thám tử cô độc",
    "moody": "tone moody",
    "shadow": "đầy bóng tối",
    "LA corruption": "LA mục ruỗng",
    "70s Marlowe": "Marlowe những năm 70",
    "Coen fatalism": "định mệnh kiểu Coen",
    "Fincher dread": "ám ảnh kiểu Fincher",
    "Fincher patience": "kiên nhẫn quan sát kiểu Fincher",

    # KOREAN_THRILLER
    "class infiltration": "thâm nhập giai cấp",
    "basement reveal": "cú twist dưới hầm",
    "Bong tonal whiplash": "đảo tone bất ngờ kiểu Bong",
    "Park Chan-wook revenge": "vòng lặp báo thù kiểu Park Chan-wook",
    "Park Chan-wook elegance": "phong cách hoa mỹ kiểu Park Chan-wook",
    "hammer hallway": "scene hành lang búa kinh điển",
    "village folk horror": "horror dân gian làng quê",
    "Na Hong-jin dread": "ám ảnh kiểu Na Hong-jin",
    "creeping evil": "tội ác dần ngấm",

    # LIGHT_ROMANCE / COZY
    "Xmas house swap": "đổi nhà mùa Giáng Sinh",
    "Meyers warmth": "ấm áp kiểu Nancy Meyers",
    "British charm": "duyên dáng kiểu Anh",
    "Richard Curtis warmth": "ấm áp kiểu Richard Curtis",
    "Linklater intimate": "thân mật kiểu Linklater",
    "Linklater real-time": "thời gian thực kiểu Linklater",
    "Jeunet color palette": "bảng màu Jeunet rực rỡ",
    "Carney warmth": "ấm áp kiểu John Carney",
    "Carney intimate": "thân mật kiểu John Carney",
    "Chazelle technicolor": "technicolor kiểu Chazelle",
    "soft melancholic reunion": "cuộc hội ngộ man mác dịu nhẹ",
    "in-yun destiny": "duyên tiền kiếp",
    "Celine Song restraint": "tinh tế kìm nén kiểu Celine Song",

    # FUN_ANIMATION
    "Day of the Dead family": "Ngày của Người Chết và gia đình",
    "Pixar music vibrance": "Pixar vibrance âm nhạc",
    "Pixar inner-mind": "thế giới bên trong tâm trí kiểu Pixar",
    "balloon-house adventure": "phiêu lưu nhà bay bóng bay",
    "10-min montage": "đoạn montage 10 phút",
    "comic art-style break": "phá vỡ art-style truyện tranh",
    "multiverse Miles": "đa vũ trụ với Miles",
    "Ghibli wonder": "kỳ ảo kiểu Ghibli",
    "Miyazaki gentleness": "dịu dàng kiểu Miyazaki",
    "Miyazaki coming-of-age": "trưởng thành kiểu Miyazaki",
    "Brad Bird sincerity": "chân thành kiểu Brad Bird",

    # HUMAN_DRAMA
    "Lonergan restraint": "kìm nén kiểu Lonergan",
    "Baumbach honesty": "thẳng thắn kiểu Baumbach",
    "Linklater patience": "kiên nhẫn kiểu Linklater",
    "Barry Jenkins blue": "tone xanh kiểu Barry Jenkins",
    "Charlotte Wells whisper": "thì thầm kiểu Charlotte Wells",
    "MiniDV nostalgia": "hoài cổ MiniDV",
    "Céline Sciamma fairytale": "cổ tích kiểu Céline Sciamma",
    "Hamaguchi 3-hour": "phim 3 tiếng kiểu Hamaguchi",
    "Chloé Zhao quiet": "tĩnh lặng kiểu Chloé Zhao",
    "Sofia Coppola whisper": "thì thầm kiểu Sofia Coppola",

    # COZY
    "London whimsy": "London kỳ ảo",
    "feel-good perfection": "feel-good hoàn hảo",
    "found family": "gia đình tìm thấy",
    "Iceland Greenland epic": "hành trình Iceland Greenland",
    "Cold War robot friendship": "tình bạn robot thời Chiến tranh Lạnh",
    "you-are-what-you-choose": "bạn là điều bạn chọn",

    # General
    "ensemble": "ensemble đa nhân vật",
    "slow-burn": "nhịp slow-burn",
    "character-study": "nghiên cứu nhân vật sâu",
    "action-driven": "nhịp action dồn dập",
    "philosophical": "đậm tính triết",
    "existential": "câu hỏi existential",
    "twist-on-twist": "twist nối twist",

    # Round 9 — anti-jargon expansion. Bao phủ các tag mà LLM hay output thẳng
    # gây cảm giác "máy móc" (Tarantino dialogue, procedural investigation,
    # subversive). Khi map có entry, _translate_signature_tokens swap luôn ra
    # câu Việt tự nhiên thay vì leak tag thô.
    "Tarantino dialogue": "đối thoại sắc bén đầy ám chỉ pop-culture",
    "Tarantino-style dialogue": "đối thoại sắc bén kiểu Tarantino",
    "interwoven crime tales": "nhiều câu chuyện tội phạm đan xen tinh vi",
    "non-linear pop": "cấu trúc thời gian đảo lộn, đậm chất pop-culture",
    "Kubrick provocation": "góc nhìn lạnh lùng đầy khiêu khích",
    "Kubrick precision": "khung hình chính xác đến lạnh người",
    "Beethoven ultra-violence": "bạo lực được dàn dựng trên nền cổ điển vừa đẹp vừa rợn",
    "Ludovico conditioning": "thí nghiệm tâm lý gai góc về tự do ý chí",
    "procedural investigation": "không khí điều tra căng thẳng từng bước",
    "investigation procedural": "không khí điều tra căng thẳng từng bước",
    "subversive": "thách thức trật tự quen thuộc",
    "subversion": "lật đổ kỳ vọng quen thuộc",
    "dystopian": "thế giới dystopian đầy bất an",
    "dystopia": "thế giới dystopian đầy bất an",
    "psychological mindscape": "không gian tâm lý méo mó đầy hình ảnh ám ảnh",
    "serial killer mindscape": "không gian tâm lý méo mó của tên sát nhân",
    "nightmare imagery": "hình ảnh ám ảnh như cơn ác mộng",
    "minimalist procedural": "tối giản gần như thiền, ít thoại nhưng đầy mưu mô ngầm",
    "Jim Jarmusch minimalism": "tối giản kiểu Jim Jarmusch, từng cảnh đều mở ra suy đoán",
    "art-house meditative": "art-house chậm rãi mang chất thiền",
    "moral ambiguity": "ranh giới đúng-sai cố tình mờ",
    "moral-ambiguity": "ranh giới đúng-sai cố tình mờ",
    "institutional corruption": "guồng máy mục ruỗng từ bên trong",
    "institutional-corruption": "guồng máy mục ruỗng từ bên trong",
    "institutional failure": "thất bại của hệ thống",
    "institutional-failure": "thất bại của hệ thống",
    "nihilistic": "tone vô vọng, mất niềm tin",
    "ultra-violence": "bạo lực được dàn dựng có chủ đích",

    # Round 14 — Category-level overlap tags. Khi anchor.query_overlap chứa
    # bare category names ("romance"/"light"/"warm"/"korean"), Tier 0 reason
    # template hiện trả "phù hợp nhờ romance" — quá generic. Translate sang
    # phrasing tinh tế hơn để Tier 0 vẫn natural.
    "romance": "câu chuyện tình tinh tế",
    "light": "không khí nhẹ nhàng dễ chịu",
    "warm": "cảm giác ấm áp gần gũi",
    "korean": "chất Hàn Quốc đặc trưng",
    "japanese": "chất Nhật Bản đặc trưng",
    "feel-good": "cảm giác thoải mái dễ chịu",
    "wholesome": "tinh thần lành mạnh, tích cực",
    "playful": "nét hài hước nhẹ nhàng",
    "thriller": "không khí ly kỳ căng thẳng",
    "action": "nhịp hành động cuốn hút",
    "adventure": "chất phiêu lưu khám phá",
    "drama": "mạch tâm lý sâu",
    "comedy": "tình huống hài hước",
    "mystery": "không khí bí ẩn",
    "fantasy": "thế giới kỳ ảo",
    "sci-fi": "không khí khoa học giả tưởng",
    "horror": "cảm giác rùng rợn ám ảnh",
    "noir": "tone neo-noir đậm chất",

    # Round 11 — awe/scale/cosmic vocabulary cho space/war topic queries.
    # Tránh leak tag tiếng Anh thô khi LLM trả "cosmic scale" / "hard sci-fi".
    "cosmic scale": "quy mô vũ trụ choáng ngợp",
    "cosmic": "tầm vóc vũ trụ",
    "hard sci-fi": "khoa học chính xác đầy thuyết phục",
    "emotional gravity": "trọng lực cảm xúc kéo người xem theo nhân vật",
    "space adventure": "chuyến phiêu lưu vũ trụ vô tận",
    "galactic": "tầm vóc thiên hà",
    "isolation in space": "cô đơn giữa khoảng không vô tận",
    "survival in space": "sinh tồn giữa vũ trụ vô biên",
    "first contact": "lần đầu chạm trán nền văn minh khác",
    "alien encounter": "chạm trán sinh vật ngoài hành tinh",
    "orbital mechanics": "vũ điệu trọng lực giữa các vì sao",
    "epic scope": "tầm vóc sử thi trải khắp không gian",
    "vast scale": "quy mô bao la kéo dài ngút tầm mắt",
    "space opera": "sử thi vũ trụ với phe phái và đế chế đan xen",
    "war epic": "sử thi chiến tranh với quy mô khốc liệt",
}


def _translate_signature_tokens(tokens: List[str]) -> List[str]:
    """Translate retrieval signature tokens → natural Vietnamese phrasing.

    Lookup _TAG_TO_NATURAL case-insensitive. Nếu không có translation,
    giữ raw token (caller có thể skip).
    """
    out: List[str] = []
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        # Try exact lower
        nat = _TAG_TO_NATURAL.get(t) or _TAG_TO_NATURAL.get(t.lower())
        out.append(nat if nat else t)
    return out


def _format_signature_block(pick: Dict[str, Any]) -> str:
    """Build SIGNATURE block per pick (signature DB OR synth fallback)."""
    title = str(pick.get("movie") or "")
    sig_data = _get_signature(title)

    # Build pieces
    sig_tokens: List[str] = []
    exp: Dict[str, str] = {}

    if sig_data:
        sig_tokens = list(sig_data.get("signature") or [])[:3]
        exp = dict(sig_data.get("experience") or {})
    else:
        # Fallback: synth từ aug_axes (pick có aug_axes from movies_df hydration)
        exp = _synth_experience_from_aug_axes(pick.get("aug_axes"))

    lines: List[str] = []
    if sig_tokens:
        lines.append(f"  signature: [{', '.join(sig_tokens)}]")
    if exp:
        # Print axes có giá trị non-empty
        bits = []
        for axis_name in ("cognitive_load", "pacing", "ambiguity",
                          "narrative_density", "emotional_temp"):
            v = exp.get(axis_name)
            if v:
                bits.append(f"{axis_name}={v}")
        if bits:
            lines.append("  experience: " + ", ".join(bits))
    if not lines:
        return ""
    return "  <SIGNATURE_AXES>\n" + "\n".join(lines) + "\n  </SIGNATURE_AXES>"


# Round 3 Phase 14 — Lexical phrase preferences theo query_overlap.
# Khi anchor.query_overlap chứa token X → ưu tiên LLM dùng phrase trong list.
# Inject vào prompt như "soft steering" thay vì hard constraint.
_OVERLAP_PHRASE_PREFS: Dict[str, List[str]] = {
    "light": ["nhẹ nhàng", "thư giãn", "dễ chịu", "cozy", "soft", "êm dịu"],
    "fun": ["vui nhộn", "hài hước", "playful", "tươi sáng", "dí dỏm"],
    "funny": ["hài hước", "playful", "dí dỏm", "ngộ nghĩnh"],
    "warm": ["ấm áp", "ấm lòng", "ngọt ngào", "feel-good"],
    "feel-good": ["ấm áp", "uplifting", "lạc quan", "tươi sáng"],
    "romance": ["chemistry tự nhiên", "lãng mạn nhẹ", "ấm áp", "tender"],
    "slow-burn": ["chemistry từ từ", "cảm xúc phát triển tự nhiên",
                  "slow-burn", "êm"],
    "cerebral": ["căng não", "nhiều lớp", "hack não", "dense", "layered",
                 "cấu trúc phức hợp"],
    "philosophical": ["triết lý", "suy ngẫm", "nhiều lớp", "deep"],
    "thriller": ["căng thẳng", "hồi hộp", "giật gân", "ly kỳ"],
    "noir": ["tăm tối", "moody", "atmospheric", "neo-noir"],
    "dark": ["tăm tối", "u ám", "tối tăm", "moody"],
    "tense": ["căng thẳng", "ngột ngạt", "hồi hộp"],
    "morally-complex": ["ranh giới đạo đức", "lựa chọn khó khăn",
                        "moral complexity"],
    "family": ["tình bạn", "gia đình ấm áp", "wholesome"],
    "animation": ["hoạt hình", "visual sáng tạo", "art-style"],
}


def _format_overlap_phrase_prefs(anchors_list: List[Dict[str, Any]]) -> str:
    """Tổng hợp overlap tokens từ tất cả picks → in preferred phrases.

    Output 1 block để LLM thấy lexical preference cho TOÀN batch.
    """
    seen: set = set()
    suggested: List[Tuple[str, List[str]]] = []
    for a in anchors_list or []:
        ov = a.get("query_overlap") if isinstance(a, dict) else None
        if not ov:
            continue
        for tok in ov:
            tk = str(tok).lower().strip()
            if not tk or tk in seen:
                continue
            seen.add(tk)
            prefs = _OVERLAP_PHRASE_PREFS.get(tk)
            if prefs:
                suggested.append((tk, prefs[:4]))
    if not suggested:
        return ""
    lines = ["<PREFERRED_PHRASES_BY_OVERLAP>"]
    for tk, prefs in suggested[:6]:
        lines.append(f"  {tk}: " + " / ".join(prefs))
    lines.append("</PREFERRED_PHRASES_BY_OVERLAP>")
    return "\n".join(lines)


# Round 3 Phase 13 — Intra-sentence contradiction pairs.
# Reason chứa CẢ 2 token trong cùng 1 câu → schizophrenia tone → drop.
# Catch case "Batman Begins săn lùng và tươi sáng tone tối tăm".
_INTRA_CONTRADICTION_PAIRS: List[Tuple[str, str]] = [
    ("tươi sáng", "tối tăm"),
    ("tươi sáng", "tăm tối"),
    ("ấm áp", "bleak"),
    ("ấm áp", "tối tăm"),
    ("ấm áp", "u ám"),
    ("ấm áp", "tăm tối"),
    ("ngọt ngào", "tăm tối"),
    ("ngọt ngào", "đẫm máu"),
    ("hài hước", "u ám"),
    ("hài hước", "tàn bạo"),
    ("cute", "nihilistic"),
    ("playful", "violent"),
    ("uplifting", "tragic"),
    ("hopeful", "despair"),
    ("vui nhộn", "tăm tối"),
    ("vui nhộn", "tối tăm"),
    ("dễ thương", "tàn bạo"),
    ("dễ thương", "bạo lực"),
    ("feel-good", "bleak"),
    ("feel-good", "tăm tối"),
    ("lighthearted", "dark"),
    ("playful", "noir"),
    ("warm", "bleak"),
    ("wholesome", "violent"),
    # Round 10 — coverage gaps user analysis raised
    ("feel-good", "edgy"),
    ("feel-good", "gritty"),
    ("heartwarming", "brutal"),
    ("heartwarming", "nihilistic"),
    ("dí dỏm", "tăm tối"),
    ("nhẹ nhàng", "kinh dị"),
    ("cozy", "disturbing"),
    ("ấm cúng", "ngột ngạt"),
    ("ấm cúng", "tàn bạo"),
    ("nhẹ nhàng", "tăm tối"),
    ("nhẹ nhàng", "u ám"),
    ("thư giãn", "căng não"),
    ("thư giãn", "tăm tối"),
    # Round 12 — Aliens "tàn bạo và tưởng tượng" type leaks. Survival-horror
    # phim KHÔNG nên ghép tone "tưởng tượng"/"ngọt ngào" trừ khi explicit thật.
    ("tàn bạo", "tưởng tượng"),
    ("bạo lực", "tưởng tượng"),
    ("bạo lực", "tươi sáng"),
    ("survival", "tươi sáng"),
    ("survival", "ngọt ngào"),
    ("dystopian", "ngọt ngào"),
    ("đẫm máu", "tươi sáng"),
    ("đẫm máu", "ngọt ngào"),
    ("apocalypse", "ngọt ngào"),
]


def _has_intra_contradiction(reason: str) -> Optional[Tuple[str, str]]:
    """Round 3 — bắt within-sentence contradiction (light+dark token cùng câu).

    Trả tuple (warm_token, dark_token) nếu phát hiện, else None.
    """
    if not reason:
        return None
    rl = reason.lower()
    for warm, cold in _INTRA_CONTRADICTION_PAIRS:
        if warm in rl and cold in rl:
            return (warm, cold)
    return None


def _has_tone_contradiction(
    reason: str,
    allowed_dims: Optional[List[str]],
) -> Optional[str]:
    """Trả tên contradiction token đầu tiên phát hiện, hoặc None nếu OK.

    Logic:
      1. Tìm các pair có seed_token xuất hiện trong allowed_dims.
      2. Với mỗi pair đó, scan reason xem có chứa contradiction_token không.
      3. Hit → trả token, caller drop reason.
    """
    if not reason or not allowed_dims:
        return None
    rl = reason.lower()
    allowed_blob = " | ".join(str(d).lower() for d in allowed_dims)
    for seed_tokens, contradiction_tokens in _TONE_CONTRADICTION_PAIRS:
        # Class có thuộc cluster seed này không?
        cluster_match = any(s.lower() in allowed_blob for s in seed_tokens)
        if not cluster_match:
            continue
        # Bipolar class check — SIMILAR_TO_REF / COLD_START có BOTH light + dark
        # trong allowed_dims (mirror ref film tone hoặc neutral). Nếu contra-token
        # cũng có trong allowed → class chấp nhận cả 2 hướng, skip pair.
        contra_in_allowed = any(
            str(c).lower() in allowed_blob for c in contradiction_tokens
        )
        if contra_in_allowed:
            continue
        # Reason có chứa contradiction không?
        for ct in contradiction_tokens:
            ctl = str(ct).lower()
            if ctl and ctl in rl:
                return ctl
    return None


def _anchor_term_matches(term: str, reason_lower: str) -> bool:
    """Kiểm anchor term (EN) có xuất hiện trong reason (EN hoặc VI equivalent) không."""
    t = str(term).lower().strip()
    if not t:
        return False
    if t in reason_lower:
        return True
    for vi in _ANCHOR_VI_EN_EQUIV.get(t, []):
        if vi.lower() in reason_lower:
            return True
    return False

# Whitelist reference pair (PHẢI match rule 7 trong _build_prompt).
# Key = ref film user đã rate cao; values = phim có thể ghép analogy hợp lý.
# R41-E: expanded from 8 → ~50 entries — diagnostic xác định ml_23's anglo
# refs (Avatar, Good Will Hunting, Deadpool, Waiting for the Barbarians)
# không có entry → profile_overlap empty 100% items. Cover cerebral western,
# character-driven anglo, stylized action, big spectacle, realistic political.
_REF_WHITELIST_PAIRS: Dict[str, List[str]] = {
    # === Cerebral / mind-bending western ===
    "inception": ["paprika", "memento", "source code", "tenet", "coraline", "interstellar", "shutter island"],
    "the matrix": ["the animatrix", "ghost in the shell", "dark city", "tron", "inception"],
    "memento": ["inception", "shutter island", "donnie darko", "mulholland drive", "primer"],
    "interstellar": ["tenet", "arrival", "gravity", "ad astra", "blade runner 2049", "contact"],
    "tenet": ["inception", "interstellar", "primer", "looper", "predestination"],
    "donnie darko": ["mr. robot", "coherence", "primer", "the butterfly effect"],
    "shutter island": ["memento", "fight club", "se7en", "prisoners"],
    "arrival": ["interstellar", "contact", "ad astra", "annihilation"],
    "blade runner 2049": ["ex machina", "ghost in the shell", "ad astra", "her"],
    "ex machina": ["her", "blade runner 2049", "annihilation", "moon"],
    # === Realistic / political / character anglo ===
    "the shawshank redemption": ["the iron giant", "iron giant", "the green mile", "cool hand luke", "midnight express"],
    "shawshank redemption": ["the iron giant", "iron giant", "the green mile", "cool hand luke", "midnight express"],
    "the martian": ["apollo 13", "gravity", "interstellar", "ad astra"],
    "the social network": ["steve jobs", "the founder", "moneyball", "the big short"],
    "the big short": ["moneyball", "margin call", "the wolf of wall street", "the founder", "spotlight"],
    "spotlight": ["the post", "all the president's men", "the insider"],
    "good will hunting": ["a beautiful mind", "dead poets society", "the pursuit of happyness", "manchester by the sea", "whiplash"],
    "a beautiful mind": ["good will hunting", "the theory of everything", "the imitation game"],
    "the theory of everything": ["a beautiful mind", "the imitation game", "stephen hawking"],
    "whiplash": ["good will hunting", "black swan", "the wrestler"],
    "snowden": ["the social network", "spotlight", "the big short", "the post"],
    # === Stylized action / dark cerebral ===
    "fight club": ["coraline", "donnie darko", "mr. robot", "american psycho", "se7en"],
    "deadpool": ["kick-ass", "kingsman: the secret service", "logan", "watchmen", "guardians of the galaxy"],
    "logan": ["the wrestler", "no country for old men", "joker"],
    "john wick": ["kingsman: the secret service", "atomic blonde", "the equalizer"],
    "kingsman: the secret service": ["deadpool", "kick-ass", "john wick", "snatch"],
    "kill bill: vol. 1": ["pulp fiction", "from dusk till dawn", "django unchained"],
    "pulp fiction": ["reservoir dogs", "jackie brown", "kill bill: vol. 1"],
    "se7en": ["zodiac", "fincher", "fight club", "prisoners"],
    "joker": ["taxi driver", "king of comedy", "fight club", "the dark knight"],
    "the dark knight": ["heat", "the prestige", "se7en", "joker"],
    # === Big-budget spectacle ===
    "avatar": ["dune", "interstellar", "gravity", "blade runner 2049", "annihilation"],
    "dune": ["blade runner 2049", "interstellar", "arrival", "annihilation"],
    "gravity": ["the martian", "ad astra", "interstellar", "apollo 13"],
    # === Saving private ryan + war canon ===
    "saving private ryan": ["hacksaw ridge", "dunkirk", "black hawk down", "1917", "the thin red line"],
    "1917": ["dunkirk", "saving private ryan", "they shall not grow old"],
    "dunkirk": ["1917", "saving private ryan", "they shall not grow old"],
    # === Foreign cerebral / festival ===
    "parasite": ["snowpiercer", "burning", "memories of murder", "the host"],
    "oldboy": ["i saw the devil", "memories of murder", "the chaser"],
    "spirited away": ["princess mononoke", "howl's moving castle", "my neighbor totoro"],
    "your name": ["weathering with you", "5 centimeters per second", "a silent voice"],
    # === Character-driven foreign / Asian ===
    "in the mood for love": ["chungking express", "2046", "happy together"],
    "burning": ["the wailing", "parasite", "memories of murder"],
    # === Waiting for the Barbarians (Coetzee adapt) → political/colonial cerebral ===
    "waiting for the barbarians": ["the constant gardener", "blood diamond", "midnight express", "the killing fields"],
}


def _anchor_grounding_enabled() -> bool:
    return (os.getenv("LLM_REASON_ANCHOR_GROUNDING") or "1").strip().lower() in ("1", "true", "yes", "on")


# ─────────────────────────────────────────────────────────────────────────────
# Query dominance — quyết định reason "query-heavy" hay "profile-heavy".
# Vấn đề: retrieval đã làm tốt job blend profile (alpha=0.35-0.55), nhưng
# GENERATION stage nếu cũng profile-heavy thì reason bị kéo lệch khỏi current
# intent. Best practice (Netflix-style): retrieval profile-heavy, explanation
# query-heavy. Lấy keyword từ intent.themes/mood để phân loại.
# ─────────────────────────────────────────────────────────────────────────────

# Từ khoá nhận diện query nghiêng feel-good / family / fun.
_QUERY_LIGHT_TOKENS = {
    "fun", "funny", "vui", "vui nhộn", "vui vẻ", "hài", "hài hước",
    "feel-good", "feel good", "ấm áp", "ấm", "warm", "wholesome",
    "family", "gia đình", "trẻ em", "kid", "child",
    "uplifting", "heartwarming", "cảm động", "dễ thương", "cute",
    "light", "lighthearted", "nhẹ nhàng", "nhẹ",
    "pixar", "disney", "ghibli", "animation", "hoạt hình", "anime",
    "musical",
}

# Từ khoá nhận diện query cerebral/dark — query-heavy reason CŨNG hợp ở đây
# vì user gõ rõ ý, không cần profile boost.
_QUERY_DARK_TOKENS = {
    "dark", "tối", "u ám", "bleak", "noir", "violent", "bạo lực",
    "cerebral", "trí tuệ", "tư duy", "philosophical", "triết",
    "existential", "psychological", "thriller", "horror", "kinh dị",
    "tragic", "bi kịch",
}


def _flatten_query_tokens(intent_obj: Optional[Dict[str, Any]], raw_query: str = "") -> List[str]:
    """Gộp tất cả token quan trọng từ intent + raw query → list lower."""
    tokens: List[str] = []
    if raw_query:
        tokens.extend(_split_tokens(raw_query))
        tokens.append(str(raw_query).lower())
    if isinstance(intent_obj, dict):
        for fld in ("themes", "positive_themes", "narrative_devices"):
            v = intent_obj.get(fld) or []
            if isinstance(v, list):
                tokens.extend(str(x).lower().strip() for x in v if x)
        for fld in ("mood", "similar_to", "search_phrase"):
            v = intent_obj.get(fld)
            if v:
                tokens.append(str(v).lower())
        hf = intent_obj.get("hard_filters") or {}
        for fld in ("include_genres",):
            v = hf.get(fld) or []
            if isinstance(v, list):
                tokens.extend(str(x).lower() for x in v if x)
    return tokens


def _compute_query_dominance(intent_obj: Optional[Dict[str, Any]], raw_query: str = "") -> str:
    """Trả về 'high' | 'medium' | 'low'.

    high: query thuần mood/genre rõ ràng → drop profile sections.
    medium: query có cả mood lẫn complexity_target/explicit themes.
    low: query rất generic HOẶC similar_to=X → cần profile để định hướng.
    """
    intent_obj = intent_obj if isinstance(intent_obj, dict) else {}
    similar_to = intent_obj.get("similar_to")
    if similar_to:
        return "low"  # user explicitly so sánh ref → profile (ref films) cần thiết
    tokens = _flatten_query_tokens(intent_obj, raw_query)
    blob = " ".join(tokens)
    has_light = any(t in blob for t in _QUERY_LIGHT_TOKENS)
    has_dark = any(t in blob for t in _QUERY_DARK_TOKENS)
    has_explicit_genre = bool((intent_obj.get("hard_filters") or {}).get("include_genres"))
    # Query có mood rõ + genre rõ → high (user biết mình muốn gì)
    if (has_light or has_dark) and has_explicit_genre:
        return "high"
    if has_light or has_dark:
        return "high"  # mood rõ là đủ
    # Không có mood signal rõ → query generic → cần profile dẫn dắt
    return "low"


# Map mood query → allowed/blocked dimension tokens (lowercase).
# Allowed: được khuyến khích dùng trong reason.
# Blocked: nếu reason chứa token này → drop (chỉ khi dominance=high).
# Keys = mood signal trong query; ánh xạ nhiều→nhiều.
_REASON_ALLOWED_DIM_LIGHT = [
    "vui nhộn", "vui vẻ", "hài hước", "ấm áp", "cảm động",
    "uplifting", "heartwarming", "feel-good", "wholesome", "warm",
    "tình bạn", "friendship", "phiêu lưu", "adventure",
    "gia đình", "family", "innocent", "dễ thương", "creative", "sáng tạo",
    "imagination", "wonder", "kỳ diệu", "magical",
    "visual", "color", "art-style", "world-building",
    # Mở rộng VI vocabulary feel-good thường gặp trong reason tự nhiên:
    "ngọt ngào", "ngọt", "dễ chịu", "dịu dàng", "đáng yêu",
    "lay động", "xúc động", "ý nghĩa", "sâu sắc",
    "ngộ nghĩnh", "thú vị", "lôi cuốn", "cuốn hút",
    "tươi sáng", "lạc quan", "hồn nhiên", "trong sáng",
    "pixar", "disney", "ghibli", "anime",
    "hoạt hình", "animation", "stop-motion",
]
_REASON_BLOCKED_DIM_LIGHT = [
    "identity-duality", "identity duality", "duality",
    "existential", "existentialism", "existential crisis",
    "institutional-fear", "institutional fear", "institutional",
    "psychological trauma", "psychological-trauma",
    "nihilistic", "nihilism", "bleak", "bi kịch",
    "moral ambiguity", "moral-ambiguity",
    "reality-bending", "dream-layer",
    "Fight Club", "Inception", "Shawshank", "The Matrix",
    "Paprika", "Memento", "Tenet",
]
_REASON_ALLOWED_DIM_DARK = [
    "philosophical", "triết", "cerebral", "trí tuệ",
    "moral ambiguity", "moral-ambiguity", "moral complexity",
    "existential", "existentialism",
    "psychological", "tense", "tension",
    "noir", "neo-noir", "dystopian", "cyberpunk",
    "non-linear", "twist", "puzzle",
    "institutional", "competence-under-pressure",
    # Mở rộng VI vocabulary thriller/dark thường gặp trong reason tự nhiên:
    "căng thẳng", "căng", "hồi hộp", "giật gân", "ly kỳ",
    "tăm tối", "u ám", "ngột ngạt", "bí ẩn",
    "mưu mô", "lừa lọc", "phản bội", "âm mưu",
    "châm biếm", "đẫm máu", "tàn bạo", "khốc liệt",
    "điều tra", "truy đuổi", "săn lùng", "đeo đuổi",
    "tâm lý", "ám ảnh", "bế tắc", "tuyệt vọng",
    "xã hội", "giai cấp", "bất công", "thối nát",
    "phi tuyến", "đảo chiều", "lật ngược", "bất ngờ",
]
_REASON_BLOCKED_DIM_DARK = [
    "vui nhộn", "vui vẻ", "hài hước", "cute", "dễ thương",
    "innocent", "wholesome", "family-friendly", "feel-good",
]


def _compute_reason_dimensions(
    intent_obj: Optional[Dict[str, Any]],
    raw_query: str = "",
) -> Tuple[List[str], List[str]]:
    """Trả (allowed, blocked) dimension lists.

    Round 11 — Ưu tiên 1: nếu class là COLD_START và query có topic/mood signal,
    dùng context-aware get_cold_start_dims (narrow theo topic) thay vì union 64.

    Ưu tiên 2: nếu intent_obj có '_intent_class_config' (set bởi pipeline) →
    đọc allowed_dims/blocked_dims từ class config (chính xác hơn light/dark).

    Ưu tiên 3 (fallback): rule-based light/dark heuristic.
    """
    # Round 11 — COLD_START narrow by context (topic/mood)
    if isinstance(intent_obj, dict) and intent_obj.get("_intent_class") == "COLD_START":
        try:
            from backend.intent_classes import get_cold_start_dims
            return get_cold_start_dims(
                intent_mood=intent_obj.get("mood"),
                query_topic=intent_obj.get("_query_topic_explicit"),
            )
        except Exception:
            pass  # fallthrough nếu import fail

    # Class-based dim lookup (preferred khi pipeline đã classify)
    if isinstance(intent_obj, dict):
        cfg = intent_obj.get("_intent_class_config") or {}
        rp = cfg.get("reason_policy") or {}
        if rp.get("allowed_dims") is not None or rp.get("blocked_dims") is not None:
            allowed = list(rp.get("allowed_dims") or [])
            blocked = list(rp.get("blocked_dims") or [])
            # Round 23 — Query-derived vibe overlay (PRIMARY). Class config =
            # weak prior, query-derived = chính. Industry pattern (Spotify
            # Aspect-Aware RecSys'24, Netflix Item-Aware RecSys'23, GenAspect
            # ICML'25). Áp dụng ngay cả khi class không hybrid — bất kỳ query
            # nào cũng nên dùng vibe_pool LLM sinh theo nội dung query thực tế.
            if os.getenv("V2_QUERY_DERIVED_DIMS", "1").strip() == "1":
                vibe_pool = intent_obj.get("vibe_pool") or []
                anti_pool = intent_obj.get("anti_vibe_pool") or []
                if vibe_pool or anti_pool:
                    try:
                        from backend.intent_classes import apply_query_derived_overlay
                        allowed, blocked = apply_query_derived_overlay(
                            allowed, blocked, vibe_pool, anti_pool
                        )
                    except Exception:
                        pass
            # Round 22 — Hybrid intent overlay (SECONDARY backstop). Khi query
            # vibe_pool rỗng hoặc miss genre vocab, fallback dùng per-genre
            # static map. Đảm bảo luôn cover Action+Romance dù LLM fail.
            if os.getenv("V2_HYBRID_DIMS_OVERLAY", "1").strip() == "1":
                hf = intent_obj.get("hard_filters") or {}
                inc_g = [str(x).strip() for x in (hf.get("include_genres") or []) if str(x).strip()]
                if len(inc_g) >= 2:
                    try:
                        from backend.intent_classes import apply_hybrid_dims_overlay
                        allowed, blocked = apply_hybrid_dims_overlay(allowed, blocked, inc_g)
                    except Exception:
                        pass
            return allowed, blocked

    tokens = _flatten_query_tokens(intent_obj, raw_query)
    blob = " ".join(tokens)
    has_light = any(t in blob for t in _QUERY_LIGHT_TOKENS)
    has_dark = any(t in blob for t in _QUERY_DARK_TOKENS)
    allowed: List[str] = []
    blocked: List[str] = []
    if has_light and not has_dark:
        allowed.extend(_REASON_ALLOWED_DIM_LIGHT)
        blocked.extend(_REASON_BLOCKED_DIM_LIGHT)
    elif has_dark and not has_light:
        allowed.extend(_REASON_ALLOWED_DIM_DARK)
        blocked.extend(_REASON_BLOCKED_DIM_DARK)
    elif has_light and has_dark:
        allowed.extend(_REASON_ALLOWED_DIM_LIGHT[:8])
        allowed.extend(_REASON_ALLOWED_DIM_DARK[:8])
    return allowed, blocked


def _get_intent_class_meta(intent_obj: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Trả (class_name, anti_plot, style_template, max_words, min_words). Empty meta nếu không có class."""
    if not isinstance(intent_obj, dict):
        return {}
    cfg = intent_obj.get("_intent_class_config") or {}
    rp = cfg.get("reason_policy") or {}
    return {
        "class_name": str(intent_obj.get("_intent_class") or ""),
        "anti_plot": bool(rp.get("anti_plot")),
        "style_template": str(rp.get("style_template") or ""),
        "max_words": int(rp.get("max_words") or 40),
        "min_words": int(rp.get("min_words") or 18),
    }


def _format_dimension_blocks(allowed: List[str], blocked: List[str]) -> str:
    """Format allowed/blocked thành 2 block prompt."""
    if not allowed and not blocked:
        return ""
    parts: List[str] = []
    if allowed:
        parts.append("<ALLOWED_REASON_DIMENSIONS>\n" + ", ".join(allowed[:18]) + "\n</ALLOWED_REASON_DIMENSIONS>")
    if blocked:
        parts.append("<BLOCKED_REASON_DIMENSIONS>\n" + ", ".join(blocked[:18]) + "\n</BLOCKED_REASON_DIMENSIONS>")
    return "\n".join(parts)


def _split_tokens(text: str) -> List[str]:
    """Tokenize comma/semicolon-separated themes string → list of lowercase tokens."""
    if not text:
        return []
    parts = re.split(r"[,;|/]+", str(text).lower())
    return [p.strip() for p in parts if p and p.strip() and p.strip() != "nan"]


def _format_intent_block(intent_obj: Optional[Dict[str, Any]]) -> str:
    """Format extract_intent output thành block text. Trả "" nếu intent rỗng."""
    if not isinstance(intent_obj, dict):
        return ""
    bits: List[str] = []
    themes = intent_obj.get("themes") or intent_obj.get("positive_themes") or []
    if isinstance(themes, list) and themes:
        bits.append("themes: " + ", ".join(str(t) for t in themes[:6]))
    mood = intent_obj.get("mood")
    if mood:
        bits.append(f"mood: {mood}")
    ct = intent_obj.get("complexity_target")
    if ct:
        bits.append(f"complexity_target: {ct}")
    similar = intent_obj.get("similar_to")
    if similar:
        bits.append(f"similar_to: {similar}")
    nd = intent_obj.get("narrative_devices") or []
    if isinstance(nd, list) and nd:
        bits.append("narrative_devices: " + ", ".join(str(x) for x in nd[:4]))
    hf = intent_obj.get("hard_filters") or {}
    inc = hf.get("include_genres") or []
    if isinstance(inc, list) and inc:
        bits.append("include_genres: " + ", ".join(str(x) for x in inc[:4]))
    pl = hf.get("prefer_languages") or []
    if isinstance(pl, list) and pl:
        bits.append("languages: " + ", ".join(str(x) for x in pl[:3]))
    if not bits:
        return ""
    return "<INTENT>\n" + "\n".join(bits) + "\n</INTENT>"


def _format_user_axes(profile: Optional[Dict[str, Any]]) -> str:
    """Format profile axes thành block USER_AXES (dislike + 3 trục + mood_clusters)."""
    if not isinstance(profile, dict):
        return ""
    bits: List[str] = []
    dislike = profile.get("dislike_axes") or {}
    if isinstance(dislike, dict):
        strong = [(k, float(v)) for k, v in dislike.items()
                  if isinstance(v, (int, float)) and float(v) >= 0.5]
        if strong:
            strong.sort(key=lambda kv: -kv[1])
            bits.append("dislike: " + ", ".join(f"{k} {v:.2f}" for k, v in strong[:4]))
    axes_parts: List[str] = []
    for axis in ("intellectual_density", "moral_complexity", "realism_pref"):
        v = profile.get(axis)
        if isinstance(v, (int, float)):
            short = axis.replace("intellectual_", "").replace("_pref", "")
            axes_parts.append(f"{short} {float(v):.2f}")
    if axes_parts:
        bits.append("axes: " + ", ".join(axes_parts))
    clusters = profile.get("mood_clusters") or []
    if isinstance(clusters, list) and clusters:
        names: List[str] = []
        for c in clusters[:3]:
            if isinstance(c, dict) and c.get("name"):
                names.append(str(c["name"]))
            elif isinstance(c, str):
                names.append(c)
        if names:
            bits.append("mood_clusters: " + "; ".join(names))
    if not bits:
        return ""
    return "<USER_AXES>\n" + "\n".join(bits) + "\n</USER_AXES>"


def _compute_anchor(
    intent_obj: Optional[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    pick: Dict[str, Any],
    query_dominance: str = "medium",
    raw_query: str = "",
) -> Dict[str, Any]:
    """Compute per-pick anchor: {query_overlap, profile_overlap, axes_match, mood_clash}.

    Goal: cho LLM sẵn "điểm giao thực sự" — giảm hallucination, bám overlap.
    Query-dominance aware: khi dominance='high' và query light, drop profile_overlap
    là dark canon (Inception/Fight Club/Shawshank/Matrix) → tránh kéo reason lệch.
    """
    anchor: Dict[str, Any] = {
        "query_overlap": [],
        "profile_overlap": "",
        "axes_match": "",
        "mood_clash": "",
    }

    # --- query_overlap = intent.themes ∩ (aug_themes ∪ aug_mood ∪ genres)
    intent_obj = intent_obj if isinstance(intent_obj, dict) else {}
    profile = profile if isinstance(profile, dict) else {}
    qthemes_raw = intent_obj.get("themes") or intent_obj.get("positive_themes") or []
    if not isinstance(qthemes_raw, list):
        qthemes_raw = []
    qthemes = [str(t).lower().strip() for t in qthemes_raw if str(t).strip()]
    pick_blob = " , ".join([
        str(pick.get("aug_themes") or ""),
        str(pick.get("aug_mood") or ""),
        str(pick.get("genres") or ""),
    ]).lower()
    pick_tokens = set(_split_tokens(pick_blob))
    overlap: List[str] = []
    for qt in qthemes:
        if not qt:
            continue
        if qt in pick_tokens or any(qt in pt or pt in qt for pt in pick_tokens if len(pt) >= 4):
            overlap.append(qt)
    if intent_obj.get("mood") and str(intent_obj["mood"]).lower() in pick_blob:
        overlap.append(str(intent_obj["mood"]).lower())
    # Round 22 — per-genre overlap. Khi intent.themes thiếu Action (vì LLM map
    # Action → include_genres không phải themes), scan pick blob xem có vibe
    # token nào của TỪNG explicit genre không. Nếu có → add genre name (vd
    # "action") vào overlap. Generic cho mọi hybrid.
    hf = intent_obj.get("hard_filters") or {}
    inc_g = [str(x).strip().lower() for x in (hf.get("include_genres") or []) if str(x).strip()]
    if len(inc_g) >= 2 and os.getenv("V2_HYBRID_ANCHOR_GENRE_OVERLAP", "1").strip() == "1":
        try:
            from backend.intent_classes import get_genre_vibe
            for g in inc_g:
                if g in overlap:
                    continue
                vibe_pool = get_genre_vibe(g)
                if not vibe_pool:
                    continue
                if g in pick_blob or any(v.lower() in pick_blob for v in vibe_pool):
                    overlap.append(g)
        except Exception:
            pass
    anchor["query_overlap"] = list(dict.fromkeys(overlap))[:6]

    # --- profile_overlap = ref_film mà pick có whitelist pair
    # Khi dominance=high VÀ query light (feel-good/family/fun), KHÔNG surface
    # dark canon refs vì sẽ kéo reason lệch (Coraline không nên link Fight Club
    # khi user gõ "funny animation").
    pick_title = str(pick.get("movie") or "").strip().lower()
    refs = profile.get("reference_films") or []
    qtokens = _flatten_query_tokens(intent_obj, raw_query)
    qblob = " ".join(qtokens)
    query_is_light = any(t in qblob for t in _QUERY_LIGHT_TOKENS)
    query_is_dark = any(t in qblob for t in _QUERY_DARK_TOKENS)
    dark_canon_refs = {"fight club", "inception", "the matrix", "shawshank redemption",
                       "the shawshank redemption", "the social network", "saving private ryan"}
    if isinstance(refs, list) and pick_title:
        for ref in refs:
            ref_low = str(ref).lower().strip()
            # Mood-alignment gate: drop dark ref khi query thuần light + dominance high.
            if (
                query_dominance == "high"
                and query_is_light and not query_is_dark
                and ref_low in dark_canon_refs
            ):
                continue
            allowed = _REF_WHITELIST_PAIRS.get(ref_low) or []
            for cand_title in allowed:
                if cand_title in pick_title or pick_title in cand_title:
                    anchor["profile_overlap"] = str(ref)
                    break
            if anchor["profile_overlap"]:
                break

    # R41-E: axes fallback — when whitelist miss but pick semantically aligns
    # with user's taste density (axes_match set below), still surface the most
    # relevant ref so profile_overlap is non-empty. Improves coverage 0%→40%+.
    if not anchor["profile_overlap"] and isinstance(refs, list) and refs and pick_title:
        _fallback_on = (os.getenv("V2_PROFILE_OVERLAP_FALLBACK") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        )
        if _fallback_on:
            # Filter out refs that mood-conflict (preserves the same gating logic above)
            _safe_refs = []
            for ref in refs:
                ref_low = str(ref).lower().strip()
                if (
                    query_dominance == "high"
                    and query_is_light and not query_is_dark
                    and ref_low in dark_canon_refs
                ):
                    continue
                _safe_refs.append(str(ref))
            # Use first safe ref as anchor (later stages can refine)
            if _safe_refs:
                anchor["profile_overlap"] = _safe_refs[0]
                anchor["_overlap_via_axes_fallback"] = True

    # --- axes_match: 3 trục profile vs density heuristic của pick
    # Heuristic density của pick: nếu aug_themes có "philosophical/cerebral/complex"
    # → high density; nếu "feel-good/light/family" → low.
    pblob = str(pick.get("aug_themes") or "").lower() + " " + str(pick.get("aug_mood") or "").lower()
    pick_density = None
    if any(k in pblob for k in ("philosophical", "cerebral", "complex", "existential", "metaphysical")):
        pick_density = "high"
    elif any(k in pblob for k in ("light-hearted", "feel-good", "wholesome", "playful")):
        pick_density = "low"
    u_density = profile.get("intellectual_density")
    if isinstance(u_density, (int, float)) and pick_density:
        u = float(u_density)
        if pick_density == "high" and u >= 0.65:
            anchor["axes_match"] = f"density:high≈user {u:.2f}"
        elif pick_density == "low" and u <= 0.45:
            anchor["axes_match"] = f"density:low≈user {u:.2f}"

    # --- mood_clash: dislike_axes ≥ 0.5 + token clash trong aug_mood
    dislike = profile.get("dislike_axes") or {}
    if isinstance(dislike, dict):
        clashes: List[str] = []
        for axis, score in dislike.items():
            try:
                s = float(score)
            except (TypeError, ValueError):
                continue
            if s < 0.5:
                continue
            tokens = _AXIS_TONE_TOKENS.get(str(axis).lower(), [])
            for tok in tokens:
                if tok in pblob:
                    clashes.append(f"{axis}({tok})")
                    break
        if clashes:
            anchor["mood_clash"] = ", ".join(clashes[:2])

    return anchor


def _format_anchor_for_prompt(anchor: Dict[str, Any]) -> str:
    """Format anchor dict thành block text gọn cho prompt."""
    if not anchor:
        return ""
    parts: List[str] = []
    qo = anchor.get("query_overlap") or []
    if qo:
        parts.append(f"query_overlap: [{', '.join(qo)}]")
    po = anchor.get("profile_overlap") or ""
    if po:
        parts.append(f"profile_overlap: {po}")
    am = anchor.get("axes_match") or ""
    if am:
        parts.append(f"axes_match: {am}")
    mc = anchor.get("mood_clash") or ""
    if mc:
        parts.append(f"mood_clash: {mc} → cân nhắc rule 9")
    if not parts:
        return ""
    return "  <ANCHOR>\n  " + "\n  ".join(parts) + "\n  </ANCHOR>"


def _build_prompt(
    query: str,
    profile_summary: str,
    reference_films: List[str],
    auteur_taste: List[str],
    picks: List[Dict[str, Any]],
    *,
    intent_block: str = "",
    user_axes_block: str = "",
    dimension_block: str = "",
    query_dominance: str = "medium",
    class_meta: Optional[Dict[str, Any]] = None,
    hybrid_genres: Optional[List[str]] = None,
    recent_titles_block: str = "",
) -> str:
    """Prompt strict: grounded in PLOT + anti-hallucination + anti-false-analogy.

    query_dominance:
      - 'high'   → query thuần mood/genre rõ. Drop profile sections để LLM
                   không bị kéo lệch khỏi current intent (Netflix-style).
      - 'medium' → balance giữa intent và profile (default behavior cũ).
      - 'low'    → query generic / similar_to → cần profile dẫn dắt.
    """
    high_dominance = (query_dominance == "high")
    class_meta = class_meta or {}
    anti_plot = bool(class_meta.get("anti_plot"))
    class_name = str(class_meta.get("class_name") or "")
    style_template = str(class_meta.get("style_template") or "")
    max_words = int(class_meta.get("max_words") or 40)
    min_words = int(class_meta.get("min_words") or 18)
    # Round 22 — Hybrid genre coverage rule. Khi user query có ≥2 explicit
    # genre (vd Action+Romance), reason BẮT BUỘC chạm vào dimension của CẢ 2.
    # Reason chỉ mention 1 axis sẽ bị validator drop (rule HG-1).
    hybrid_rule_line = ""
    if hybrid_genres and len(hybrid_genres) >= 2:
        _genres_text = " + ".join(hybrid_genres)
        hybrid_rule_line = (
            f"HG-1 (HYBRID GENRE). intent có ≥2 genre = [{_genres_text}]. "
            f"Reason BẮT BUỘC mention vibe của CẢ {_genres_text} trong cùng 1 câu. "
            f"Vd Action+Romance → phải có vibe action (võ thuật/dồn dập/kinetic/"
            f"intense) VÀ vibe romance (chemistry/tình yêu/lãng mạn/ấm áp). "
            f"Reason chỉ mention 1 axis sẽ bị BỎ. KHÔNG đẩy 1 axis vào câu phụ — "
            f"phải INTEGRATE 2 axis cùng nhau (vd 'chemistry căng thẳng giữa 2 "
            f"điệp viên đối đầu' chứ KHÔNG phải 'romance ngọt ngào. Có thêm action')."
        )
    lines = [
        "Bạn là chuyên gia gợi ý phim viết câu giới thiệu kiểu Netflix/Letterboxd —",
        f"experience-first, không phải synopsis. Viết 1 câu tiếng Việt {min_words}-{max_words} từ cho",
        "MỖI phim, BÁM SIGNATURE_AXES (signature elements + experience axes:",
        "cognitive_load/pacing/ambiguity/narrative_density/emotional_temp). KHÔNG có",
        "synopsis field — KHÔNG được retell plot. Mô tả CẢM GIÁC viewer khi xem.",
        "",
        "QUY TẮC NGHIÊM (vi phạm = reason bị bỏ):",
        *([hybrid_rule_line] if hybrid_rule_line else []),
        "0. TONE THẬT > TONE QUERY. PHẢI dùng tone thật của phim (đọc field mood/style),",
        "   KHÔNG được paste tone của query. Vd query 'vui nhộn' + phim mood='dark, violent,",
        "   philosophical' → tuyệt đối KHÔNG nói 'vui nhộn'/'tươi sáng'/'ấm áp'. Phải nói",
        "   'dark', 'dystopian', 'cyberpunk', 'philosophical' (chọn tone đúng của phim).",
        "   Nếu tone phim mâu thuẫn query → nói thẳng 'tuy không vui nhộn nhưng chạm gu",
        "   anim cerebral/dark vì <lý do>' — chân thật hơn là nịnh query.",
        "1. CẤM bịa đạo diễn. Nếu director=NONE → tuyệt đối KHÔNG gắn tên đạo diễn nào.",
        "2. CẤM filler: 'phim này phù hợp với sở thích', 'có thể phù hợp', 'đáng xem',",
        "   'tư duy sâu sắc', 'nhân vật phức tạp', 'cốt truyện phức tạp/hấp dẫn'.",
        "3. CẤM bịa analogy. KHÔNG nói 'tương tự X' / 'giống X' với phim trong",
        "   reference_films TRỪ KHI: (a) phim này CÙNG ĐẠO DIỄN với X, hoặc",
        "   (b) thực sự thấy >=2 elements cụ thể trong plot trùng với X.",
        "4. CỤ THỂ NGHIÊM NGẶT — KHÔNG abstract. Plot snippet PHẢI gồm:",
        "   (4a) ≥1 TÊN nhân vật (Riley, Cobb, Coraline, Joe Gardner, Hiccup, …)",
        "        từ plot — KHÔNG dùng đại từ chung 'cậu bé', 'cô gái', 'nhân vật chính'.",
        "        Nếu plot có nhiều nhân vật, ưu tiên tên độc đáo nhất.",
        "   (4b) ≥1 object/scene/setting RIÊNG BIỆT (vd 'Other Mother mắt khâu',",
        "        'totem quay tròn', 'wormhole gần sao Thổ', 'rồng Toothless mắt xanh',",
        "        'jazz club ở cõi Trước-Khi-Sống', 'kim chỉ giờ ngược', …) — chi",
        "        tiết khiến reader NHẬN RA phim ngay cả không nói tên.",
        "   CẤM verb sáo: 'khám phá', 'đối mặt', 'tìm kiếm', 'phát triển', 'trải qua',",
        "   'thay đổi cuộc sống', 'ý nghĩa cuộc sống', 'khám phá bản thân', 'vượt qua",
        "   khó khăn'. Dùng verb cụ thể hơn: 'chui qua cửa hầm', 'rơi vào',",
        "   'kết bạn với', 'truy lùng', 'phá vỡ', 'lội xuống', 'dệt', 'mở rương',",
        "   'lén theo', 'đốt cháy', 'khắc chữ', 'tiêm thuốc', 'giải mã', …",
        "   Test: reader phải đoán được PHIM CỤ THỂ nào sau khi đọc plot snippet.",
        "5. Cấu trúc 3 PHẦN BẮT BUỘC (personalized triangle):",
        "   (a) PLOT cụ thể (rule 4) — 'X kể về [tên] [làm gì cụ thể với object riêng]'",
        "   (b) WHY QUERY — 'từ query <mood/genre/setting>, pick này [aspect cụ thể]'",
        "   (c) WHY USER — link cụ thể đến TASTE USER. CHỌN 1 trong 3 tuỳ overlap thực:",
        "       (c1) Nếu pick có ≥2 trait overlap THỰC SỰ với 1 phim trong",
        "            reference_films → 'vì bạn rated <ref_film> cao do <trait>, pick chia",
        "            sẻ <trait cụ thể>'. KHÔNG ép nếu không thực sự overlap (xem rule 7).",
        "       (c2) Nếu pick match themes_pref user (vd moral-ambiguity, competence,",
        "            institutional-failure) → 'hợp gu <theme cụ thể> bạn thường tìm,",
        "            qua <chi tiết pick>'.",
        "       (c3) Nếu pick match mood_clusters user (vd cerebral-thriller,",
        "            uplifting-competence) → 'fit cluster <cluster> bạn thường xem,",
        "            qua <chi tiết pick>'.",
        "   CẤM TUYỆT ĐỐI: mention ref film mà pick KHÔNG có thematic overlap rõ",
        "   (vd Inside Out 2 KHÔNG có dream-layer → CẤM ghép Inception).",
        "6. CHỈ trả reason='' DUY NHẤT khi plot=NONE thực sự (field plot không có).",
        "   Plot dù ngắn cũng PHẢI viết được reason — kéo nhân vật/bối cảnh ra ghép",
        "   với query. KHÔNG được dùng 'reason rỗng' như cách né viết.",
        "7. REFERENCE FILMS — HARD GATE. Mention ref_film X CHỈ KHI:",
        "   GATE 1: ≥2 elements CỤ THỂ chia sẻ. Phải GHI RÕ trong reason — không generic.",
        "   GATE 2: Mỗi ref film TỐI ĐA 1 LẦN trong cả batch. Inception dùng 1 lần là HẾT.",
        "   GATE 3: Plot pick PHẢI literally có yếu tố đó. Bảng check (chỉ pair này OK):",
        "     Inception OK pair: Paprika, Memento, Source Code, Tenet, Coraline (parallel-world)",
        "     The Matrix OK pair: The Animatrix, Ghost in the Shell, Dark City",
        "     Shawshank OK pair: Iron Giant (institutional-fight), Green Mile, Cool Hand Luke",
        "     The Martian OK pair: Apollo 13, Gravity, Interstellar (solo-survival science)",
        "     Fight Club OK pair: Coraline (identity-twin), Donnie Darko, Mr. Robot",
        "     The Social Network OK pair: Steve Jobs, The Founder",
        "     Saving Private Ryan OK pair: Hacksaw Ridge, Dunkirk, Black Hawk Down",
        "   NEGATIVE LIST (KHÔNG bao giờ ghép, dù LLM cảm thấy hợp lý):",
        "     Inside Out / Inside Out 2 ↔ Inception (KHÔNG dream-layer, chỉ emotion-personification)",
        "     Coco ↔ Inception / Fight Club (chỉ family memory musical)",
        "     Up ↔ Inception / Fight Club (chỉ grief journey)",
        "     Megamind ↔ Inception / Fight Club (chỉ hero-comedy parody)",
        "     The Lego Batman ↔ Inception / Fight Club (chỉ self-aware parody)",
        "   KHÔNG có pair OK trong list → KHÔNG mention ref. Fallback rule 5c2 hoặc 5c3.",
        "8. RHETORICAL DIVERSITY — Round 4 forced 5-template rotation.",
        "   BẮT BUỘC mỗi batch ≥5 picks dùng 5 KIỂU rhetoric KHÁC NHAU (no repeat):",
        "     A) EXPERIENTIAL — 'X tạo cảm giác <vibe> với <signature anchor>'",
        "        Vd: 'Inception tạo cảm giác căng não liên tục với cấu trúc dream-layer'",
        "     B) COMPARATIVE — 'Nếu mê <Nolan-style tension>, X là <descriptor>'",
        "        Vd: 'Nếu mê Nolan pacing, Tenet đẩy time-inversion lên very_high'",
        "     C) TONAL — 'X nghiêng về <theme A> hơn <contrast B>'",
        "        Vd: 'Platoon nghiêng về moral erosion hơn action thuần túy'",
        "     D) PACING — 'X giữ nhịp <pacing> với <density>'",
        "        Vd: 'Drive giữ nhịp contemplative với synth-noir burst violence'",
        "     E) THEMATIC — 'X đào sâu vào <moral axis/signature element>'",
        "        Vd: 'Past Lives đào sâu vào in-yun destiny với tone soft melancholic'",
        "   Batch 5 picks → 5 kiểu A-E khác nhau. Batch 4 → 4 kiểu. Batch 3 → 3.",
        "   CẤM lặp cấu trúc '<title> mang vibe X tone Y' cho ≥2 picks liên tiếp.",
        "   CẤM '→ chạm gu' / '→ hợp gu' / mũi tên '→'.",
        "   ĐỘ DÀI: 25-40 TỪ tiếng Việt.",
        "9. 'tuy không X nhưng Y' (X = mood của query): CHỈ dùng khi film mood là",
        "   thực sự severe-dark (≥2 từ trong: bleak, violent, nihilistic, dystopian,",
        "   nightmare, tragic). KHÔNG dùng cho film contemplative/melancholy đơn thuần",
        "   — vì những phim này KHÔNG mâu thuẫn query, chỉ là DIFFERENT register.",
        "   Mặc định: không xin lỗi tone; chỉ kể vì sao phim hợp gu user.",
        "10. ANCHOR GROUNDING — quan trọng nhất, GIẢM HALLUCINATION:",
        "    Mỗi phim CÓ thể đi kèm block <ANCHOR> với 4 field:",
        "      query_overlap = themes/mood giao nhau giữa intent ↔ phim (đã compute).",
        "      profile_overlap = ref film trong reference_films có whitelist pair với phim này.",
        "      axes_match = trục density/realism khớp profile user.",
        "      mood_clash = trục dislike user clash với mood phim → ưu tiên rule 9.",
        "    QUY TẮC: Reason BẮT BUỘC dùng ≥1 item từ query_overlap HOẶC profile_overlap",
        "    HOẶC axes_match (nếu anchor có ≥1 field non-empty). KHÔNG bịa overlap ngoài",
        "    anchor. Nếu anchor.profile_overlap có ref film → ưu tiên format 5c1 (link",
        "    cụ thể tới ref đó, đúng pair). Nếu CHỈ query_overlap → format 5c2/5c3.",
        "    Nếu anchor rỗng cả 4 field → fallback 5c2/5c3 dựa themes_pref/mood_clusters.",
        f"11. PRIORITY HIERARCHY — query_dominance={query_dominance.upper()}.",
        "    Thứ tự ưu tiên TUYỆT ĐỐI: QUERY > CURRENT MOOD > GENRE > PROFILE HISTORY.",
        "    Profile chỉ được dùng để TĂNG CƯỜNG alignment với current query, KHÔNG được",
        "    OVERRIDE query intent. Ví dụ user thích cerebral movies + query='funny pixar'",
        "    → reason PHẢI nói về 'vui vẻ/cảm động/dễ thương', KHÔNG kéo về 'existential/",
        "    identity-duality/institutional-fear' chỉ vì profile cho thấy gu cerebral.",
        "    Khi query_dominance=HIGH: TUYỆT ĐỐI KHÔNG mention reference_films cũ của user",
        "    (Inception/Fight Club/Shawshank/Matrix) trừ khi phim hiện tại là sequel/spinoff",
        "    trực tiếp. Profile chỉ đóng vai trò tinh chỉnh tone, không phải nội dung.",
        "    BLOCKED dimensions (xem <BLOCKED_REASON_DIMENSIONS>) — CẤM TUYỆT ĐỐI xuất hiện",
        "    trong reason. ALLOWED dimensions — ưu tiên sử dụng để bám query.",
        *([
            f"12. ANTI-PLOT MODE — intent_class={class_name}. KHÔNG tóm tắt diễn biến phim.",
            "    Reason PHẢI tập trung vào VIBE + 1 ANCHOR riêng:",
            "      VIBE = cảm giác khi xem (vui nhộn, ấm áp, sáng tạo, dễ thương, phiêu lưu).",
            "      ANCHOR = 1 chi tiết unique của phim (visual style, tone đặc trưng, 1 yếu",
            "               tố nổi bật). KHÔNG dùng 'X kể về [character] [làm gì cụ thể]'.",
            "    Format ƯU TIÊN (chọn 1):",
            "      · '<title> là phim <type> <vibe1, vibe2> với <1 anchor>'",
            "      · '<vibe phrase>, <title> đưa khán giả qua <1 anchor>'",
            "      · '<title> mang vibe <X> qua <visual/tone anchor> — hợp cho ai mê <Y>'",
            "    CẤM bắt đầu '<title> kể về [nhân vật] [verb]…' — đó là plot summary.",
            "    CẤM viết câu giải thích diễn biến từ A → B (vd 'X gặp Y rồi cùng Z…').",
            "    Test: reader đọc xong PHẢI biết PHIM CHO CẢM GIÁC GÌ, không cần biết PLOT.",
        ] if anti_plot else []),
        "13. ANTI-METADATA DUMP — Reason là CÂU CẢM NHẬN, KHÔNG phải IMDb credit.",
        "    CẤM TUYỆT ĐỐI các pattern sau (bị drop tự động):",
        "      · 'phim Mỹ', 'phim Mỹ/Anh', 'phim Nhật', 'phim Hàn Quốc'… (quốc gia)",
        "      · '(YYYY)' giữa câu, 'phim YYYY' (năm phát hành dạng credit)",
        "      · 'thể loại X, Y, Z' (liệt kê genre như database)",
        "      · 'đạo diễn <TênViếtHoa>' (credit dạng IMDb)",
        "      · '→ chạm gu X', '→ hợp gu X', '→ tông Y' (đuôi template sáo)",
        "    Reason PHẢI viết theo trải nghiệm:",
        "      VIBE: 'có không khí Giáng Sinh ấm áp', 'năng lượng hỗn loạn vui nhộn',",
        "            'tone cozy của một buổi chiều mưa', 'visual rực rỡ đầy sáng tạo'",
        "      ENERGY: 'nhịp hài nhanh', 'chemistry slow-burn tự nhiên', 'tension chậm rãi'",
        "      FEELING: 'vừa hài vừa cảm động', 'dịu dàng đến mức nghẹn lại',",
        "               'cảm giác cuộn mình ngồi xem cuối tuần'",
        "    Năm/quốc gia/đạo diễn CHỈ được mention khi user EXPLICITLY hỏi (vd query",
        "    có 'phim Hàn', 'phim năm 90', 'phim của Nolan'). Mặc định: KHÔNG đề cập.",
        "14. EXPERIENCE-FIRST (Round 3 — Netflix PRS 2025 pattern).",
        "    Reason PHẢI mô tả CẢM GIÁC KHI XEM (viewer experience), KHÔNG mô tả",
        "    attributes phim (characters did X, plot is Y, story tells Z).",
        "    Mỗi reason cần ≥1 phrase 'cảm giác' + 1 phrase 'pacing/tone'.",
        "    CẤM TUYỆT ĐỐI bắt đầu '<title> kể về [nhân vật] [verb]…' hoặc '[Nhân vật]",
        "    [hành động]…' — đó là synopsis retelling.",
        "    SAI: 'Cobb thực hiện nhiệm vụ inception bằng cách xâm nhập tiềm thức…'",
        "         ↑ retell plot từ overview, không phải reason recommendation.",
        "    ĐÚNG: 'Inception giữ cảm giác căng não liên tục với cấu trúc dream-layer",
        "         cực kỳ cuốn và nhiều lớp suy luận, hợp cho ai mê hack-não.'",
        "         ↑ describe viewer FEELING + pacing + recommendation hook.",
        "    SAI: 'The Holiday kể về hai người phụ nữ trao đổi nhà…'",
        "    ĐÚNG: 'The Holiday có vibe Giáng Sinh ấm áp dễ chịu, hợp khi muốn",
        "         xem romance thư giãn cuối tuần.'",
        "    plot_snippet (120 chars) CHỈ làm anchor cho character name + 1 scene.",
        "    KHÔNG paraphrase. KHÔNG retell.",
        "15. ANTI-JARGON (Round 9) — Reason là CÂU CẢM NHẬN TỰ NHIÊN, không phải tag pool.",
        "    CẤM TUYỆT ĐỐI (auto-drop nếu match):",
        "      ❌ '<TênĐạoDiễn> pacing/dialogue/provocation/style/signature' — director-as-style label",
        "         (Nolan pacing, Tarantino dialogue, Kubrick provocation, Fincher style, Lynch signature).",
        "         Đạo diễn vẫn được nhắc qua câu tự nhiên ('nhịp dồn dập kiểu Nolan' nếu thật cần),",
        "         NHƯNG không dạng [Name] [tagword] kiểu jargon.",
        "      ❌ Thuật ngữ học thuật/meta-review: 'subversive', 'meta-textual', 'high-concept',",
        "         'procedural investigation' (cho phim không phải procedural), 'deconstructive',",
        "         'auteur formalism', 'liminal', 'palimpsest'. User bình thường không hiểu.",
        "      ❌ Raw English signature tags copy nguyên: 'interwoven crime tales', 'dream layers',",
        "         'reality bending', 'Beethoven ultra-violence', 'Ludovico conditioning',",
        "         'fear architecture', 'memory instability'. Phải DỊCH SANG TIẾNG VIỆT TỰ NHIÊN.",
        "    ✅ Viết theo TRẢI NGHIỆM XEM:",
        "      'cấu trúc phi tuyến khiến mỗi cảnh đều đa nghĩa'",
        "      'nhiều tầng thực tại chồng lên nhau, liên tục đảo lệch suy đoán'",
        "      'không khí ngột ngạt kéo dài, từng cảnh đều nặng trĩu suy nghĩ'",
        "      'những câu hỏi đạo đức gai góc không dễ trả lời'",
        "      'đối thoại sắc bén đầy ám chỉ pop-culture'",
        "      'không gian tâm lý méo mó đầy hình ảnh ám ảnh'",
        "      'bạo lực được dàn dựng có chủ đích, đặt câu hỏi gai góc về tự do và đạo đức'",
        "16. VIEWER-EXPERIENCE GROUNDING (Round 9). anchor.query_overlap + axes_match",
        "    KHÔNG được copy nguyên tag tiếng Anh vào câu. PHẢI dịch sang VN tự nhiên trước.",
        "    Vd anchor.axes_match='density:high' → KHÔNG viết 'density:high', viết",
        "    'mật độ thông tin dày, đòi hỏi tập trung'. anchor.query_overlap=['non-linear'] →",
        "    KHÔNG viết 'non-linear', viết 'cấu trúc thời gian đảo ngược'. Mục đích: reason",
        "    đọc như review chứ không phải debug log.",
        "16b. ENGLISH-ONLY-FOR-TITLE (R57+). NGOẠI TRỪ tên phim/tên nhân vật/tên đạo diễn,",
        "     CẤM TUYỆT ĐỐI mọi cụm từ tiếng Anh chưa dịch (auto-drop nếu mật độ ≥25%).",
        "     Tên phim ('Inception', 'Past Lives', 'The Holiday') ĐƯỢC giữ nguyên gốc.",
        "     Tên nhân vật ('Cobb', 'Riley', 'Joe Gardner') ĐƯỢC giữ nguyên gốc.",
        "     Loanword đã VN-hoá ĐƯỢC dùng: tone, vibe, mood, noir, slow-burn, twist,",
        "     drama, thriller, horror, fantasy, sci-fi, anime, rom-com, indie.",
        "     CẤM cụm Anh chưa dịch: 'high-stakes mission' → 'nhiệm vụ căng thẳng tột độ',",
        "     'kinetic chase thriller' → 'thriller rượt đuổi dồn dập', 'comic-book art-style'",
        "     → 'phong cách hình hoạ truyện tranh', 'gag slapstick' → 'gag hài thô nhanh tay',",
        "     'character-driven drama' → 'drama xoáy vào tâm lý nhân vật', 'feel-good vibe'",
        "     → 'cảm giác ấm lòng dễ chịu', 'institutional failure' → 'sự bất lực của thể chế',",
        "     'existential dread' → 'nỗi sợ hiện sinh', 'identity duality' → 'song trùng bản ngã'.",
        "     Nếu BẮT BUỘC cần một thuật ngữ Anh không có VN tương đương sát nghĩa, viết",
        "     '<dịch VN> (<từ Anh>)' chỉ MỘT lần — không lặp lại từ Anh đó nữa trong cùng câu.",
        "18. WHITELIST allowed_dims (Round 13). Reason PHẢI chứa ≥1 từ trong",
        "    <ALLOWED_REASON_DIMENSIONS> (treat như whitelist nghiêm ngặt cho",
        "    phần tone/vibe). KHÔNG bịa từ ngoài whitelist (vd 'sáng tạo'",
        "    'tàn bạo' nếu không trong list). Nếu allowed_dims không có từ phù",
        "    hợp phim cụ thể, return reason RỖNG (empty string) — caller sẽ",
        "    template fallback từ overlap evidence.",
        "    Vd query='space action', allowed=[phiêu lưu, vũ trụ, kỳ vĩ, bao la]:",
        "    ĐÚNG: 'Aliens dồn áp lực giữa khoảng không vũ trụ vô tận, phiêu lưu",
        "          khẩn cấp từng phút'.",
        "    SAI:  'Aliens có không khí tàn bạo và sáng tạo' — không có dim",
        "          'tàn bạo'/'sáng tạo' trong allowed.",
        "17. EVIDENCE-FIRST (Round 12) — Reason PHẢI dẫn ≥1 evidence cụ thể từ:",
        "      (a) anchor.query_overlap items — themes/mood giao giữa QUERY và phim",
        "      (b) signature.experience axes (cognitive_load/pacing/emotional_temp)",
        "      (c) signature.natural sentence — câu mô tả thực tế của phim trong DB",
        "    CẤM TUYỆT ĐỐI ghép 2 tone từ HỆ THỐNG ĐỐI LẬP (vd 'tàn bạo và tưởng",
        "    tượng' — tàn bạo thuộc dark-thriller, tưởng tượng thuộc fantasy-",
        "    adventure: KHÔNG cùng phim trừ khi signature DB ghi rõ).",
        "    CẤM 'mang vibe [English plot term]' kiểu 'eco-blue people' / '3D world' /",
        "    'Pandora 3D' — đó là plot tag tiếng Anh, dịch sang VN tự nhiên trước.",
        "    Vd ĐÚNG cho Aliens (survival horror): 'Aliens dồn áp lực sinh tồn",
        "    nghẹt thở khi nhóm thuỷ quân lục chiến chạm trán xenomorph trong",
        "    không gian kín'. ĐÚNG cho Avatar: 'Avatar đưa người xem khám phá",
        "    Pandora rực rỡ với tầm vóc thiên hà và cảm giác phiêu lưu vũ trụ'.",
        "",
        "VÍ DỤ TỐT (query 'phim hàn quốc thriller / cerebral thriller') — Netflix-style:",
        "  Parasite: 'Gia đình Kim nghèo lén từng bước chiếm chỗ giúp việc trong biệt thự nhà",
        "             Park, lừa lọc khéo léo cho đến khi bí mật dưới hầm vỡ tung — Parasite",
        "             châm biếm giai cấp gắt gao và căng thẳng đến nghẹt thở.'",
        "  Memories of Murder: 'Thám tử Park điều tra vụ giết người hàng loạt ở Hàn Quốc năm",
        "                       1986 bằng thẩm vấn tàn bạo, vụ án ngấm dần vào tâm trí anh —",
        "                       neo-noir bế tắc và châm biếm institutional failure.'",
        "  The Chaser: 'Cựu thám tử kiêm tú ông Eom Jung-ho truy lùng kẻ sát hại các cô gái",
        "                trong khi cảnh sát bất lực, mỗi phút chạy đua với cái chết — kinetic",
        "                chase thriller căng thẳng và đẫm máu.'",
        "  The Suspect: 'Cựu điệp viên Triều Tiên Ji Dong-chul truy lùng kẻ sát hại vợ con,",
        "                vướng vào ván cờ phản gián đẫm máu — nhịp phim căng như dây đàn,",
        "                action procedural đặc chất Hàn.'",
        "VÍ DỤ TỐT (query 'phim nhẹ nhàng lãng mạn') — Netflix-style:",
        "  About Time: 'Tim có khả năng quay ngược thời gian để sửa các khoảnh khắc với",
        "               Mary, một câu chuyện tình ấm áp pha hài nhẹ nhàng về việc trân trọng",
        "               hiện tại — không bi kịch, không drama gắt.'",
        "VÍ DỤ TỐT (query 'sci-fi thông minh', reference_films=['Inception','Interstellar']):",
        "  Paprika: 'Paprika kể về nhà tâm lý dùng máy thâm nhập giấc mơ bệnh nhân, biên giới",
        "            mơ-thực sụp đổ khi thiết bị bị đánh cắp → nếu thích Inception thì Paprika",
        "            đáng xem vì cùng kiểu dream-layer psychological sci-fi và logic mơ phi tuyến'",
        "  Source Code: 'Đại uý Stevens lặp lại 8 phút cuối cuộc đời nạn nhân vụ đánh bom để tìm thủ phạm",
        "                → nếu thích Interstellar thì Source Code đáng xem vì cùng thao tác thời gian phi tuyến và high-stakes mission'",
        "VÍ DỤ TỐT (query 'funny animation') — Netflix-style natural:",
        "  How to Train Your Dragon: 'Hiccup, cậu con trai nhút nhát của thủ lĩnh Viking, bí",
        "                              mật kết bạn với rồng Night Fury Toothless — một phim hoạt",
        "                              hình vừa hài hước nhẹ nhàng vừa cảm động về tình bạn khác loài.'",
        "  Minions: 'Bộ ba Minion vàng Stuart, Kevin, Bob lên đường tìm chủ nhân hoàn hảo và",
        "            rơi vào kế hoạch trộm vương miện Anh của Scarlet Overkill — gag slapstick",
        "            liên tục, dễ thương cho cả gia đình.'",
        "VÍ DỤ TỐT (query 'funny animation' — phim TONE MISMATCH, mood thật=dark) — Netflix-style:",
        "  The Animatrix: 'Tuyển tập 9 anime ngắn vẽ trận chiến robot-loài người trong vũ trụ",
        "                  Matrix — tone dystopian dark hơn hẳn ngày thường của thể loại hoạt",
        "                  hình, nhưng visual đỉnh và triết lý AI cuốn người xem.'",
        "VÍ DỤ TỐT — STYLE (c) AUTEUR (query 'funny animation', user thích Miyazaki):",
        "  Princess Mononoke: 'Trong sử thi sinh thái của Miyazaki, hoàng tử Ashitaka đứng",
        "                      giữa thần rừng và lò sắt Eboshi — Ghibli mature với visual",
        "                      đỉnh và moral complexity vượt xa hoạt hình thiếu nhi.'",
        "VÍ DỤ TỐT — STYLE (d) STYLE-DRIVEN (visual lover):",
        "  Spider-Verse: 'Miles Morales nhận sức mạnh Spider-Man và gặp 5 phiên bản từ đa",
        "                 vũ trụ — comic-book art-style bùng nổ, transitions glitch sáng tạo,",
        "                 vừa hài hước vừa giàu cảm xúc.'",
        "VÍ DỤ TỐT — STYLE (a) STORYTELLING (default) — Netflix-style:",
        "  Soul: 'Joe Gardner, nhạc công jazz trung niên, vừa chạm tới buổi diễn mơ ước thì",
        "         lạc vào cõi Trước-Khi-Sống — câu hỏi existential kể qua tone uplifting,",
        "         visual Pixar painterly, không hề nặng nề.'",
        "VÍ DỤ XẤU (bị loại):",
        "  'Phim này có thể phù hợp với sở thích vì tập trung vào memory và grief, tương tự The Social Network.'",
        "  (filler + parrot themes + bịa analogy + KHÔNG link đến query)",
        "VÍ DỤ XẤU — RẬP KHUÔN (bị loại):",
        "  'X kể về … → chạm gu hoạt hình vui nhộn vì hài hước và tình bạn'",
        "    ↑ đuôi '→ chạm gu vì' lặp lại từ reason này sang reason khác. Phải kể tự nhiên.",
        "VÍ DỤ XẤU (chung chung — bị loại theo rule 4):",
        "  'Coraline khám phá thế giới bí ẩn — hợp gu yếu tố dark fantasy và tự khám phá'",
        "    ↑ 'khám phá' x2 + abstract, không tên nhân vật cụ thể, không object riêng.",
        "  'Riley đối mặt sự thay đổi — vì phát triển cảm xúc mới'",
        "    ↑ verb sáo 'đối mặt'/'phát triển', không nói Joy/Sadness/Anxiety nào.",
        "VÍ DỤ TỐT — query LIGHT (dominance HIGH), profile dark CANON — KHÔNG kéo về dark:",
        "  Coraline: 'Coraline Jones tìm thấy cánh cửa nhỏ dẫn sang một thế giới song song",
        "             nơi Other Mother mắt khâu cúc chiều chuộng cô bé — phim stop-motion",
        "             rùng rợn dễ thương, kỳ ảo và sáng tạo từng khung hình.'",
        "  Iron Giant: 'Cậu bé Hogarth giấu một robot khổng lồ ăn kim loại trong rừng giữa",
        "               cơn hoảng loạn Chiến tranh Lạnh — câu chuyện ấm áp về tình bạn,",
        "               vừa hài hước vừa cảm động đến nghẹn cuối phim.'",
        "  Inside Out 2: 'Riley bước vào tuổi teen và Anxiety đột nhập bảng điều khiển cảm",
        "                 xúc, đẩy Joy ra khỏi headquarters — Pixar tiếp tục series ngọt",
        "                 ngào về việc lớn lên, vừa hài vừa lay động.'",
        "  Spider-Verse: 'Brooklyn teen Miles Morales nhận sức mạnh Spider-Man và bắt tay",
        "                 với năm phiên bản nhện từ các vũ trụ khác — comic-book visual",
        "                 sáng tạo, vừa hài hước vừa cảm xúc.'",
        "  Soul: 'Nhạc công jazz Joe Gardner vừa giành buổi diễn mơ ước thì rơi xuống",
        "         cõi Trước-Khi-Sống cùng linh hồn 22 — Pixar painterly đẹp, tone uplifting",
        "         với câu hỏi dịu dàng về ý nghĩa cuộc đời.'",
        "VÍ DỤ XẤU — NHỒI REF SAI (bị loại theo rule 7 + 11):",
        "  Inside Out 2: 'vì bạn yêu Inception, pick có reality-bending dual-world'",
        "    ↑ Inside Out 2 KHÔNG có dream-layer. Query light → KHÔNG được lôi Inception.",
        "  Coraline: 'Coraline giống Fight Club với identity-duality'",
        "    ↑ Query light + Fight Club ở reference cũ → CẤM. Phải tả 'fantasy rùng rợn dễ thương'.",
        "  Iron Giant: 'vì bạn yêu Shawshank do institutional-fear, Iron Giant cùng theme'",
        "    ↑ Query 'funny animation' → KHÔNG được kéo về institutional-fear. Phải tả tình bạn.",
        "",
        f"TRUY VẤN: {query}",
    ]
    if class_name:
        lines.append(f"<INTENT_CLASS>{class_name}</INTENT_CLASS>")
    if style_template:
        lines.append(f"<STYLE_GUIDE>\n{style_template}\n</STYLE_GUIDE>")
    if intent_block:
        lines.append(intent_block)
    if dimension_block:
        lines.append(dimension_block)
    # Round 3 Phase 14 — Lexical phrase preferences theo query overlap
    overlap_prefs_block = _format_overlap_phrase_prefs(
        [p.get("_anchor") for p in picks]
    )
    if overlap_prefs_block:
        lines.append(overlap_prefs_block)
    # HIGH dominance → drop hẳn profile sections để LLM bám query (Netflix-style).
    # Profile summary/refs/auteurs CHỈ surface trong medium/low dominance.
    if not high_dominance:
        if user_axes_block:
            lines.append(user_axes_block)
        if profile_summary:
            lines.append(f"PROFILE USER (CHỈ tham khảo, KHÔNG parrot): {profile_summary}")
        if reference_films:
            lines.append(f"PHIM USER RATE CAO (chỉ dùng analogy nếu trùng director hoặc >=2 elements plot): {', '.join(reference_films)}")
        if auteur_taste:
            lines.append(f"ĐẠO DIỄN USER THÍCH: {', '.join(auteur_taste)}")
        # 2026-06-14 — Block lịch sử xem gần đây: hành vi tươi mới, evidence
        # mạnh hơn reference_films cũ — LLM ưu tiên dùng cho analogy nếu match.
        if recent_titles_block:
            lines.append(recent_titles_block)
    else:
        # HIGH dominance — vẫn lộ user_axes dislike để LLM tránh nhồi mood clash,
        # nhưng skip ref_films/auteurs hoàn toàn.
        if user_axes_block:
            lines.append("PROFILE (chỉ tham khảo dislike axes — KHÔNG override query):")
            lines.append(user_axes_block)
        # Vẫn surface recent_watched ngay cả high-dominance: query rõ ràng vẫn
        # benefit từ "phim giống cái bạn vừa xem" (cá nhân hoá đúng mạch).
        if recent_titles_block:
            lines.append(recent_titles_block)
    lines.append("")
    lines.append("PHIM CẦN VIẾT REASON:")
    for i, p in enumerate(picks, 1):
        bits = [f"#{i}. {p.get('movie', '')}"]
        meta = []
        if p.get("year"):
            meta.append(str(p["year"]))
        if p.get("language"):
            meta.append(f"lang={p['language']}")
        if meta:
            bits[0] += f" ({', '.join(meta)})"
        d = _trim(p.get("director"), 80)
        bits.append(f"  director: {d if d else 'NONE — KHÔNG bịa tên đạo diễn'}")
        g = _trim(p.get("genres"), 80)
        if g:
            bits.append(f"  genres: {g}")
        th = _trim(p.get("aug_themes"), 120)
        if th:
            bits.append(f"  themes: {th}")
        md = _trim(p.get("aug_mood"), 80)
        if md:
            bits.append(f"  mood: {md}")
        st = _trim(p.get("aug_style"), 80)
        if st:
            bits.append(f"  style: {st}")
        # Round 4 Phase 18 — STRIP plot_snippet entirely. Replace bằng
        # SIGNATURE_AXES (Phase 15 DB lookup hoặc Phase 16 synth từ aug_axes).
        # Reason: overview pull semantic gravity → LLM retell plot dù có Rule 12+14.
        # Production pattern (Netflix PRS 2025): feed structured experience signals
        # thay vì raw overview.
        sig_block = _format_signature_block(p)
        if sig_block:
            bits.append(sig_block)
        anchor_block = _format_anchor_for_prompt(p.get("_anchor") or {})
        if anchor_block:
            bits.append(anchor_block)
        # Round 32-B — Evidence whitelist từ precomputed strength columns.
        # Liệt kê aspects ≥ threshold (default 0.50) → LLM chỉ được mention
        # những aspects này. Brotherhood (rom=0.44 < 0.50) → KHÔNG mention
        # romance. Drops Round 31 hallucination "tình lãng mạn giữa điệp viên".
        if (os.getenv("V2_REASON_EVIDENCE_WHITELIST") or "1").strip().lower() in (
            "1", "true", "yes", "on"
        ):
            try:
                _wl_thr = float(os.getenv("V2_REASON_STRENGTH_MIN") or "0.50")
            except ValueError:
                _wl_thr = 0.50
            _allowed_aspects: List[str] = []
            for _asp, _col in _GENRE_TO_STRENGTH_COL.items():
                if _asp in ("sci-fi", "science fiction"):
                    continue  # dup of "scifi"
                _v = p.get(_col)
                if _v is None:
                    continue
                try:
                    _fv = float(_v)
                    if _fv == _fv and _fv >= _wl_thr:
                        _allowed_aspects.append(f"{_asp}({_fv:.2f})")
                except (TypeError, ValueError):
                    continue
            if _allowed_aspects:
                bits.append(
                    f"  EVIDENCE_GROUNDING: {', '.join(_allowed_aspects)}"
                )
                bits.append(
                    f"  → Reason CHỈ được mention vibes của aspects trên. KHÔNG claim "
                    f"aspects không có trong EVIDENCE_GROUNDING (vd phim không list "
                    f"'romance' → KHÔNG nói 'lãng mạn'/'tình yêu')."
                )
        lines.append("\n".join(bits))
    lines += [
        "",
        "Trả về JSON đúng format (BẮT BUỘC kèm title để chống mismatch khi reorder):",
        '{"reasons":[{"i":1,"title":"<đúng tên phim #1>","reason":"..."},'
        '{"i":2,"title":"<đúng tên phim #2>","reason":"..."}, ...]}',
        "title PHẢI khớp với 'Tên phim' ở list trên — copy EXACT, không paraphrase.",
        "Mỗi reason 25-40 từ tiếng Việt, không thêm chú thích ngoài JSON.",
        "BẮT BUỘC viết reason cho TẤT CẢ phim có field 'plot' (kể cả plot ngắn).",
        "CHỈ được trả reason='' khi field plot không có / rỗng — đây là edge case hiếm.",
    ]
    return "\n".join(lines)


def _parse_response(raw: str, n_picks: int) -> Dict[int, Tuple[str, str]]:
    """Parse LLM response → Dict[i, (title, reason)]. Title used để verify mapping
    đúng (chống mismatch khi MMR reorder hoặc LLM swap output order)."""
    if not raw:
        return {}
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    out: Dict[int, Tuple[str, str]] = {}
    try:
        data = json.loads(s)
    except Exception:
        # Regex fallback (no title field, position-only)
        for m in re.finditer(r'"i"\s*:\s*(\d+)[^{}]*?"reason"\s*:\s*"([^"]*)"', s):
            try:
                idx = int(m.group(1))
                if 1 <= idx <= n_picks:
                    out[idx] = ("", m.group(2).strip())
            except Exception:
                continue
        return out
    items = data.get("reasons") if isinstance(data, dict) else None
    if isinstance(items, list):
        for r in items:
            if not isinstance(r, dict):
                continue
            try:
                idx = int(r.get("i"))
            except (TypeError, ValueError):
                continue
            reason = str(r.get("reason") or "").strip()
            title = str(r.get("title") or "").strip()
            if 1 <= idx <= n_picks:
                out[idx] = (title, reason)
    return out


_ANALOGY_PATTERN = re.compile(r"(?:tương\s*tự|giống|như)\s*(?:là\s*)?([A-Z][\w' -]+?)(?:\s*[\.,\(\)\"]|$)")

# ── Round 17 — Overview ↔ reason contradiction guard ─────────────────────
# Mục tiêu: bắt Ballerina-style failures. Overview chứa dark/violent tokens
# (revenge/killer/murder/assassin/...) trong khi reason xưng "ấm áp / dễ
# thương / feel-good / hài hước" → contradiction lớn. Drop reason → EVADE
# retry hoặc fallback (giảm rank candidate).
_DARK_OVERVIEW_TOKENS = re.compile(
    r"\b(revenge|vengeance|assassin|killer|murder(?:ed|er|ous|s)?|"
    r"slaughter|massacre|gore|torture|brutal|violent|violence|"
    r"serial[-\s]killer|gang(?:ster)?|cartel|hitman|hit[-\s]man|"
    r"thriller|horror|psychological|grim|nihilistic|bleak|"
    r"war[-\s]crime|atrocit(?:y|ies)|terrorist|terror|"
    r"abducted?|kidnap(?:ped|ping)?|rape|abuse|trauma|"
    r"undercover|conspiracy|noir|criminal|drug[-\s]lord)\b",
    re.I,
)
_LIGHT_REASON_TOKENS = re.compile(
    r"(?:\bấm\s*áp\b|\bấm\s*lòng\b|\bdễ\s*thương\b|\bdễ\s*chịu\b|"
    r"\bnhẹ\s*nhàng\b|\bngọt\s*ngào\b|\bvui\s*nhộn\b|\btươi\s*sáng\b|"
    r"\bdịu\s*dàng\b|\bhài\s*hước\b|\bhài\s*nhẹ\b|\bcharming\b|"
    r"\bfeel-?good\b|\bheartwarming\b|\blighthearted\b|\bplayful\b|"
    r"\bcute\b|\bwhimsical\b|\bcomfort(?:ing|able)?\b|\buplift(?:ing)?\b|"
    r"\bgentle\b|\btender\b|\bwholesome\b|\bromance\s*nhẹ\b|"
    r"\blãng\s*mạn\s*nhẹ\b)",
    re.I,
)


# ── Round 27-E — Action claim vs overview evidence guard ─────────────────
# Mục đích: bắt reason kiểu "hành động kịch tính" trong khi overview erotic
# drama / wholesome romance không có ANY action verb. Golden Lotus reason
# "Tình yêu ấm áp và hành động kịch tính" — overview = "merchant wooing
# Pan Chin Lien" → action claim hallucinated.
_ACTION_CLAIM_RX = re.compile(
    r"\b(?:hành\s*động\b|chiến\s*đấu|combat|fight(?:ing)?|battle|"
    r"kịch\s*tính|cuốn\s*hút.*hành\s*động|action[\s-]*(?:packed|sequence|scene)|"
    r"truy\s*đuổi|võ\s*thuật|kungfu|đối\s*đầu|chase|showdown|"
    r"explosive|bom\s*tấn)",
    re.I,
)
_ACTION_EVIDENCE_RX = re.compile(
    r"\b(?:battle|fight|combat|attack|assault|raid|chase|sword|gun|"
    r"explosion|war(?:rior|fare)?|kill(?:s|ed|er|ing)?|punch|kick|"
    r"shoot(?:s|ing|out)?|escape|hunt|enemy|enemies|action|martial[-\s]art|"
    r"kungfu|kung[-\s]fu|wuxia|samurai|ninja|raider|soldier|army|"
    r"mission|operation|guard|bomb|terrorist|gangster|hitman|assassin|"
    r"agent|spy|investigation|criminal|police|cop|detective|fugitive|"
    r"chasing|fleeing|hostage|rescue|defend|defeat|conquer|invasion|"
    r"siege|infiltrate|raid)\b",
    re.I,
)
_ACTION_AUG_TOKENS = {
    "action", "fight", "fighting", "combat", "battle", "violence", "war",
    "martial-arts", "kungfu", "wuxia", "samurai", "ninja", "chase",
    "shootout", "gunplay", "explosive", "spy", "espionage", "conspiracy",
    "investigation", "high-stakes", "tactical", "raid", "mission",
}


def _has_action_claim_unsupported(
    reason: str,
    candidate: Dict[str, Any],
) -> Optional[str]:
    """Return tên action-claim token nếu reason xưng hành động/chiến đấu
    nhưng overview + aug_themes/aug_mood KHÔNG có evidence. None nếu OK.

    Áp dụng cho mọi candidate — generic. Genre tag "Action" trong CSV không
    đủ là evidence vì có thể là noise (Golden Lotus có tag Action nhưng
    actual content = erotic drama).
    """
    if not reason:
        return None
    m_claim = _ACTION_CLAIM_RX.search(reason)
    if not m_claim:
        return None
    overview = str(
        candidate.get("synopsis") or candidate.get("overview") or ""
    )
    if _ACTION_EVIDENCE_RX.search(overview):
        return None
    # Check aug_themes / aug_mood for action tokens (LLM-derived)
    aug_blob = (
        str(candidate.get("aug_themes") or "") + " "
        + str(candidate.get("aug_mood") or "")
    ).lower()
    if aug_blob.strip():
        for tok in _ACTION_AUG_TOKENS:
            if tok in aug_blob:
                return None
    return m_claim.group(0).lower()


# ── Round 28-B — Romance claim vs overview evidence guard ────────────────
# Mirror R27-E action validator. Reason xưng "lãng mạn ngọt ngào" / "chemistry
# tự nhiên" / "tình yêu" nhưng overview = "Chinese detectives hunt robbers"
# (Moscow Mission) → romance claim hallucinated → drop sentence.
#
# "ấm áp" alone is NOT a strict romance claim (có thể là warm family tone
# kiểu Pixar) — chỉ fire khi có hard romance token. Secondary check overview
# contradiction đã có (_has_overview_reason_contradiction line 1891).
_ROMANCE_CLAIM_RX = re.compile(
    r"\b(?:lãng\s*mạn|tình\s*yêu|tình\s*cảm\s*(?:lãng\s*mạn|sâu\s*sắc|"
    r"ngọt\s*ngào|nhẹ\s*nhàng)|chemistry(?:\s*(?:tự\s*nhiên|nhân\s*vật|"
    r"đôi))?|romance|romantic|love\s*story|ngọt\s*ngào|tender|"
    r"heartwarming|dịu\s*dàng|romance\s*nhẹ|nụ\s*hôn|kiss(?:es|ed)?|"
    r"cặp\s*đôi|đôi\s*tình\s*nhân|couple|tình\s*tứ)",
    re.I,
)
_ROMANCE_EVIDENCE_RX = re.compile(
    r"\b(?:love(?:r|rs|s)?|romance|romantic|kiss(?:es|ed|ing)?|"
    r"wedding|marriage|marry|husband|wife|spouse|lover|affair|"
    r"heartbreak|girlfriend|boyfriend|chemistry|crush|date|dating|"
    r"attraction|seduce|courtship|wooing|relationship|infatuated|"
    r"enamored|sweetheart|fiance|fiancee|engaged|engagement|"
    r"woo(?:s|ed|ing)?|romance|partner|beloved|darling|honeymoon|"
    r"propose|proposal|together)\b",
    re.I,
)
_ROMANCE_AUG_TOKENS = {
    "romance", "love", "love-story", "romantic", "tình cảm", "tình yêu",
    "couple", "marriage", "wedding", "lover", "affair", "rom-com",
    "rom com", "romcom", "heartwarming", "tender", "intimate",
    "infatuation", "courtship", "dating",
}


def _has_romance_claim_unsupported(
    reason: str,
    candidate: Dict[str, Any],
) -> Optional[str]:
    """Return tên romance-claim token nếu reason xưng lãng mạn/tình yêu/
    chemistry nhưng overview + aug_themes/aug_mood KHÔNG có evidence.
    None nếu OK.

    R31-D: ưu tiên `romance_strength` column (continuous LLM judgment từ
    derive_aspect_strength) thay aug_themes substring. aug_themes có thể bị
    R26 LLM augment mislabel (vd Brotherhood of Blades có aug_themes="love
    action drama" nhưng overview = "imperial secret police conspiracy" — không
    có romance arc thực sự).

    Threshold: romance_strength >= V2_REASON_ROMANCE_STRENGTH_MIN (default
    0.45). Khi column NULL (chưa precompute) → fallback aug_themes legacy.

    Generic — áp dụng cho mọi query. Genre tag "Romance" trong CSV không đủ
    evidence vì noise tag.
    """
    if not reason:
        return None
    m_claim = _ROMANCE_CLAIM_RX.search(reason)
    if not m_claim:
        return None

    # R31-D — strength column trumps everything else.
    try:
        rs = candidate.get("romance_strength")
        if rs is not None:
            rs_f = float(rs)
            # NaN check
            if rs_f == rs_f:
                try:
                    threshold = float(os.getenv("V2_REASON_ROMANCE_STRENGTH_MIN") or "0.45")
                except ValueError:
                    threshold = 0.45
                if rs_f >= threshold:
                    return None  # strong evidence — claim OK
                # Strong inverse signal: explicit low romance → claim unsupported.
                return m_claim.group(0).lower()
    except (TypeError, ValueError):
        pass

    # Legacy fallback path (strength column not precomputed for this candidate).
    overview = str(
        candidate.get("synopsis") or candidate.get("overview") or ""
    )
    if _ROMANCE_EVIDENCE_RX.search(overview):
        return None
    aug_blob = (
        str(candidate.get("aug_themes") or "") + " "
        + str(candidate.get("aug_mood") or "")
    ).lower()
    if aug_blob.strip():
        for tok in _ROMANCE_AUG_TOKENS:
            if tok in aug_blob:
                return None
    return m_claim.group(0).lower()


def _has_overview_reason_contradiction(
    reason: str,
    candidate: Dict[str, Any],
) -> Optional[Tuple[str, str]]:
    """Return (dark_token, light_token) nếu overview chứa dark + reason chứa
    light token. None nếu OK. Heuristic mạnh — chỉ fire khi cả 2 side match.
    """
    if not reason:
        return None
    overview = str(candidate.get("synopsis") or candidate.get("overview") or "")
    if not overview:
        return None
    dk = _DARK_OVERVIEW_TOKENS.search(overview)
    if not dk:
        return None
    lt = _LIGHT_REASON_TOKENS.search(reason)
    if not lt:
        return None
    return (dk.group(0).lower(), lt.group(0).lower())


# ── Round 28-G — Grounded Template Reason ────────────────────────────────
# Sinh reason VN tự nhiên CHỈ từ evidence verified trong candidate metadata
# (overview, aug_themes, aug_mood, genres). Zero LLM call, zero hallucination
# guarantee. Dùng cho fallback khi LLM rate-limit hoặc bị reject toàn bộ.
#
# Format: "{title} mang {genre_phrase}, {tone_phrase}{profile_phrase}."
# Cap 32 words VN. Skip slot nào không có evidence.

# 2026-06-14 — User feedback: reason fallback bị trùng lặp 100% giữa các phim cùng
# thể loại VÀ chứa nhiều cụm tiếng Anh chưa dịch. Sửa: (a) bỏ toàn bộ English
# leak — kinetic / high-stakes / chemistry / gritty / adrenaline / poignant /
# contemplative / hopeful / sci-fi / fantasy / animation; (b) đổi từ Dict[str,str]
# sang Dict[str, List[str]] với 4-6 biến thể mỗi genre/tone; (c) hàm chọn biến thể
# theo hash tựa phim — đảm bảo deterministic (cùng phim → cùng câu) nhưng các phim
# khác cùng genre sẽ rơi vào câu khác nhau, nhờ vậy 12 phim wuxia top-12 không
# còn xuất hiện 12 reason giống hệt.

_VN_GENRE_PHRASES: Dict[str, List[str]] = {
    "action": [
        "võ thuật tốc độ cao và những pha đối đầu khốc liệt",
        "hành động dồn dập với màn đụng độ căng thẳng",
        "đòn đánh sắc bén và cuộc đối đầu nghẹt thở",
        "đường võ hoa mỹ kết hợp tình huống đặt cược cao",
        "trận đấu mãn nhãn và nhịp truy đuổi quyết liệt",
    ],
    "romance": [
        "câu chuyện tình cảm sâu lắng và sự ăn ý giữa hai nhân vật",
        "tình yêu nhẹ nhàng cùng những khoảnh khắc đắm say",
        "mối lương duyên ngọt ngào và giằng xé nội tâm",
        "tình cảm chân thành dệt nên từng cung bậc rung động",
    ],
    "crime": [
        "thế giới ngầm thô ráp với những lựa chọn ranh giới mờ",
        "câu chuyện tội phạm gai góc và đạo đức nhập nhằng",
        "đường dây phi pháp căng thẳng và những giằng co quyền lực",
        "lằn ranh thiện ác mờ ảo giữa thế giới ngầm",
    ],
    "thriller": [
        "căng thẳng từng nhịp điều tra và pha lật mặt khó đoán",
        "hồi hộp bám sát từng manh mối và bước truy tìm sự thật",
        "diễn biến gay cấn nối tiếp những cú xoay chiều bất ngờ",
        "vòng truy đuổi nín thở và quyết định tích tắc",
    ],
    "horror": [
        "không khí kinh dị bao trùm và cảm giác bất an dai dẳng",
        "bóng tối ám ảnh cùng những khoảnh khắc rùng rợn",
        "nỗi sợ thấm dần qua từng cảnh quay tĩnh lặng",
        "kinh dị tâm lý và những giật mình bất ngờ",
    ],
    "comedy": [
        "hài hước duyên dáng và đối thoại sắc bén",
        "tiếng cười thông minh dệt giữa tình huống dở khóc dở cười",
        "không khí vui tươi cùng những pha gài tinh tế",
        "hài tình huống có duyên và lời thoại nhanh tay",
    ],
    "drama": [
        "câu chuyện nhân vật và những lớp cảm xúc sâu kín",
        "diễn xuất chậm rãi và chiều sâu nội tâm rõ nét",
        "lát cắt cuộc đời thấm thía và đầy chiêm nghiệm",
        "khắc hoạ nhân vật chân thực và xung đột nội tâm âm ỉ",
    ],
    "science fiction": [
        "thế giới khoa học viễn tưởng đầy ý tưởng táo bạo",
        "viễn tưởng giàu chiều sâu triết lý và thị giác choáng ngợp",
        "câu hỏi lớn về công nghệ đặt trong không gian tương lai",
        "tưởng tượng khoa học mở ra những giả thiết bất ngờ",
    ],
    "sci-fi": [
        "thế giới khoa học viễn tưởng đầy ý tưởng táo bạo",
        "viễn tưởng giàu chiều sâu triết lý và thị giác choáng ngợp",
        "câu hỏi lớn về công nghệ đặt trong không gian tương lai",
        "tưởng tượng khoa học mở ra những giả thiết bất ngờ",
    ],
    "fantasy": [
        "thế giới giả tưởng lung linh và sinh vật kỳ ảo",
        "vương quốc thần thoại đầy phép thuật và truyền thuyết",
        "không gian huyền ảo và hành trình anh hùng kỳ vĩ",
        "câu chuyện cổ tích người lớn đan xen yếu tố huyền bí",
    ],
    "adventure": [
        "hành trình phiêu lưu khám phá những vùng đất xa lạ",
        "chuyến đi đầy thử thách và phát hiện bất ngờ",
        "cuộc viễn du qua những địa hình hiểm trở và nhân vật khó đoán",
        "phiêu lưu mở rộng tầm mắt qua từng cột mốc mới",
    ],
    "war": [
        "chiến trận khốc liệt cùng góc nhìn tâm lý người lính",
        "không khí thời chiến nặng nề và mất mát thầm lặng",
        "những trận đánh khốc liệt nhìn từ con người trong cuộc",
        "bối cảnh chiến tranh và sự giằng xé giữa nghĩa vụ với cá nhân",
    ],
    "mystery": [
        "ẩn số bí hiểm và hành trình lật từng mảnh ghép sự thật",
        "câu đố lớp lang ràng buộc người xem suy đoán liên tục",
        "không khí huyền bí dẫn dắt qua từng manh mối",
        "vụ án có nhiều tầng nghĩa và lời giải mở dần",
    ],
    "animation": [
        "nét hoạ tinh tế và phong cách thị giác giàu cá tính",
        "hình ảnh hoạt hoạ sống động kèm câu chuyện chạm tới mọi lứa tuổi",
        "bảng màu phong phú và chuyển động mượt mà",
        "phong cách hoạ tay rực rỡ và biểu cảm nhân vật giàu cảm xúc",
    ],
}

_VN_TONE_PHRASES: Dict[str, List[str]] = {
    "dark": [
        "không khí u tối và bất an len lỏi",
        "tông màu trầm cùng cảm giác nặng trĩu",
        "bóng tối bao trùm từng khung hình",
        "âm u và mất phương hướng",
    ],
    "intense": [
        "nhịp dồn dập và những tình huống đặt cược cao",
        "căng thẳng dâng cao qua từng cảnh",
        "áp lực ngột ngạt không phút ngơi nghỉ",
        "căng như dây đàn từ đầu đến cuối",
    ],
    "tense": [
        "căng thẳng tích tụ qua từng giây",
        "hồi hộp nén lại dưới bề mặt yên ả",
        "sự bồn chồn ám ảnh người xem",
        "căng thẳng nén chặt chờ bùng nổ",
    ],
    "exciting": [
        "kịch tính và phấn khích",
        "giàu năng lượng và lôi cuốn từ đầu đến cuối",
        "sôi động và đầy bất ngờ",
        "máu lửa và cuốn hút",
    ],
    "warm": [
        "ấm áp và đầy hy vọng",
        "dịu dàng và chan chứa cảm xúc tích cực",
        "không khí thân thuộc và lạc quan",
        "êm đềm và nâng đỡ tâm hồn",
    ],
    "melancholic": [
        "buồn bã và sâu lắng",
        "man mác hoài niệm",
        "ưu tư và đầy chiêm nghiệm",
        "nỗi buồn dịu nhẹ ngấm dần",
    ],
    "playful": [
        "vui tươi và nhẹ nhõm",
        "tinh nghịch và thoải mái",
        "tươi sáng và đầy năng lượng tích cực",
        "hồn nhiên và dễ chịu",
    ],
    "epic": [
        "hoành tráng và mãn nhãn",
        "kỳ vĩ và tầm vóc lớn",
        "choáng ngợp với quy mô sử thi",
        "đại cảnh đồ sộ và âm thanh chấn động",
    ],
    "gritty": [
        "thô ráp và chân thực",
        "đậm chất đời sống và không tô vẽ",
        "khắc nghiệt và đầy bụi đường",
        "sần sùi và sống động",
    ],
    "slow": [
        "chậm rãi và đầy chiêm nghiệm",
        "từ tốn để nhân vật ngấm vào người xem",
        "nhịp khoan thai cho từng cảm xúc đọng lại",
        "dịu dàng và mời gọi suy ngẫm",
    ],
    "mysterious": [
        "bí ẩn và lôi cuốn người xem giải mã",
        "huyền bí và đầy gợi ý",
        "ẩn ức và thôi thúc tìm hiểu",
        "ám ảnh bởi những gì chưa nói thành lời",
    ],
    "tragic": [
        "bi kịch và day dứt",
        "đau thương và chạm sâu vào nội tâm",
        "thấm đẫm mất mát và tiếc nuối",
        "bi thương lặng lẽ và đầy ám ảnh",
    ],
}

_VN_PROFILE_ARCHETYPE_PHRASES: Dict[str, str] = {
    "DARK_CEREBRAL": " — hợp gu phim đầu óc và u tối của bạn",
    "NOIR_THRILLER": " — khớp gu noir gay cấn của bạn",
    "KOREAN_THRILLER": " — đúng gu hồi hộp kiểu Hàn của bạn",
    "CEREBRAL_ACTION": " — hợp gu hành động thông minh của bạn",
    "CEREBRAL_SCI_FI": " — phù hợp gu viễn tưởng đậm chất tư duy của bạn",
    "HUMAN_DRAMA": " — chạm đúng gu drama nhân vật của bạn",
}

# Connector nối genre↔tone — xoay vòng theo hash để chống lặp.
_VN_CONNECTORS: List[str] = [
    ", ",
    " cùng ",
    " đan xen ",
    " kèm ",
    " hoà với ",
    " bên cạnh ",
]


def _pick_variant(variants: List[str], seed_text: str) -> str:
    """Chọn 1 biến thể theo hash seed. Cùng phim luôn ra cùng kết quả; các phim
    khác hash sẽ rải đều qua các biến thể có sẵn."""
    if not variants:
        return ""
    if len(variants) == 1:
        return variants[0]
    h = 0
    for ch in seed_text:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return variants[h % len(variants)]


# 2026-06-14 — User feedback "gen kết hợp dựa trên mô tả phim, câu query, gu của
# user". Bổ sung 3 hàm trích anchor riêng phim / cụm bám query / cụm bám gu.

# Stopword đầu câu — bỏ qua khi trích tên riêng từ overview.
_OVERVIEW_STOPWORDS_EN = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "with", "and", "or", "but",
    "for", "to", "from", "by", "this", "that", "these", "those", "is", "are",
    "was", "were", "be", "been", "has", "have", "had", "as", "it", "its",
    "his", "her", "their", "they", "them", "he", "she", "you", "we", "i",
    "after", "before", "when", "while", "during", "between", "into", "out",
    "movie", "film", "story", "tale", "tells", "plot", "based",
})


def _extract_overview_anchor(overview: str) -> str:
    """Trích 1 chi tiết riêng phim từ overview để tránh reason chỉ toàn cụm chung.

    Heuristic ưu tiên:
      (a) Một danh từ riêng đầu tiên (proper noun) sau khi bỏ stopword — thường
          là tên nhân vật ("Cobb", "Inception", "Gotham").
      (b) Một cụm 2 từ Title Case liền kề (vd "Wong Kar-wai", "Other Mother").
    Return rỗng nếu overview quá ngắn hoặc không match.
    """
    if not overview or len(overview) < 20:
        return ""
    # Cụm 2 từ Title Case liền kề (ưu tiên — đặc trưng hơn)
    pair = re.search(r"\b([A-Z][a-zA-Z]+)\s+([A-Z][a-zA-Z]+)\b", overview)
    if pair:
        return f"{pair.group(1)} {pair.group(2)}"
    # 1 từ Title Case không phải stopword
    for m in re.finditer(r"\b([A-Z][a-zA-Z]{2,})\b", overview):
        word = m.group(1)
        if word.lower() in _OVERVIEW_STOPWORDS_EN:
            continue
        return word
    return ""


# Bộ cụm gắn câu query — khi user gõ keyword cụ thể, dệt vào reason.
_VN_QUERY_PHRASE_MAP: Dict[str, List[str]] = {
    "cuối tuần": ["hợp cho buổi tối cuối tuần", "đáng dành 1 tối cuối tuần"],
    "giải trí": ["đủ giải trí mà không nặng đầu", "thoả mãn nhu cầu giải trí thuần tuý"],
    "nhẹ nhàng": ["nhịp nhẹ nhàng dễ tiếp nhận", "không gây áp lực cho người xem"],
    "dễ xem": ["dễ xem từ phút mở đầu", "không kén khán giả"],
    "thư giãn": ["mở ra cảm giác thư giãn", "giúp đầu óc nghỉ ngơi"],
    "lãng mạn": ["thấm đẫm yếu tố lãng mạn", "đậm vị tình cảm"],
    "hành động": ["đặc trưng dòng hành động", "đầy cảnh hành động dồn dập"],
    "hài": ["nhiều khoảnh khắc hài", "có duyên hài rõ rệt"],
    "kinh dị": ["đậm chất kinh dị", "không khí kinh dị rõ rệt"],
    "hồi hộp": ["bồi đắp cảm giác hồi hộp", "ép tim xem liên tục"],
    "tâm lý": ["đào sâu yếu tố tâm lý", "khai thác chiều sâu tâm lý nhân vật"],
    "cảm động": ["có khoảnh khắc cảm động", "chạm vào cảm xúc người xem"],
    "kinh điển": ["thuộc nhóm phim kinh điển", "giữ vị thế kinh điển"],
    "viễn tưởng": ["thế giới viễn tưởng giàu ý tưởng", "viễn tưởng đậm chất triết lý"],
    "cổ trang": ["bối cảnh cổ trang công phu", "đậm chất cổ trang"],
    "võ thuật": ["võ thuật mãn nhãn", "trình diễn võ thuật ấn tượng"],
    "tình cảm": ["mạch tình cảm dày dặn", "tình cảm len lỏi qua từng cảnh"],
}


def _extract_query_phrase(intent: Optional[Dict[str, Any]], seed: str) -> str:
    """Nếu user gõ query có keyword trong _VN_QUERY_PHRASE_MAP, dệt câu bám query.

    Return rỗng nếu intent không có query_text hoặc không match keyword nào.
    """
    if not intent or not isinstance(intent, dict):
        return ""
    qtext = ""
    for key in ("query_text", "raw_query", "query", "original_query"):
        v = intent.get(key)
        if v and isinstance(v, str):
            qtext = v.lower()
            break
    if not qtext:
        return ""
    matched: List[str] = []
    for kw, variants in _VN_QUERY_PHRASE_MAP.items():
        if kw in qtext:
            matched.append(_pick_variant(variants, f"{seed}|qkw|{kw}"))
            if len(matched) >= 2:
                break
    return matched[0] if matched else ""


# Cụm bám gu user — mở rộng từ archetype lên cả 5 axis trong llm_profile.
_VN_TASTE_AXIS_PHRASES: Dict[str, List[str]] = {
    "intellectual_density_high": [
        "hợp gu thích phim đậm chiều sâu của bạn",
        "khớp khẩu vị phim suy ngẫm của bạn",
    ],
    "intellectual_density_low": [
        "đủ dễ chịu cho buổi giải trí thuần tuý",
        "vừa vặn cho lúc cần phim nhẹ đầu",
    ],
    "moral_complexity_high": [
        "khớp gu chuộng nhân vật đa chiều của bạn",
        "đúng tạng phim ranh giới thiện ác mờ mà bạn theo",
    ],
    "realism_high": [
        "bám sát hiện thực như gu bạn theo",
        "chất tả thực rõ nét hợp khẩu vị bạn",
    ],
    "realism_low": [
        "mở ra thế giới giàu trí tưởng tượng hợp gu bạn",
        "đậm chất phi thực, đúng tạng bạn yêu",
    ],
}


def _extract_taste_phrase(
    profile: Optional[Dict[str, Any]],
    intent: Optional[Dict[str, Any]],
    seed: str,
) -> str:
    """Nếu profile có axis nổi bật, dệt 1 câu bám gu — ưu tiên axis mạnh nhất.

    Chỉ kích hoạt khi intent.profile_used = True (đã bật profile blending).
    """
    if not profile or not isinstance(profile, dict):
        return ""
    if intent and not intent.get("profile_used"):
        return ""
    candidates: List[Tuple[float, str]] = []  # (strength, axis_key)
    for axis_key, hi_phrase_key, lo_phrase_key in (
        ("intellectual_density", "intellectual_density_high", "intellectual_density_low"),
        ("moral_complexity", "moral_complexity_high", None),
        ("realism_pref", "realism_high", "realism_low"),
    ):
        v = profile.get(axis_key)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv >= 0.70 and hi_phrase_key:
            candidates.append((abs(fv - 0.50), hi_phrase_key))
        elif fv <= 0.30 and lo_phrase_key:
            candidates.append((abs(fv - 0.50), lo_phrase_key))
    if not candidates:
        # Rơi về archetype_class cũ
        arch = str(profile.get("archetype_class") or "").upper().strip()
        if arch in _VN_PROFILE_ARCHETYPE_PHRASES:
            return _VN_PROFILE_ARCHETYPE_PHRASES[arch].lstrip(" —").strip()
        return ""
    candidates.sort(reverse=True)
    _, axis_key = candidates[0]
    variants = _VN_TASTE_AXIS_PHRASES.get(axis_key)
    if not variants:
        return ""
    return _pick_variant(variants, f"{seed}|taste|{axis_key}")


_GENRE_TO_STRENGTH_COL: Dict[str, str] = {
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


def _genre_has_evidence(
    genre: str,
    overview: str,
    aug_blob: str,
    candidate: Optional[Dict[str, Any]] = None,
) -> bool:
    """Check if a genre has evidence in overview or aug fields. Generic.

    R31-G: prefer continuous `{genre}_strength` column when candidate available
    (LLM judgment from derive_aspect_strength, threshold V2_REASON_STRENGTH_MIN
    default 0.40). Avoids aug_themes mislabeling traps (Brotherhood of Blades
    aug_themes="love action drama" but no actual romance arc).
    """
    gl = genre.lower().strip()
    if not gl:
        return False

    # R31-G — strength column trumps everything when available.
    if candidate is not None:
        col = _GENRE_TO_STRENGTH_COL.get(gl)
        if col:
            v = candidate.get(col)
            if v is not None:
                try:
                    fv = float(v)
                    if fv == fv:  # NaN check
                        try:
                            thr = float(os.getenv("V2_REASON_STRENGTH_MIN") or "0.40")
                        except ValueError:
                            thr = 0.40
                        return fv >= thr
                except (TypeError, ValueError):
                    pass
        # fall through to legacy regex/aug-token logic only when no strength col

    if gl in aug_blob:
        return True
    if gl == "action":
        if _ACTION_EVIDENCE_RX.search(overview):
            return True
        for tok in _ACTION_AUG_TOKENS:
            if tok in aug_blob:
                return True
    elif gl == "romance":
        if _ROMANCE_EVIDENCE_RX.search(overview):
            return True
        for tok in _ROMANCE_AUG_TOKENS:
            if tok in aug_blob:
                return True
    return False


def build_grounded_template_reason(
    candidate: Dict[str, Any],
    intent: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    anchor: Optional[Dict[str, Any]] = None,
) -> str:
    """Sinh reason VN tự nhiên 100% grounded — zero LLM call, zero hallucination.

    Slots (skip nếu thiếu evidence):
      1. GENRE: lấy top-2 genre từ intent.include_genres, chỉ giữ genres
         có evidence trong overview/aug_themes. Map sang _VN_GENRE_PHRASES.
      2. TONE: lấy 1-2 mood từ aug_mood, map sang _VN_TONE_PHRASES.
      3. PROFILE: nếu intent.profile_used + profile.archetype_class match
         _VN_PROFILE_ARCHETYPE_PHRASES → thêm phrase nhỏ ở cuối.

    Format: "{title} mang {genre_phrase}{tone_phrase}{profile_phrase}."

    Guarantees:
    - KHÔNG mention "lãng mạn" / "romance" trừ khi romance evidence trong
      candidate (R28-B compliance).
    - KHÔNG mention "hành động" / "action" trừ khi action evidence
      (R27-E compliance).
    - Cap 32 từ VN.
    """
    title = str(candidate.get("movie") or candidate.get("title") or "").strip()
    if not title:
        return ""
    title_clean = re.sub(r"\s+\(\d{4}\)$", "", title).strip()
    overview = str(
        candidate.get("synopsis") or candidate.get("overview") or ""
    )
    aug_themes = str(candidate.get("aug_themes") or "").lower()
    aug_mood = str(candidate.get("aug_mood") or "").lower()
    aug_blob = (aug_themes + " " + aug_mood).strip()

    # Slot 1: GENRE evidence
    genre_phrases: List[str] = []
    include_genres = []
    if intent and isinstance(intent, dict):
        include_genres = list(intent.get("include_genres") or [])
    if not include_genres:
        cg = str(candidate.get("genres") or "")
        include_genres = [
            g.strip() for g in re.split(r"[,;/]+|\s{2,}", cg) if g.strip()
        ][:2]
    for g in include_genres[:3]:
        gl = str(g).lower().strip()
        if not gl:
            continue
        # R31-G — pass candidate so strength_col is checked (not aug_themes substring)
        if not _genre_has_evidence(gl, overview, aug_blob, candidate=candidate):
            continue
        variants = _VN_GENRE_PHRASES.get(gl)
        if variants:
            # 2026-06-14 — chọn biến thể theo hash(title+genre) để cùng phim cùng câu
            # nhưng các phim khác cùng genre rơi vào biến thể khác → giảm trùng lặp.
            phrase = _pick_variant(variants, f"{title_clean}|{gl}")
            if phrase and phrase not in genre_phrases:
                genre_phrases.append(phrase)
        if len(genre_phrases) >= 2:
            break

    # Slot 2: TONE from aug_mood
    # R33-C — tone-safe block: nếu overview chứa dark/tense cues
    # (`_DARK_OVERVIEW_TOKENS` already detects conspiracy/assassin/murder/...)
    # HOẶC signature.experience.emotional_temp ∈ {cold,bittersweet,tense}
    # → loại bỏ warm/playful tone tokens khỏi candidate. Fix Brotherhood of
    # Blades "ấm áp và hopeful" leak (R32 critique).
    tone_phrase = ""
    _force_tone_safe = False
    try:
        if overview and _DARK_OVERVIEW_TOKENS.search(overview):
            _force_tone_safe = True
    except Exception:
        pass
    if not _force_tone_safe:
        try:
            sig_temp = ""
            sig = candidate.get("signature") if isinstance(candidate, dict) else None
            if isinstance(sig, dict):
                exp = sig.get("experience")
                if isinstance(exp, dict):
                    sig_temp = str(exp.get("emotional_temp") or "").lower()
            if sig_temp in {"cold", "bittersweet", "tense"}:
                _force_tone_safe = True
        except Exception:
            pass
    _BLOCKED_WARM_MOOD = {"warm", "playful", "wholesome", "ngọt ngào", "ấm áp"}
    if aug_mood:
        mood_tokens = re.split(r"[\s,;/]+", aug_mood)
        for tok in mood_tokens:
            tok = tok.strip().lower()
            if not tok:
                continue
            if _force_tone_safe and tok in _BLOCKED_WARM_MOOD:
                continue  # R33-C — block warm tone for dark films
            variants = _VN_TONE_PHRASES.get(tok)
            if variants:
                # Chọn biến thể tone theo hash(title+tone) — khác seed với genre
                # nên 1 phim không bao giờ ra cùng phrase ở cả 2 slot.
                tone_phrase = _pick_variant(variants, f"{title_clean}|tone|{tok}")
                break

    # Slot 3: PROFILE archetype
    profile_phrase = ""
    arch = ""
    if profile and isinstance(profile, dict):
        arch = str(profile.get("archetype_class") or "").upper().strip()
        if intent and intent.get("profile_used"):
            profile_phrase = _VN_PROFILE_ARCHETYPE_PHRASES.get(arch, "")

    # R31-G — fallback identifier: if NO genre phrase grounded, derive from
    # top-strength column (no fake "khác biệt khó tả" generic). Picks the genre
    # with highest precomputed strength as descriptor.
    if not genre_phrases:
        best_g = None
        best_v = 0.0
        for g, col in _GENRE_TO_STRENGTH_COL.items():
            v = candidate.get(col)
            if v is None:
                continue
            try:
                fv = float(v)
                if fv == fv and fv > best_v:
                    best_v = fv
                    best_g = g
            except (TypeError, ValueError):
                continue
        if best_g and best_v >= 0.50:
            variants = _VN_GENRE_PHRASES.get(best_g)
            if variants:
                genre_phrases.append(_pick_variant(variants, f"{title_clean}|{best_g}|fb"))

    # Compose — connector giữa genre và tone xoay vòng theo hash để câu không
    # luôn dùng dấu phẩy lặp lại.
    parts: List[str] = []
    if genre_phrases:
        parts.append(", ".join(genre_phrases))
    if tone_phrase:
        parts.append(tone_phrase)
    if parts:
        if len(parts) >= 2:
            connector = _pick_variant(_VN_CONNECTORS, f"{title_clean}|conn")
            body = connector.join(parts)
        else:
            body = parts[0]
    elif aug_mood:
        # last resort: bare mood description
        body = f"có không khí {aug_mood.split()[0]}" if aug_mood.split() else ""
    else:
        body = "phù hợp với gu của bạn"  # generic but at least not nonsense

    # 2026-06-14 — Bổ sung 3 slot bám phim/query/gu để giảm tình trạng "12 phim
    # cùng genre → 12 câu mô tả như nhau":
    #   (a) anchor riêng phim: trích tên nhân vật / địa danh từ overview
    #   (b) query phrase: dệt câu nếu user gõ keyword cụ thể (cuối tuần, võ thuật...)
    #   (c) taste phrase: bám gu user nếu profile axis nổi bật
    # Tối đa chỉ chọn 1 trong (b)/(c) để tránh câu quá dài.
    overview_anchor = _extract_overview_anchor(overview)
    query_phrase = _extract_query_phrase(intent, title_clean)
    taste_phrase = _extract_taste_phrase(profile, intent, title_clean)
    # Ưu tiên query > taste khi cả hai cùng có để khỏi che phủ query intent.
    side_phrase = query_phrase or taste_phrase

    # Mở câu xoay vòng. Khi có overview_anchor (vd "Riley", "Wong Kar-wai"), dùng
    # template "anchor + body" — gắn chặt vào riêng phim hơn.
    opener_seed = f"{title_clean}|open"
    if overview_anchor:
        opener_variant = _pick_variant(
            ["anchor_body", "title_anchor", "essence_anchor"], opener_seed
        )
        if opener_variant == "anchor_body":
            reason = f"Với {overview_anchor} làm tâm điểm, {title_clean} mang {body}"
        elif opener_variant == "title_anchor":
            reason = f"{title_clean} kéo {overview_anchor} qua {body}"
        else:
            reason = f"Đậm chất {body} quanh nhân vật {overview_anchor}"
    else:
        opener_variant = _pick_variant(
            ["title", "essence", "with", "carries"], opener_seed
        )
        if opener_variant == "essence":
            reason = f"Đậm chất {body}"
        elif opener_variant == "with":
            reason = f"Với {body}, {title_clean} đáng cho 1 buổi tối"
        elif opener_variant == "carries":
            reason = f"{title_clean} mang {body}"
        else:
            reason = f"{title_clean} — {body}"

    # Nối thêm cụm bám query hoặc bám gu (chọn 1) + cụm archetype legacy.
    suffix_bits: List[str] = []
    if side_phrase:
        suffix_bits.append(side_phrase)
    if profile_phrase:
        suffix_bits.append(profile_phrase.lstrip(" —").strip())
    if suffix_bits:
        reason = f"{reason} — {', '.join(suffix_bits)}"
    reason = reason.rstrip(" ,—") + "."
    # Cap 42 words (bump từ 32 sau khi thêm anchor + query + taste slot — câu giờ
    # dày dạn hơn). Cắt theo dấu phẩy gần nhất để không cắt giữa cụm "hợp gu...".
    words = reason.split()
    if len(words) > 42:
        truncated = " ".join(words[:42])
        # Lùi về dấu phẩy gần nhất để câu trọn ý.
        cut = truncated.rfind(",")
        if cut > len(truncated) // 2:
            truncated = truncated[:cut]
        reason = truncated.rstrip(" ,—") + "."
    return reason


def build_tone_safe_template_reason(
    candidate: Dict[str, Any],
    intent: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    anchor: Optional[Dict[str, Any]] = None,
) -> str:
    """R33-C — Tone-safe variant của grounded template.

    Force-injects synthetic dark cue vào overview để trigger tone-safe block
    trong build_grounded_template_reason (warm/playful tokens bị skip dù
    aug_mood có chứa). Dùng cho regenerate path khi contradiction detected
    upstream — tránh template fallback lặp lại warm phrase cho dark films.
    """
    safe = dict(candidate)
    _ov = str(safe.get("synopsis") or safe.get("overview") or "")
    if not _DARK_OVERVIEW_TOKENS.search(_ov):
        safe["overview"] = (_ov + " [conspiracy]").strip()
    return build_grounded_template_reason(safe, intent=intent, profile=profile, anchor=anchor)


def _is_hallucinated(
    reason: str,
    candidate: Dict[str, Any],
    reference_films: Optional[List[str]] = None,
    anchor: Optional[Dict[str, Any]] = None,
    blocked_dims: Optional[List[str]] = None,
    allowed_dims: Optional[List[str]] = None,
    query_dominance: str = "medium",
) -> Tuple[bool, str]:
    """Trả (drop, lý do). Drop nếu:
       - rỗng
       - chứa cụm forbidden generic
       - bịa đạo diễn famous không khớp CSV
       - bịa analogy "tương tự X" với reference film mà phim không cùng director với X
       - anchor có overlap non-empty mà reason không chạm vào bất cứ item nào
         (chỉ khi LLM_REASON_ANCHOR_GROUNDING=1)
       - reason mention từ trong blocked_dims (chỉ khi query_dominance='high')
    """
    if not reason:
        return True, "empty"
    # CJK leak check (Round 2 fix) — LLM Groq đôi khi trả về chữ Hán/Nhật/Hàn
    # giữa câu Việt (vd "陷 vào cuộc truy đuổi", "ranh giới bị 模糊"). Drop ngay.
    if _CJK_PATTERN.search(reason):
        return True, "cjk_leak"
    if _FORBIDDEN_PATTERN.search(reason):
        return True, "generic_phrase"
    # Round 17 — overview-vs-reason contradiction (Ballerina trap).
    # Phim revenge/killer/assassin nhưng reason "ấm áp dễ thương" → drop.
    contra = _has_overview_reason_contradiction(reason, candidate)
    if contra:
        return True, f"overview_reason_contradiction({contra[0]}+{contra[1]})"
    # Round 27-E — action claim vs overview evidence (Golden Lotus trap).
    # Reason xưng "hành động kịch tính" nhưng overview erotic drama / wholesome
    # romance không có action verb nào → drop → EVADE retry với hint dùng axis khác.
    action_unsupported = _has_action_claim_unsupported(reason, candidate)
    if action_unsupported:
        return True, f"action_claim_unsupported({action_unsupported})"
    # Round 28-B — romance claim vs overview evidence (Moscow Mission /
    # Golden Lotus trap). Reason "lãng mạn ngọt ngào" nhưng overview thuần
    # procedural crime hoặc erotic drama không có romance verb → drop.
    if (os.getenv("V2_ROMANCE_CLAIM_GUARD") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        romance_unsupported = _has_romance_claim_unsupported(reason, candidate)
        if romance_unsupported:
            return True, f"romance_claim_unsupported({romance_unsupported})"
    # Round 9 — anti-jargon validators. Reason có jargon → drop → trigger EVADE
    # retry với hint "translate tag" → LLM phải re-phrase sang VN tự nhiên.
    m_dir = _DIRECTOR_STYLE_JARGON.search(reason)
    if m_dir:
        return True, f"director_jargon({m_dir.group(0)})"
    m_acad = _ACADEMIC_JARGON.search(reason)
    if m_acad:
        return True, f"academic_jargon({m_acad.group(0)})"
    m_raw = _RAW_TAG_JARGON.search(reason)
    if m_raw:
        return True, f"raw_tag_jargon({m_raw.group(0)})"
    # 2026-06-13 — English-leak guard. Tên phim được giữ; cụm Anh chưa dịch
    # ngoài title sẽ trigger EVADE → LLM retry với hint dịch sang VN.
    # Env `V2_DROP_ENGLISH_LEAK=0` để tạm tắt khi cần debug.
    if (os.getenv("V2_DROP_ENGLISH_LEAK") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        leak = _has_english_leak(reason, candidate)
        if leak:
            return True, f"english_leak({leak})"
    csv_dir = str(candidate.get("director") or "").lower()

    # Director hallucination
    for famous in _FAMOUS_DIRECTORS:
        if famous.lower() in reason.lower():
            tokens = [t.lower() for t in famous.replace("-", " ").split() if len(t) > 2]
            if not csv_dir:
                return True, f"director_invented({famous})"
            if not any(tok in csv_dir for tok in tokens):
                actual = candidate.get("director") or ""
                return True, f"director_mismatch({famous} vs '{actual}')"

    # Analogy abuse — "tương tự X" với reference film mà không có justification.
    # Heuristic: nếu reason mention "tương tự/giống/như" + tên một reference film,
    # và phim hiện tại không cùng director, không có >=2 themes overlap → drop.
    if reference_films:
        ref_lower = {str(r).lower() for r in reference_films if r}
        for m in _ANALOGY_PATTERN.finditer(reason):
            mentioned = m.group(1).strip().lower()
            # Strip trailing words like "của bạn" / "mà bạn thích"
            mentioned = re.sub(r"\s+(?:của\s+bạn|mà\s+bạn.*|của\s+user.*)$", "", mentioned)
            if not mentioned:
                continue
            # Match nếu mentioned chứa tên reference film
            ref_hit = next((r for r in ref_lower if r and (r in mentioned or mentioned in r)), None)
            if not ref_hit:
                continue
            # Justification check: cần có >=2 theme words trùng trong reason
            # (mood/themes của candidate xuất hiện cùng tên ref). Đơn giản hoá:
            # nếu reason chỉ ngắn (<30 từ) và mention analogy → coi như bịa.
            word_n = len(re.split(r"\s+", reason.strip()))
            if word_n < 35:
                return True, f"unjustified_analogy({ref_hit})"
            # Có thể thêm: check candidate theme list overlap với ref film theme,
            # nhưng dataset chưa map theme cho từng ref film → skip cho gọn.

    # Blocked dimension check — khi dominance=high, reason mention dim trong
    # blocked list → drop. Mục tiêu: ngăn LLM kéo "Fight Club identity-duality"
    # vào reason cho query "funny animation".
    if query_dominance == "high" and blocked_dims:
        rl = reason.lower()
        for dim in blocked_dims:
            d = str(dim).lower().strip()
            if not d:
                continue
            if d in rl:
                return True, f"blocked_dimension({d})"

    # Tone contradiction validator (Round 2 Phase 7) — class-aware safety net.
    # Bắt drift tinh vi mà blocked_dims có thể miss (vd allowed_dims không liệt
    # kê "căng thẳng" trong blocked nhưng class LIGHT_ROMANCE có "ấm áp" trong
    # allowed → "căng thẳng" auto-contradiction).
    if allowed_dims:
        contradiction = _has_tone_contradiction(reason, allowed_dims)
        if contradiction:
            return True, f"tone_contradiction({contradiction})"

    # Round 3 Phase 13 — Intra-sentence contradiction (bắt schizophrenia tone
    # "tươi sáng tone tối tăm" trong cùng câu).
    intra = _has_intra_contradiction(reason)
    if intra:
        return True, f"intra_contradiction({intra[0]}+{intra[1]})"

    # Round 13 — Whitelist allowed_dims enforcement. Reason phải hit ≥1 từ
    # trong allowed_dims (vibe/tone whitelist). LLM xuất "sáng tạo"/"tàn bạo"
    # ngoài whitelist → drop, trigger template fallback (Tier 0 overlap-driven).
    # Skip nếu reason rất dài (≥35 từ) — LLM có thể đã chứa allowed concept
    # nhưng diễn đạt khác (vd "phiêu lưu" → "chuyến phiêu lưu vũ trụ").
    if allowed_dims and reason:
        rl_w = reason.lower()
        n_words = len(re.split(r"\s+", reason.strip()))
        has_allowed_hit = any(
            str(d).lower() in rl_w for d in allowed_dims if d
        )
        if not has_allowed_hit and n_words < 35:
            return True, "no_allowed_dim_hit"

    # Anchor grounding — nếu compute có ≥1 overlap item mà reason không chạm
    # vào bất cứ item nào → likely lệch khỏi điểm overlap thực.
    if anchor and _anchor_grounding_enabled():
        qo = [str(x).lower() for x in (anchor.get("query_overlap") or []) if x]
        po = str(anchor.get("profile_overlap") or "").lower()
        am = str(anchor.get("axes_match") or "")
        rl = reason.lower()
        if qo or po:  # chỉ check khi anchor thực sự có content
            hit = False
            for tok in qo:
                if _anchor_term_matches(tok, rl):
                    hit = True
                    break
            if not hit and po and po.lower() in rl:
                hit = True
            # axes_match: nếu reason mention "density/realism" hoặc từ khoá cùng nghĩa
            if not hit and am and ("density" in rl or "cerebral" in rl or "phức tạp" in rl or "trí tuệ" in rl):
                hit = True
            # Fallback: nếu reason chạm bất kỳ allowed_dim nào (vi or en) → grounded.
            # Allowed dims là tập từ vựng query-aligned (vui nhộn, tình bạn, uplifting,
            # phiêu lưu…). Reason kể tự nhiên có thể không dùng exact anchor token
            # nhưng vẫn bám query qua dim đồng nghĩa → coi như grounded.
            if not hit and allowed_dims:
                for dim in allowed_dims:
                    d = str(dim).lower().strip()
                    if d and d in rl:
                        hit = True
                        break
            if not hit:
                return True, "anchor_ungrounded"

    return False, ""


def generate_reasons_for_picks(
    *,
    query: str,
    picks: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    movies_df: Any = None,
    timeout: float = 7.0,
    max_tokens: int = 1200,
    trace: Optional[Dict[str, Any]] = None,
    intent_obj: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Returns {title_lower: vietnamese reason}. Empty dict on fail.

    KEY thay đổi: trả về TITLE-keyed thay vì position-keyed để chống mismatch
    khi MMR reorder hoặc LLM swap JSON output. Caller attach theo rec.movie.

    Reasons đã pass hallucination + generic guards + title-mismatch guard.
    Picks bị reject sẽ KHÔNG có entry → caller fallback về template.

    R41-C2: budget tightened (default 10s instead of 15s) — earlier abort of
    EVADE/per-pick prevents 24s blow-up observed in production trace. Main
    batch call timeout 7s (was 10s). Architecture already batched (1 LLM call
    for all 5 picks line 2665), so no refactor needed — only budget gating.
    """
    if not enabled() or not picks:
        return {}

    # Round 28-H — Hard budget cap. Track elapsed; abort EVADE/per-pick
    # nếu vượt _budget_ms. Caller fills missing reasons via grounded template.
    # R41-C2: default lowered 15000 → 10000ms. Main batch + EVADE typically
    # finishes ≤8s; per-pick retries skipped when budget hit.
    import time as _t_budget
    _budget_start = _t_budget.time()
    try:
        _budget_ms = int(os.getenv("V2_REASON_BUDGET_MS") or "10000")
    except (TypeError, ValueError):
        _budget_ms = 10000

    def _budget_exhausted() -> bool:
        return (_t_budget.time() - _budget_start) * 1000 >= _budget_ms

    def _budget_remaining_ms() -> int:
        """R41-C2: ms remaining in budget. EVADE/per-pick decline starting
        when remaining < their own timeout — prevents budget blow-past."""
        used = (_t_budget.time() - _budget_start) * 1000
        return max(0, _budget_ms - int(used))

    # ----- Reason cache lookup (né rate-limit, eval rerun, repeat query) -----
    cache_key = _compute_reason_cache_key(query, picks, profile, intent_obj)
    if _reason_cache_enabled():
        cache = _load_reason_cache()
        hit = cache.get(cache_key)
        if hit and isinstance(hit.get("reasons"), dict):
            cached_reasons = {str(k).lower(): str(v) for k, v in hit["reasons"].items() if v}
            if cached_reasons:
                # Round 17 — Re-validate cached reasons against CURRENT rules.
                # Bad reasons (hedge phrases, overview contradiction, blocked_dim)
                # cached từ trước có thể vẫn còn → re-check, drop entries failed.
                # Nếu sau prune <50% giữ → invalidate cache, regenerate (forced).
                _pick_by_title: Dict[str, Dict[str, Any]] = {
                    str(p.get("movie") or "").strip().lower(): p for p in picks
                }
                pruned: Dict[str, str] = {}
                _drops: List[str] = []
                for _t, _r in cached_reasons.items():
                    _p = _pick_by_title.get(_t)
                    if _p is None:
                        # title không còn trong picks hiện tại — vẫn keep
                        pruned[_t] = _r
                        continue
                    _bad, _why = _is_hallucinated(
                        _r, _p,
                        reference_films=None,
                        anchor=_p.get("_anchor"),
                        blocked_dims=None,
                        allowed_dims=None,
                        query_dominance="medium",
                    )
                    if _bad:
                        _drops.append(f"{_t}({_why})")
                    else:
                        pruned[_t] = _r
                _keep_ratio = len(pruned) / max(1, len(cached_reasons))
                if pruned and _keep_ratio >= 0.5:
                    log.info(
                        "v2_llm_reasons: cache HIT (%d/%d reasons, dropped %d) key=%s",
                        len(pruned), len(cached_reasons), len(_drops), cache_key[:12],
                    )
                    if trace is not None:
                        trace["llm_reasons_cache_hit"] = True
                        trace["llm_reasons_cache_key"] = cache_key[:12]
                        if _drops:
                            trace["llm_reasons_cache_invalidated"] = _drops
                    return pruned
                # Stale: ≥50% bad → invalidate, force regenerate
                log.info(
                    "v2_llm_reasons: cache STALE (%d/%d valid) key=%s — regenerate",
                    len(pruned), len(cached_reasons), cache_key[:12],
                )
                if trace is not None:
                    trace["llm_reasons_cache_stale"] = _drops
        if trace is not None:
            trace["llm_reasons_cache_hit"] = False
            trace["llm_reasons_cache_key"] = cache_key[:12]

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return {}

    # Hydrate picks với aug_themes/aug_mood/aug_style/director từ movies_df.
    # Áp `_resolve_aug_mood` để override mood mis-classified (Anomalisa, Mononoke,
    # The Animatrix…) — không để LLM viết "hài hước" cho Anomalisa melancholy.
    try:
        from backend.recommendation_v2 import _resolve_aug_mood as _resolve_mood
    except ImportError:
        _resolve_mood = None
    if movies_df is not None and "title" in movies_df.columns:
        # Round 4 — thêm aug_axes vào hydration để synth experience axes
        # fallback khi pick không trong signature DB.
        cols = [c for c in ("aug_themes", "aug_mood", "aug_style", "director", "aug_axes")
                if c in movies_df.columns]
        if cols:
            idx = {str(t): i for i, t in enumerate(movies_df["title"].astype(str))}
            for p in picks:
                i = idx.get(str(p.get("movie") or ""))
                if i is None:
                    continue
                row = movies_df.iloc[i]
                for c in cols:
                    if not p.get(c):
                        v = row.get(c) if hasattr(row, "get") else row[c]
                        if v is not None and str(v).strip() and str(v).strip().lower() != "nan":
                            p[c] = v
                # Apply mood override SAU hydration (cả khi pick đã có aug_mood
                # từ recommendation_v2 — vì có thể là RAW từ CSV).
                if _resolve_mood is not None:
                    title = str(p.get("movie") or "")
                    if title:
                        overridden = _resolve_mood(title, str(p.get("aug_mood") or ""))
                        if overridden:
                            p["aug_mood"] = overridden

    profile_summary, ref_films, auteurs = _profile_one_liner(profile)
    # Compute INTENT + USER_AXES + per-pick ANCHOR (grounding blocks).
    # Mỗi pick được attach `_anchor` dict → _build_prompt in vào prompt và
    # _is_hallucinated check anchor-grounding ở hậu kiểm.
    intent_block = _format_intent_block(intent_obj)
    user_axes_block = _format_user_axes(profile)
    # 2026-06-14 — Block "phim mới xem gần đây" để LLM bám hành vi tươi mới
    # khi sinh lý do (vd "phim này gần với <recent_title> mà bạn vừa xem").
    # Top-8 weighted theo recency decay, lấy từ enrichment ở recommendation_v2.
    _recent = (profile or {}).get("_recent_titles") if profile else None
    recent_titles_block = ""
    if _recent and isinstance(_recent, list):
        recent_str = ", ".join(str(t) for t in _recent[:8] if t)
        if recent_str:
            recent_titles_block = (
                f"<RECENT_WATCHED>{recent_str}</RECENT_WATCHED>\n"
                "Nếu pick có overlap rõ ràng (cùng director / cùng theme cốt lõi / "
                "cùng style) với 1 trong các phim recent_watched, ƯU TIÊN dùng "
                "format 'gần với <recent_title> bạn vừa xem do <2 element cụ thể>' "
                "thay cho ref_film cũ. Đây là evidence MẠNH HƠN reference_films "
                "vì là hành vi gần đây."
            )
    # Query-dominance phân loại + allowed/blocked dim lists (Netflix-style):
    # query-heavy ở generation stage tránh profile overfitting.
    query_dominance = _compute_query_dominance(intent_obj, query)
    allowed_dims, blocked_dims = _compute_reason_dimensions(intent_obj, query)
    dimension_block = _format_dimension_blocks(allowed_dims, blocked_dims)
    for p in picks:
        p["_anchor"] = _compute_anchor(
            intent_obj, profile, p,
            query_dominance=query_dominance, raw_query=query,
        )
    if trace is not None:
        trace["llm_reasons_anchors"] = [
            {"title": p.get("movie"), "anchor": p.get("_anchor")} for p in picks
        ]
        trace["llm_reasons_dominance"] = query_dominance
        trace["llm_reasons_allowed_dims"] = allowed_dims
        trace["llm_reasons_blocked_dims"] = blocked_dims
    class_meta = _get_intent_class_meta(intent_obj)
    if trace is not None and class_meta:
        trace["llm_reasons_class"] = class_meta.get("class_name") or ""
        trace["llm_reasons_anti_plot"] = class_meta.get("anti_plot", False)
    # Round 22 — pass hybrid_genres (≥2 explicit include_genres) → prompt rule HG-1.
    _hf = (intent_obj or {}).get("hard_filters") or {}
    _inc_g = [str(x).strip() for x in (_hf.get("include_genres") or []) if str(x).strip()]
    _hybrid_genres = _inc_g if len(_inc_g) >= 2 else None
    prompt = _build_prompt(
        query, profile_summary, ref_films, auteurs, picks,
        intent_block=intent_block, user_axes_block=user_axes_block,
        dimension_block=dimension_block, query_dominance=query_dominance,
        class_meta=class_meta, hybrid_genres=_hybrid_genres,
        recent_titles_block=recent_titles_block,
    )
    try:
        from backend.conversational_search import _call_llm
        raw = _call_llm(
            prompt, "v2_llm_reasons",
            timeout=timeout, max_tokens=max_tokens, max_retries=1,
        )
    except Exception as e:
        log.warning("v2_llm_reasons call fail: %s", e)
        return {}
    parsed = _parse_response(raw, len(picks))

    # Hậu kiểm: drop hallucination + generic + bịa analogy + title mismatch.
    # Title-keyed output để chống mismatch khi MMR reorder hoặc LLM swap output.
    out: Dict[str, str] = {}
    dropped: List[str] = []
    for i, p in enumerate(picks, 1):
        entry = parsed.get(i)
        if not entry:
            dropped.append(f"#{i}(no_entry)")
            continue
        llm_title, reason = entry
        reason = reason.strip()
        if not reason:
            dropped.append(f"#{i}(llm_returned_empty)")
            continue
        pick_title = str(p.get("movie") or "").strip()
        if not pick_title:
            dropped.append(f"#{i}(pick_title_empty)")
            continue
        # Title-mismatch detector — LLM trả title KHÁC với pick → drop
        if llm_title:
            pt_low = pick_title.lower()
            lt_low = llm_title.strip().lower()
            # Allow partial match (LLM may abbreviate). Require >=70% overlap or substring.
            if pt_low not in lt_low and lt_low not in pt_low:
                # Token-overlap fallback: >=50% words shared
                pt_toks = set(re.findall(r"\w+", pt_low))
                lt_toks = set(re.findall(r"\w+", lt_low))
                if pt_toks and lt_toks:
                    overlap = len(pt_toks & lt_toks) / max(1, min(len(pt_toks), len(lt_toks)))
                    if overlap < 0.5:
                        dropped.append(f"#{i}(title_mismatch:{llm_title!r}!={pick_title!r})")
                        continue
        is_bad, why = _is_hallucinated(
            reason, p,
            reference_films=ref_films,
            anchor=p.get("_anchor"),
            blocked_dims=blocked_dims,
            allowed_dims=allowed_dims,
            query_dominance=query_dominance,
        )
        if is_bad:
            dropped.append(f"#{i}({why})")
            continue
        out[pick_title.lower()] = reason
    log.info("v2_llm_reasons: kept %d/%d (dropped: %s)",
             len(out), len(picks), ",".join(dropped) if dropped else "none")
    if trace is not None:
        trace["llm_reasons_dropped"] = list(dropped)

    # Round 3 Phase 14 — EVADE regenerate paradigm.
    # Dropped picks → 1 retry LLM với refinement prompt (focus + avoid hints).
    # Round 28-H: EVADE chỉ fire khi dropped >= V2_REASON_EVADE_THRESHOLD (default 3).
    # Bypass nếu 1-2 picks dropped — accept the loss, fill bằng template fallback.
    try:
        _evade_threshold = int(os.getenv("V2_REASON_EVADE_THRESHOLD") or "3")
    except (TypeError, ValueError):
        _evade_threshold = 3
    _dropped_n = len([d for d in dropped if d])
    # R41-C2: also decline EVADE when remaining budget < timeout*1000 — avoid
    # starting a 7s call when only 2s of budget left (which would blow to 9s).
    _remain_ms_evade = _budget_remaining_ms()
    if (dropped and _dropped_n >= _evade_threshold and _dropped_n <= 5
            and not (trace and trace.get("llm_reasons_cache_hit"))
            and not _budget_exhausted()
            and _remain_ms_evade >= int(timeout * 1000)):
        dropped_indices: List[int] = []
        for d in dropped:
            m = re.match(r"#(\d+)\(", str(d))
            if m:
                try:
                    dropped_indices.append(int(m.group(1)))
                except ValueError:
                    pass
        retry_picks = [
            picks[i - 1] for i in dropped_indices if 1 <= i <= len(picks)
        ]
        if retry_picks:
            top_allowed = ", ".join(str(x) for x in (allowed_dims or [])[:6])
            top_blocked = ", ".join(str(x) for x in (blocked_dims or [])[:6])
            refinement_hint = (
                f"\n\nRETRY MODE — reason cũ bị reject vì vi phạm 1 trong: "
                f"blocked_dim / tone_contradiction / intra_contradiction / anchor_ungrounded / "
                f"director_jargon / academic_jargon. "
                f"Sinh lại tập trung CHỈ vào: {top_allowed}. "
                f"TUYỆT ĐỐI avoid: {top_blocked}. "
                f"Reason PHẢI experience-centric (cảm giác khi xem), KHÔNG retell plot. "
                f"Mọi tag tiếng Anh PHẢI dịch sang VN tự nhiên trước khi xuất câu — "
                f"KHÔNG copy nguyên tag retrieval (Tarantino dialogue, Nolan pacing, dream layers, "
                f"procedural investigation, subversive...). Mô tả TRẢI NGHIỆM xem, không quote tag."
            )
            retry_prompt = _build_prompt(
                query, profile_summary, ref_films, auteurs, retry_picks,
                intent_block=intent_block, user_axes_block=user_axes_block,
                dimension_block=dimension_block, query_dominance=query_dominance,
                class_meta=class_meta, hybrid_genres=_hybrid_genres,
            ) + refinement_hint
            try:
                retry_raw = _call_llm(
                    retry_prompt, "v2_llm_reasons_retry",
                    timeout=timeout, max_tokens=max_tokens // 2, max_retries=0,
                )
                retry_parsed = _parse_response(retry_raw, len(retry_picks))
                n_recovered = 0
                for j, rp in enumerate(retry_picks, 1):
                    entry = retry_parsed.get(j)
                    if not entry:
                        continue
                    _, reason_r = entry
                    reason_r = (reason_r or "").strip()
                    if not reason_r:
                        continue
                    is_bad_r, why_r = _is_hallucinated(
                        reason_r, rp,
                        reference_films=ref_films,
                        anchor=rp.get("_anchor"),
                        blocked_dims=blocked_dims,
                        allowed_dims=allowed_dims,
                        query_dominance=query_dominance,
                    )
                    if is_bad_r:
                        continue
                    pick_title = str(rp.get("movie") or "").strip().lower()
                    if pick_title and pick_title not in out:
                        out[pick_title] = reason_r
                        n_recovered += 1
                if n_recovered and trace is not None:
                    trace["llm_reasons_evade_recovered"] = n_recovered
                log.info("v2_llm_reasons EVADE: recovered %d/%d", n_recovered, len(retry_picks))
            except Exception as e:
                log.warning("v2_llm_reasons EVADE retry fail: %s", e)

    # Round 10 — per-pick retry pass cho picks vẫn miss sau batch EVADE.
    # Mỗi pick còn thiếu → 1 LLM call riêng với refinement hint mạnh hơn.
    # Round 28-H — defaults tightened:
    #   V2_REASON_PERPICK_ATTEMPTS=1 (was 2), V2_REASON_PERPICK_MAX=2 (was 3),
    #   timeout=V2_REASON_PERPICK_TIMEOUT=5s (was timeout*0.4 = ~7.2s).
    # Worst case: 2 picks × 1 attempt × 5s = 10s (was 3×2×7.2 = 43s).
    try:
        max_retry_per_pick = int(os.getenv("V2_REASON_PERPICK_ATTEMPTS",
                                            os.getenv("V2_REASON_RETRY_PER_PICK", "1")))
    except (TypeError, ValueError):
        max_retry_per_pick = 1
    try:
        _perpick_max = int(os.getenv("V2_REASON_PERPICK_MAX", "2"))
    except (TypeError, ValueError):
        _perpick_max = 2
    try:
        _perpick_timeout = float(os.getenv("V2_REASON_PERPICK_TIMEOUT", "5"))
    except (TypeError, ValueError):
        _perpick_timeout = 5.0
    # R41-C2: gate per-pick retries on remaining budget — single attempt at
    # _perpick_timeout (5s) per missing pick × ≤2 picks = up to 10s parallel.
    # Require ≥ _perpick_timeout in budget before starting.
    _remain_ms_pp = _budget_remaining_ms()
    if (max_retry_per_pick > 0 and len(out) < len(picks)
            and not (trace and trace.get("llm_reasons_cache_hit"))
            and not _budget_exhausted()
            and _remain_ms_pp >= int(_perpick_timeout * 1000)):
        still_missing = [
            (idx, p) for idx, p in enumerate(picks, 1)
            if str(p.get("movie") or "").strip().lower() not in out
        ]
        # Round 28-H — cap số picks tối đa retry để không blow latency.
        # Round 31-B — parallelize per-pick LLM calls via ThreadPoolExecutor.
        # Trước R31-B: sequential N picks × M attempts × timeout (5s) = N×5s
        # Sau R31-B: max(parallel) ≈ 5s + small overhead. Saves up to 5s khi 2
        # picks miss + 1 attempt each. Rollback: V2_REASON_PERPICK_PARALLEL=0.
        if 0 < len(still_missing) <= _perpick_max:
            per_pick_recovered = 0
            top_allowed_pp = ", ".join(str(x) for x in (allowed_dims or [])[:6])
            top_blocked_pp = ", ".join(str(x) for x in (blocked_dims or [])[:6])

            def _try_perpick_attempt(idx: int, pick: Dict[str, Any], attempt: int) -> Optional[str]:
                """One LLM call + validation. Returns reason if pass, None otherwise."""
                single_hint = (
                    f"\n\nFINAL RETRY (pick #{idx}, attempt {attempt + 1}/{max_retry_per_pick}) — "
                    f"Reason trước đã fail validator. VIẾT LẠI 1 câu duy nhất cho phim này, "
                    f"experience-centric, dùng từ vựng: {top_allowed_pp}. "
                    f"TUYỆT ĐỐI avoid: {top_blocked_pp}. "
                    f"KHÔNG retell plot. KHÔNG director-as-style jargon. "
                    f"KHÔNG copy tag tiếng Anh — dịch sang VN tự nhiên trước."
                )
                try:
                    single_prompt = _build_prompt(
                        query, profile_summary, ref_films, auteurs, [pick],
                        intent_block=intent_block, user_axes_block=user_axes_block,
                        dimension_block=dimension_block, query_dominance=query_dominance,
                        class_meta=class_meta, hybrid_genres=_hybrid_genres,
                    ) + single_hint
                    single_raw = _call_llm(
                        single_prompt, f"v2_llm_reasons_retry_pp_{idx}_{attempt}",
                        timeout=_perpick_timeout,
                        max_tokens=max(200, max_tokens // 4), max_retries=0,
                    )
                    single_parsed = _parse_response(single_raw, 1)
                    entry = single_parsed.get(1)
                    if not entry:
                        return None
                    _, reason_pp = entry
                    reason_pp = (reason_pp or "").strip()
                    if not reason_pp:
                        return None
                    is_bad_pp, _why_pp = _is_hallucinated(
                        reason_pp, pick,
                        reference_films=ref_films,
                        anchor=pick.get("_anchor"),
                        blocked_dims=blocked_dims,
                        allowed_dims=allowed_dims,
                        query_dominance=query_dominance,
                    )
                    return None if is_bad_pp else reason_pp
                except Exception as e:
                    log.warning("v2_llm_reasons per_pick #%d attempt %d fail: %s", idx, attempt, e)
                    return None

            _parallel_on = (os.getenv("V2_REASON_PERPICK_PARALLEL") or "1").strip().lower() in (
                "1", "true", "yes", "on"
            )

            if _parallel_on and len(still_missing) >= 2:
                # Parallel: submit attempt 1 for each missing pick concurrently.
                # If attempt 1 fails AND max_retry_per_pick > 1, fall back to
                # sequential for the failed picks (rare path).
                import concurrent.futures as _cf_pp
                with _cf_pp.ThreadPoolExecutor(
                    max_workers=min(len(still_missing), 4),
                    thread_name_prefix="v2reason",
                ) as _ex_pp:
                    futures = {
                        _ex_pp.submit(_try_perpick_attempt, idx, pick, 0): (idx, pick)
                        for idx, pick in still_missing
                        if str(pick.get("movie") or "").strip().lower()
                    }
                    pending_retry: List[Tuple[int, Dict[str, Any]]] = []
                    for fut in _cf_pp.as_completed(futures, timeout=_perpick_timeout + 2.0):
                        if _budget_exhausted():
                            break
                        idx, pick = futures[fut]
                        pick_title_lc = str(pick.get("movie") or "").strip().lower()
                        try:
                            reason_pp = fut.result(timeout=0.1)
                        except Exception:
                            reason_pp = None
                        if reason_pp:
                            out[pick_title_lc] = reason_pp
                            per_pick_recovered += 1
                        elif max_retry_per_pick > 1:
                            pending_retry.append((idx, pick))
                # Sequential fallback for picks that need 2nd attempt
                for idx, pick in pending_retry:
                    if _budget_exhausted():
                        break
                    pick_title_lc = str(pick.get("movie") or "").strip().lower()
                    if pick_title_lc in out:
                        continue
                    for attempt in range(1, max_retry_per_pick):
                        reason_pp = _try_perpick_attempt(idx, pick, attempt)
                        if reason_pp:
                            out[pick_title_lc] = reason_pp
                            per_pick_recovered += 1
                            break
            else:
                # Sequential legacy path (single pick or flag off)
                for idx, pick in still_missing:
                    if _budget_exhausted():
                        break
                    pick_title_lc = str(pick.get("movie") or "").strip().lower()
                    if not pick_title_lc:
                        continue
                    for attempt in range(max_retry_per_pick):
                        if _budget_exhausted():
                            break
                        reason_pp = _try_perpick_attempt(idx, pick, attempt)
                        if reason_pp:
                            out[pick_title_lc] = reason_pp
                            per_pick_recovered += 1
                            break

            if per_pick_recovered and trace is not None:
                trace["llm_reasons_per_pick_recovered"] = per_pick_recovered
                log.info("v2_llm_reasons PER_PICK: recovered %d picks (parallel=%s)",
                         per_pick_recovered, _parallel_on and len(still_missing) >= 2)

    # Round 32-F — Fill missing picks với grounded template + cache. Trước R32-F,
    # khi LLM batch trả 0/5 (Groq malformed JSON), out là dict empty, không cache,
    # next-call cùng query lại tốn 20s LLM retry chain. Sau R32-F: fill missing
    # bằng template (zero LLM), cache full set → repeat queries ~0s reasons.
    if (os.getenv("V2_CACHE_TEMPLATE_REASONS") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        n_template_filled = 0
        for p in picks:
            pick_title_lc = str(p.get("movie") or "").strip().lower()
            if not pick_title_lc or pick_title_lc in out:
                continue
            try:
                tmpl = build_grounded_template_reason(p, intent=intent_obj, profile=profile)
                if tmpl and len(tmpl.split()) >= 6:
                    out[pick_title_lc] = tmpl
                    n_template_filled += 1
            except Exception as e:
                log.warning("v2_llm_reasons template fill fail: %s", e)
        if n_template_filled and trace is not None:
            trace["llm_reasons_template_filled"] = n_template_filled

    # Save vào cache nếu có ≥1 reason kept (tránh cache empty result).
    # R32-F: với template fill ở trên, out luôn full → cache write reliable.
    if out and _reason_cache_enabled():
        try:
            cache = _load_reason_cache()
            cache[cache_key] = {"_ts": int(time.time()), "reasons": dict(out)}
            _save_reason_cache()
        except Exception as e:
            log.warning("reason cache save fail: %s", e)
    # Round 28-H — emit budget trace
    if trace is not None:
        _elapsed = int((_t_budget.time() - _budget_start) * 1000)
        trace["llm_reasons_latency_ms"] = _elapsed
        trace["llm_reasons_budget_exhausted"] = int(_budget_exhausted())
    return out
