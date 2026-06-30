from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


def _uniq_strs(values: List[Any], limit: int = 12) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in values:
        s = str(x or "").strip()
        if not s:
            continue
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def parse_refinement_text(text: Optional[str]) -> Dict[str, Any]:
    s = str(text or "").strip()
    if not s:
        return {}
    lower = s.lower()
    controls: Dict[str, Any] = {}
    prefer_tones: List[str] = []
    avoid_tones: List[str] = []
    prefer_genres: List[str] = []
    exclude_genres: List[str] = []
    include_cast: List[str] = []
    include_directors: List[str] = []

    if any(x in lower for x in ("ít bạo lực", "less violent", "không bạo lực", "avoid violence")):
        controls["avoid_violence"] = True
        avoid_tones.append("dark")
    if any(x in lower for x in ("không kinh dị", "no horror", "avoid horror", "ít kinh dị")):
        controls["avoid_horror"] = True
        exclude_genres.append("Horror")
        avoid_tones.append("horror")
    if any(x in lower for x in ("romantic", "lãng mạn", "tình cảm")):
        prefer_tones.append("romantic")
    if any(x in lower for x in ("light", "nhẹ nhàng", "chill", "vui vẻ", "classy", "duyên dáng", "charming")):
        prefer_tones.append("light")
    if any(x in lower for x in ("serious", "nghiêm túc", "nặng đô")):
        prefer_tones.append("serious")
    if any(x in lower for x in ("slapstick", "goofy", "nhảm")):
        avoid_tones.append("slapstick")

    genre_map = {
        "action": "Action",
        "hành động": "Action",
        "comedy": "Comedy",
        "hài": "Comedy",
        "crime": "Crime",
        "trinh thám": "Crime",
        "romance": "Romance",
        "romantic": "Romance",
        "tình cảm": "Romance",
        "drama": "Drama",
        "tâm lý": "Drama",
        "thriller": "Thriller",
        "giật gân": "Thriller",
    }
    for raw, norm in genre_map.items():
        if f"không {raw}" in lower or f"no {raw}" in lower or f"avoid {raw}" in lower:
            exclude_genres.append(norm)
        elif raw in lower:
            prefer_genres.append(norm)

    if any(x in lower for x in ("mới hơn", "newer", "recent", "hiện đại", "không quá cũ")):
        controls["prefer_newer"] = True
        controls["min_year"] = 1990
    m_after = re.search(r"(?:sau|after)\s*(19\d{2}|20\d{2})", lower)
    if m_after:
        controls["min_year"] = int(m_after.group(1))
    m_before = re.search(r"(?:trước|before)\s*(19\d{2}|20\d{2})", lower)
    if m_before:
        controls["max_year"] = int(m_before.group(1))

    for pat in (
        r"(?:có|with|starring)\s+([A-Z][A-Za-z' .-]{2,40})",
        r"(?:diễn viên|actor|actress)\s+([A-Z][A-Za-z' .-]{2,40})",
    ):
        for mm in re.finditer(pat, s):
            include_cast.append(mm.group(1).strip())
    for pat in (
        r"(?:đạo diễn|director)\s+([A-Z][A-Za-z' .-]{2,40})",
    ):
        for mm in re.finditer(pat, s):
            include_directors.append(mm.group(1).strip())

    if prefer_tones:
        controls["prefer_tones"] = _uniq_strs(prefer_tones)
    if avoid_tones:
        controls["avoid_tones"] = _uniq_strs(avoid_tones)
    if prefer_genres:
        controls["prefer_genres"] = _uniq_strs(prefer_genres)
    if exclude_genres:
        controls["exclude_genres"] = _uniq_strs(exclude_genres)
    if include_cast:
        controls["include_cast"] = _uniq_strs(include_cast)
    if include_directors:
        controls["include_directors"] = _uniq_strs(include_directors)
    return controls


def merge_controls(*parts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    list_keys = {
        "prefer_tones",
        "avoid_tones",
        "prefer_genres",
        "exclude_genres",
        "include_cast",
        "include_directors",
    }
    for p in parts:
        if not isinstance(p, dict):
            continue
        for k, v in p.items():
            if v is None:
                continue
            if k in list_keys and isinstance(v, list):
                out[k] = _uniq_strs(list(out.get(k) or []) + list(v))
            else:
                out[k] = v
    return out
