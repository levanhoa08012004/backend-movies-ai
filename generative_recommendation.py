"""
Gợi ý kiểu Generative LLM (RAG): chỉ chọn phim từ danh sách ứng viên đã truy vấn,
tránh bịa tên phim. Thứ tự gọi model: OpenAI (nếu có key) → Ollama (OLLAMA_MODEL) → HF cục bộ.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

_LOG_LLM_RAW_MAX = 1600


def _norm_title(s: str) -> str:
    return unicodedata.normalize("NFC", str(s).strip()).lower()


def _parse_json_from_text(raw: str) -> Optional[Dict[str, Any]]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _match_movie_title(choice_title: str, allowed: List[str]) -> Optional[str]:
    """Khớp tiêu đề LLM với ứng viên (exact/contains/fuzzy)."""
    if not choice_title or not allowed:
        return None
    c = _norm_title(choice_title)
    for t in allowed:
        if _norm_title(t) == c:
            return t
    for t in allowed:
        tl = _norm_title(t)
        if c in tl or tl in c:
            return t
    best_score = 0.0
    best_title: Optional[str] = None
    for t in allowed:
        score = SequenceMatcher(None, c, _norm_title(t)).ratio()
        if score > best_score:
            best_score = score
            best_title = t
    if best_score >= 0.82:
        return best_title
    return None


def _build_rich_candidates(
    candidates: List[Dict],
    max_synopsis: Optional[int] = None,
    max_items: Optional[int] = None,
) -> List[Dict]:
    """Nén candidates JSON cho prompt LLM.

    Env tunable (cho phép thắt prompt khi nhà cung cấp LLM giới hạn TPM):
      GEN_PROMPT_MAX_CANDIDATES (default 30) — nhỏ hơn 55 cũ để tiết kiệm tokens.
      GEN_PROMPT_SYNOPSIS_LEN  (default 160) — nhỏ hơn 280 cũ.
      GEN_PROMPT_CAST_LEN      (default 60).
      GEN_PROMPT_KEYWORDS_LEN  (default 80).
    """
    if max_items is None:
        try:
            max_items = int((os.getenv("GEN_PROMPT_MAX_CANDIDATES") or "30").strip() or 30)
        except ValueError:
            max_items = 30
    max_items = max(8, min(60, max_items))
    if max_synopsis is None:
        try:
            max_synopsis = int((os.getenv("GEN_PROMPT_SYNOPSIS_LEN") or "160").strip() or 160)
        except ValueError:
            max_synopsis = 160
    try:
        cast_len = int((os.getenv("GEN_PROMPT_CAST_LEN") or "60").strip() or 60)
    except ValueError:
        cast_len = 60
    try:
        kw_len = int((os.getenv("GEN_PROMPT_KEYWORDS_LEN") or "80").strip() or 80)
    except ValueError:
        kw_len = 80
    out = []
    for item in candidates[:max_items]:
        syn = str(item.get("synopsis") or "")
        if len(syn) > max_synopsis:
            syn = syn[: max_synopsis - 1] + "…"
        meta = item.get("item_metadata") if isinstance(item.get("item_metadata"), dict) else {}
        row = {
            "movie": item.get("movie"),
            "year": item.get("year"),
            "language": item.get("language"),
            "score": item.get("score"),
            "ranking_score": item.get("ranking_score"),
            "behavior_boost": item.get("behavior_boost"),
            "intent_alignment": item.get("intent_alignment"),
            "synopsis_excerpt": syn,
        }
        if meta:
            row["genres"] = meta.get("genres", "")
            row["director"] = meta.get("director", "")
            if cast_len > 0:
                row["cast_excerpt"] = (str(meta.get("cast", "") or ""))[:cast_len]
            if kw_len > 0:
                row["keywords_excerpt"] = (str(meta.get("keywords", "") or ""))[:kw_len]
        out.append(row)
    return out


def _generative_prompt_legacy(user_context: str, rich_candidates: List[Dict], top_k: int) -> str:
    return f"""Bạn là trợ lý gợi ý phim (generative trên ứng viên đã retrieve — chỉ dùng danh sách dưới đây và metadata kèm, không kho tài liệu ngoài index phim).

Nhiệm vụ:
1) Đọc ngữ cảnh người dùng và danh sách ỨNG VIÊN (chỉ được chọn từ đây, không thêm phim ngoài danh sách).
2) Viết "taste_summary": 1–2 câu tiếng Việt, tóm tắt gu / nhu cầu xem phim của họ.
3) Chọn đúng {top_k} phim phù hợp nhất, sắp từ phù hợp nhất trước.
4) Mỗi phim: "reason" tiếng Việt ngắn (tối đa 30 từ), giải thích vì sao hợp với họ.

Trả về DUY NHẤT một JSON hợp lệ (không markdown), dạng:
{{"taste_summary": "...", "recommendations": [{{"movie": "<đúng tiêu đề trong ứng viên>", "reason": "..."}}]}}

Ngữ cảnh người dùng (JSON):
{user_context}

Ứng viên (JSON):
{json.dumps(rich_candidates, ensure_ascii=False)}
"""


def _generative_prompt_personalized(
    user_context_dict: Dict[str, Any],
    rich_candidates: List[Dict],
    top_k: int,
) -> str:
    try:
        from backend.personalization_engine import AdaptivePromptBuilder
    except ImportError:
        from personalization_engine import AdaptivePromptBuilder
    return AdaptivePromptBuilder().build(user_context_dict, rich_candidates, top_k)


def _message_content_to_text(msg: Dict[str, Any]) -> str:
    """Một số API trả content string hoặc list[{type,text}]."""
    c = msg.get("content")
    if c is None:
        return ""
    if isinstance(c, str):
        return c.strip()
    if isinstance(c, list):
        parts: List[str] = []
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text" and p.get("text"):
                parts.append(str(p["text"]))
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "".join(parts).strip()
    return str(c).strip()


def _openai_chat_completion(
    prompt: str,
    *,
    api_key: str,
    base_url: str,
    model: str,
    timeout: Optional[float] = None,
    max_tokens: Optional[int] = None,
    force_json_object: bool = False,
    log_tag: str = "openai_chat",
    max_retries: Optional[int] = None,
) -> str:
    if timeout is None:
        try:
            timeout = float((os.getenv("OPENAI_TIMEOUT") or "120").strip() or 120)
        except ValueError:
            timeout = 120.0
    if max_retries is None:
        try:
            max_retries = int((os.getenv("OPENAI_MAX_RETRIES") or "2").strip() or 2)
        except ValueError:
            max_retries = 2
    url = base_url.rstrip("/") + "/chat/completions"
    # R37-E — Multi-key Groq rotation. Khi GROQ_API_KEYS (plural) set, use pool
    # round-robin; key được track cooldown khi gặp 429. Single-key fallback OK.
    _use_groq_pool = (
        ("groq" in base_url.lower())
        and ((os.getenv("GROQ_API_KEYS") or "").strip() != "")
    )
    if _use_groq_pool:
        try:
            from backend import groq_key_pool as _gkp
            _pooled = _gkp.get_active_key(fallback=api_key)
            if _pooled:
                api_key = _pooled
        except Exception:
            pass
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        temperature = float((os.getenv("GEN_LLM_TEMPERATURE") or "0.55").strip() or 0.55)
    except ValueError:
        temperature = 0.55
    base_body: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You output only valid JSON as requested. Movie titles must match the candidate list exactly. "
                    "Each 'reason' MUST be distinct and reference specific concrete details of THAT movie "
                    "(characters, setting, theme, year) — never copy-paste the same sentence across movies."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": max(0.0, min(1.2, temperature)),
    }
    if max_tokens is not None:
        base_body["max_tokens"] = max_tokens

    # Mặc định tắt: Groq/một số endpoint trả content rỗng khi ép json_object — có retry bật json trước nếu bạn set =1.
    want_json = force_json_object or (
        (os.getenv("LLM_RESPONSE_JSON_OBJECT") or "0").strip().lower()
        in ("1", "true", "yes", "on")
    )

    def _one_call(with_json_object: bool) -> str:
        body = dict(base_body)
        if with_json_object:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(max(1, max_retries + 1)):
            try:
                with httpx.Client(timeout=timeout) as client:
                    r = client.post(url, headers=headers, json=body)
                    try:
                        r.raise_for_status()
                    except httpx.HTTPStatusError:
                        if r.status_code == 429:
                            txt = (r.text or "").replace("\n", " ")
                            m = re.search(r"Please try again in ([0-9]+(?:\.[0-9]+)?)s", txt)
                            wait_sec = float(m.group(1)) if m else (2.0 ** attempt * 3.0)
                            wait_sec = min(wait_sec, 60.0)
                            # R37-E — Mark current pool key throttled + rotate
                            # ngay sang key khác (không sleep) nếu pool có ≥2 key.
                            _rotated = False
                            if _use_groq_pool:
                                try:
                                    from backend import groq_key_pool as _gkp
                                    _gkp.mark_throttled(api_key, wait_sec=wait_sec)
                                    _next = _gkp.get_active_key(fallback=api_key)
                                    if _next and _next != api_key:
                                        api_key = _next
                                        headers["Authorization"] = f"Bearer {_next}"
                                        _rotated = True
                                except Exception:
                                    pass
                            if _rotated:
                                logging.warning(
                                    "%s: 429 — rotate key (no wait) retry %d/%d",
                                    log_tag, attempt + 1, max_retries,
                                )
                                continue
                            logging.warning(
                                "%s: rate-limit — chờ %.1fs rồi retry %d/%d",
                                log_tag, wait_sec, attempt + 1, max_retries,
                            )
                            time.sleep(wait_sec)
                            continue
                        # 413 = Request quá lớn (TPM cap). Trả "" ngay để caller shrink prompt.
                        if r.status_code == 413:
                            logging.warning(
                                "%s: HTTP 413 prompt vượt TPM — caller shrink.",
                                log_tag,
                            )
                            return ""
                        logging.warning(
                            "%s: HTTP %s — %s",
                            log_tag,
                            r.status_code,
                            (r.text or "")[:900].replace("\n", " "),
                        )
                        return ""
                    data = r.json()
                choices = data.get("choices") or []
                if not choices:
                    logging.warning("%s: choices rỗng — keys=%s", log_tag, list(data.keys())[:12])
                    return ""
                ch0 = choices[0]
                msg = ch0.get("message") or {}
                raw = _message_content_to_text(msg)
                fr = ch0.get("finish_reason")
                if raw:
                    logging.info(
                        "%s: raw (%d ký tự) finish_reason=%s: %s",
                        log_tag,
                        len(raw),
                        fr,
                        raw[:_LOG_LLM_RAW_MAX].replace("\n", " "),
                    )
                else:
                    logging.warning("%s: content rỗng — finish_reason=%s", log_tag, fr)
                return raw
            except httpx.TimeoutException:
                logging.warning("%s: timeout attempt %d/%d", log_tag, attempt + 1, max_retries)
                if attempt < max_retries:
                    time.sleep(1.5 ** attempt)
                    continue
                return ""
            except Exception as e:
                logging.warning("%s: unexpected error: %s", log_tag, e)
                return ""
        return ""

    if want_json:
        raw = _one_call(True)
        if raw:
            return raw
        logging.warning(
            "%s: response_format=json_object trả rỗng/lỗi — thử lại KHÔNG ép JSON (Groq/một số model).",
            log_tag,
        )
    return _one_call(False)


def _ollama_chat_completion(
    prompt: str,
    *,
    base_url: str,
    model: str,
    timeout: float = 180.0,
) -> str:
    """Gọi Ollama HTTP API (Llama / Mistral / Gemma …) — cần `ollama serve` và model đã pull."""
    url = base_url.rstrip("/") + "/api/chat"
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You output only valid JSON as requested. Movie titles must match the candidate list exactly. No markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as client:
        r = client.post(url, json=body)
        r.raise_for_status()
        data = r.json()
    msg = data.get("message") or {}
    return str(msg.get("content") or "").strip()


def generative_recommend(
    *,
    user_context: str,
    candidates: List[Dict],
    top_k: int,
    local_llm: Optional[Callable[[str], str]] = None,
    user_context_dict: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], Optional[str], str]:
    """
    Trả về (danh sách {{movie, reason}}, taste_summary hoặc None, provider_label).
    """
    if not candidates:
        return [], None, "none"

    def _build_prompt_for(rich_list: List[Dict]) -> str:
        if user_context_dict is not None:
            try:
                return _generative_prompt_personalized(user_context_dict, rich_list, top_k)
            except Exception as e:
                logging.warning("personalized prompt lỗi (%s), fallback legacy", e)
        return _generative_prompt_legacy(user_context, rich_list, top_k)

    rich = _build_rich_candidates(candidates)
    titles_allowed = [str(x["movie"]) for x in rich if x.get("movie")]
    prompt = _build_prompt_for(rich)
    if user_context_dict is not None:
        logging.info(
            "generative_recommend: personalized prompt (confidence=%s, behaviors=%d, candidates=%d, prompt_chars=%d)",
            (user_context_dict.get("persona") or {}).get("confidence_level", "?"),
            len(user_context_dict.get("behaviors") or []),
            len(rich),
            len(prompt),
        )

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()

    raw = ""
    provider = "none"

    if api_key:
        try:
            raw = _openai_chat_completion(
                prompt,
                api_key=api_key,
                base_url=base_url,
                model=model,
                max_retries=2,
                log_tag="openai_chat",
            )
            provider = "openai"
            # 413 → ép shrink candidates rồi thử lại 1 lần (nếu provider giới hạn token/TPM).
            if not raw and len(rich) > 14:
                shrunk = max(12, min(len(rich) // 2, 18))
                logging.warning(
                    "generative_recommend: prompt rỗng/413, shrink candidates %d → %d và retry.",
                    len(rich), shrunk,
                )
                rich_small = _build_rich_candidates(
                    candidates,
                    max_synopsis=max(70, int(os.getenv("GEN_PROMPT_SYNOPSIS_LEN_RETRY", "90") or 90)),
                    max_items=shrunk,
                )
                titles_allowed = [str(x["movie"]) for x in rich_small if x.get("movie")]
                prompt = _build_prompt_for(rich_small)
                raw = _openai_chat_completion(
                    prompt,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    max_retries=1,
                    log_tag="openai_chat_retry_shrink",
                )
        except Exception as e:
            logging.warning("OpenAI generative gợi ý lỗi: %s", e)
            raw = ""

    ollama_model = (os.getenv("OLLAMA_MODEL") or "").strip()
    if not raw and ollama_model:
        try:
            obase = (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip()
            raw = _ollama_chat_completion(prompt, base_url=obase, model=ollama_model)
            provider = "ollama"
        except Exception as e:
            logging.warning("Ollama generative gợi ý lỗi: %s", e)
            raw = ""

    if not raw and local_llm is not None:
        try:
            raw = local_llm(prompt).strip()
            provider = "local_hf"
        except Exception as e:
            logging.warning("Local LLM generative lỗi: %s", e)
            raw = ""

    if not raw:
        return [], None, "none"

    parsed = _parse_json_from_text(raw)
    if not parsed:
        logging.warning("Generative: không parse được JSON từ model.")
        return [], None, provider

    taste = parsed.get("taste_summary")
    if taste is not None:
        taste = str(taste).strip() or None

    recs = parsed.get("recommendations")
    if not isinstance(recs, list):
        return [], taste, provider

    out: List[Dict[str, str]] = []
    seen: set = set()
    for row in recs:
        if not isinstance(row, dict):
            continue
        mt = row.get("movie")
        reason = str(row.get("reason") or "").strip()
        matched = _match_movie_title(str(mt), titles_allowed)
        if not matched or matched in seen:
            continue
        seen.add(matched)
        out.append({"movie": matched, "reason": reason})

    return out[:top_k], taste, provider
