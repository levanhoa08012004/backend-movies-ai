"""API — nạp Movie_recommendation_system/.env trước mọi import nặng."""
import hashlib
import importlib.util
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO)


def _load_project_dotenv() -> None:
    """
    Nạp Movie_recommendation_system/.env vào os.environ.
    - utf-8-sig: BOM (Windows).
    - Luôn ghi đè theo nội dung .env (override): trên Windows biến user/shell OPENAI_API_KEY
      cũ thường chặn không cho .env có hiệu lực → rerank luôn openai_configured=false.
    """
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        logging.info(
            "Chưa có file .env tại %s — rerank cần OPENAI_* (Groq/…) hoặc OLLAMA_MODEL; "
            "tạo .env hoặc set biến môi trường rồi restart uvicorn.",
            env_path,
        )
        return
    try:
        n = 0
        for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if not key:
                continue
            os.environ[key] = val
            n += 1
        logging.info("Đã nạp %d dòng từ .env (%s) — ưu tiên file này so với biến hệ thống.", n, env_path.name)
    except OSError as e:
        logging.warning("Không đọc được .env: %s", e)


_load_project_dotenv()


def _apply_llm_provider_switch() -> None:
    """LLM_PROVIDER switch — drop-in cho Cerebras/Groq/OpenAI.

    Đọc LLM_PROVIDER (cerebras|groq|openai). Nếu set, OVERRIDE OPENAI_API_KEY/
    BASE_URL/MODEL bằng giá trị riêng của provider đó → mọi code path đang
    đọc OPENAI_* tự động chuyển sang provider mới mà KHÔNG cần sửa code.

    Provider configs (env-driven):
      cerebras: CEREBRAS_API_KEY + CEREBRAS_BASE_URL (mặc định api.cerebras.ai/v1)
                + CEREBRAS_MODEL (mặc định llama-3.3-70b)
      groq    : GROQ_API_KEY + GROQ_BASE_URL (mặc định api.groq.com/openai/v1)
                + GROQ_MODEL (mặc định llama-3.3-70b-versatile)
      openai  : OPENAI_API_KEY/BASE_URL/MODEL (default, no override)

    Backward compat: nếu LLM_PROVIDER không set → giữ nguyên OPENAI_* hiện tại.
    """
    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if not provider or provider == "openai":
        return  # giữ OPENAI_* hiện tại
    if provider == "cerebras":
        key = (os.getenv("CEREBRAS_API_KEY") or "").strip()
        base = (os.getenv("CEREBRAS_BASE_URL") or "https://api.cerebras.ai/v1").strip()
        model = (os.getenv("CEREBRAS_MODEL") or "llama-3.3-70b").strip()
    elif provider == "groq":
        key = (os.getenv("GROQ_API_KEY") or "").strip()
        base = (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").strip()
        model = (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip()
    else:
        logging.warning("LLM_PROVIDER=%r không hỗ trợ — bỏ qua override.", provider)
        return
    if not key:
        logging.warning(
            "LLM_PROVIDER=%s nhưng %s_API_KEY trống — giữ OPENAI_* hiện tại làm fallback.",
            provider, provider.upper(),
        )
        return
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_BASE_URL"] = base
    os.environ["OPENAI_MODEL"] = model
    logging.info("LLM_PROVIDER=%s — override OPENAI_API_KEY/BASE_URL/MODEL transparent.", provider)


_apply_llm_provider_switch()


def _ensure_loky_cpu_env() -> None:
    """
    Tránh warning joblib/loky trên Windows khi tự dò physical cores (WinError 2).
    Nếu user chưa set, ta set mặc định theo os.cpu_count().
    """
    if (os.getenv("LOKY_MAX_CPU_COUNT") or "").strip():
        return
    try:
        n = int(os.cpu_count() or 0)
    except Exception:
        n = 0
    if n <= 0:
        n = 8
    os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, min(64, n)))


_ensure_loky_cpu_env()
logging.info(
    "LLM rerank: OPENAI_API_KEY=%s | OPENAI_BASE_URL=%s | OPENAI_MODEL=%s | OLLAMA_MODEL=%s",
    "có" if (os.getenv("OPENAI_API_KEY") or "").strip() else "không",
    (os.getenv("OPENAI_BASE_URL") or "").strip() or "(mặc định api.openai.com)",
    (os.getenv("OPENAI_MODEL") or "").strip() or "(mặc định gpt-4o-mini)",
    "có" if (os.getenv("OLLAMA_MODEL") or "").strip() else "không",
)

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
import pandas as pd
try:
    import weaviate
    from weaviate.auth import AuthApiKey
    from langchain_weaviate.vectorstores import WeaviateVectorStore
except Exception:  # bản deploy FAISS-only không cài weaviate → import tùy chọn
    weaviate = None
    AuthApiKey = None
    WeaviateVectorStore = None
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.utils.constants import WEAVIATE_API_KEY, WEAVIATE_INDEX_NAME, WEAVIATE_URL
from fastapi.responses import JSONResponse
# generate_movies_recommendations giữ lại vì FAISS infra dùng các static facet
# helper (facet_embed_texts_from_row, _FACET_W_*, _tone_embed_line) để build
# faceted embeddings. Recall pipeline cũ đã được /recommendations/v2 thay thế.
from backend.generate_movies_recommendations import MovieRecommender
from backend.recommendation_v2 import run_v2 as run_v2_pipeline
from backend.feedback_store import store as feedback_store
from backend.user_behavior_store import store as behavior_store
from backend.user_profile_store import store as profile_store
from backend.conversation_controls import merge_controls, parse_refinement_text
from fastapi.middleware.cors import CORSMiddleware

import torch


@asynccontextmanager
async def _app_lifespan(app_: FastAPI):
    """Thay cho on_event('startup') — tránh DeprecationWarning FastAPI."""
    try:
        from fastapi.routing import APIRoute

        for route in app_.routes:
            if isinstance(route, APIRoute):
                logging.info("Registered %s %s", route.methods, route.path)
    except Exception as e:
        logging.warning("Không liệt kê được route: %s", e)

    # Round 32-G — BM25 sparse retrieval init. Load pickle if exists, else
    # build from movies_df (~36k docs, ~5s). Pickled to Data/bm25_index.pkl
    # for fast restart (~1s). Used by recommendation_v2 for RRF fusion với FAISS.
    try:
        from backend.bm25_retrieval import initialize_bm25
        initialize_bm25(df, persist=True)
    except Exception as e:
        logging.warning("BM25 init fail: %s — pipeline will skip RRF fusion", e)

    # Round 33-D — Cross-encoder preload tại startup. Tránh cold-request 60s
    # (model download + load CPU lần đầu). Default bge-reranker-base (278MB).
    # Disable qua V2_CE_PRELOAD=0 nếu muốn lazy-load như R32.
    try:
        import time as _t0
        from backend.cross_encoder_rerank import preload_cross_encoder
        _ce_t0 = _t0.time()
        if preload_cross_encoder():
            logging.info("R33-D — Cross-encoder preloaded tại boot (%.1fs)", _t0.time() - _ce_t0)
    except Exception as e:
        logging.warning("R33-D CE preload fail: %s — fallback lazy-load", e)

    # R44-C — Startup warmup: preload cooccur matrices + behavior store + taste
    # vector cache for top users. Eliminates cold-start first-request 30-60s
    # latency from lazy-loading 19MB content matrix + 312KB behavior + BGE.
    if (os.getenv("V2_STARTUP_WARMUP") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        try:
            import time as _t1
            _warm_t0 = _t1.time()
            # Load cooccur stores
            from backend.cooccur_store import get_cooccur_store, get_content_cooccur_store
            _cs = get_cooccur_store(); _cs._load_if_needed()
            _cc = get_content_cooccur_store(); _cc._load_if_needed()
            logging.info(
                "R44-C warmup: behavior cooccur %d rows + content cooccur %d rows loaded (%.1fs)",
                len(getattr(_cs, "_matrix", {})), len(getattr(_cc, "_matrix", {})),
                _t1.time() - _warm_t0,
            )
        except Exception as e:
            logging.warning("R44-C startup warmup fail: %s — first request will pay cold-start cost", e)

        # R45-B — Embed query disk cache + warmup. Preload BGE model + hot queries
        # so first user request hits warm in-memory cache (~50ms) instead of
        # cold lazy-load + embed (~3.8s). `embeddings` global is the BGE-base
        # HuggingFaceEmbeddings instance constructed near line 400.
        if (os.getenv("V2_EMBED_DISK_CACHE") or "1").strip().lower() in ("1", "true", "yes", "on"):
            try:
                import time as _t2
                _e_t0 = _t2.time()
                from backend import embed_cache as _embed_cache
                _ewu = _embed_cache.warmup(embeddings)
                logging.info(
                    "R45-B embed cache warmup: %s (%.1fs)",
                    _ewu,
                    _t2.time() - _e_t0,
                )
            except Exception as e:
                logging.warning("R45-B embed warmup fail: %s — first request pays embed cold-start", e)

    # Round 15 — Nightly profile rebuild scheduler (APScheduler cron 0 0 * * *).
    # Toggle qua V2_NIGHTLY_PROFILE_REBUILD=0 trong .env để disable trong dev.
    _scheduler = None
    if (os.getenv("V2_NIGHTLY_PROFILE_REBUILD") or "1").strip().lower() in ("1", "true", "yes", "on"):
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from scripts.augment_user_profiles import run_nightly_batch

            # Round 16 fix #7 — timezone local thay vì UTC (00:00 ICT thay 00:00 UTC = 07:00 ICT).
            # Override qua APP_TIMEZONE env (Asia/Ho_Chi_Minh, UTC, etc.).
            _tz = os.getenv("APP_TIMEZONE", "Asia/Ho_Chi_Minh")
            # Round 16 fix #13 — misfire grace 24h cover restart/downtime cả ngày.
            _grace = int(os.getenv("V2_NIGHTLY_MISFIRE_GRACE_SEC", "86400"))
            _scheduler = BackgroundScheduler(timezone=_tz)
            _scheduler.add_job(
                lambda: run_nightly_batch(hours_window=24.0, sleep_between_users=2.0),
                trigger="cron",
                hour=int(os.getenv("V2_NIGHTLY_PROFILE_HOUR", "0")),
                minute=int(os.getenv("V2_NIGHTLY_PROFILE_MINUTE", "0")),
                id="nightly_profile_rebuild",
                replace_existing=True,
                misfire_grace_time=_grace,
            )
            _scheduler.start()
            logging.info(
                "Round 15/16 — Nightly profile rebuild scheduled at %s:%s %s (grace=%ds)",
                os.getenv("V2_NIGHTLY_PROFILE_HOUR", "0"),
                os.getenv("V2_NIGHTLY_PROFILE_MINUTE", "0"),
                _tz,
                _grace,
            )
        except ImportError:
            logging.warning(
                "APScheduler chưa cài (pip install apscheduler) — nightly profile rebuild DISABLED. "
                "Chạy manual: python scripts/augment_user_profiles.py --nightly"
            )
        except Exception as e:
            logging.warning("Nightly scheduler init fail: %s", e)

    yield

    # Cleanup scheduler on shutdown
    if _scheduler is not None:
        try:
            _scheduler.shutdown(wait=False)
        except Exception:
            pass


app = FastAPI(
    title="Movie Recommender API",
    version="1.1.0",
    lifespan=_app_lifespan,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this to the specific origin of your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Round 15 — Shared-secret check trên các endpoint nội bộ /user/*.
# Spring forwards behavior/comment/rating + APScheduler nightly cần secret này
# để Python KHÔNG bị anyone DoS hay poison profile từ bên ngoài.
# Trống = bypass (dev local). Production: set PYTHON_SHARED_SECRET = giá trị
# khớp với app.python.shared-secret ở Spring (env PYTHON_SHARED_SECRET).
_INTERNAL_SHARED_SECRET = (os.getenv("PYTHON_SHARED_SECRET") or "").strip()
_INTERNAL_GUARDED_PREFIXES = ("/user/", "/api/user/")


@app.middleware("http")
async def _verify_internal_shared_secret(request, call_next):
    if _INTERNAL_SHARED_SECRET and request.url.path.startswith(_INTERNAL_GUARDED_PREFIXES):
        provided = request.headers.get("X-Internal-Secret", "")
        if provided != _INTERNAL_SHARED_SECRET:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"detail": "internal shared secret missing or invalid"},
            )
    return await call_next(request)

# Initialize your recommender system here
# Creating soups (đường tuyệt đối để không phụ thuộc cwd khi chạy uvicorn)
df = pd.read_csv(_PROJECT_ROOT / "Data" / "final_metadata.csv")


def _merge_augmented_metadata(base: pd.DataFrame) -> pd.DataFrame:
    """Phase 1 wire-up — merge Data/final_metadata_augmented.csv vào base.

    Quy tắc:
      - join trên `id`
      - field rỗng (NaN / "") trong base → lấy giá trị aug_* tương ứng
      - giữ thêm cột aug_themes / aug_mood để soup nhét vào (signal mới cho
        embedding mà CSV gốc không có)
    Bật/tắt qua env ITEM_AUGMENT_MERGE (default 1).
    """
    if (os.getenv("ITEM_AUGMENT_MERGE") or "1").strip().lower() not in ("1", "true", "yes", "on"):
        return base
    aug_path = _PROJECT_ROOT / "Data" / "final_metadata_augmented.csv"
    if not aug_path.is_file():
        logging.info("ITEM_AUGMENT_MERGE bật nhưng %s chưa có — skip.", aug_path.name)
        return base
    try:
        aug = pd.read_csv(aug_path)
    except Exception as e:
        logging.warning("Đọc %s lỗi: %s — skip merge.", aug_path.name, e)
        return base
    aug_cols = [c for c in ("aug_keywords", "aug_themes", "aug_mood", "aug_director",
                              "aug_style", "aug_axes",
                              # Round 30-A — precomputed per-genre strength
                              # scores (LLM judgment) for evidence gate.
                              "romance_strength", "action_strength", "crime_strength",
                              "thriller_strength", "horror_strength", "comedy_strength",
                              "drama_strength", "scifi_strength")
                if c in aug.columns]
    if "id" not in aug.columns or not aug_cols:
        logging.warning("File augmented thiếu id/aug_* — skip merge.")
        return base
    merged = base.merge(aug[["id", *aug_cols]], on="id", how="left")

    def _is_blank(v) -> bool:
        if v is None:
            return True
        if isinstance(v, float) and pd.isna(v):
            return True
        return str(v).strip() == ""

    n_kw = n_dr = 0
    if "aug_keywords" in merged.columns:
        for i, (orig, aug_v) in enumerate(zip(merged["keywords"], merged["aug_keywords"])):
            if _is_blank(orig) and not _is_blank(aug_v):
                merged.at[i, "keywords"] = aug_v
                n_kw += 1
    if "aug_director" in merged.columns:
        for i, (orig, aug_v) in enumerate(zip(merged["director"], merged["aug_director"])):
            if _is_blank(orig) and not _is_blank(aug_v):
                merged.at[i, "director"] = aug_v
                n_dr += 1
    logging.info("Item augment merge: filled %d keywords, %d director (từ %d rows aug)",
                 n_kw, n_dr, len(aug))
    return merged


df = _merge_augmented_metadata(df)


def _build_soup(row) -> str:
    base = (f"Title: {row['title']}. Genres: {row['genres']}. "
            f"Keywords: {row['keywords']}. Cast: {row['cast']}. "
            f"Director: {row['director']}.")
    # Nhét themes/mood/style (nếu có) → embedding học thêm trục semantic cao cấp.
    extras = []
    for col in ("aug_themes", "aug_mood", "aug_style"):
        v = row.get(col) if hasattr(row, "get") else (row[col] if col in row else None)
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip():
            extras.append(f"{col[4:].title()}: {str(v).strip()}")
    if extras:
        base += " " + " ".join(extras)
    return base


df['soup'] = df.apply(_build_soup, axis=1)
soups = pd.Series(df['soup'].values, index=df['title'])

embedding_model_name = (os.getenv("EMBEDDING_MODEL") or "BAAI/bge-base-en-v1.5").strip()
_device = "cuda" if torch.cuda.is_available() else "cpu"
# BGE-en-v1.5 không cần query instruction theo BAAI README. normalize_embeddings
# bật cho BGE để cosine sim trên unit sphere.
_emb_kwargs: Dict[str, Any] = {
    "model_name": embedding_model_name,
    "model_kwargs": {"device": _device},
}
if "bge" in embedding_model_name.lower():
    _emb_kwargs["encode_kwargs"] = {"normalize_embeddings": True}
embeddings = HuggingFaceEmbeddings(**_emb_kwargs)


def _ensure_faiss_installed() -> None:
    if importlib.util.find_spec("faiss") is None:
        raise RuntimeError(
            "Thiếu gói faiss. Trong venv chạy: pip install faiss-cpu==1.8.0.post1 "
            "(bắt buộc khi SKIP_WEAVIATE=1 hoặc Weaviate không kết nối được)."
        )


def _faiss_embed_batch_size() -> int:
    raw = (os.getenv("FAISS_EMBED_BATCH") or "").strip() or "256"
    try:
        n = int(raw)
    except ValueError:
        n = 256
    return max(32, min(n, 1024))


def _embed_documents_batched(emb, texts: List[str], label: str) -> List[List[float]]:
    """Giảm peak RAM / tránh treo như một lần embed 20k×4 — log tiến độ từng batch."""
    if not texts:
        return []
    bs = _faiss_embed_batch_size()
    out: List[List[float]] = []
    n = len(texts)
    for i in range(0, n, bs):
        chunk = texts[i : i + bs]
        logging.info("FAISS embed «%s»: %d–%d / %d (batch=%d)", label, i, min(i + bs, n), n, bs)
        out.extend(emb.embed_documents(chunk))
    return out


def _faiss_cache_root() -> Path:
    custom = (os.getenv("FAISS_CACHE_DIR") or "").strip()
    if custom:
        p = Path(custom)
    else:
        p = _PROJECT_ROOT / "Data" / ".faiss_faceted_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _faiss_faceted_fingerprint(csv_path: Path, model_name: str) -> str:
    """v2: aug stat KHÔNG có trong fingerprint — aug change được handle bằng
    incremental update qua row_hashes.json (chỉ re-embed rows đổi). v1 cũ
    (aug:mtime:size) vẫn được nhận khi base parts match (xem _v1_to_v2_compatible)."""
    wg = MovieRecommender._FACET_W_GENRE
    wk = MovieRecommender._FACET_W_KEYWORD
    wp = MovieRecommender._FACET_W_PLOT
    wt = MovieRecommender._FACET_W_TONE
    if not csv_path.is_file():
        return "no_csv"
    try:
        st = csv_path.stat()
        base = f"v2|{model_name}|{st.st_mtime_ns}|{st.st_size}|{wg}|{wk}|{wp}|{wt}"
    except OSError:
        return "stat_fail"
    aug_on = (os.getenv("ITEM_AUGMENT_MERGE") or "1").strip().lower() in ("1", "true", "yes", "on")
    base += "|aug:on" if aug_on else "|aug:off"
    return base


def _v1_to_v2_compatible(saved: str, current_v2: str) -> bool:
    """v1: v1|model|mtime|size|wg|wk|wp|wt|aug:mtime:size (or aug:off)
    v2: v2|model|mtime|size|wg|wk|wp|wt|aug:on|aug:off
    Accept v1 cache nếu base parts (model/csv/weights) khớp và aug presence khớp."""
    try:
        s = saved.split("|")
        c = current_v2.split("|")
        if s[0] != "v1" or c[0] != "v2":
            return False
        if s[1:8] != c[1:8]:
            return False
        s_aug_on = len(s) > 8 and s[8].startswith("aug:") and s[8] not in ("aug:off", "aug:stat_fail")
        c_aug_on = c[8] == "aug:on"
        return s_aug_on == c_aug_on
    except (IndexError, ValueError):
        return False


def _doc_key_from_row(row) -> str:
    """Stable doc key: prefer 'id' (TMDB id), fallback to title|year. Dùng cho
    row_hashes.json và để lookup uuid trong existing docstore."""
    rid = row.get("id") if hasattr(row, "get") else (row["id"] if "id" in row else None)
    if rid is not None and str(rid).strip() and str(rid).strip().lower() != "nan":
        return f"tid:{str(rid).strip()}"
    title = str(row.get("title") if hasattr(row, "get") else row["title"] or "").strip()
    y_raw = row.get("year") if hasattr(row, "get") else (row["year"] if "year" in row else None)
    try:
        y = int(y_raw) if y_raw is not None and not (isinstance(y_raw, float) and pd.isna(y_raw)) else 0
    except (TypeError, ValueError):
        y = 0
    return f"ty:{title}|{y}"


def _row_facet_hash(g: str, k: str, p: str, t: str) -> str:
    h = hashlib.sha1()
    for s in (g, k, p, t):
        h.update((s or "").encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def _compute_row_hashes(data: pd.DataFrame) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for r in data.to_dict("records"):
        key = _doc_key_from_row(r)
        g, k, p, t = MovieRecommender.facet_embed_texts_from_row(r)
        out[key] = _row_facet_hash(g, k, p, t)
    return out


def _save_row_hashes(hashes: Dict[str, str]) -> None:
    root = _faiss_cache_root()
    try:
        (root / "row_hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
    except OSError as e:
        logging.warning("Không ghi được row_hashes.json: %s", e)


def _load_row_hashes() -> Optional[Dict[str, str]]:
    fp = _faiss_cache_root() / "row_hashes.json"
    if not fp.is_file():
        return None
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_doc_key_to_uuid_map(vs) -> Dict[str, str]:
    """Walk docstore — title|year → uuid (cho v1 cache cũ không có 'id' trong metadata)
    HOẶC tid:<id> → uuid (cho v2 cache mới)."""
    out: Dict[str, str] = {}
    docstore = getattr(vs.docstore, "_dict", {})
    for uid, doc in docstore.items():
        meta = getattr(doc, "metadata", None) or {}
        rid = meta.get("id")
        if rid is not None and str(rid).strip() and str(rid).strip().lower() != "nan":
            key = f"tid:{str(rid).strip()}"
        else:
            title = str(meta.get("movie") or "").strip()
            try:
                y = int(meta.get("year") or 0)
            except (TypeError, ValueError):
                y = 0
            if not title:
                continue
            key = f"ty:{title}|{y}"
        if key not in out:
            out[key] = uid
    return out


def _embed_subset_to_blend_vectors(rows: List[dict], emb) -> List[List[float]]:
    """Embed 4 facet cho subset rows + blend theo trọng số (giống _build_faiss_from_dataframe)."""
    import numpy as np
    g_texts, k_texts, p_texts, t_texts = [], [], [], []
    for r in rows:
        g, k, p, t = MovieRecommender.facet_embed_texts_from_row(r)
        g_texts.append(g); k_texts.append(k); p_texts.append(p); t_texts.append(t)
    eg = _embed_documents_batched(emb, g_texts, "genres-inc")
    ek = _embed_documents_batched(emb, k_texts, "keywords-inc")
    ep = _embed_documents_batched(emb, p_texts, "plot-inc")
    et = _embed_documents_batched(emb, t_texts, "tone-inc")
    wg, wk, wp, wt = (
        MovieRecommender._FACET_W_GENRE, MovieRecommender._FACET_W_KEYWORD,
        MovieRecommender._FACET_W_PLOT, MovieRecommender._FACET_W_TONE,
    )
    vecs: List[List[float]] = []
    for i in range(len(rows)):
        vg = np.asarray(eg[i], dtype=np.float64)
        vk = np.asarray(ek[i], dtype=np.float64)
        vp = np.asarray(ep[i], dtype=np.float64)
        vt = np.asarray(et[i], dtype=np.float64)

        def _nr(v):
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-12 else v

        v = wg * _nr(vg) + wk * _nr(vk) + wp * _nr(vp) + wt * _nr(vt)
        n = float(np.linalg.norm(v))
        vecs.append((v / n).tolist() if n > 1e-12 else v.tolist())
    return vecs


def _row_to_metadata(row) -> dict:
    y = row.get("year")
    return {
        "id": (str(row["id"]).strip() if "id" in row and pd.notna(row.get("id")) else ""),
        "movie": str(row["title"]),
        "language": str(row.get("original_language") or "English"),
        "popularity": float(row["popularity"]) if pd.notna(row.get("popularity")) else 0.0,
        "score": float(row["score"]) if pd.notna(row.get("score")) else 0.0,
        "synopsis": str(row.get("overview") or ""),
        "year": int(y) if pd.notna(y) else 0,
        "poster_path": str(row.get("poster_path") or ""),
    }


def _incremental_update_faiss(
    vs, data: pd.DataFrame, emb, old_hashes: Optional[Dict[str, str]]
) -> Tuple[Any, int, int, int]:
    """So sánh row_hashes cũ vs hiện tại → delete/add/replace diff. Trả về
    (vs, n_add, n_remove, n_replace). Nếu old_hashes=None (v1 cache lần đầu),
    chỉ ghi baseline row_hashes — không re-embed."""
    new_hashes = _compute_row_hashes(data)
    if old_hashes is None:
        _save_row_hashes(new_hashes)
        logging.info("FAISS incremental: ghi baseline row_hashes (%d rows) — không re-embed.",
                     len(new_hashes))
        return vs, 0, 0, 0

    old_keys = set(old_hashes.keys())
    new_keys = set(new_hashes.keys())
    to_remove = old_keys - new_keys
    to_add = new_keys - old_keys
    to_replace = {k for k in old_keys & new_keys if old_hashes.get(k) != new_hashes.get(k)}

    if not (to_remove or to_add or to_replace):
        logging.info("FAISS incremental: 0 row đổi — dùng cache.")
        return vs, 0, 0, 0

    key_to_uuid = _build_doc_key_to_uuid_map(vs)
    drop_ids: List[str] = []
    for k in (to_remove | to_replace):
        uid = key_to_uuid.get(k)
        if uid:
            drop_ids.append(uid)
    if drop_ids:
        try:
            vs.delete(drop_ids)
        except Exception as e:
            logging.warning("FAISS delete %d ids fail: %s", len(drop_ids), e)

    add_keys = to_add | to_replace
    add_rows: List[dict] = []
    for r in data.to_dict("records"):
        if _doc_key_from_row(r) in add_keys:
            add_rows.append(r)
    if add_rows:
        logging.info("FAISS incremental: re-embed %d row (add=%d replace=%d) batch=%d",
                     len(add_rows), len(to_add), len(to_replace), _faiss_embed_batch_size())
        vecs = _embed_subset_to_blend_vectors(add_rows, emb)
        texts = [str(r.get("soup") or r.get("title") or "") for r in add_rows]
        metas = [_row_to_metadata(r) for r in add_rows]
        try:
            vs.add_embeddings(text_embeddings=list(zip(texts, vecs)), metadatas=metas)
        except Exception as e:
            logging.warning("FAISS add_embeddings fail: %s", e)

    _save_row_hashes(new_hashes)
    logging.info("FAISS incremental update DONE: +%d -%d ~%d",
                 len(to_add), len(to_remove), len(to_replace))
    return vs, len(to_add), len(to_remove), len(to_replace)


def _load_faiss_from_disk_cache(emb, fingerprint: str) -> Tuple[Optional[FAISS], bool]:
    """Trả về (vs, is_legacy_v1). is_legacy_v1=True khi cache v1 cũ được accept —
    caller cần ghi baseline row_hashes + bump fingerprint sang v2 ngay khi save."""
    if (os.getenv("FAISS_FORCE_REBUILD") or "").strip() == "1":
        logging.info("FAISS_FORCE_REBUILD=1 — bỏ qua cache, build lại index.")
        return None, False
    root = _faiss_cache_root()
    fp_file = root / "fingerprint.txt"
    store_dir = root / "store"
    if not fp_file.is_file() or not (store_dir / "index.faiss").is_file():
        return None, False
    try:
        cur = fp_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None, False
    is_legacy = False
    if cur != fingerprint:
        if _v1_to_v2_compatible(cur, fingerprint):
            is_legacy = True
            logging.info("FAISS cache v1 cũ — accept (base parts match), sẽ migrate sang v2 incremental.")
        else:
            logging.info("FAISS cache fingerprint khác CSV/model — build lại.")
            return None, False
    try:
        logging.info("Load FAISS faceted từ cache (%s) — không embed lại.", store_dir)
        vs = FAISS.load_local(str(store_dir), emb, allow_dangerous_deserialization=True)
        return vs, is_legacy
    except Exception as e:
        logging.warning("Load FAISS cache lỗi (%s), build lại.", e)
        return None, False


def _save_faiss_to_disk_cache(vs: FAISS, fingerprint: str) -> None:
    root = _faiss_cache_root()
    store_dir = root / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(store_dir))
    (root / "fingerprint.txt").write_text(fingerprint, encoding="utf-8")
    logging.info("Đã ghi FAISS cache → %s", store_dir)


def _build_faiss_from_dataframe(data: pd.DataFrame, emb) -> FAISS:
    """
    FAISS: vector = blend 4 nhánh (chuẩn hoá từng vector): genre + keyword (reweight BAD/GOOD)
    + plot + tone — đồng bộ MovieRecommender.facet_embed_texts_from_row / _compute_faceted_vector_from_row.
    """
    _ensure_faiss_installed()
    import faiss  # noqa: F401
    import numpy as np

    rows = data.to_dict("records")
    g_texts: List[str] = []
    k_texts: List[str] = []
    p_texts: List[str] = []
    t_texts: List[str] = []
    for r in rows:
        g, k, p, t = MovieRecommender.facet_embed_texts_from_row(r)
        g_texts.append(g)
        k_texts.append(k)
        p_texts.append(p)
        t_texts.append(t)
    texts = [str(r.get("soup") or r.get("title") or "") for r in rows]
    metadatas = [_row_to_metadata(r) for r in rows]
    logging.info(
        "Đang tạo chỉ mục FAISS faceted G/K/P/T (%d phim), batch=%d — có thể vài phút lần đầu.",
        len(rows),
        _faiss_embed_batch_size(),
    )
    eg = _embed_documents_batched(emb, g_texts, "genres")
    ek = _embed_documents_batched(emb, k_texts, "keywords")
    ep = _embed_documents_batched(emb, p_texts, "plot")
    et = _embed_documents_batched(emb, t_texts, "tone")
    wg, wk, wp, wt = (
        MovieRecommender._FACET_W_GENRE,
        MovieRecommender._FACET_W_KEYWORD,
        MovieRecommender._FACET_W_PLOT,
        MovieRecommender._FACET_W_TONE,
    )
    vecs: List[List[float]] = []
    for i in range(len(rows)):
        vg = np.asarray(eg[i], dtype=np.float64)
        vk = np.asarray(ek[i], dtype=np.float64)
        vp = np.asarray(ep[i], dtype=np.float64)
        vt = np.asarray(et[i], dtype=np.float64)

        def _nr(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-12 else v

        v = wg * _nr(vg) + wk * _nr(vk) + wp * _nr(vp) + wt * _nr(vt)
        n = float(np.linalg.norm(v))
        vecs.append((v / n).tolist() if n > 1e-12 else v.tolist())
    pairs = list(zip(texts, vecs))
    return FAISS.from_embeddings(pairs, emb, metadatas=metadatas)


def _get_faiss_vector_store() -> FAISS:
    csv_path = _PROJECT_ROOT / "Data" / "final_metadata.csv"
    finger = _faiss_faceted_fingerprint(csv_path, embedding_model_name)
    cached, is_legacy = _load_faiss_from_disk_cache(embeddings, finger)
    if cached is not None:
        # Incremental: nếu có row_hashes cũ → diff + apply. Nếu legacy v1 (chưa
        # từng có row_hashes) → ghi baseline, không re-embed.
        old_hashes = None if is_legacy else _load_row_hashes()
        vs, n_add, n_rm, n_rep = _incremental_update_faiss(cached, df, embeddings, old_hashes)
        changed = (n_add + n_rm + n_rep) > 0
        if changed or is_legacy:
            try:
                _save_faiss_to_disk_cache(vs, finger)
            except OSError as e:
                logging.warning("Không ghi được FAISS cache (vẫn chạy được): %s", e)
        return vs
    vs = _build_faiss_from_dataframe(df, embeddings)
    try:
        _save_faiss_to_disk_cache(vs, finger)
        _save_row_hashes(_compute_row_hashes(df))
    except OSError as e:
        logging.warning("Không ghi được FAISS cache (vẫn chạy được): %s", e)
    return vs


def _init_vector_store() -> Tuple[Optional[object], object, str]:
    """
    Trả về (weaviate_client hoặc None, vector_store, mode 'weaviate'|'faiss').
    """
    skip_weaviate = os.getenv("SKIP_WEAVIATE", "0").strip() == "1"
    if skip_weaviate:
        logging.warning("SKIP_WEAVIATE=1: bỏ qua Weaviate Cloud, dùng FAISS cục bộ.")
        vs = _get_faiss_vector_store()
        return None, vs, "faiss"
    try:
        cli = weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=AuthApiKey(WEAVIATE_API_KEY),
            skip_init_checks=True,
        )
        vs = WeaviateVectorStore(
            client=cli,
            index_name=WEAVIATE_INDEX_NAME,
            text_key="text",
            embedding=embeddings,
        )
        return cli, vs, "weaviate"
    except Exception as e:
        logging.warning(
            "Không kết nối được Weaviate Cloud (%s). Chuyển sang FAISS cục bộ (có thể chậm lần đầu).",
            e,
        )
        vs = _get_faiss_vector_store()
        return None, vs, "faiss"


client, vector_db, VECTOR_MODE = _init_vector_store()
logging.info("Vector store sẵn sàng — backend=%s", VECTOR_MODE)

class BehaviorEventRequest(BaseModel):
    user_id: str
    movie: str
    # Round 15 — Spring forward tmdb_id để Python resolve title canonical (OPHIM VN ≠ TMDB EN).
    tmdb_id: Optional[int] = None
    action: str = "watch"
    rating: Optional[float] = None
    watch_ratio: Optional[float] = None
    recency_days: Optional[float] = None
    session_id: Optional[str] = None
    device: Optional[str] = None
    recorded_at: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    # R56-B — Join keys for per-recommendation event tracking. When a Frontend
    # impression of pick K leads to click/play/finish/save, the event MUST
    # carry rec_id (sha256(query+title)[:12]) so it joins back to the
    # online_impressions.jsonl row. pos = 1-indexed position when shown.
    # archetype_when_shown = query archetype at impression time (lets us
    # measure CTR per archetype even if user retypes a different query later).
    # All 3 optional for backward compat with existing Spring forwarder.
    rec_id: Optional[str] = None
    pos: Optional[int] = None
    archetype_when_shown: Optional[str] = None


class FeedbackEventRequest(BaseModel):
    user_id: Optional[str] = None
    movie: str
    event: str
    extra: Optional[Dict[str, Any]] = None


class CommentEventRequest(BaseModel):
    """Round 15 — comment text ingestion from Spring Boot.

    Comment text là signal mạnh cho LLM profile (themes/mood user expressed).
    Schema giữ tương thích forward Spring (content + parent_id optional).
    """
    user_id: str
    movie: str
    tmdb_id: Optional[int] = None
    content: str
    parent_id: Optional[str] = None
    recorded_at: Optional[str] = None


class RatingEventRequest(BaseModel):
    """Round 15 — rating 1-5 từ Spring Boot. Convert 1-5 → 0-10 (Python scale)."""
    user_id: str
    movie: str
    tmdb_id: Optional[int] = None
    star: int  # 1-5
    recorded_at: Optional[str] = None


class RecommendationFeedbackRequest(BaseModel):
    """Round 30-B — implicit feedback per recommendation card.

    Khác `FeedbackEventRequest` (general user action): schema này gắn với
    `query_hash` (lấy từ response trace của /recommendations/v2) để join sau
    với v2_telemetry. Foundation cho R31 isotonic calibration + R32 pairwise LTR.
    """
    user_id: Optional[str] = None
    query: Optional[str] = None  # used to derive query_hash if hash not provided
    query_hash: Optional[str] = None  # from /recommendations/v2 trace, preferred join key
    movie: str
    tmdb_id: Optional[int] = None
    rank_position: int = Field(..., ge=1, le=20)
    action: str  # click | skip | dwell | impression | like | dislike | share | save
    dwell_ms: Optional[int] = Field(None, ge=0)
    score_at_time: Optional[float] = Field(None, ge=0.0, le=1.0)
    session_id: Optional[str] = None
    intent_class: Optional[str] = None
    recorded_at: Optional[str] = None  # ISO-8601
    extra: Optional[Dict[str, Any]] = None


class RelatedUsersLinkRequest(BaseModel):
    user_id: str
    related_user_id: str
    similarity_weight: float = 0.7


class UserPreferenceUpdateRequest(BaseModel):
    user_id: str
    refinement_query: Optional[str] = None
    controls: Optional[Dict[str, Any]] = None


class RecommendationV2Request(BaseModel):
    query: str = Field(..., description="Câu hỏi tự nhiên VN/EN, vd 'phim hay hàn quốc'.")
    user_id: Optional[str] = None
    top_k: int = Field(5, ge=1, le=20)
    refinement: Optional[str] = None
    history: List[Dict[str, str]] = Field(default_factory=list)
    filters: Optional[Dict[str, Any]] = None
    # R53-C — bump default retrieval_k 240 → 500 (cap 400 → 1000) to expand
    # candidate pool for niche queries (cerebral animation, mixed-genre, etc).
    # Audit found pool collapse: 240 raw → 41 post-filter on "animated comedy"
    # for ml_23, losing indie/arthouse candidates that personalization needed.
    retrieval_k: int = Field(500, ge=20, le=1000)
    cf_weight: Optional[float] = None
    debug: bool = False
    # Round 25-C — multi-turn session tracking. Frontend sinh UUID per chat
    # và pass `session_id`; gửi `rejected_titles` mỗi turn nếu user skip phim.
    session_id: Optional[str] = Field(None, description="Chat session UUID (frontend-generated)")
    rejected_titles: List[str] = Field(default_factory=list, description="Titles user đã skip turn trước")

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, v):
        s = str(v or "").strip()
        if not s:
            raise ValueError("query không được rỗng")
        return s


@app.get("/")
async def read_root():
    return {
        "message": "Movie Recommender API — v2 only",
        "vector_backend": VECTOR_MODE,
        "llm_provider": (os.getenv("LLM_PROVIDER") or "openai").lower(),
        "docs": "/docs",
        "api_index": "/api",
    }


@app.get("/api")
async def api_index():
    """Liệt kê endpoint chính — tránh nhầm 404 khi gọi sai path."""
    return {
        "post_recommendations_v2": ["/recommendations/v2", "/api/recommendations/v2", "/api/vip/recommendations"],
        "user_behavior": ["/user/behavior", "/api/user/behavior"],
        "user_feedback": ["/user/feedback", "/api/user/feedback"],
        "user_comment": ["/user/comment", "/api/user/comment"],
        "user_rating": ["/user/rating", "/api/user/rating"],
        "user_related": ["/user/related", "/api/user/related"],
        "user_profile": ["/user/profile/{user_id}", "/api/user/profile/{user_id}"],
        "user_profile_advanced": ["/user/profile-advanced/{user_id}", "/api/user/profile-advanced/{user_id}"],
        "user_preferences": ["/user/preferences", "/api/user/preferences"],
        "note": "/recommendations/v2 = pipeline duy nhất (FAISS recall → hard filters → "
        "CF blend → LLM rerank → MMR). Debug qua ?debug=true trong body để xem trace stages.",
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return JSONResponse(content=None)


@app.post("/recommendations/v2")
@app.post("/api/recommendations/v2")
@app.post("/api/vip/recommendations")
async def post_recommendations_v2(request: RecommendationV2Request):
    """LLMRec-style pipeline: FAISS recall → hard filters → CF blend → CE rerank → MMR.

    Target latency: <1s (so với /recommendations cũ ~46s).
    Khác biệt:
      - Bỏ heuristic per-candidate scoring (gốc gây 22s).
      - User signal lấy từ `Data/user_profiles.json:llm_profile` (offline LLM).
      - `prefer_languages` chuyển từ soft preference → hard filter (sau khi map VN→ISO).
      - Intent cache không bị ô nhiễm bởi behavior summary cross-user.
    """
    try:
        recs, trace = run_v2_pipeline(
            query=request.query,
            user_id=request.user_id,
            top_k=request.top_k,
            embeddings=embeddings,
            vector_db=vector_db,
            movies_df=df,
            refinement=request.refinement,
            ui_filters=request.filters,
            history=request.history,
            retrieval_k=request.retrieval_k,
            cf_weight=request.cf_weight,
            session_id=request.session_id,
            rejected_titles=request.rejected_titles,
        )
        cards = [_enrich_recommendation_for_card(r) for r in recs]
        # Gắn lại reason llm-style từ v2 (deterministic)
        for card, raw in zip(cards, recs):
            if raw.get("llm_reason") and not card.get("reason"):
                card["reason"] = raw["llm_reason"]
        body: Dict[str, Any] = {
            "recommendations": cards,
            "user_id": request.user_id,
        }
        if request.debug:
            body["trace"] = trace
        return body
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.exception("v2 fail: %s", e)
        raise HTTPException(status_code=500, detail="Internal Server Error")


def _enrich_recommendation_for_card(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Map output recommendation_pipeline → shape mà frontend MovieCard hiểu (cần id, posterPath, kind).

    Trả thêm `tmdbId`, `sourceSlug` để Spring có thể tra phim qua nhiều chiến lược
    (catalog_id / source_slug / tmdb_id+kind) — tránh MOVIE_NOT_FOUND khi catalog_id
    formula khác hoặc phim đã ingest dưới slug khác.
    """
    title = rec.get("movie") or rec.get("title") or ""
    poster_path = rec.get("poster_path")
    meta = rec.get("item_metadata") if isinstance(rec.get("item_metadata"), dict) else {}
    if not poster_path and meta:
        poster_path = meta.get("poster_path")

    movie_id = rec.get("id") or rec.get("movie_id")
    tmdb_id = rec.get("tmdb_numeric_id") or rec.get("tmdb_id") or meta.get("tmdb_numeric_id")
    source_slug = rec.get("ophim_slug") or rec.get("source_slug") or meta.get("ophim_slug")
    kind_raw = rec.get("kind") or rec.get("media_kind") or meta.get("media_kind") or ""

    needs_lookup = (
        movie_id is None or tmdb_id is None or not source_slug or not kind_raw or not poster_path
    )
    if needs_lookup and title:
        try:
            row = df.loc[df["title"] == title].head(1)
            if not row.empty:
                r0 = row.iloc[0]
                if movie_id is None and pd.notna(r0.get("id")):
                    movie_id = int(r0["id"])
                if tmdb_id is None and "tmdb_numeric_id" in row.columns and pd.notna(r0.get("tmdb_numeric_id")):
                    tmdb_id = int(r0["tmdb_numeric_id"])
                if not source_slug and "ophim_slug" in row.columns and pd.notna(r0.get("ophim_slug")):
                    source_slug = str(r0["ophim_slug"])
                if not kind_raw and "media_kind" in row.columns and pd.notna(r0.get("media_kind")):
                    kind_raw = str(r0["media_kind"])
                if not poster_path and "poster_path" in row.columns and pd.notna(r0.get("poster_path")):
                    poster_path = str(r0["poster_path"])
        except Exception:
            pass

    kind_norm = str(kind_raw).strip().lower()
    kind_label = "SERIES" if kind_norm in ("series", "tv", "tv show") else "MOVIE"
    media_kind_hint = "tv" if kind_label == "SERIES" else "movie"
    user_reason = (
        rec.get("generative_reason")
        or rec.get("llm_reason")
        or rec.get("personalized_reason")
        or ""
    )
    debug_reason = rec.get("reason") or ""
    return {
        "id": movie_id,
        "tmdbId": tmdb_id,
        "sourceSlug": source_slug,
        "mediaKind": media_kind_hint,
        "title": title,
        "posterPath": poster_path,
        "kind": kind_label,
        "releaseYear": rec.get("year") or meta.get("year"),
        "overview": rec.get("synopsis") or meta.get("overview"),
        "reason": user_reason,
        "debug_reason": debug_reason,
        "score": rec.get("ranking_score") or rec.get("score"),
        "language": rec.get("language") or meta.get("original_language"),
    }


def _r49_invalidate_user_caches(user_id: str) -> None:
    """R49-D — Drop cached personalization signals for a user when their
    history changes. Cache hit horizon is 1-6h; without this hook a new
    rating wouldn't influence recs until cache expires."""
    if not user_id:
        return
    try:
        from backend.user_taste_vector import invalidate as _tv_inv
        _tv_inv(user_id)
    except Exception:
        pass
    try:
        from backend.user_axis_vector import invalidate as _ax_inv
        _ax_inv(user_id)
    except Exception:
        pass


async def post_user_behavior(body: BehaviorEventRequest):
    """Ghi thêm một hành vi (xem phim, like, ...) cho user — dùng sau cho gợi ý."""
    try:
        b = body.model_dump(exclude={"user_id"})
        # Round 15 — resolve canonical TMDB title nếu có tmdb_id (Spring có thể gửi OPHIM VN title).
        b["movie"] = _resolve_movie_title(body.tmdb_id, body.movie)
        # Round 16 fix #9 — normalize ts epoch để get_users_with_recent_activity() consistent
        # với /user/comment + /user/rating (entries không có ts → bị skip lúc batch).
        b["ts"] = _parse_recorded_ts(body.recorded_at)
        behaviors = behavior_store.append_behavior(body.user_id, b)
        _r49_invalidate_user_caches(body.user_id)
        return {"ok": True, "user_id": body.user_id, "behaviors_count": len(behaviors), "behaviors": behaviors}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def post_user_related(body: RelatedUsersLinkRequest):
    """Liên kết user khác: đưa lịch sử phim của họ vào gợi ý cho bạn với trọng số similarity_weight."""
    try:
        out = behavior_store.set_related(body.user_id, body.related_user_id, body.similarity_weight)
        return {"ok": True, **out}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def delete_user_related(user_id: str, related_user_id: str):
    behavior_store.remove_related(user_id, related_user_id)
    return {"ok": True}


async def get_user_profile(user_id: str):
    return behavior_store.get_profile(user_id)


async def get_user_profile_advanced(user_id: str):
    return {
        "behavior_profile": behavior_store.get_profile(user_id),
        "long_term_profile": profile_store.get_profile(user_id),
    }


async def post_user_preferences(body: UserPreferenceUpdateRequest):
    try:
        parsed = parse_refinement_text(body.refinement_query)
        merged = merge_controls(parsed, dict(body.controls or {}))
        prof = profile_store.update_from_refinement(
            body.user_id,
            refinement_query=body.refinement_query,
            controls=merged,
        )
        return {"ok": True, "profile": prof}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def post_user_feedback(body: FeedbackEventRequest):
    """Bước 8 — log phản hồi sau gợi ý (impression / click / dismiss)."""
    try:
        ev = feedback_store.append_event(
            event=body.event,
            movie=body.movie,
            user_id=body.user_id,
            extra=body.extra,
        )
        return {"ok": True, "event": ev}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _parse_recorded_ts(s: Optional[str]) -> float:
    """Convert ISO-8601 recorded_at string → epoch seconds (float)."""
    if not s:
        return time.time()
    try:
        # Java Instant.toString() format: "2026-05-30T18:00:00.123Z"
        from datetime import datetime
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return time.time()


def _resolve_movie_title(tmdb_id: Optional[int], fallback_title: str) -> str:
    """Round 15 — Resolve canonical title từ tmdb_id (TMDB EN) thay vì title Spring gửi (có thể là OPHIM VN).

    Lookup theo `id` (= tmdb_id cho movies, hoặc TV_OFFSET+tmdb_id cho series)
    hoặc `tmdb_numeric_id` (raw TMDB id) trong final_metadata.csv.
    Nếu không tìm thấy → giữ fallback_title (Spring gửi qua field `movie`).
    """
    if tmdb_id is None:
        return fallback_title
    try:
        match = df[(df["id"] == tmdb_id) | (df.get("tmdb_numeric_id") == tmdb_id)]
        if not match.empty:
            canonical = str(match.iloc[0]["title"]).strip()
            if canonical:
                return canonical
    except Exception as e:
        logging.debug("resolve_movie_title fail tmdb_id=%s: %s", tmdb_id, e)
    return fallback_title


async def post_user_comment(body: CommentEventRequest):
    """Round 15 — ingest comment text từ Spring Boot.

    Comment được lưu vào behavior_store như action="comment" với field
    `content` chứa text. LLM profile builder (nightly batch) sẽ dùng
    content để extract themes/sentiment cho user.
    """
    try:
        if not body.content or not body.content.strip():
            return {"ok": False, "reason": "empty_content"}
        b = {
            "movie": _resolve_movie_title(body.tmdb_id, body.movie),
            "action": "comment",
            "content": body.content.strip()[:500],  # cap 500 chars
            "parent_id": body.parent_id,
            "ts": _parse_recorded_ts(body.recorded_at),
        }
        behaviors = behavior_store.append_behavior(body.user_id, b)
        _r49_invalidate_user_caches(body.user_id)
        return {"ok": True, "user_id": body.user_id, "behaviors_count": len(behaviors)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def post_user_rating(body: RatingEventRequest):
    """Round 15 — ingest rating 1-5 sao từ Spring Boot.

    Convert 1-5 → 0-10 scale (Python convention used in recommendation_v2).
    Map sang action="like" (star>=4), "dislike" (star<=2), "watch" (3).
    """
    try:
        if body.star < 1 or body.star > 5:
            raise HTTPException(status_code=400, detail="star must be 1..5")
        rating_10 = float(body.star) * 2.0
        if body.star >= 4:
            action = "like"
        elif body.star <= 2:
            action = "dislike"
        else:
            action = "watch"
        b = {
            "movie": _resolve_movie_title(body.tmdb_id, body.movie),
            "action": action,
            "rating": rating_10,
            "ts": _parse_recorded_ts(body.recorded_at),
        }
        behaviors = behavior_store.append_behavior(body.user_id, b)
        _r49_invalidate_user_caches(body.user_id)
        return {"ok": True, "user_id": body.user_id, "behaviors_count": len(behaviors)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def post_recommendations_feedback(body: RecommendationFeedbackRequest):
    """Round 30-B — log per-card feedback từ frontend recommendation surface.

    Foundation cho R31 calibration training. Append-only JSONL với hashed
    user_id + query_hash để privacy + sau này join với v2_telemetry.
    """
    from backend import recommendation_feedback_store as rec_fb
    try:
        canonical_title = _resolve_movie_title(body.tmdb_id, body.movie)
        recorded_ts = _parse_recorded_ts(body.recorded_at) if body.recorded_at else None
        entry = rec_fb.append_feedback(
            user_id=body.user_id,
            query=body.query,
            query_hash=body.query_hash,
            title=canonical_title,
            tmdb_id=body.tmdb_id,
            rank_position=body.rank_position,
            action=body.action,
            dwell_ms=body.dwell_ms,
            score_at_time=body.score_at_time,
            session_id=body.session_id,
            intent_class=body.intent_class,
            recorded_ts=recorded_ts,
            extra=body.extra,
        )
        return {"ok": True, "recorded": True, "query_hash": entry.get("query_hash")}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


for _path in ("/user/behavior", "/api/user/behavior"):
    app.add_api_route(_path, post_user_behavior, methods=["POST"], tags=["user"])

for _path in ("/user/feedback", "/api/user/feedback"):
    app.add_api_route(_path, post_user_feedback, methods=["POST"], tags=["user"])

# Round 30-B — recommendation-specific feedback (CTR/dwell/skip per card).
for _path in ("/recommendations/feedback", "/api/recommendations/feedback"):
    app.add_api_route(_path, post_recommendations_feedback, methods=["POST"], tags=["recommendations"])


# Round 19 — Admin-triggered LLM profile rebuild (1 user). Cronjob nightly đã
# rebuild user active 24h; endpoint này cho admin force rebuild bất kỳ user_id
# ngoài lịch (debug / sửa profile lệch). Spring controller gate ADMIN role.
@app.post("/api/admin/recsys/profile/rebuild", tags=["admin"])
async def admin_rebuild_user_profile(user_id: str, force: bool = True, min_behaviors: int = 1):
    import asyncio
    from scripts.augment_user_profiles import rebuild_single_user_profile
    result = await asyncio.to_thread(rebuild_single_user_profile, user_id, force, min_behaviors)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "rebuild_failed"))
    # Invalidate user-side caches (taste vector / axis vector) — R49-D pattern.
    try:
        from backend.user_taste_vector import invalidate as _invalidate_taste
        _invalidate_taste(user_id)
    except Exception:
        pass
    try:
        from backend.user_axis_vector import invalidate as _invalidate_axis
        _invalidate_axis(user_id)
    except Exception:
        pass
    return result

# Round 15 — Spring Boot forwards comment + rating events here.
for _path in ("/user/comment", "/api/user/comment"):
    app.add_api_route(_path, post_user_comment, methods=["POST"], tags=["user"])

for _path in ("/user/rating", "/api/user/rating"):
    app.add_api_route(_path, post_user_rating, methods=["POST"], tags=["user"])

for _path in ("/user/related", "/api/user/related"):
    app.add_api_route(_path, post_user_related, methods=["POST"], tags=["user"])

for _path in ("/user/related", "/api/user/related"):
    app.add_api_route(_path, delete_user_related, methods=["DELETE"], tags=["user"])

for _path in ("/user/profile/{user_id}", "/api/user/profile/{user_id}"):
    app.add_api_route(_path, get_user_profile, methods=["GET"], tags=["user"])

for _path in ("/user/profile-advanced/{user_id}", "/api/user/profile-advanced/{user_id}"):
    app.add_api_route(_path, get_user_profile_advanced, methods=["GET"], tags=["user"])

for _path in ("/user/preferences", "/api/user/preferences"):
    app.add_api_route(_path, post_user_preferences, methods=["POST"], tags=["user"])
