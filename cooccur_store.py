"""
Round 26-C — Item-Item Co-occurrence Backstop (replace LightGCN).

LightGCN trained trên 478 edges → near-random output. Bypass: build offline
co-watch matrix (movies pair nếu ≥2 user co-watched, rating≥3 OR
watch_ratio≥0.5); rank-time boost candidate co-occurring với reference_films.

Generic — không curate per-genre. Matrix built bằng scripts/build_cooccur.py
weekly. Schema:
    {"version": "v1", "min_support": 2,
     "matrix": {"title_a": {"title_b": co_count, ...}, ...}}

Lookup O(1) dict, negligible runtime cost.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PATH = _ROOT / "Data" / "cooccur_matrix.json"


# R40-B — Title normalization for behavior + content cooccur lookup.
# Behavior cooccur was built from user_behavior_history which has VN slugs
# (e.g. "khoi-mau-bao"); candidate titles come EN ("Inception"). Even within
# EN, "The Banquet" vs "Banquet" and "Crouching Tiger, Hidden Dragon" vs
# "Crouching Tiger Hidden Dragon" cause mismatch. Strip article prefix +
# punctuation + accents to normalize both sides before comparison.
_TITLE_ARTICLE_RX = re.compile(r"^(the|a|an)\s+", re.I)
_TITLE_PUNCT_RX = re.compile(r"[^a-z0-9\s]+")
_TITLE_WS_RX = re.compile(r"\s+")


def _normalize_title(t: str) -> str:
    if not t:
        return ""
    s = unicodedata.normalize("NFKD", str(t).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = _TITLE_ARTICLE_RX.sub("", s)
    s = _TITLE_PUNCT_RX.sub(" ", s)
    s = _TITLE_WS_RX.sub(" ", s).strip()
    return s


def _norm_enabled() -> bool:
    return (os.getenv("V2_COOCCUR_NORMALIZE_TITLES") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    )


class CooccurStore:
    """In-memory item-item co-occurrence lookup.

    Title keys are stored case-folded (lower) để khớp bất kể casing
    inconsistency giữa behavior_history.json và FAISS metadata.
    """

    def __init__(self, path: Optional[str] = None):
        self._path = Path(path) if path else _DEFAULT_PATH
        self._matrix: Dict[str, Dict[str, int]] = {}
        # R40-B: secondary index from normalized title → raw lowercase key.
        # Falls back when raw lookup misses (article/accent/punct mismatch).
        self._norm_index: Dict[str, str] = {}
        self._max_count: int = 1
        self._loaded: bool = False
        self._lock = threading.Lock()
        self._mtime: float = 0.0

    def _resolve_key(self, title: str) -> Optional[str]:
        """R40-B — Try raw lowercase first; on miss + V2_COOCCUR_NORMALIZE_TITLES,
        fallback to normalized lookup via secondary index."""
        if not title:
            return None
        raw = str(title).strip().lower()
        if raw in self._matrix:
            return raw
        if _norm_enabled():
            n = _normalize_title(title)
            if n and n in self._norm_index:
                return self._norm_index[n]
        return None

    def _load_if_needed(self) -> None:
        if not self._path.is_file():
            return
        try:
            mt = self._path.stat().st_mtime
        except OSError:
            return
        if self._loaded and mt == self._mtime:
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            log.warning("CooccurStore load fail: %s", e)
            return
        matrix = data.get("matrix") or {}
        # Normalize keys → lowercase
        norm: Dict[str, Dict[str, int]] = {}
        global_max = 1
        for a, inner in matrix.items():
            if not isinstance(inner, dict):
                continue
            al = str(a).strip().lower()
            if not al:
                continue
            row: Dict[str, int] = {}
            for b, cnt in inner.items():
                try:
                    c_int = int(cnt)
                except (TypeError, ValueError):
                    continue
                if c_int <= 0:
                    continue
                bl = str(b).strip().lower()
                if not bl or bl == al:
                    continue
                row[bl] = c_int
                if c_int > global_max:
                    global_max = c_int
            if row:
                norm[al] = row
        # R40-B: build normalized → raw index for fallback lookup.
        norm_index: Dict[str, str] = {}
        for raw_key in norm:
            nk = _normalize_title(raw_key)
            if nk and nk not in norm_index:
                norm_index[nk] = raw_key
        with self._lock:
            self._matrix = norm
            self._norm_index = norm_index
            self._max_count = max(1, global_max)
            self._loaded = True
            self._mtime = mt
        log.info(
            "CooccurStore loaded: %d title-rows, max_count=%d, norm_index=%d",
            len(self._matrix), self._max_count, len(self._norm_index),
        )

    def get_neighbors(self, title: str, top_k: int = 20) -> List[Tuple[str, int]]:
        """Top neighbors by co-watch count."""
        self._load_if_needed()
        if not self._loaded:
            return []
        key = self._resolve_key(title)
        if not key:
            return []
        row = self._matrix.get(key) or {}
        return sorted(row.items(), key=lambda kv: -kv[1])[: max(1, int(top_k))]

    def co_score(
        self, candidate_title: str, reference_titles: List[str],
    ) -> float:
        """Σ count(candidate, ref) / max_count, normalized 0..1.

        Returns 0.0 nếu candidate hoặc references rỗng / không có co-occur.
        R40-B: when V2_COOCCUR_NORMALIZE_TITLES=1, lookup falls back via
        normalized title index when raw match misses.
        """
        self._load_if_needed()
        if not self._loaded:
            return 0.0
        cand_key = self._resolve_key(candidate_title)
        if not cand_key or not reference_titles:
            return 0.0
        cand_row = self._matrix.get(cand_key)
        if not cand_row:
            return 0.0
        total = 0
        for r in reference_titles:
            rk = self._resolve_key(r)
            if rk and rk in cand_row:
                total += cand_row[rk]
        return min(1.0, float(total) / float(self._max_count))

    def stats(self) -> Dict[str, Any]:
        self._load_if_needed()
        with self._lock:
            return {
                "loaded": self._loaded,
                "title_rows": len(self._matrix),
                "max_count": self._max_count,
                "path": str(self._path),
            }


_SINGLETON: Optional[CooccurStore] = None
_LOCK = threading.Lock()


def get_cooccur_store() -> CooccurStore:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = CooccurStore()
    return _SINGLETON


# Round 32-D — Content-based item-item similarity store (BGE embedding cosine).
# Parallel to behavior CooccurStore. Use case: when behavior cooccur=0 (sparse
# data on non-Western films), content fallback lifts canonically similar films
# (e.g. Crouching Tiger ↔ Brotherhood of Blades both have "morally complex
# wuxia conspiracy" semantic signature even if no MovieLens user co-watched).
#
# Schema: same as behavior matrix but values are similarity floats [0..1]
# stored as ints*1000 for compactness, or directly as floats.
class ContentCooccurStore:
    """In-memory item-item content similarity (BGE cosine top-N neighbors).

    Distinct from behavior CooccurStore: signal source is item embedding
    similarity, not user co-watch counts. Useful for cold-start users +
    sparse-data domains.
    """

    def __init__(self, path: Optional[str] = None):
        self._path = Path(path) if path else (_ROOT / "Data" / "content_cooccur_matrix.json")
        self._matrix: Dict[str, Dict[str, float]] = {}
        # R40-B: normalized → raw fallback index.
        self._norm_index: Dict[str, str] = {}
        self._loaded: bool = False
        self._lock = threading.Lock()
        self._mtime: float = 0.0

    def _resolve_key(self, title: str) -> Optional[str]:
        if not title:
            return None
        raw = str(title).strip().lower()
        if raw in self._matrix:
            return raw
        if _norm_enabled():
            n = _normalize_title(title)
            if n and n in self._norm_index:
                return self._norm_index[n]
        return None

    def _load_if_needed(self) -> None:
        if not self._path.is_file():
            return
        try:
            mt = self._path.stat().st_mtime
        except OSError:
            return
        if self._loaded and mt == self._mtime:
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            log.warning("ContentCooccurStore load fail: %s", e)
            return
        matrix = data.get("matrix") or {}
        norm: Dict[str, Dict[str, float]] = {}
        for a, inner in matrix.items():
            if not isinstance(inner, dict):
                continue
            al = str(a).strip().lower()
            if not al:
                continue
            row: Dict[str, float] = {}
            for b, sim in inner.items():
                try:
                    s_f = float(sim)
                except (TypeError, ValueError):
                    continue
                if s_f <= 0:
                    continue
                bl = str(b).strip().lower()
                if not bl or bl == al:
                    continue
                row[bl] = min(1.0, max(0.0, s_f))
            if row:
                norm[al] = row
        # R40-B: build norm index.
        norm_index: Dict[str, str] = {}
        for raw_key in norm:
            nk = _normalize_title(raw_key)
            if nk and nk not in norm_index:
                norm_index[nk] = raw_key
        with self._lock:
            self._matrix = norm
            self._norm_index = norm_index
            self._loaded = True
            self._mtime = mt
        log.info(
            "ContentCooccurStore loaded: %d title-rows from %s, norm_index=%d",
            len(self._matrix), self._path.name, len(self._norm_index),
        )

    def co_score(
        self, candidate_title: str, reference_titles: List[str],
    ) -> float:
        """Avg(sim(candidate, ref) for ref in references). Returns 0.0 nếu empty.
        R40-B: norm-index fallback when raw lookup misses."""
        self._load_if_needed()
        if not self._loaded:
            return 0.0
        cand_key = self._resolve_key(candidate_title)
        if not cand_key or not reference_titles:
            return 0.0
        cand_row = self._matrix.get(cand_key)
        if not cand_row:
            return 0.0
        sims: List[float] = []
        for r in reference_titles:
            rk = self._resolve_key(r)
            if rk and rk in cand_row:
                sims.append(cand_row[rk])
        if not sims:
            return 0.0
        # Use max (most-similar ref dominates) thay vì avg — single strong sim
        # đáng tin hơn average dilution với weak sims.
        return max(sims)

    def stats(self) -> Dict[str, Any]:
        self._load_if_needed()
        with self._lock:
            return {
                "loaded": self._loaded,
                "title_rows": len(self._matrix),
                "path": str(self._path),
            }


_CONTENT_SINGLETON: Optional[ContentCooccurStore] = None


def get_content_cooccur_store() -> ContentCooccurStore:
    global _CONTENT_SINGLETON
    if _CONTENT_SINGLETON is None:
        with _LOCK:
            if _CONTENT_SINGLETON is None:
                _CONTENT_SINGLETON = ContentCooccurStore()
    return _CONTENT_SINGLETON
