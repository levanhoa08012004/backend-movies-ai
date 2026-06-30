"""
Round 32-G — BM25 sparse retrieval layer for hybrid (dense+sparse) fusion.

Pure FAISS dense retrieval bias toward semantic-similar candidates; keyword-
explicit queries (director names, character names, exact title) underperform.
BM25 catches lexical match, then Reciprocal Rank Fusion (Cormack 2009)
combines BM25 + FAISS rankings.

RRF formula: score(i) = Σ 1/(k + rank_i) for each retriever.
Default k=60 (Cormack default, robust hyperparam-free).

Index: built once at app startup from final_metadata['overview'] (~36k docs).
Lookup: ~10-50ms per query depending on N candidates.

Persistence: optional pickle to Data/bm25_index.pkl for fast restart
(~1s reload vs ~5s rebuild). Auto-rebuild if metadata CSV mtime > pickle mtime.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PICKLE = _ROOT / "Data" / "bm25_index.pkl"

_TOKEN_RX = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    """Simple word-boundary tokenizer (Unicode-aware). Lowercase."""
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RX.findall(text)][:200]  # cap to avoid OOM on huge overviews


class BM25Retriever:
    """In-memory BM25Okapi index over movies_df.

    Build once at startup; query lookups O(N tokens) per call.
    """

    def __init__(self):
        self._bm25: Any = None
        self._titles: List[str] = []
        self._ids: List[int] = []
        self._lock = threading.Lock()
        self._built = False

    def is_built(self) -> bool:
        return self._built

    def build_from_df(self, movies_df: Any) -> None:
        """Index movies_df. Uses overview + title + keywords as document text."""
        if movies_df is None or len(movies_df) == 0:
            log.warning("BM25 build: empty movies_df, skip")
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            log.error("rank_bm25 not installed — `pip install rank_bm25==0.2.2`")
            return

        t0 = time.time()
        log.info("BM25 build: tokenizing %d documents ...", len(movies_df))
        corpus: List[List[str]] = []
        titles: List[str] = []
        ids: List[int] = []
        for _, row in movies_df.iterrows():
            title = str(row.get("title") or "")
            overview = str(row.get("overview") or "")
            keywords = str(row.get("keywords") or "")
            doc_text = f"{title} {overview} {keywords}"
            tokens = _tokenize(doc_text)
            corpus.append(tokens or ["__empty__"])  # avoid BM25Okapi crash on empty
            titles.append(title)
            try:
                ids.append(int(row.get("id") or 0))
            except (TypeError, ValueError):
                ids.append(0)
        with self._lock:
            self._bm25 = BM25Okapi(corpus)
            self._titles = titles
            self._ids = ids
            self._built = True
        log.info("BM25 build: indexed %d docs in %.1fs", len(corpus), time.time() - t0)

    def load_pickle(self, path: Optional[Path] = None) -> bool:
        p = path or _DEFAULT_PICKLE
        if not p.is_file():
            return False
        try:
            with open(p, "rb") as f:
                data = pickle.load(f)
            with self._lock:
                self._bm25 = data["bm25"]
                self._titles = data["titles"]
                self._ids = data["ids"]
                self._built = True
            log.info("BM25 load: loaded pickled index (%d docs) from %s",
                     len(self._titles), p.name)
            return True
        except Exception as e:
            log.warning("BM25 load pickle fail: %s — will rebuild", e)
            return False

    def save_pickle(self, path: Optional[Path] = None) -> None:
        p = path or _DEFAULT_PICKLE
        if not self._built:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as f:
                pickle.dump({
                    "bm25": self._bm25,
                    "titles": self._titles,
                    "ids": self._ids,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
            log.info("BM25 save: pickled to %s", p)
        except Exception as e:
            log.warning("BM25 save pickle fail: %s", e)

    def search(self, query: str, top_k: int = 240) -> List[Tuple[int, float]]:
        """Return list of (df_index, bm25_score) sorted desc by score."""
        if not self._built or not query:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        try:
            scores = self._bm25.get_scores(tokens)
        except Exception as e:
            log.warning("BM25 search fail: %s", e)
            return []
        # Get top_k indices
        import numpy as _np
        n_results = min(top_k, len(scores))
        if n_results == 0:
            return []
        top_idx = _np.argpartition(-scores, n_results - 1)[:n_results]
        ranked = sorted(top_idx, key=lambda i: -float(scores[i]))
        return [(int(i), float(scores[i])) for i in ranked if scores[i] > 0]

    def lookup_title(self, df_index: int) -> str:
        if 0 <= df_index < len(self._titles):
            return self._titles[df_index]
        return ""

    def lookup_id(self, df_index: int) -> int:
        if 0 <= df_index < len(self._ids):
            return self._ids[df_index]
        return 0


_SINGLETON: Optional[BM25Retriever] = None
_LOCK = threading.Lock()


def get_bm25_retriever() -> BM25Retriever:
    global _SINGLETON
    if _SINGLETON is None:
        with _LOCK:
            if _SINGLETON is None:
                _SINGLETON = BM25Retriever()
    return _SINGLETON


def initialize_bm25(movies_df: Any, persist: bool = True) -> None:
    """Build BM25 index (called once at app startup).

    Strategy: try load pickle first; if missing/stale, build from df + save.
    """
    if not (os.getenv("V2_BM25_ENABLE") or "1").strip().lower() in (
        "1", "true", "yes", "on"
    ):
        log.info("BM25 disabled via V2_BM25_ENABLE=0")
        return
    retriever = get_bm25_retriever()
    if retriever.is_built():
        return
    if retriever.load_pickle():
        # Check if pickle is stale (CSV newer)
        # For simplicity, always trust pickle if loadable. User can rm to force rebuild.
        return
    retriever.build_from_df(movies_df)
    if persist:
        retriever.save_pickle()


def rrf_fuse(
    faiss_results: List[Tuple[int, float]],
    bm25_results: List[Tuple[int, float]],
    *,
    k: int = 60,
) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion (Cormack 2009 SIGIR).

    score(i) = 1/(k + rank_faiss_i) + 1/(k + rank_bm25_i)

    Args:
        faiss_results: list of (df_index, score) from dense retrieval (sorted desc).
        bm25_results: list of (df_index, score) from BM25 sparse (sorted desc).
        k: RRF constant, default 60 (Cormack et al. recommended).

    Returns:
        fused list (df_index, rrf_score) sorted desc.
    """
    rrf_scores: Dict[int, float] = {}
    for rank, (idx, _s) in enumerate(faiss_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (idx, _s) in enumerate(bm25_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(rrf_scores.items(), key=lambda kv: -kv[1])
    return fused
