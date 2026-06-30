"""
Phase 3 — Collaborative Filtering embedding loader.

Đọc ma trận embedding user/item do scripts/train_lightgcn.py train rồi
expose API gọn cho personalized_rerank:

    cf = CFEmbeddings.load_default()
    scores = cf.score("ml_23", ["Inception", "Tenet", ...])  # dict[title -> 0..1]

Nếu file chưa tồn tại → CFEmbeddings.available() trả False; caller skip.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DIR = _ROOT / "Data" / "cf_embeddings"


def _norm_title(t: str) -> str:
    s = (t or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


class CFEmbeddings:
    def __init__(self, emb_dir: Path):
        self.dir = Path(emb_dir)
        self._user_emb: Optional[np.ndarray] = None
        self._item_emb: Optional[np.ndarray] = None
        self._user_idx: Dict[str, int] = {}
        self._item_idx: Dict[str, int] = {}
        self._meta: Dict = {}
        self._lock = threading.Lock()
        self._loaded = False

    @classmethod
    def load_default(cls) -> "CFEmbeddings":
        inst = cls(_DEFAULT_DIR)
        inst.try_load()
        return inst

    def available(self) -> bool:
        return self._loaded and self._user_emb is not None and self._item_emb is not None

    def try_load(self) -> bool:
        with self._lock:
            if self._loaded:
                return self.available()
            ue = self.dir / "user_emb.npy"
            ie = self.dir / "item_emb.npy"
            ui = self.dir / "user_index.json"
            ii = self.dir / "item_index.json"
            meta = self.dir / "meta.json"
            if not (ue.is_file() and ie.is_file() and ui.is_file() and ii.is_file()):
                log.info("CF embeddings chưa có (%s) — skip.", self.dir)
                self._loaded = True
                return False
            try:
                self._user_emb = np.load(ue)
                self._item_emb = np.load(ie)
                self._user_idx = {str(k): int(v) for k, v in
                                  json.loads(ui.read_text(encoding="utf-8")).items()}
                self._item_idx = {str(k): int(v) for k, v in
                                  json.loads(ii.read_text(encoding="utf-8")).items()}
                if meta.is_file():
                    self._meta = json.loads(meta.read_text(encoding="utf-8"))
                self._loaded = True
                log.info("CF loaded: %d users × %d items × %dd (from %s)",
                         self._user_emb.shape[0], self._item_emb.shape[0],
                         self._user_emb.shape[1], self.dir.name)
                return True
            except Exception as e:
                log.warning("CF load fail: %s", e)
                self._loaded = True
                return False

    def has_user(self, user_id: str) -> bool:
        return self.available() and str(user_id) in self._user_idx

    def score(self, user_id: str, item_titles: Iterable[str]) -> Dict[str, float]:
        """Trả {title -> cosine_score 0..1}. Title không có trong index → 0."""
        if not self.available():
            return {t: 0.0 for t in item_titles}
        uid = str(user_id)
        u_row = self._user_idx.get(uid)
        if u_row is None:
            return {t: 0.0 for t in item_titles}
        u_vec = self._user_emb[u_row]
        u_norm = float(np.linalg.norm(u_vec)) or 1.0
        out: Dict[str, float] = {}
        titles = list(item_titles)
        rows: List[int] = []
        keep_titles: List[str] = []
        for t in titles:
            r = self._item_idx.get(_norm_title(t))
            if r is None:
                out[t] = 0.0
            else:
                rows.append(r)
                keep_titles.append(t)
        if rows:
            mat = self._item_emb[rows]
            denom = np.linalg.norm(mat, axis=1).clip(min=1e-9)
            cos = (mat @ u_vec) / (denom * u_norm)
            cos = (cos + 1.0) * 0.5
            for t, c in zip(keep_titles, cos.tolist()):
                out[t] = float(c)
        return out


_singleton: Optional[CFEmbeddings] = None
_singleton_lock = threading.Lock()


def get_cf() -> CFEmbeddings:
    """Singleton — load 1 lần ở first call (lazy)."""
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = CFEmbeddings.load_default()
    return _singleton
