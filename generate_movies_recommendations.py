import difflib
import logging
import math
import os
import re
import unicodedata
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from sklearn.cluster import KMeans as _SKLearnKMeans
except ImportError:  # pragma: no cover
    _SKLearnKMeans = None


def _truthy_env(name: str) -> bool:
    v = (os.getenv(name) or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _behavior_recency_decay_factor(recency_days: float) -> float:
    """Giảm trọng số hành vi theo thời gian: half-life (ưu tiên) hoặc exp(-λ·days)."""
    rd = float(max(0.0, recency_days))
    hl_raw = (os.getenv("BEHAVIOR_RECENCY_HALF_LIFE_DAYS") or "").strip()
    if hl_raw:
        try:
            hl = float(hl_raw)
            if hl > 0.02:
                lam = math.log(2.0) / hl
                return math.exp(-lam * rd)
        except ValueError:
            pass
    try:
        lam = float(os.getenv("BEHAVIOR_RECENCY_DECAY_LAMBDA", "0.1") or 0.1)
    except ValueError:
        lam = 0.1
    lam = max(0.0, lam)
    return math.exp(-lam * rd)


def recommend_fast_mode() -> bool:
    """Chế độ nhanh: ít ANN, một vector truy vấn, nhúng phim nhẹ (1 blob), chỉ giải thích sau top_k."""
    return _truthy_env("RECOMMEND_FAST")


def recommend_single_ann_query() -> bool:
    return recommend_fast_mode() or _truthy_env("SINGLE_QUERY_ANN_ONLY")


def recommend_defer_ranking_reasons() -> bool:
    return recommend_fast_mode() or _truthy_env("DEFER_RANKING_REASONS")


def recommend_quick_movie_embed() -> bool:
    """1× embed_query(blob) cho mỗi ứng viên thay vì 4 facet embed_documents."""
    if _truthy_env("FAST_FULL_FACET_EMBED"):
        return False
    return recommend_fast_mode() or _truthy_env("QUICK_MOVIE_EMBED")


def recommend_ann_candidate_cap() -> Optional[int]:
    raw = (os.getenv("ANN_CANDIDATE_CAP") or "").strip()
    if raw:
        try:
            return max(12, min(400, int(raw)))
        except ValueError:
            pass
    if recommend_fast_mode():
        try:
            return max(36, min(220, int(os.getenv("FAST_ANN_CAP", "92") or 92)))
        except ValueError:
            return 92
    return None


class MovieRecommender:
    """
    Build weighted recommendations from user behaviors + similar users.

    Trọng số hành vi (tóm tắt):
    - rate (có sao): tín hiệu có dấu quanh 3★, giống công thức centered trong _behavior_weight.
    - like / dislike: có cơ sở dương/âm; sao kèm theo làm tăng cường cùng chiều (like + sao cao mạnh hơn;
      dislike + sao thấp mạnh hơn) — không cộng rating dương chung chung lên dislike.
    - watch: cơ bản +1 (đã xem → ưu tiên đưa vào query embedding); nếu có rating thì dùng tín hiệu centered
      yếu hơn rate (để phân biệt “chấm rõ” vs “xem kèm sao”).
    - Cùng một phim vừa like vừa dislike: gộp theo _merge_polar_conflicts (ưu tiên sự kiện polar gần đây hơn).

    Embedding path (khi có `embeddings`): vector phim = blend genre + keyword (reweight GOOD/BAD) + plot + **tone**
    (chuẩn hoá từng nhánh); query_vec = normalize(pos_vec − λ×neg_vec) với λ=QUERY_NEG_WEIGHT (mặc định ~1.05, tối đa 1.45);
    behavior_boost (ứng viên) = pos_boost − BEHAVIOR_EMBED_NEG_COEF×neg_boost (mặc định ~1.0,
    trước đây 0.5); cosine với embedding từng phim lịch sử.
    """

    # Trọng số faceted (đồng bộ với FAISS trong main.py).
    # Tone tăng 0.10→0.18 để counter case "Vincenzo campy" vs "Memories of Murder grounded"
    # (cùng keyword corruption/revenge nhưng tone khác hẳn). Giảm keywords 0.24→0.20 + plot
    # 0.50→0.46 để tổng vẫn = 1.0.
    _FACET_W_GENRE = 0.16
    _FACET_W_KEYWORD = 0.20
    _FACET_W_PLOT = 0.46
    _FACET_W_TONE = 0.18

    # Keyword làm lệch cluster spy/action trong metadata (Tenet, …) — giảm trọng số embed.
    _BAD_EMBED_KEYWORDS = frozenset(
        {
            "spy",
            "espionage",
            "assassin",
            "terrorist",
            "terrorism",
            "mission",
            "operative",
            "cia",
            "agent",
        }
    )
    # Keyword “cơ chế” (dream/time/reality…) — lặp mạnh trong embed; tách khỏi cluster dark/horror.
    _GOOD_EMBED_KEYWORDS_STRONG = frozenset(
        {
            "dream",
            "memory",
            "parallel",
            "subconscious",
            "time",
            "timeloop",
            "timetravel",
            "reality",
            "bending",
            "surreal",
        }
    )
    # Triết lý / tâm lý chung — nhẹ hơn (tránh kéo cùng existential depression + horror).
    _GOOD_EMBED_KEYWORDS_SOFT = frozenset(
        {
            "psychological",
            "philosophical",
            "existential",
            "consciousness",
            "mind",
        }
    )

    # Giảm match giả kiểu địa danh / bối cảnh (embassy, paris…) — chỉ giữ keyword “chủ đề”.
    _THEME_SUBSTR = (
        "dream",
        "psycholog",
        "parallel",
        "universe",
        "mind",
        "surreal",
        "timetravel",
        "time",
        "memory",
        "subconscious",
        "existential",
        "science",
        "fiction",
        "scifi",
        "twist",
        "reality",
        "noir",
        "romance",
        "comedy",
        "mystery",
        "alternate",
        "consciousness",
        "delusion",
        "bending",
        "hallucin",
    )
    # Không coi là “taste keyword” ưu tiên — hay đi kèm horror/dark.
    _DARK_LEANING_SUBSTR = (
        "insan",
        "paranoi",
        "nightmar",
        "demon",
        "exorc",
        "gore",
        "torture",
        "suicid",
        "depress",
    )
    # Genre “nông” — không đưa vào vùng taste token (tránh mọi phim action cùng được bonus).
    _SHALLOW_GENRE_TOKENS = frozenset({"action", "adventure", "war", "blockbuster", "spy"})

    # Heist / vault / bank-job — tránh keyword trap khi user thực sự nghiêng romance-light caper.
    _HEIST_SURFACE_SUBSTR = (
        "heist",
        "bankrobber",
        "bankrobbery",
        "bankheist",
        "jewelheist",
        "jewelryheist",
        "safecrack",
        "safecracker",
        "armoredcar",
        "vault",
        "onelastjob",
        "lastjob",
        "hostagesituation",
        "copsandrobbers",
        "gangofthieves",
    )

    _LOCATION_NOISE_SUBSTR = (
        "paris",
        "rome",
        "london",
        "embassy",
        "france",
        "italy",
        "california",
        "york",
        "hotel",
        "airport",
        "beach",
        "city",
        "street",
        "travel",
        "europe",
        "america",
        "basedon",
        "based",
        "island",
        "vatican",
    )

    # Hành vi coi như user đã xem / đã chấm — không gợi ý lại phim đó.
    _ALREADY_SEEN_ACTIONS = frozenset({"watch", "rate", "like", "dislike"})

    ACTION_WEIGHTS = {
        "watch": 1.0,
        "click": 0.25,
        "like": 1.2,
        "dislike": -0.8,
        "rate": 1.1,
        "search": 0.35,
        "wishlist": 0.7,
    }

    #     linear_rank = W_BEHAVIOR*boost̃ + W_EMB*embedding_sim + W_QUALITY*(score/10) + W_POP*pop_term + persona + bonus_từ_khoá;
    # ranking_score (hiển thị) = sigmoid(3 * linear_rank).
    # Giảm mặc định để tránh "boost ảo" (phim na ná keyword leo rank)
    _W_BEHAVIOR_DEFAULT = 0.15
    _W_EMBEDDING_SIM = 0.25
    _W_QUALITY = 0.10
    _W_POP_LOG = 0.10
    _SIGMOID_K = 3.0
    _DIV_PEN_GENRE = 0.08
    _DIV_PEN_DIRECTOR = 0.18
    # Cosine(ứng viên, phim ghét) cao → loại khỏi pool.
    _NEG_DROP_SIM_THRESHOLD = 0.32
    # Giới hạn UX: không nhồi top toàn horror/anime/...
    _DIV_MAX_PER_CLUSTER = 3
    # Số phim tối đa cùng main_genre bucket (sci-fi, romance, horror, …) trong top.
    _DIV_MAX_PER_MAIN_GENRE = 3
    _DIV_GENRE_SOFT_PEN = 0.05
    _GENRE_GENERIC_FOR_EXPLAIN = frozenset({"drama"})
    # Nhiều sở thích: KMeans trên embedding phim dương, retrieve theo từng centroid rồi merge.
    _USER_INTEREST_K = 3
    _USER_CLUSTER_MIN_POSITIVES = 2

    @staticmethod
    def _w_behavior() -> float:
        try:
            raw = (os.getenv("RANK_W_BEHAVIOR") or "").strip()
            v = float(raw) if raw else MovieRecommender._W_BEHAVIOR_DEFAULT
            # Chặn weight behavior quá cao gây kéo lệch domain.
            return max(0.08, min(0.30, v))
        except ValueError:
            return MovieRecommender._W_BEHAVIOR_DEFAULT

    @staticmethod
    def _query_neg_weight() -> float:
        """pos_vec − λ·neg_vec — λ cao hơn → đẩy mạnh tránh gu phim ghét (vd. talky drama)."""
        try:
            return max(
                0.35,
                min(1.45, float(os.getenv("QUERY_NEG_WEIGHT", "1.05") or 1.05)),
            )
        except ValueError:
            return 1.05

    @staticmethod
    def _effective_behavior_boost_tanh(raw_bb: float) -> float:
        """Nén boost cực đoan — một phim neo không kéo cả cụm."""
        if (os.getenv("BEHAVIOR_BOOST_TANH") or "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            # Clamp cứng theo đề xuất: tránh raw boost quá lớn dominate score.
            return max(-1.0, min(1.0, float(raw_bb)))
        # Dùng tanh "gắt" hơn và kẹp về [-1,1].
        t = math.tanh(float(raw_bb))
        return max(-1.0, min(1.0, t))

    def __init__(self, soups, vector_db, embeddings=None, movies_df=None):
        self.soups = soups
        self.vector_db = vector_db
        self.embeddings = embeddings
        self.movies_df = movies_df
        self._movies_by_title = {}
        self._movies_rows_by_title: Dict[str, List[Dict[str, Any]]] = {}
        if movies_df is not None and hasattr(movies_df, "iterrows"):
            try:
                groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for _, r in movies_df.iterrows():
                    rd = r.to_dict()
                    t = str(rd.get("title", "")).strip()
                    if not t:
                        continue
                    groups[t].append(rd)
                self._movies_rows_by_title = {k: list(v) for k, v in groups.items()}
                self._movies_by_title = {}
                for tkey, lst in self._movies_rows_by_title.items():
                    self._movies_by_title[tkey] = MovieRecommender._pick_default_movie_row(lst)
            except (TypeError, AttributeError, KeyError):
                self._movies_by_title = {}
                self._movies_rows_by_title = {}
        self._titles = [str(t) for t in soups.index]
        self._lower_to_title = {str(title).lower(): title for title in soups.index}

    @staticmethod
    def _movie_row_quality_score(d: Dict[str, Any]) -> float:
        try:
            va = float(d.get("vote_average") if d.get("vote_average") is not None else d.get("score") or 0.0)
        except (TypeError, ValueError):
            va = 0.0
        try:
            p = float(d.get("popularity") or 0.0)
        except (TypeError, ValueError):
            p = 0.0
        return max(0.0, va) * math.log1p(max(p, 0.001))

    @staticmethod
    def _pick_default_movie_row(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {}
        if len(rows) == 1:
            return dict(rows[0])
        return dict(max(rows, key=lambda d: MovieRecommender._movie_row_quality_score(d)))

    @staticmethod
    def _norm_tokens_for_overlap(text: str) -> Set[str]:
        return {t for t in re.split(r"[^\w]+", str(text).lower()) if len(t) >= 3}

    @staticmethod
    def _row_text_for_match(d: Dict[str, Any]) -> str:
        return f"{d.get('overview') or ''} {d.get('keywords') or ''} {d.get('genres') or ''}"

    def resolve_movie_row(
        self,
        movie_name: Optional[str],
        synopsis_hint: Optional[str] = None,
        year_hint: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Chọn đúng dòng CSV khi trùng title: ưu tiên overlap synopsis/keywords (từ index),
        rồi year, rồi default theo vote×pop.
        """
        if movie_name is None:
            return None
        tkey = str(movie_name).strip()
        rows = self._movies_rows_by_title.get(tkey)
        if not rows:
            hit = self._movies_by_title.get(tkey)
            return dict(hit) if hit else None
        if len(rows) == 1:
            return dict(rows[0])
        hint = str(synopsis_hint or "").strip()
        htoks = self._norm_tokens_for_overlap(hint) if hint else set()
        hy: Optional[int] = None
        if year_hint is not None:
            ys = str(year_hint).strip()
            if ys.isdigit():
                try:
                    hy = int(ys)
                except ValueError:
                    hy = None
            if hy is None:
                m = re.search(r"(19|20)\d{2}", ys)
                if m:
                    try:
                        hy = int(m.group(0))
                    except ValueError:
                        hy = None
        best_row: Optional[Dict[str, Any]] = None
        best_j = -1.0
        if htoks:
            for d in rows:
                blob = self._row_text_for_match(d)
                inter = len(htoks & self._norm_tokens_for_overlap(blob))
                j = inter / max(6, len(htoks))
                if j > best_j:
                    best_j = j
                    best_row = d
            if best_row is not None and best_j >= 0.04:
                return dict(best_row)
        if hy is not None:
            for d in rows:
                ycell = d.get("year")
                try:
                    yi = int(float(ycell)) if ycell is not None and str(ycell).strip() != "" else None
                except (TypeError, ValueError):
                    yi = None
                if yi is not None and yi == hy:
                    return dict(d)
                rd = str(d.get("release_date") or "")
                if rd[:4].isdigit() and int(rd[:4]) == hy:
                    return dict(d)
        return dict(self._pick_default_movie_row(rows))

    @staticmethod
    def _norm(s: str) -> str:
        return unicodedata.normalize("NFC", str(s).strip()).lower()

    @staticmethod
    def _kw_token_hits_bad(tok: str) -> bool:
        t = str(tok).lower().strip()
        if len(t) < 3:
            return False
        return any(b in t for b in MovieRecommender._BAD_EMBED_KEYWORDS)

    @staticmethod
    def _kw_token_hits_good_strong(tok: str) -> bool:
        t = str(tok).lower().strip()
        if len(t) < 3:
            return False
        for g in MovieRecommender._GOOD_EMBED_KEYWORDS_STRONG:
            if len(g) <= 4:
                if t == g or t.startswith(g):
                    return True
            elif g in t:
                return True
        return False

    @staticmethod
    def _kw_token_hits_good_soft(tok: str) -> bool:
        t = str(tok).lower().strip()
        if len(t) < 3:
            return False
        for g in MovieRecommender._GOOD_EMBED_KEYWORDS_SOFT:
            if len(g) <= 4:
                if t == g or t.startswith(g):
                    return True
            elif g in t:
                return True
        return False

    @classmethod
    def _reweighted_keywords_for_embed(cls, raw_keywords: str) -> str:
        """BAD 1×; cơ chế (strong) 4×; triết/tâm lý mềm 2×; còn lại 2×."""
        tokens = [t for t in re.split(r"[^\w]+", str(raw_keywords).lower()) if len(t) >= 3]
        if not tokens:
            return ""
        parts: List[str] = []
        for t in tokens:
            if cls._kw_token_hits_bad(t):
                parts.append(t)
            elif cls._kw_token_hits_good_strong(t):
                parts.extend([t] * 4)
            elif cls._kw_token_hits_good_soft(t):
                parts.extend([t] * 2)
            else:
                parts.extend([t] * 2)
        return " ".join(parts)

    @staticmethod
    def _slapstick_score(row: Dict[str, Any]) -> float:
        """0..1 — hài slapstick / broad family comedy (vd. Mall Cop), tách khỏi romantic caper."""
        if not row:
            return 0.0
        g = str(row.get("genres") or "").lower()
        kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or "").lower()[:1000]
        cast = str(row.get("cast") or "").lower().replace(" ", "")
        blob = f"{g} {kw} {ov}"
        if "slapstick" in blob or "pratfall" in blob:
            return 0.95
        if "mallcop" in blob.replace(" ", "") or "mall cop" in blob:
            return 0.92
        if "securityguard" in blob.replace(" ", "") and "comedy" in g:
            return 0.78
        if "kevinjames" in cast:
            return 0.88
        if "family" in g and "comedy" in g:
            if any(x in blob for x in ("goofy", "clumsy", "buffoon", "las vegas", "convention")):
                return 0.72
        if "comedy" in g and "sequel" in blob and "cop" in blob:
            return 0.55
        return 0.0

    @staticmethod
    def _tone_tags_from_row(row: Dict[str, Any]) -> Set[str]:
        """
        Tone mềm từ genre/keyword/overview — tách 'Drama' chung (Roman Holiday) khỏi drama nặng (war/doc).
        """
        g_raw = str(row.get("genres") or "")
        g = g_raw.lower()
        kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or "").lower()[:900]
        blob = f"{g} {kw} {ov}"
        tags: Set[str] = set()
        has_romance = "romance" in g or "romantic" in g
        has_comedy = "comedy" in g or "comedy" in kw
        heavy = any(x in g for x in ("war", "thriller", "horror", "crime", "documentary"))
        if has_romance:
            tags.add("romantic")
        if has_comedy and not any(x in g for x in ("war", "thriller", "horror")):
            tags.add("light")
        if heavy or any(x in kw for x in ("murder", "serial killer", "violence", "terror")):
            tags.add("dark")
        if ("drama" in g or "history" in g) and not has_romance and not has_comedy:
            tags.add("serious")
        if any(x in blob for x in ("philosoph", "existential", "conscious", "dream", "parallel", "reality")):
            tags.add("philosophical")
        try:
            y = int(row.get("year") or 0)
            if 1920 <= y <= 1975 and (has_romance or "drama" in g):
                tags.add("classic")
        except (TypeError, ValueError):
            pass
        if MovieRecommender._slapstick_score(row) >= 0.48:
            tags.add("slapstick")
        if not tags:
            tags.add("neutral")
        return tags

    @classmethod
    def _tone_embed_line(cls, row: Dict[str, Any]) -> str:
        tags = ", ".join(sorted(cls._tone_tags_from_row(row)))
        m = cls._mood_scores_from_row(row)
        mood_s = " ".join(f"{k}={m[k]:.2f}" for k in ("light", "dark", "romantic", "philosophical", "horror"))
        return f"Tone: {tags}. Mood valence: {mood_s}."

    @classmethod
    def _tone_label_from_row(cls, row: Optional[Dict[str, Any]]) -> str:
        if not row:
            return "neutral"
        m = cls._mood_scores_from_row(row)
        g = str(row.get("genres") or "").lower()
        kw = str(row.get("keywords") or "").lower()
        if m.get("romantic", 0.0) >= 0.48 and m.get("light", 0.0) >= 0.48:
            if any(x in kw for x in ("thief", "theft", "caper", "artthief", "forgery", "gentlemanthief", "jewel")) or "crime" in g:
                return "light_caper_romantic"
            return "light_romantic"
        if cls._slapstick_score(row) >= 0.48:
            return "goofy_family"
        if m.get("dark", 0.0) >= 0.66 and any(x in g for x in ("crime", "thriller", "drama")):
            return "serious_crime"
        if m.get("dark", 0.0) >= 0.72:
            return "dark_violent"
        if m.get("philosophical", 0.0) >= 0.52:
            return "mind_bending"
        if m.get("light", 0.0) >= 0.5:
            return "light_playful"
        if "drama" in g:
            return "serious_drama"
        return "neutral"

    def _user_tone_profile_label(self, movie_scores: Dict[str, float]) -> str:
        counts: Dict[str, float] = {}
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if not row:
                continue
            lab = self._tone_label_from_row(row)
            counts[lab] = counts.get(lab, 0.0) + float(w)
        if not counts:
            return "neutral"
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def _tone_label_match_adjust(self, row: Optional[Dict[str, Any]], movie_scores: Dict[str, float]) -> float:
        if not row:
            return 0.0
        user_lab = self._user_tone_profile_label(movie_scores)
        cand_lab = self._tone_label_from_row(row)
        if user_lab == cand_lab:
            return 0.08
        good_pairs = {
            ("light_caper_romantic", "light_romantic"),
            ("light_caper_romantic", "light_playful"),
            ("light_romantic", "light_caper_romantic"),
            ("mind_bending", "serious_drama"),
        }
        bad_pairs = {
            ("light_caper_romantic", "serious_crime"),
            ("light_caper_romantic", "dark_violent"),
            ("light_caper_romantic", "goofy_family"),
            ("light_romantic", "dark_violent"),
            ("mind_bending", "goofy_family"),
        }
        if (user_lab, cand_lab) in good_pairs:
            return 0.035
        if (user_lab, cand_lab) in bad_pairs:
            return -0.12
        return 0.0

    @staticmethod
    def _mood_scores_from_row(row: Dict[str, Any]) -> Dict[str, float]:
        """
        Valence 0..1 — tách psychological/sci-fi khỏi horror/existential-depression cluster.
        """
        g = str(row.get("genres") or "").lower()
        kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or "").lower()[:1100]
        blob = f"{g} {kw} {ov}"

        horror = 0.0
        if "horror" in g:
            horror = 0.85
        elif any(x in kw for x in ("supernatural", "demonic", "exorc", "haunt", "zombie")):
            horror = 0.65
        elif "horror" in kw:
            horror = 0.55

        dark = 0.2
        if horror >= 0.5:
            dark = min(1.0, 0.55 + 0.35 * horror)
        if any(x in g for x in ("war", "thriller", "crime")):
            dark = min(1.0, dark + 0.22)
        if any(x in blob for x in MovieRecommender._DARK_LEANING_SUBSTR):
            dark = min(1.0, dark + 0.28)
        if "comedy" in g and horror < 0.35:
            dark *= 0.65

        light = 0.15
        if any(x in g for x in ("comedy", "family")):
            light += 0.38
        if "romance" in g or "romantic" in g:
            light += 0.22
        if "animation" in g and horror < 0.4:
            light += 0.12
        if horror >= 0.45:
            light *= 0.35
        light = min(1.0, light)

        romantic = 0.0
        if "romance" in g or "romantic" in g:
            romantic = min(1.0, 0.55 + 0.25 * int("comedy" in g))

        philosophical = 0.0
        if any(x in blob for x in ("philosoph", "existential", "consciousness", "parallel", "reality")):
            philosophical += 0.32
        if any(x in blob for x in ("dream", "memory", "time", "subconscious", "simulation")):
            philosophical += 0.22
        if any(x in g for x in ("science fiction", "sci-fi", "sciencefiction")) or "science" in g:
            philosophical = min(1.0, philosophical + 0.18)
        if horror >= 0.6:
            philosophical *= 0.55
        philosophical = min(1.0, philosophical)

        def _clamp(x: float) -> float:
            return max(0.0, min(1.0, float(x)))

        return {
            "light": _clamp(light),
            "dark": _clamp(dark),
            "romantic": _clamp(romantic),
            "philosophical": _clamp(philosophical),
            "horror": _clamp(horror),
        }

    def _aggregate_user_mood_from_positives(self, movie_scores: Dict[str, float]) -> Dict[str, float]:
        keys = ("light", "dark", "romantic", "philosophical", "horror")
        acc = {k: 0.0 for k in keys}
        wsum = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if not row:
                continue
            mm = self._mood_scores_from_row(row)
            for k in keys:
                acc[k] += float(w) * mm[k]
            wsum += float(w)
        if wsum < 1e-9:
            return {k: 0.5 for k in keys}
        return {k: acc[k] / wsum for k in keys}

    def _mood_valence_linear_adjust(
        self, row: Optional[Dict[str, Any]], user_mood: Dict[str, float]
    ) -> float:
        if not row:
            return 0.0
        cm = self._mood_scores_from_row(row)
        adj = 0.0
        u_dark = user_mood.get("dark", 0.5)
        u_hor = user_mood.get("horror", 0.35)
        u_light = user_mood.get("light", 0.4)
        u_phil = user_mood.get("philosophical", 0.45)

        if u_dark < 0.44 and cm["dark"] > 0.68:
            adj -= 0.15
        if u_hor < 0.38 and cm["horror"] > 0.58:
            adj -= 0.12
        if u_light > 0.52 and cm["light"] > 0.48:
            adj += 0.05
        if u_phil > 0.5 and cm["philosophical"] > 0.48 and cm["horror"] < 0.42:
            adj += 0.045
        return max(-0.28, min(0.12, adj))

    @staticmethod
    def _apply_session_mood_bias(
        user_mood: Dict[str, float], bias: Optional[Dict[str, float]]
    ) -> Dict[str, float]:
        if not bias:
            return user_mood
        keys = ("light", "dark", "romantic", "philosophical", "horror")
        out = dict(user_mood)
        for k in keys:
            if k not in bias:
                continue
            try:
                delta = float(bias[k])
            except (TypeError, ValueError):
                continue
            out[k] = max(0.0, min(1.0, float(out.get(k, 0.5)) + delta))
        return out

    def _heist_grit_linear_penalty(
        self, row: Optional[Dict[str, Any]], user_mood: Dict[str, float]
    ) -> float:
        """Phạt phim nặng kiểu vault/bank-heist khi profile nghiêng romantic + light (vd. sau To Catch a Thief)."""
        if not row:
            return 0.0
        u_r = float(user_mood.get("romantic", 0.5))
        u_l = float(user_mood.get("light", 0.5))
        if u_r < 0.46 and u_l < 0.46:
            return 0.0
        g = str(row.get("genres") or "").lower()
        raw_kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or row.get("synopsis") or "")[:500].lower()
        blob = (raw_kw + " " + g + " " + ov).replace(" ", "")
        hits = sum(1 for s in self._HEIST_SURFACE_SUBSTR if s in blob)
        if hits == 0:
            return 0.0
        soften = 1.0
        if "romance" in g or "comedy" in g:
            soften = 0.38
        base = -0.058 * min(4, hits)
        affinity = max(0.0, (u_r - 0.45) + (u_l - 0.45) * 0.9)
        pen = base * (1.0 + 1.25 * affinity) * soften
        return max(-0.24, pen)

    _DISTURBING_SUBSTR = (
        "revenge",
        "torture",
        "incest",
        "gore",
        "suicide",
        "kidnapp",
        "imprison",
        "rageandhate",
        "driventosuicide",
        "hammer",
        "bloodier",
    )

    def _disturbing_content_linear_penalty(
        self, row: Optional[Dict[str, Any]], user_mood: Dict[str, float]
    ) -> float:
        """User nghiêng light/romantic mà phim revenge/torture (Oldboy…) → phạt mạnh."""
        if not row:
            return 0.0
        u_l = float(user_mood.get("light", 0.5))
        u_r = float(user_mood.get("romantic", 0.5))
        if u_l < 0.51 and u_r < 0.51:
            return 0.0
        raw_kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or row.get("synopsis") or "")[:700].lower()
        blob = (raw_kw + " " + ov).replace(" ", "")
        hits = sum(1 for s in self._DISTURBING_SUBSTR if s in blob)
        if hits == 0:
            return 0.0
        aff = max(0.0, (u_l - 0.5) * 1.1 + (u_r - 0.48) * 0.9)
        if hits >= 3 or ("revenge" in blob and "torture" in blob):
            return max(-0.45, -0.32 - 0.12 * aff)
        if hits >= 2:
            return max(-0.35, -0.22 - 0.08 * aff)
        return max(-0.2, -0.11 - 0.05 * aff)

    def _violent_assassin_mood_penalty(
        self, row: Optional[Dict[str, Any]], user_mood: Dict[str, float]
    ) -> float:
        """Assassin / violent action vs user light+romantic (24 Hours to Live …)."""
        if not row:
            return 0.0
        u_l = float(user_mood.get("light", 0.5))
        u_r = float(user_mood.get("romantic", 0.5))
        if u_l < 0.5 and u_r < 0.5:
            return 0.0
        blob = (
            str(row.get("keywords") or "") + str(row.get("overview") or "")[:400]
        ).lower().replace(" ", "")
        hits = sum(
            1
            for s in (
                "assassin",
                "hitman",
                "sniper",
                "violent",
                "brutal",
                "mercenary",
                "ciaagent",
                "shootout",
                "blood",
            )
            if s in blob
        )
        if hits == 0:
            return 0.0
        aff = max(0.0, (u_l - 0.48) + (u_r - 0.46))
        return max(-0.38, -0.14 * min(4, hits) * (1.0 + 0.9 * aff))

    @staticmethod
    def _use_intent_first_hybrid() -> bool:
        return (os.getenv("USE_INTENT_FIRST_HYBRID") or "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    @staticmethod
    def _hybrid_intent_first_weights() -> Tuple[float, float, float, float, float]:
        try:
            wi = float(os.getenv("H_W_INTENT", "0.35") or 0.35)
            ws = float(os.getenv("H_W_SIM", "0.25") or 0.25)
            wb = float(os.getenv("H_W_BEHAVIOR_NORM", "0.2") or 0.2)
            wq = float(os.getenv("H_W_QUALITY", "0.1") or 0.1)
            wp = float(os.getenv("H_W_POP", "0.1") or 0.1)
        except ValueError:
            wi, ws, wb, wq, wp = 0.35, 0.25, 0.2, 0.1, 0.1
        s = wi + ws + wb + wq + wp
        if s < 1e-9:
            return 0.35, 0.25, 0.2, 0.1, 0.1
        return wi / s, ws / s, wb / s, wq / s, wp / s

    def _is_crime_heavy_row(self, row: Optional[Dict[str, Any]]) -> bool:
        """Crime nặng (không romance/comedy) — cap riêng với grim heist."""
        if not row:
            return False
        g = str(row.get("genres") or "").lower()
        if "crime" not in g:
            return False
        if "romance" in g or "comedy" in g:
            return False
        return True

    def _is_grim_heist_thriller_row(self, row: Optional[Dict[str, Any]]) -> bool:
        """Crime/thriller + heist/robbery, không romance/comedy — dùng cap trong diversity."""
        if not row:
            return False
        g = str(row.get("genres") or "").lower()
        if "romance" in g or "comedy" in g:
            return False
        if "crime" not in g and "thriller" not in g:
            return False
        blob = (
            str(row.get("keywords") or "") + str(row.get("overview") or "")[:400]
        ).lower().replace(" ", "")
        extra = ("robbery", "bank", "vault", "heist", "burglar", "thief", "steal")
        if any(s in blob for s in self._HEIST_SURFACE_SUBSTR):
            return True
        return any(s in blob for s in extra)

    def _spy_espionage_cluster_row(self, row: Optional[Dict[str, Any]]) -> bool:
        """Spy / espionage / intelligence — cap riêng để tránh list toàn Kingsman/CIA."""
        if not row:
            return False
        blob = (str(row.get("keywords") or "") + " " + str(row.get("genres") or "")).lower()
        needles = (
            "spy",
            "espionage",
            "secret agent",
            "mi6",
            "cia ",
            " intelligence",
            "undercover",
            "covert",
        )
        return any(n in blob for n in needles)

    @staticmethod
    def _main_genre_bucket_from_row(row: Dict[str, Any]) -> str:
        g = str(row.get("genres") or "").lower()
        if "horror" in g:
            return "horror"
        if "animation" in g:
            return "animation"
        if "documentary" in g:
            return "documentary"
        if "science fiction" in g or "sciencefiction" in g.replace(" ", "") or "sci-fi" in g:
            return "scifi"
        if "romance" in g or "romantic" in g:
            return "romance"
        if "comedy" in g:
            return "comedy"
        if any(x in g for x in ("action", "adventure", "war")):
            return "action"
        if "drama" in g or "history" in g:
            return "drama"
        return "other"

    def _user_positive_main_genres(self, movie_scores: Dict[str, float]) -> Set[str]:
        out: Set[str] = set()
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if row:
                out.add(self._main_genre_bucket_from_row(row))
        return out

    def _main_genre_mismatch_penalty(
        self,
        row: Optional[Dict[str, Any]],
        user_mains: Set[str],
        user_mood: Optional[Dict[str, float]] = None,
    ) -> float:
        if not row:
            return 0.0
        cand = self._main_genre_bucket_from_row(row)
        pen = 0.0
        umood = user_mood or {}
        if user_mains:
            conflict = {
                "horror": {"romance", "comedy"},
                "romance": {"horror"},
                "comedy": {"horror"},
            }
            for um in user_mains:
                if cand in conflict and um in conflict.get(cand, set()):
                    pen -= 0.10
                    break
            if cand == "horror" and "horror" not in user_mains and user_mains & {"romance", "comedy"}:
                pen -= 0.10
            if cand == "documentary" and not (user_mains & {"documentary", "drama", "other"}):
                pen -= 0.06
        if cand == "horror" and "horror" not in user_mains and umood.get("horror", 0.5) < 0.42:
            pen -= 0.08
        return max(-0.22, pen)

    @classmethod
    def facet_embed_texts_from_row(cls, row: Dict[str, Any]) -> Tuple[str, str, str, str]:
        """Dùng cho FAISS batch trong main.py — đồng bộ với _compute_faceted_vector_from_row."""
        g = f"Genres: {str(row.get('genres') or '')}"
        k = f"Keywords: {cls._reweighted_keywords_for_embed(str(row.get('keywords') or ''))}"
        p = f"Plot: {str(row.get('overview') or '')[:2500]}"
        t = cls._tone_embed_line(row)
        return g, k, p, t

    @staticmethod
    def _blend_four_facet_vectors(
        vg: np.ndarray,
        vk: np.ndarray,
        vp: np.ndarray,
        vt: np.ndarray,
    ) -> np.ndarray:
        wg = MovieRecommender._FACET_W_GENRE
        wk = MovieRecommender._FACET_W_KEYWORD
        wp = MovieRecommender._FACET_W_PLOT
        wt = MovieRecommender._FACET_W_TONE

        def _nr(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-12 else v

        acc = (
            wg * _nr(np.asarray(vg, dtype=np.float64))
            + wk * _nr(np.asarray(vk, dtype=np.float64))
            + wp * _nr(np.asarray(vp, dtype=np.float64))
            + wt * _nr(np.asarray(vt, dtype=np.float64))
        )
        n = float(np.linalg.norm(acc))
        return acc / n if n > 1e-12 else acc

    def _compute_faceted_vector_from_row(self, row: Dict[str, Any]) -> Optional[np.ndarray]:
        if self.embeddings is None:
            return None
        g, k, p, t = self.facet_embed_texts_from_row(row)
        try:
            quad = self.embeddings.embed_documents([g, k, p, t])
            return self._blend_four_facet_vectors(quad[0], quad[1], quad[2], quad[3])
        except Exception as e:
            logging.warning("Faceted embed_documents lỗi: %s", e)
            return None

    def _compute_quick_blob_vector_from_row(self, row: Dict[str, Any]) -> Optional[np.ndarray]:
        """Một embed_query ngắn — nhanh hơn đáng kể so với 4 facet embed_documents."""
        if self.embeddings is None:
            return None
        blob = " ".join(
            [
                str(row.get("genres") or ""),
                str(row.get("keywords") or ""),
                (str(row.get("overview") or ""))[:760],
            ]
        ).strip()
        if len(blob) < 16:
            return None
        blob = blob[:2200]
        try:
            v = np.asarray(self.embeddings.embed_query(blob), dtype=np.float64)
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-12 else None
        except Exception as e:
            logging.warning("quick blob embed_query lỗi: %s", e)
            return None

    def _keyword_semantic_linear_adjust(self, row: Optional[Dict[str, Any]]) -> float:
        """Thưởng cơ chế (strong) > triết mềm (soft); trừ BAD/spy."""
        if not row:
            return 0.0
        raw = str(row.get("keywords") or "")
        tokens = [t for t in re.split(r"[^\w]+", raw.lower()) if len(t) >= 3]
        if not tokens:
            return 0.0
        bad_n = sum(1 for t in tokens if self._kw_token_hits_bad(t))
        strong_n = sum(1 for t in tokens if self._kw_token_hits_good_strong(t))
        soft_n = sum(1 for t in tokens if self._kw_token_hits_good_soft(t))
        adj = 0.052 * strong_n + 0.028 * soft_n - 0.065 * bad_n
        return max(-0.16, min(0.14, adj))

    def _positive_tone_union(self, movie_scores: Dict[str, float]) -> Set[str]:
        out: Set[str] = set()
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if row:
                out |= self._tone_tags_from_row(row)
        return out

    def _tone_match_linear_boost(self, row: Optional[Dict[str, Any]], pos_tones: Set[str]) -> float:
        if not row or not pos_tones:
            return 0.0
        ct = self._tone_tags_from_row(row)
        inter = ct & pos_tones
        if not inter:
            return 0.0
        return min(0.10, 0.04 + 0.025 * max(0, len(inter) - 1))

    def _tone_vector_5d(self, row: Optional[Dict[str, Any]]) -> np.ndarray:
        """[romantic, light, dark, slapstick, serious] — chuẩn hoá L2 (không âm)."""
        if not row:
            return np.zeros(5, dtype=np.float64)
        m = self._mood_scores_from_row(row)
        ss = float(self._slapstick_score(row))
        g = str(row.get("genres") or "").lower()
        kw = str(row.get("keywords") or "").lower()
        ov = str(row.get("overview") or "").lower()[:600]
        blob = f"{g} {kw} {ov}"
        romantic = float(m.get("romantic", 0.0))
        light = float(m.get("light", 0.0)) * max(0.25, 1.0 - 0.6 * ss)
        dark = float(m.get("dark", 0.0))
        serious = 0.22
        if ("drama" in g or "history" in g) and "comedy" not in g:
            serious += 0.38
        if any(x in g for x in ("war", "documentary")):
            serious += 0.22
        if any(x in blob for x in ("court", "trial", "magistrate", "legal drama", "lawsuit")):
            serious += 0.2
        serious = min(1.0, serious)
        v = np.array([romantic, light, dark, ss, serious], dtype=np.float64)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else v

    def _user_tone_pref_vector_5d(self, movie_scores: Dict[str, float]) -> np.ndarray:
        acc = np.zeros(5, dtype=np.float64)
        wsum = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if not row:
                continue
            acc += float(w) * self._tone_vector_5d(row)
            wsum += float(w)
        if wsum < 1e-9:
            u = np.ones(5, dtype=np.float64)
            return u / float(np.linalg.norm(u))
        u = acc / wsum
        n = float(np.linalg.norm(u))
        return u / n if n > 1e-12 else u

    def _tone_vector_cosine_linear(self, row: Optional[Dict[str, Any]], user_u: np.ndarray) -> float:
        """Cộng vào linear_rank: W * cosine(cand, user) — cosine ∈ [0,1] với vector không âm."""
        if not row:
            return 0.0
        try:
            wv = float(os.getenv("TONE_VECTOR_WEIGHT", "0.27") or 0.27)
        except ValueError:
            wv = 0.27
        wv = max(0.0, min(0.42, wv))
        c = self._tone_vector_5d(row)
        nu = float(np.linalg.norm(user_u))
        nc = float(np.linalg.norm(c))
        if nu < 1e-12 or nc < 1e-12:
            return 0.0
        cos = float(np.dot(user_u, c) / (nu * nc))
        cos = max(0.0, min(1.0, cos))
        return wv * cos

    def _slapstick_mismatch_penalty(
        self, row: Optional[Dict[str, Any]], movie_scores: Dict[str, float]
    ) -> float:
        if not row:
            return 0.0
        ss = float(self._slapstick_score(row))
        if ss < 0.42:
            return 0.0
        num = 0.0
        den = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            r = self._movies_by_title.get(str(m).strip())
            if not r:
                continue
            den += float(w)
            num += float(w) * float(self._slapstick_score(r))
        pref = num / den if den > 1e-9 else 0.0
        if pref >= 0.32:
            return 0.0
        try:
            mag = float(os.getenv("SLAPSTICK_MISMATCH_PENALTY", "0.38") or 0.38)
        except ValueError:
            mag = 0.38
        return -min(0.45, mag * ss * (1.05 - pref))

    def _off_cluster_keyword_penalty(
        self, row: Optional[Dict[str, Any]], taste_tokens: Set[str]
    ) -> float:
        """Keyword ứng viên không nằm cluster sở thích (token đã lọc) → trừ nhẹ."""
        if not row or not taste_tokens:
            return 0.0
        raw = str(row.get("keywords") or "")
        tokens = [t.lower() for t in re.split(r"[^\w]+", raw) if len(t) >= 5]
        if not tokens:
            return 0.0
        off = 0
        for t in tokens:
            if t in taste_tokens:
                continue
            if any(s in t for s in self._LOCATION_NOISE_SUBSTR):
                continue
            off += 1
        try:
            per = float(os.getenv("OFF_CLUSTER_KW_PENALTY", "0.024") or 0.024)
        except ValueError:
            per = 0.024
        return -min(0.14, per * min(off, 9))

    def _medieval_farce_mismatch_penalty(
        self, row: Optional[Dict[str, Any]],
        taste_tokens: Set[str],
        user_mood: Dict[str, float],
    ) -> float:
        """Trung cổ hài + adventure — trừ khi user có tín hiệu caper/heist/romantic crime."""
        if not row or not taste_tokens:
            return 0.0
        g = str(row.get("genres") or "").lower()
        kw = str(row.get("keywords") or "").lower()
        if "comedy" not in g or "adventure" not in g:
            return 0.0
        if not any(
            x in kw
            for x in (
                "middleages",
                "middleage",
                "medieval",
                "knight",
                "crusade",
                "brancaleone",
            )
        ):
            return 0.0
        caper_hits = (
            "theft",
            "caper",
            "heist",
            "thief",
            "steal",
            "jewel",
            "burgl",
            "glamour",
            "gentlemanthief",
        )
        if any(any(h in tok for h in caper_hits) for tok in taste_tokens):
            return 0.0
        if user_mood.get("romantic", 0.0) > 0.48 and user_mood.get("light", 0.0) > 0.42:
            try:
                p = float(os.getenv("MEDIEVAL_COMEDY_MISMATCH_PENALTY", "0.14") or 0.14)
            except ValueError:
                p = 0.14
            return -min(0.2, p)
        return 0.0

    def _era_linear_adjust(self, row: Optional[Dict[str, Any]], movie_scores: Dict[str, float]) -> float:
        if not row:
            return 0.0
        try:
            y = int(row.get("year") or 0)
        except (TypeError, ValueError):
            return 0.0
        if y <= 1900:
            return 0.0
        wy = 0.0
        sw = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            r = self._movies_by_title.get(str(m).strip())
            if not r:
                continue
            try:
                yy = int(r.get("year") or 0)
            except (TypeError, ValueError):
                continue
            if yy <= 1900:
                continue
            wt = float(w)
            sw += wt
            wy += wt * float(yy)
        if sw < 1e-9:
            return 0.0
        uy = wy / sw
        try:
            w_match = float(os.getenv("ERA_MATCH_WEIGHT", "0.085") or 0.085)
        except ValueError:
            w_match = 0.085
        dist = abs(float(y) - uy) / 24.0
        sim = math.exp(-dist)
        adj = w_match * (sim - 0.5)
        try:
            old_pen = float(os.getenv("ERA_OLD_MOVIE_PENALTY", "0.11") or 0.11)
        except ValueError:
            old_pen = 0.11
        if uy > 1983 and y < 1980 and not self._user_likes_classic_era(movie_scores):
            adj -= old_pen
        return max(-0.24, min(0.1, adj))

    def _user_likes_classic_era(self, movie_scores: Dict[str, float]) -> bool:
        wsum = 0.0
        csum = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            r = self._movies_by_title.get(str(m).strip())
            if not r:
                continue
            wt = float(w)
            wsum += wt
            try:
                yy = int(r.get("year") or 0)
            except (TypeError, ValueError):
                continue
            if 1920 <= yy <= 1975:
                csum += wt
        return (csum / wsum) >= 0.28 if wsum > 1e-9 else False

    def _negative_genre_tokens_from_scores(self, movie_scores: Dict[str, float]) -> Set[str]:
        out: Set[str] = set()
        for m, w in movie_scores.items():
            if w >= -1e-9:
                continue
            fac = self._parse_soup_facets(self._soup_str(str(m)))
            out |= fac["genres"]
        return out

    def _negative_genre_overlap_penalty(
        self, row: Optional[Dict[str, Any]], neg_genres: Set[str]
    ) -> float:
        if not row or not neg_genres:
            return 0.0
        g_lower = str(row.get("genres") or "").lower()
        cg = {
            t.lower()
            for t in re.split(r"[^\w]+", g_lower)
            if len(t) >= 3
        }
        inter = cg & neg_genres
        if not inter:
            return 0.0
        pen = -min(0.22, 0.09 * len(inter))
        if "drama" in inter:
            try:
                dp = float(os.getenv("NEG_DRAMA_OVERLAP_PENALTY", "0.2") or 0.2)
            except ValueError:
                dp = 0.2
            pen -= min(0.28, dp)
        if "comedy" in inter:
            try:
                cp = float(os.getenv("NEG_COMEDY_OVERLAP_PENALTY", "0.12") or 0.12)
            except ValueError:
                cp = 0.12
            if "comedy" in g_lower and "romance" not in g_lower:
                pen -= min(0.18, cp)
        return max(-0.48, pen)

    def _max_cosine_to_negative_titles(
        self,
        cand_e: np.ndarray,
        movie_scores: Dict[str, float],
        cache: Dict[str, Optional[np.ndarray]],
    ) -> float:
        mx = 0.0
        for m, w in movie_scores.items():
            if w >= -1e-9:
                continue
            v = self._embed_vec_for_title(str(m), cache)
            if v is None:
                continue
            c = self._cosine_vec(cand_e, v)
            if c > mx:
                mx = c
        return mx

    @staticmethod
    def _keep_taste_keyword_token(tok: str) -> bool:
        t = str(tok).lower().strip()
        if len(t) < 5:
            return False
        if any(s in t for s in MovieRecommender._LOCATION_NOISE_SUBSTR):
            return False
        if any(s in t for s in MovieRecommender._DARK_LEANING_SUBSTR):
            return False
        if any(s in t for s in MovieRecommender._THEME_SUBSTR):
            return True
        return len(t) >= 8

    @classmethod
    def _filter_taste_keywords(cls, tokens: Set[str]) -> Set[str]:
        return {t for t in tokens if cls._keep_taste_keyword_token(t)}

    @staticmethod
    def _sigmoid_sharpen(linear_rank: float) -> float:
        # Cho phép tắt sigmoid để tránh inflate/cali khó debug.
        if (os.getenv("USE_SIGMOID_SCORE") or "1").strip().lower() in ("0", "false", "no", "off"):
            # Map tuyến tính thô về [0,1] bằng clamp mềm (không bẻ cong sigmoid lần nữa).
            x = float(linear_rank)
            return max(0.0, min(1.0, 0.5 + 0.5 * (x / 1.2)))
        x = float(linear_rank)
        # Kẹp để tránh overflow
        x = max(-12.0, min(12.0, MovieRecommender._SIGMOID_K * x))
        return 1.0 / (1.0 + math.exp(-x))

    def _resolve_title(self, movie_title: str) -> Optional[str]:
        """
        Khớp chính xác → không phân biệt hoa thường → chứa chuỗi → gần đúng (difflib).
        """
        if not movie_title:
            return None
        raw = str(movie_title).strip()
        if raw in self.soups:
            return raw
        low = self._norm(raw)
        if low in self._lower_to_title:
            return self._lower_to_title[low]

        # Tránh khớp "ai", "me", ... vào hàng loạt tiêu đề
        if len(low) >= 3:
            contains = []
            for t in self._titles:
                tl = t.lower()
                if low in tl or tl in low:
                    contains.append(t)
            if contains:
                contains.sort(key=len)
                return contains[0]

        norm_to_title = {}
        for t in self._titles:
            n = self._norm(t)
            if n not in norm_to_title:
                norm_to_title[n] = t
        close = difflib.get_close_matches(low, list(norm_to_title.keys()), n=1, cutoff=0.55)
        if close:
            return norm_to_title.get(close[0])
        return None

    def _soup_str(self, title: Optional[str]) -> str:
        """
        Trả về đúng một chuỗi soup. Nếu CSV có tiêu đề trùng, pandas Series.loc trả về Series —
        không dùng trực tiếp trong if soup / _parse_soup_facets (lỗi truth value ambiguous).
        """
        if title is None:
            return ""
        t = str(title).strip()
        if not t:
            return ""
        if t not in self.soups.index:
            r = self._resolve_title(t)
            if r is None:
                return ""
            t = str(r)
            if t not in self.soups.index:
                return ""
        val = self.soups.loc[t]
        if isinstance(val, str):
            return val
        if hasattr(val, "iloc"):
            try:
                return str(val.iloc[0])
            except (IndexError, KeyError, TypeError):
                return ""
        return str(val)

    def _parse_soup_facets(self, soup: Optional[str]) -> Dict[str, Any]:
        """Trích genres / keywords / director từ chuỗi soup (cùng format main.py)."""
        out: Dict[str, Any] = {"genres": set(), "keywords": set(), "director": ""}
        if soup is not None and hasattr(soup, "iloc") and not isinstance(soup, str):
            try:
                soup = str(soup.iloc[0])
            except (IndexError, KeyError, TypeError):
                soup = ""
        if not soup or not isinstance(soup, str):
            return out
        try:
            if "Genres: " in soup:
                g = soup.split("Genres: ", 1)[1].split(". Keywords:", 1)[0]
                out["genres"] = {t.lower() for t in re.split(r"[^\w]+", g) if len(t) >= 3}
            if "Keywords: " in soup:
                k = soup.split("Keywords: ", 1)[1].split(". Cast:", 1)[0]
                out["keywords"] = {t.lower() for t in re.split(r"[^\w]+", k) if len(t) >= 5}
            if "Director: " in soup:
                d = soup.split("Director: ", 1)[1].strip().rstrip(".")
                out["director"] = str(d).strip().lower()
        except (IndexError, ValueError):
            pass
        return out

    def _why_content_overlap_vi(
        self,
        movie_name: Optional[str],
        movie_scores: Dict[str, float],
    ) -> str:
        """Giải thích ngắn: trùng thể loại / đạo diễn / từ khóa với phim lịch sử trọng số dương."""
        if not movie_name:
            return ""
        pos = [(m, s) for m, s in movie_scores.items() if s > 1e-6]
        if not pos:
            return ""
        pos.sort(key=lambda x: -x[1])
        top_hist = pos[:6]
        cand_soup = self._soup_str(str(movie_name))
        cf = self._parse_soup_facets(cand_soup)
        union_g: Set[str] = set()
        union_k: Set[str] = set()
        dir_titles: List[str] = []
        for hm, _ in top_hist:
            sf = self._parse_soup_facets(self._soup_str(str(hm)))
            union_g |= sf["genres"]
            union_k |= sf["keywords"]
            if cf["director"] and sf["director"] and cf["director"] == sf["director"]:
                dir_titles.append(f"«{hm}»")

        g_ov = sorted(cf["genres"] & union_g)
        fk = self._filter_taste_keywords(cf["keywords"] & union_k)
        k_ov = sorted(fk)[:4]

        row_c = self._movies_by_title.get(str(movie_name).strip()) if self._movies_by_title else None
        user_mains = self._user_positive_main_genres(movie_scores)
        if row_c and user_mains:
            cand_main = self._main_genre_bucket_from_row(row_c)
            if cand_main not in user_mains:
                g_ov = [x for x in g_ov if x not in self._GENRE_GENERIC_FOR_EXPLAIN]

        bits = []
        if g_ov:
            shown = ", ".join(w.capitalize() for w in g_ov[:5])
            names = "», «".join(m for m, _ in top_hist[:3])
            bits.append(
                f"trùng thể loại chính/hỗ trợ ({shown}) với vùng sở thích từ lịch sử (vd. «{names}») "
                f"— không chỉ dựa vào nhãn Drama chung nếu khác dòng chính (romance vs horror, …)."
            )
        if k_ov:
            bits.append(f"từ khoá chủ đề trùng (đã lọc địa danh) ({', '.join(k_ov)})")
        if dir_titles:
            bits.append(f"cùng đạo diễn với {', '.join(dir_titles)}")

        if not bits:
            return ""
        return "Về mặt nội dung (so khớp soup/embed): " + "; ".join(bits) + "."

    @staticmethod
    def _merge_polar_conflicts(items: List[Tuple[float, str, float, int]]) -> float:
        """
        Gộp trọng số cho cùng một phim. Nếu đồng thời có like và dislike:
        blended_polar = 0.45 * sum(polar) + 0.55 * weight(một polar gần nhất),
        với “gần nhất” = recency_days nhỏ hơn trước, tie-break theo thứ tự trong list (sau = mới hơn).
        """
        if not items:
            return 0.0
        actions = {a for _, a, _, _ in items}
        if "like" not in actions or "dislike" not in actions:
            return sum(w for w, _, _, _ in items)
        non_polar = sum(w for w, a, _, _ in items if a not in ("like", "dislike"))
        polar = [(w, a, rd, seq) for w, a, rd, seq in items if a in ("like", "dislike")]
        polar.sort(key=lambda t: (t[2], -t[3]))
        last_w = polar[0][0]
        polar_sum = sum(w for w, _, _, _ in polar)
        return non_polar + 0.45 * polar_sum + 0.55 * last_w

    def _behavior_weight(self, behavior: Dict, similarity_weight: float = 1.0) -> float:
        action = str(behavior.get("action", "watch")).lower()
        rating = float(behavior.get("rating", 0.0) or 0.0)
        watch_ratio = float(behavior.get("watch_ratio", 1.0) or 1.0)
        recency_days = float(behavior.get("recency_days", 0.0) or 0.0)

        recency_decay = _behavior_recency_decay_factor(recency_days)
        wr = max(0.1, watch_ratio)
        sim = float(similarity_weight)

        # Đánh giá sao rõ ràng: 1–2★ âm, 3★ ~0, 4–5★ dương
        if action == "rate" and rating > 0:
            r = max(1.0, min(5.0, rating))
            centered = (r - 3.0) / 2.0
            signal = 1.35 * centered
            return sim * signal * wr * recency_decay

        if action == "dislike":
            base = -1.0
            if rating > 0:
                r = max(1.0, min(5.0, rating))
                base -= 0.4 * ((5.0 - r) / 4.0)
            return sim * base * wr * recency_decay

        if action == "like":
            base = 1.15
            if rating > 0:
                r = max(1.0, min(5.0, rating))
                base += 0.45 * ((r - 1.0) / 4.0)
            return sim * base * wr * recency_decay

        if action == "watch" and rating > 0:
            r = max(1.0, min(5.0, rating))
            centered = (r - 3.0) / 2.0
            signal = 0.65 * centered
            return sim * signal * wr * recency_decay

        if action == "watch":
            return sim * 1.0 * wr * recency_decay

        action_weight = self.ACTION_WEIGHTS.get(action, 0.5)
        rating_boost = (rating / 5.0) if rating > 0 else 0.0
        return sim * (action_weight + rating_boost) * wr * recency_decay

    def _aggregate_behavior_scores(
        self,
        behaviors: Optional[List[Dict]] = None,
        related_users: Optional[List[Dict]] = None,
    ) -> Dict[str, float]:
        movie_scores: Dict[str, float] = {}

        by_movie: Dict[str, List[Tuple[float, str, float, int]]] = defaultdict(list)
        for seq, behavior in enumerate(behaviors or []):
            movie = behavior.get("movie")
            resolved = self._resolve_title(movie) if movie else None
            if not resolved:
                continue
            action = str(behavior.get("action", "watch")).lower()
            rd = float(behavior.get("recency_days", 0.0) or 0.0)
            w = self._behavior_weight(behavior)
            by_movie[str(resolved)].append((w, action, rd, seq))
        for title_key, items in by_movie.items():
            movie_scores[title_key] = movie_scores.get(title_key, 0.0) + self._merge_polar_conflicts(items)

        for user in related_users or []:
            similarity_weight = float(user.get("similarity_weight", 0.5) or 0.5)
            ru_by_movie: Dict[str, List[Tuple[float, str, float, int]]] = defaultdict(list)
            for seq, behavior in enumerate(user.get("behaviors", [])):
                movie = behavior.get("movie")
                resolved = self._resolve_title(movie) if movie else None
                if not resolved:
                    continue
                action = str(behavior.get("action", "watch")).lower()
                rd = float(behavior.get("recency_days", 0.0) or 0.0)
                w = self._behavior_weight(behavior, similarity_weight=similarity_weight)
                ru_by_movie[str(resolved)].append((w, action, rd, seq))
            for title_key, items in ru_by_movie.items():
                movie_scores[title_key] = movie_scores.get(title_key, 0.0) + self._merge_polar_conflicts(items)

        return movie_scores

    def _titles_already_seen(self, behaviors: Optional[List[Dict]]) -> set:
        """Tiêu đề phim (đã resolve) mà user không nên thấy lại trong danh sách gợi ý."""
        out: set = set()
        for b in behaviors or []:
            a = str(b.get("action", "watch")).lower()
            if a not in self._ALREADY_SEEN_ACTIONS:
                continue
            m = b.get("movie")
            r = self._resolve_title(m) if m else None
            if r:
                out.add(str(r))
        return out

    def _build_weighted_query(self, movie_scores: Dict[str, float], title: Optional[str] = None) -> str:
        chunks = []

        if title:
            resolved = self._resolve_title(title)
            if resolved:
                chunks.append(f"SEED(1.0): {self._soup_str(str(resolved))}")
            else:
                # Không có tên trùng trong DB (vd. tiếng Việt) — vẫn embed câu tìm để vector tìm gần nghĩa
                chunks.append(f"SEED_QUERY(0.9): {title.strip()}")

        pos_prefs = [(m, s) for m, s in movie_scores.items() if s > 1e-6]
        for movie, score in sorted(pos_prefs, key=lambda item: item[1], reverse=True)[:8]:
            chunks.append(f"PREFERENCE({round(score, 3)}): {self._soup_str(str(movie))}")

        if not chunks:
            # Không có title, không có hành vi resolve được — vẫn trả về truy vấn chung để vector không 400
            chunks.append(
                "GENERIC_SEED(0.3): acclaimed movies varied genres strong storytelling popular well-rated"
            )

        return "\n".join(chunks)

    @staticmethod
    def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _embed_vec_for_title(self, title: str, cache: Dict[str, Optional[np.ndarray]]) -> Optional[np.ndarray]:
        tkey = str(title).strip()
        if tkey in cache:
            return cache[tkey]
        if self.embeddings is None:
            cache[tkey] = None
            return None
        row = self._movies_by_title.get(tkey) if self._movies_by_title else None
        if row is not None:
            if recommend_quick_movie_embed():
                v = self._compute_quick_blob_vector_from_row(row)
                if v is not None:
                    cache[tkey] = v
                    return v
            v = self._compute_faceted_vector_from_row(row)
            if v is not None:
                cache[tkey] = v
                return v
        soup = self._soup_str(tkey)
        if not soup.strip():
            cache[tkey] = None
            return None
        try:
            v = np.asarray(self.embeddings.embed_query(soup), dtype=np.float64)
            cache[tkey] = v
            return v
        except Exception as e:
            logging.warning("embed_query lỗi cho «%s»: %s", title, e)
            cache[tkey] = None
            return None

    def _neg_mean_vector(
        self, movie_scores: Dict[str, float], cache: Dict[str, Optional[np.ndarray]]
    ) -> Optional[np.ndarray]:
        acc: Optional[np.ndarray] = None
        for m, w in movie_scores.items():
            if w >= -1e-9:
                continue
            ev = self._embed_vec_for_title(str(m), cache)
            if ev is None:
                continue
            v = np.asarray(ev, dtype=np.float64)
            if acc is None:
                acc = np.zeros_like(v, dtype=np.float64)
            acc += abs(float(w)) * v
        return acc

    def _retrieval_query_specs(
        self,
        movie_scores: Dict[str, float],
        title: Optional[str],
        resolved_seed: Optional[str],
        cache: Dict[str, Optional[np.ndarray]],
    ) -> Tuple[List[Tuple[np.ndarray, float]], str]:
        """
        Multi-interest: KMeans(k≤3) trên vector các phim trọng số dương → mỗi cụm một query vector
        (centroid − λ×neg, λ=QUERY_NEG_WEIGHT); trọng số merge = tổng hành vi dương trong cụm / tổng dương.
        Trả ([] , fb) nếu không đủ dữ liệu — caller fallback _build_weighted_query_vector.
        """
        fb = self._build_weighted_query(movie_scores=movie_scores, title=title)
        if self.embeddings is None:
            return [], fb

        if recommend_single_ann_query():
            return [], fb

        pos_items: List[Tuple[np.ndarray, float]] = []
        pos_titles: Set[str] = set()
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            ev = self._embed_vec_for_title(str(m), cache)
            if ev is None:
                continue
            pos_items.append((np.asarray(ev, dtype=np.float64), float(w)))
            pos_titles.add(str(m).strip())

        if resolved_seed:
            st = str(resolved_seed).strip()
            if st not in pos_titles:
                ev = self._embed_vec_for_title(st, cache)
                if ev is not None:
                    pos_items.append((np.asarray(ev, dtype=np.float64), 1.0))
        elif title and str(title).strip():
            try:
                ev = np.asarray(self.embeddings.embed_query(str(title).strip()), dtype=np.float64)
                pos_items.append((ev, 0.95))
            except Exception:
                pass

        neg_part = self._neg_mean_vector(movie_scores, cache)
        lam = self._query_neg_weight()

        n = len(pos_items)
        if n < self._USER_CLUSTER_MIN_POSITIVES:
            return [], fb

        X = np.stack([p[0] for p in pos_items], axis=0)
        w = np.asarray([p[1] for p in pos_items], dtype=np.float64)
        wsum = float(w.sum())
        if wsum < 1e-12:
            return [], fb

        k = int(min(self._USER_INTEREST_K, n))
        specs: List[Tuple[np.ndarray, float]] = []

        if _SKLearnKMeans is not None and k >= 1:
            try:
                km = _SKLearnKMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=10,
                    max_iter=100,
                )
                labels = km.fit_predict(X)
                for c in range(k):
                    mask = labels == c
                    if not np.any(mask):
                        continue
                    wc = float(w[mask].sum())
                    cent = np.sum(X[mask] * w[mask, np.newaxis], axis=0) / max(wc, 1e-12)
                    raw = cent.copy()
                    if neg_part is not None:
                        raw = raw - lam * neg_part
                    nr = float(np.linalg.norm(raw))
                    if nr < 1e-12:
                        continue
                    qv = raw / nr
                    specs.append((qv, wc / wsum))
            except Exception as e:
                logging.warning("KMeans user-interest: %s — fallback một vector.", e)
                specs = []

        if not specs:
            pos_part = np.sum(X * w[:, np.newaxis], axis=0) / wsum
            raw = pos_part.copy()
            if neg_part is not None:
                raw = raw - lam * neg_part
            nr = float(np.linalg.norm(raw))
            if nr > 1e-12:
                specs.append((raw / nr, 1.0))

        ssum = sum(sw for _, sw in specs)
        if ssum < 1e-12:
            return [], fb
        specs = [(qv, sw / ssum) for qv, sw in specs]
        specs.sort(key=lambda t: -t[1])
        return specs, fb

    @staticmethod
    def _blended_embedding_sim(
        cand_e: np.ndarray, specs: List[Tuple[np.ndarray, float]]
    ) -> float:
        if not specs:
            return 0.5
        s = 0.0
        for qv, cw in specs:
            cos_q = MovieRecommender._cosine_vec(qv, cand_e)
            s += float(cw) * (cos_q + 1.0) / 2.0
        return float(s)

    def heuristic_intent_weights(self, movie_scores: Dict[str, float]) -> Dict[str, float]:
        """Intent = 0.4 semantic + 0.3 behavior + 0.3 tone/persona."""
        mood = self._aggregate_user_mood_from_positives(movie_scores)
        mains = self._user_positive_main_genres(movie_scores)

        semantic = {"sci_fi_mind_bending": 0.0, "romance_light": 0.0, "psychological": 0.0}
        taste_tokens = {str(x).lower() for x in self._positive_taste_tokens(movie_scores)}
        for tok in taste_tokens:
            if any(x in tok for x in ("dream", "memory", "parallel", "reality", "time", "simulation", "mind")):
                semantic["sci_fi_mind_bending"] += 1.0
                semantic["psychological"] += 0.6
            if any(x in tok for x in ("romance", "love", "charming", "elegant", "classy", "witty")):
                semantic["romance_light"] += 0.95
            if any(x in tok for x in ("crime", "thief", "theft", "caper", "artthief", "forgery", "gentlemanthief", "jewel")):
                semantic["romance_light"] += 0.7
            if any(x in tok for x in ("psychological", "existential", "conscious", "philosoph")):
                semantic["psychological"] += 0.9
                semantic["sci_fi_mind_bending"] += 0.3

        behavior = {"sci_fi_mind_bending": 0.0, "romance_light": 0.0, "psychological": 0.0}
        behavior["sci_fi_mind_bending"] = 0.22 + 0.34 * mood.get("philosophical", 0.0) + (0.26 if "scifi" in mains else 0.0)
        behavior["romance_light"] = (
            0.2
            + 0.38 * mood.get("romantic", 0.0)
            + 0.28 * mood.get("light", 0.0)
            + (0.24 if mains & {"romance", "comedy"} else 0.0)
        )
        behavior["psychological"] = 0.22 + 0.32 * mood.get("philosophical", 0.0) + (0.12 if "drama" in mains else 0.0)
        if mood.get("horror", 0) > 0.45:
            behavior["psychological"] += 0.08

        tone_persona = {"sci_fi_mind_bending": 0.0, "romance_light": 0.0, "psychological": 0.0}
        tone_persona["romance_light"] = 0.18 + 0.45 * mood.get("romantic", 0.0) + 0.34 * mood.get("light", 0.0)
        tone_persona["sci_fi_mind_bending"] = 0.16 + 0.42 * mood.get("philosophical", 0.0)
        tone_persona["psychological"] = 0.16 + 0.28 * mood.get("philosophical", 0.0) + 0.12 * mood.get("dark", 0.0)
        pos_years: List[int] = []
        classy_pref = 0.0
        classy_den = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            row = self._movies_by_title.get(str(m).strip())
            if not row:
                continue
            wt = float(w)
            classy_den += wt
            blob = (str(row.get("genres") or "") + " " + str(row.get("keywords") or "")).lower()
            if (
                ("crime" in blob or "romance" in blob or "comedy" in blob)
                and any(x in blob for x in ("thief", "theft", "caper", "artthief", "forgery", "gentlemanthief", "jewel"))
                and not any(x in blob for x in ("prison", "gangster", "drug", "mafia", "war", "murder"))
            ):
                classy_pref += wt
            try:
                yy = int(row.get("year") or 0)
                if yy > 1900:
                    pos_years.append(yy)
            except (TypeError, ValueError):
                pass
        classy_ratio = classy_pref / classy_den if classy_den > 1e-9 else 0.0
        if classy_ratio >= 0.25:
            tone_persona["romance_light"] += 0.26
        if pos_years:
            era_mean = sum(pos_years) / max(1, len(pos_years))
            if 1950 <= era_mean <= 1979:
                tone_persona["romance_light"] += 0.1
                tone_persona["psychological"] += 0.04

        out = {
            "sci_fi_mind_bending": 0.4 * semantic["sci_fi_mind_bending"] + 0.3 * behavior["sci_fi_mind_bending"] + 0.3 * tone_persona["sci_fi_mind_bending"],
            "romance_light": 0.4 * semantic["romance_light"] + 0.3 * behavior["romance_light"] + 0.3 * tone_persona["romance_light"],
            "psychological": 0.4 * semantic["psychological"] + 0.3 * behavior["psychological"] + 0.3 * tone_persona["psychological"],
        }
        tot = sum(out.values())
        if tot < 1e-9:
            return {"sci_fi_mind_bending": 0.34, "romance_light": 0.33, "psychological": 0.33}
        return {k: out[k] / tot for k in ("sci_fi_mind_bending", "romance_light", "psychological")}

    def intent_alignment_score(
        self, row: Optional[Dict[str, Any]], intent_w: Dict[str, float]
    ) -> float:
        """Điểm 0..1 khớp intent (dùng sau hybrid để rerank nhẹ)."""
        if not row:
            return 0.5
        m = self._mood_scores_from_row(row)
        main = self._main_genre_bucket_from_row(row)
        s_sci = 0.28
        if main == "scifi":
            s_sci = 0.55 + 0.35 * min(1.0, m.get("philosophical", 0.0))
        elif m.get("philosophical", 0) > 0.42:
            s_sci = 0.42 + 0.2 * float(main == "animation")
        s_rom = 0.22 + 0.5 * m.get("romantic", 0.0) + 0.35 * m.get("light", 0.0)
        if main in ("romance", "comedy"):
            s_rom = min(1.0, s_rom + 0.25)
        s_psy = 0.25 + 0.45 * m.get("philosophical", 0.0)
        if main == "horror":
            s_psy = min(1.0, s_psy + 0.15)
        if m.get("horror", 0) > 0.65:
            s_psy = min(1.0, s_psy + 0.1)
        return float(
            intent_w.get("sci_fi_mind_bending", 0.34) * s_sci
            + intent_w.get("romance_light", 0.33) * s_rom
            + intent_w.get("psychological", 0.33) * s_psy
        )

    def _build_weighted_query_vector(
        self,
        movie_scores: Dict[str, float],
        title: Optional[str],
        resolved_seed: Optional[str],
        cache: Dict[str, Optional[np.ndarray]],
    ) -> Tuple[Optional[np.ndarray], str]:
        """
        Query vector = normalize(pos_vec − λ×neg_vec), λ từ QUERY_NEG_WEIGHT.
        pos_vec = seed + Σ_{w>0} w·E(soup); neg_vec = Σ_{w<0} |w|·E(soup).
        Tránh trộn trực tiếp trọng số âm lớn (vd. −1.35) làm lệch toàn bộ không gian.
        """
        if self.embeddings is None:
            return None, self._build_weighted_query(movie_scores=movie_scores, title=title)

        def _sum_weighted(weighted: List[Tuple[float, np.ndarray]]) -> Optional[np.ndarray]:
            acc: Optional[np.ndarray] = None
            for w, vec in weighted:
                if abs(w) < 1e-12:
                    continue
                v = np.asarray(vec, dtype=np.float64)
                if acc is None:
                    acc = np.zeros_like(v, dtype=np.float64)
                acc += float(w) * v
            return acc

        pos_wv: List[Tuple[float, np.ndarray]] = []
        neg_wv: List[Tuple[float, np.ndarray]] = []
        for m, w in movie_scores.items():
            if abs(w) < 1e-9:
                continue
            ev = self._embed_vec_for_title(str(m), cache)
            if ev is None:
                continue
            if w > 0:
                pos_wv.append((float(w), ev))
            else:
                neg_wv.append((abs(float(w)), ev))

        pos_wv = self._decay_positive_query_weights(pos_wv)

        pos_part = _sum_weighted(pos_wv)
        neg_part = _sum_weighted(neg_wv)

        if resolved_seed:
            ev = self._embed_vec_for_title(str(resolved_seed), cache)
            if ev is not None:
                if pos_part is None:
                    pos_part = np.zeros_like(ev, dtype=np.float64)
                pos_part = pos_part + 1.0 * ev
        elif title and str(title).strip():
            try:
                ev = np.asarray(self.embeddings.embed_query(str(title).strip()), dtype=np.float64)
                if pos_part is None:
                    pos_part = np.zeros_like(ev, dtype=np.float64)
                pos_part = pos_part + 0.95 * ev
            except Exception:
                pass

        if pos_part is None and neg_part is None:
            fb = self._build_weighted_query(movie_scores=movie_scores, title=title)
            try:
                ev = np.asarray(self.embeddings.embed_query(fb), dtype=np.float64)
                n = float(np.linalg.norm(ev))
                if n < 1e-12:
                    return None, fb
                return ev / n, fb
            except Exception:
                return None, fb

        if pos_part is None:
            pos_part = np.zeros_like(neg_part, dtype=np.float64)
        if neg_part is None:
            neg_part = np.zeros_like(pos_part, dtype=np.float64)

        lam = self._query_neg_weight()
        acc = pos_part - lam * neg_part
        n = float(np.linalg.norm(acc))
        if n < 1e-12:
            fb = self._build_weighted_query(movie_scores=movie_scores, title=title)
            try:
                ev = np.asarray(self.embeddings.embed_query(fb), dtype=np.float64)
                nn = float(np.linalg.norm(ev))
                if nn < 1e-12:
                    return None, fb
                return ev / nn, fb
            except Exception:
                return None, fb
        return acc / n, self._build_weighted_query(movie_scores=movie_scores, title=title)

    def _compute_behavior_boost_embedding(
        self,
        candidate_vec: np.ndarray,
        movie_scores: Dict[str, float],
        cache: Dict[str, Optional[np.ndarray]],
    ) -> float:
        """
        Tách dương / âm để tránh dislike (|w| lớn) làm mọi cosine cộng hưởng âm:
        boost = pos_boost − BEHAVIOR_EMBED_NEG_COEF × neg_boost (coef mặc định ~1.0),
        pos_boost = Σ_{w>0} w·cos(cand, E(h)), neg_boost = Σ_{w<0} |w|·cos(cand, E(h)).
        """
        pos_boost = 0.0
        neg_boost = 0.0
        for hist_title, w in movie_scores.items():
            if abs(w) < 1e-12:
                continue
            hv = self._embed_vec_for_title(str(hist_title), cache)
            if hv is None:
                continue
            sim = self._cosine_vec(candidate_vec, hv)
            if w > 0:
                pos_boost += float(w) * sim
            else:
                neg_boost += abs(float(w)) * sim
        try:
            neg_lam = float(os.getenv("BEHAVIOR_EMBED_NEG_COEF", "1.0") or 1.0)
        except ValueError:
            neg_lam = 1.0
        neg_lam = max(0.35, min(1.55, neg_lam))
        return pos_boost - neg_lam * neg_boost

    def _positive_taste_tokens(self, movie_scores: Dict[str, float]) -> Set[str]:
        """Genre + keyword (đã lọc) từ phim có trọng số dương — tránh boost theo địa danh."""
        out: Set[str] = set()
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            fac = self._parse_soup_facets(self._soup_str(str(m)))
            out |= self._filter_taste_keywords(fac["keywords"])
            out |= {g for g in fac["genres"] if g not in self._SHALLOW_GENRE_TOKENS}
        return out

    def _decay_positive_query_weights(
        self, pos_wv: List[Tuple[float, np.ndarray]]
    ) -> List[Tuple[float, np.ndarray]]:
        """
        Giảm một phim/seed chiếm quá lớn phần trọng số dương (vd. Taxi Driver) — mặc định sqrt-scale
        rồi giữ tổng khối lượng, để vector gần centroid đa phim hơn.
        """
        mode = (os.getenv("QUERY_POS_WEIGHT_DECAY") or "sqrt").strip().lower()
        if mode in ("0", "none", "off") or len(pos_wv) < 2:
            return pos_wv
        try:
            power = float(os.getenv("QUERY_POS_WEIGHT_DECAY_POWER", "0.5") or 0.5)
        except ValueError:
            power = 0.5
        power = max(0.38, min(0.92, power))
        if mode == "sqrt":
            power = 0.5
        s_orig = sum(max(0.0, float(w)) for w, _ in pos_wv)
        if s_orig < 1e-12:
            return pos_wv
        ws = [(max(0.0, float(w)) ** power, v) for w, v in pos_wv]
        s_new = sum(w for w, _ in ws)
        if s_new < 1e-18:
            return pos_wv
        scale = s_orig / s_new
        return [(w * scale, v) for w, v in ws]

    def _persona_confidence_factor(self, movie_scores: Dict[str, float]) -> float:
        """Ít tín hiệu dương → giảm mạnh persona (director/cast/era) để khớp confidence thấp."""
        n = 0
        for _m, s in movie_scores.items():
            try:
                if float(s) > 0.05:
                    n += 1
            except (TypeError, ValueError):
                continue
        if n >= 15:
            return 1.0
        if n >= 5:
            return 0.64
        if n >= 2:
            return 0.30
        return 0.08

    def _taste_overlap_bonus(self, movie_name: Optional[str], taste_tokens: Set[str]) -> float:
        """Cộng nhẹ khi trùng token chủ đề (genre hoặc keyword đã lọc)."""
        if not taste_tokens or not movie_name:
            return 0.0
        fac = self._parse_soup_facets(self._soup_str(str(movie_name)))
        cand_kw = self._filter_taste_keywords(fac["keywords"])
        cand = cand_kw | fac["genres"]
        inter = cand & taste_tokens
        if not inter:
            return 0.0
        return min(0.04, 0.012 * len(inter))

    def _persona_boost(self, movie_name: Optional[str], movie_scores: Dict[str, float]) -> float:
        """Level-2: director/cast + era + classy-crime persona từ phim user thích."""
        if not movie_name or not self._movies_by_title:
            return 0.0
        row = self._movies_by_title.get(str(movie_name).strip())
        if not row:
            return 0.0
        cand_dir = str(row.get("director") or "").strip().lower()
        cand_cast = str(row.get("cast") or "").lower()
        cand_genres = str(row.get("genres") or "").lower()
        cand_kw = str(row.get("keywords") or "").lower()
        pos_dirs: Set[str] = set()
        pos_cast_parts: List[str] = []
        pos_years: List[int] = []
        classy_pref = 0.0
        classy_weight = 0.0
        for m, w in movie_scores.items():
            if w <= 1e-9:
                continue
            r = self._movies_by_title.get(str(m).strip())
            if not r:
                continue
            d = str(r.get("director") or "").strip().lower()
            if d:
                pos_dirs.add(d)
            c = str(r.get("cast") or "").lower()
            if c:
                pos_cast_parts.append(c)
            try:
                yy = int(r.get("year") or 0)
                if yy > 1900:
                    pos_years.append(yy)
            except (TypeError, ValueError):
                pass
            blob = (str(r.get("genres") or "") + " " + str(r.get("keywords") or "")).lower()
            wt = float(w)
            classy_weight += wt
            if (
                ("crime" in blob or "romance" in blob or "comedy" in blob)
                and any(x in blob for x in ("thief", "theft", "artthief", "forgery", "gentlemanthief", "caper", "jewel"))
                and not any(x in blob for x in ("prison", "gangster", "drug", "mafia", "war", "murder"))
            ):
                classy_pref += wt
        boost = 0.0
        if cand_dir and cand_dir in pos_dirs:
            boost += 0.08
        classy_ratio = classy_pref / classy_weight if classy_weight > 1e-9 else 0.0
        if classy_ratio >= 0.28:
            cand_blob = f"{cand_genres} {cand_kw}"
            classy_hits = (
                ("crime" in cand_blob or "romance" in cand_blob or "comedy" in cand_blob)
                and any(x in cand_blob for x in ("thief", "theft", "artthief", "forgery", "gentlemanthief", "caper", "jewel", "museum"))
                and not any(x in cand_blob for x in ("prison", "gangster", "drug", "mafia", "war", "murder"))
            )
            if classy_hits:
                boost += 0.045
        if pos_years:
            try:
                cand_year = int(row.get("year") or 0)
            except (TypeError, ValueError):
                cand_year = 0
            if cand_year > 1900:
                era_mean = sum(pos_years) / max(1, len(pos_years))
                if 1950 <= era_mean <= 1979 and 1950 <= cand_year <= 1979:
                    boost += 0.04
                elif abs(cand_year - era_mean) <= 12:
                    boost += 0.025
        if not cand_cast or not pos_cast_parts:
            return min(boost, 0.18)

        def _cast_chunks(s: str) -> Set[str]:
            parts = re.split(r"[^\w]+", s)
            return {p.lower() for p in parts if len(p) >= 6}

        cset = _cast_chunks(cand_cast)
        pset: Set[str] = set()
        for pc in pos_cast_parts:
            pset |= _cast_chunks(pc)
        inter = cset & pset
        if inter:
            boost += min(0.06, 0.015 * len(inter))
        return min(boost, 0.18)

    @staticmethod
    def _quality_norm(quality_score: float) -> float:
        return max(0.0, min(1.0, float(quality_score) / 10.0))

    @staticmethod
    def _pop_log_term(popularity: float) -> float:
        return math.log1p(max(0.0, float(popularity))) / 5.0

    def _ann_search_documents(self, query_vec: Optional[np.ndarray], k: int, fallback_text: str):
        """Trả [(Document, ann_score_raw), ...] — FAISS/Weaviate hoặc fallback text."""
        db = self.vector_db
        if query_vec is not None and hasattr(db, "similarity_search_with_score_by_vector"):
            try:
                qv = query_vec.tolist() if hasattr(query_vec, "tolist") else list(query_vec)
                out = db.similarity_search_with_score_by_vector(qv, k=k)
                if out:
                    return out
                logging.info(
                    "ANN (FAISS) vector search trả 0 kết quả — fallback similarity_search text (k=%s).",
                    k,
                )
            except Exception as e:
                logging.warning("FAISS similarity_search_with_score_by_vector: %s", e)
        if query_vec is not None and hasattr(db, "_perform_search"):
            try:
                qv = query_vec.tolist() if hasattr(query_vec, "tolist") else list(query_vec)
                out = db._perform_search("", k, return_score=True, vector=qv)
                if out:
                    return out
                logging.info(
                    "ANN (Weaviate) vector search trả 0 kết quả — fallback similarity_search text (k=%s).",
                    k,
                )
            except Exception as e:
                logging.warning("Weaviate _perform_search by vector: %s", e)
        try:
            return [(d, 0.0) for d in db.similarity_search(fallback_text, k=k)]
        except Exception as e:
            logging.warning("similarity_search fallback: %s", e)
            return []

    def _diversity_cluster_from_row(self, row: Dict[str, Any]) -> str:
        """Nhóm thô cho UX (horror / anime / sci-fi / romance / …)."""
        g = str(row.get("genres") or "").lower()
        if "horror" in g:
            return "horror"
        if "animation" in g:
            return "anime"
        if "science fiction" in g or "sciencefiction" in g.replace(" ", "") or "sci-fi" in g:
            return "scifi"
        if "romance" in g or "romantic" in g:
            return "romance"
        if "comedy" in g:
            return "comedy"
        return "other"

    def _diversity_cluster_for_item(self, item: Dict[str, Any]) -> str:
        m = item.get("movie")
        if not m or not self._movies_by_title:
            return "other"
        row = self._movies_by_title.get(str(m).strip())
        if not row:
            return "other"
        return self._diversity_cluster_from_row(row)

    def _main_genre_for_item(self, item: Dict[str, Any]) -> str:
        m = item.get("movie")
        if not m or not self._movies_by_title:
            return "other"
        row = self._movies_by_title.get(str(m).strip())
        if not row:
            return "other"
        return self._main_genre_bucket_from_row(row)

    def _diversity_pick_topk(self, items: List[Dict], top_k: int) -> List[Dict]:
        """MMR-like selection: giữ relevance nhưng phạt ứng viên quá giống các phim đã chọn.

        Perf:
          - Cap pool xuống tối đa DIV_PICK_POOL_CAP (default 60) trước khi MMR —
            tránh O(pool × top_k × len(selected)) blow-up khi pool ~400.
          - Memoize row / soup-facets / mood per movie để mỗi candidate parse 1 lần.
        """
        if top_k <= 0 or not items:
            return []
        try:
            pool_cap = int(os.getenv("DIV_PICK_POOL_CAP", "60") or 60)
        except ValueError:
            pool_cap = 60
        pool_cap = max(top_k + 5, min(400, pool_cap))
        pool = sorted(items, key=lambda x: -float(x.get("ranking_score", 0.0)))[:pool_cap]
        selected: List[Dict] = []
        remaining = list(pool)
        max_dark = max(2, min(4, top_k // 3 + 1))
        try:
            div_bonus_coef = float(os.getenv("DIV_PICK_BONUS_COEF", "0.09") or 0.09)
        except ValueError:
            div_bonus_coef = 0.09
        try:
            mmr_lambda = float(os.getenv("MMR_LAMBDA", "0.62") or 0.62)
        except ValueError:
            mmr_lambda = 0.62
        mmr_lambda = max(0.45, min(0.9, mmr_lambda))

        # Per-movie memo — gọi 1 lần / phim, dùng lại trong similarity + penalty.
        _row_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        _facets_cache: Dict[str, Dict[str, Any]] = {}
        _mood_cache: Dict[str, Dict[str, float]] = {}

        def _row_of(name: str) -> Optional[Dict[str, Any]]:
            key = str(name or "").strip()
            if key in _row_cache:
                return _row_cache[key]
            r = self._movies_by_title.get(key) if self._movies_by_title else None
            _row_cache[key] = r
            return r

        def _facets_of(name: str) -> Dict[str, Any]:
            key = str(name or "").strip()
            cached = _facets_cache.get(key)
            if cached is not None:
                return cached
            f = self._parse_soup_facets(self._soup_str(key))
            _facets_cache[key] = f
            return f

        def _mood_of(name: str) -> Dict[str, float]:
            key = str(name or "").strip()
            cached = _mood_cache.get(key)
            if cached is not None:
                return cached
            r = _row_of(key)
            m = self._mood_scores_from_row(r) if r else {}
            _mood_cache[key] = m
            return m

        def similarity_to_selected(cand: Dict, sel: List[Dict]) -> float:
            if not sel:
                return 0.0
            cand_name = str(cand.get("movie", "")).strip()
            row_c = _row_of(cand_name)
            if not row_c:
                return 0.0
            cf = _facets_of(cand_name)
            cm = _mood_of(cand_name)
            sims: List[float] = []
            for s in sel:
                s_name = str(s.get("movie", "")).strip()
                row_s = _row_of(s_name)
                if not row_s:
                    continue
                sf = _facets_of(s_name)
                sm = _mood_of(s_name)
                genre_sim = 0.0
                if cf["genres"] or sf["genres"]:
                    inter = len(cf["genres"] & sf["genres"])
                    union = len(cf["genres"] | sf["genres"])
                    genre_sim = inter / max(1, union)
                kw_sim = 0.0
                ck = self._filter_taste_keywords(cf["keywords"])
                sk = self._filter_taste_keywords(sf["keywords"])
                if ck or sk:
                    kw_sim = len(ck & sk) / max(1, len(ck | sk))
                tone_sim = 1.0 - min(
                    1.0,
                    (
                        abs(cm.get("light", 0.0) - sm.get("light", 0.0))
                        + abs(cm.get("dark", 0.0) - sm.get("dark", 0.0))
                        + abs(cm.get("romantic", 0.0) - sm.get("romantic", 0.0))
                    ) / 3.0,
                )
                same_main = 1.0 if self._main_genre_bucket_from_row(row_c) == self._main_genre_bucket_from_row(row_s) else 0.0
                sims.append(0.38 * genre_sim + 0.18 * kw_sim + 0.24 * tone_sim + 0.20 * same_main)
            return max(sims) if sims else 0.0

        def penalty(cand: Dict, sel: List[Dict]) -> float:
            pen = 0.0
            cand_name = str(cand.get("movie", "")).strip()
            cf = _facets_of(cand_name)
            cc = self._diversity_cluster_for_item(cand)
            cnt_cc = sum(1 for s in sel if self._diversity_cluster_for_item(s) == cc)
            if cnt_cc >= self._DIV_MAX_PER_CLUSTER:
                pen += 0.32
            mg = self._main_genre_for_item(cand)
            cnt_mg = sum(1 for s in sel if self._main_genre_for_item(s) == mg)
            if mg != "other" and cnt_mg >= self._DIV_MAX_PER_MAIN_GENRE:
                pen += 0.28
            if mg != "other" and cnt_mg > 0:
                pen += self._DIV_GENRE_SOFT_PEN * max(0, cnt_mg - 1)

            row_c = _row_of(cand_name)
            if row_c:
                cm = _mood_of(cand_name)
                dark_sel = 0
                for s in sel:
                    rr = _row_of(str(s.get("movie", "")).strip())
                    if rr and _mood_of(str(s.get("movie", "")).strip()).get("dark", 0) > 0.62:
                        dark_sel += 1
                if dark_sel >= max_dark and cm.get("dark", 0) > 0.64:
                    pen += 0.14
                if dark_sel >= max_dark and cm.get("light", 0) > 0.48:
                    pen -= 0.07

            try:
                max_gh = int(os.getenv("DIV_MAX_GRIM_HEIST", "2") or 2)
            except ValueError:
                max_gh = 2
            max_gh = max(1, min(5, max_gh))
            gh = 0
            for s in sel:
                rr = _row_of(str(s.get("movie", "")).strip())
                if rr and self._is_grim_heist_thriller_row(rr):
                    gh += 1
            if row_c and self._is_grim_heist_thriller_row(row_c):
                if gh >= max_gh:
                    pen += 0.68
                elif gh >= 1:
                    pen += 0.24 * gh
                else:
                    pen += 0.06

            try:
                max_ch = int(os.getenv("DIV_MAX_CRIME_HEAVY", "3") or 3)
            except ValueError:
                max_ch = 3
            max_ch = max(2, min(6, max_ch))
            ch = 0
            for s in sel:
                rr = _row_of(str(s.get("movie", "")).strip())
                if rr and self._is_crime_heavy_row(rr):
                    ch += 1
            if row_c and self._is_crime_heavy_row(row_c):
                if ch >= max_ch:
                    pen += 0.52
                elif ch >= 2:
                    pen += 0.18 * (ch - 1)

            try:
                crime_freq_coef = float(os.getenv("DIV_CRIME_FREQ_PENALTY", "0.1") or 0.1)
            except ValueError:
                crime_freq_coef = 0.1
            crime_freq_coef = max(0.0, min(0.22, crime_freq_coef))

            def _row_has_crime(rr: Optional[Dict[str, Any]]) -> bool:
                if not rr:
                    return False
                return "crime" in str(rr.get("genres") or "").lower()

            crime_n = sum(1 for s in sel if _row_has_crime(_row_of(str(s.get("movie", "")).strip())))
            if row_c and _row_has_crime(row_c) and crime_n > 0:
                pen += crime_freq_coef * float(crime_n)

            try:
                spy_max = int(os.getenv("DIV_MAX_SPY_ESPIO", "2") or 2)
            except ValueError:
                spy_max = 2
            spy_max = max(1, min(5, spy_max))
            spy_n = 0
            for s in sel:
                rr = _row_of(str(s.get("movie", "")).strip())
                if rr and self._spy_espionage_cluster_row(rr):
                    spy_n += 1
            if row_c and self._spy_espionage_cluster_row(row_c):
                if spy_n >= spy_max:
                    pen += 0.31
                elif spy_n >= 1:
                    pen += 0.09 + 0.07 * float(spy_n - 1)

            for s in sel:
                sf = _facets_of(str(s.get("movie", "")).strip())
                if cf["director"] and sf["director"] and cf["director"] == sf["director"]:
                    pen += self._DIV_PEN_DIRECTOR
                if cf["genres"] and sf["genres"] and (cf["genres"] & sf["genres"]):
                    pen += self._DIV_PEN_GENRE * min(3, len(cf["genres"] & sf["genres"]))
            return pen

        while len(selected) < top_k and remaining:
            best_i = 0
            best_adj = -1e18
            for i, it in enumerate(remaining):
                mg_n = self._main_genre_for_item(it)
                cnt_same_mg = sum(1 for s in selected if self._main_genre_for_item(s) == mg_n)
                div_b = div_bonus_coef / (1.0 + float(cnt_same_mg))
                rel = float(it.get("ranking_score", 0.0))
                sim_sel = similarity_to_selected(it, selected)
                adj = mmr_lambda * rel - (1.0 - mmr_lambda) * sim_sel - penalty(it, selected) + div_b
                if adj > best_adj:
                    best_adj = adj
                    best_i = i
            selected.append(remaining.pop(best_i))
        return selected

    def _global_related_to(
        self,
        title: Optional[str],
        resolved_seed: Optional[str],
        movie_scores: Dict[str, float],
        behaviors: Optional[List[Dict]],
        related_users: Optional[List[Dict]],
    ) -> List[Dict]:
        """Các nguồn tín hiệu dùng để dựng truy vấn (chung cho cả phiên gợi ý)."""
        out: List[Dict] = []
        if resolved_seed:
            out.append(
                {
                    "role": "seed_movie",
                    "ref": str(resolved_seed),
                    "description": "Tiêu đề neo trong dataset (khớp với input của bạn).",
                }
            )
        elif title and str(title).strip():
            out.append(
                {
                    "role": "free_text_query",
                    "ref": str(title).strip(),
                    "description": "Chuỗi tìm không khớp tên phim trong DB — dùng embedding câu tìm.",
                }
            )
        bh = []
        for b in behaviors or []:
            m = b.get("movie")
            r = self._resolve_title(m) if m else None
            if r:
                bh.append(
                    {
                        "movie": r,
                        "action": b.get("action", "watch"),
                        "rating": b.get("rating"),
                    }
                )
        if bh:
            out.append({"role": "your_history", "events": bh[:12]})
        ru_n = len(related_users or [])
        if ru_n:
            out.append(
                {
                    "role": "related_users",
                    "group_count": ru_n,
                    "description": "Đã trộn hành vi từ user khác (nhân trọng số similarity).",
                }
            )
        top_pref = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        if top_pref:
            out.append(
                {
                    "role": "behavior_weights",
                    "top_movies": [{"movie": k, "weight": round(v, 4)} for k, v in top_pref],
                }
            )
        if not out:
            out.append(
                {
                    "role": "generic_query",
                    "description": "Không có seed/hành vi — dùng truy vấn embedding chung.",
                }
            )
        return out

    @staticmethod
    def _why_ranking_breakdown_vi(
        behavior_boost: float,
        embedding_sim: float,
        quality_score: float,
        popularity: float,
        quality_norm: float,
        pop_term: float,
        linear_rank_score: float,
        final_rank_score: float,
        used_embedding_path: bool,
        persona_boost: float = 0.0,
        kw_bonus: float = 0.0,
    ) -> str:
        """Công thức ranking (embedding path) hoặc tóm tắt fallback — điểm hiển thị = sigmoid(3×linear)."""
        sk = MovieRecommender._SIGMOID_K
        if not used_embedding_path:
            wb = MovieRecommender._w_behavior()
            we = MovieRecommender._W_EMBEDDING_SIM
            wq = MovieRecommender._W_QUALITY
            wp = MovieRecommender._W_POP_LOG
            emb_n = 0.5
            t_bh = wb * behavior_boost
            t_em = we * emb_n
            t_q = wq * quality_norm
            t_p = wp * pop_term
            return (
                f"Vì sao có điểm xếp hạng ≈{final_rank_score:.4f} (fallback văn bản): "
                f"linear ≈ {wb:.2f}×boost + {we:.2f}×0,5 (không có sim_embed) + {wq:.2f}×(điểm/10) + {wp:.2f}×(ln(1+pop)/5); "
                f"hiển thị = sigmoid({sk:g}×linear) với linear≈{linear_rank_score:.3f}. "
                f"boost={behavior_boost:.3f}→{t_bh:.3f}; điểm→{t_q:.3f}; pop→{t_p:.3f}."
            )
        wb = MovieRecommender._w_behavior()
        we = MovieRecommender._W_EMBEDDING_SIM
        wq = MovieRecommender._W_QUALITY
        wp = MovieRecommender._W_POP_LOG
        bb_c = MovieRecommender._effective_behavior_boost_tanh(behavior_boost)
        t_bh = wb * bb_c
        t_em = we * embedding_sim
        t_q = wq * quality_norm
        t_p = wp * pop_term
        lam = MovieRecommender._query_neg_weight()
        try:
            bneg = float(os.getenv("BEHAVIOR_EMBED_NEG_COEF", "1.0") or 1.0)
        except ValueError:
            bneg = 1.0
        path = (
            f"Truy vấn vector faceted 0,2G+0,3K+0,5P; query = chuẩn hoá (pos_vec − {lam:.2f}×neg_vec); "
            f"boost_hành_vi = pos_boost − {bneg:.2f}×neg_boost. "
            "Có thể +persona (đạo diễn/cast) + bonus từ khoá chủ đề; ×0,88 / −0,07 khi boost gốc âm. "
            f"Điểm hiển thị = sigmoid({sk:g}×linear) để tách top rõ hơn."
        )
        return (
            f"Vì sao có điểm xếp hạng ≈{final_rank_score:.4f}: "
            f"linear ≈ {wb:.2f}×boost̃ + {we:.2f}×sim_embed + {wq:.2f}×(điểm/10) + {wp:.2f}×(ln(1+pop)/5) "
            f"+ persona {persona_boost:.3f} + bonus_kw {kw_bonus:.3f} → linear={linear_rank_score:.3f} → sigmoid → {final_rank_score:.4f}. "
            f"boost̃ kẹp [-3,3] (gốc {behavior_boost:.3f}); thành phần: boost̃→{t_bh:.3f}; sim→{t_em:.3f}; "
            f"điểm→{t_q:.3f}; pop→{t_p:.3f}. {path}"
        )

    def _reason_for_item(
        self,
        movie_name: Optional[str],
        behavior_boost: float,
        quality_score: float,
        final_rank_score: float,
        resolved_seed: Optional[str],
        title: Optional[str],
        movie_scores: Dict[str, float],
        popularity: float = 0.0,
        *,
        embedding_sim: float = 0.0,
        quality_norm: Optional[float] = None,
        pop_term: Optional[float] = None,
        used_embedding_path: bool = False,
        linear_rank_score: float = 0.0,
        persona_boost: float = 0.0,
        kw_bonus: float = 0.0,
    ) -> str:
        """
        Giải thích heuristic (không phải LLM): ngữ cảnh lịch sử + vì sao xếp hạng + trùng nội dung có thể đo được.
        LLM sinh `llm_reason` ở tầng API khi bật rerank + có model.
        """
        qn = self._quality_norm(quality_score) if quality_norm is None else quality_norm
        pt = self._pop_log_term(popularity) if pop_term is None else pop_term
        parts = []
        if used_embedding_path:
            if behavior_boost < -0.2:
                parts.append(
                    f"Ứng viên «{movie_name}» lệch hoặc trái chiều với cụm sở thích embedding "
                    f"(boost hành-vi-cosine ≈ {behavior_boost:.3f}). "
                )
            elif behavior_boost > 0.2:
                parts.append(
                    f"Ứng viên «{movie_name}» khớp mạnh hướng sở thích từ lịch sử theo cosine embedding "
                    f"(boost ≈ {behavior_boost:.3f}). "
                )
            else:
                parts.append(
                    f"Ứng viên «{movie_name}» khớp vừa phải profile embedding (boost ≈ {behavior_boost:.3f}). "
                )
        elif behavior_boost < -1e-6:
            parts.append(
                f"Bạn đã đánh giá thấp «{movie_name}» trong lịch sử (điểm hành vi {behavior_boost:.3f}); "
                "ưu tiên bị hạ — không xem là sở thích."
            )
        elif behavior_boost > 1e-6:
            parts.append(
                f"Bạn có tín hiệu tương tác tích cực với «{movie_name}» trong lịch sử (boost hành vi {behavior_boost:.3f}). "
                "Điểm này được cộng vào xếp hạng cùng độ tương đồng nội dung."
            )
        elif movie_scores:
            pos_only = [(m, s) for m, s in movie_scores.items() if s > 1e-6]
            src = pos_only if pos_only else list(movie_scores.items())
            top_hist = sorted(src, key=lambda x: -x[1])[:3]
            hint = "», «".join(m for m, _ in top_hist)
            parts.append(
                f"Chưa có tương tác trực tiếp với «{movie_name}» trong lịch sử; "
                f"gợi ý nhờ độ gần embedding với truy vấn đã gộp từ các phim bạn quan tâm (vd. «{hint}»)."
            )
        elif resolved_seed:
            parts.append(
                f"Chưa có hành vi với «{movie_name}»; xếp hạng theo độ gần nội dung với phim neo «{resolved_seed}» (embedding)."
            )
        elif title and str(title).strip():
            parts.append(
                f"Chưa có hành vi với «{movie_name}»; xếp hạng theo độ gần với chuỗi tìm «{str(title).strip()}»."
            )
        else:
            parts.append(
                "Không có lịch sử cá nhân — chủ yếu theo độ gần nội dung chung / truy vấn mặc định."
            )

        overlap = self._why_content_overlap_vi(movie_name, movie_scores)
        if overlap:
            parts.append(overlap)

        parts.append(
            self._why_ranking_breakdown_vi(
                behavior_boost,
                embedding_sim,
                quality_score,
                popularity,
                qn,
                pt,
                linear_rank_score,
                final_rank_score,
                used_embedding_path,
                persona_boost=persona_boost,
                kw_bonus=kw_bonus,
            )
        )
        return " ".join(parts)

    def prepare_query_state(
        self,
        title: Optional[str] = None,
        behaviors: Optional[List[Dict]] = None,
        related_users: Optional[List[Dict]] = None,
        movie_score_adjustments: Optional[Dict[str, float]] = None,
    ):
        """Bước feature/query: điểm hành vi + chuỗi embed + seed + related_to (cho pipeline)."""
        movie_scores = self._aggregate_behavior_scores(behaviors=behaviors, related_users=related_users)
        if movie_score_adjustments:
            for raw_title, delta in movie_score_adjustments.items():
                try:
                    d = float(delta)
                except (TypeError, ValueError):
                    continue
                if abs(d) < 1e-12:
                    continue
                resolved = self._resolve_title(str(raw_title).strip()) if raw_title else None
                if resolved:
                    movie_scores[str(resolved)] = movie_scores.get(str(resolved), 0.0) + d
        query = self._build_weighted_query(movie_scores=movie_scores, title=title)
        resolved_seed = self._resolve_title(title) if title else None
        global_related = self._global_related_to(
            title, resolved_seed, movie_scores, behaviors, related_users
        )
        return movie_scores, query, resolved_seed, global_related

    def _finalize_deferred_ranking_reasons(
        self,
        picked: List[Dict[str, Any]],
        resolved_seed: Optional[str],
        title: Optional[str],
        movie_scores: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """Khi defer: chỉ gọi _reason_for_item cho phim vào top sau diversity."""
        if not recommend_defer_ranking_reasons():
            return picked
        out: List[Dict[str, Any]] = []
        for it in picked:
            d = dict(it)
            if "_defer_linear_rank" not in d:
                out.append(d)
                continue
            lr = float(d.pop("_defer_linear_rank"))
            used_emb = bool(d.pop("_defer_used_emb", False))
            pers = float(d.pop("_defer_persona", 0.0))
            kwb = float(d.pop("_defer_kw", 0.0))
            qn = self._quality_norm(float(d.get("score", 0.0) or 0.0))
            pt = self._pop_log_term(float(d.get("popularity", 0.0) or 0.0))
            d["reason"] = self._reason_for_item(
                d.get("movie"),
                float(d.get("behavior_boost", 0.0) or 0.0),
                float(d.get("score", 0.0) or 0.0),
                float(d.get("ranking_score", 0.0) or 0.0),
                resolved_seed,
                title,
                movie_scores,
                popularity=float(d.get("popularity", 0.0) or 0.0),
                embedding_sim=float(d.get("embedding_sim", 0.5) or 0.5),
                quality_norm=qn,
                pop_term=pt,
                used_embedding_path=used_emb,
                linear_rank_score=lr,
                persona_boost=pers,
                kw_bonus=kwb,
            )
            out.append(d)
        return out

    def get_recommendations(
        self,
        title: Optional[str] = None,
        behaviors: Optional[List[Dict]] = None,
        related_users: Optional[List[Dict]] = None,
        top_k: int = 10,
        ann_k: Optional[int] = None,
        movie_score_adjustments: Optional[Dict[str, float]] = None,
        session_mood_bias: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """
        ann_k: số láng giềng lấy từ ANN (FAISS/Weaviate). Mặc định max(30, top_k+15).
        top_k: số phim trả về sau xếp hạng.
        movie_score_adjustments: cộng thêm vào điểm hành vi theo phim (vd. feedback).
        session_mood_bias: delta mood [-1,1] sau khi aggregate (nhẹ nhàng / romantic …).
        """
        import time as _t_gr0
        _t_pq = _t_gr0.time()
        movie_scores, query, resolved_seed, global_related = self.prepare_query_state(
            title=title,
            behaviors=behaviors,
            related_users=related_users,
            movie_score_adjustments=movie_score_adjustments,
        )
        logging.info("GR_TIMING prepare_query_state: %.2fs n_behaviors=%d",
                     _t_gr0.time() - _t_pq, len(behaviors or []))
        _t_gr_overall = _t_gr0.time()
        k_fetch = ann_k if ann_k is not None else max(30, top_k + 15)
        k_fetch = max(k_fetch, top_k + 5)
        skip_seen = self._titles_already_seen(behaviors)
        if skip_seen:
            k_fetch = min(k_fetch + min(len(skip_seen) * 3, 120), 400)
        if recommend_fast_mode():
            try:
                fk = max(42, min(220, int(os.getenv("FAST_MAX_K_FETCH", "112") or 112)))
            except ValueError:
                fk = 112
            k_fetch = min(k_fetch, fk)

        ranked: List[Dict] = []

        user_mood = self._aggregate_user_mood_from_positives(movie_scores)
        user_mood = self._apply_session_mood_bias(user_mood, session_mood_bias)
        user_mains = self._user_positive_main_genres(movie_scores)
        n_pos_signal = sum(1 for _m, s in movie_scores.items() if float(s) > 0.08)
        pop_w = self._W_POP_LOG * (0.62 if n_pos_signal <= 1 else 1.0)
        intent_w_rank = self.heuristic_intent_weights(movie_scores)

        if self.embeddings is not None:
            cache: Dict[str, Optional[np.ndarray]] = {}
            import time as _t_pre
            _t0 = _t_pre.time()
            taste_tokens = self._positive_taste_tokens(movie_scores)
            pos_tones = self._positive_tone_union(movie_scores)
            user_tone_5d = self._user_tone_pref_vector_5d(movie_scores)
            neg_genres = self._negative_genre_tokens_from_scores(movie_scores)
            fb_text = self._build_weighted_query(movie_scores=movie_scores, title=title)
            specs, fb_mc = self._retrieval_query_specs(
                movie_scores, title, resolved_seed, cache
            )
            logging.info("GR_TIMING build_query+specs: %.2fs n_specs=%d n_movie_scores=%d",
                         _t_pre.time() - _t0, len(specs) if specs else 0, len(movie_scores or {}))
            if fb_mc:
                fb_text = fb_mc
            query_vec: Optional[np.ndarray] = None
            if not specs:
                query_vec, fb_text = self._build_weighted_query_vector(
                    movie_scores, title, resolved_seed, cache
                )
                if query_vec is not None:
                    specs = [(query_vec, 1.0)]

            seen_m: Set[str] = set()
            pairs: List[Tuple[Any, float]] = []
            import time as _t_gr
            _t_gr_ann = _t_gr.time()
            if specs:
                for qv, cw in sorted(specs, key=lambda x: -x[1]):
                    sub_k = max(26, min(int(k_fetch * (0.38 + 0.95 * cw)), k_fetch + 45))
                    for doc, sc in self._ann_search_documents(qv, sub_k, fb_text):
                        mn = doc.metadata.get("movie")
                        if mn and str(mn) not in seen_m:
                            seen_m.add(str(mn))
                            pairs.append((doc, float(sc)))
            else:
                pairs = self._ann_search_documents(query_vec, k_fetch, fb_text)
            logging.info("GR_TIMING ann_search: %.2fs n_specs=%d n_pairs=%d k_fetch=%d",
                         _t_gr.time() - _t_gr_ann, len(specs) if specs else 0, len(pairs), k_fetch)

            ann_hard_cap = recommend_ann_candidate_cap()
            if ann_hard_cap is not None and len(pairs) > ann_hard_cap:
                pairs = pairs[:ann_hard_cap]

            _t_gr_scoring = _t_gr.time()
            for doc, _ in pairs:
                movie_name = doc.metadata.get("movie")
                if movie_name and str(movie_name) in skip_seen:
                    continue
                if resolved_seed and movie_name and str(movie_name) == str(resolved_seed):
                    continue
                if (
                    title
                    and not resolved_seed
                    and movie_name
                    and self._norm(movie_name) == self._norm(title)
                ):
                    continue
                cand_e = self._embed_vec_for_title(str(movie_name), cache)
                if cand_e is None:
                    continue
                if (
                    self._max_cosine_to_negative_titles(cand_e, movie_scores, cache)
                    > self._NEG_DROP_SIM_THRESHOLD
                ):
                    continue
                row_c = (
                    self._movies_by_title.get(str(movie_name).strip())
                    if self._movies_by_title
                    else None
                )
                quality_score = float(doc.metadata.get("score", 0.0) or 0.0)
                popularity = float(doc.metadata.get("popularity", 0.0) or 0.0)
                qn = self._quality_norm(quality_score)
                pt = self._pop_log_term(popularity)
                raw_bb = self._compute_behavior_boost_embedding(cand_e, movie_scores, cache)
                if specs:
                    embedding_sim = self._blended_embedding_sim(cand_e, specs)
                elif query_vec is not None:
                    cos_q = self._cosine_vec(query_vec, cand_e)
                    embedding_sim = (cos_q + 1.0) / 2.0
                else:
                    embedding_sim = 0.5
                bb_c = self._effective_behavior_boost_tanh(raw_bb)
                kw_bonus = self._taste_overlap_bonus(movie_name, taste_tokens)
                persona = self._persona_boost(movie_name, movie_scores) * self._persona_confidence_factor(
                    movie_scores
                )
                tone_b = self._tone_match_linear_boost(row_c, pos_tones)
                tone_lab_adj = self._tone_label_match_adjust(row_c, movie_scores)
                kw_sem = self._keyword_semantic_linear_adjust(row_c)
                neg_gpen = self._negative_genre_overlap_penalty(row_c, neg_genres)
                mood_adj = self._mood_valence_linear_adjust(row_c, user_mood)
                main_pen = self._main_genre_mismatch_penalty(row_c, user_mains, user_mood)
                heist_pen = self._heist_grit_linear_penalty(row_c, user_mood)
                disturb_pen = self._disturbing_content_linear_penalty(row_c, user_mood)
                viol_pen = self._violent_assassin_mood_penalty(row_c, user_mood)
                ia_h = self.intent_alignment_score(row_c, intent_w_rank) if row_c else 0.45
                tone_vec_b = self._tone_vector_cosine_linear(row_c, user_tone_5d)
                slap_pen = self._slapstick_mismatch_penalty(row_c, movie_scores)
                kw_off = self._off_cluster_keyword_penalty(row_c, taste_tokens)
                med_pen = self._medieval_farce_mismatch_penalty(row_c, taste_tokens, user_mood)
                era_adj = self._era_linear_adjust(row_c, movie_scores)
                extras = (
                    kw_bonus
                    + persona
                    + tone_b
                    + tone_lab_adj
                    + tone_vec_b
                    + kw_sem
                    + neg_gpen
                    + mood_adj
                    + main_pen
                    + heist_pen
                    + disturb_pen
                    + viol_pen
                    + slap_pen
                    + kw_off
                    + med_pen
                    + era_adj
                )
                if self._use_intent_first_hybrid():
                    wi, ws, wb, wq, wp = self._hybrid_intent_first_weights()
                    bb_norm = (bb_c + 3.0) / 6.0
                    linear_rank = (
                        wi * ia_h
                        + ws * embedding_sim
                        + wb * bb_norm
                        + wq * qn
                        + wp * (pop_w / self._W_POP_LOG) * pt
                        + extras
                    )
                else:
                    linear_rank = (
                        self._w_behavior() * bb_c
                        + self._W_EMBEDDING_SIM * embedding_sim
                        + self._W_QUALITY * qn
                        + pop_w * pt
                        + extras
                    )
                if raw_bb < 0:
                    linear_rank *= 0.88
                if raw_bb < -0.1:
                    linear_rank -= 0.07
                final_rank_score = self._sigmoid_sharpen(linear_rank)
                _defer = recommend_defer_ranking_reasons()
                _row_emb = {
                    "movie": movie_name,
                    "language": doc.metadata.get("language"),
                    "popularity": popularity,
                    "score": round(quality_score, 1),
                    "synopsis": doc.metadata.get("synopsis"),
                    "year": doc.metadata.get("year"),
                    "poster_path": doc.metadata.get("poster_path"),
                    "ranking_score_vector": round(final_rank_score, 4),
                    "ranking_score": round(final_rank_score, 4),
                    "embedding_sim": round(float(embedding_sim), 4),
                    "intent_alignment_heuristic": round(float(ia_h), 4),
                    "behavior_boost": round(raw_bb, 4),
                    "reason": "",
                    "related_to": list(global_related),
                }
                if _defer:
                    _row_emb["_defer_linear_rank"] = linear_rank
                    _row_emb["_defer_used_emb"] = True
                    _row_emb["_defer_persona"] = persona
                    _row_emb["_defer_kw"] = kw_bonus
                else:
                    _row_emb["reason"] = self._reason_for_item(
                        movie_name,
                        raw_bb,
                        quality_score,
                        final_rank_score,
                        resolved_seed,
                        title,
                        movie_scores,
                        popularity=popularity,
                        embedding_sim=embedding_sim,
                        quality_norm=qn,
                        pop_term=pt,
                        used_embedding_path=True,
                        linear_rank_score=linear_rank,
                        persona_boost=persona,
                        kw_bonus=kw_bonus,
                    )
                ranked.append(_row_emb)
            logging.info("GR_TIMING per_cand_scoring: %.2fs n_pairs=%d n_movie_scores=%d cache_size=%d",
                         _t_gr.time() - _t_gr_scoring, len(pairs), len(movie_scores or {}), len(cache))
        else:
            taste_tokens_fb = self._positive_taste_tokens(movie_scores)
            pos_tones_fb = self._positive_tone_union(movie_scores)
            user_tone_5d_fb = self._user_tone_pref_vector_5d(movie_scores)
            neg_genres_fb = self._negative_genre_tokens_from_scores(movie_scores)
            results = self.vector_db.similarity_search(query, k=k_fetch)
            _fb_ann_cap = recommend_ann_candidate_cap()
            if _fb_ann_cap is not None and len(results) > _fb_ann_cap:
                results = results[:_fb_ann_cap]
            for x in results:
                movie_name = x.metadata.get("movie")
                if movie_name and str(movie_name) in skip_seen:
                    continue
                if resolved_seed and movie_name and str(movie_name) == str(resolved_seed):
                    continue
                if (
                    title
                    and not resolved_seed
                    and movie_name
                    and self._norm(movie_name) == self._norm(title)
                ):
                    continue
                row_c = (
                    self._movies_by_title.get(str(movie_name).strip())
                    if self._movies_by_title
                    else None
                )
                behavior_boost = movie_scores.get(movie_name, 0.0)
                quality_score = float(x.metadata.get("score", 0.0) or 0.0)
                popularity = float(x.metadata.get("popularity", 0.0) or 0.0)
                qn = self._quality_norm(quality_score)
                pt = self._pop_log_term(popularity)
                kw_b = self._taste_overlap_bonus(movie_name, taste_tokens_fb)
                persona = self._persona_boost(movie_name, movie_scores) * self._persona_confidence_factor(
                    movie_scores
                )
                tone_b = self._tone_match_linear_boost(row_c, pos_tones_fb)
                tone_lab_adj = self._tone_label_match_adjust(row_c, movie_scores)
                kw_sem = self._keyword_semantic_linear_adjust(row_c)
                neg_gpen = self._negative_genre_overlap_penalty(row_c, neg_genres_fb)
                mood_adj = self._mood_valence_linear_adjust(row_c, user_mood)
                main_pen = self._main_genre_mismatch_penalty(row_c, user_mains, user_mood)
                heist_pen = self._heist_grit_linear_penalty(row_c, user_mood)
                disturb_pen = self._disturbing_content_linear_penalty(row_c, user_mood)
                viol_pen = self._violent_assassin_mood_penalty(row_c, user_mood)
                bb_fb = self._effective_behavior_boost_tanh(behavior_boost)
                emb_fb = 0.5
                ia_h = self.intent_alignment_score(row_c, intent_w_rank) if row_c else 0.45
                tone_vec_b = self._tone_vector_cosine_linear(row_c, user_tone_5d_fb)
                slap_pen = self._slapstick_mismatch_penalty(row_c, movie_scores)
                kw_off = self._off_cluster_keyword_penalty(row_c, taste_tokens_fb)
                med_pen = self._medieval_farce_mismatch_penalty(row_c, taste_tokens_fb, user_mood)
                era_adj = self._era_linear_adjust(row_c, movie_scores)
                extras_fb = (
                    kw_b
                    + persona
                    + tone_b
                    + tone_lab_adj
                    + tone_vec_b
                    + kw_sem
                    + neg_gpen
                    + mood_adj
                    + main_pen
                    + heist_pen
                    + disturb_pen
                    + viol_pen
                    + slap_pen
                    + kw_off
                    + med_pen
                    + era_adj
                )
                if self._use_intent_first_hybrid():
                    wi, ws, wb, wq, wp = self._hybrid_intent_first_weights()
                    bb_norm = (bb_fb + 3.0) / 6.0
                    linear_rank = (
                        wi * ia_h
                        + ws * emb_fb
                        + wb * bb_norm
                        + wq * qn
                        + wp * (pop_w / self._W_POP_LOG) * pt
                        + extras_fb
                    )
                else:
                    linear_rank = (
                        self._w_behavior() * bb_fb
                        + self._W_EMBEDDING_SIM * emb_fb
                        + self._W_QUALITY * qn
                        + pop_w * pt
                        + extras_fb
                    )
                final_rank_score = self._sigmoid_sharpen(linear_rank)

                _defer_fb = recommend_defer_ranking_reasons()
                _row_fb = {
                    "movie": movie_name,
                    "language": x.metadata.get("language"),
                    "popularity": popularity,
                    "score": round(quality_score, 1),
                    "synopsis": x.metadata.get("synopsis"),
                    "year": x.metadata.get("year"),
                    "poster_path": x.metadata.get("poster_path"),
                    "ranking_score_vector": round(final_rank_score, 4),
                    "ranking_score": round(final_rank_score, 4),
                    "embedding_sim": round(emb_fb, 4),
                    "intent_alignment_heuristic": round(float(ia_h), 4),
                    "behavior_boost": round(behavior_boost, 4),
                    "reason": "",
                    "related_to": list(global_related),
                }
                if _defer_fb:
                    _row_fb["_defer_linear_rank"] = linear_rank
                    _row_fb["_defer_used_emb"] = False
                    _row_fb["_defer_persona"] = persona
                    _row_fb["_defer_kw"] = kw_b
                else:
                    _row_fb["reason"] = self._reason_for_item(
                        movie_name,
                        behavior_boost,
                        quality_score,
                        final_rank_score,
                        resolved_seed,
                        title,
                        movie_scores,
                        popularity=popularity,
                        quality_norm=qn,
                        pop_term=pt,
                        used_embedding_path=False,
                        linear_rank_score=linear_rank,
                        persona_boost=persona,
                        kw_bonus=kw_b,
                    )
                ranked.append(_row_fb)

        _t_finalize = _t_gr0.time()
        unique: Dict[Any, Dict] = {}
        for item in ranked:
            key = item["movie"]
            if key and key not in unique:
                unique[key] = item

        pool = list(unique.values())
        picked = self._diversity_pick_topk(pool, top_k)
        out = self._finalize_deferred_ranking_reasons(picked, resolved_seed, title, movie_scores)
        logging.info("GR_TIMING finalize+diversity: %.2fs pool=%d picked=%d",
                     _t_gr0.time() - _t_finalize, len(pool), len(picked))
        logging.info("GR_TIMING overall_inside_get_recs: %.2fs",
                     _t_gr0.time() - _t_gr_overall)
        return out