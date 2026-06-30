"""Unit test cho backend/conversation_controls.py — parse text tinh chỉnh (refinement)
của người dùng thành dict điều khiển. Hàm thuần regex, không model.
"""
import conversation_controls as cc


# ─────────────────────────── _uniq_strs ────────────────────────────
class TestUniqStrs:
    def test_dedup_case_insensitive(self):
        assert cc._uniq_strs(["Action", "action", "ACTION"]) == ["Action"]

    def test_drops_empty_and_none(self):
        assert cc._uniq_strs(["a", "", None, "  ", "b"]) == ["a", "b"]

    def test_respects_limit(self):
        out = cc._uniq_strs([str(i) for i in range(50)], limit=5)
        assert len(out) == 5

    def test_preserves_first_seen_order(self):
        assert cc._uniq_strs(["b", "a", "b", "c"]) == ["b", "a", "c"]


# ─────────────────────── parse_refinement_text ─────────────────────
class TestParseRefinementText:
    def test_empty_returns_empty_dict(self):
        assert cc.parse_refinement_text("") == {}
        assert cc.parse_refinement_text(None) == {}

    def test_avoid_violence_vietnamese(self):
        out = cc.parse_refinement_text("cho tôi phim ít bạo lực")
        assert out.get("avoid_violence") is True
        assert "dark" in out.get("avoid_tones", [])

    def test_no_horror_excludes_genre(self):
        out = cc.parse_refinement_text("không kinh dị nhé")
        assert out.get("avoid_horror") is True
        assert "Horror" in out.get("exclude_genres", [])

    def test_romantic_prefers_tone(self):
        out = cc.parse_refinement_text("phim lãng mạn")
        assert "romantic" in out.get("prefer_tones", [])

    def test_genre_preference_extracted(self):
        out = cc.parse_refinement_text("thích phim action")
        assert "Action" in out.get("prefer_genres", [])

    def test_exclude_genre_via_khong(self):
        out = cc.parse_refinement_text("không comedy")
        assert "Comedy" in out.get("exclude_genres", [])

    def test_min_year_after_pattern(self):
        out = cc.parse_refinement_text("phim sau 2015")
        assert out.get("min_year") == 2015

    def test_max_year_before_pattern(self):
        out = cc.parse_refinement_text("phim trước 2000")
        assert out.get("max_year") == 2000

    def test_prefer_newer_sets_min_year(self):
        out = cc.parse_refinement_text("muốn phim mới hơn")
        assert out.get("prefer_newer") is True
        assert out.get("min_year") == 1990


# ───────────────────────── merge_controls ──────────────────────────
class TestMergeControls:
    def test_merge_unions_list_keys(self):
        a = {"prefer_genres": ["Action"]}
        b = {"prefer_genres": ["Comedy"]}
        out = cc.merge_controls(a, b)
        assert set(out["prefer_genres"]) == {"Action", "Comedy"}

    def test_merge_dedups_list_keys(self):
        out = cc.merge_controls(
            {"prefer_genres": ["Action"]},
            {"prefer_genres": ["action", "Drama"]},
        )
        assert sorted(out["prefer_genres"], key=str.lower) == ["Action", "Drama"]

    def test_later_scalar_overrides_earlier(self):
        out = cc.merge_controls({"min_year": 1990}, {"min_year": 2010})
        assert out["min_year"] == 2010

    def test_none_parts_ignored(self):
        out = cc.merge_controls(None, {"min_year": 2000}, None)
        assert out["min_year"] == 2000

    def test_none_values_skipped(self):
        out = cc.merge_controls({"min_year": 2000}, {"min_year": None})
        assert out["min_year"] == 2000

    def test_empty_returns_empty(self):
        assert cc.merge_controls() == {}
