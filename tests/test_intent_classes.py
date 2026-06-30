"""Unit test cho backend/intent_classes.py — tầng phân loại intent thuần (rule-based,
không LLM, không embedding). Đây là não bộ định tuyến của pipeline gợi ý:
sai ở đây → query bị áp sai policy → top-5 lệch hẳn (bug ml_23 từng gặp).
"""
import intent_classes as ic


# ──────────────────────── derive_intent_axis ───────────────────────
class TestDeriveIntentAxis:
    def test_similar_to_forces_fetch(self):
        axis = ic.derive_intent_axis({"similar_to": "Inception"}, 0.3)
        assert axis == ic.INTENT_AXIS_FETCH

    def test_director_forces_fetch(self):
        axis = ic.derive_intent_axis({"directors": ["Nolan"]}, 0.1)
        assert axis == ic.INTENT_AXIS_FETCH

    def test_explicit_light_mood_forces_fetch(self):
        # R42-A: "Phim hài hước vui nhộn" — mood rõ nhưng spec thấp vẫn phải fetch
        # để query thắng profile (chống bug profile-bleed cerebral).
        axis = ic.derive_intent_axis({"_query_mood_explicit": "light"}, 0.2)
        assert axis == ic.INTENT_AXIS_FETCH

    def test_high_spec_with_two_genres_is_fetch(self):
        axis = ic.derive_intent_axis({"include_genres": ["Action", "Sci-Fi"]}, 0.9)
        assert axis == ic.INTENT_AXIS_FETCH

    def test_very_broad_query_is_explore(self):
        axis = ic.derive_intent_axis({}, 0.2)
        assert axis == ic.INTENT_AXIS_EXPLORE

    def test_medium_spec_default_hybrid(self):
        axis = ic.derive_intent_axis({"themes": ["t1", "t2"]}, 0.6)
        assert axis == ic.INTENT_AXIS_HYBRID

    def test_none_intent_does_not_crash(self):
        assert ic.derive_intent_axis(None, None) in (
            ic.INTENT_AXIS_FETCH, ic.INTENT_AXIS_HYBRID, ic.INTENT_AXIS_EXPLORE,
        )


# ────────────────────── derive_query_archetype ─────────────────────
class TestDeriveQueryArchetype:
    def test_similar_to_is_lookup(self):
        assert ic.derive_query_archetype({"similar_to": "Tenet"}) == ic.ARCHETYPE_LOOKUP

    def test_director_is_lookup(self):
        assert ic.derive_query_archetype({"directors": ["Bong Joon-ho"]}) == ic.ARCHETYPE_LOOKUP

    def test_explicit_mood_one_genre_is_mood_browse(self):
        out = ic.derive_query_archetype(
            {"_query_mood_explicit": "light", "include_genres": ["Comedy"]},
            "phim hài nhẹ nhàng",
        )
        assert out == ic.ARCHETYPE_MOOD_BROWSE

    def test_two_genres_high_clarity_is_theme_deep(self):
        out = ic.derive_query_archetype(
            {"include_genres": ["Action", "Drama"]},
            "phim hành động chính kịch",
            {"clarity": 0.7},
        )
        assert out == ic.ARCHETYPE_THEME_DEEP

    def test_low_clarity_is_discovery(self):
        out = ic.derive_query_archetype({}, "gì đó hay hay", {"clarity": 0.2})
        assert out == ic.ARCHETYPE_DISCOVERY

    def test_fallback_is_mood_browse(self):
        out = ic.derive_query_archetype({}, "phim", {"clarity": 0.5})
        assert out == ic.ARCHETYPE_MOOD_BROWSE


# ───────────────────── derive_archetype_subtype ────────────────────
class TestDeriveArchetypeSubtype:
    def test_relax_token_triggers_subtype(self):
        out = ic.derive_archetype_subtype(
            ic.ARCHETYPE_MOOD_BROWSE, {}, "phim giải trí cuối tuần",
        )
        assert out == "MOOD_BROWSE_RELAX"

    def test_non_mood_browse_returns_none(self):
        assert ic.derive_archetype_subtype(ic.ARCHETYPE_THEME_DEEP, {}, "phim giải trí") is None

    def test_mood_browse_without_relax_token_is_none(self):
        out = ic.derive_archetype_subtype(ic.ARCHETYPE_MOOD_BROWSE, {}, "phim kinh dị")
        assert out is None

    def test_no_intent_no_query_returns_none(self):
        assert ic.derive_archetype_subtype(ic.ARCHETYPE_MOOD_BROWSE, None, None) is None


# ─────────────────────── compute_query_clarity ─────────────────────
class TestComputeQueryClarity:
    def test_returns_expected_keys(self):
        out = ic.compute_query_clarity("phim hành động", {})
        for k in ("clarity", "alpha", "tier", "breakdown"):
            assert k in out, f"thiếu key {k}"

    def test_clarity_in_unit_range(self):
        out = ic.compute_query_clarity("phim hành động Mỹ", {"include_genres": ["Action"]})
        assert 0.0 <= out["clarity"] <= 1.0

    def test_specific_query_clearer_than_vague(self):
        clear = ic.compute_query_clarity(
            "phim của Nolan giống Inception",
            {"similar_to": "Inception", "directors": ["Nolan"], "include_genres": ["Sci-Fi"]},
        )
        vague = ic.compute_query_clarity("phim", {})
        assert clear["clarity"] > vague["clarity"]

    def test_alpha_is_numeric(self):
        out = ic.compute_query_clarity("phim tâm lý", {})
        assert isinstance(out["alpha"], (int, float))

    def test_none_query_does_not_crash(self):
        out = ic.compute_query_clarity(None, None)
        assert 0.0 <= out["clarity"] <= 1.0


# ─────────────────── compute_query_semantic_profile ────────────────
class TestComputeQuerySemanticProfile:
    def test_returns_dict_of_floats(self):
        out = ic.compute_query_semantic_profile("phim lãng mạn ấm áp", {})
        assert isinstance(out, dict)
        assert all(isinstance(v, (int, float)) for v in out.values())

    def test_values_within_bounds(self):
        out = ic.compute_query_semantic_profile("phim hành động cháy nổ kungfu", {})
        assert all(0.0 <= v <= 1.0 for v in out.values())

    def test_empty_query_does_not_crash(self):
        assert isinstance(ic.compute_query_semantic_profile("", {}), dict)
        assert isinstance(ic.compute_query_semantic_profile(None, None), dict)


# ───────────────────────── classify_intent ─────────────────────────
class TestClassifyIntent:
    def test_returns_nonempty_string(self):
        out = ic.classify_intent({}, "phim hài hước vui nhộn")
        assert isinstance(out, str) and out

    def test_none_input_does_not_crash(self):
        out = ic.classify_intent(None, "")
        assert isinstance(out, str) and out
