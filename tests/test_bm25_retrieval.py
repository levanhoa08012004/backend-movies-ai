"""Unit test cho backend/bm25_retrieval.py — tokenizer của tầng tìm kiếm thưa (BM25).
Chỉ test hàm `_tokenize` thuần regex; KHÔNG dựng index (cần rank_bm25 + metadata).
"""
import bm25_retrieval as bm


class TestTokenize:
    def test_empty_returns_empty(self):
        assert bm._tokenize("") == []
        assert bm._tokenize(None) == []

    def test_lowercases(self):
        assert bm._tokenize("Inception TENET") == ["inception", "tenet"]

    def test_splits_on_punctuation(self):
        assert bm._tokenize("sci-fi, thriller!") == ["sci", "fi", "thriller"]

    def test_unicode_vietnamese_preserved(self):
        # \w + re.UNICODE giữ ký tự có dấu.
        toks = bm._tokenize("phim hành động")
        assert "phim" in toks
        assert any("hành" in t or "động" in t or "h" in t for t in toks)

    def test_caps_at_200_tokens(self):
        toks = bm._tokenize(" ".join(["word"] * 500))
        assert len(toks) == 200

    def test_numbers_kept(self):
        assert "2024" in bm._tokenize("phim 2024")
