"""Unit test cho backend/online_metrics.py — các hàm metrics/logging thuần.

Tập trung vào 3 hàm không cần model:
  - make_rec_id   : khoá join impression × behavior (R56) — phải ỔN ĐỊNH
  - assign_bucket : chia A/B treatment/control — phải XÁC ĐỊNH (deterministic)
  - compute_topk_subgenre_entropy : đo độ đa dạng top-K (bits)
"""
import math

import pytest

import online_metrics as om


# ─────────────────────────── make_rec_id ───────────────────────────
class TestMakeRecId:
    def test_stable_for_same_input(self):
        a = om.make_rec_id("phim hài", "Inception")
        b = om.make_rec_id("phim hài", "Inception")
        assert a == b, "Cùng (query,title) phải ra cùng rec_id để join được log"

    def test_length_is_12_hex(self):
        rid = om.make_rec_id("q", "Tenet")
        assert len(rid) == 12
        assert all(c in "0123456789abcdef" for c in rid)

    def test_different_query_differs(self):
        assert om.make_rec_id("q1", "Tenet") != om.make_rec_id("q2", "Tenet")

    def test_different_title_differs(self):
        assert om.make_rec_id("q", "Tenet") != om.make_rec_id("q", "Memento")

    def test_handles_none_safely(self):
        # Không được crash khi query/title None.
        assert len(om.make_rec_id(None, None)) == 12


# ─────────────────────────── assign_bucket ─────────────────────────
class TestAssignBucket:
    def test_empty_user_is_control(self):
        assert om.assign_bucket("") == "control"
        assert om.assign_bucket(None) == "control"

    def test_deterministic_for_same_user(self):
        first = om.assign_bucket("u_42")
        for _ in range(20):
            assert om.assign_bucket("u_42") == first, "Bucket không được đổi giữa các lần gọi"

    def test_returns_valid_bucket_name(self):
        assert om.assign_bucket("u_7") in ("treatment", "control")

    def test_full_treatment_when_pct_100(self, monkeypatch):
        monkeypatch.setenv("V2_AB_TREATMENT_PCT", "100")
        assert om.assign_bucket("u_999") == "treatment"

    def test_zero_treatment_when_pct_0(self, monkeypatch):
        monkeypatch.setenv("V2_AB_TREATMENT_PCT", "0")
        assert om.assign_bucket("u_999") == "control"

    def test_invalid_pct_falls_back_to_50(self, monkeypatch):
        monkeypatch.setenv("V2_AB_TREATMENT_PCT", "abc")
        # Không crash, vẫn trả bucket hợp lệ.
        assert om.assign_bucket("u_5") in ("treatment", "control")


# ───────────────── compute_topk_subgenre_entropy ───────────────────
class TestSubgenreEntropy:
    def test_empty_is_zero(self):
        assert om.compute_topk_subgenre_entropy([]) == 0.0

    def test_all_same_bucket_is_zero(self):
        # 5 phim cùng 1 subgenre → entropy 0 (kém đa dạng).
        assert om.compute_topk_subgenre_entropy(["action"] * 5) == 0.0

    def test_uniform_two_buckets_is_one_bit(self):
        # 2 nhóm đều nhau → entropy = 1 bit.
        h = om.compute_topk_subgenre_entropy(["action", "romance"])
        assert h == pytest.approx(1.0, abs=1e-9)

    def test_uniform_four_buckets_is_two_bits(self):
        h = om.compute_topk_subgenre_entropy(["a", "b", "c", "d"])
        assert h == pytest.approx(2.0, abs=1e-9)

    def test_diverse_higher_than_concentrated(self):
        diverse = om.compute_topk_subgenre_entropy(["a", "b", "c", "d"])
        skewed = om.compute_topk_subgenre_entropy(["a", "a", "a", "b"])
        assert diverse > skewed

    def test_empty_strings_ignored(self):
        # Chuỗi rỗng không tính vào phân phối.
        assert om.compute_topk_subgenre_entropy(["", "", "a", "a"]) == 0.0
