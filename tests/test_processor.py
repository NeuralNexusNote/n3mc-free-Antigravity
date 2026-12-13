"""Layer 2: プロセッサ・ランキング・浄化・埋め込みテスト（§7 test_processor.py, 26 テスト）."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from n3memorycore_free_antigravity.core.database import (
    EMBED_DIM,
    check_exact_duplicate,
    insert_memory,
)
from n3memorycore_free_antigravity.core.processor import (
    b_session,
    combined_score,
    compute_time_decay,
    cosine_sim_from_l2,
    embed_passage,
    embed_query,
    keyword_relevance,
    purify_text,
)


class TestCosineSim:
    def test_identical_vectors(self):
        assert abs(cosine_sim_from_l2(0.0) - 1.0) < 1e-9

    def test_orthogonal_vectors(self):
        assert abs(cosine_sim_from_l2(math.sqrt(2.0)) - 0.0) < 1e-9

    def test_negative_clamped(self):
        assert cosine_sim_from_l2(2.0) == 0.0

    def test_midpoint(self):
        assert abs(cosine_sim_from_l2(1.0) - 0.5) < 1e-9


class TestTimeDecay:
    def test_current_time_is_one(self):
        now = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        assert abs(compute_time_decay(now.isoformat(), 90, now=now) - 1.0) < 1e-9

    def test_half_life(self):
        now = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        past = now - timedelta(days=90)
        assert abs(compute_time_decay(past.isoformat(), 90, now=now) - 0.5) < 1e-6

    def test_floor_value(self):
        now = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        old = now - timedelta(days=3650)
        val = compute_time_decay(old.isoformat(), 90, now=now)
        assert 0.0 < val < 1e-10

    def test_bad_timestamp_returns_one(self):
        assert compute_time_decay("not-a-date", 90) == 1.0


class TestKeywordRelevance:
    def test_below_threshold_is_zero(self):
        assert keyword_relevance(-0.05, 2.0, 0.1) == 0.0

    def test_full_relevance(self):
        assert abs(keyword_relevance(-2.0, 2.0, 0.1) - 1.0) < 1e-9

    def test_partial_relevance(self):
        assert abs(keyword_relevance(-1.0, 2.0, 0.1) - 0.5) < 1e-9

    def test_zero_max(self):
        assert abs(keyword_relevance(-0.5, 0.5, 0.1) - 0.5) < 1e-9
        assert keyword_relevance(-0.5, 0.0, 0.1, small_db=True) == 0.0


class TestPurification:
    def test_code_block_replaced(self):
        src = "Before\n```python\nprint(1)\n```\nAfter"
        assert purify_text(src) == "Before\n[code omitted]\nAfter"

    def test_inline_code_preserved(self):
        src = "Use `pip install` here."
        assert purify_text(src) == src

    def test_multiple_blocks_replaced(self):
        src = "A\n```\nx=1\n```\nMid\n```\ny=2\n```\nB"
        assert purify_text(src) == "A\n[code omitted]\nMid\n[code omitted]\nB"

    def test_no_code_block_unchanged(self):
        src = "Plain text without fences."
        assert purify_text(src) == src

    def test_backticks_in_prose_are_not_a_fence(self):
        src = "To start a block type ``` then the language\nSome explanation that matters.\n```python\nprint(1)\n```\nAfter."
        expected = "To start a block type ``` then the language\nSome explanation that matters.\n[code omitted]\nAfter."
        assert purify_text(src) == expected

    def test_backticks_inside_code_do_not_close(self):
        src = 'First:\n```python\nprint("```")\n```\nText between the blocks.\n```python\ny = 2\n```\nEnd.'
        expected = "First:\n[code omitted]\nText between the blocks.\n[code omitted]\nEnd."
        assert purify_text(src) == expected

        four_ticks = "````markdown\n```\ninner\n```\n````\nDone."
        assert purify_text(four_ticks) == "[code omitted]\nDone."


class TestEmbedding:
    def test_passage_embedding_shape(self, loaded_model):
        vec = embed_passage("hello")
        assert len(vec) == EMBED_DIM

    def test_query_embedding_shape(self, loaded_model):
        vec = embed_query("hello")
        assert len(vec) == EMBED_DIM

    def test_same_text_similar(self, loaded_model):
        p = embed_passage("PostgreSQL database decision")
        q = embed_query("PostgreSQL database decision")
        cos = sum(a * b for a, b in zip(p, q))
        assert cos > 0.85


class TestRefresh:
    def test_exact_duplicate_not_inserted(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "exact", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert check_exact_duplicate(db_conn, "exact") is True

    def test_near_identical_not_duplicate(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "exact v1", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert check_exact_duplicate(db_conn, "exact v2") is False


class TestBiasScoring:
    def test_session_match(self):
        assert b_session("s1", "s1") == 1.0

    def test_session_mismatch_lower(self):
        assert b_session("s1", "s2") == 0.6
        assert b_session(None, "s1") == 0.6

    def test_full_score_formula(self):
        sc, fsc = combined_score(0.9, 0.5, 0.5, 0.6)
        assert abs(fsc - (0.9 * 0.7 + 0.5 * 0.3)) < 1e-9
        assert abs(sc - fsc * 0.5 * 0.6) < 1e-9
