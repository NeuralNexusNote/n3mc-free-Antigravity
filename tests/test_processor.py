"""Layer 2: ランキング数学・purify・埋め込み・重複・バイアスのテスト。"""

from __future__ import annotations

import datetime
import math

from uuid_extensions import uuid7

from n3memorycore_free_antigravity.core.database import (
    check_exact_duplicate,
    count_memories,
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
        assert cosine_sim_from_l2(0.0) == 1.0

    def test_orthogonal_vectors(self):
        assert abs(cosine_sim_from_l2(math.sqrt(2.0)) - 0.0) < 1e-9

    def test_negative_clamped(self):
        assert cosine_sim_from_l2(2.0) == 0.0

    def test_midpoint(self):
        assert abs(cosine_sim_from_l2(1.0) - 0.5) < 1e-9


class TestTimeDecay:
    def test_current_time_is_one(self):
        now = datetime.datetime(2026, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
        assert abs(compute_time_decay(now.isoformat(), 90, now=now) - 1.0) < 1e-9

    def test_half_life(self):
        now = datetime.datetime(2026, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
        past = now - datetime.timedelta(days=90)
        assert abs(compute_time_decay(past.isoformat(), 90, now=now) - 0.5) < 1e-6

    def test_floor_value(self):
        now = datetime.datetime(2026, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
        ancient = now - datetime.timedelta(days=3650)
        val = compute_time_decay(ancient.isoformat(), 90, now=now)
        assert 0.0 < val < 1e-10

    def test_bad_timestamp_returns_one(self):
        assert compute_time_decay("not-a-timestamp", 90) == 1.0


class TestKeywordRelevance:
    def test_below_threshold_is_zero(self):
        assert keyword_relevance(-0.05, 5.0, 0.1) == 0.0

    def test_full_relevance(self):
        assert abs(keyword_relevance(-5.0, 5.0, 0.1) - 1.0) < 1e-9

    def test_partial_relevance(self):
        assert abs(keyword_relevance(-2.5, 5.0, 0.1) - 0.5) < 1e-9

    def test_zero_max(self):
        assert abs(keyword_relevance(-0.5, 0.5, 0.1) - 0.5) < 1e-9
        assert keyword_relevance(-0.5, 0.0, 0.1, small_db=True) == 0.0


class TestPurification:
    def test_code_block_replaced(self):
        src = "Before\n```python\nprint('hi')\n```\nAfter"
        assert purify_text(src) == "Before\n[code omitted]\nAfter"

    def test_inline_code_preserved(self):
        src = "Use `pip install -e .` to install."
        assert purify_text(src) == src

    def test_multiple_blocks_replaced(self):
        src = "A\n```js\nlet a = 1;\n```\nB\n```sh\necho hi\n```\nC"
        assert purify_text(src) == "A\n[code omitted]\nB\n[code omitted]\nC"

    def test_no_code_block_unchanged(self):
        src = "普通のテキストです。\n改行もあります。"
        assert purify_text(src) == src

    def test_backticks_in_prose_are_not_a_fence(self):
        src = (
            "To start a block type ``` then the language\n"
            "Some explanation that matters.\n"
            "```python\n"
            "print(1)\n"
            "```\n"
            "After."
        )
        expected = (
            "To start a block type ``` then the language\n"
            "Some explanation that matters.\n"
            "[code omitted]\n"
            "After."
        )
        assert purify_text(src) == expected

    def test_backticks_inside_code_do_not_close(self):
        src = (
            "First:\n"
            "```python\n"
            'print("```")\n'
            "```\n"
            "Text between the blocks.\n"
            "```python\n"
            "y = 2\n"
            "```\n"
            "End."
        )
        expected = "First:\n[code omitted]\nText between the blocks.\n[code omitted]\nEnd."
        assert purify_text(src) == expected

        four_tick = "Start\n````md\n```\ninner\n```\n````\nDone"
        assert purify_text(four_tick) == "Start\n[code omitted]\nDone"

        # U+2028 (Line Separator) 等で行末文字が消失・誤結合しないこと
        assert purify_text("Intro\n```py\nx = 1\n```\nMid\u2028Tail") == "Intro\n[code omitted]\nMid\u2028Tail"
        assert purify_text("Intro\n```py\nx = 1\n```\u2028Tail") == "Intro\n```py\nx = 1\n```\u2028Tail"


class TestEmbedding:
    def test_passage_embedding_shape(self, loaded_model):
        v = embed_passage("テスト文書")
        assert len(v) == 768
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-4

    def test_query_embedding_shape(self, loaded_model):
        v = embed_query("テストクエリ")
        assert len(v) == 768
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-4

    def test_same_text_similar(self, loaded_model):
        vp = embed_passage("東京タワーの高さは333メートルです")
        vq = embed_query("東京タワーの高さ")
        sim = sum(a * b for a, b in zip(vp, vq))
        assert sim > 0.8


class TestRefresh:
    def test_exact_duplicate_not_inserted(self, db_conn, dummy_vec):
        insert_memory(db_conn, str(uuid7()), "same content", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("a"), turn_id="t1")
        assert check_exact_duplicate(db_conn, "same content", turn_id="t1") is True
        assert count_memories(db_conn) == 1

    def test_near_identical_not_duplicate(self, db_conn, dummy_vec):
        v = dummy_vec("same")
        insert_memory(db_conn, str(uuid7()), "version 1 text", "2026-01-01T00:00:00+00:00", "o1", v, turn_id="t1")
        assert check_exact_duplicate(db_conn, "version 2 text", turn_id="t1") is False
        insert_memory(db_conn, str(uuid7()), "version 2 text", "2026-01-01T00:00:01+00:00", "o1", v, turn_id="t1")
        assert count_memories(db_conn) == 2


class TestBiasScoring:
    def test_session_match(self):
        assert b_session("s1", "s1") == 1.0

    def test_session_mismatch_lower(self):
        assert b_session("s1", "s2") == 0.6
        assert b_session(None, "s2") == 0.6
        assert b_session("s1", None) == 0.6

    def test_full_score_formula(self):
        sc, fsc = combined_score(0.9, 0.5, 0.5, 0.6)
        expected_fsc = 0.9 * 0.7 + 0.5 * 0.3
        expected_sc = expected_fsc * 0.5 * 0.6
        assert abs(fsc - expected_fsc) < 1e-9
        assert abs(sc - expected_sc) < 1e-9
