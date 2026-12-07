"""Layer 1: 同時保存の重複排除テスト（モデル不要）。"""

from __future__ import annotations

import threading

from uuid_extensions import uuid7

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import (
    count_memories,
    get_connection,
    init_db,
    insert_memory_once,
)


class TestDedupConcurrent:
    def test_concurrent_same_turn_saved_once(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda text: dummy_vec(text))
        barrier = threading.Barrier(2)
        results = []

        def _worker():
            barrier.wait()
            res = n3memory.api_buffer(
                n3memory.BufferRequest(content="same turn text", turn_id="turn-race-1")
            )
            results.append(res)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        statuses = sorted(r["status"] for r in results)
        assert statuses == ["ok", "skipped"]
        skipped = [r for r in results if r["status"] == "skipped"][0]
        assert skipped["reason"] == "exact_duplicate"

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert count_memories(c2) == 1
        finally:
            c2.close()

    def test_same_text_other_turn_still_saved(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda text: dummy_vec(text))
        r1 = n3memory.api_buffer(n3memory.BufferRequest(content="shared text", turn_id="turn-a"))
        r2 = n3memory.api_buffer(n3memory.BufferRequest(content="shared text", turn_id="turn-b"))
        assert r1["status"] == "ok"
        assert r2["status"] == "ok"

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert count_memories(c2) == 2
        finally:
            c2.close()

    def test_insert_memory_once_returns_none_for_a_duplicate(self, db_conn, dummy_vec):
        v = dummy_vec("dup")
        r1 = insert_memory_once(
            db_conn, str(uuid7()), "hello once", "2026-01-01T00:00:00+00:00", "o1", v, turn_id="t1"
        )
        r2 = insert_memory_once(
            db_conn, str(uuid7()), "hello once", "2026-01-01T00:00:01+00:00", "o1", v, turn_id="t1"
        )
        assert r1 is not None
        assert r2 is None
        assert db_conn.in_transaction is False
        assert count_memories(db_conn) == 1
