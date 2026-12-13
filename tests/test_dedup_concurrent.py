"""Layer 1: 同時保存の重複排除テスト（§7 test_dedup_concurrent.py, 3 テスト）."""

from __future__ import annotations

import threading

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import (
    count_memories,
    get_connection,
    init_db,
    insert_memory_once,
)
from tests.conftest import fake_embed


class TestDedupConcurrent:
    def test_concurrent_same_turn_saved_once(self, monkeypatch):
        monkeypatch.setattr(n3memory, "embed_passage", fake_embed)
        cfg = n3memory._load_config()
        monkeypatch.setattr(n3memory, "_SERVER_CONFIG", cfg)
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()

        barrier = threading.Barrier(2)
        results: list[dict] = []

        def worker():
            barrier.wait()
            res = n3memory.api_buffer(
                n3memory.BufferRequest(content="concurrent text", turn_id="turn-1", agent_name="antigravity")
            )
            results.append(res)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        statuses = sorted(r["status"] for r in results)
        assert statuses == ["ok", "skipped"]
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()

    def test_same_text_other_turn_still_saved(self, db_conn, dummy_vec):
        r1 = insert_memory_once(db_conn, "id1", "same text", "2026-01-01T00:00:00+00:00", "own1", dummy_vec, turn_id="t1")
        r2 = insert_memory_once(db_conn, "id2", "same text", "2026-01-01T00:00:01+00:00", "own1", dummy_vec, turn_id="t2")
        assert r1 is not None and r2 is not None
        assert count_memories(db_conn) == 2

    def test_insert_memory_once_returns_none_for_a_duplicate(self, db_conn, dummy_vec):
        r1 = insert_memory_once(db_conn, "id1", "dup", "2026-01-01T00:00:00+00:00", "own1", dummy_vec, turn_id="t1")
        r2 = insert_memory_once(db_conn, "id2", "dup", "2026-01-01T00:00:01+00:00", "own1", dummy_vec, turn_id="t1")
        assert r1 is not None and r2 is None
        assert db_conn.in_transaction is False
        assert count_memories(db_conn) == 1
