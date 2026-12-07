"""Layer 1: データベース単体テスト（モデル不要）。"""

from __future__ import annotations

import datetime
import sqlite3
from pathlib import Path

from uuid_extensions import uuid7

from n3memorycore_free_antigravity.core.database import (
    _build_fts_query,
    check_exact_duplicate,
    count_memories,
    delete_memory,
    deserialize_vector,
    find_unindexed_memories,
    get_all_memories,
    get_connection,
    init_db,
    insert_memory,
    migrate_schema,
    search_fts,
    search_vector,
    serialize_vector,
    strip_fts_punctuation,
)


class TestSchema:
    def test_tables_created(self, db_conn):
        tables = {
            r[0]
            for r in db_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"memories", "memories_fts", "memories_fts_bi", "memories_vec", "meta"} <= tables

    def test_migrate_idempotent(self, db_conn):
        migrate_schema(db_conn)
        migrate_schema(db_conn)
        cols = {r["name"] for r in db_conn.execute("PRAGMA table_info(memories)").fetchall()}
        assert {"id", "content", "timestamp", "owner_id", "local_id", "agent_name", "session_id", "turn_id"} <= cols

    def test_add_missing_columns(self, tmp_path: Path):
        conn = get_connection(str(tmp_path / "old.db"))
        try:
            conn.execute(
                "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, timestamp TEXT NOT NULL, owner_id TEXT NOT NULL)"
            )
            conn.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(content, tokenize='trigram')")
            conn.commit()
            migrate_schema(conn)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
            assert {"local_id", "agent_name", "session_id", "turn_id"} <= cols
        finally:
            conn.close()

    def test_fts_tokenizer_is_trigram(self, db_conn):
        sql = db_conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()["sql"]
        assert "trigram" in sql.lower()

    def test_migrate_tokenizer_to_trigram(self, tmp_path: Path):
        conn = get_connection(str(tmp_path / "legacy_fts.db"))
        try:
            conn.execute(
                "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, timestamp TEXT NOT NULL, owner_id TEXT NOT NULL)"
            )
            conn.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(content, tokenize='porter unicode61')")
            conn.execute(
                "INSERT INTO memories(id, content, timestamp, owner_id) VALUES (?, ?, ?, ?)",
                (str(uuid7()), "日本語のテスト記録です", "2026-01-01T00:00:00+00:00", "owner-1"),
            )
            conn.commit()
            migrate_schema(conn)
            sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts'"
            ).fetchone()["sql"]
            assert "trigram" in sql.lower()
            hits = search_fts(conn, "テスト記録")
            assert len(hits) == 1
        finally:
            conn.close()


class TestInsertAndRetrieve:
    def test_insert_count(self, db_conn, dummy_vec):
        insert_memory(db_conn, str(uuid7()), "hello world", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("hello"))
        assert count_memories(db_conn) == 1

    def test_three_table_consistency(self, db_conn, dummy_vec):
        rowid = insert_memory(
            db_conn, str(uuid7()), "alpha beta gamma", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("alpha")
        )
        assert db_conn.execute("SELECT 1 FROM memories WHERE rowid = ?", (rowid,)).fetchone()
        assert db_conn.execute("SELECT 1 FROM memories_fts WHERE rowid = ?", (rowid,)).fetchone()
        assert db_conn.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone()
        assert db_conn.execute("SELECT 1 FROM memories_vec WHERE rowid = ?", (rowid,)).fetchone()

    def test_insert_without_embedding(self, db_conn):
        rowid = insert_memory(db_conn, str(uuid7()), "no vector record", "2026-01-01T00:00:00+00:00", "o1", None)
        assert rowid >= 1
        assert db_conn.execute("SELECT 1 FROM memories_vec WHERE rowid = ?", (rowid,)).fetchone() is None

    def test_rowid_returned(self, db_conn, dummy_vec):
        r1 = insert_memory(db_conn, str(uuid7()), "first", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("first"))
        r2 = insert_memory(db_conn, str(uuid7()), "second", "2026-01-01T00:00:01+00:00", "o1", dummy_vec("second"))
        assert r2 > r1


class TestDelete:
    def test_delete_three_tables(self, db_conn, dummy_vec):
        rid = str(uuid7())
        rowid = insert_memory(db_conn, rid, "delete me please", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("del"))
        assert delete_memory(db_conn, rid) is True
        assert db_conn.execute("SELECT 1 FROM memories WHERE rowid = ?", (rowid,)).fetchone() is None
        assert db_conn.execute("SELECT 1 FROM memories_fts WHERE rowid = ?", (rowid,)).fetchone() is None
        assert db_conn.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone() is None
        assert db_conn.execute("SELECT 1 FROM memories_vec WHERE rowid = ?", (rowid,)).fetchone() is None

    def test_delete_nonexistent(self, db_conn):
        assert delete_memory(db_conn, "nonexistent-id") is False


class TestDedup:
    def test_exact_duplicate_detected(self, db_conn, dummy_vec):
        insert_memory(
            db_conn, str(uuid7()), "exact text", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("e"), turn_id="t1"
        )
        assert check_exact_duplicate(db_conn, "exact text", turn_id="t1") is True
        assert check_exact_duplicate(db_conn, "exact text", turn_id=None) is True

    def test_no_false_positive(self, db_conn, dummy_vec):
        insert_memory(
            db_conn, str(uuid7()), "exact text", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("e"), turn_id="t1"
        )
        assert check_exact_duplicate(db_conn, "different text", turn_id="t1") is False
        assert check_exact_duplicate(db_conn, "exact text", turn_id="t2") is False


class TestUnindexed:
    def test_vec_missing_detected(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "missing vec", "2026-01-01T00:00:00+00:00", "o1", None)
        unindexed = find_unindexed_memories(db_conn)
        assert len(unindexed) == 1

    def test_all_indexed(self, db_conn, dummy_vec):
        insert_memory(db_conn, str(uuid7()), "indexed", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("idx"))
        assert find_unindexed_memories(db_conn) == []


class TestFTS:
    def test_punctuation_removal(self):
        assert strip_fts_punctuation("架空の惑星「アルファ9」の気温設定！") == "架空の惑星アルファ9の気温設定"

    def test_short_query_skipped(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "AI と東京の話", "2026-01-01T00:00:00+00:00", "o1", None)
        assert _build_fts_query("AI") == ""
        assert search_fts(db_conn, "AI") == []

    def test_basic_search(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "quantum physics experiment", "2026-01-01T00:00:00+00:00", "o1", None)
        hits = search_fts(db_conn, "quantum")
        assert len(hits) == 1

    def test_punctuation_tolerance(self, db_conn):
        insert_memory(
            db_conn, str(uuid7()), "架空の惑星「アルファ9」の気温設定", "2026-01-01T00:00:00+00:00", "o1", None
        )
        hits = search_fts(db_conn, "アルファ9の気温")
        assert len(hits) == 1

    def test_max_terms_limit(self):
        long_q = " ".join(f"word{i:03d}" for i in range(100))
        built = _build_fts_query(long_q)
        assert len(built.split(" OR ")) == 40


class TestVectorSearch:
    def test_vector_search_results(self, db_conn, dummy_vec):
        v1 = dummy_vec("target_topic")
        v2 = dummy_vec("other_topic")
        insert_memory(db_conn, str(uuid7()), "target", "2026-01-01T00:00:00+00:00", "o1", v1)
        insert_memory(db_conn, str(uuid7()), "other", "2026-01-01T00:00:01+00:00", "o1", v2)
        res = search_vector(db_conn, v1, k=2)
        assert len(res) == 2
        assert res[0]["content"] == "target"

    def test_empty_db_vector_search(self, db_conn, dummy_vec):
        assert search_vector(db_conn, dummy_vec("q"), k=5) == []


class TestRetentionAndRange:
    def test_old_records_retained(self, db_conn, dummy_vec):
        old_ts = "2016-01-01T00:00:00+00:00"
        insert_memory(db_conn, str(uuid7()), "ancient memory retained", old_ts, "o1", dummy_vec("ancient"))
        migrate_schema(db_conn)
        rows = get_all_memories(db_conn)
        assert len(rows) == 1
        assert rows[0]["content"] == "ancient memory retained"
        assert rows[0]["timestamp"] == old_ts

    def test_no_gc_decrements_count(self, db_conn, dummy_vec):
        from fastapi.testclient import TestClient
        from n3memorycore_free_antigravity import n3memory

        for i in range(3):
            insert_memory(
                db_conn,
                str(uuid7()),
                f"old rec {i}",
                f"2018-01-0{i+1}T00:00:00+00:00",
                "o1",
                dummy_vec(f"old {i}"),
            )
        before = count_memories(db_conn)
        client = TestClient(n3memory.app)
        resp = client.post("/gc", headers={"Host": f"127.0.0.1:{n3memory._SERVER_LISTENING_PORT}"})
        assert resp.status_code == 403
        assert count_memories(db_conn) == before == 3

    def test_since_filter_excludes_old(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "old", "2025-01-01T00:00:00+00:00", "o1", None)
        insert_memory(db_conn, str(uuid7()), "new", "2026-06-01T00:00:00+00:00", "o1", None)
        rows = get_all_memories(db_conn, since="2026-01-01T00:00:00+00:00")
        assert [r["content"] for r in rows] == ["new"]

    def test_until_filter_excludes_new(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "old", "2025-01-01T00:00:00+00:00", "o1", None)
        insert_memory(db_conn, str(uuid7()), "new", "2026-06-01T00:00:00+00:00", "o1", None)
        rows = get_all_memories(db_conn, until="2025-12-31T23:59:59+00:00")
        assert [r["content"] for r in rows] == ["old"]


class TestSerialization:
    def test_roundtrip(self, dummy_vec):
        v = dummy_vec("roundtrip")
        blob = serialize_vector(v)
        restored = deserialize_vector(blob)
        assert len(restored) == len(v)
        assert all(abs(a - b) < 1e-6 for a, b in zip(v, restored))
