"""Layer 1: DB 単体テスト（§7 test_database.py, 27 テスト）."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from n3memorycore_free_antigravity.core.database import (
    EMBED_DIM,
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


def _vec(val: float = 0.0, idx: int = 0) -> list[float]:
    v = [val] * EMBED_DIM
    v[idx] = 1.0
    return v


class TestSchema:
    def test_tables_created(self, db_conn):
        names = {r[0] for r in db_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"memories", "memories_fts", "memories_fts_bi", "memories_vec", "meta"}.issubset(names)

    def test_migrate_idempotent(self, db_conn):
        migrate_schema(db_conn)
        migrate_schema(db_conn)
        cols = {r[1] for r in db_conn.execute("PRAGMA table_info(memories)").fetchall()}
        assert {"local_id", "agent_name", "session_id", "turn_id"}.issubset(cols)

    def test_add_missing_columns(self, tmp_path: Path):
        conn = get_connection(str(tmp_path / "old.db"))
        conn.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, timestamp TEXT NOT NULL, owner_id TEXT NOT NULL)")
        conn.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(content, tokenize='trigram')")
        conn.commit()
        migrate_schema(conn)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
        assert {"local_id", "agent_name", "session_id", "turn_id"}.issubset(cols)
        conn.close()

    def test_fts_tokenizer_is_trigram(self, db_conn):
        sql = db_conn.execute("SELECT sql FROM sqlite_master WHERE name='memories_fts'").fetchone()[0]
        assert "trigram" in sql.lower()

    def test_migrate_tokenizer_to_trigram(self, tmp_path: Path):
        conn = get_connection(str(tmp_path / "porter.db"))
        conn.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, timestamp TEXT NOT NULL, owner_id TEXT NOT NULL)")
        conn.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(content, tokenize='porter unicode61')")
        conn.execute("INSERT INTO memories VALUES ('id1', 'テスト記録です', '2026-01-01T00:00:00+00:00', 'own1')")
        conn.commit()
        migrate_schema(conn)
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='memories_fts'").fetchone()[0]
        assert "trigram" in sql.lower()
        assert len(search_fts(conn, "テスト記録")) == 1
        conn.close()


class TestInsertAndRetrieve:
    def test_insert_count(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "hello world", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert count_memories(db_conn) == 1

    def test_three_table_consistency(self, db_conn, dummy_vec):
        rid = insert_memory(db_conn, "id1", "テスト本文", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert db_conn.execute("SELECT COUNT(*) FROM memories WHERE rowid=?", (rid,)).fetchone()[0] == 1
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts WHERE rowid=?", (rid,)).fetchone()[0] == 1
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts_bi WHERE rowid=?", (rid,)).fetchone()[0] == 1
        assert db_conn.execute("SELECT COUNT(*) FROM memories_vec WHERE rowid=?", (rid,)).fetchone()[0] == 1

    def test_insert_without_embedding(self, db_conn):
        rid = insert_memory(db_conn, "id1", "no vec", "2026-01-01T00:00:00+00:00", "own1", None)
        assert db_conn.execute("SELECT COUNT(*) FROM memories_vec WHERE rowid=?", (rid,)).fetchone()[0] == 0

    def test_rowid_returned(self, db_conn, dummy_vec):
        r1 = insert_memory(db_conn, "id1", "first", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        r2 = insert_memory(db_conn, "id2", "second", "2026-01-01T00:00:01+00:00", "own1", dummy_vec)
        assert isinstance(r1, int) and r2 > r1


class TestDelete:
    def test_delete_three_tables(self, db_conn, dummy_vec):
        rid = insert_memory(db_conn, "id1", "削除テスト", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert delete_memory(db_conn, "id1") is True
        assert db_conn.execute("SELECT COUNT(*) FROM memories WHERE rowid=?", (rid,)).fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts WHERE rowid=?", (rid,)).fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts_bi WHERE rowid=?", (rid,)).fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM memories_vec WHERE rowid=?", (rid,)).fetchone()[0] == 0

    def test_delete_nonexistent(self, db_conn):
        assert delete_memory(db_conn, "no-such-id") is False


class TestDedup:
    def test_exact_duplicate_detected(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "same text", "2026-01-01T00:00:00+00:00", "own1", dummy_vec, turn_id="t1")
        assert check_exact_duplicate(db_conn, "same text", turn_id="t1") is True

    def test_no_false_positive(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "same text", "2026-01-01T00:00:00+00:00", "own1", dummy_vec, turn_id="t1")
        assert check_exact_duplicate(db_conn, "other text", turn_id="t1") is False
        assert check_exact_duplicate(db_conn, "same text", turn_id="t2") is False


class TestUnindexed:
    def test_vec_missing_detected(self, db_conn):
        insert_memory(db_conn, "id1", "missing vec", "2026-01-01T00:00:00+00:00", "own1", None)
        unindexed = find_unindexed_memories(db_conn)
        assert len(unindexed) == 1 and unindexed[0]["id"] == "id1"

    def test_all_indexed(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "indexed", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert find_unindexed_memories(db_conn) == []


class TestFTS:
    def test_punctuation_removal(self):
        assert strip_fts_punctuation("惑星「アルファ9」の気温！") == "惑星アルファ9の気温"

    def test_short_query_skipped(self, db_conn):
        assert _build_fts_query("AI 東京") == ""
        assert search_fts(db_conn, "AI") == []

    def test_basic_search(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "PostgreSQL database choice", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        hits = search_fts(db_conn, "PostgreSQL")
        assert len(hits) == 1 and hits[0]["id"] == "id1"

    def test_punctuation_tolerance(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "架空の惑星「アルファ9」の気温設定", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        hits = search_fts(db_conn, "アルファ9の気温")
        assert len(hits) == 1 and hits[0]["id"] == "id1"

    def test_max_terms_limit(self):
        words = " ".join(f"word{i:03d}" for i in range(80))
        q = _build_fts_query(words)
        assert len(q.split(" OR ")) == 40


class TestVectorSearch:
    def test_vector_search_results(self, db_conn):
        insert_memory(db_conn, "id1", "first", "2026-01-01T00:00:00+00:00", "own1", _vec(0.0, 0))
        insert_memory(db_conn, "id2", "second", "2026-01-01T00:00:01+00:00", "own1", _vec(0.0, 1))
        hits = search_vector(db_conn, _vec(0.0, 0), limit=2)
        assert hits[0]["id"] == "id1"

    def test_empty_db_vector_search(self, db_conn, dummy_vec):
        assert search_vector(db_conn, dummy_vec, limit=5) == []


class TestRetentionAndRange:
    def test_old_records_retained(self, db_conn, dummy_vec):
        insert_memory(db_conn, "old", "ancient", "2020-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert count_memories(db_conn) == 1

    def test_no_gc_decrements_count(self, db_conn, dummy_vec):
        insert_memory(db_conn, "old", "ancient", "2020-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert len(get_all_memories(db_conn)) == 1

    def test_since_filter_excludes_old(self, db_conn, dummy_vec):
        insert_memory(db_conn, "old", "old", "2025-01-01T00:00:00+00:00", "own1", dummy_vec)
        insert_memory(db_conn, "new", "new", "2026-06-01T00:00:00+00:00", "own1", dummy_vec)
        rows = get_all_memories(db_conn, since="2026-01-01T00:00:00+00:00")
        assert [r["id"] for r in rows] == ["new"]

    def test_until_filter_excludes_new(self, db_conn, dummy_vec):
        insert_memory(db_conn, "old", "old", "2025-01-01T00:00:00+00:00", "own1", dummy_vec)
        insert_memory(db_conn, "new", "new", "2026-06-01T00:00:00+00:00", "own1", dummy_vec)
        rows = get_all_memories(db_conn, until="2025-12-31T23:59:59+00:00")
        assert [r["id"] for r in rows] == ["old"]


class TestSerialization:
    def test_roundtrip(self):
        orig = [float(i) / 100.0 for i in range(16)]
        blob = serialize_vector(orig)
        restored = deserialize_vector(blob)
        assert len(restored) == len(orig)
        for a, b in zip(orig, restored):
            assert abs(a - b) < 1e-6
