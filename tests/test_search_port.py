"""Layer 5: 日本語 FTS・バイグラム索引・システム入力除外・返答リランク・役割接頭辞除外（モデル不要）。"""

from __future__ import annotations

import io
import json

from uuid_extensions import uuid7

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import (
    _build_fts_query,
    bigram_text,
    delete_memory,
    get_connection,
    init_db,
    insert_memory,
    search_fts,
    search_fts_bigram,
)
from n3memorycore_free_antigravity.core.processor import hybrid_search


class TestJapaneseFts:
    def test_japanese_sentence_hits_record(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "架空の都市ソラニアの経済制度について", "2026-01-01T00:00:00+00:00", "o1", None)
        hits = search_fts(db_conn, "ソラニアの経済制度はどうなっていますか")
        assert len(hits) == 1

    def test_hiragana_only_trigrams_dropped(self):
        q = _build_fts_query("教えてください設定")
        assert "してく" not in q
        assert "くださ" not in q

    def test_symbols_and_two_char_queries_no_error(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "テスト記録", "2026-01-01T00:00:00+00:00", "o1", None)
        assert search_fts(db_conn, "!!! ???") == []
        assert search_fts(db_conn, "東京") == []


class TestBigramIndex:
    def test_bigram_text_format(self):
        assert bigram_text("N3MCの設定") == "N3MC の設 設定"

    def test_two_char_terms_hit_via_bigram_and_hybrid(self, db_conn, monkeypatch, dummy_vec):
        insert_memory(db_conn, str(uuid7()), "記憶とPRの管理方針", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("a"))
        assert len(search_fts_bigram(db_conn, "記憶")) == 1
        assert len(search_fts_bigram(db_conn, "PR")) == 1

        monkeypatch.setattr(processor, "embed_query", lambda q: dummy_vec("unrelated"))
        res = hybrid_search(db_conn, "記憶", dict(n3memory.DEFAULT_CONFIG))
        assert len(res["results"]) == 1

    def test_bigram_error_falls_back_to_trigram(self, db_conn, monkeypatch, dummy_vec):
        insert_memory(db_conn, str(uuid7()), "alpha beta gamma", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("a"))
        monkeypatch.setattr(processor, "embed_query", lambda q: dummy_vec("unrelated"))

        def _boom(*a, **kw):
            raise RuntimeError("bi failed")

        monkeypatch.setattr(processor, "search_fts_bigram", _boom)
        res = hybrid_search(db_conn, "alpha", dict(n3memory.DEFAULT_CONFIG))
        assert len(res["results"]) == 1

    def test_delete_removes_bigram_row(self, db_conn, dummy_vec):
        rid = str(uuid7())
        rowid = insert_memory(db_conn, rid, "記憶の削除テスト", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("d"))
        assert delete_memory(db_conn, rid) is True
        assert db_conn.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone() is None

    def test_repair_backfills_bigram_once(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        rowid = insert_memory(conn, str(uuid7()), "記憶の修復テスト", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("r"))
        conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rowid,))
        conn.commit()
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        n3memory.api_repair()
        n3memory.api_repair()

        c2 = get_connection(n3memory.DB_PATH)
        try:
            cnt = c2.execute("SELECT COUNT(*) FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone()[0]
            assert cnt == 1
        finally:
            c2.close()


class TestSystemInputs:
    def test_agent_message_and_system_reminder_skipped(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        n3memory._write_turn_id("s1", "keep-turn-id")
        for msg in ("<agent-message from=worker>done</agent-message>", "<system-reminder>only</system-reminder>"):
            monkeypatch.setattr(
                "sys.stdin",
                io.StringIO(json.dumps({"conversationId": "s1", "hookEventName": "PreInvocation", "lastUserInput": msg})),
            )
            assert n3memory.cmd_hook_submit() == 0
            assert n3memory._read_turn_id("s1") == "keep-turn-id"

    def test_non_system_angle_brackets_saved(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        for idx, msg in enumerate(("<agent-message の意味は？", "<div>タグの使い方")):
            monkeypatch.setattr(
                "sys.stdin",
                io.StringIO(
                    json.dumps({"conversationId": f"s-user-{idx}", "hookEventName": "PreInvocation", "lastUserInput": msg})
                ),
            )
            assert n3memory.cmd_hook_submit() == 0
        conn = get_connection(n3memory.DB_PATH)
        rows = conn.execute("SELECT content FROM memories").fetchall()
        conn.close()
        assert len(rows) == 2


class TestReplyRerank:
    def test_default_off_and_on_promotes_close_reply(self, db_conn, monkeypatch):
        assert n3memory.DEFAULT_CONFIG["reply_sim_rerank_enabled"] is False
        # 2 つの往復: t1 は質問が似ているが返答が遠い、t2 は質問が少し遠いが返答が質問に近い
        q_vec = [1.0, 0.0] + [0.0] * 766
        near_vec = [0.99, 0.141] + [0.0] * 766
        mid_vec = [0.92, 0.391] + [0.0] * 766
        reply_close = [0.96, 0.28] + [0.0] * 766
        far_vec = [0.1, 0.9949] + [0.0] * 766

        insert_memory(db_conn, str(uuid7()), "[user] 質問A", "2026-01-01T00:00:00+00:00", "o1", near_vec, turn_id="t1")
        insert_memory(db_conn, str(uuid7()), "[assistant] 遠い返答", "2026-01-01T00:00:01+00:00", "o1", far_vec, turn_id="t1")
        insert_memory(db_conn, str(uuid7()), "[user] 質問B", "2026-01-01T00:00:02+00:00", "o1", mid_vec, turn_id="t2")
        insert_memory(db_conn, str(uuid7()), "[assistant] 近い返答", "2026-01-01T00:00:03+00:00", "o1", reply_close, turn_id="t2")

        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        cfg_off = dict(n3memory.DEFAULT_CONFIG)
        cfg_off["reply_sim_rerank_enabled"] = False
        r_off = hybrid_search(db_conn, "質問", cfg_off)
        assert r_off["results"][0]["turn_id"] == "t1"

        cfg_on = dict(n3memory.DEFAULT_CONFIG)
        cfg_on["reply_sim_rerank_enabled"] = True
        cfg_on["reply_sim_alpha"] = 0.5
        r_on = hybrid_search(db_conn, "質問", cfg_on)
        assert r_on["results"][0]["turn_id"] == "t2"

    def test_db_error_keeps_original_order(self):
        class _BrokenConn:
            def execute(self, *a, **kw):
                raise RuntimeError("db err")

        items = [{"id": "1", "turn_id": "t1", "score": 0.9, "timestamp": "2026-01-01T00:00:00+00:00"}]
        out = processor._reply_sim_rerank(_BrokenConn(), items, [1.0] * 768, dict(n3memory.DEFAULT_CONFIG))
        assert out == items


class TestRolePrefixNotIndexed:
    def test_role_prefix_and_code_omitted_excluded(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "[claude] 晴れの日は散歩です", "2026-01-01T00:00:00+00:00", "o1", None)
        insert_memory(db_conn, str(uuid7()), "[user] 今日の天気", "2026-01-01T00:00:01+00:00", "o1", None)
        insert_memory(db_conn, str(uuid7()), "[assistant] 次の手順\n[code omitted]", "2026-01-01T00:00:02+00:00", "o1", None)
        insert_memory(db_conn, str(uuid7()), "[user] 本文の途中の [claude] への言及", "2026-01-01T00:00:03+00:00", "o1", None)

        assert search_fts(db_conn, "user") == []
        assert search_fts_bigram(db_conn, "user") == []
        assert search_fts(db_conn, "code") == []
        assert search_fts_bigram(db_conn, "code") == []
        claude_hits = search_fts(db_conn, "claude")
        assert len(claude_hits) == 1
        assert "本文の途中" in claude_hits[0]["content"]
