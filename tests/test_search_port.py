"""Layer 5: 日本語 FTS・バイグラム・システム入力・返答リランク・役割接頭辞除外（§7 test_search_port.py）."""

from __future__ import annotations

import json

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import (
    EMBED_DIM,
    _build_fts_query,
    bigram_text,
    build_bigram_query,
    delete_memory,
    insert_memory,
    search_fts,
    search_fts_bigram,
)
from tests.conftest import fake_embed


def _basis(idx: int) -> list[float]:
    v = [0.0] * EMBED_DIM
    v[idx] = 1.0
    return v


class TestJapaneseFts:
    def test_spaceless_japanese_hits(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "PostgreSQLを本番データベースに採用しました", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        hits = search_fts(db_conn, "本番データベースについて教えてください")
        assert len(hits) == 1 and hits[0]["id"] == "id1"

    def test_symbol_and_short_queries_do_not_raise(self, db_conn):
        assert search_fts(db_conn, "!!!") == []
        assert search_fts(db_conn, "東京") == []
        # 4文字以上の語から作られるひらがなのみの 3-gram は無条件で捨てられ、単独 3 文字語は残る
        assert _build_fts_query("してください") == ""
        assert _build_fts_query("教えてください") == '"教えて"'
        assert _build_fts_query("API さくら") == '"API" OR "さくら"'


class TestBigramIndex:
    def test_bigram_text(self):
        assert bigram_text("N3MCの設定") == "N3MC の設 設定"
        # CJK 1 文字語は残り、非 CJK 1 文字語は捨てられる
        assert build_bigram_query("a 本 V8") == '"本" OR "V8"'

    def test_two_char_words_hit(self, db_conn, monkeypatch):
        monkeypatch.setattr(processor, "embed_query", lambda q: _basis(9))
        insert_memory(db_conn, "id1", "記憶の設計とPRの手順", "2026-01-01T00:00:00+00:00", "own1", _basis(1))
        assert len(search_fts_bigram(db_conn, "記憶")) == 1
        assert len(search_fts_bigram(db_conn, "PR")) == 1

        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=0)
        res = processor.hybrid_search(db_conn, "記憶", cfg)
        assert any(r["id"] == "id1" for r in res["results"])

    def test_failing_bigram_keeps_trigram(self, db_conn, monkeypatch):
        monkeypatch.setattr(processor, "embed_query", lambda q: _basis(9))
        monkeypatch.setattr(processor, "search_fts_bigram", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("bi err")))
        insert_memory(db_conn, "id1", "PostgreSQLの設定", "2026-01-01T00:00:00+00:00", "own1", _basis(1))
        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=0)
        res = processor.hybrid_search(db_conn, "PostgreSQL", cfg)
        assert any(r["id"] == "id1" for r in res["results"])

    def test_delete_leaves_no_bigram_row(self, db_conn, dummy_vec):
        rid = insert_memory(db_conn, "id1", "記憶テスト", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert delete_memory(db_conn, "id1") is True
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts_bi WHERE rowid=?", (rid,)).fetchone()[0] == 0

    def test_repair_fills_bigram_once(self, db_conn, dummy_vec):
        rid = insert_memory(db_conn, "id1", "記憶の修復", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        db_conn.execute("DELETE FROM memories_fts_bi WHERE rowid=?", (rid,))
        db_conn.commit()
        cfg = dict(n3memory.DEFAULT_CONFIG)
        n3memory._run_repair(db_conn, cfg)
        n3memory._run_repair(db_conn, cfg)
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts_bi WHERE rowid=?", (rid,)).fetchone()[0] == 1


class TestSystemInputs:
    def test_system_prefixes_skipped_and_user_html_saved(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        n3memory._write_turn_id("s1", "existing-tid")
        for prefix in ("<agent-message from=sub>done", "<system-reminder>note"):
            rc = n3memory.cmd_hook_submit(
                json.dumps({"conversationId": "s1", "hookEventName": "PreInvocation", "lastUserInput": prefix})
            )
            assert rc == 0
            assert n3memory._read_turn_id("s1") == "existing-tid"

        # ユーザーの質問 <agent-message や <div> はスキップされない
        for prompt in ("<agent-message の仕様は？", "<div>タグの使い方"):
            rc = n3memory.cmd_hook_submit(
                json.dumps({"conversationId": "s2", "hookEventName": "PreInvocation", "lastUserInput": prompt})
            )
            assert rc == 0
        assert n3memory._read_turn_id("s2") is not None


class TestReplyRerank:
    def test_reply_rerank_off_by_default_and_lifts_closer_reply(self, db_conn, monkeypatch):
        assert n3memory.DEFAULT_CONFIG["reply_sim_rerank_enabled"] is False
        q_vec = _basis(0)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 2つのターン：同じ質問類似度だが t2 の返答が q_vec に完全一致
        insert_memory(db_conn, "u1", "[user] 質問A", "2026-01-01T00:00:00+00:00", "own1", q_vec, turn_id="t1")
        insert_memory(db_conn, "a1", "[assistant] 遠い返答", "2026-01-01T00:00:01+00:00", "own1", _basis(5), turn_id="t1")
        insert_memory(db_conn, "u2", "[user] 質問B", "2026-01-01T00:00:02+00:00", "own1", q_vec, turn_id="t2")
        insert_memory(db_conn, "a2", "[assistant] 近い返答", "2026-01-01T00:00:03+00:00", "own1", q_vec, turn_id="t2")

        cfg = dict(n3memory.DEFAULT_CONFIG, reply_sim_rerank_enabled=True, version_order_enabled=False)
        res = processor.hybrid_search(db_conn, "質問", cfg)
        assert res["results"][0]["turn_id"] == "t2"


class TestRolePrefixNotIndexed:
    def test_role_prefix_and_code_omitted_not_indexed(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "[claude] 晴れの日は散歩", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        insert_memory(db_conn, "id2", "[user] 今日の天気", "2026-01-01T00:00:01+00:00", "own1", dummy_vec)
        insert_memory(db_conn, "id3", "[assistant] 実行結果\n[code omitted]", "2026-01-01T00:00:02+00:00", "own1", dummy_vec)
        insert_memory(db_conn, "id4", "[user] 文の途中の [claude] は残る", "2026-01-01T00:00:03+00:00", "own1", dummy_vec)

        assert search_fts(db_conn, "user") == []
        assert search_fts(db_conn, "code") == []
        assert [r["id"] for r in search_fts(db_conn, "claude")] == ["id4"]
        assert search_fts_bigram(db_conn, "user") == []
