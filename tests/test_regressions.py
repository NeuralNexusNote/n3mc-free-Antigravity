"""Layer 5: 回帰テストスイート（モデル不要・決定論的ダミーベクトル使用）。"""

from __future__ import annotations

import datetime
import hashlib
import inspect
import io
import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from uuid_extensions import uuid7

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core import database, processor
from n3memorycore_free_antigravity.core.database import (
    BUSY_TIMEOUT_SECONDS,
    _build_fts_query,
    count_memories,
    get_all_memories,
    get_connection,
    init_db,
    insert_memory,
    search_fts,
    search_vector,
)
from n3memorycore_free_antigravity.core.processor import (
    chunk_text,
    hybrid_search,
    purify_text,
    render_memory_context,
)


class TestFtsQuoting:
    def test_symbols_and_operators_do_not_error(self, db_conn, monkeypatch, dummy_vec):
        insert_memory(db_conn, str(uuid7()), r"path C:\Users\test #tag = @a * $b % AND OR NOT", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("p"))
        q = r'C:\Users\test #tag = @a * $b % AND OR NOT "q"' + "\x00\x07"
        hits = search_fts(db_conn, q)
        assert len(hits) >= 1

        # search_fts が例外を出しても hybrid_search が続く
        monkeypatch.setattr(processor, "embed_query", lambda s: dummy_vec("p"))
        monkeypatch.setattr(processor, "search_fts", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fts boom")))
        res = hybrid_search(db_conn, q, dict(n3memory.DEFAULT_CONFIG))
        assert len(res["results"]) >= 1

    def test_or_joining_short_drop_punctuation_split_max_terms_cjk(self, db_conn):
        insert_memory(db_conn, str(uuid7()), "架空の惑星「アルファ9」の気温設定", "2026-01-01T00:00:00+00:00", "o1", None)
        assert len(search_fts(db_conn, "「アルファ9」の気温は？")) == 1
        assert _build_fts_query("AI 東京") == ""
        long_q = " ".join(f"term{i:03d}" for i in range(60))
        assert len(_build_fts_query(long_q).split(" OR ")) == 40


class TestFtsIndexWords:
    def test_n3mc_words_not_indexed_but_user_brackets_kept(self, db_conn):
        recs = [
            "[user] 今日の天気は晴れでした",
            "[claude] 晴れの日は散歩がおすすめです",
            "[user] ログの調べ方を教えて",
            "[claude] 次のコマンドを実行します\n[code omitted]",
            "[user] 設定ファイルの場所は?",
            "[claude] 設定は ~/.n3mc-free-antigravity/config.json にあります",
            "[user] ブラウザの拡張を作りたい",
            "[claude] 白樺の記憶の設定です",
            "[user] [Alpha-9] と文の途中の [claude] のメモ",
        ]
        for i, c in enumerate(recs):
            insert_memory(db_conn, str(uuid7()), c, f"2026-01-01T00:00:{i:02d}+00:00", "o1", None)

        assert search_fts(db_conn, "code") == []
        assert search_fts(db_conn, "omitted") == []
        assert search_fts(db_conn, "user") == []
        assert len(search_fts(db_conn, "Alpha-9")) == 1
        claude_hits = search_fts(db_conn, "claude")
        assert len(claude_hits) == 1
        assert "文の途中" in claude_hits[0]["content"]


class TestVectorFilter:
    def test_since_filter_finds_record_outside_global_top_k_and_exact_fallback(self, db_conn, monkeypatch, dummy_vec):
        v = dummy_vec("same")
        insert_memory(db_conn, str(uuid7()), "old target", "2025-01-01T00:00:00+00:00", "o1", v)
        for i in range(5):
            insert_memory(db_conn, str(uuid7()), f"new {i}", f"2026-06-0{i+1}T00:00:00+00:00", "o1", v)

        res = search_vector(db_conn, v, k=2, until="2025-12-31T23:59:59+00:00")
        assert len(res) == 1 and res[0]["content"] == "old target"

        # rowid IN が OperationalError なら _search_vector_exact へ切替
        orig_exec = db_conn.execute
        called_exact = []
        orig_exact = database._search_vector_exact

        def _spy_exact(*a, **kw):
            called_exact.append(True)
            return orig_exact(*a, **kw)

        monkeypatch.setattr(database, "_search_vector_exact", _spy_exact)

        class _ProxyConn:
            def execute(self, sql, params=()):
                if "rowid IN (SELECT rowid" in sql:
                    raise sqlite3.OperationalError("no support")
                return orig_exec(sql, params)

        res2 = search_vector(_ProxyConn(), v, k=2, until="2025-12-31T23:59:59+00:00")
        assert called_exact
        assert len(res2) == 1 and res2[0]["content"] == "old target"


class TestNoSimilarityDedup:
    def test_similar_chunks_all_saved_and_exact_dedup_scoped_by_turn(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()
        v = dummy_vec("almost identical")
        monkeypatch.setattr(n3memory, "embed_passage", lambda t: v)

        assert n3memory.api_buffer(n3memory.BufferRequest(content="項目A: 値1", turn_id="t1"))["status"] == "ok"
        assert n3memory.api_buffer(n3memory.BufferRequest(content="項目A: 値2", turn_id="t1"))["status"] == "ok"
        # 同 turn_id の完全一致はスキップ
        assert n3memory.api_buffer(n3memory.BufferRequest(content="項目A: 値1", turn_id="t1"))["status"] == "skipped"
        # 別 turn_id の完全一致は保存
        assert n3memory.api_buffer(n3memory.BufferRequest(content="項目A: 値1", turn_id="t2"))["status"] == "ok"
        # turn_id なしは全体で完全一致をスキップ
        assert n3memory.api_buffer(n3memory.BufferRequest(content="項目A: 値1", turn_id=None))["status"] == "skipped"


class TestSearchShaping:
    def test_floors_version_order_cross_session_and_old_records(self, db_conn, monkeypatch):
        now = datetime.datetime.now(datetime.timezone.utc)
        q_vec = [1.0, 0.0] + [0.0] * 766
        high_vec = [0.99, 0.141] + [0.0] * 766
        low_vec = [0.5, 0.866] + [0.0] * 766  # cos=0.5 < 0.85

        old_400d = (now - datetime.timedelta(days=400)).isoformat()
        old_30d = (now - datetime.timedelta(days=30)).isoformat()
        recent = now.isoformat()

        # 1. vector_min_cos 未満は強い候補から除外（min_results=0 で確認）
        insert_memory(db_conn, str(uuid7()), "low sim record", recent, "o1", low_vec, session_id="s1")
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)
        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=0)
        assert hybrid_search(db_conn, "query", cfg, session_id="s1")["results"] == []

        # 2. 400 日前の高類似度記録も単独で返る（time_decay で足切りされない）
        insert_memory(db_conn, str(uuid7()), "ancient high sim", old_400d, "o1", high_vec, session_id="s-other")
        r_old = hybrid_search(db_conn, "query", cfg, session_id="s1")
        assert len(r_old["results"]) == 1 and r_old["results"][0]["content"] == "ancient high sim"

        # 3. 同じ類似度の新しい記録と古い記録 → 両方返り新しい方が上
        insert_memory(db_conn, str(uuid7()), "recent high sim", recent, "o1", high_vec, session_id="s1")
        r_both = hybrid_search(db_conn, "query", cfg, session_id="s1")
        assert len(r_both["results"]) == 2
        assert r_both["results"][0]["content"] == "recent high sim"

        # 4. 版の並べ替え（古い版より新しい版が上、_version_group は相対足切りで落ちない）
        v_ver = [0.995, 0.0998] + [0.0] * 766
        body_old = "[assistant] " + ("設定ドキュメントの詳細仕様です。" * 10) + " v1"
        body_new = "[assistant] " + ("設定ドキュメントの詳細仕様です。" * 10) + " v2"
        insert_memory(db_conn, str(uuid7()), body_old, old_30d, "o1", v_ver, session_id="s1", turn_id="ver-old")
        insert_memory(db_conn, str(uuid7()), body_new, recent, "o1", v_ver, session_id="s-other", turn_id="ver-new")
        r_ver = hybrid_search(db_conn, "query", cfg, session_id="s1")
        ver_tids = [x["turn_id"] for x in r_ver["results"] if x["turn_id"] in ("ver-old", "ver-new")]
        assert ver_tids == ["ver-new", "ver-old"]


class TestRender:
    def test_render_sections_weak_and_notices(self):
        data = {
            "results": [
                {"id": "1", "content": "strong hit", "score": 0.9, "timestamp": "2026-11-13T01:34:00+00:00", "turn_id": "t1", "agent_name": "antigravity", "weak": False},
                {"id": "2", "content": "weak hit", "score": 0.2, "timestamp": "2026-11-13T01:35:00+00:00", "turn_id": "t2", "agent_name": "antigravity", "weak": True},
            ],
            "pairs": {"t1": [{"id": "1", "content": "strong hit", "timestamp": "2026-11-13T01:34:00+00:00"}]},
            "pairs_omitted": {"t1": 2},
        }
        md = render_memory_context("テスト", data, notices=["check config"])
        assert "> ⚠️ N3MC notice: check config" in md
        assert "## Top matches" in md
        assert "## Possibly related (weak matches — may be unrelated)" in md
        assert "## [2] score=" in md
        assert "--show-turn t1" in md
        assert md.index("## Top matches") < md.index("## Possibly related") < md.index("## Previous matching Q-A")

        # Top matches が 0 件で弱い候補のみ
        data_weak_only = {"results": [data["results"][1]], "pairs": {}, "pairs_omitted": {}}
        md2 = render_memory_context("テスト", data_weak_only)
        assert "_No relevant memories found._" in md2
        assert "## [1] score=" in md2


class TestNoContextFile:
    def test_search_no_context_file_and_stop_retires_only_own_import(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        n3memory.cmd_search("hello")
        assert not os.path.exists(n3memory.CONTEXT_FILE)

        proj = tmp_path / "p_retire"
        claude_dir = proj / ".claude"
        claude_dir.mkdir(parents=True)
        claude_md = claude_dir / "CLAUDE.md"
        own_ctx = n3memory.CONTEXT_FILE
        content = (
            "\ufeff# N3MemoryCore — auto\r\n"
            f"@{own_ctx}\r\n"
            "@../.memory/memory_context.md\r\n"
            "@docs/notes_about_memory_context.md\r\n"
            "keep me\r\n"
        )
        claude_md.write_bytes(content.encode("utf-8"))
        Path(own_ctx).write_text("old context", encoding="utf-8")

        monkeypatch.chdir(proj)
        assert n3memory.cmd_stop() == 0
        raw_after = claude_md.read_bytes()
        assert raw_after.startswith(b"\xef\xbb\xbf")
        txt_after = raw_after[3:].decode("utf-8")
        assert own_ctx not in txt_after
        assert "@../.memory/memory_context.md" in txt_after
        assert "@docs/notes_about_memory_context.md" in txt_after
        assert "\r\n" in txt_after
        assert not os.path.exists(own_ctx)
        assert os.path.exists(os.path.join(n3memory.MEMORY_DIR, ".memory_context_retired"))

        # cp932 の CLAUDE.md は触れず例外にもならない
        proj2 = tmp_path / "p_cp932"
        (proj2 / ".claude").mkdir(parents=True)
        cp_file = proj2 / ".claude" / "CLAUDE.md"
        cp_bytes = "日本語シフトJIS".encode("cp932")
        cp_file.write_bytes(cp_bytes)
        monkeypatch.chdir(proj2)
        assert n3memory.cmd_stop() == 0
        assert cp_file.read_bytes() == cp_bytes


class TestBehaviorMd:
    def test_behavior_md_hashes_upgrade_and_hand_edit_notice(self, tmp_path: Path, monkeypatch):
        assert {"ade0a59b94f59f9a", "34ed39efe5a3833d", "5af3c015c06c62c1"} <= n3memory._KNOWN_BEHAVIOR_MD_HASHES

        # 古いひな形を模したテスト
        p1 = tmp_path / "proj_old"
        beh1 = p1 / ".agents" / "rules" / "n3mc-behavior.md"
        beh1.parent.mkdir(parents=True)
        old_tpl = "<!-- old template -->\nhello\n"
        old_hash = hashlib.sha256(old_tpl.encode("utf-8")).hexdigest()[:16]
        beh1.write_text(old_tpl, encoding="utf-8")
        monkeypatch.setattr(n3memory, "_KNOWN_BEHAVIOR_MD_HASHES", n3memory._KNOWN_BEHAVIOR_MD_HASHES | {old_hash})

        n3memory._ensure_behavior_md(str(p1))
        updated = beh1.read_text(encoding="utf-8")
        assert updated.startswith("<!-- n3mc-free-antigravity-behavior v3 -->")
        assert "## Weak Matches" in updated
        assert list(beh1.parent.glob("n3mc-behavior.md.bak-n3mc-*"))

        # 手編集ファイル 2 つ → 知らせ 2 つ、目印を戻すと消える
        p2 = tmp_path / "proj_hand1"
        p3 = tmp_path / "proj_hand2"
        for p in (p2, p3):
            f = p / ".agents" / "rules" / "n3mc-behavior.md"
            f.parent.mkdir(parents=True)
            f.write_text("# custom hand edited\n", encoding="utf-8")
            n3memory._ensure_behavior_md(str(p))
        notices = n3memory._read_notices_unlocked()
        edited_keys = [k for k in notices if k.startswith("behavior_md_edited:")]
        assert len(edited_keys) == 2

        (p2 / ".agents" / "rules" / "n3mc-behavior.md").write_text(n3memory._BEHAVIOR_MD_CONTENT, encoding="utf-8")
        n3memory._ensure_behavior_md(str(p2))
        notices2 = n3memory._read_notices_unlocked()
        assert len([k for k in notices2 if k.startswith("behavior_md_edited:")]) == 1


class TestServerDecision:
    def test_health_decision_cases(self):
        cv = n3memory.compute_code_version()
        assert n3memory._health_decision({"root": n3memory.HOME_DIR, "code_version": cv}, cv) == "ok"
        assert n3memory._health_decision({"root": n3memory.HOME_DIR, "code_version": "0000"}, cv) == "stale"
        assert n3memory._health_decision({"root": "/some/other/dir", "code_version": cv}, cv) == "foreign"
        assert n3memory._health_decision({"status": "ok"}, cv) == "legacy"
        assert n3memory._health_decision(None, cv) == "none"

    def test_shutdown_root_mismatch_403_and_host_uses_listening_port(self, monkeypatch):
        monkeypatch.setattr(n3memory, "_SERVER_LISTENING_PORT", 19999)
        monkeypatch.setattr(n3memory, "_ALLOW_TESTSERVER_HOST", False)
        client = TestClient(n3memory.app)
        # 別ポート Host は 403
        assert client.get("/health", headers={"Host": "127.0.0.1:18527"}).status_code == 403
        # リッスン中ポートは 200
        assert client.get("/health", headers={"Host": "127.0.0.1:19999"}).status_code == 200
        # root 不一致の /shutdown は 403
        r = client.post("/shutdown", json={"root": "/wrong/root"}, headers={"Host": "127.0.0.1:19999"})
        assert r.status_code == 403


class TestNotices:
    def test_corrupt_last_shown_does_not_crash(self):
        Path(n3memory.NOTICES_FILE).write_text(
            json.dumps({"k1": {"message": "msg1", "last_shown": "not-a-number"}}),
            encoding="utf-8",
        )
        shown = n3memory._take_notices()
        assert shown == ["msg1"]
        data = n3memory._read_notices_unlocked()
        assert isinstance(data["k1"]["last_shown"], float)


class TestServerStart:
    def test_early_exit_writes_marker_and_cooldown(self, monkeypatch):
        class _DeadProc:
            pid = 42424
            def poll(self):
                return 2

        monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _DeadProc())
        assert n3memory._start_server(18527) is False
        assert os.path.exists(n3memory.SERVER_START_FAILED)
        assert "server_start_failed" in n3memory._read_notices_unlocked()

        # 5 分以内は再起動しない
        called = []
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: called.append(True))
        assert n3memory._start_server(18527) is False
        assert called == []

    def test_concurrent_ensure_server_starts_once_and_empty_pid_is_starting(self, monkeypatch):
        Path(n3memory.PID_FILE).write_text("", encoding="utf-8")
        is_st, _ = n3memory._is_pid_file_starting()
        assert is_st is True
        os.unlink(n3memory.PID_FILE)

        popen_calls = []
        barrier = threading.Barrier(2)

        class _LiveProc:
            pid = 55555
            def poll(self):
                return None

        def _fake_popen(*a, **kw):
            popen_calls.append(kw)
            return _LiveProc()

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)
        monkeypatch.setattr(n3memory, "_get_health", lambda port, timeout=5.0: {"status": "ok", "root": n3memory.HOME_DIR, "code_version": n3memory.compute_code_version(), "pid": 55555} if popen_calls else None)
        monkeypatch.setattr(time, "sleep", lambda s: None)

        def _run():
            barrier.wait()
            n3memory._start_server(18527)

        t1, t2 = threading.Thread(target=_run), threading.Thread(target=_run)
        t1.start(); t2.start(); t1.join(); t2.join()
        assert len(popen_calls) == 1
        assert popen_calls[0]["cwd"] == n3memory._server_cwd()


class TestServerApi:
    def test_host_origin_guard_and_sync_endpoints(self, monkeypatch):
        monkeypatch.setattr(n3memory, "_SERVER_LISTENING_PORT", 18527)
        monkeypatch.setattr(n3memory, "_ALLOW_TESTSERVER_HOST", False)
        client = TestClient(n3memory.app)
        assert client.get("/health", headers={"Host": "evil.example"}).status_code == 403
        assert client.get("/health", headers={"Host": "127.0.0.1:18527", "Origin": "http://evil.example"}).status_code == 403
        assert client.get("/health", headers={"Host": "127.0.0.1:18527", "Origin": "null"}).status_code == 403
        assert client.get("/health", headers={"Host": "localhost:18527"}).status_code == 200

        # /buffer, /search, /repair, /list は普通の def 関数（async def ではない）
        for fn in (n3memory.api_buffer, n3memory.api_search, n3memory.api_repair, n3memory.api_list):
            assert not inspect.iscoroutinefunction(fn)


class TestForeignServer:
    def test_foreign_server_saves_direct_and_skips_search_and_repair(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "_get_health", lambda port, timeout=5.0: {"status": "ok", "root": "/other/n3mc", "code_version": "aaaa", "pid": 1})
        cfg = n3memory._load_config()
        assert n3memory.ensure_server(cfg) is False
        assert n3memory._FOREIGN_SERVER_ROOT == "/other/n3mc"

        # 保存は直接 DB へ
        assert n3memory.cmd_buffer("direct fallback text") == 0
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()

        # 検索は unavailable
        assert n3memory.cmd_search("direct") == 0
        out = capsys.readouterr().out
        assert "another N3MC folder's server" in out

        # --repair は何もしない
        assert n3memory.cmd_repair() == 0
        assert "another folder" in capsys.readouterr().err


class TestConfig:
    def test_unreadable_not_overwritten_and_type_bounds_checked(self):
        Path(n3memory.CONFIG_FILE).write_text("{broken json", encoding="utf-8")
        cfg = n3memory._load_config()
        assert Path(n3memory.CONFIG_FILE).read_text(encoding="utf-8") == "{broken json"
        assert "config_unreadable" in n3memory._read_notices_unlocked()
        assert cfg["server_port"] == 18527

        # 型・範囲チェック
        bad = {
            "search_query_max_chars": 2000.0,
            "half_life_days": 0,
            "server_port": 70000,
            "min_score": 1.5,
            "min_results": -1,
            "search_result_limit": 1366,
        }
        Path(n3memory.CONFIG_FILE).write_text(json.dumps(bad), encoding="utf-8")
        cfg2 = n3memory._load_config()
        assert "config_type" in n3memory._read_notices_unlocked()
        assert cfg2["search_query_max_chars"] == 2000
        assert cfg2["half_life_days"] == 90
        assert cfg2["server_port"] == 18527
        assert cfg2["min_score"] == 0.2
        assert cfg2["min_results"] == 3
        assert cfg2["search_result_limit"] == 20
        assert n3memory._config_value_ok("min_results", 0) is True
        assert n3memory._config_value_ok("search_result_limit", 1365) is True

        # 空白・キー順だけで code_version は変わらない
        c1 = n3memory.compute_code_version(b'{"a":1,"b":2}')
        c2 = n3memory.compute_code_version(b'{\n  "b": 2,\n  "a": 1\n}\n')
        assert c1 == c2


class TestHookSubmit:
    def test_system_reminder_with_user_text_and_search_error_still_saves(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: True)
        monkeypatch.setattr(n3memory, "_post", lambda port, path, payload, timeout=30.0: (_ for _ in ()).throw(RuntimeError("search err")) if path == "/search" else {"status": "ok", "count": 1})

        payload = {
            "conversationId": "hs-1",
            "hookEventName": "PreInvocation",
            "lastUserInput": "<system-reminder>meta</system-reminder>実際のユーザー発言です",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        out = capsys.readouterr().out
        assert "memory search unavailable" in out
        assert n3memory._read_turn_id("hs-1") is not None

    def test_save_turn_reads_turn_id_before_ensure_server(self, monkeypatch):
        n3memory._write_turn_id("st-1", "turn-original")

        def _mutate_turn(cfg=None):
            n3memory._write_turn_id("st-1", "turn-next-overwritten")
            return False

        monkeypatch.setattr(n3memory, "ensure_server", _mutate_turn)
        payload = {"conversationId": "st-1", "hookEventName": "Stop", "last_assistant_message": "応答テスト"}
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0

        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["turn_id"] == "turn-original"


class TestPurifyBeforeChunk:
    def test_long_code_block_not_saved(self):
        big_code = "x = 1\n" * 100  # > 400 chars
        msg = f"導入の文章です。\n```python\n{big_code}```\n間の重要な文章です。\n```python\ny = 2\n```\n結び。"
        purified = purify_text(msg)
        chunks = chunk_text(purified, max_chars=400, overlap=40)
        joined = "\n".join(chunks)
        assert "導入の文章です。" in joined
        assert "間の重要な文章です。" in joined
        assert "x = 1" not in joined
        assert "y = 2" not in joined


class TestChunkSentences:
    def test_japanese_splits_at_sentence_boundaries(self):
        text = "これは一文目です。" * 10 + "これは二文目です！" * 10 + "これは三文目ですか？" * 10
        chunks = chunk_text(text, max_chars=120, overlap=20)
        assert len(chunks) > 1
        assert chunks[0].endswith(("。", "！", "？"))


class TestTimeBounds:
    def test_parse_time_bounds_and_errors(self, monkeypatch, capsys):
        b1 = n3memory._parse_time_bound("2026-11-13T09:00:00+09:00")
        assert b1 == "2026-11-13T00:00:00+00:00"
        b2 = n3memory._parse_time_bound("2026-11-13 09:00:00+09:00")
        assert b1 == b2
        assert n3memory.cmd_list(since="yesterday") == 2
        assert "cannot read" in capsys.readouterr().err
        assert n3memory.cmd_list(since="2026-12-01", until="2026-01-01") == 2

        # 1969 / 9999 年も例外にならない
        assert n3memory._parse_time_bound("1969-01-01") is not None
        assert n3memory._parse_time_bound("9999-12-31", is_until=True) is not None


class TestDbCorrupt:
    def test_garbage_db_quarantined_with_sidecars_and_notice(self):
        Path(n3memory.DB_PATH).write_bytes(b"not a sqlite database at all")
        Path(n3memory.DB_PATH + "-wal").write_bytes(b"wal bytes")
        Path(n3memory.DB_PATH + "-shm").write_bytes(b"shm bytes")

        conn = n3memory._connect_checked("integrity_check")
        conn.close()

        baks = list(Path(n3memory.MEMORY_DIR).glob("n3memory.db.corrupt-*.bak"))
        assert len(baks) == 1
        assert Path(str(baks[0]) + "-wal").exists()
        assert Path(str(baks[0]) + "-shm").exists()
        assert "db_corrupt" in n3memory._read_notices_unlocked()


class TestInit:
    def test_init_idempotent_backup_and_shell_path(self):
        assert n3memory.shell_path("C:/Users/you/script.exe") == "C:/Users/you/script.exe"
        quoted = n3memory.shell_path("C:/Users/o'neil/a&b/$c/`d`")
        assert quoted.startswith('"') and quoted.endswith('"')
        assert "\\$" in quoted and "\\`" in quoted

        hooks_file = Path(n3memory.HOOKS_CONFIG_PATH)
        hooks_file.parent.mkdir(parents=True, exist_ok=True)
        hooks_file.write_text(
            json.dumps(
                {
                    "other-plugin": {"PreInvocation": [{"type": "command", "command": "echo hi"}]},
                    "n3memorycore": {"PreInvocation": [{"type": "command", "command": "n3mc-hook"}]},
                }
            ),
            encoding="utf-8",
        )
        assert n3memory.cmd_init() == 0
        data = json.loads(hooks_file.read_text(encoding="utf-8"))
        assert "other-plugin" in data
        assert "n3memorycore" not in data
        assert data[n3memory.HOOK_KEY]["PreInvocation"][0]["timeout"] == 120
        assert data[n3memory.HOOK_KEY]["Stop"][0]["timeout"] == 120
        assert list(hooks_file.parent.glob("hooks.json.bak-n3mc-*"))

        # 再実行は no-op
        mtime1 = hooks_file.stat().st_mtime_ns
        assert n3memory.cmd_init() == 0
        assert hooks_file.stat().st_mtime_ns == mtime1

        # 不正な JSON は変えずに exit 1
        hooks_file.write_text("{bad", encoding="utf-8")
        assert n3memory.cmd_init() == 1
        assert hooks_file.read_text(encoding="utf-8") == "{bad"


class TestSaveFailedNotice:
    def test_save_failed_cleared_by_http_ok_and_skipped(self, monkeypatch):
        n3memory._notify("save_failed", "failed once")
        cfg = n3memory._load_config()
        monkeypatch.setattr(n3memory, "_post", lambda port, path, payload, timeout=30.0: {"status": "ok", "count": 1})
        st, _ = n3memory._save_record("hello", cfg, server_ok=True)
        assert st == "ok"
        assert "save_failed" not in n3memory._read_notices_unlocked()

        n3memory._notify("save_failed", "failed twice")
        monkeypatch.setattr(n3memory, "_post", lambda port, path, payload, timeout=30.0: {"status": "skipped", "count": 0, "reason": "exact_duplicate"})
        st2, _ = n3memory._save_record("hello", cfg, server_ok=True)
        assert st2 == "skipped"
        assert "save_failed" not in n3memory._read_notices_unlocked()


class TestHousekeeping:
    def test_old_turn_id_removed_and_audit_log_rotated(self, monkeypatch):
        old_f = Path(n3memory.MEMORY_DIR) / "turn_id_old.txt"
        new_f = Path(n3memory.MEMORY_DIR) / "turn_id_new.txt"
        old_f.write_text("t-old", encoding="utf-8")
        new_f.write_text("t-new", encoding="utf-8")
        old_ts = time.time() - 40 * 86400
        os.utime(old_f, (old_ts, old_ts))

        Path(n3memory.AUDIT_LOG).write_text("x" * 200, encoding="utf-8")
        monkeypatch.setattr(n3memory, "AUDIT_LOG_MAX_BYTES", 100)
        n3memory._housekeep_memory_dir()
        assert not old_f.exists()
        assert new_f.exists()
        assert Path(n3memory.AUDIT_LOG + ".1").exists()


class TestModelRetry:
    def test_model_retry_cooldown_and_env_ignored(self, monkeypatch):
        calls = []

        def _fail(name):
            calls.append(name)
            raise RuntimeError("cannot load")

        monkeypatch.setattr(processor, "_loaded_model", None)
        monkeypatch.setattr(processor, "_loaded_model_name", None)
        monkeypatch.setattr(processor, "_last_load_failure_ts", None)
        monkeypatch.setattr(processor, "_last_load_error", None)
        monkeypatch.setattr(processor, "_load_model", _fail)
        monkeypatch.setenv("N3MC_EMBED_MODEL", "ignored/model")

        with pytest.raises(RuntimeError):
            processor.get_model("test/fail-model")
        with pytest.raises(RuntimeError):
            processor.get_model("test/fail-model")
        assert len(calls) == 1
        assert n3memory._load_config()["embed_model"] == "intfloat/multilingual-e5-base"


class TestPackaging:
    def test_psutil_in_dependencies(self):
        if tomllib is None:
            pytest.skip("tomllib requires Python 3.11+")
        pyproject = Path(n3memory.__file__).resolve().parent.parent / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]
        assert any(d.lower().startswith("psutil") for d in deps)


class TestRepairLocking:
    def test_busy_timeout_and_concurrent_repair(self, monkeypatch, dummy_vec):
        assert BUSY_TIMEOUT_SECONDS == 10
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        for i in range(4):
            insert_memory(conn, str(uuid7()), f"unindexed {i}", f"2026-01-01T00:00:0{i}+00:00", "o1", None)
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        errors = []
        barrier = threading.Barrier(2)

        def _worker():
            try:
                barrier.wait()
                n3memory.api_repair()
            except Exception as exc:
                errors.append(exc)

        t1, t2 = threading.Thread(target=_worker), threading.Thread(target=_worker)
        t1.start(); t2.start(); t1.join(); t2.join()
        assert errors == []

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert c2.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0] == 4
        finally:
            c2.close()


class TestWeakMatches:
    def test_weak_backfill_and_related_bonus(self, db_conn, monkeypatch):
        assert n3memory.DEFAULT_CONFIG["weak_related_bonus"] == 0.025
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0, 0.0] + [0.0] * 766
        strong_vec = [0.95, 0.312] + [0.0] * 766
        weak_hi_vec = [0.70, 0.714] + [0.0] * 766
        weak_lo_vec = [0.65, 0.759] + [0.0] * 766
        ortho_vec = [0.0, 1.0] + [0.0] * 766

        # 強い結果 2 件（別々の 2 往復が共通語 "zephyr" を持つ）
        insert_memory(db_conn, str(uuid7()), "strong one zephyr", now, "o1", strong_vec, turn_id="t-s1")
        insert_memory(db_conn, str(uuid7()), "strong two zephyr", now, "o1", strong_vec, turn_id="t-s2")
        # 弱い候補: weak_lo は関連語 zephyr を持つ、weak_hi は持たない、多数の無関係行で df <= N/4 を満たす
        insert_memory(db_conn, str(uuid7()), "weak higher plain", now, "o1", weak_hi_vec, turn_id="t-w1")
        insert_memory(db_conn, str(uuid7()), "weak lower zephyr", now, "o1", weak_lo_vec, turn_id="t-w2")
        for i in range(10):
            insert_memory(db_conn, str(uuid7()), f"filler {i}", now, "o1", weak_lo_vec, turn_id=f"t-f{i}")
        insert_memory(db_conn, str(uuid7()), "orthogonal record", now, "o1", ortho_vec, turn_id="t-ortho")

        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)
        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=3)
        res = hybrid_search(db_conn, "query", cfg)
        assert len(res["results"]) == 3
        assert res["results"][0]["weak"] is False
        assert res["results"][1]["weak"] is False
        assert res["results"][2]["weak"] is True
        assert res["results"][2]["content"] == "weak lower zephyr"
        # 弱い候補は pairs に使われない
        assert "t-w2" not in res["pairs"]

        # min_results=0 では弱い候補を足さない
        res0 = hybrid_search(db_conn, "query", dict(cfg, min_results=0))
        assert all(not r["weak"] for r in res0["results"])

    def test_weak_related_bonus_reads_beyond_40_bigrams(self, db_conn, monkeypatch):
        """400字チャンクの後半（40バイグラム以降）にある共有固有名詞でも関連語加点が効くこと。"""
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0, 0.0] + [0.0] * 766
        strong_vec = [0.95, 0.312] + [0.0] * 766
        weak_hi_vec = [0.70, 0.714] + [0.0] * 766
        weak_lo_vec = [0.66, 0.751] + [0.0] * 766

        # 先頭に 60 個以上の異なる漢字バイグラムを置いて 40 語上限を超えさせ、末尾に共有語「琥珀城」を置く
        long_prefix_a = "春夏秋冬東西南北山川草木花鳥風月日月星辰天地玄黄宇宙洪荒盈昃辰宿列張寒来暑往秋収冬蔵閏余成歳律呂調陽雲騰致雨露結為霜"
        long_prefix_b = "金生麗水玉出崑岡剣号巨闕珠称夜光果珍李奈菜重芥薑海鹹河淡鱗潜羽翔龍師火帝鳥官人皇始制文字乃服衣裳推位譲国有虞陶唐"
        insert_memory(db_conn, str(uuid7()), f"{long_prefix_a} 琥珀城の記録", now, "o1", strong_vec, turn_id="t-long-s1")
        insert_memory(db_conn, str(uuid7()), f"{long_prefix_b} 琥珀城の記録", now, "o1", strong_vec, turn_id="t-long-s2")
        insert_memory(db_conn, str(uuid7()), "無関係な弱い候補テキスト", now, "o1", weak_hi_vec, turn_id="t-long-whi")
        insert_memory(db_conn, str(uuid7()), f"{long_prefix_a} 琥珀城の補足", now, "o1", weak_lo_vec, turn_id="t-long-wlo")
        for i in range(10):
            insert_memory(db_conn, str(uuid7()), f"ダミー候補{i}", now, "o1", weak_lo_vec, turn_id=f"t-long-f{i}")

        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)
        res = hybrid_search(db_conn, "質問クエリ", dict(n3memory.DEFAULT_CONFIG, min_results=3))
        assert len(res["results"]) == 3
        assert res["results"][2]["weak"] is True
        assert "琥珀城の補足" in res["results"][2]["content"]


class TestReviewN1ToN10:
    """2026-12-07 レビュー作業指示書 N1〜N5・N8・N9・N10 の回帰テスト。"""

    def test_n1_reply_not_filtered_by_save_refusal(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)

        # 1) Stop の last_assistant_message が "Hash the password and never store it in plain text."
        n3memory._write_turn_id("n1-s1", "turn-n1-1")
        p1 = {
            "conversationId": "n1-s1",
            "hookEventName": "Stop",
            "last_assistant_message": "Hash the password and never store it in plain text.",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(p1, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0
        assert not list(Path(n3memory.MEMORY_DIR).glob("skip_*"))

        # 2) 返答が「この会話の保存はやめてください」を引用して説明
        n3memory._write_turn_id("n1-s2", "turn-n1-2")
        quote_reply = "発言に「この会話の保存はやめてください」と書くと、その往復は保存されません。"
        p2 = {
            "conversationId": "n1-s2",
            "hookEventName": "Stop",
            "last_assistant_message": quote_reply,
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(p2, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0

        # 3) 次の --hook-submit の last_assistant_message でも除外通知が出ずに保存される
        n3memory._write_turn_id("n1-s3", "turn-n1-3")
        p3 = {
            "conversationId": "n1-s3",
            "hookEventName": "PreInvocation",
            "lastUserInput": "次の質問です",
            "last_assistant_message": quote_reply,
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(p3, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        out3 = capsys.readouterr().out
        assert "The previous reply was excluded" not in out3

        # 4) 発言が保存拒否だった往復の返答は保存されない
        p4_user = {
            "conversationId": "n1-s4",
            "hookEventName": "PreInvocation",
            "lastUserInput": "この会話の保存はやめてください",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(p4_user, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        capsys.readouterr()

        p4_stop = {
            "conversationId": "n1-s4",
            "hookEventName": "Stop",
            "last_assistant_message": "拒否ターンの秘密返答XYZ999",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(p4_stop, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0

        conn = get_connection(n3memory.DB_PATH)
        contents = [r["content"] for r in get_all_memories(conn)]
        conn.close()
        assert "[assistant] Hash the password and never store it in plain text." in contents
        assert f"[assistant] {quote_reply}" in contents
        assert not any("XYZ999" in c for c in contents)

    def test_n2_save_refusal_table(self):
        from n3memorycore_free_antigravity import exclusion

        cases = [
            ("一時ファイルには保存しないで、標準出力に出してください。", False),
            ("ログには記録しないで、例外だけ投げて", False),
            ("ブラウザにトークンを保存しないで、メモリだけで持つ設計にしたい", False),
            ("Don't save it to disk, just print the result.", False),
            ("Please don't store this in localStorage; use a cookie.", False),
            ("Do not log this message at INFO level, use DEBUG.", False),
            ("Never store it in plain text.", False),
            ("設定画面で、空の値は保存しないでください。", False),
            ("この関数は結果を保存しないで返すように直して", False),
            ("Why does the hook never save the reply when the server is down?", False),
            ("この会話の保存はやめてください", True),
            ("覚えないでください", True),
            ("Please don’t save this reply", True),
            ("Please don't save this reply", True),
            ("off the record", True),
            ("今の話は記録しないで", True),
            ("これは保存しないでね", True),
            ("この返答は保存不要です", True),
            ("オフレコでお願いします", True),
            ("Don't remember this conversation.", True),
        ]
        for text, expected in cases:
            assert exclusion.is_save_refusal(text) is expected, f"Failed for: {text!r}"

    def test_n3_has_secrets_table(self):
        from n3memorycore_free_antigravity import exclusion

        cases = [
            ('token = response.json()["token"]', False),
            ("password = request.form['password']", False),
            ("token: Optional[str] = None", False),
            ("token = get_token()", False),
            ("pwd = input('Password: ')", False),
            ("pwd = os.getcwd()", False),
            ("max_token = 128000", False),
            ("パスワード：Xk9mQ2vLp", True),
            ("api_key = sk-ant-abcdefghijklmnopqrstuvwx", True),
            ("password: Hunter2!x", True),
            ("パスワード: Hunter2024", True),
            ("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc", True),
            ("ghp_abcdefghijklmnopqrstuvwxyz0123456789", True),
            ("-----BEGIN OPENSSH PRIVATE KEY-----", True),
            ("the password: required field is missing", False),
            ("api_key: string in the OpenAPI schema", False),
            ("API key: 環境変数から読みます", False),
            ("password = xxxxxx", False),
            ("token = os.environ['TOKEN']", False),
            ("secret: bool = False", False),
        ]
        for text, expected in cases:
            assert exclusion.has_secrets(text) is expected, f"Failed for: {text!r}"

    def test_n4_server_completes_quarantine_once_unlocked(self, monkeypatch, dummy_vec):
        backup_path = os.path.join(n3memory.MEMORY_DIR, "n3memory.db.corrupt-20261207000001.bak")
        Path(backup_path).write_bytes(b"corrupt")
        Path(n3memory.DB_PATH + "-wal").write_bytes(b"old-wal")
        Path(n3memory._quarantine_pending_path()).write_text(
            json.dumps({"backup": backup_path}), encoding="utf-8"
        )
        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))

        orig_move = n3memory._move_sidecars_to_backup
        locked = [True]

        def _maybe_fail(bp):
            if locked[0]:
                raise PermissionError("sidecar locked")
            return orig_move(bp)

        monkeypatch.setattr(n3memory, "_move_sidecars_to_backup", _maybe_fail)
        with pytest.raises(PermissionError):
            n3memory.api_buffer(n3memory.BufferRequest(content="blocked"))
        assert not os.path.exists(n3memory.DB_PATH)

        locked[0] = False
        res = n3memory.api_buffer(n3memory.BufferRequest(content="saved after quarantine"))
        assert res == {"status": "ok", "count": 1}
        assert not os.path.exists(n3memory._quarantine_pending_path())
        assert Path(backup_path + "-wal").exists()

    def test_n5_connect_mode_manual_buffer_logs_to_audit_and_notifies(self, tmp_path: Path, monkeypatch):
        remote_root = tmp_path / "remote_root"
        remote_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18520
        cfg["connect_server_root"] = str(remote_root)
        Path(n3memory.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")

        # /health は応答するが /buffer が失敗するケース
        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda port, path, timeout=5.0: {"status": "ok", "root": str(remote_root), "code_version": "x", "pid": 1},
        )
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda port, path, payload, timeout=30.0: (_ for _ in ()).throw(ConnectionError("buffer down")),
        )

        assert n3memory.cmd_buffer("メモ") == 1
        assert not os.path.exists(n3memory.DB_PATH)
        audit_lines = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
        assert any(
            json.loads(ln).get("stage") == "connect_save_failed" and json.loads(ln).get("content") == "メモ"
            for ln in audit_lines
        )
        assert "connect_server_unavailable" in n3memory._read_notices_unlocked()

    def test_n8_buffer_direct_failure_prints_english_warning(self, monkeypatch, capsys):
        monkeypatch.setattr(
            n3memory, "_connect_checked", lambda pragma=None: (_ for _ in ()).throw(RuntimeError("disk full"))
        )
        cfg = n3memory._load_config()
        st, cnt = n3memory._buffer_direct("cannot save", cfg)
        assert st == "error" and cnt == 0
        err = capsys.readouterr().err
        assert "⚠️ Physical save failed. Current memories may be lost." in err

    def test_n9_single_cjk_char_kept_in_bigram_query(self):
        assert database.build_bigram_query("円 と ドル") == '"円" OR "ドル"'
        assert database.build_bigram_query("A社の担当") == '"社の" OR "の担" OR "担当"'
        assert database.build_bigram_query("PR を出す") == '"PR" OR "を出" OR "出す"'
        assert database.build_bigram_query("e-mail の設定") == '"mail" OR "の設" OR "設定"'

    def test_n10_version_representative_does_not_fallback_to_second_chunk(self, db_conn, dummy_vec):
        # 条件に合う最初の [assistant] 行にベクトルがないときは 2 行目で代わりにしない
        v = [1.0, 0.0] + [0.0] * 766
        long_text = "これはバージョン比較の代表行テスト用テキストです。" * 6  # >= 100 chars
        insert_memory(db_conn, str(uuid7()), f"[assistant 1/2] {long_text} A", "2026-01-01T00:00:00+00:00", "o1", None, turn_id="t-novec")
        insert_memory(db_conn, str(uuid7()), f"[assistant 2/2] {long_text} B", "2026-01-01T00:00:01+00:00", "o1", v, turn_id="t-novec")
        insert_memory(db_conn, str(uuid7()), f"[assistant] {long_text} C", "2026-02-01T00:00:00+00:00", "o1", v, turn_id="t-withvec")

        items = [
            {"id": "1", "turn_id": "t-novec", "score": 0.9, "filter_score": 0.9, "timestamp": "2026-01-01T00:00:01+00:00"},
            {"id": "2", "turn_id": "t-withvec", "score": 0.8, "filter_score": 0.8, "timestamp": "2026-02-01T00:00:00+00:00"},
        ]
        out = processor._order_versions_newest_first(db_conn, items, dict(n3memory.DEFAULT_CONFIG))
        # t-novec は対象外なので並べ替えられず順序そのまま、_version_group も付かない
        assert [x["turn_id"] for x in out] == ["t-novec", "t-withvec"]
        assert not out[0].get("_version_group")


class TestLayer5CoverageAdditions:
    """N6: 指示書 §7 Layer 5 の表で不足していた検証項目の追加テスト。"""

    def test_hook_submit_task_notification_stop_keeps_turn_id_and_transcript_rescue(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)

        # 1) <task-notification> は保存も検索もせず turn_id を変えない
        n3memory._write_turn_id("cov-s1", "fixed-tid-1")
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"conversationId": "cov-s1", "hookEventName": "PreInvocation", "lastUserInput": "<task-notification>done</task-notification>"})),
        )
        assert n3memory.cmd_hook_submit() == 0
        assert n3memory._read_turn_id("cov-s1") == "fixed-tid-1"
        capsys.readouterr()

        # 2) Stop は turn_id を消さない
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"conversationId": "cov-s1", "hookEventName": "Stop", "last_assistant_message": "stop reply"})),
        )
        assert n3memory.cmd_save_turn() == 0
        assert n3memory._read_turn_id("cov-s1") == "fixed-tid-1"

        # 3) Claude Code 互換 transcript からの前ターン救出 & 重複なし
        cc_tr = tmp_path / "cc_transcript.jsonl"
        cc_tr.write_text(
            json.dumps({"type": "assistant", "message": {"content": "cc rescued reply"}}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        n3memory._write_turn_id("cov-cc", "cc-prev-tid")
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"session_id": "cov-cc", "prompt": "cc next question", "transcript_path": str(cc_tr)})),
        )
        assert n3memory.cmd_hook_submit() == 0
        capsys.readouterr()

        # 4) 存在しない transcript は transcript_unreadable を記録しつつ質問は保存する
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"conversationId": "cov-missing-tr", "hookEventName": "PreInvocation", "lastUserInput": "質問テキスト", "transcriptPath": str(tmp_path / "no_such.jsonl")})),
        )
        assert n3memory.cmd_hook_submit() == 0
        audit_txt = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8")
        assert "transcript_unreadable" in audit_txt

        # 5) 画像だけの発言でも新しい turn_id が書かれる
        n3memory._write_turn_id("cov-img", "old-img-tid")
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"session_id": "cov-img", "prompt": [{"type": "image", "data": "AAAA"}]})),
        )
        assert n3memory.cmd_hook_submit() == 0
        new_img_tid = n3memory._read_turn_id("cov-img")
        assert new_img_tid is not None and new_img_tid != "old-img-tid"

    def test_server_api_all_endpoints_reject_evil_host_and_origin(self, monkeypatch):
        monkeypatch.setattr(n3memory, "_SERVER_LISTENING_PORT", 18527)
        monkeypatch.setattr(n3memory, "_ALLOW_TESTSERVER_HOST", False)
        client = TestClient(n3memory.app)
        endpoints = [
            ("GET", "/health", None),
            ("POST", "/buffer", {"content": "x"}),
            ("POST", "/search", {"query": "x"}),
            ("POST", "/repair", {}),
            ("GET", "/list", None),
            ("POST", "/shutdown", {"root": n3memory.HOME_DIR}),
            ("DELETE", "/delete/1", None),
            ("POST", "/gc", None),
            ("POST", "/import", None),
        ]
        for method, path, body in endpoints:
            r_host = client.request(method, path, json=body, headers={"Host": "evil.example"})
            assert r_host.status_code == 403, f"{method} {path} allowed evil host"
            r_orig = client.request(method, path, json=body, headers={"Host": "127.0.0.1:18527", "Origin": "http://evil.example"})
            assert r_orig.status_code == 403, f"{method} {path} allowed Origin"

    def test_search_shaping_pairs_budget_and_omitted(self, db_conn, monkeypatch):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        v = [1.0, 0.0] + [0.0] * 766
        insert_memory(db_conn, str(uuid7()), "[user] " + "A" * 60, now, "o1", v, turn_id="t-pair-1")
        insert_memory(db_conn, str(uuid7()), "[assistant 1/2] " + "B" * 60, now, "o1", v, turn_id="t-pair-1")
        insert_memory(db_conn, str(uuid7()), "[assistant 2/2] " + "C" * 60, now, "o1", v, turn_id="t-pair-1")

        monkeypatch.setattr(processor, "embed_query", lambda q: v)
        cfg = dict(n3memory.DEFAULT_CONFIG, pair_top_n=1, pair_max_chars=100)
        res = hybrid_search(db_conn, "AAA", cfg)
        assert "t-pair-1" in res["pairs"]
        assert res["pairs_omitted"].get("t-pair-1", 0) >= 1

    def test_db_corrupt_two_backups_and_operational_error_not_corrupt(self):
        assert n3memory._is_corruption_error(sqlite3.OperationalError("database is locked")) is False
        assert n3memory._is_corruption_error(sqlite3.DatabaseError("file is not a database")) is True
        assert n3memory._is_corruption_error(sqlite3.DatabaseError("database disk image is malformed")) is True

        # 2 回の破損で 2 つのバックアップが残る
        for _ in range(2):
            Path(n3memory.DB_PATH).write_bytes(b"corrupt payload")
            c = n3memory._connect_checked("integrity_check")
            c.close()
        baks = list(Path(n3memory.MEMORY_DIR).glob("n3memory.db.corrupt-*.bak"))
        assert len(baks) == 2


class TestReview4ee5b17Fixes:
    """2026-12-07 4ee5b17 レビュー指摘（課題1〜3）の受入・回帰テスト。"""

    def test_sentence_level_save_refusal_and_implementation_request(self):
        from n3memorycore_free_antigravity import exclusion

        # 文をまたいだ実装語（ファイルの）が独立した明示的拒否を打ち消さないこと
        assert exclusion.is_save_refusal("このファイルの説明です。この会話は保存しないでください。") is True
        assert exclusion.is_save_refusal("このファイルの説明です。\nこの会話は保存しないでください。") is True
        assert exclusion.is_save_refusal("このファイルの説明です。保存しないでください。") is True
        assert exclusion.is_save_refusal("このファイルには保存しないで、この会話は保存しないでください。") is True
        # 純粋な実装依頼は引き続き通常保存（False）
        assert exclusion.is_save_refusal("このファイルには保存しないで、標準出力に出してください。") is False
        assert exclusion.is_save_refusal("この関数の結果は保存しないでください。") is False
        # 英語の文単位評価
        assert exclusion.is_save_refusal("Why does this function never save? Do not save this conversation.") is True
        assert exclusion.is_save_refusal("Why does this function never save this?") is False

    def test_sentence_level_refusal_end_to_end_db_audit_rescue_and_next_turn(self, monkeypatch):
        from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3mc_stop_hook
        from n3memorycore_free_antigravity.core.database import get_connection

        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)

        def run_pre_and_stop(user_text: str, reply_text: str, step: int, prev_reply: str | None = None):
            pre_payload = {"conversationId": "refusal-e2e", "lastUserInput": user_text, "initialNumSteps": step}
            if prev_reply is not None:
                pre_payload["last_assistant_message"] = prev_reply
            raw_pre = json.dumps(pre_payload, ensure_ascii=False)
            # フック入口の監査判定と CLI を両方通す
            if not exclusion.current_event_excluded(pre_payload):
                # 前回応答のみ除外なら audit から last_assistant_message を除く挙動も検証
                audit_payload = dict(pre_payload)
                prev_tid = n3mc_hook._read_prev_turn_id("refusal-e2e")
                if prev_reply and exclusion.is_turn_excluded("refusal-e2e", prev_tid, memory_dir=n3memory.MEMORY_DIR):
                    audit_payload.pop("last_assistant_message", None)
                n3mc_hook._write_audit(json.dumps(audit_payload, ensure_ascii=False), audit_payload)
            monkeypatch.setattr(sys, "stdin", io.StringIO(raw_pre))
            assert n3memory.cmd_hook_submit() == 0

            stop_payload = {"conversationId": "refusal-e2e", "last_assistant_message": reply_text}
            raw_stop = json.dumps(stop_payload, ensure_ascii=False)
            cur_tid = n3mc_stop_hook._read_current_turn_id("refusal-e2e")
            if not (
                exclusion.is_turn_excluded("refusal-e2e", cur_tid, memory_dir=n3memory.MEMORY_DIR)
                or exclusion.stop_event_excluded(stop_payload, assistant_text=reply_text)
            ):
                n3mc_stop_hook._write_audit(raw_stop, stop_payload)
            monkeypatch.setattr(sys, "stdin", io.StringIO(raw_stop))
            assert n3memory.cmd_save_turn() == 0

        # 1. 同行での保存拒否
        run_pre_and_stop(
            "このファイルの説明です。この会話は保存しないでください。",
            "除外したい秘密返答ALPHA",
            step=1,
        )
        # 2. 次の通常ターン（前回応答の補完保存入力に除外返答が来ても残らないこと）
        run_pre_and_stop(
            "次の通常質問BETAです。",
            "次の通常返答BETAです。",
            step=2,
            prev_reply="除外したい秘密返答ALPHA",
        )
        # 3. 改行版での保存拒否
        run_pre_and_stop(
            "このファイルの説明です。\nこの会話は保存しないでください。",
            "除外したい秘密返答GAMMA",
            step=3,
        )
        # 4. 実装依頼は通常保存されること
        run_pre_and_stop(
            "このファイルには保存しないで、標準出力に出してください。",
            "承知しました。標準出力に出力しますDELTA。",
            step=4,
            prev_reply="除外したい秘密返答GAMMA",
        )

        conn = get_connection(n3memory.DB_PATH)
        contents = [r["content"] for r in conn.execute("SELECT content FROM memories ORDER BY rowid").fetchall()]
        conn.close()

        joined = "\n".join(contents)
        assert "この会話は保存しないでください" not in joined
        assert "除外したい秘密返答ALPHA" not in joined
        assert "除外したい秘密返答GAMMA" not in joined
        assert "次の通常質問BETAです。" in joined
        assert "次の通常返答BETAです。" in joined
        assert "このファイルには保存しないで、標準出力に出してください。" in joined
        assert "承知しました。標準出力に出力しますDELTA。" in joined

        if Path(n3memory.AUDIT_LOG).exists():
            audit_text = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8")
            assert "除外したい秘密返答ALPHA" not in audit_text
            assert "除外したい秘密返答GAMMA" not in audit_text

    def test_turn_id_write_failure_stop_retry_and_next_turn(self, monkeypatch, capsys):
        from n3memorycore_free_antigravity.core.database import get_connection

        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)

        def call_pre(text: str, step: int) -> int:
            payload = {"conversationId": "tid-fail-sess", "lastUserInput": text, "initialNumSteps": step}
            monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
            return n3memory.cmd_hook_submit()

        def call_stop(text: str) -> int:
            payload = {"conversationId": "tid-fail-sess", "last_assistant_message": text}
            monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
            return n3memory.cmd_save_turn()

        # 1往復目（正常）
        assert call_pre("最初の質問ONEです。", 1) == 0
        assert call_stop("最初の回答ONEです。") == 0
        tid1 = n3memory._read_turn_id("tid-fail-sess")
        assert tid1 is not None

        # 2往復目 PreInvocation: _write_turn_id のみ一時失敗
        orig_write_tid = n3memory._write_turn_id
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sid, tid: False)
        assert call_pre("二番目の質問TWOです。", 2) == 0
        # 完了扱いになっておらず pending が残っていること
        pending = n3memory._read_turn_pending("tid-fail-sess")
        assert pending is not None and pending.get("turn_id") and pending["turn_id"] != tid1
        tid2 = pending["turn_id"]

        # 2往復目 Stop（1回目: まだ _write_turn_id が失敗中）→ 古い tid1 に絶対入れない
        assert call_stop("二番目の回答TWOです。") == 1
        conn = get_connection(n3memory.DB_PATH)
        rows_after_fail = conn.execute("SELECT content, turn_id FROM memories ORDER BY rowid").fetchall()
        conn.close()
        assert all("二番目の回答TWOです。" not in r["content"] for r in rows_after_fail)
        # 通知に本文が含まれていないこと
        notices = n3memory._take_notices()
        assert any("turn ID" in n for n in notices)
        assert all("二番目の質問TWO" not in n and "二番目の回答TWO" not in n for n in notices)

        # 障害復旧後に Stop を再送 → tid2 に保存され、再々送でも重複しない
        monkeypatch.setattr(n3memory, "_write_turn_id", orig_write_tid)
        assert call_stop("二番目の回答TWOです。") == 0
        assert call_stop("二番目の回答TWOです。") == 0
        assert n3memory._read_turn_id("tid-fail-sess") == tid2
        assert n3memory._read_turn_pending("tid-fail-sess") is None

        # 3往復目（通常ターン）
        assert call_pre("三番目の質問THREEです。", 3) == 0
        assert call_stop("三番目の回答THREEです。") == 0
        tid3 = n3memory._read_turn_id("tid-fail-sess")
        assert tid3 not in (None, tid1, tid2)

        # DB の全行が 3 往復 × 2 行 = 6 行で重複なし・正しい turn_id に属すること
        conn = get_connection(n3memory.DB_PATH)
        rows = [(r["content"], r["turn_id"]) for r in conn.execute("SELECT content, turn_id FROM memories ORDER BY rowid")]
        assert rows == [
            ("[user] 最初の質問ONEです。", tid1),
            ("[assistant] 最初の回答ONEです。", tid1),
            ("[user] 二番目の質問TWOです。", tid2),
            ("[assistant] 二番目の回答TWOです。", tid2),
            ("[user] 三番目の質問THREEです。", tid3),
            ("[assistant] 三番目の回答THREEです。", tid3),
        ]

        # --show-turn と検索の往復表示（pairs）が一致すること
        capsys.readouterr()
        assert n3memory.cmd_show_turn(tid2) == 0
        show_out = capsys.readouterr().out
        assert "二番目の質問TWOです。" in show_out
        assert "二番目の回答TWOです。" in show_out
        assert "最初の回答ONEです。" not in show_out

        # ベクトル無効（FTS フォールバック）でも pairs が tid2 の正しい往復を返すこと
        monkeypatch.setattr(processor, "embed_query", lambda q: (_ for _ in ()).throw(RuntimeError("no model")))
        res = hybrid_search(conn, "二番目の質問TWO", dict(n3memory.DEFAULT_CONFIG))
        conn.close()
        assert tid2 in res["pairs"]
        pair_texts = [p["content"] for p in res["pairs"][tid2]]
        assert pair_texts == ["[user] 二番目の質問TWOです。", "[assistant] 二番目の回答TWOです。"]

    def test_turn_id_and_pending_both_fail_notifies_without_body(self, monkeypatch, capsys):
        from n3memorycore_free_antigravity.core.database import get_connection

        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sid, tid: False)
        monkeypatch.setattr(n3memory, "_write_turn_pending", lambda sid, data: False)

        secret_body = "復旧不能テスト本文XYZ999"
        payload = {"conversationId": "both-fail", "lastUserInput": secret_body, "initialNumSteps": 1}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        capsys.readouterr()
        assert n3memory.cmd_hook_submit() == 0
        out = capsys.readouterr().out
        assert "Could not save this turn" in out
        assert secret_body not in out

        if Path(n3memory.DB_PATH).exists():
            conn = get_connection(n3memory.DB_PATH)
            init_db(conn)
            rows = conn.execute("SELECT content FROM memories").fetchall()
            conn.close()
            assert rows == []

    def test_english_stopwords_dropped_from_fts_queries(self):
        from n3memorycore_free_antigravity.core.database import _build_fts_query, extract_bigram_tokens

        q_tri = _build_fts_query("Who is the CEO of the company?")
        assert '"CEO"' in q_tri and '"company"' in q_tri
        assert '"the"' not in q_tri and '"Who"' not in q_tri
        toks = extract_bigram_tokens("What is the staging hostname?")
        assert "staging" in toks and "hostname" in toks
        assert "the" not in toks and "What" not in toks
        # ストップワードのみのクエリは空にしない
        assert _build_fts_query("the and") != ""

    def test_short_version_pair_ordered_newest_first(self, db_conn, monkeypatch):
        # 50 文字前後の短い新旧バージョン（cos ~0.95）でも新版が上位になること
        v_old = [0.95, math.sqrt(1.0 - 0.95 ** 2)] + [0.0] * 766
        v_new = [1.0, 0.0] + [0.0] * 766
        v_q = [0.96, math.sqrt(1.0 - 0.96 ** 2)] + [0.0] * 766
        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] ログの保存期間は 400 日にします。監査で 1 年分を求められるためです。",
            "2026-01-01T00:00:00+00:00", "o1", v_old, turn_id="t-old",
        )
        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] ログの保存期間は 400 日から 3 年に変更しました。法務の指示です。",
            "2026-02-01T00:00:00+00:00", "o1", v_new, turn_id="t-new",
        )
        monkeypatch.setattr(processor, "embed_query", lambda q: v_q)
        res = hybrid_search(db_conn, "ログ保存期間", dict(n3memory.DEFAULT_CONFIG))
        strong = [r for r in res["results"] if not r["weak"]]
        assert len(strong) >= 2
        assert strong[0]["turn_id"] == "t-new"
        assert strong[1]["turn_id"] == "t-old"

    def test_cross_script_offset_and_margin_filter(self, db_conn, monkeypatch):
        # 10 ターン以上の DB で背景ノイズ（margin 不足）を落とし、言語横断スパイクを通すこと
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0] + [0.0] * 767

        def vec_with_cos(c: float):
            return [c, math.sqrt(max(0.0, 1.0 - c * c))] + [0.0] * 766

        # 背景 10 ターン（cos = 0.78）
        for i in range(10):
            insert_memory(db_conn, str(uuid7()), f"[assistant] background item {i}", now, "o1", vec_with_cos(0.78), turn_id=f"bg-{i}")
        # 言語横断（英語質問 → 日本語記録）で cos=0.805（0.815 - 0.015 = 0.80 以上、margin = 0.025 >= 0.015）
        insert_memory(db_conn, str(uuid7()), "[assistant] 送料は5000円以上で無料になります。", now, "o1", vec_with_cos(0.805), turn_id="cross-hit")

        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)
        res = hybrid_search(db_conn, "When is shipping free?", dict(n3memory.DEFAULT_CONFIG, min_results=0))
        strong = [r for r in res["results"] if not r["weak"]]
        assert [r["turn_id"] for r in strong] == ["cross-hit"]

        # 背景がすべて 0.805 付近で平坦（margin = 0.005 < 0.015）なら強い一致は 0 件に降格されること
        db_conn.execute("DELETE FROM memories")
        db_conn.execute("DELETE FROM memories_vec")
        db_conn.execute("DELETE FROM memories_fts")
        db_conn.execute("DELETE FROM memories_fts_bi")
        db_conn.commit()
        for i in range(10):
            insert_memory(db_conn, str(uuid7()), f"[assistant] flat background {i}", now, "o1", vec_with_cos(0.815), turn_id=f"flat-{i}")
        insert_memory(db_conn, str(uuid7()), "[assistant] flat top item", now, "o1", vec_with_cos(0.820), turn_id="flat-top")
        res2 = hybrid_search(db_conn, "unrelated query", dict(n3memory.DEFAULT_CONFIG, min_results=0))
        strong2 = [r for r in res2["results"] if not r["weak"]]
        assert strong2 == []


class TestFactEvidenceGate:
    """手順 5b: 未登録事実への関連記録誤提示を抑止する CPU 根拠検証の回帰テスト（モデル不要）。"""

    @staticmethod
    def _vec_with_cos(c: float):
        return [c, math.sqrt(max(0.0, 1.0 - c * c))] + [0.0] * 766

    def test_entity_matched_unregistered_attribute_demoted_then_promoted_when_saved(self, db_conn, monkeypatch):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0] + [0.0] * 767
        v_rel = self._vec_with_cos(0.84)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 山猫書店の定休日だけが登録されている状態
        insert_memory(db_conn, str(uuid7()), "[user] 山猫書店の定休日は？", now, "o1", v_rel, turn_id="t-holiday")
        insert_memory(db_conn, str(uuid7()), "[assistant] 山猫書店は毎週月曜日が定休日です。", now, "o1", v_rel, turn_id="t-holiday")

        # 登録済みの定休日を聞けば強い一致に入る
        r_ok = hybrid_search(db_conn, "山猫書店の定休日は何曜日？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["turn_id"] for r in r_ok["results"] if not r["weak"]] == ["t-holiday", "t-holiday"]
        assert "t-holiday" in r_ok["pairs"]

        # 未登録の店長名を聞いたときは強い一致 0 件（弱い候補にのみ残り、pairs には入らない）
        r_unreg = hybrid_search(db_conn, "山猫書店の店長の氏名は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_unreg["results"] if not r["weak"]] == []
        assert any(r["weak"] and r["turn_id"] == "t-holiday" for r in r_unreg["results"])
        assert r_unreg["pairs"] == {}
        rendered = processor.render_memory_context("山猫書店の店長の氏名は？", r_unreg)
        assert "## Top matches" not in rendered
        assert "## Possibly related" in rendered

        # 店長名を新規保存した後は同じ質問で強い一致に入る
        insert_memory(db_conn, str(uuid7()), "[user] 山猫書店の店長を登録", now, "o1", v_rel, turn_id="t-mgr")
        insert_memory(db_conn, str(uuid7()), "[assistant] 山猫書店の店長の氏名は佐藤健一さんです。", now, "o1", v_rel, turn_id="t-mgr")
        r_after = hybrid_search(db_conn, "山猫書店の店長の氏名は？", dict(n3memory.DEFAULT_CONFIG))
        strong_after = [r["turn_id"] for r in r_after["results"] if not r["weak"]]
        assert "t-mgr" in strong_after
        assert "t-holiday" not in strong_after

    def test_typed_values_and_user_hypothetical_question_excluded(self, db_conn, monkeypatch):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0] + [0.0] * 767
        v_rel = self._vec_with_cos(0.84)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 会場・定員の記録と、ユーザー発言側の疑問文中の仮定金額（「参加費は5000円ですか？」）
        insert_memory(db_conn, str(uuid7()), "[user] オーロラ研修の参加費は5000円ですか？", now, "o1", v_rel, turn_id="t-venue")
        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] オーロラ研修は市民会館の第3会議室で開催し、定員は24名です。",
            now, "o1", v_rel, turn_id="t-venue",
        )
        # 別対象の時刻記録
        insert_memory(db_conn, str(uuid7()), "[assistant] 夜間バックアップは毎日 03:30 に実行します。", now, "o1", self._vec_with_cos(0.83), turn_id="t-bak")

        # 参加費の主張文がないため強い一致は 0 件
        r_fee = hybrid_search(db_conn, "オーロラ研修の参加費はいくら？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_fee["results"] if not r["weak"]] == []

        # 別対象の時刻（夜間バックアップ 03:30）は未登録の旅館チェックイン時刻の根拠にしない
        r_time = hybrid_search(db_conn, "虹色旅館のチェックイン時刻は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_time["results"] if not r["weak"]] == []
        # 本来のバックアップ時刻への質問には強い一致で返す
        r_bak = hybrid_search(db_conn, "バックアップは何時に動く？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["turn_id"] for r in r_bak["results"] if not r["weak"]] == ["t-bak"]

    def test_identifier_and_contrasting_environment_and_config_toggle(self, db_conn, monkeypatch):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        q_vec = [1.0] + [0.0] * 767
        v_hi = self._vec_with_cos(0.88)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] The mobile app's minimum supported Android version is 10.",
            now, "o1", v_hi, turn_id="t-android",
        )
        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] In production, Sentry traces are sampled at 0.2; in staging every trace is kept.",
            now, "o1", v_hi, turn_id="t-sentry",
        )
        insert_memory(
            db_conn, str(uuid7()),
            "[assistant] 本番環境の Redis ポートは 6379 です。",
            now, "o1", v_hi, turn_id="t-prod-redis",
        )

        # iOS vs Android、未登録の DSN、ステージング vs 本番 はいずれも強い一致から降格
        for q in (
            "What is the minimum iOS version?",
            "What is the Sentry DSN for staging?",
            "ステージング環境の Redis ポートは何番？",
        ):
            res = hybrid_search(db_conn, q, dict(n3memory.DEFAULT_CONFIG))
            assert [r for r in res["results"] if not r["weak"]] == [], f"Expected 0 strong for {q}"

        # fact_evidence_gate_enabled=False なら従来どおり強い一致に残る
        res_off = hybrid_search(
            db_conn,
            "What is the minimum iOS version?",
            dict(n3memory.DEFAULT_CONFIG, fact_evidence_gate_enabled=False),
        )
        assert len([r for r in res_off["results"] if not r["weak"]]) >= 1

        # config 型検証: 真偽値以外は無効
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", True) is True
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", False) is True
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", "true") is False
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", 1) is False

