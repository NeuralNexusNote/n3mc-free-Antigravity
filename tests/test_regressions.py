"""Layer 5: 回帰テスト（§7 test_regressions.py、モデル不要）."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import (
    BUSY_TIMEOUT_SECONDS,
    EMBED_DIM,
    count_memories,
    get_all_memories,
    get_connection,
    init_db,
    insert_memory,
    search_fts,
    search_vector,
)
from tests.conftest import fake_embed


def _basis(idx: int) -> list[float]:
    v = [0.0] * EMBED_DIM
    v[idx] = 1.0
    return v


class TestFtsQuoting:
    def test_symbols_and_operators_do_not_raise(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "架空の惑星「アルファ9」の気温設定", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert search_fts(db_conn, r'C:\Users\test #tag = @a * $b % AND OR NOT "q" \x00') == []
        hits = search_fts(db_conn, "「アルファ9」の気温は？")
        assert len(hits) == 1 and hits[0]["id"] == "id1"


class TestFtsIndexWords:
    def test_n3mc_words_not_indexed(self, db_conn, dummy_vec):
        samples = [
            "[user] 今日の天気は晴れでした",
            "[claude] 晴れの日は散歩がおすすめです",
            "[user] ログの調べ方を教えて",
            "[claude] 次のコマンドを実行します\n[code omitted]",
            "[user] 設定ファイルの場所は?",
            "[claude] 設定は ~/.n3mc-free-antigravity/config.json にあります",
            "[user] ブラウザの拡張を作りたい",
            "[claude] 白梅の記憶の設定です",
        ]
        for i, txt in enumerate(samples):
            insert_memory(db_conn, f"id{i}", txt, f"2026-01-01T00:00:0{i}+00:00", "own1", dummy_vec)
        assert search_fts(db_conn, "code") == []
        assert search_fts(db_conn, "omitted") == []
        assert search_fts(db_conn, "user") == []


class TestVectorFilter:
    def test_since_returns_in_range_and_exact_fallback(self, db_conn, monkeypatch):
        insert_memory(db_conn, "old", "old rec", "2025-01-01T00:00:00+00:00", "own1", _basis(0))
        insert_memory(db_conn, "new", "new rec", "2026-06-01T00:00:00+00:00", "own1", _basis(0))
        hits = search_vector(db_conn, _basis(0), limit=1, since="2026-01-01T00:00:00+00:00")
        assert [h["id"] for h in hits] == ["new"]


class TestNoSimilarityDedup:
    def test_similar_chunks_all_saved(self, db_conn):
        v = _basis(0)
        insert_memory(db_conn, "id1", "設定項目1: 値A", "2026-01-01T00:00:00+00:00", "own1", v, turn_id="t1")
        insert_memory(db_conn, "id2", "設定項目2: 値A", "2026-01-01T00:00:01+00:00", "own1", v, turn_id="t1")
        assert count_memories(db_conn) == 2


class TestSearchShaping:
    def test_vector_floor_version_order_and_400_day_record(self, db_conn, monkeypatch):
        q_vec = _basis(0)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(days=400)).isoformat()
        insert_memory(db_conn, "old1", "400日前の重要な決定", old_ts, "own1", q_vec, session_id="other")
        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=0)
        res = processor.hybrid_search(db_conn, "重要な決定", cfg, session_id="cur")
        assert len(res["results"]) == 1 and res["results"][0]["id"] == "old1"


class TestRender:
    def test_render_weak_and_notices(self):
        data = {
            "results": [
                {
                    "id": "w1",
                    "content": "weak text",
                    "score": 0.25,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "turn_id": "t1",
                    "weak": True,
                    "agent_name": "antigravity",
                }
            ],
            "pairs": {},
            "pairs_omitted": {},
        }
        md = processor.render_memory_context("query", data, notices=["sample notice"])
        assert "> ⚠️ N3MC notice: sample notice" in md
        assert processor.NO_RESULTS in md
        assert "## Possibly related (weak matches — may be unrelated)" in md
        assert "## [1] score=" in md


class TestNoContextFile:
    def test_retire_removes_own_import_with_bom_and_crlf(self, tmp_path: Path):
        proj = tmp_path / "proj"
        claude_md = proj / ".claude" / "CLAUDE.md"
        claude_md.parent.mkdir(parents=True, exist_ok=True)
        content = f"\ufeff@{n3memory.CONTEXT_FILE}\r\n@../.memory/memory_context.md\r\nkeep line\r\n"
        claude_md.write_bytes(content.encode("utf-8"))
        Path(n3memory.CONTEXT_FILE).write_text("old", encoding="utf-8")

        n3memory._retire_memory_context(str(proj))
        updated = claude_md.read_bytes().decode("utf-8")
        assert updated.startswith("\ufeff")
        assert "\r\n" in updated
        assert n3memory.CONTEXT_FILE not in updated
        assert "@../.memory/memory_context.md" in updated
        assert not Path(n3memory.CONTEXT_FILE).exists()


class TestBehaviorMd:
    def test_known_hashes_and_hand_edited_notice(self, tmp_path: Path, monkeypatch):
        assert {"ade0a59b94f59f9a", "34ed39efe5a3833d", "5af3c015c06c62c1"}.issubset(
            n3memory._KNOWN_BEHAVIOR_MD_HASHES
        )
        proj = tmp_path / "bproj"
        bfile = proj / ".agents" / "rules" / "n3mc-behavior.md"
        bfile.parent.mkdir(parents=True, exist_ok=True)
        bfile.write_text("# hand edited\n", encoding="utf-8")
        n3memory._ensure_behavior_md(str(proj))
        assert bfile.read_text(encoding="utf-8") == "# hand edited\n"
        assert any(k.startswith("behavior_md_edited:") for k in n3memory._read_notices_unlocked())

        # 先頭行が現行マーカーになれば通知が消える
        bfile.write_text(f"\ufeff{n3memory._BEHAVIOR_MD_MARKER}\n# merged\n", encoding="utf-8")
        n3memory._ensure_behavior_md(str(proj))
        assert not any(k.startswith("behavior_md_edited:") for k in n3memory._read_notices_unlocked())


class TestServerDecision:
    def test_health_decision_cases(self):
        ver = n3memory.compute_code_version()
        assert n3memory._health_decision(None, ver) == "none"
        assert n3memory._health_decision({"status": "ok"}, ver) == "legacy"
        assert n3memory._health_decision({"root": "/other/dir", "code_version": ver}, ver) == "foreign"
        assert n3memory._health_decision({"root": n3memory.HOME_DIR, "code_version": "0000"}, ver) == "stale"
        assert n3memory._health_decision({"root": n3memory.HOME_DIR, "code_version": ver}, ver) == "ok"


class TestNotices:
    def test_damaged_last_shown_does_not_raise(self):
        Path(n3memory.NOTICES_FILE).write_text(
            json.dumps({"k1": {"message": "msg1", "last_shown": "broken"}}),
            encoding="utf-8",
        )
        shown = n3memory._take_notices()
        assert shown == ["msg1"]
        saved = json.loads(Path(n3memory.NOTICES_FILE).read_text(encoding="utf-8"))
        assert isinstance(saved["k1"]["last_shown"], float)

    def test_cmd_search_does_not_show_notice_cleared_by_ensure_server(self, monkeypatch, capsys):
        n3memory._notify("server_start_failed", "old start failure")
        capsys.readouterr()

        def fake_ensure(cfg):
            n3memory._clear_notice("server_start_failed")
            return True

        monkeypatch.setattr(n3memory, "ensure_server", fake_ensure)
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda url, body=None, timeout=30.0: {"results": [], "pairs": {}, "pairs_omitted": {}},
        )
        assert n3memory.cmd_search("hello") == 0
        out = capsys.readouterr().out
        assert "old start failure" not in out


class TestServerStart:
    def test_early_exit_emits_server_start_failed_and_cooldown(self, monkeypatch):
        class _DeadProc:
            pid = 99999

            def poll(self):
                return 1

        calls = []
        monkeypatch.setattr(n3memory.subprocess, "Popen", lambda *a, **kw: (calls.append(kw), _DeadProc())[1])
        assert n3memory._start_server(18527, "abc") is False
        assert "server_start_failed" in n3memory._read_notices_unlocked()
        assert Path(n3memory.SERVER_START_FAILED).is_file()
        assert len(calls) == 1
        # クールダウン中は Popen を呼ばない
        assert n3memory._start_server(18527, "abc") is False
        assert len(calls) == 1


class TestServerApi:
    def test_host_and_origin_403_and_plain_def_endpoints(self, monkeypatch):
        assert not inspect.iscoroutinefunction(n3memory.api_buffer)
        assert not inspect.iscoroutinefunction(n3memory.api_search)
        assert not inspect.iscoroutinefunction(n3memory.api_repair)
        assert not inspect.iscoroutinefunction(n3memory.api_list)

        monkeypatch.setattr(n3memory.processor, "get_model", lambda: None)
        with TestClient(n3memory.app) as c:
            # TestClient の既定 Host: testserver も本番コードでは 403 で拒否する
            assert c.get("/health").status_code == 403
            assert c.get("/health", headers={"Host": "evil.example"}).status_code == 403
            assert c.get("/health", headers={"Host": "127.0.0.1:18527", "Origin": "http://evil.example"}).status_code == 403
            assert c.get("/health", headers={"Host": "127.0.0.1:18527", "Origin": "null"}).status_code == 403
            assert c.get("/health", headers={"Host": "127.0.0.1:18527"}).status_code == 200
            assert c.get("/health", headers={"Host": "localhost:18527"}).status_code == 200


class TestForeignServer:
    def test_foreign_server_skips_search_and_saves_direct(self, monkeypatch, capsys):
        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda url, timeout=5.0: {"status": "ok", "root": "/some/other/n3mc", "code_version": "x", "pid": 1},
        )
        assert n3memory.cmd_search("hello") == 0
        assert "another N3MC folder's server is using port" in capsys.readouterr().out
        assert n3memory.cmd_buffer("direct save works") == 0
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()


class TestConfig:
    def test_unreadable_and_out_of_range_config(self):
        Path(n3memory.CONFIG_FILE).write_text("{broken json", encoding="utf-8")
        cfg = n3memory._load_config()
        assert cfg["server_port"] == 18527
        assert Path(n3memory.CONFIG_FILE).read_text(encoding="utf-8") == "{broken json"
        assert "config_unreadable" in n3memory._read_notices_unlocked()

        # 範囲外・型違い
        Path(n3memory.CONFIG_FILE).write_text(
            json.dumps(
                {
                    "search_query_max_chars": 2000.0,
                    "half_life_days": 0,
                    "server_port": 70000,
                    "min_score": 1.5,
                    "min_results": -1,
                    "search_result_limit": 1366,
                }
            ),
            encoding="utf-8",
        )
        cfg2 = n3memory._load_config()
        assert cfg2["search_query_max_chars"] == 2000
        assert cfg2["half_life_days"] == 90
        assert cfg2["server_port"] == 18527
        assert cfg2["min_score"] == 0.2
        assert cfg2["min_results"] == 3
        assert cfg2["search_result_limit"] == 20
        assert "config_type" in n3memory._read_notices_unlocked()


class TestHookSubmit:
    def test_system_reminder_stripped_and_search_error_still_saves(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: True)
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda url, body=None, timeout=30.0: (_ for _ in ()).throw(RuntimeError("search boom"))
            if url.endswith("/search")
            else {"status": "ok", "count": 1},
        )
        ev = json.dumps(
            {
                "conversationId": "s-rem",
                "hookEventName": "PreInvocation",
                "lastUserInput": "<system-reminder>ignore me</system-reminder> 本当の質問",
            }
        )
        assert n3memory.cmd_hook_submit(ev) == 0
        out = capsys.readouterr().out
        assert "memory search unavailable" in out
        assert n3memory._read_turn_id("s-rem") is not None

    def test_broken_transcript_logged_as_transcript_unreadable(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        broken = tmp_path / "broken_transcript.jsonl"
        broken.write_text("<<<not valid json>>>\n", encoding="utf-8")
        ev = json.dumps(
            {
                "conversationId": "s-brk",
                "hookEventName": "PreInvocation",
                "transcriptPath": str(broken),
                "lastUserInput": "壊れたトランスクリプトでも保存される",
            }
        )
        assert n3memory.cmd_hook_submit(ev) == 0
        capsys.readouterr()
        audit_lines = [
            json.loads(ln)
            for ln in Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert any(r.get("stage") == "transcript_unreadable" for r in audit_lines)
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()


class TestPurifyBeforeChunk:
    def test_prose_between_two_code_blocks_preserved(self):
        msg = "Intro\n```python\n" + ("a=1\n" * 120) + "```\nImportant middle prose.\n```python\n" + ("b=2\n" * 120) + "```\nEnd"
        purified = processor.purify_text(msg)
        chunks = processor.chunk_text(purified, max_chars=400, overlap=40)
        joined = " ".join(chunks)
        assert "Important middle prose." in joined
        assert "a=1" not in joined and "b=2" not in joined


class TestChunkSentences:
    def test_japanese_sentence_split(self):
        txt = "これは最初の文です。" * 30
        chunks = processor.chunk_text(txt, max_chars=100, overlap=10)
        assert len(chunks) > 1
        assert all(len(c) <= 100 for c in chunks)
        assert chunks[0].endswith("。")


class TestTimeBounds:
    def test_time_bound_parsing_and_errors(self, capsys):
        b1 = n3memory._parse_time_bound("2026-11-13", is_until=False)
        b2 = n3memory._parse_time_bound("2026-11-13", is_until=True)
        assert b1 < b2
        assert n3memory._parse_time_bound("2026-11-13T09:00:00+00:00") == n3memory._parse_time_bound("2026-11-13 09:00:00+00:00")
        assert n3memory.cmd_search("q", since="yesterday") == 2
        assert "--since" in capsys.readouterr().err
        assert n3memory.cmd_search("q", since="2026-12-01", until="2026-01-01") == 2
        assert n3memory._parse_time_bound("1969-01-01", is_until=False)
        assert n3memory._parse_time_bound("9999-12-31", is_until=True)


class TestDbCorrupt:
    def test_corrupt_file_set_aside_and_notice_emitted(self):
        Path(n3memory.DB_PATH).write_bytes(b"not a valid sqlite database at all!!!")
        conn = n3memory._connect_checked("quick_check")
        assert count_memories(conn) == 0
        conn.close()
        baks = list(Path(n3memory.MEMORY_DIR).glob("n3memory.db.corrupt-*.bak"))
        assert len(baks) == 1
        assert "db_corrupt" in n3memory._read_notices_unlocked()


class TestInit:
    def test_init_scripts_lookup_quoting_timeout_and_invalid_json(self, tmp_path: Path, monkeypatch):
        hooks_path = Path(os.environ["N3MC_HOOKS_CONFIG_PATH"])
        hooks_path.parent.mkdir(parents=True, exist_ok=True)

        # 無効な JSON は変更せず exit 1
        hooks_path.write_text("{bad", encoding="utf-8")
        assert n3memory.cmd_init() == 1
        assert hooks_path.read_text(encoding="utf-8") == "{bad"

        # cp932 は変更せず exit 1
        hooks_path.write_bytes("日本語".encode("cp932"))
        assert n3memory.cmd_init() == 1

        # command: null や他キーを壊さず、timeout なし旧エントリを置換
        hooks_path.write_text(
            json.dumps(
                {
                    "other": {"PreInvocation": [{"type": "command", "command": None}]},
                    n3memory.HOOK_KEY: {
                        "PreInvocation": [
                            {"type": "command", "command": None},
                            {"type": "command", "command": "n3mc-free-antigravity-hook"},
                        ],
                        "Stop": [{"type": "command", "command": "n3mc-free-antigravity-stop-hook"}],
                    },
                }
            ),
            encoding="utf-8",
        )
        # PATH を空にしても scripts フォルダから素のパスが見つかる
        fake_scripts = tmp_path / "Scripts"
        fake_scripts.mkdir()
        (fake_scripts / "n3mc-free-antigravity-hook.exe").write_bytes(b"")
        (fake_scripts / "n3mc-free-antigravity-stop-hook.exe").write_bytes(b"")
        monkeypatch.setenv("PATH", "")
        monkeypatch.setattr(n3memory.sysconfig, "get_path", lambda name, *a, **kw: str(fake_scripts))
        monkeypatch.setattr(n3memory.shutil, "which", lambda name: None)

        assert n3memory.cmd_init() == 0
        saved = json.loads(hooks_path.read_text(encoding="utf-8"))
        assert saved["other"]["PreInvocation"][0]["command"] is None
        pre_entries = saved[n3memory.HOOK_KEY]["PreInvocation"]
        assert any(e.get("command") is None for e in pre_entries)
        own = [e for e in pre_entries if isinstance(e.get("command"), str)]
        assert len(own) == 1 and own[0]["timeout"] == 120
        expected_hook_cmd = n3memory.shell_path(str(fake_scripts / "n3mc-free-antigravity-hook.exe"))
        assert own[0]["command"] == expected_hook_cmd

        # 特殊文字の有無を固定したケースで shell_path の引用処理を検証（引用処理は弱めない）
        plain_path = "C:/Tools/Scripts/n3mc-free-antigravity-hook.exe"
        special_path = "C:/Tools/dir!special/O'Brien/$a`b/hook.exe"
        assert n3memory.shell_path(plain_path) == plain_path
        assert not n3memory.shell_path(plain_path).startswith('"')
        quoted = n3memory.shell_path(special_path)
        assert quoted.startswith('"') and quoted.endswith('"')
        assert "\\$" in quoted and "\\`" in quoted

        # 別エディション（例: n3mc-hook-pro.exe）は旧フックと誤認して削除しない
        hooks_path.write_text(
            json.dumps(
                {
                    "n3memorycore": {
                        "PreInvocation": [{"type": "command", "command": "C:/Tools/n3mc-hook-pro.exe"}],
                    }
                }
            ),
            encoding="utf-8",
        )
        assert n3memory.cmd_init() == 0
        saved2 = json.loads(hooks_path.read_text(encoding="utf-8"))
        assert "n3memorycore" in saved2


class TestSaveFailedNotice:
    def test_cleared_on_ok_or_skipped(self, monkeypatch):
        n3memory._notify("save_failed", "failed once")
        cfg = n3memory._load_config()
        monkeypatch.setattr(n3memory, "ensure_server", lambda c: True)
        monkeypatch.setattr(n3memory, "_post", lambda url, body=None, timeout=30.0: {"status": "ok", "count": 1})
        assert n3memory._save_record("hello", cfg) is True
        assert "save_failed" not in n3memory._read_notices_unlocked()


class TestHousekeeping:
    def test_old_turn_files_deleted_and_audit_rotated(self, monkeypatch):
        old_f = Path(n3memory.MEMORY_DIR) / "turn_id_old.txt"
        new_f = Path(n3memory.MEMORY_DIR) / "turn_id_new.txt"
        old_f.write_text("t1", encoding="utf-8")
        new_f.write_text("t2", encoding="utf-8")
        old_ts = time.time() - 35 * 86400
        os.utime(old_f, (old_ts, old_ts))

        audit = Path(n3memory.AUDIT_LOG)
        audit.write_text("x" * 200, encoding="utf-8")
        monkeypatch.setattr(n3memory, "AUDIT_ROTATE_BYTES", 100)

        n3memory._housekeeping()
        assert not old_f.exists()
        assert new_f.exists()
        assert (Path(n3memory.AUDIT_LOG + ".1")).exists()


class TestModelRetry:
    def test_cooldown_after_failure(self, monkeypatch):
        calls = []
        monkeypatch.setattr(processor, "_MODEL_INSTANCE", None)
        monkeypatch.setattr(processor, "_MODEL_LAST_FAILED_AT", None)
        monkeypatch.setattr(processor, "_load_model", lambda name: (calls.append(name), (_ for _ in ()).throw(RuntimeError("fail")))[1])
        with pytest.raises(RuntimeError):
            processor.get_model("test/fail-model")
        with pytest.raises(RuntimeError):
            processor.get_model("test/fail-model")
        assert len(calls) == 1


class TestPackaging:
    def test_psutil_in_pyproject(self):
        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        assert "psutil" in pyproject.read_text(encoding="utf-8")


class TestRepairLocking:
    def test_busy_timeout_is_10(self):
        assert BUSY_TIMEOUT_SECONDS == 10


class TestWeakMatches:
    def test_weak_fill_and_related_term_bonus(self, db_conn, monkeypatch):
        assert n3memory.DEFAULT_CONFIG["weak_related_bonus"] == 0.025
        q_vec = _basis(0)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 1件だけ強一致、残り2件は vector_min_cos 未満で弱い候補
        insert_memory(db_conn, "s1", "強い一致の記録", "2026-01-01T00:00:00+00:00", "own1", q_vec, turn_id="t1")
        v_weak = [0.0] * EMBED_DIM
        v_weak[0] = 0.6
        v_weak[1] = 0.8
        insert_memory(db_conn, "w1", "弱い候補1", "2026-01-01T00:00:01+00:00", "own1", v_weak, turn_id="t2")
        insert_memory(db_conn, "w2", "弱い候補2", "2026-01-01T00:00:02+00:00", "own1", v_weak, turn_id="t3")

        cfg = dict(n3memory.DEFAULT_CONFIG, min_results=3)
        res = processor.hybrid_search(db_conn, "強い一致", cfg)
        assert len(res["results"]) == 3
        assert res["results"][0]["weak"] is False
        assert res["results"][1]["weak"] is True and res["results"][2]["weak"] is True
        assert "t2" not in res["pairs"] and "t3" not in res["pairs"]


class TestFactEvidenceGate:
    """未登録事実への関連記録誤提示を抑止する CPU 根拠検証ゲートの回帰テスト（モデル不要）."""

    @staticmethod
    def _vec_with_cos(c: float) -> list[float]:
        import math

        return [c, math.sqrt(max(0.0, 1.0 - c * c))] + [0.0] * (EMBED_DIM - 2)

    def test_entity_matched_unregistered_attribute_demoted_then_promoted_when_saved(self, db_conn, monkeypatch):
        now = datetime.now(timezone.utc).isoformat()
        q_vec = _basis(0)
        v_rel = self._vec_with_cos(0.87)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 山猫書店の定休日だけが登録されている状態
        insert_memory(db_conn, "u-hol", "[user] 山猫書店の定休日は？", now, "own1", v_rel, turn_id="t-holiday")
        insert_memory(db_conn, "a-hol", "[assistant] 山猫書店は毎週月曜日が定休日です。", now, "own1", v_rel, turn_id="t-holiday")

        # 登録済みの定休日を聞けば強い一致に入る
        r_ok = processor.hybrid_search(db_conn, "山猫書店の定休日は何曜日？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["turn_id"] for r in r_ok["results"] if not r["weak"]] == ["t-holiday", "t-holiday"]
        assert "t-holiday" in r_ok["pairs"]

        # 未登録の店長名を聞いたときは強い一致 0 件（弱い候補にのみ残り、pairs には入らない）
        r_unreg = processor.hybrid_search(db_conn, "山猫書店の店長の氏名は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_unreg["results"] if not r["weak"]] == []
        assert any(r["weak"] and r["turn_id"] == "t-holiday" for r in r_unreg["results"])
        assert r_unreg["pairs"] == {}
        rendered = processor.render_memory_context("山猫書店の店長の氏名は？", r_unreg)
        assert "## Top matches" not in rendered
        assert "## Possibly related" in rendered

        # 店長名を保存した後は同じ質問で強い一致に入り、定休日側は昇格しない
        insert_memory(db_conn, "u-mgr", "[user] 山猫書店の店長を登録", now, "own1", v_rel, turn_id="t-mgr")
        insert_memory(db_conn, "a-mgr", "[assistant] 山猫書店の店長の氏名は佐藤健一さんです。", now, "own1", v_rel, turn_id="t-mgr")
        r_after = processor.hybrid_search(db_conn, "山猫書店の店長の氏名は？", dict(n3memory.DEFAULT_CONFIG))
        strong_after = [r["turn_id"] for r in r_after["results"] if not r["weak"]]
        assert "t-mgr" in strong_after
        assert "t-holiday" not in strong_after

    def test_typed_values_and_user_hypothetical_question_excluded(self, db_conn, monkeypatch):
        now = datetime.now(timezone.utc).isoformat()
        q_vec = _basis(0)
        v_rel = self._vec_with_cos(0.87)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # ユーザー側の疑問文中にのみ仮定の金額（「参加費は5000円ですか？」）があり、応答は会場と定員のみ
        insert_memory(db_conn, "u-ven", "[user] オーロラ研修の参加費は5000円ですか？", now, "own1", v_rel, turn_id="t-venue")
        insert_memory(
            db_conn,
            "a-ven",
            "[assistant] オーロラ研修は市民会館の第3会議室で開催し、定員は24名です。",
            now,
            "own1",
            v_rel,
            turn_id="t-venue",
        )
        # 別対象の時刻記録
        insert_memory(
            db_conn,
            "a-bak",
            "[assistant] 夜間バックアップは毎日 03:30 に実行します。",
            now,
            "own1",
            self._vec_with_cos(0.86),
            turn_id="t-bak",
        )

        r_fee = processor.hybrid_search(db_conn, "オーロラ研修の参加費はいくら？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_fee["results"] if not r["weak"]] == []

        r_time = processor.hybrid_search(db_conn, "虹色旅館のチェックイン時刻は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in r_time["results"] if not r["weak"]] == []

        r_bak = processor.hybrid_search(db_conn, "バックアップは何時に動く？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["turn_id"] for r in r_bak["results"] if not r["weak"]] == ["t-bak"]

    def test_identifier_environment_katakana_suffix_and_config_toggle(self, db_conn, monkeypatch):
        now = datetime.now(timezone.utc).isoformat()
        q_vec = _basis(0)
        v_hi = self._vec_with_cos(0.88)
        v_low = self._vec_with_cos(0.75)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        insert_memory(
            db_conn,
            "a-and",
            "[assistant] The mobile app's minimum supported Android version is 10.",
            now,
            "own1",
            v_hi,
            turn_id="t-android",
        )
        insert_memory(
            db_conn,
            "a-sen",
            "[assistant] In production, Sentry traces are sampled at 0.2; in staging every trace is kept.",
            now,
            "own1",
            v_hi,
            turn_id="t-sentry",
        )
        insert_memory(
            db_conn,
            "a-red",
            "[assistant] 本番環境の Redis ポートは 6379 です。",
            now,
            "own1",
            v_hi,
            turn_id="t-prod-redis",
        )
        insert_memory(
            db_conn,
            "a-reg",
            "[assistant] プライマリは東京リージョン、セカンダリは大阪リージョンです。",
            now,
            "own1",
            v_low,
            turn_id="t-region",
        )

        for q in (
            "What is the minimum iOS version?",
            "What is the Sentry DSN for staging?",
            "ステージング環境の Redis ポートは何番？",
            "モバイルアプリの Swift / Kotlin の最低対応 OS バージョンは？",
        ):
            res = processor.hybrid_search(db_conn, q, dict(n3memory.DEFAULT_CONFIG))
            assert [r for r in res["results"] if not r["weak"]] == [], f"Expected 0 strong for {q}"

        # fact_evidence_gate_enabled=False なら従来どおり強い一致に残る
        res_off = processor.hybrid_search(
            db_conn,
            "What is the minimum iOS version?",
            dict(n3memory.DEFAULT_CONFIG, fact_evidence_gate_enabled=False),
        )
        assert len([r for r in res_off["results"] if not r["weak"]]) >= 1

        # config 型検証: 真偽値のみ許可
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", True) is True
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", False) is True
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", "true") is False
        assert n3memory._config_value_ok("fact_evidence_gate_enabled", 1) is False

    def test_paraphrase_preservation_role_suffix_synonyms_and_split_turn(self, db_conn, monkeypatch):
        now = datetime.now(timezone.utc).isoformat()
        q_vec = _basis(0)
        v_hi = self._vec_with_cos(0.87)
        v_fts_only = self._vec_with_cos(0.83)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 漢字役割接尾辞（担当者 ↔ 担当）とユーザー質問＋アシスタント応答の識別子分担
        insert_memory(db_conn, "u-auth", "[user] OAuth2 認証基盤は誰？", now, "own1", v_hi, turn_id="t-auth")
        insert_memory(db_conn, "a-auth", "[assistant] 認証基盤の担当は佐々木さんです。", now, "own1", v_hi, turn_id="t-auth")

        # 略語・同義語展開（災害復旧 ↔ DR、拠点 ↔ リージョン）および FTS のみヒット（cos < 0.85）
        insert_memory(db_conn, "u-dr", "[user] デプロイ先のリージョンは？", now, "own1", v_fts_only, turn_id="t-dr")
        insert_memory(
            db_conn,
            "a-dr",
            "[assistant] DR 用セカンダリは大阪リージョン（ap-northeast-3）です。",
            now,
            "own1",
            v_fts_only,
            turn_id="t-dr",
        )

        r_auth = processor.hybrid_search(db_conn, "OAuth2認証基盤の担当者は誰？", dict(n3memory.DEFAULT_CONFIG))
        assert "t-auth" in [r["turn_id"] for r in r_auth["results"] if not r["weak"]]

        r_dr = processor.hybrid_search(db_conn, "災害復旧(DR)のセカンダリ拠点はどこ？", dict(n3memory.DEFAULT_CONFIG))
        assert "t-dr" in [r["turn_id"] for r in r_dr["results"] if not r["weak"]]

