"""Antigravity 固有機能の統合テスト（モデル不要）。"""
import io
import json
import os
import pathlib
import sys
import tomllib

import pytest

from n3memorycore_free_antigravity import n3memory as n3m
from n3memorycore_free_antigravity.core.database import get_connection, init_db, insert_memory, get_all_memories


class TestNamespaceIsolation:
    """本体 n3memorycore-free とパッケージ名・コマンド・データフォルダ・ポートが衝突しないこと。"""

    def test_pyproject_names_and_scripts(self):
        pyproject = pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        assert data["project"]["name"] == "n3memorycore-free-antigravity"
        assert data["project"]["version"] == "1.9.4"
        scripts = data["project"]["scripts"]
        assert "n3mc-free-antigravity" in scripts
        assert "n3mc-free-antigravity-hook" in scripts
        assert "n3mc-free-antigravity-stop-hook" in scripts
        for forbidden in ("n3mc", "n3mc-hook", "n3mc-stop-hook"):
            assert forbidden not in scripts

    def test_defaults_isolated(self):
        assert n3m.DEFAULT_CONFIG["server_port"] == 18527
        assert n3m.DEFAULT_CONFIG["connect_server_port"] is None
        assert n3m.DEFAULT_CONFIG["connect_server_root"] is None


class TestHooksJsonRegistration:
    """~/.gemini/config/hooks.json への登録・レガシー置換・保全。"""

    def test_legacy_n3memorycore_only_legacy_is_replaced(self, tmp_path, monkeypatch):
        hf = tmp_path / "hooks.json"
        hf.write_text(
            json.dumps(
                {
                    "n3memorycore": {
                        "PreInvocation": [{"type": "command", "command": "C:/Python/Scripts/n3mc-hook.exe", "timeout": 90}],
                        "Stop": [{"type": "command", "command": "C:/Python/Scripts/n3mc-stop-hook.exe", "timeout": 60}],
                    },
                    "user-linter": {
                        "PostToolUse": [{"matcher": "run_command", "hooks": [{"type": "command", "command": "echo ok"}]}]
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("N3MC_HOOKS_CONFIG_PATH", str(hf))
        assert n3m.register_hooks() is True
        data = json.loads(hf.read_text(encoding="utf-8"))
        assert "n3memorycore" not in data
        assert "user-linter" in data
        assert "n3memorycore-free-antigravity" in data
        assert data["n3memorycore-free-antigravity"]["PreInvocation"][0]["timeout"] == 120
        assert data["n3memorycore-free-antigravity"]["Stop"][0]["timeout"] == 120
        # バックアップが作られていること
        baks = list(tmp_path.glob("hooks.json.bak-n3mc-*"))
        assert len(baks) == 1

    def test_legacy_n3memorycore_with_custom_command_is_kept(self, tmp_path, monkeypatch, capsys):
        hf = tmp_path / "hooks.json"
        hf.write_text(
            json.dumps(
                {
                    "n3memorycore": {
                        "PreInvocation": [{"type": "command", "command": "custom-tool --run"}],
                    }
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("N3MC_HOOKS_CONFIG_PATH", str(hf))
        assert n3m.register_hooks() is True
        data = json.loads(hf.read_text(encoding="utf-8"))
        assert "n3memorycore" in data
        assert "n3memorycore-free-antigravity" in data
        assert "left in place" in capsys.readouterr().out


class TestAntigravityHookProtocol:
    """Antigravity PreInvocation / Stop / Turn Key / Transcript / Dual Compatibility。"""

    def test_preinvocation_and_reinvocation_suppression(self, monkeypatch, capsys):
        monkeypatch.setattr(n3m, "_ensure_server_or_none", lambda cfg: False)

        # 初回呼び出し (invocationNum=0)
        ev1 = {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-ag-1",
            "lastUserInput": "PostgreSQL をデータベースに選びました。",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3m.cmd_hook_submit() == 0
        out1 = json.loads(capsys.readouterr().out)
        assert "injectSteps" in out1
        assert out1["terminationBehavior"] == ""

        # 同じターンの道具ループ呼び直し (invocationNum=1) -> {} で即終了
        ev2 = {**ev1, "invocationNum": 1, "initialNumSteps": 2}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev2)))
        assert n3m.cmd_hook_submit() == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2 == {}

        # DB に agent_name="antigravity", [user] として 1 件だけ保存されていること
        conn = get_connection(n3m.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["agent_name"] == "antigravity"
        assert rows[0]["content"].startswith("[user] ")

    def test_stop_hook_saves_assistant_and_outputs_decision_stop(self, monkeypatch, capsys):
        monkeypatch.setattr(n3m, "_ensure_server_or_none", lambda cfg: False)
        n3m._write_turn_id("conv-ag-stop", "turn-stop-1")

        ev = {
            "hookEventName": "Stop",
            "conversationId": "conv-ag-stop",
            "last_assistant_message": "了解しました。PostgreSQL で設計を進めます。",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev)))
        assert n3m.cmd_save_antigravity_turn() == 0
        out = json.loads(capsys.readouterr().out)
        assert out == {"decision": "stop"}

        conn = get_connection(n3m.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["agent_name"] == "antigravity"
        assert rows[0]["turn_id"] == "turn-stop-1"
        assert rows[0]["content"].startswith("[assistant] ")

    def test_transcript_parsing_user_request_truncated_and_scope(self, tmp_path):
        tr = tmp_path / "transcript.jsonl"
        tr_full = tmp_path / "transcript_full.jsonl"
        lines = [
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\n質問1\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta</ADDITIONAL_METADATA>"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": "短縮...", "truncated_fields": ["content"]}),
            json.dumps({"step_index": 2, "type": "USER_INPUT", "content": "<USER_REQUEST>\n質問2\n</USER_REQUEST>"}),
            json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "content": ""}),
            json.dumps({"step_index": 4, "type": "PLANNER_RESPONSE", "content": "回答2\u2028改行あり"}),
        ]
        tr.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        tr_full.write_bytes(
            (json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": "全文の回答1です"}) + "\n").encode("utf-8")
        )

        # PreInvocation 救出は直前ターン（質問1と質問2の間）の回答1（全文）を取る
        prev_ans, reason = n3m._extract_assistant_for_preinvocation(str(tr))
        assert reason is None
        assert prev_ans == "全文の回答1です"

        # Stop フックは最後の USER_INPUT より後の回答2を取る（U+2028 でも壊れない）
        stop_ans, reason2 = n3m._extract_assistant_for_stop(str(tr))
        assert reason2 is None
        assert stop_ans == "回答2\u2028改行あり"

    def test_claude_code_dual_compatibility(self, monkeypatch, capsys):
        monkeypatch.setattr(n3m, "_ensure_server_or_none", lambda cfg: False)

        # Claude Code 入力（conversationId なし、prompt あり）
        ev_cc = {
            "session_id": "cc-sess-1",
            "prompt": "Claude Code 互換テストの発言",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_cc)))
        assert n3m.cmd_hook_submit() == 0
        out = capsys.readouterr().out
        # injectSteps ではなく生 Markdown
        assert "# Recalled Memory Context" in out
        assert "injectSteps" not in out

        # Claude Code Stop 入力 -> {"decision":"stop"} を出さない、agent_name="claude-code", [claude]
        ev_cc_stop = {
            "session_id": "cc-sess-1",
            "last_assistant_message": "Claude Code 互換の返答",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_cc_stop)))
        assert n3m.cmd_save_claude_turn() == 0
        out_stop = capsys.readouterr().out
        assert out_stop == ""

        conn = get_connection(n3m.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 2
        assert all(r["agent_name"] == "claude-code" for r in rows)
        assert any(r["content"].startswith("[claude] ") for r in rows)


class TestConnectionMode:
    """本体の常駐サーバーへの接続モード（§3.7）。"""

    def test_requires_both_port_and_root(self):
        assert n3m._connection_target({"connect_server_port": 18520, "connect_server_root": None}) is None
        assert n3m._connection_target({"connect_server_port": None, "connect_server_root": "C:/tmp/.n3mc"}) is None
        t = n3m._connection_target({"connect_server_port": 18520, "connect_server_root": "C:/tmp/.n3mc"})
        assert t is not None and t[0] == 18520

    def test_partner_root_verified_and_never_shutdown(self, tmp_path, monkeypatch):
        partner_root = str(tmp_path / "partner_n3mc")
        shutdown_called = []
        monkeypatch.setattr(n3m, "_request_shutdown", lambda *a, **k: shutdown_called.append(1) or True)
        monkeypatch.setattr(
            n3m,
            "_health",
            lambda port=None, timeout=None: {"status": "ok", "root": partner_root, "code_version": "different1234567"},
        )
        cfg = {**n3m.DEFAULT_CONFIG, "connect_server_port": 18520, "connect_server_root": partner_root}
        assert n3m.ensure_server(cfg) is True
        assert shutdown_called == []

        # root が違えば接続しない
        monkeypatch.setattr(
            n3m,
            "_health",
            lambda port=None, timeout=None: {"status": "ok", "root": str(tmp_path / "other"), "code_version": "abc"},
        )
        assert n3m.ensure_server(cfg) is False
        assert shutdown_called == []

    def test_partner_down_does_not_write_local_db(self, tmp_path, monkeypatch, capsys):
        partner_root = str(tmp_path / "partner_n3mc")
        monkeypatch.setattr(n3m, "_health", lambda port=None, timeout=None: None)
        cfg = {**n3m.DEFAULT_CONFIG, "connect_server_port": 18520, "connect_server_root": partner_root}
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)

        # --buffer はローカル DB にフォールバックせず失敗する
        rc = n3m.cmd_buffer("保存してはいけないローカル記録")
        assert rc == 1
        assert not os.path.exists(n3m.DB_PATH)

    def test_read_commands_use_connected_db_readonly(self, tmp_path, monkeypatch, capsys):
        partner_root = tmp_path / "partner_n3mc"
        partner_db = partner_root / ".memory" / "n3memory.db"
        partner_db.parent.mkdir(parents=True, exist_ok=True)
        conn = get_connection(str(partner_db))
        init_db(conn)
        insert_memory(
            conn,
            "id-partner-1",
            "[user] パートナーDBの記憶",
            "2026-12-02T00:00:00+00:00",
            "owner-partner",
            agent_name="claude-code",
            turn_id="turn-p1",
            session_id="sess-p1",
        )
        conn.close()

        cfg = {**n3m.DEFAULT_CONFIG, "connect_server_port": 18520, "connect_server_root": str(partner_root)}
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)
        assert n3m.cmd_show_turn("turn-p1") == 0
        out = capsys.readouterr().out
        assert "パートナーDBの記憶" in out
        assert "Total: 1 records" in out

    def test_partner_online_buffer_and_search_use_connect_port(self, tmp_path, monkeypatch, capsys):
        partner_root = str(tmp_path / "partner_n3mc")
        cfg = {
            **n3m.DEFAULT_CONFIG,
            "server_port": 18527,
            "connect_server_port": 18520,
            "connect_server_root": partner_root,
        }
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)
        monkeypatch.setattr(
            n3m,
            "_health",
            lambda port=None, timeout=None: (
                {"status": "ok", "root": partner_root, "code_version": "partner00000000"}
                if port == 18520
                else None
            ),
        )
        posted = []

        def fake_post(path, body=None, timeout=30, port=None):
            posted.append((path, port, body))
            if path == "/buffer":
                return {"status": "ok", "count": 1}
            if path == "/search":
                return {
                    "results": [
                        {
                            "id": "r1",
                            "content": "[user] 接続先の記憶",
                            "score": 0.75,
                            "timestamp": "2026-12-02T00:00:00+00:00",
                            "turn_id": "t1",
                            "weak": False,
                            "agent_name": "claude-code",
                        }
                    ],
                    "pairs": {},
                    "pairs_omitted": {},
                }
            raise AssertionError(f"unexpected path {path}")

        monkeypatch.setattr(n3m, "_post", fake_post)
        assert n3m.cmd_buffer("テスト保存", agent_name="antigravity") == 0
        assert n3m.cmd_search("接続先") == 0
        out = capsys.readouterr().out
        assert "接続先の記憶" in out
        assert [p[:2] for p in posted] == [("/buffer", 18520), ("/search", 18520)]
        assert not os.path.exists(n3m.DB_PATH)

    def test_partner_midflight_buffer_failure_never_writes_local_db(self, tmp_path, monkeypatch):
        partner_root = str(tmp_path / "partner_n3mc")
        cfg = {
            **n3m.DEFAULT_CONFIG,
            "server_port": 18527,
            "connect_server_port": 18520,
            "connect_server_root": partner_root,
        }
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)
        monkeypatch.setattr(
            n3m,
            "_health",
            lambda port=None, timeout=None: {"status": "ok", "root": partner_root, "code_version": "v1"},
        )
        monkeypatch.setattr(n3m, "_post", lambda *a, **k: (_ for _ in ()).throw(OSError("connection reset")))
        assert n3m.cmd_buffer("混入してはいけない記録") == 1
        assert not os.path.exists(n3m.DB_PATH)

    def test_partner_offline_preinvocation_advances_turn_id(self, tmp_path, monkeypatch, capsys):
        partner_root = str(tmp_path / "partner_n3mc")
        cfg = {
            **n3m.DEFAULT_CONFIG,
            "connect_server_port": 18520,
            "connect_server_root": partner_root,
        }
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)
        monkeypatch.setattr(n3m, "_health", lambda port=None, timeout=None: None)
        n3m._write_turn_id("conv-conn-1", "old-turn-1")

        ev = {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-conn-1",
            "lastUserInput": "新しい質問",
            "invocationNum": 0,
            "initialNumSteps": 4,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        assert n3m._read_turn_id("conv-conn-1") != "old-turn-1"


class TestAntigravityEdgeCases:
    """除外ターンの道具ループ呼び直し抑止・[assistant] プレフィックスの FTS 非索引化。"""

    def test_excluded_turn_suppresses_reinvocation_in_tool_loop(self, monkeypatch, capsys):
        ev0 = {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-excl-1",
            "lastUserInput": "この会話の保存はやめてください。ファイルを確認して。",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev0)))
        assert n3m.cmd_hook_submit() == 0
        out0 = json.loads(capsys.readouterr().out)
        assert "injectSteps" in out0
        assert "excluded from memory" in out0["injectSteps"][0]["systemMessage"]["systemMessage"]

        # 同一ターンの道具ループ呼び直し (invocationNum=1) は {} で即終了すること
        ev1 = {**ev0, "invocationNum": 1, "initialNumSteps": 3}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3m.cmd_hook_submit() == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1 == {}

    def test_assistant_role_prefix_not_indexed_in_fts(self, conn):
        from n3memorycore_free_antigravity.core.database import search_fts, search_fts_bigram

        insert_memory(conn, "id-a1", "[assistant] 天気は晴れです", "2026-12-02T00:00:00+00:00", "o")
        insert_memory(conn, "id-a2", "[assistant 1/2] 次の手順です", "2026-12-02T00:00:01+00:00", "o")
        assert search_fts(conn, "assistant") == []
        assert search_fts_bigram(conn, "assistant") == []
