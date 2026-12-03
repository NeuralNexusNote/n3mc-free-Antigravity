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
        assert data["project"]["version"] == "1.9.5"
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


class TestReviewFixesV195:
    """v1.9.5 レビュー指摘（AG-01〜AG-04）の回帰テスト。"""

    @staticmethod
    def _wire_hooks(monkeypatch):
        from n3memorycore_free_antigravity import n3mc_hook, n3mc_stop_hook

        def _run_hook(flag, raw):
            monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
            return n3m.cmd_hook_submit()

        def _run_stop(flag, raw=None):
            if "--stop" in str(flag):
                return 0
            monkeypatch.setattr(sys, "stdin", io.StringIO(raw or ""))
            return n3m.cmd_save_antigravity_turn()

        monkeypatch.setattr(n3mc_hook, "_run", _run_hook)
        monkeypatch.setattr(n3mc_stop_hook, "_run", _run_stop)
        return n3mc_hook, n3mc_stop_hook

    @staticmethod
    def _all_rows():
        if not os.path.exists(n3m.DB_PATH):
            return []
        c = get_connection(n3m.DB_PATH)
        try:
            init_db(c)
            return get_all_memories(c)
        finally:
            c.close()

    @staticmethod
    def _audit_text():
        if not os.path.exists(n3m.AUDIT_LOG):
            return ""
        return pathlib.Path(n3m.AUDIT_LOG).read_text(encoding="utf-8")

    def test_ag01_reinvocation_secret_marks_turn_and_blocks_stop_and_salvage(self, monkeypatch, capsys, tmp_path):
        from n3memorycore_free_antigravity import exclusion

        n3mc_hook, n3mc_stop_hook = self._wire_hooks(monkeypatch)
        sid = "conv-ag01"
        secret_meta = "sk-ant-api03-TESTSECRET999999999999"

        # 1. 通常発言
        ev0 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "最初の通常発言です",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev0)))
        assert n3mc_hook.main() == 0
        capsys.readouterr()
        turn0 = n3m._read_turn_id(sid)
        assert turn0 and not exclusion.is_marked(sid, turn0)

        # 2. ツール呼び直しで初めて資格情報が届く
        ev1 = {**ev0, "invocationNum": 1, "metadata": {"token": secret_meta}}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3mc_hook.main() == 0
        assert json.loads(capsys.readouterr().out) == {}
        assert exclusion.is_marked(sid, turn0)
        assert secret_meta not in self._audit_text()

        # 3. 資格情報を含まない応答で Stop（接続先にも DB にも保存されない）
        stop_reply = "除外されるべき通常文の応答AG01"
        ev_stop = {
            "hookEventName": "Stop",
            "conversationId": sid,
            "last_assistant_message": stop_reply,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop)))
        assert n3mc_stop_hook.main() == 0
        assert json.loads(capsys.readouterr().out) == {"decision": "stop"}
        assert stop_reply not in self._audit_text()
        assert all(stop_reply not in r["content"] for r in self._all_rows())

        # 4. 次の通常発言（前応答の補完つき）でも対象応答は保存されず、次の通常往復は残る
        ev2 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "次の通常発言です",
            "invocationNum": 0,
            "initialNumSteps": 4,
            "last_assistant_message": stop_reply,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev2)))
        assert n3mc_hook.main() == 0
        capsys.readouterr()
        assert stop_reply not in self._audit_text()

        next_reply = "次の正常な応答です"
        ev_stop2 = {
            "hookEventName": "Stop",
            "conversationId": sid,
            "last_assistant_message": next_reply,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop2)))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        contents = [r["content"] for r in self._all_rows()]
        assert any("最初の通常発言です" in c for c in contents)
        assert all(stop_reply not in c for c in contents)
        assert any("次の通常発言です" in c for c in contents)
        assert any(next_reply in c for c in contents)

    def test_ag01_connected_mode_blocks_excluded_reply_forwarding(self, monkeypatch, capsys, tmp_path):
        partner_root = str(tmp_path / "partner_n3mc")
        cfg = {
            **n3m.DEFAULT_CONFIG,
            "connect_server_port": 18520,
            "connect_server_root": partner_root,
        }
        posted = []
        monkeypatch.setattr(n3m, "_load_config", lambda: cfg)
        monkeypatch.setattr(
            n3m,
            "_health",
            lambda port=None, timeout=None: {"status": "ok", "root": partner_root, "code_version": "v1"},
        )
        monkeypatch.setattr(
            n3m,
            "_post",
            lambda ep, body, port=None, timeout=None: (
                posted.append((ep, body)),
                {"status": "ok", "count": 1} if ep == "/buffer" else {"results": [], "pairs": {}, "pairs_omitted": {}},
            )[1],
        )

        sid = "conv-ag01-conn"
        ev0 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "接続モードの通常発言",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev0)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()

        ev1 = {**ev0, "invocationNum": 1, "metadata": {"api_key": "Zx9!kLm2pQ123"}}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3m.cmd_hook_submit() == 0
        assert json.loads(capsys.readouterr().out) == {}

        stop_reply = "接続先に送ってはいけない応答"
        ev_stop = {"hookEventName": "Stop", "conversationId": sid, "last_assistant_message": stop_reply}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop)))
        assert n3m.cmd_save_antigravity_turn() == 0
        capsys.readouterr()

        assert all(stop_reply not in str(body) for _, body in posted)

    @pytest.mark.parametrize("via_transcript", [False, True])
    def test_ag02_stop_secret_in_metadata_blocks_next_salvage_and_audit(self, monkeypatch, capsys, tmp_path, via_transcript):
        n3mc_hook, n3mc_stop_hook = self._wire_hooks(monkeypatch)
        sid = f"conv-ag02-{via_transcript}"
        secret_meta = "ghp_TESTSECRETVALUE1234567890"
        blocked_reply = f"メタデータ秘密により除外される応答_{via_transcript}"

        # 1. 通常発言
        ev0 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "AG02の通常発言",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev0)))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # 2. 応答本文は通常文だが metadata に資格情報がある Stop
        ev_stop = {
            "hookEventName": "Stop",
            "conversationId": sid,
            "last_assistant_message": blocked_reply,
            "metadata": {"token": secret_meta},
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop)))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()
        assert all(blocked_reply not in r["content"] for r in self._all_rows())

        # 3. 次の通常発言（直接渡し or transcript 回収）
        ev1 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "AG02の次の通常発言",
            "invocationNum": 0,
            "initialNumSteps": 4,
        }
        if via_transcript:
            tr = tmp_path / "transcript.jsonl"
            tr_lines = [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>AG02の通常発言</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": blocked_reply},
                {"step_index": 2, "type": "USER_INPUT", "content": "<USER_REQUEST>AG02の次の通常発言</USER_REQUEST>"},
            ]
            tr.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tr_lines) + "\n", encoding="utf-8")
            ev1["transcriptPath"] = str(tr)
        else:
            ev1["last_assistant_message"] = blocked_reply

        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # 次の応答も正常保存
        ok_reply = "AG02の次の正常応答"
        ev_stop2 = {"hookEventName": "Stop", "conversationId": sid, "last_assistant_message": ok_reply}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop2)))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        assert blocked_reply not in self._audit_text()
        contents = [r["content"] for r in self._all_rows()]
        assert any("AG02の通常発言" in c for c in contents)
        assert all(blocked_reply not in c for c in contents)
        assert any("AG02の次の通常発言" in c for c in contents)
        assert any(ok_reply in c for c in contents)

    def test_ag02_stop_marker_write_failure_audits_and_notifies(self, monkeypatch, capsys):
        from n3memorycore_free_antigravity import exclusion

        sid = "conv-ag02-fail"
        n3m._write_turn_id(sid, "turn-ag02-fail")
        monkeypatch.setattr(exclusion, "mark", lambda s, t: False)

        ev_stop = {
            "hookEventName": "Stop",
            "conversationId": sid,
            "last_assistant_message": "通常の応答文",
            "metadata": {"password": "Zx9!kLm2pQ123"},
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_stop)))
        assert n3m.cmd_save_antigravity_turn() == 0
        assert json.loads(capsys.readouterr().out) == {"decision": "stop"}
        assert "exclusion_write_failed" in self._audit_text()
        notices = json.loads(pathlib.Path(n3m.NOTICES_FILE).read_text(encoding="utf-8"))
        assert "exclusion_write_failed" in notices
        assert exclusion.NOT_RECORDED_NOTICE in notices["exclusion_write_failed"]["message"]

    def test_ag03_retry_and_new_prompt_after_partial_failure(self, monkeypatch, capsys):
        from n3memorycore_free_antigravity.core import processor

        sid = "conv-ag03"
        # ターン 0 を完了させる
        ev0 = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "ターン0の質問",
            "invocationNum": 0,
            "initialNumSteps": 0,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev0)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        t0 = n3m._read_turn_id(sid)

        # 長文 A（2 チャンク以上になる）の 2 チャンク目だけ初回失敗させる
        long_a = ("段落A1の内容です。" * 30) + "\n\n" + ("段落A2の内容です。" * 30)
        real_save_record = n3m._save_record
        fail_once = {"count": 0}

        def flaky_save_record(content, cfg, server_ok, session_id=None, turn_id=None, agent_name=None):
            if "段落A2" in content and fail_once["count"] == 0:
                fail_once["count"] += 1
                return "error"
            return real_save_record(content, cfg, server_ok, session_id=session_id, turn_id=turn_id, agent_name=agent_name)

        monkeypatch.setattr(n3m, "_save_record", flaky_save_record)

        ev_a = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": long_a,
            "invocationNum": 0,
            "initialNumSteps": 1,
            "last_assistant_message": "ターン0の補完応答",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_a)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        t_a = n3m._read_turn_id(sid)
        assert t_a != t0

        # ① 同一発言 A の再試行: 既存チャンクが重複せず、ターン 0 の再補完も元の t0 を保持する
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_a)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        assert n3m._read_turn_id(sid) == t_a

        rows = self._all_rows()
        a_user_rows = [r for r in rows if r["turn_id"] == t_a and r["content"].startswith("[user")]
        t0_reply_rows = [r for r in rows if r["turn_id"] == t0 and "ターン0の補完応答" in r["content"]]
        assert len(a_user_rows) >= 2
        assert len({r["content"] for r in a_user_rows}) == len(a_user_rows)
        assert len(t0_reply_rows) == 1

        # ② 次の発言 C が途中失敗したまま再試行せず、別発言 D に進んだ場合（D に C の応答を同梱）
        long_c = ("段落C1の内容です。" * 30) + "\n\n" + ("段落C2の内容です。" * 30)
        fail_c = {"done": False}

        def fail_c2(content, cfg, server_ok, session_id=None, turn_id=None, agent_name=None):
            if "段落C2" in content and not fail_c["done"]:
                fail_c["done"] = True
                return "error"
            return real_save_record(content, cfg, server_ok, session_id=session_id, turn_id=turn_id, agent_name=agent_name)

        monkeypatch.setattr(n3m, "_save_record", fail_c2)
        ev_c = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": long_c,
            "invocationNum": 0,
            "initialNumSteps": 5,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_c)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        t_c = n3m._read_turn_id(sid)

        ev_d = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "全く別の発言Dです",
            "invocationNum": 0,
            "initialNumSteps": 7,
            "last_assistant_message": "発言Cに対する応答です",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_d)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        t_d = n3m._read_turn_id(sid)
        assert t_d != t_c

        ev_d_stop = {"hookEventName": "Stop", "conversationId": sid, "last_assistant_message": "発言Dに対する応答です"}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev_d_stop)))
        assert n3m.cmd_save_antigravity_turn() == 0
        capsys.readouterr()

        c = get_connection(n3m.DB_PATH)
        try:
            c_rows = n3m.get_memories_by_turn_id(c, t_c)
            d_rows = n3m.get_memories_by_turn_id(c, t_d)
        finally:
            c.close()

        assert any("段落C1" in r["content"] for r in c_rows)
        assert any("発言Cに対する応答です" in r["content"] for r in c_rows)
        assert all("全く別の発言Dです" not in r["content"] for r in c_rows)
        assert any("全く別の発言Dです" in r["content"] for r in d_rows)
        assert any("発言Dに対する応答です" in r["content"] for r in d_rows)
        assert all("発言Cに対する応答です" not in r["content"] for r in d_rows)

        rendered = processor.render_memory_context(
            "発言D",
            {
                "results": [
                    {
                        "id": d_rows[0]["id"],
                        "content": d_rows[0]["content"],
                        "score": 0.9,
                        "timestamp": d_rows[0]["timestamp"],
                        "turn_id": t_d,
                        "weak": False,
                        "agent_name": "antigravity",
                    }
                ],
                "pairs": {t_d: d_rows},
                "pairs_omitted": {},
            },
            dedupe_pairs=True,
        )
        assert "発言Dに対する応答です" in rendered
        assert "発言Cに対する応答です" not in rendered

    def test_ag03_legacy_plain_uuid_pending_file_handled_safely(self, monkeypatch, capsys):
        sid = "conv-ag03-legacy"
        n3m._write_small_file(n3m._turn_pending_file(sid), "legacy-uuid-only-1234")
        ev = {
            "hookEventName": "PreInvocation",
            "conversationId": sid,
            "lastUserInput": "新しい発言",
            "invocationNum": 0,
            "initialNumSteps": 2,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev)))
        assert n3m.cmd_hook_submit() == 0
        capsys.readouterr()
        assert n3m._read_turn_id(sid) != "legacy-uuid-only-1234"

    def test_ag04_same_text_without_position_creates_distinct_turns_and_keeps_tool_loop(self, monkeypatch, capsys):
        sid = "conv-ag04"

        # 1 往復目（位置情報なし、inv_num=0、本文 "same"）
        ev1 = {"hookEventName": "PreInvocation", "conversationId": sid, "lastUserInput": "same", "invocationNum": 0}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1)))
        assert n3m.cmd_hook_submit() == 0
        assert "injectSteps" in json.loads(capsys.readouterr().out)
        t1 = n3m._read_turn_id(sid)

        # 同じ発言のツールループ呼び直し（inv_num=1）は従来どおり {}
        ev1_loop = {"hookEventName": "PreInvocation", "conversationId": sid, "lastUserInput": "same", "invocationNum": 1}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev1_loop)))
        assert n3m.cmd_hook_submit() == 0
        assert json.loads(capsys.readouterr().out) == {}

        # Stop 1
        monkeypatch.setattr(
            sys,
            "stdin",
            io.StringIO(json.dumps({"hookEventName": "Stop", "conversationId": sid, "last_assistant_message": "reply 1"})),
        )
        assert n3m.cmd_save_antigravity_turn() == 0
        capsys.readouterr()

        # 2 往復目（位置情報なし、inv_num=0、同じ本文 "same"）→ 別ターンとして保存
        ev2 = {"hookEventName": "PreInvocation", "conversationId": sid, "lastUserInput": "same", "invocationNum": 0}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(ev2)))
        assert n3m.cmd_hook_submit() == 0
        assert "injectSteps" in json.loads(capsys.readouterr().out)
        t2 = n3m._read_turn_id(sid)
        assert t2 != t1

        # Stop 2
        monkeypatch.setattr(
            sys,
            "stdin",
            io.StringIO(json.dumps({"hookEventName": "Stop", "conversationId": sid, "last_assistant_message": "reply 2"})),
        )
        assert n3m.cmd_save_antigravity_turn() == 0
        capsys.readouterr()

        rows = self._all_rows()
        users = [r for r in rows if r["content"] == "[user] same"]
        replies = [r for r in rows if r["content"].startswith("[assistant]")]
        assert len(users) == 2
        assert len(replies) == 2
        assert {r["turn_id"] for r in users} == {t1, t2}
        by_turn = {}
        for r in rows:
            by_turn.setdefault(r["turn_id"], []).append(r["content"])
        assert "[user] same" in by_turn[t1] and "[assistant] reply 1" in by_turn[t1]
        assert "[user] same" in by_turn[t2] and "[assistant] reply 2" in by_turn[t2]
