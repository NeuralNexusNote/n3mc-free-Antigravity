"""Antigravity 固有統合テスト（名前分離・hooks.json・ターンキー・transcript・接続モード・Claude Code 互換）。"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from uuid_extensions import uuid7

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import get_all_memories, get_connection, init_db, insert_memory


class TestAntigravityIsolation:
    def test_default_port_and_home_names(self):
        assert n3memory.DEFAULT_CONFIG["server_port"] == 18527
        assert n3memory.HOOK_KEY == "n3memorycore-free-antigravity"
        assert n3memory.OURS["PreInvocation"][0] == "n3mc-free-antigravity-hook"
        assert n3memory.OURS["Stop"][0] == "n3mc-free-antigravity-stop-hook"


class TestAntigravityTranscriptAndTurnKey:
    def test_transcript_extraction_and_full_fallback(self, tmp_path: Path):
        tr = tmp_path / "transcript.jsonl"
        tr_full = tmp_path / "transcript_full.jsonl"

        lines = [
            {"type": "USER_INPUT", "step_index": 1, "content": "<USER_REQUEST>最初の質問</USER_REQUEST>"},
            {"type": "PLANNER_RESPONSE", "step_index": 2, "content": "最初の回答（省略）", "truncated_fields": ["content"]},
            {"type": "USER_INPUT", "step_index": 3, "content": "<USER_REQUEST>二番目の質問</USER_REQUEST>"},
            {"type": "PLANNER_RESPONSE", "step_index": 4, "content": "   "},
            {"type": "PLANNER_RESPONSE", "step_index": 5, "content": "二番目の回答です"},
        ]
        tr.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
        tr_full.write_text(
            json.dumps({"type": "PLANNER_RESPONSE", "step_index": 2, "content": "最初の回答の完全版テキスト"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # PreInvocation 救出は最後から 1 つ前と最後の USER_INPUT の間のみ
        pre_reply, err1 = n3memory._extract_assistant_for_preinvocation(str(tr))
        assert err1 is None
        assert pre_reply == "最初の回答の完全版テキスト"

        # Stop は最後の USER_INPUT より後の空でない PLANNER_RESPONSE のみ
        stop_reply, err2 = n3memory._extract_assistant_for_stop(str(tr))
        assert err2 is None
        assert stop_reply == "二番目の回答です"

    def test_reinvocation_skips_duplicate_processing(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        tr = tmp_path / "transcript.jsonl"
        tr.write_text(
            json.dumps({"type": "USER_INPUT", "step_index": 10, "content": "<USER_REQUEST>テスト質問</USER_REQUEST>"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        payload1 = {
            "conversationId": "ag-conv-1",
            "hookEventName": "PreInvocation",
            "lastUserInput": "テスト質問",
            "invocationNum": 0,
            "transcriptPath": str(tr),
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload1, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        out1 = json.loads(capsys.readouterr().out)
        assert "injectSteps" in out1

        # 同一 step_index での呼び直し（invocationNum=1 および利用量上限後の invocationNum=0）
        for inv in (1, 0):
            payload_re = dict(payload1, invocationNum=inv)
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload_re, ensure_ascii=False)))
            assert n3memory.cmd_hook_submit() == 0
            out_re = json.loads(capsys.readouterr().out)
            assert out_re == {}

        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["agent_name"] == "antigravity"
        assert rows[0]["content"] == "[user] テスト質問"

    def test_user_input_fallback_from_transcript_user_request_tag(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        tr = tmp_path / "transcript.jsonl"
        tr.write_text(
            json.dumps(
                {
                    "type": "USER_INPUT",
                    "step_index": 1,
                    "content": "<USER_REQUEST>\nトランスクリプトからの質問\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta</ADDITIONAL_METADATA>",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        payload = {
            "conversationId": "ag-conv-fallback",
            "hookEventName": "PreInvocation",
            "invocationNum": 0,
            "transcriptPath": str(tr),
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        capsys.readouterr()

        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["content"] == "[user] トランスクリプトからの質問"


class TestConnectMode:
    def test_connect_mode_uses_remote_health_and_does_not_fallback_locally(self, tmp_path: Path, monkeypatch, capsys):
        remote_root = tmp_path / "remote_n3mc"
        (remote_root / ".memory").mkdir(parents=True)
        remote_db = remote_root / ".memory" / "n3memory.db"
        rc = get_connection(str(remote_db))
        init_db(rc)
        insert_memory(rc, str(uuid7()), "[user] remote record", "2026-01-01T00:00:00+00:00", "o-rem", None, turn_id="t-rem")
        rc.close()

        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18520
        cfg["connect_server_root"] = str(remote_root)
        Path(n3memory.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")

        # 相手が停止しているとき: ensure_server は False、ローカル DB には書かず失敗する
        assert n3memory.ensure_server(cfg) is False
        assert n3memory.cmd_buffer("should not save locally") == 1
        assert not os.path.exists(n3memory.DB_PATH)

        # --list は接続先 DB を mode=ro で直接読む
        assert n3memory.cmd_list() == 0
        out = capsys.readouterr().out
        assert "remote record" in out

        # 相手が起動しているとき（code_version が異なっても root 一致で OK）
        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda port, path, timeout=5.0: {"status": "ok", "root": str(remote_root), "code_version": "different_ver", "pid": 999},
        )
        assert n3memory.ensure_server(cfg) is True


class TestClaudeCodeDualCompatibility:
    def test_claude_code_payload_outputs_plain_markdown_and_claude_prefix(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        cc_payload = {
            "session_id": "cc-sess-1",
            "prompt": "Claude Code 互換の質問",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(cc_payload, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        out = capsys.readouterr().out
        assert out.startswith("# Recalled Memory Context")
        assert "injectSteps" not in out

        # Stop 保存も [claude] プレフィックス
        stop_payload = {
            "session_id": "cc-sess-1",
            "last_assistant_message": "Claude Code 互換の応答",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(stop_payload, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0

        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert any(r["content"] == "[user] Claude Code 互換の質問" and r["agent_name"] == "claude-code" for r in rows)
        assert any(r["content"] == "[claude] Claude Code 互換の応答" and r["agent_name"] == "claude-code" for r in rows)
