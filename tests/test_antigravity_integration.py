"""Antigravity 固有機能テスト（名前分離・hooks.json・turn_key/pending・transcript・Claude Code 二重互換）."""

from __future__ import annotations

import json
import os
from pathlib import Path

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import count_memories, get_all_memories, get_connection, init_db


def test_isolation_defaults():
    assert n3memory.AGENT_NAME == "antigravity"
    assert n3memory.HOOK_KEY == "n3memorycore-free-antigravity"
    assert n3memory.DEFAULT_CONFIG["server_port"] == 18527


def test_hooks_json_registration_and_legacy_cleanup():
    hooks_path = Path(os.environ["N3MC_HOOKS_CONFIG_PATH"])
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(
        json.dumps(
            {
                "other-plugin": {"PreInvocation": [{"type": "command", "command": "other-tool"}]},
                "n3memorycore": {
                    "PreInvocation": [{"type": "command", "command": "n3mc-hook"}],
                    "Stop": [{"type": "command", "command": "n3mc-stop-hook"}],
                },
            }
        ),
        encoding="utf-8",
    )
    assert n3memory.cmd_init() == 0
    saved = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert "other-plugin" in saved
    assert "n3memorycore" not in saved
    assert n3memory.HOOK_KEY in saved
    assert saved[n3memory.HOOK_KEY]["PreInvocation"][0]["timeout"] == 120
    assert saved[n3memory.HOOK_KEY]["Stop"][0]["timeout"] == 120


def test_turn_key_reinvocation_suppression_and_repeat_prompt(monkeypatch, capsys):
    monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)

    # 1回目（initialNumSteps=1）
    ev1 = json.dumps(
        {
            "conversationId": "ag-1",
            "hookEventName": "PreInvocation",
            "lastUserInput": "同じ質問",
            "invocationNum": 0,
            "initialNumSteps": 1,
        }
    )
    assert n3memory.cmd_hook_submit(ev1) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert "injectSteps" in out1

    # 同じ位置（initialNumSteps=1）での再呼び出し → {} で抑止
    assert n3memory.cmd_hook_submit(ev1) == 0
    assert capsys.readouterr().out.strip() == "{}"

    # ツールループ呼び直し（invocationNum=1, 位置なし）→ {} で抑止
    ev_loop = json.dumps(
        {
            "conversationId": "ag-1",
            "hookEventName": "PreInvocation",
            "lastUserInput": "同じ質問",
            "invocationNum": 1,
        }
    )
    assert n3memory.cmd_hook_submit(ev_loop) == 0
    assert capsys.readouterr().out.strip() == "{}"

    # 新しいターン（位置なし、invocationNum=0）は同一文でも抑止されない
    ev_fresh = json.dumps(
        {
            "conversationId": "ag-1",
            "hookEventName": "PreInvocation",
            "lastUserInput": "同じ質問",
            "invocationNum": 0,
        }
    )
    assert n3memory.cmd_hook_submit(ev_fresh) == 0
    out_fresh = json.loads(capsys.readouterr().out)
    assert "injectSteps" in out_fresh


def test_transcript_jsonl_and_full_fallback(tmp_path: Path):
    tpath = tmp_path / "transcript.jsonl"
    fpath = tmp_path / "transcript_full.jsonl"
    # U+2028 を含むテキストと truncated_fields
    tpath.write_text(
        "\n".join(
            [
                json.dumps({"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>質問1</USER_REQUEST>"}),
                json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": "切り詰め...", "truncated_fields": ["content"]}),
                json.dumps({"type": "USER_INPUT", "step_index": 2, "content": "<USER_REQUEST>質問2</USER_REQUEST>"}),
                json.dumps({"type": "PLANNER_RESPONSE", "step_index": 3, "content": "回答2\u2028続き"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fpath.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": "完全な回答1の本文"}) + "\n",
        encoding="utf-8",
    )

    assert n3memory._extract_assistant_for_preinvocation(str(tpath)) == "完全な回答1の本文"
    assert n3memory._extract_assistant_for_stop(str(tpath)) == "回答2\u2028続き"


def test_turn_id_write_failure_isolation(monkeypatch):
    monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
    n3memory._write_turn_id("ag-fail", "old-stale-tid")

    # PreInvocation で _write_turn_id が失敗しても turn_pending が残り、Stop が古い turn_id を使わない
    monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
    ev = json.dumps(
        {"conversationId": "ag-fail", "hookEventName": "PreInvocation", "lastUserInput": "新しい発言", "initialNumSteps": 5}
    )
    assert n3memory.cmd_hook_submit(ev) == 0
    pending = n3memory._read_turn_pending("ag-fail")
    assert pending is not None and pending["turn_id"] != "old-stale-tid"

    # Stop でも _write_turn_id が失敗すれば保存をスキップし exit 1
    ev_stop = json.dumps({"conversationId": "ag-fail", "hookEventName": "Stop", "last_assistant_message": "返答"})
    assert n3memory.cmd_save_antigravity_turn(ev_stop) == 1
    conn = get_connection(n3memory.DB_PATH)
    rows = get_all_memories(conn)
    assert all(r["turn_id"] != "old-stale-tid" for r in rows)
    conn.close()


def test_claude_code_dual_compatibility(monkeypatch, capsys):
    monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
    ev = json.dumps({"session_id": "cc-1", "prompt": "Claude Code 互換入力"})
    assert n3memory.cmd_hook_submit(ev) == 0
    out = capsys.readouterr().out
    # Claude Code 互換は生の Markdown（injectSteps なし）
    assert out.startswith("# Recalled Memory Context")

    ev_stop = json.dumps({"session_id": "cc-1", "last_assistant_message": "Claude 応答"})
    assert n3memory.cmd_save_antigravity_turn(ev_stop) == 0
    assert capsys.readouterr().out == ""

    conn = get_connection(n3memory.DB_PATH)
    rows = get_all_memories(conn)
    assert any(r["agent_name"] == "claude-code" and r["content"].startswith("[claude]") for r in rows)
    conn.close()
