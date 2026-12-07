"""Layer 5: meta 表・--reembed・--recall-thread・除外・反復記号・ローカルスナップショット（モデル不要）。"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest
from uuid_extensions import uuid7

from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3mc_stop_hook, n3memory
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import (
    FTS_TEXT_RULES,
    count_memories,
    delete_meta,
    get_all_memories,
    get_connection,
    get_meta,
    init_db,
    insert_memory,
    search_fts_bigram,
    set_meta,
    vec_table_dim,
)
from n3memorycore_free_antigravity.core.processor import render_memory_context


class TestMetaTable:
    def test_init_creates_meta_and_repair_populates_keys(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
        insert_memory(conn, str(uuid7()), "記憶テスト", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("m"))
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        n3memory.api_repair()

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert get_meta(c2, "fts_punct_cleaned") == "1"
            assert get_meta(c2, "fts_bigram") == "1"
            assert get_meta(c2, "embed_model") == n3memory.DEFAULT_CONFIG["embed_model"]
            assert get_meta(c2, "embed_dim") == "768"
        finally:
            c2.close()

    def test_old_db_beside_legacy_marker_still_backfills_bigram(self, monkeypatch, dummy_vec):
        Path(n3memory.MEMORY_DIR, "fts_bigram_v1").write_text("1", encoding="utf-8")
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        rowid = insert_memory(conn, str(uuid7()), "記憶の古い行", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("old"))
        conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rowid,))
        conn.commit()
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        n3memory.api_repair()

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert c2.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone() is not None
        finally:
            c2.close()

    def test_embed_model_mismatch_notice_and_vec_model_txt(self, monkeypatch, dummy_vec):
        Path(n3memory.MEMORY_DIR, "vec_model.txt").write_text("legacy/model-v1", encoding="utf-8")
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        insert_memory(conn, str(uuid7()), "vec row", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("v"))
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        n3memory.api_repair()
        notices = n3memory._read_notices_unlocked()
        assert "embed_model_mismatch" in notices

        # 一致させると消える
        n3memory._SERVER_CONFIG["embed_model"] = "legacy/model-v1"
        n3memory.api_repair()
        assert "embed_model_mismatch" not in n3memory._read_notices_unlocked()


class TestReembed:
    def test_reembed_384_dim_and_dim_mismatch_and_resume(self, monkeypatch, dummy_vec, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        r1 = insert_memory(conn, str(uuid7()), "record one", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("1"))
        r2 = insert_memory(conn, str(uuid7()), "record two", "2026-01-01T00:00:01+00:00", "o1", dummy_vec("2"))
        # 384 次元の表に作り直す
        conn.execute("DROP TABLE memories_vec")
        conn.execute("CREATE VIRTUAL TABLE memories_vec USING vec0(embedding float[384])")
        delete_meta(conn, "embed_model", commit=False)
        delete_meta(conn, "embed_dim", commit=False)
        delete_meta(conn, "embed_model_at", commit=True)
        conn.close()

        cfg = n3memory._load_config()
        cfg["embed_model"] = "test/model-384"
        Path(n3memory.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")

        # まず次元違い（768）で exit 1
        monkeypatch.setattr(n3memory, "embed_passage", lambda t, model_name=None: dummy_vec(t, dim=768))
        assert n3memory.cmd_reembed() == 1

        # 384 次元モデルで成功
        monkeypatch.setattr(n3memory, "embed_passage", lambda t, model_name=None: dummy_vec(t, dim=384))
        assert n3memory.cmd_reembed() == 0

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert vec_table_dim(c2) == 384
            assert c2.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0] == 2
            assert get_meta(c2, "embed_dim") == "384"
            assert get_meta(c2, "embed_model") == "test/model-384"
            # cursor から再開できること
            set_meta(c2, "reembed_model", "test/model-384", commit=False)
            set_meta(c2, "reembed_cursor", str(r1), commit=True)
        finally:
            c2.close()

        embedded_texts = []

        def _track_embed(t, model_name=None):
            embedded_texts.append(t)
            return dummy_vec(t, dim=384)

        monkeypatch.setattr(n3memory, "embed_passage", _track_embed)
        assert n3memory.cmd_reembed() == 0
        # probe + record two のみ（record one はスキップ）
        assert "record one" not in embedded_texts
        assert "record two" in embedded_texts


class TestRecallThreadSession:
    def test_interleaved_sessions_and_no_session_and_jsonl(self, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        seq = [
            ("a1", "sess-A", "A turn 1"),
            ("b1", "sess-B", "B turn 1"),
            ("a2", "sess-A", "A turn 2"),
            ("b2", "sess-B", "B turn 2"),
            ("a3", "sess-A", "A turn 3"),
            ("orphan", None, "No session turn"),
        ]
        for idx, (tid, sid, txt) in enumerate(seq):
            insert_memory(
                conn, str(uuid7()), txt, f"2026-01-01T00:00:0{idx}+00:00", "o1", None, session_id=sid, turn_id=tid
            )
        conn.close()

        assert n3memory.cmd_recall_thread("a2", before=1, after=1, fmt="tsv") == 0
        out = capsys.readouterr().out
        assert "A turn 1" in out and "A turn 2" in out and "A turn 3" in out
        assert "B turn 1" not in out and "B turn 2" not in out
        assert "Total: 3 records" in out

        assert n3memory.cmd_recall_thread("orphan", before=2, after=2, fmt="tsv") == 0
        out2 = capsys.readouterr().out
        assert "No session turn" in out2 and "Total: 1 records" in out2

        assert n3memory.cmd_recall_thread("a2", before=0, after=0, fmt="jsonl") == 0
        j_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
        assert len(j_lines) == 1
        assert set(j_lines[0].keys()) == {"id", "timestamp", "agent_name", "turn_id", "content"}

    def test_twelve_turns_batched_by_8(self, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        for i in range(12):
            insert_memory(
                conn,
                str(uuid7()),
                f"turn {i}",
                f"2026-01-01T00:{i:02d}:00+00:00",
                "o1",
                None,
                session_id="big-sess",
                turn_id=f"t-{i}",
            )
        conn.close()
        assert n3memory.cmd_recall_thread("t-6", before=10, after=10, fmt="tsv") == 0
        out = capsys.readouterr().out
        assert "Total: 12 records" in out


class TestExclusion:
    def test_refusals_and_secrets_detected(self):
        assert exclusion.is_save_refusal("この会話の保存はやめてください")
        assert exclusion.is_save_refusal("覚えないでください")
        assert exclusion.is_save_refusal("Please don’t save this reply")
        assert exclusion.is_save_refusal("off the record")
        assert exclusion.is_save_refusal("hello\u2028Please don't save this turn")

        # 非拒否（実装依頼・質問）
        assert not exclusion.is_save_refusal("この関数は結果を保存しないで返すように直して")
        assert not exclusion.is_save_refusal("Why does the hook never save the reply when the server is down?")
        assert not exclusion.is_save_refusal("ok")

        # 資格情報
        assert exclusion.has_secrets("-----BEGIN RSA PRIVATE KEY-----\nabc")
        assert exclusion.has_secrets("token is sk-ant-api03-1234567890abcdef123456")
        assert exclusion.has_secrets("ghp_1234567890abcdefghij1234567890")
        assert exclusion.has_secrets('{"api_key": "MyS3cr3t!Key99"}')
        assert exclusion.has_secrets("password: `aB3$ef99`")
        assert exclusion.payload_has_secrets({"metadata": {"secret": "AbCd1234!xyz"}})

        # 非資格情報（ダミー・環境変数・説明文・通常の語）
        assert not exclusion.has_secrets("api_key: $OPENAI_API_KEY")
        assert not exclusion.has_secrets("api_key: xxxxxxxxxxxx")
        assert not exclusion.has_secrets("API key: 環境変数から読みます")
        assert not exclusion.has_secrets("the password: required field is missing")
        assert not exclusion.has_secrets("api_key: string in the OpenAPI schema")

    def test_end_to_end_exclusion_hides_user_and_reply(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)

        def _inproc_hook(payload_dict):
            raw = json.dumps(payload_dict, ensure_ascii=False)
            monkeypatch.setattr("sys.stdin", io.StringIO(raw))

            def _fake_run(cmd, input=None, **kw):
                monkeypatch.setattr("sys.stdin", io.StringIO(input or ""))
                if "--hook-submit" in cmd:
                    rc = n3memory.cmd_hook_submit()
                elif "--save-antigravity-turn" in cmd:
                    rc = n3memory.cmd_save_turn()
                else:
                    rc = 0
                return subprocess.CompletedProcess(cmd, rc)

            monkeypatch.setattr(subprocess, "run", _fake_run)
            with pytest.raises(SystemExit):
                if payload_dict.get("hookEventName") == "Stop":
                    n3mc_stop_hook.main()
                else:
                    n3mc_hook.main()

        # 保存拒否の発言
        _inproc_hook(
            {
                "conversationId": "excl-s1",
                "hookEventName": "PreInvocation",
                "lastUserInput": "この会話の保存はやめてください 秘密の数字998877",
            }
        )
        out = capsys.readouterr().out
        assert "excluded from memory" in out
        assert "998877" not in out

        # 同じターンの Stop 応答
        _inproc_hook(
            {
                "conversationId": "excl-s1",
                "hookEventName": "Stop",
                "last_assistant_message": "了解しました。秘密の返答554433です。",
            }
        )
        capsys.readouterr()

        # 次のターンで last_assistant_message として来ても除外され、新発言は保存される
        _inproc_hook(
            {
                "conversationId": "excl-s1",
                "hookEventName": "PreInvocation",
                "lastUserInput": "通常の質問です",
                "last_assistant_message": "了解しました。秘密の返答554433です。",
            }
        )

        conn = get_connection(n3memory.DB_PATH)
        contents = [r["content"] for r in get_all_memories(conn)]
        conn.close()
        assert not any("998877" in c or "554433" in c for c in contents)
        assert any("通常の質問です" in c for c in contents)

        audit_txt = Path(n3mc_hook.AUDIT_LOG).read_text(encoding="utf-8")
        assert "998877" not in audit_txt
        assert "554433" not in audit_txt

    def test_empty_turn_skip_marker_does_not_poison_subsequent_turns(self, monkeypatch, capsys):
        """初回ターンで turn_id 書き込み失敗により空 turn_id の skip_ マーカーが作られても、
        以降の通常ターンの AI 応答が除外され続けないことを検証する。
        """
        orig_write_turn_id = n3memory._write_turn_id
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)

        # Turn 1: 保存拒否かつ _write_turn_id が失敗 → 空 turn_id の skip_ マーカーが作られる
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sid, tid: False)
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(
                json.dumps(
                    {
                        "conversationId": "poison-check-1",
                        "hookEventName": "PreInvocation",
                        "lastUserInput": "この会話の保存はやめてください 900100",
                    },
                    ensure_ascii=False,
                )
            ),
        )
        assert n3memory.cmd_hook_submit() == 0
        capsys.readouterr()

        # Turn 1 Stop: turn_id ファイルがないため空マーカーで除外される
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(
                json.dumps(
                    {
                        "conversationId": "poison-check-1",
                        "hookEventName": "Stop",
                        "last_assistant_message": "除外されるべき返答 900200",
                    },
                    ensure_ascii=False,
                )
            ),
        )
        assert n3memory.cmd_save_turn() == 0

        # Turn 2: _write_turn_id が復旧し、通常の質問と応答を行う（monkeypatch.undo() は禁止のため元関数を戻す）
        monkeypatch.setattr(n3memory, "_write_turn_id", orig_write_turn_id)
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(
                json.dumps(
                    {
                        "conversationId": "poison-check-1",
                        "hookEventName": "PreInvocation",
                        "lastUserInput": "二ターン目の通常の質問",
                    },
                    ensure_ascii=False,
                )
            ),
        )
        assert n3memory.cmd_hook_submit() == 0
        capsys.readouterr()

        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(
                json.dumps(
                    {
                        "conversationId": "poison-check-1",
                        "hookEventName": "Stop",
                        "last_assistant_message": "二ターン目の通常の返答です",
                    },
                    ensure_ascii=False,
                )
            ),
        )
        assert n3memory.cmd_save_turn() == 0

        conn = get_connection(n3memory.DB_PATH)
        contents = [r["content"] for r in get_all_memories(conn)]
        conn.close()
        assert not any("900100" in c or "900200" in c for c in contents)
        assert "[user] 二ターン目の通常の質問" in contents
        assert "[assistant] 二ターン目の通常の返答です" in contents

    def test_transcript_only_secret_on_stop_skips_stop_audit_and_db_and_rescue(self, tmp_path: Path, monkeypatch, capsys):
        """Stop の応答が transcriptPath にのみ存在し秘密を含む場合、Stop 監査行・DB・次回補完のすべてから除かれる。"""
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        tr = tmp_path / "transcript.jsonl"
        tr.write_text(
            "\n".join(
                [
                    json.dumps({"type": "USER_INPUT", "step_index": 1, "content": "<USER_REQUEST>キーを発行して</USER_REQUEST>"}, ensure_ascii=False),
                    json.dumps({"type": "PLANNER_RESPONSE", "step_index": 2, "content": "発行しました: sk-ant-api03-ABCDEF1234567890abcdef"}, ensure_ascii=False),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        n3memory._write_turn_id("tr-sec-1", "turn-sec-1")

        stop_payload = {
            "conversationId": "tr-sec-1",
            "hookEventName": "Stop",
            "lastUserInput": "キーを発行して",
            "transcriptPath": str(tr),
        }
        raw_stop = json.dumps(stop_payload, ensure_ascii=False)
        monkeypatch.setattr("sys.stdin", io.StringIO(raw_stop))

        def _fake_run(cmd, input=None, **kw):
            monkeypatch.setattr("sys.stdin", io.StringIO(input or ""))
            if "--save-antigravity-turn" in cmd:
                return subprocess.CompletedProcess(cmd, n3memory.cmd_save_turn())
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(subprocess, "run", _fake_run)
        with pytest.raises(SystemExit) as exc:
            n3mc_stop_hook.main()
        assert exc.value.code == 0
        capsys.readouterr()

        # Stop の audit.log は書かれない
        if os.path.exists(n3mc_stop_hook.AUDIT_LOG):
            audit_lines = Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8")
            assert '"hook": "Stop"' not in audit_lines

        # DB にも保存されない
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        assert get_all_memories(conn) == []
        conn.close()

    def test_unwritable_turn_id_and_prev_marker_emits_notice(self, monkeypatch):
        """turn_id 書き込み失敗かつ prev_marked 失敗時は、marker_ok が True でも警告通知を返す。"""
        calls = []

        def _selective_marker(sid, tid, memory_dir=None):
            calls.append(tid)
            # skip_tid 用は True だが prev_turn_id 用は False
            return tid.startswith("skip-")

        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sid, tid: False)
        monkeypatch.setattr(exclusion, "write_skip_marker", _selective_marker)
        recorded, notices = n3memory._record_turn_exclusion("s-unw", "prev-tid-1")
        assert recorded is False
        assert any("could not be recorded" in n for n in notices)


class TestIterationMarkCjk:
    def test_repair_rebuilds_version_2_for_iteration_mark(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        set_meta(conn, "fts_text_rules", "2", commit=True)
        rowid = insert_memory(conn, str(uuid7()), "佐々木さんは時々来ます", "2026-01-01T00:00:00+00:00", "o1", dummy_vec("s"))
        # 旧ルールを模擬してバイグラムを壊しておく
        conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rowid,))
        conn.execute("INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)", (rowid, "佐 木さ さん"))
        conn.commit()
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        r1 = n3memory.api_repair()
        assert r1["count"] >= 1
        r2 = n3memory.api_repair()
        assert r2["count"] == 0

        c2 = get_connection(n3memory.DB_PATH)
        try:
            assert get_meta(c2, "fts_text_rules") == FTS_TEXT_RULES
            assert len(search_fts_bigram(c2, "佐々木")) == 1
            assert len(search_fts_bigram(c2, "時々")) == 1
        finally:
            c2.close()


class TestBigramRepair:
    def test_missing_bigram_only_repaired_with_max_records(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        set_meta(conn, "fts_punct_cleaned", "1", commit=False)
        set_meta(conn, "fts_text_rules", FTS_TEXT_RULES, commit=True)
        for i in range(3):
            r = insert_memory(conn, str(uuid7()), f"記憶テスト{i}", f"2026-01-01T00:00:0{i}+00:00", "o1", dummy_vec(str(i)))
            conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (r,))
        conn.commit()
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        res1 = n3memory.api_repair(n3memory.RepairRequest(max_records=2))
        assert res1["count"] == 2
        res2 = n3memory.api_repair(n3memory.RepairRequest(max_records=2))
        assert res2["count"] == 1


class TestModelSnapshot:
    def test_fallback_to_local_snapshot(self, monkeypatch):
        calls = []

        class _FakeST:
            def __init__(self, arg):
                calls.append(arg)
                if arg == "org/model":
                    raise RuntimeError("offline")

        import sentence_transformers
        import huggingface_hub

        monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeST)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, local_files_only=True: "/local/snap")
        m = processor._load_model("org/model")
        assert isinstance(m, _FakeST)
        assert calls == ["org/model", "/local/snap"]

        monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, local_files_only=True: (_ for _ in ()).throw(RuntimeError("no snap")))
        with pytest.raises(RuntimeError, match="offline"):
            processor._load_model("org/model")


class TestHitTurnId:
    def test_turn_id_shown_for_strong_and_weak_and_omitted_when_none(self):
        data = {
            "results": [
                {"id": "1", "content": "strong", "score": 0.9, "timestamp": "2026-01-01T00:00:00+00:00", "turn_id": "t-strong", "agent_name": "antigravity", "weak": False},
                {"id": "2", "content": "no turn", "score": 0.8, "timestamp": "2026-01-01T00:00:01+00:00", "turn_id": None, "agent_name": "antigravity", "weak": False},
                {"id": "3", "content": "weak", "score": 0.3, "timestamp": "2026-01-01T00:00:02+00:00", "turn_id": "t-weak", "agent_name": "antigravity", "weak": True},
            ],
            "pairs": {},
            "pairs_omitted": {},
        }
        md = render_memory_context("q", data)
        assert "turn=t-strong" in md
        assert "turn=t-weak" in md
        assert "turn=None" not in md


class TestFtsTextRules:
    def test_repair_rebuilds_fts_text_rules_with_cursor(self, monkeypatch, dummy_vec):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        set_meta(conn, "fts_punct_cleaned", "1", commit=True)
        for i in range(3):
            r = insert_memory(conn, str(uuid7()), f"[claude] 本文{i}", f"2026-01-01T00:00:0{i}+00:00", "o1", dummy_vec(str(i)))
            conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (r,))
            conn.execute("INSERT INTO memories_fts(rowid, content) VALUES (?, ?)", (r, f"claude 本文{i}"))
        conn.commit()
        conn.close()

        monkeypatch.setattr(n3memory, "embed_passage", lambda t: dummy_vec(t))
        n3memory.api_repair(n3memory.RepairRequest(max_records=2))
        c1 = get_connection(n3memory.DB_PATH)
        assert get_meta(c1, "fts_text_cursor") is not None
        assert get_meta(c1, "fts_text_rules") is None
        c1.close()

        n3memory.api_repair(n3memory.RepairRequest(max_records=10))
        c2 = get_connection(n3memory.DB_PATH)
        assert get_meta(c2, "fts_text_rules") == FTS_TEXT_RULES
        assert get_meta(c2, "fts_text_cursor") is None
        c2.close()
