"""Layer 5: meta テーブル・--reembed・--recall-thread・保存拒否/資格情報除外テスト（§7 test_index_meta.py）."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import pytest

from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3mc_stop_hook, n3memory
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import (
    FTS_TEXT_RULES,
    count_memories,
    delete_meta,
    get_connection,
    get_meta,
    init_db,
    insert_memory,
    search_fts_bigram,
    set_meta,
)
from tests.conftest import fake_embed


class TestMetaTable:
    def test_meta_and_model_mismatch_notice(self, tmp_path: Path):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='meta'").fetchone() is not None
        insert_memory(conn, "id1", "テスト記録", "2026-01-01T00:00:00+00:00", "own1", fake_embed("テスト記録"))

        # vec_model.txt がある状態で初回 repair すると embed_model に取り込まれ、不一致なら通知が出る
        (Path(n3memory.MEMORY_DIR) / "vec_model.txt").write_text("old/model-v1\n", encoding="utf-8")
        cfg = n3memory._load_config()
        n3memory._run_repair(conn, cfg)
        assert get_meta(conn, "embed_model") == "old/model-v1"
        assert get_meta(conn, "fts_punct_cleaned") == "1"
        assert get_meta(conn, "fts_bigram") == "1"
        notices = n3memory._take_notices()
        assert any("n3mc-free-antigravity --reembed" in m for m in notices)

        # 一致させると通知が消える
        set_meta(conn, "embed_model", cfg["embed_model"])
        n3memory._run_repair(conn, cfg)
        assert "embed_model_mismatch" not in n3memory._read_notices_unlocked()
        conn.close()


class TestReembed:
    def test_reembed_custom_dim_and_mismatch_refusal(self, monkeypatch, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        insert_memory(conn, "id1", "record one", "2026-01-01T00:00:00+00:00", "own1", None)
        conn.execute("DROP TABLE memories_vec")
        conn.execute("CREATE VIRTUAL TABLE memories_vec USING vec0(embedding float[384])")
        for k in ("embed_model", "embed_dim", "embed_model_at"):
            delete_meta(conn, k)
        conn.commit()
        conn.close()

        # 384 次元ダミーモデルなら成功
        monkeypatch.setattr(n3memory, "embed_passage", lambda t: fake_embed(t, dim=384))
        assert n3memory.cmd_reembed() == 0
        conn = get_connection(n3memory.DB_PATH)
        assert get_meta(conn, "embed_dim") == "384"
        assert conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0] == 1
        conn.close()

        # 次元違い（768 次元）は変更せず exit 1
        monkeypatch.setattr(n3memory, "embed_passage", lambda t: fake_embed(t, dim=768))
        assert n3memory.cmd_reembed() == 1
        assert "384" in capsys.readouterr().err


class TestRecallThreadSession:
    def test_session_scoped_and_many_turns(self, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        seq = [("a1", "A"), ("b1", "B"), ("a2", "A"), ("b2", "B"), ("a3", "A")]
        for i, (tid, sess) in enumerate(seq):
            insert_memory(
                conn,
                f"id-{tid}",
                f"[user] msg {tid}",
                f"2026-01-01T00:00:0{i}+00:00",
                "own1",
                None,
                agent_name="antigravity",
                session_id=sess,
                turn_id=tid,
            )
        # session_id なし起点
        insert_memory(
            conn,
            "id-nosess",
            "[user] orphan",
            "2026-01-01T00:01:00+00:00",
            "own1",
            None,
            session_id=None,
            turn_id="nosess",
        )
        conn.close()

        assert n3memory.cmd_recall_thread("a2", before_n=1, after_n=1, fmt="tsv") == 0
        out = capsys.readouterr().out
        assert "msg a1" in out and "msg a2" in out and "msg a3" in out
        assert "msg b1" not in out and "msg b2" not in out

        assert n3memory.cmd_recall_thread("nosess", before_n=2, after_n=2, fmt="jsonl") == 0
        lines = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines()]
        assert [ln["turn_id"] for ln in lines] == ["nosess"]


class TestExclusion:
    def test_save_refusals_and_non_refusals(self):
        # 拒否されるべき例
        assert exclusion.is_save_refusal("この会話の保存はやめてください") is True
        assert exclusion.is_save_refusal("覚えないでください") is True
        assert exclusion.is_save_refusal("Please don’t save this reply") is True
        assert exclusion.is_save_refusal("off the record") is True
        assert exclusion.is_save_refusal("このファイルの説明です。この会話は保存しないでください。") is True
        assert exclusion.is_save_refusal("このファイルの説明です。\nこの会話は保存しないでください。") is True

        # 拒否ではない例（保存されるべき）
        assert exclusion.is_save_refusal("この関数は結果を保存しないで返すように直して") is False
        assert exclusion.is_save_refusal("このファイルには保存しないで、標準出力に出してください。") is False
        assert exclusion.is_save_refusal("一時ファイルには保存しないで、標準出力に出してください。") is False
        assert exclusion.is_save_refusal("Don't save it to disk, just print the result.") is False
        assert exclusion.is_save_refusal("Never store it in plain text.") is False
        assert exclusion.is_save_refusal("Why does the hook never save the reply when the server is down?") is False
        assert exclusion.is_save_refusal("ok") is False

    def test_credentials_and_non_secrets(self):
        # 秘密として除外される例
        assert exclusion.has_secrets("-----BEGIN RSA PRIVATE KEY-----\nabc") is True
        assert exclusion.has_secrets("token: sk-1234567890abcdef1234567890") is True
        assert exclusion.has_secrets('{"api_key": "Abc123!xyz"}') is True
        assert exclusion.has_secrets("パスワード：Xk9mQ2vLp") is True
        assert exclusion.has_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc") is True

        # 秘密ではない例（保存されるべき）
        assert exclusion.has_secrets("the password: required field is missing") is False
        assert exclusion.has_secrets("api_key: string in the OpenAPI schema") is False
        assert exclusion.has_secrets("max_token = 128000") is False
        assert exclusion.has_secrets("token = get_token()") is False
        assert exclusion.has_secrets('token = response.json()["token"]') is False
        assert exclusion.has_secrets("token: Optional[str]") is False
        assert exclusion.has_secrets("api_key = xxxxxx") is False
        assert exclusion.has_secrets("API key: 環境変数から読みます") is False

    def test_entry_point_and_hook_submit_end_to_end(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", n3memory.cmd_hook_submit)
        monkeypatch.setattr(n3mc_stop_hook, "_run_save_turn", n3memory.cmd_save_antigravity_turn)
        monkeypatch.setattr(n3mc_stop_hook, "_run_stop", lambda _: 0)

        # 保存拒否プロンプト（テキスト配列形式）
        ev1 = json.dumps(
            {
                "conversationId": "ex-1",
                "hookEventName": "PreInvocation",
                "lastUserInput": [{"type": "text", "text": "この会話の保存はやめてください"}],
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev1.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        out = capsys.readouterr().out
        assert exclusion.EXCLUSION_NOTICE in out
        # 拒否されたユーザー本文が監査ログ本文に漏れていないこと（マーカー書き込み失敗時のメタデータ行のみ許容）
        if Path(n3mc_hook.AUDIT_LOG).exists():
            audit_lines = [
                json.loads(ln)
                for ln in Path(n3mc_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert all(r.get("stage") == "exclusion_write_failed" and "payload" not in r for r in audit_lines)

        # 同じターンの Stop 応答も除外される
        ev2 = json.dumps(
            {"conversationId": "ex-1", "hookEventName": "Stop", "last_assistant_message": "秘密の返答"}
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev2.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        if Path(n3mc_stop_hook.AUDIT_LOG).exists():
            audit_text = Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8")
            assert "秘密の返答" not in audit_text
            assert "この会話は保存しないでください" not in audit_text

        # 返答文中の "Never store it in plain text." では応答を落とさない
        n3memory._write_turn_id("ex-2", "normal-tid")
        rc = n3memory.cmd_save_antigravity_turn(
            json.dumps(
                {
                    "conversationId": "ex-2",
                    "hookEventName": "Stop",
                    "last_assistant_message": "Never store it in plain text. Use a vault instead.",
                }
            )
        )
        assert rc == 0
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()

    def test_first_turn_exclusion_with_turn_id_write_failure_and_transcript_secret_on_stop(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", n3memory.cmd_hook_submit)
        monkeypatch.setattr(n3mc_stop_hook, "_run_save_turn", n3memory.cmd_save_antigravity_turn)
        monkeypatch.setattr(n3mc_stop_hook, "_run_stop", lambda _: 0)

        # 初回ターンで _write_turn_id が失敗しても空 turn_id の skip_ マーカーで Stop 応答・監査が両方ブロックされる
        orig_write_tid = n3memory._write_turn_id
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
        ev_pre1 = json.dumps(
            {
                "conversationId": "ex-first-fail",
                "hookEventName": "PreInvocation",
                "lastUserInput": "この会話は保存しないでください",
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_pre1.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        tpath1 = tmp_path / "t1.jsonl"
        tpath1.write_text(
            "\n".join(
                [
                    json.dumps({"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>この会話は保存しないでください</USER_REQUEST>"}),
                    json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": "初回除外ターンの応答本文"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ev_stop1 = json.dumps(
            {
                "conversationId": "ex-first-fail",
                "hookEventName": "Stop",
                "transcriptPath": str(tpath1),
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_stop1.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        assert count_memories(conn) == 0
        conn.close()
        audit_text = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8") if Path(n3memory.AUDIT_LOG).exists() else ""
        assert "初回除外ターンの応答本文" not in audit_text
        assert "この会話は保存しないでください" not in audit_text

        # 次ターンで _write_turn_id が復旧すれば通常どおり保存される
        monkeypatch.setattr(n3memory, "_write_turn_id", orig_write_tid)
        ev_pre2 = json.dumps(
            {
                "conversationId": "ex-first-fail",
                "hookEventName": "PreInvocation",
                "lastUserInput": "通常の質問です",
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_pre2.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # Stop の応答本文が transcriptPath のみにあり、そこにだけ秘密が含まれる場合も Stop 監査・DB 保存ともに除外される
        tpath2 = tmp_path / "t2.jsonl"
        secret_reply = "Here is your key: sk-1234567890abcdef1234567890"
        tpath2.write_text(
            "\n".join(
                [
                    json.dumps({"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>通常の質問です</USER_REQUEST>"}),
                    json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": secret_reply}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        Path(n3memory.AUDIT_LOG).unlink(missing_ok=True)
        ev_stop2 = json.dumps(
            {
                "conversationId": "ex-first-fail",
                "hookEventName": "Stop",
                "transcriptPath": str(tpath2),
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_stop2.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        # Stop 監査本文に秘密応答が書かれておらず、DB にも秘密応答が保存されていないこと
        # （長いパス環境等でマーカー単独書き込みが失敗した場合でも本文なしメタデータ行のみ許容）
        if Path(n3mc_stop_hook.AUDIT_LOG).exists():
            audit_lines = [
                json.loads(ln)
                for ln in Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert all("payload" not in r and "raw" not in r for r in audit_lines)
            assert secret_reply not in Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8")
        conn = get_connection(n3memory.DB_PATH)
        rows = [r[0] for r in conn.execute("SELECT content FROM memories").fetchall()]
        conn.close()
        assert rows == ["[user] 通常の質問です"]


class TestIterationMarkCjk:
    def test_rebuild_finds_sasaki_and_tokidoki(self, db_conn, dummy_vec):
        insert_memory(db_conn, "id1", "佐々木さんは時々来ます", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        set_meta(db_conn, "fts_text_rules", "2")
        cfg = dict(n3memory.DEFAULT_CONFIG)
        n3memory._run_repair(db_conn, cfg)
        assert get_meta(db_conn, "fts_text_rules") == FTS_TEXT_RULES
        assert len(search_fts_bigram(db_conn, "佐々木")) == 1
        assert len(search_fts_bigram(db_conn, "時々")) == 1


class TestBigramRepair:
    def test_missing_bigram_repaired_with_max_records(self, db_conn, dummy_vec):
        for i in range(4):
            rid = insert_memory(db_conn, f"id{i}", f"記憶テスト{i}", f"2026-01-01T00:00:0{i}+00:00", "own1", dummy_vec)
            db_conn.execute("DELETE FROM memories_fts_bi WHERE rowid=?", (rid,))
        set_meta(db_conn, "fts_punct_cleaned", "1")
        set_meta(db_conn, "fts_text_rules", FTS_TEXT_RULES)
        db_conn.commit()
        cfg = dict(n3memory.DEFAULT_CONFIG)
        c1 = n3memory._run_repair(db_conn, cfg, max_records=2)
        c2 = n3memory._run_repair(db_conn, cfg, max_records=2)
        assert c1 == 2 and c2 == 2
        assert db_conn.execute("SELECT COUNT(*) FROM memories_fts_bi").fetchone()[0] == 4


class TestModelSnapshot:
    def test_fallback_to_local_snapshot(self, monkeypatch):
        calls: list[str] = []

        class _FakeST:
            def __init__(self, name_or_path: str):
                calls.append(name_or_path)
                if name_or_path == "org/model":
                    raise RuntimeError("network offline")

        import types

        fake_st_mod = types.SimpleNamespace(SentenceTransformer=_FakeST)
        fake_hf_mod = types.SimpleNamespace(snapshot_download=lambda name, local_files_only=True: "/local/snap")
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_st_mod)
        monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf_mod)

        m = processor._load_model("org/model")
        assert isinstance(m, _FakeST)
        assert calls == ["org/model", "/local/snap"]


class TestHitTurnId:
    def test_turn_id_rendered_in_headings(self):
        data = {
            "results": [
                {
                    "id": "r1",
                    "content": "strong",
                    "score": 0.9,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "turn_id": "t-strong",
                    "weak": False,
                    "agent_name": "antigravity",
                },
                {
                    "id": "r2",
                    "content": "weak no turn",
                    "score": 0.3,
                    "timestamp": "2026-01-01T00:00:01+00:00",
                    "turn_id": None,
                    "weak": True,
                    "agent_name": "antigravity",
                },
            ],
            "pairs": {},
            "pairs_omitted": {},
        }
        md = processor.render_memory_context("q", data)
        assert "turn=t-strong" in md
        assert "turn=None" not in md


class TestFtsTextRules:
    def test_rebuilds_old_prefixed_fts_rows(self, db_conn, dummy_vec):
        rid = insert_memory(db_conn, "id1", "[claude] テスト本文", "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        # 古いルールで接頭辞ごと入っていた状態を模擬
        db_conn.execute("DELETE FROM memories_fts WHERE rowid=?", (rid,))
        db_conn.execute("INSERT INTO memories_fts(rowid, content) VALUES (?, ?)", (rid, "claude テスト本文"))
        delete_meta(db_conn, "fts_text_rules")
        set_meta(db_conn, "fts_punct_cleaned", "1")
        db_conn.commit()

        cfg = dict(n3memory.DEFAULT_CONFIG)
        c1 = n3memory._run_repair(db_conn, cfg)
        assert c1 >= 1
        assert get_meta(db_conn, "fts_text_rules") == FTS_TEXT_RULES
        assert db_conn.execute("SELECT content FROM memories_fts WHERE rowid=?", (rid,)).fetchone()[0] == "テスト本文"
        assert n3memory._run_repair(db_conn, cfg) == 0
