"""2026-12-14 レビュー指摘（M1・M2・R1・R2・R3）の再現・回帰テスト."""

from __future__ import annotations

import io
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3mc_stop_hook, n3memory
from n3memorycore_free_antigravity.core import database as db, processor


def _read_db_rows() -> list[tuple[str, str | None]]:
    conn = db.get_connection(n3memory.DB_PATH)
    db.init_db(conn)
    rows = conn.execute("SELECT content, turn_id FROM memories ORDER BY rowid ASC").fetchall()
    conn.close()
    return [(str(r[0]), r[1]) for r in rows]


def _write_ag_transcript(path: Path, turns: list[tuple[str, str]]) -> None:
    lines: list[str] = []
    step = 0
    for u, a in turns:
        lines.append(
            json.dumps(
                {"type": "USER_INPUT", "step_index": step, "content": f"<USER_REQUEST>{u}</USER_REQUEST>"},
                ensure_ascii=False,
            )
        )
        step += 1
        if a:
            lines.append(
                json.dumps(
                    {"type": "PLANNER_RESPONSE", "step_index": step, "content": a},
                    ensure_ascii=False,
                )
            )
            step += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _audit_contains_body(secret_or_refused_text: str) -> bool:
    p = Path(n3memory.AUDIT_LOG)
    if not p.exists():
        return False
    return secret_or_refused_text in p.read_text(encoding="utf-8", errors="replace")


class TestM1ExclusionWriteFailure:
    """P0 M1: 除外状態の書き込みが失敗しても拒否本文・応答が DB / 監査本文 / 送信に漏れない."""

    def _wire_hooks(self, monkeypatch) -> None:
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", n3memory.cmd_hook_submit)
        monkeypatch.setattr(n3mc_stop_hook, "_run_save_turn", n3memory.cmd_save_antigravity_turn)
        monkeypatch.setattr(n3mc_stop_hook, "_run_stop", lambda _: 0)

    def test_all_exclusion_writes_fail_stop_transcript_only_blocks_reply_and_audit(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        self._wire_hooks(monkeypatch)
        # OS 依存しない書き込み失敗注入（turn_id・skip_ すべて失敗）
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
        monkeypatch.setattr(exclusion, "write_skip_marker", lambda sess, tid, memory_dir=None: False)

        sid = "m1-all-fail"
        refused_u = "この会話は保存しないでください"
        refused_a = "DEMO_REPLY_SECRET_BODY"
        tr = tmp_path / "t.jsonl"
        _write_ag_transcript(tr, [(refused_u, refused_a)])

        ev_pre = json.dumps({"conversationId": sid, "hookEventName": "PreInvocation", "lastUserInput": refused_u})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # Stop は transcriptPath のみ（lastUserInput なし）
        ev_stop = json.dumps({"conversationId": sid, "hookEventName": "Stop", "transcriptPath": str(tr)})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_stop.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        assert _read_db_rows() == []
        assert not _audit_contains_body(refused_u)
        assert not _audit_contains_body(refused_a)

    def test_all_writes_fail_with_existing_turn_id_and_next_preinvocation_salvage(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        self._wire_hooks(monkeypatch)
        sid = "m1-existing-id"
        # ターン A を通常保存して既存 turn_id を作る
        ev_a_pre = json.dumps({"conversationId": sid, "hookEventName": "PreInvocation", "lastUserInput": "通常の質問A"})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_a_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()
        tid_a = n3memory._read_turn_id(sid)
        assert tid_a is not None

        # ターン B で拒否＋全書き込み失敗（古い turn_id が残る状況）
        orig_write_tid = n3memory._write_turn_id
        orig_write_skip = exclusion.write_skip_marker
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
        monkeypatch.setattr(exclusion, "write_skip_marker", lambda sess, tid, memory_dir=None: False)

        refused_u = "この会話は保存しないでください"
        refused_a = "REFUSED_B_REPLY"
        tr_b = tmp_path / "tb.jsonl"
        _write_ag_transcript(tr_b, [("通常の質問A", "通常の回答A"), (refused_u, refused_a)])

        ev_b_pre = json.dumps({"conversationId": sid, "hookEventName": "PreInvocation", "lastUserInput": refused_u})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_b_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # Stop が飛んで、次のターン C の PreInvocation（前回答補完）が走った場合も refused_a を保存しない
        monkeypatch.setattr(n3memory, "_write_turn_id", orig_write_tid)
        monkeypatch.setattr(exclusion, "write_skip_marker", orig_write_skip)
        tr_c = tmp_path / "tc.jsonl"
        _write_ag_transcript(tr_c, [("通常の質問A", "通常の回答A"), (refused_u, refused_a), ("通常の質問C", "")])
        ev_c_pre = json.dumps(
            {
                "conversationId": sid,
                "hookEventName": "PreInvocation",
                "lastUserInput": "通常の質問C",
                "transcriptPath": str(tr_c),
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_c_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        rows = _read_db_rows()
        contents = [c for c, _ in rows]
        assert not any(refused_u in c or refused_a in c for c in contents)
        assert any("通常の質問A" in c for c in contents)
        assert any("通常の質問C" in c for c in contents)
        assert not _audit_contains_body(refused_u)
        assert not _audit_contains_body(refused_a)

    def test_all_writes_fail_and_missing_transcript_fails_closed(self, tmp_path: Path, monkeypatch, capsys):
        self._wire_hooks(monkeypatch)
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
        monkeypatch.setattr(exclusion, "write_skip_marker", lambda sess, tid, memory_dir=None: False)

        sid = "m1-missing-tr"
        refused_u = "この会話は保存しないでください"
        ev_pre = json.dumps({"conversationId": sid, "hookEventName": "PreInvocation", "lastUserInput": refused_u})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        # 履歴欠落（存在しない transcriptPath + last_assistant_message あり）でも本文を記録しない
        ev_stop = json.dumps(
            {
                "conversationId": sid,
                "hookEventName": "Stop",
                "transcriptPath": str(tmp_path / "missing.jsonl"),
                "last_assistant_message": "SHOULD_NOT_SAVE_MISSING_TR",
            }
        )
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_stop.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        assert _read_db_rows() == []
        assert not _audit_contains_body("SHOULD_NOT_SAVE_MISSING_TR")

    def test_reply_with_general_prohibition_phrase_still_saved_normally(self, tmp_path: Path, monkeypatch, capsys):
        self._wire_hooks(monkeypatch)
        sid = "m1-normal-prohibit-reply"
        tr = tmp_path / "tnorm.jsonl"
        normal_u = "パスワードの安全な扱い方を教えて"
        normal_a = "秘密鍵やパスワードは平文で保存しないでください。Never store it in plain text."
        _write_ag_transcript(tr, [(normal_u, normal_a)])

        ev_pre = json.dumps({"conversationId": sid, "hookEventName": "PreInvocation", "lastUserInput": normal_u})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_pre.encode("utf-8")), encoding="utf-8"))
        assert n3mc_hook.main() == 0
        capsys.readouterr()

        ev_stop = json.dumps({"conversationId": sid, "hookEventName": "Stop", "transcriptPath": str(tr)})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev_stop.encode("utf-8")), encoding="utf-8"))
        assert n3mc_stop_hook.main() == 0
        capsys.readouterr()

        contents = [c for c, _ in _read_db_rows()]
        assert any(normal_u in c for c in contents)
        assert any("平文で保存しないでください" in c for c in contents)


class TestM2ConnectedRecoveryIsolation:
    """P1 M2: 接続モードで B が不通→Stop で復旧しても old-A へ誤紐付けせず、C は新 ID で保存."""

    def test_disconnect_on_b_then_recover_on_stop_and_next_c(self, tmp_path: Path, monkeypatch, capsys):
        calls: list[tuple[str, str | None]] = []
        cfg = dict(
            n3memory.DEFAULT_CONFIG,
            owner_id="test",
            connect_server_port=19001,
            connect_server_root=str(tmp_path / "remote"),
        )
        monkeypatch.setattr(n3memory, "_load_config", lambda: cfg)
        monkeypatch.setattr(n3memory, "ensure_server", lambda c: (_ for _ in ()).throw(AssertionError("should not start")))
        monkeypatch.setattr(
            n3memory,
            "_save_record",
            lambda content, c, **kw: calls.append((content, kw.get("turn_id"))) or True,
        )
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda url, body=None, timeout=30.0: {"results": [], "pairs": {}, "pairs_omitted": {}},
        )

        # A の ID が残っている状態
        assert n3memory._write_turn_id("s-m2", "old-A")

        # B の PreInvocation で接続不可 -> Stop で復旧 -> C の PreInvocation/Stop は接続可
        target_states = iter([False, True, True, True])
        monkeypatch.setattr(n3memory, "_check_connected_target", lambda port, root: next(target_states))

        tr_b = tmp_path / "tb.jsonl"
        _write_ag_transcript(tr_b, [("question A", "reply A"), ("question B", "reply B")])

        assert (
            n3memory.cmd_hook_submit(
                json.dumps(
                    {
                        "conversationId": "s-m2",
                        "hookEventName": "PreInvocation",
                        "lastUserInput": "question B",
                        "transcriptPath": str(tr_b),
                    }
                )
            )
            == 0
        )
        capsys.readouterr()

        # B の Stop（この時点で接続復旧）
        assert (
            n3memory.cmd_save_antigravity_turn(
                json.dumps(
                    {
                        "conversationId": "s-m2",
                        "hookEventName": "Stop",
                        "transcriptPath": str(tr_b),
                    }
                )
            )
            == 0
        )
        capsys.readouterr()
        assert calls == [], f"B must not be saved or attached to old-A: {calls}"

        # C の PreInvocation（B の前回答補完でも reply B を送らない）
        tr_c = tmp_path / "tc.jsonl"
        _write_ag_transcript(tr_c, [("question A", "reply A"), ("question B", "reply B"), ("question C", "reply C")])
        assert (
            n3memory.cmd_hook_submit(
                json.dumps(
                    {
                        "conversationId": "s-m2",
                        "hookEventName": "PreInvocation",
                        "lastUserInput": "question C",
                        "transcriptPath": str(tr_c),
                    }
                )
            )
            == 0
        )
        capsys.readouterr()
        assert (
            n3memory.cmd_save_antigravity_turn(
                json.dumps(
                    {
                        "conversationId": "s-m2",
                        "hookEventName": "Stop",
                        "transcriptPath": str(tr_c),
                    }
                )
            )
            == 0
        )
        capsys.readouterr()

        # C のみが新しい turn_id（!= old-A）でユーザー・応答各 1 回保存される
        assert len(calls) == 2
        assert calls[0][0] == "[user] question C"
        assert calls[1][0] == "[assistant] reply C"
        assert calls[0][1] == calls[1][1]
        assert calls[0][1] not in (None, "old-A")

    def test_disconnect_state_write_failure_does_not_revert_to_old_a(self, tmp_path: Path, monkeypatch, capsys):
        calls: list[tuple[str, str | None]] = []
        cfg = dict(
            n3memory.DEFAULT_CONFIG,
            owner_id="test",
            connect_server_port=19001,
            connect_server_root=str(tmp_path / "remote"),
        )
        monkeypatch.setattr(n3memory, "_load_config", lambda: cfg)
        monkeypatch.setattr(n3memory, "ensure_server", lambda c: (_ for _ in ()).throw(AssertionError("should not start")))
        monkeypatch.setattr(
            n3memory,
            "_save_record",
            lambda content, c, **kw: calls.append((content, kw.get("turn_id"))) or True,
        )
        assert n3memory._write_turn_id("s-m2-fail", "old-A")

        # 接続失敗時の状態書き込みが失敗するケース
        monkeypatch.setattr(n3memory, "_write_turn_id", lambda sess, tid: False)
        target_states = iter([False, True])
        monkeypatch.setattr(n3memory, "_check_connected_target", lambda port, root: next(target_states))

        tr_b = tmp_path / "tb_fail.jsonl"
        _write_ag_transcript(tr_b, [("question B", "reply B")])
        n3memory.cmd_hook_submit(
            json.dumps(
                {
                    "conversationId": "s-m2-fail",
                    "hookEventName": "PreInvocation",
                    "lastUserInput": "question B",
                    "transcriptPath": str(tr_b),
                }
            )
        )
        capsys.readouterr()
        n3memory.cmd_save_antigravity_turn(
            json.dumps(
                {
                    "conversationId": "s-m2-fail",
                    "hookEventName": "Stop",
                    "transcriptPath": str(tr_b),
                }
            )
        )
        capsys.readouterr()
        assert calls == []

    def test_disconnect_no_stop_no_reconnect_concurrent_and_excluded(self, tmp_path: Path, monkeypatch, capsys):
        calls: list[tuple[str, str | None, str | None]] = []
        cfg = dict(
            n3memory.DEFAULT_CONFIG,
            owner_id="test",
            connect_server_port=19001,
            connect_server_root=str(tmp_path / "remote"),
        )
        monkeypatch.setattr(n3memory, "_load_config", lambda: cfg)
        monkeypatch.setattr(n3memory, "ensure_server", lambda c: (_ for _ in ()).throw(AssertionError("should not start")))
        monkeypatch.setattr(
            n3memory,
            "_save_record",
            lambda content, c, **kw: calls.append((content, kw.get("session_id"), kw.get("turn_id"))) or True,
        )
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda url, body=None, timeout=30.0: {"results": [], "pairs": {}, "pairs_omitted": {}},
        )
        assert n3memory._write_turn_id("s-conc-1", "old-A1")
        assert n3memory._write_turn_id("s-conc-2", "old-A2")

        # s-conc-1 は B で不通（Stop なし）、s-conc-2 は通常接続、s-conc-1 は C で復旧
        states = iter([False, True, True, True, True])
        monkeypatch.setattr(n3memory, "_check_connected_target", lambda port, root: next(states))

        tr1 = tmp_path / "tr1.jsonl"
        _write_ag_transcript(tr1, [("qA1", "aA1"), ("qB1", "aB1")])
        n3memory.cmd_hook_submit(
            json.dumps({"conversationId": "s-conc-1", "hookEventName": "PreInvocation", "lastUserInput": "qB1", "transcriptPath": str(tr1)})
        )
        capsys.readouterr()

        # 並行会話 s-conc-2 は影響を受けず保存される
        tr2 = tmp_path / "tr2.jsonl"
        _write_ag_transcript(tr2, [("qA2", "aA2"), ("qB2", "aB2")])
        n3memory.cmd_hook_submit(
            json.dumps({"conversationId": "s-conc-2", "hookEventName": "PreInvocation", "lastUserInput": "qB2", "transcriptPath": str(tr2)})
        )
        n3memory.cmd_save_antigravity_turn(
            json.dumps({"conversationId": "s-conc-2", "hookEventName": "Stop", "transcriptPath": str(tr2)})
        )
        capsys.readouterr()

        # s-conc-1 は Stop なしで次ターン C（復旧）へ進む -> B の補完はされない
        tr1_c = tmp_path / "tr1_c.jsonl"
        _write_ag_transcript(tr1_c, [("qA1", "aA1"), ("qB1", "aB1"), ("qC1", "aC1")])
        n3memory.cmd_hook_submit(
            json.dumps({"conversationId": "s-conc-1", "hookEventName": "PreInvocation", "lastUserInput": "qC1", "transcriptPath": str(tr1_c)})
        )
        n3memory.cmd_save_antigravity_turn(
            json.dumps({"conversationId": "s-conc-1", "hookEventName": "Stop", "transcriptPath": str(tr1_c)})
        )
        capsys.readouterr()

        assert not any("B1" in c for c, _, _ in calls)
        s2_rows = [c for c, sid, _ in calls if sid == "s-conc-2"]
        assert "[user] qB2" in s2_rows and "[assistant] aB2" in s2_rows
        s1_c = [(c, tid) for c, sid, tid in calls if sid == "s-conc-1"]
        assert [c for c, _ in s1_c] == ["[user] qC1", "[assistant] aC1"]
        assert s1_c[0][1] == s1_c[1][1] and s1_c[0][1] != "old-A1"


class TestR1TimeBoundsConsistency:
    """P1 R1: since/until 境界を主結果・新版判定・根拠判定・ペア展開で統一適用する."""

    @staticmethod
    def _basis(idx: int) -> list[float]:
        v = [0.0] * db.EMBED_DIM
        v[idx] = 1.0
        return v

    def test_until_excludes_out_of_range_reply_from_pairs_and_evidence(self, db_conn, monkeypatch):
        now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        t_q = (now - timedelta(hours=24)).isoformat()
        t_cut = (now - timedelta(hours=12)).isoformat()
        t_a = now.isoformat()

        q_vec = self._basis(0)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 24時間前の質問と現在の回答が同一ターン
        db.insert_memory(db_conn, "q-cross", "[user] 雪見亭の予算額は？", t_q, "own1", q_vec, turn_id="cross")
        db.insert_memory(db_conn, "a-cross", "[assistant] 雪見亭の予算額は300万円です。", t_a, "own1", q_vec, turn_id="cross")

        # 期間未指定ならペアに q と a が両方入り、a の根拠で強い一致になる
        out_all = processor.hybrid_search(db_conn, "雪見亭の予算額は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["id"] for r in out_all["pairs"].get("cross", [])] == ["q-cross", "a-cross"]

        # until=12時間前: 期間外の a-cross は pairs に出ず、根拠にも使われない
        out_until = processor.hybrid_search(db_conn, "雪見亭の予算額は？", dict(n3memory.DEFAULT_CONFIG), until=t_cut)
        assert all(r["id"] != "a-cross" for r in out_until["results"])
        assert all(r["id"] != "a-cross" for rows in out_until["pairs"].values() for r in rows)
        assert [r for r in out_until["results"] if not r["weak"]] == []
        rendered = processor.render_memory_context("雪見亭の予算額は？", out_until)
        assert "300万円" not in rendered

        # 境界一致（until == t_a）なら含まれる
        out_exact = processor.hybrid_search(db_conn, "雪見亭の予算額は？", dict(n3memory.DEFAULT_CONFIG), until=t_a)
        assert "a-cross" in [r["id"] for r in out_exact["pairs"].get("cross", [])]

        # since のみ（since == t_cut）なら q-cross が除外され a-cross のみ残る
        out_since = processor.hybrid_search(db_conn, "雪見亭の予算額は？", dict(n3memory.DEFAULT_CONFIG), since=t_cut)
        assert [r["id"] for r in out_since["pairs"].get("cross", [])] == ["a-cross"]

        # --show-turn の全件表示は期間フィルタされないまま維持される
        assert [r["id"] for r in db.get_memories_by_turn_id(db_conn, "cross")] == ["q-cross", "a-cross"]

    def test_in_range_ranking_invariant_to_out_of_range_rows_and_api_endpoint(self, db_conn, monkeypatch):
        from fastapi.testclient import TestClient

        now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        t_in = (now - timedelta(hours=24)).isoformat()
        t_cut = (now - timedelta(hours=12)).isoformat()
        t_out = now.isoformat()

        q_vec = self._basis(0)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        db.insert_memory(db_conn, "in-1", "[assistant] 雪見亭の予算額は100万円です。", t_in, "own1", q_vec, turn_id="t-in")
        base_out = processor.hybrid_search(db_conn, "雪見亭の予算額", dict(n3memory.DEFAULT_CONFIG), until=t_cut)
        base_ids = [r["id"] for r in base_out["results"]]

        # 期間外の行を同一ターンおよび別ターンに追加しても、範囲内の順位とペアは変わらない
        db.insert_memory(db_conn, "out-same", "[assistant] 雪見亭の予算額は999万円です。", t_out, "own1", q_vec, turn_id="t-in")
        db.insert_memory(db_conn, "out-other", "[assistant] 雪見亭の予算額は888万円です。", t_out, "own1", q_vec, turn_id="t-out")
        after_out = processor.hybrid_search(db_conn, "雪見亭の予算額", dict(n3memory.DEFAULT_CONFIG), until=t_cut)
        assert [r["id"] for r in after_out["results"]] == base_ids
        assert [r["id"] for r in after_out["pairs"].get("t-in", [])] == ["in-1"]

        # FastAPI /search 経由でも期間外行が pairs に漏れない
        conn_api = db.get_connection(n3memory.DB_PATH)
        db.init_db(conn_api)
        db.insert_memory(conn_api, "api-q", "[user] 雪見亭の予算額は？", t_in, "own1", q_vec, turn_id="api-t")
        db.insert_memory(conn_api, "api-a", "[assistant] 雪見亭の予算額は300万円です。", t_out, "own1", q_vec, turn_id="api-t")
        conn_api.close()
        monkeypatch.setattr(processor, "get_model", lambda: None)
        with TestClient(n3memory.app, base_url="http://127.0.0.1:18527") as client:
            resp = client.post("/search", json={"query": "雪見亭の予算額", "until": t_cut})
            assert resp.status_code == 200
            body = resp.json()
            assert all("300万円" not in r["content"] for r in body["results"])
            assert all("300万円" not in r["content"] for rows in body["pairs"].values() for r in rows)


class TestR2R3AttributeGateAndVersioning:
    """P1 R2・P2 R3: 背景修飾句の未登録属性抑止・未定文除外・逆順投入新旧識別・過去表示."""

    @staticmethod
    def _vec_with_cos(c: float) -> list[float]:
        import math

        return [c, math.sqrt(max(0.0, 1.0 - c * c))] + [0.0] * (db.EMBED_DIM - 2)

    def test_related_modifier_unregistered_head_attr_and_undecided_statement_demoted(self, db_conn, monkeypatch):
        now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc).isoformat()
        q_vec = self._vec_with_cos(1.0)
        v_hi = self._vec_with_cos(0.88)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        db.insert_memory(db_conn, "known", "[assistant] 松風システムのバックアップの保存期間は90日です。", now, "own1", v_hi, turn_id="t1")
        db.insert_memory(db_conn, "undecided", "[assistant] 松風システムの暗号方式はまだ決まっていません。", now, "own1", v_hi, turn_id="t2")

        # 既知属性を背景修飾に含む未登録属性質問は強い候補 0 件
        out = processor.hybrid_search(db_conn, "松風システムのバックアップの保存期間に関連する暗号方式は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r for r in out["results"] if not r["weak"]] == []
        assert out["pairs"] == {}

        # 日本語直結の時刻（04:30です）も正しく強い根拠として通る
        db.insert_memory(db_conn, "time-ok", "[assistant] 蒼穹DBの自動退避の実行時刻は04:30です。", now, "own1", v_hi, turn_id="t3")
        out_t = processor.hybrid_search(db_conn, "蒼穹DBの自動退避の実行時刻は？", dict(n3memory.DEFAULT_CONFIG))
        assert [r["id"] for r in out_t["results"] if not r["weak"]] == ["time-ok"]

    def test_reverse_inserted_versions_current_past_marker_and_history_preservation(self, db_conn, monkeypatch):
        now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        q_vec = self._vec_with_cos(1.0)
        v_hi = self._vec_with_cos(0.89)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 新値を先に、旧値を後に逆順投入
        db.insert_memory(
            db_conn,
            "v-new",
            "[assistant] 紅玉システムのログの保持日数は60日です。",
            (now - timedelta(days=1)).isoformat(),
            "own1",
            v_hi,
            turn_id="t-new",
        )
        db.insert_memory(
            db_conn,
            "v-old",
            "[assistant] 紅玉システムのログの保持日数は14日です。",
            (now - timedelta(days=5)).isoformat(),
            "own1",
            v_hi,
            turn_id="t-old",
        )

        # 現在値質問: 新値が 1 位、同一対象・属性の旧値に [past] 表示が付く
        out_cur = processor.hybrid_search(db_conn, "紅玉システムの現在のログの保持日数は？", dict(n3memory.DEFAULT_CONFIG))
        strong_cur = [r for r in out_cur["results"] if not r["weak"]]
        assert [r["id"] for r in strong_cur] == ["v-new", "v-old"]
        assert strong_cur[0].get("superseded") is None
        assert strong_cur[1].get("superseded") is True
        rendered_cur = processor.render_memory_context("紅玉システムの現在のログの保持日数は？", out_cur)
        assert "[past]" in rendered_cur

        # 履歴質問: 旧値も [past] 扱いせずそのまま保持する
        out_hist = processor.hybrid_search(db_conn, "紅玉システムの以前のログの保持日数は？", dict(n3memory.DEFAULT_CONFIG))
        strong_hist = [r for r in out_hist["results"] if not r["weak"]]
        assert "v-old" in [r["id"] for r in strong_hist]
        assert all(not r.get("superseded") for r in strong_hist)


