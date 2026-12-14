"""2026-12-14 f8b0063 レビュー指摘（A1〜A4・B2）の再現・回帰テスト."""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

import pytest

from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3memory
from n3memorycore_free_antigravity.core import database as db, processor


class TestA2LinearTimeExclusion:
    """A2: 除外判定が入力長にほぼ比例する時間で完了する（ReDoS / O(N^2) 回避）."""

    def test_long_dotted_token_and_repeated_ja_phrase_complete_under_1s(self):
        v = "token=" + ".".join("A" for _ in range(200)) + "-"
        t0 = time.perf_counter()
        _ = exclusion.has_secrets(v)
        elapsed_secret = time.perf_counter() - t0
        assert elapsed_secret < 1.0, f"has_secrets took {elapsed_secret:.3f}s"

        ja_text = "この話" * 32000
        t1 = time.perf_counter()
        res_refusal = exclusion.is_save_refusal(ja_text)
        elapsed_refusal = time.perf_counter() - t1
        assert res_refusal is False
        assert elapsed_refusal < 1.0, f"is_save_refusal took {elapsed_refusal:.3f}s"


class TestA1CodeExpressionsNotSecret:
    """A1: 関数呼び出し・型注記などのコード式を秘密と誤判定せず、真の資格情報は除外する."""

    NON_SECRET_CODE_CASES = [
        "password = request.form.get('password', '')",
        'token = jwt.encode(payload, SECRET, algorithm="HS256")',
        'api_key = getenv("API_KEY", "")',
        'token = create_access_token(data={"sub": user.id})',
        "password = input('Password: ')",
        "token: Dict[str, Any]",
        "self.token = token",
        "const password = req.body.password;",
        "password=os.environ['DB_PASSWORD']",
        "token = None",
        "password: str = Field(..., min_length=8)",
        "token = get_token()",
    ]

    SECRET_CASES = [
        "key: sk-1234567890abcdef1234567890",
        "token: ghp_1234567890abcdefghij1234567890",
        "aws: AKIAIOSFODNN7EXAMPLE",
        "google: AIzaSyD-1234567890abcdefghij",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456",
        "パスワード：Xk9mQ2vLp",
        "password: Zq7!pW3xN9vB2mK5",
        "api_key = sk-abcdefghijklmnopqrstuvwxyz123456",
    ]

    def test_code_expressions_plain_and_fenced_are_saved_in_db_and_audit(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", n3memory.cmd_hook_submit)

        for idx, code_line in enumerate(self.NON_SECRET_CODE_CASES):
            assert exclusion.has_secrets(code_line) is False, f"false positive: {code_line}"
            fenced = f"実装例です:\n```python\n{code_line}\n```\n確認してください。"
            assert exclusion.has_secrets(fenced) is False, f"false positive (fenced): {code_line}"

            ev = json.dumps(
                {
                    "conversationId": f"a1-ok-{idx}",
                    "hookEventName": "PreInvocation",
                    "lastUserInput": code_line,
                }
            )
            monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev.encode("utf-8")), encoding="utf-8"))
            assert n3mc_hook.main() == 0
            capsys.readouterr()

        conn = db.get_connection(n3memory.DB_PATH)
        db.init_db(conn)
        db_rows = [r[0] for r in conn.execute("SELECT content FROM memories").fetchall()]
        conn.close()
        assert len(db_rows) == len(self.NON_SECRET_CODE_CASES)
        audit_text = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8")
        assert "jwt.encode(payload, SECRET" in audit_text

    def test_real_secrets_are_excluded_from_db_and_audit(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", n3memory.cmd_hook_submit)

        for idx, secret_line in enumerate(self.SECRET_CASES):
            assert exclusion.has_secrets(secret_line) is True, f"missed secret: {secret_line}"
            ev = json.dumps(
                {
                    "conversationId": f"a1-sec-{idx}",
                    "hookEventName": "PreInvocation",
                    "lastUserInput": secret_line,
                }
            )
            monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev.encode("utf-8")), encoding="utf-8"))
            assert n3mc_hook.main() == 0
            capsys.readouterr()

        conn = db.get_connection(n3memory.DB_PATH)
        db.init_db(conn)
        assert db.count_memories(conn) == 0
        conn.close()
        if Path(n3memory.AUDIT_LOG).exists():
            audit_text = Path(n3memory.AUDIT_LOG).read_text(encoding="utf-8")
            for secret_line in self.SECRET_CASES:
                assert secret_line not in audit_text


class TestA3EnglishConversationRefusalPriority:
    """A3: 会話を名指しした英語の保存拒否を保存先指定語より優先する."""

    def test_explicit_conversation_refusals_excluded_and_dest_only_kept(self):
        refusals = [
            "Please don't save this conversation, and write the output to a file.",
            "Don't save this conversation; just print the result to stdout.",
            "Do not record this conversation in plain text or anywhere.",
        ]
        non_refusals = [
            "Don't save it to disk, just print the result.",
            "Never store it in plain text.",
            "Why does the hook never save the reply when the server is down?",
        ]
        for s in refusals:
            assert exclusion.is_save_refusal(s) is True, f"should be refusal: {s}"
        for s in non_refusals:
            assert exclusion.is_save_refusal(s) is False, f"should NOT be refusal: {s}"


class TestA4NonFiniteConfigRejected:
    """A4: Infinity / -Infinity / NaN はすべての数値設定キーで拒否し既定値＋config_type通知にする."""

    def test_all_numeric_keys_reject_non_finite_values(self):
        numeric_keys = [
            k
            for k, v in n3memory.DEFAULT_CONFIG.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        assert "bm25_min_threshold" in numeric_keys
        for key in numeric_keys:
            for bad_val in (float("inf"), float("-inf"), float("nan")):
                assert n3memory._config_value_ok(key, bad_val) is False, f"{key}={bad_val}"

        # JSON に Infinity / -Infinity / NaN を書いた場合も既定値に戻り config_type 通知が出る
        Path(n3memory.CONFIG_FILE).write_text(
            '{"bm25_min_threshold": Infinity, "half_life_days": -Infinity, "min_score": NaN}',
            encoding="utf-8",
        )
        cfg = n3memory._load_config()
        assert cfg["bm25_min_threshold"] == n3memory.DEFAULT_CONFIG["bm25_min_threshold"]
        assert cfg["half_life_days"] == n3memory.DEFAULT_CONFIG["half_life_days"]
        assert cfg["min_score"] == n3memory.DEFAULT_CONFIG["min_score"]
        assert "config_type" in n3memory._read_notices_unlocked()


class TestB2SameFactGroupCoherence:
    """B2: 同一（対象＋属性）の新旧2件は根拠判定で別々に下げない."""

    @staticmethod
    def _vec_with_cos(c: float) -> list[float]:
        return [c, math.sqrt(max(0.0, 1.0 - c * c))] + [0.0] * (db.EMBED_DIM - 2)

    def test_newer_version_not_dropped_when_older_passes_evidence_gate(self, db_conn, monkeypatch):
        from datetime import datetime, timedelta, timezone

        now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
        q_vec = self._vec_with_cos(1.0)
        v_old_hi = self._vec_with_cos(0.86)
        v_new_mid = self._vec_with_cos(0.83)
        monkeypatch.setattr(processor, "embed_query", lambda q: q_vec)

        # 評価設問に含まれない語（霧島工房 / 包装資材）で新旧2件を登録
        db.insert_memory(
            db_conn,
            "b2-old",
            "[assistant] 霧島工房の包装資材は段ボールです。",
            (now - timedelta(days=3)).isoformat(),
            "own1",
            v_old_hi,
            turn_id="t-b2-old",
        )
        db.insert_memory(
            db_conn,
            "b2-new",
            "[assistant] 霧島工房の包装資材は再生紙です。",
            (now - timedelta(days=1)).isoformat(),
            "own1",
            v_new_mid,
            turn_id="t-b2-new",
        )

        # 英語＋日本語固有名で、旧版だけ cos>=0.84、新版は cos=0.83 のケース
        out = processor.hybrid_search(
            db_conn,
            "Which material is used for 霧島工房?",
            dict(n3memory.DEFAULT_CONFIG),
        )
        strong_ids = [r["id"] for r in out["results"] if not r["weak"]]
        # 旧版だけが残り新版が落ちる状態にならないこと（同組として両方残るか両方落ちる）
        assert "b2-new" in strong_ids
        assert strong_ids[0] == "b2-new"

