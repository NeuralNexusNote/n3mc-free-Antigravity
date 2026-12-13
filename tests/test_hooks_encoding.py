"""Layer 4: サロゲート除去・UTF-8 監査ログ回帰テスト（§7 test_hooks_encoding.py, 12 テスト）."""

from __future__ import annotations

import io
import json
from pathlib import Path

from n3memorycore_free_antigravity import n3mc_hook, n3mc_stop_hook
from n3memorycore_free_antigravity.core.database import insert_memory
from n3memorycore_free_antigravity.core.processor import purify_text, sanitize_surrogates


class TestSanitizerUnit:
    def test_strips_lone_high_surrogate(self):
        assert sanitize_surrogates("a\ud83db") == "ab"

    def test_strips_lone_low_surrogate(self):
        assert sanitize_surrogates("a\udc00b") == "ab"

    def test_clean_japanese_unchanged(self):
        s = "日本語のテスト文字列—ダッシュ付き"
        assert sanitize_surrogates(s) == s

    def test_complete_emoji_pair_preserved(self):
        s = "絵文字🚀テスト"
        assert sanitize_surrogates(s) == s
        # UTF-16 サロゲート対（U+D83D U+DE80）は補助文字 U+1F680 ('🚀') に統合される
        assert sanitize_surrogates("a\ud83d\ude80b") == "a🚀b"

    def test_recursive_dict(self):
        assert sanitize_surrogates({"k": "x\ud83dy"}) == {"k": "xy"}

    def test_recursive_list(self):
        assert sanitize_surrogates(["a\udc01", {"b": "c\ud800"}]) == ["a", {"b": "c"}]

    def test_none_passthrough(self):
        assert sanitize_surrogates(None) is None


class TestSanitizedAcceptedBySQLite:
    def test_sanitized_text_inserts_without_unicode_error(self, db_conn, dummy_vec):
        cleaned = sanitize_surrogates("日本語\ud83dテスト")
        rid = insert_memory(db_conn, "id1", cleaned, "2026-01-01T00:00:00+00:00", "own1", dummy_vec)
        assert rid >= 1


class TestPurifyAppliesSanitization:
    def test_purify_strips_surrogates_alongside_code_blocks(self):
        res = purify_text("前\ud83d\n```\ncode\n```\n後\udc00")
        assert res == "前\n[code omitted]\n後"

    def test_purify_handles_empty(self):
        assert purify_text("") == ""


class TestAuditLogLoneSurrogate:
    def test_hook_keeps_one_line(self, monkeypatch, capsys):
        raw_json = r'{"conversationId":"s1","hookEventName":"PreInvocation","lastUserInput":"hi \ud83d there"}'
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(raw_json.encode("utf-8")), encoding="utf-8"))
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", lambda _: 0)
        assert n3mc_hook.main() == 0
        err = capsys.readouterr().err
        assert "audit.log write failed" not in err
        lines = Path(n3mc_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["payload"]["lastUserInput"] == "hi \ud83d there"

    def test_stop_hook_keeps_one_line(self, monkeypatch, capsys):
        raw_json = r'{"conversationId":"s1","hookEventName":"Stop","last_assistant_message":"ans \ud83d end"}'
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(raw_json.encode("utf-8")), encoding="utf-8"))
        monkeypatch.setattr(n3mc_stop_hook, "_run_save_turn", lambda _: 0)
        monkeypatch.setattr(n3mc_stop_hook, "_run_stop", lambda _: 0)
        assert n3mc_stop_hook.main() == 0
        err = capsys.readouterr().err
        assert "audit.log write failed" not in err
        lines = Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["payload"]["last_assistant_message"] == "ans \ud83d end"
