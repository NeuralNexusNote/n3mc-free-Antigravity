"""Layer 4: サロゲート除去・UTF-8 回帰テスト（モデル不要）。"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest
from uuid_extensions import uuid7

from n3memorycore_free_antigravity import n3mc_hook, n3mc_stop_hook, n3memory
from n3memorycore_free_antigravity.core.database import insert_memory
from n3memorycore_free_antigravity.core.processor import purify_text, sanitize_surrogates


class TestSanitizerUnit:
    def test_strips_lone_high_surrogate(self):
        assert sanitize_surrogates("abc\ud83ddef") == "abcdef"

    def test_strips_lone_low_surrogate(self):
        assert sanitize_surrogates("abc\ude00def") == "abcdef"

    def test_clean_japanese_unchanged(self):
        s = "日本語のテスト文字列です🚀"
        assert sanitize_surrogates(s) == s

    def test_complete_emoji_pair_preserved(self):
        assert sanitize_surrogates("\ud83d\ude00") == "😀"

    def test_recursive_dict(self):
        assert sanitize_surrogates({"k\ud83d": {"nested": "v\ude00"}}) == {"k": {"nested": "v"}}

    def test_recursive_list(self):
        assert sanitize_surrogates(["a\ud83d", ["b\ude00"]]) == ["a", ["b"]]

    def test_none_passthrough(self):
        assert sanitize_surrogates(None) is None


class TestSanitizedAcceptedBySQLite:
    def test_sanitized_text_inserts_without_unicode_error(self, db_conn):
        cleaned = sanitize_surrogates("bad\ud83dsurrogate")
        rowid = insert_memory(db_conn, str(uuid7()), cleaned, "2026-01-01T00:00:00+00:00", "o1", None)
        assert rowid >= 1


class TestPurifyAppliesSanitization:
    def test_purify_strips_surrogates_alongside_code_blocks(self):
        src = "hi\ud83d\n```py\nx=1\n```\nend\ude00"
        assert purify_text(src) == "hi\n[code omitted]\nend"

    def test_purify_handles_empty(self):
        assert purify_text("") == ""


class TestAuditLogLoneSurrogate:
    def test_hook_keeps_one_line(self, monkeypatch, capsys):
        raw = '{"conversationId": "c1", "hookEventName": "PreInvocation", "lastUserInput": "hi\\ud83d"}'
        monkeypatch.setattr("sys.stdin", io.StringIO(raw))
        monkeypatch.setattr(
            subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0)
        )
        with pytest.raises(SystemExit) as exc:
            n3mc_hook.main()
        assert exc.value.code == 0
        err = capsys.readouterr().err
        assert "failed to write audit.log" not in err
        lines = Path(n3mc_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["payload"]["lastUserInput"] == "hi\ud83d"

    def test_stop_hook_keeps_one_line(self, monkeypatch, capsys):
        raw = '{"conversationId": "c1", "hookEventName": "Stop", "last_assistant_message": "ok\\ud83d"}'
        monkeypatch.setattr("sys.stdin", io.StringIO(raw))
        monkeypatch.setattr(
            subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0)
        )
        with pytest.raises(SystemExit) as exc:
            n3mc_stop_hook.main()
        assert exc.value.code == 0
        err = capsys.readouterr().err
        assert "failed to write audit.log" not in err
        lines = Path(n3mc_stop_hook.AUDIT_LOG).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["payload"]["last_assistant_message"] == "ok\ud83d"
