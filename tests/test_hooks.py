"""Layer 4: フック統合テスト（チャンク化・画像除去・完全記録・--stop 冪等性）。"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from n3memorycore_free_antigravity import exclusion, n3memory
from n3memorycore_free_antigravity.core.database import get_all_memories, get_connection, init_db
from n3memorycore_free_antigravity.core.processor import add_chunk_prefixes, chunk_text, purify_text


class TestChunkText:
    def test_short_text_single_record(self):
        assert chunk_text("short message", max_chars=400, overlap=40) == ["short message"]

    def test_long_text_multiple_chunks(self):
        text = "。".join(f"これは文番号{i}の説明です" for i in range(40)) + "。"
        chunks = chunk_text(text, max_chars=120, overlap=20)
        assert len(chunks) > 1
        assert all(len(c) <= 120 for c in chunks)

    def test_prefixes_numbered(self):
        out = add_chunk_prefixes(["a", "b"], "user")
        assert out == ["[user 1/2] a", "[user 2/2] b"]

    def test_single_chunk_no_number(self):
        assert add_chunk_prefixes(["only"], "assistant") == ["[assistant] only"]

    def test_paragraph_split(self):
        p1 = "A" * 60
        p2 = "B" * 60
        chunks = chunk_text(f"{p1}\n\n{p2}", max_chars=80, overlap=10)
        assert len(chunks) == 2
        assert p1 in chunks[0]
        assert p2 in chunks[1]

    def test_hard_window_fallback(self):
        blob = "X" * 250
        chunks = chunk_text(blob, max_chars=100, overlap=20)
        assert len(chunks) >= 3
        assert all(len(c) <= 100 for c in chunks)


class TestStripImages:
    def test_plain_text_unchanged(self):
        assert exclusion.strip_images("hello") == "hello"

    def test_base64_image_stripped(self):
        payload = [
            {"type": "text", "text": "見てください"},
            {"type": "image", "source": {"type": "base64", "data": "iVBORw0KGgo..."}},
        ]
        assert exclusion.strip_images(payload) == "見てください"

    def test_image_only_payload_returns_empty(self):
        payload = [{"type": "image", "source": {"type": "base64", "data": "AAAA"}}]
        assert exclusion.strip_images(payload) == ""


class TestExtractText:
    def test_plain_string(self):
        assert exclusion.extract_text("plain") == "plain"

    def test_multimodal_json_list(self):
        raw = json.dumps([{"type": "text", "text": "A"}, {"type": "image", "data": "x"}, {"type": "text", "text": "B"}])
        assert exclusion.extract_text(raw) == "A\nB"

    def test_image_only_empty(self):
        raw = json.dumps([{"type": "image", "data": "x"}])
        assert exclusion.extract_text(raw) == ""

    def test_empty_input(self):
        assert exclusion.extract_text("") == ""
        assert exclusion.extract_text(None) == ""

    def test_json_text_is_kept_as_typed(self):
        for s in ("[1, 2, 3]", '["apple", "banana"]', "[]", '[{"id": 1}]'):
            assert exclusion.extract_text(s) == s


class TestCompleteRecording:
    def test_short_claude_response_saved(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"conversationId": "c1", "hookEventName": "Stop", "last_assistant_message": "ok"})),
        )
        assert n3memory.cmd_save_turn() == 0
        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert rows[0]["content"] == "[assistant] ok"

    def test_short_user_message_saved(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"conversationId": "c2", "hookEventName": "PreInvocation", "lastUserInput": "12345"})),
        )
        assert n3memory.cmd_hook_submit() == 0
        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert any(r["content"] == "[user] 12345" for r in rows)

    def test_skip_pattern_abolished(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        for idx, word in enumerate(("ok", "yes", "thanks")):
            monkeypatch.setattr(
                "sys.stdin",
                io.StringIO(
                    json.dumps(
                        {
                            "conversationId": f"c-skip-{idx}",
                            "hookEventName": "PreInvocation",
                            "lastUserInput": word,
                        }
                    )
                ),
            )
            assert n3memory.cmd_hook_submit() == 0
        conn = get_connection(n3memory.DB_PATH)
        contents = [r["content"] for r in get_all_memories(conn)]
        conn.close()
        assert "[user] ok" in contents
        assert "[user] yes" in contents
        assert "[user] thanks" in contents

    def test_code_block_replaced_in_purify(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        payload = {
            "conversationId": "c-purify-1",
            "hookEventName": "Stop",
            "last_assistant_message": "説明です。\n```python\nsecret_code = 1 + 1\n```\n以上です。",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        assert n3memory.cmd_save_turn() == 0
        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert len(rows) == 1
        assert "[code omitted]" in rows[0]["content"]
        assert "secret_code" not in rows[0]["content"]

    def test_inline_code_preserved_in_purify(self, monkeypatch, capsys):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg=None: False)
        payload = {
            "conversationId": "c-purify-2",
            "hookEventName": "PreInvocation",
            "lastUserInput": "コマンド `pytest -v` を実行してください",
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload, ensure_ascii=False)))
        assert n3memory.cmd_hook_submit() == 0
        conn = get_connection(n3memory.DB_PATH)
        rows = get_all_memories(conn)
        conn.close()
        assert any("`pytest -v`" in r["content"] for r in rows)


class TestStopIdempotency:
    def test_no_import_added(self, tmp_path: Path, monkeypatch):
        proj = tmp_path / "proj"
        proj.mkdir()
        monkeypatch.chdir(proj)
        assert n3memory.cmd_stop() == 0
        assert not (proj / ".claude" / "CLAUDE.md").exists()

    def test_rules_file_created(self, tmp_path: Path, monkeypatch):
        proj = tmp_path / "proj2"
        proj.mkdir()
        monkeypatch.chdir(proj)
        assert n3memory.cmd_stop() == 0
        beh = proj / ".agents" / "rules" / "n3mc-behavior.md"
        assert beh.is_file()
        assert beh.read_text(encoding="utf-8").startswith("<!-- n3mc-free-antigravity-behavior v3 -->")

    def test_home_folder_untouched(self, tmp_path: Path, monkeypatch):
        home = Path(os.path.expanduser("~"))
        claude_md = home / ".claude" / "CLAUDE.md"
        claude_md.parent.mkdir(parents=True, exist_ok=True)
        orig_bytes = b"# user personal claude md\n"
        claude_md.write_bytes(orig_bytes)

        monkeypatch.chdir(home)
        assert n3memory.cmd_stop() == 0
        assert not (home / ".agents" / "rules" / "n3mc-behavior.md").exists()
        assert claude_md.read_bytes() == orig_bytes

    def test_project_dir_from_environment(self, tmp_path: Path, monkeypatch):
        cwd_dir = tmp_path / "some_subdir"
        proj_dir = tmp_path / "actual_project"
        cwd_dir.mkdir()
        proj_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(proj_dir))
        assert n3memory.cmd_stop() == 0
        assert (proj_dir / ".agents" / "rules" / "n3mc-behavior.md").is_file()
        assert not (cwd_dir / ".agents" / "rules" / "n3mc-behavior.md").exists()

        # CLAUDE_PROJECT_DIR がホームを指すときは何も作らない
        home = Path(os.path.expanduser("~"))
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(home))
        assert n3memory.cmd_stop() == 0
        assert not (home / ".agents" / "rules" / "n3mc-behavior.md").exists()
