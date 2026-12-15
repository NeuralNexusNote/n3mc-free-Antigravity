"""Layer 4: フック統合テスト（§7 test_hooks.py, 23 テスト）."""

from __future__ import annotations

import json
from pathlib import Path

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import count_memories, get_connection, init_db
from n3memorycore_free_antigravity.core.processor import add_chunk_prefixes, chunk_text, purify_text


class TestChunkText:
    def test_short_text_single_record(self):
        assert chunk_text("short text", max_chars=400, overlap=40) == ["short text"]

    def test_long_text_multiple_chunks(self):
        txt = " ".join(f"Sentence number {i} is here." for i in range(40))
        chunks = chunk_text(txt, max_chars=200, overlap=20)
        assert len(chunks) > 1
        assert all(len(c) <= 200 for c in chunks)

    def test_prefixes_numbered(self):
        assert add_chunk_prefixes(["a", "b"], "user") == ["[user 1/2] a", "[user 2/2] b"]

    def test_single_chunk_no_number(self):
        assert add_chunk_prefixes(["only"], "assistant") == ["[assistant] only"]

    def test_paragraph_split(self):
        txt = ("A" * 180) + "\n\n" + ("B" * 180) + "\n\n" + ("C" * 180)
        chunks = chunk_text(txt, max_chars=400, overlap=40)
        assert len(chunks) >= 2
        assert all(len(c) <= 400 for c in chunks)

    def test_hard_window_fallback(self):
        txt = "X" * 950
        chunks = chunk_text(txt, max_chars=400, overlap=40)
        assert len(chunks) >= 3
        assert all(len(c) <= 400 for c in chunks)


class TestStripImages:
    def test_plain_text_unchanged(self):
        assert n3memory._strip_images("hello") == "hello"

    def test_base64_image_stripped(self):
        payload = [
            {"type": "text", "text": "describe this"},
            {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
        ]
        assert n3memory._strip_images(payload) == "describe this"

    def test_image_only_payload_returns_empty(self):
        payload = [{"type": "image", "source": {"type": "base64", "data": "AAAA"}}]
        assert n3memory._strip_images(payload) == ""


class TestExtractText:
    def test_plain_string(self):
        assert n3memory._extract_text("hello") == "hello"

    def test_multimodal_json_list(self):
        raw = json.dumps([{"type": "text", "text": "part1"}, {"type": "image", "data": "x"}])
        assert n3memory._extract_text(raw) == "part1"

    def test_image_only_empty(self):
        raw = json.dumps([{"type": "image", "data": "x"}])
        assert n3memory._extract_text(raw) == ""

    def test_empty_input(self):
        assert n3memory._extract_text("") == ""
        assert n3memory._extract_text(None) == ""

    def test_json_text_is_kept_as_typed(self):
        for s in ("[1, 2, 3]", '["apple", "banana"]', "[]", '[{"id": 1}]'):
            assert n3memory._extract_text(s) == s


class TestCompleteRecording:
    def test_short_claude_response_saved(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        rc = n3memory.cmd_save_antigravity_turn(
            json.dumps({"conversationId": "c1", "hookEventName": "Stop", "last_assistant_message": "ok"})
        )
        assert rc == 0
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()

    def test_short_user_message_saved(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        rc = n3memory.cmd_hook_submit(
            json.dumps({"conversationId": "c2", "hookEventName": "PreInvocation", "lastUserInput": "hello"})
        )
        assert rc == 0
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 1
        conn.close()

    def test_skip_pattern_abolished(self, monkeypatch):
        monkeypatch.setattr(n3memory, "ensure_server", lambda cfg: False)
        for word in ("ok", "yes", "thanks"):
            n3memory.cmd_hook_submit(
                json.dumps({"conversationId": f"c-{word}", "hookEventName": "PreInvocation", "lastUserInput": word})
            )
        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 3
        conn.close()

    def test_code_block_replaced_in_purify(self):
        assert purify_text("hi\n```py\nx=1\n```\nbye") == "hi\n[code omitted]\nbye"

    def test_inline_code_preserved_in_purify(self):
        assert purify_text("run `pytest` now") == "run `pytest` now"


class TestStopIdempotency:
    def test_no_import_added(self, tmp_path: Path, monkeypatch):
        proj = tmp_path / "proj"
        proj.mkdir()
        monkeypatch.chdir(proj)
        assert n3memory.cmd_stop(hook_input=False) == 0
        assert not (proj / ".claude" / "CLAUDE.md").exists()

    def test_rules_file_created(self, tmp_path: Path, monkeypatch):
        proj = tmp_path / "proj2"
        proj.mkdir()
        monkeypatch.chdir(proj)
        assert n3memory.cmd_stop(hook_input=False) == 0
        rules = proj / ".agents" / "rules" / "n3mc-behavior.md"
        assert rules.is_file()
        assert rules.read_text(encoding="utf-8").startswith("<!-- n3mc-free-antigravity-behavior v4 -->")

    def test_home_folder_untouched(self, monkeypatch):
        home = Path.home()
        claude_md = home / ".claude" / "CLAUDE.md"
        claude_md.parent.mkdir(parents=True, exist_ok=True)
        orig = b"# user home claude md\n"
        claude_md.write_bytes(orig)
        monkeypatch.chdir(home)
        assert n3memory.cmd_stop(hook_input=False) == 0
        assert not (home / ".agents" / "rules" / "n3mc-behavior.md").exists()
        assert claude_md.read_bytes() == orig

    def test_project_dir_from_environment(self, tmp_path: Path, monkeypatch):
        cwd_dir = tmp_path / "cwd"
        env_dir = tmp_path / "env_proj"
        cwd_dir.mkdir()
        env_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(env_dir))
        assert n3memory.cmd_stop(hook_input=False) == 0
        assert (env_dir / ".agents" / "rules" / "n3mc-behavior.md").is_file()
        assert not (cwd_dir / ".agents" / "rules" / "n3mc-behavior.md").exists()

        # CLAUDE_PROJECT_DIR がホームフォルダを指すときは何も作らない
        home = Path.home()
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(home))
        assert n3memory.cmd_stop(hook_input=False) == 0
        assert not (home / ".agents" / "rules" / "n3mc-behavior.md").exists()
