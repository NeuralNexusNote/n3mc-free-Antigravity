# tests/test_spec_change.py — the rules template v4, private audit.log, overlap at a word
import hashlib
import os
import stat

import pytest

from n3memorycore_free_antigravity import n3memory as nm
from n3memorycore_free_antigravity import paths as P
from n3memorycore_free_antigravity.core import processor as proc

PKG = "n3memorycore_free_antigravity"


class TestBehaviorTemplate:
    def test_v4_text(self):
        t = nm._BEHAVIOR_MD_CONTENT
        assert t.splitlines()[0] == "<!-- n3mc-free-antigravity-behavior v5 -->" == nm._BEHAVIOR_MD_MARKER
        assert "## What Is Not Saved" in t and "[code omitted]" in t
        assert "`{cli} --search \"<keywords>\"`" in t and "starts\nwith `python -m` or `python3 -m`" in t
        assert f"{PKG}.n3memory" not in t
        assert "character-for-character" not in t and "skip-pattern" not in t

    def test_known_hashes(self):
        assert {"ed71d5f581ff7d49", "46fb0b4810bf85a7"} <= nm._KNOWN_BEHAVIOR_MD_HASHES  # v3 of 1.9.1 - 1.9.2, 1.9.5
        assert "70ad83a599fd29c4" in nm._KNOWN_BEHAVIOR_MD_HASHES  # v4
        assert hashlib.sha256(nm._BEHAVIOR_MD_CONTENT.encode()).hexdigest()[:16] not in nm._KNOWN_BEHAVIOR_MD_HASHES


    def test_rendered_with_full_path(self, tmp_path, monkeypatch):
        """Behavior Guidelines File Versioning: {cli} is this Python by its full path."""
        monkeypatch.setattr(nm.sys, "executable", "C:/Py 3/python.exe")
        r = nm._render_behavior_md()
        assert '`"C:/Py 3/python.exe" -m n3memorycore_free_antigravity.n3memory --search "<keywords>"`' in r and "{cli}" not in r
        assert nm._strip_cli_form(r) == nm._BEHAVIOR_MD_CONTENT
        p = tmp_path / ".agents" / "rules" / "n3mc-behavior.md"
        assert nm._ensure_behavior_md(str(tmp_path)) == "written" and p.read_text(encoding="utf-8") == r
        assert nm._ensure_behavior_md(str(tmp_path)) == "current"
        # Another Python (a moved venv): rewritten with this one, the old file kept as a backup.
        monkeypatch.setattr(nm.sys, "executable", "/home/u/venv/bin/python3")
        assert nm._ensure_behavior_md(str(tmp_path)) == "replaced"
        assert "`/home/u/venv/bin/python3 -m n3memorycore_free_antigravity.n3memory --search" in p.read_text(encoding="utf-8")
        assert [b.read_text(encoding="utf-8") for b in p.parent.glob(p.name + ".bak-n3mc-*")] == [r]
        # A file that only starts like an earlier template is the user's: not replaced.
        p.write_text("<!-- n3mc-free-antigravity-behavior v4 -->\n# N3MemoryCore Behavioral Guidelines\nrest\n", encoding="utf-8")
        assert nm._ensure_behavior_md(str(tmp_path)) == "edited"
        # A user edit at the current version is kept.
        p.write_text(nm._render_behavior_md() + "my line\n", encoding="utf-8")
        assert nm._ensure_behavior_md(str(tmp_path)) == "current"
        assert p.read_text(encoding="utf-8").endswith("my line\n")


class TestAuditLogIsPrivate:
    def test_write_works(self, tmp_path):
        log = tmp_path / "h" / ".memory" / "audit.log"
        P.append_audit_line(str(log), '{"x": 1}')
        assert open(log, encoding="utf-8").read() == '{"x": 1}\n'

    def test_hooks_write_through_it(self, tmp_path, monkeypatch):
        from n3memorycore_free_antigravity import n3mc_hook, n3mc_stop_hook
        for m in (n3mc_hook, n3mc_stop_hook):
            log = tmp_path / m.__name__ / "audit.log"
            monkeypatch.setattr(m, "AUDIT_LOG", str(log))
            m._write_audit("raw", {"k": 1})
            import json
            rec = json.loads(log.read_text(encoding="utf-8"))
            assert rec["raw"] == "raw" and rec["payload"] == {"k": 1}

    @pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
    def test_new_files_private(self, tmp_path):
        old = os.umask(0o002)
        try:
            home = tmp_path / "h"
            log = home / ".memory" / "audit.log"
            P.append_audit_line(str(log), "a")
        finally:
            os.umask(old)
        assert stat.S_IMODE(os.stat(log).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(home).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(home / ".memory").st_mode) == 0o700

    @pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
    def test_earlier_modes_tightened(self, tmp_path):
        home = tmp_path / "h"
        mem = home / ".memory"
        mem.mkdir(parents=True)
        log = mem / "audit.log"
        for f in (log, mem / "audit.log.1"):
            f.write_text("x\n")
            os.chmod(f, 0o664)
        os.chmod(mem, 0o775)
        os.chmod(home, 0o775)
        P.append_audit_line(str(log), "a")
        assert stat.S_IMODE(os.stat(log).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(mem / "audit.log.1").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(mem).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(home).st_mode) == 0o700

    def test_failing_chmod_does_not_fail_write(self, tmp_path, monkeypatch):
        def boom(*a, **k):
            raise OSError("no")
        monkeypatch.setattr(os, "chmod", boom)
        log = tmp_path / "h" / ".memory" / "audit.log"
        P.append_audit_line(str(log), "b")
        assert open(log, encoding="utf-8").read().endswith("b\n")


class TestChunkOverlapStartsAtWord:
    def test_english_chunks_start_at_word(self):
        text = " ".join(f"information{i} retrieval{i} ranking{i}." for i in range(60))
        chunks = proc.chunk_text(text, 400, 40)
        assert len(chunks) > 2
        for prev, c in zip(chunks, chunks[1:]):
            first = c.split()[0]
            assert first in prev.split() or first in text.split(), first
            assert len(c) <= 400

    def test_japanese_overlap_stays_40(self):
        text = "これは日本語の長い文章です" * 20 + "。" + "続きの文章もとても長いです" * 20 + "。"
        chunks = proc.chunk_text(text, 400, 40)
        assert len(chunks) >= 2
        assert chunks[1].startswith(chunks[0][-40:])

    def test_overlap_tail(self):
        assert proc._overlap_tail("aaa bbbcccdddeee", 8) == "ccdddeee"
        assert proc._overlap_tail("hello world again", 8) == "again"
        assert proc._overlap_tail("hello world again", 6) == " again"
        assert proc._overlap_tail("日本語の文章です", 4) == "文章です"
