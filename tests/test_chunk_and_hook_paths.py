"""Layer 5: チャンク長上限・Windows フックパス認識テスト（§7 test_chunk_and_hook_paths.py）."""

from __future__ import annotations

import json
import os
from pathlib import Path

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.processor import chunk_text


class TestChunkLimit:
    def test_no_chunk_longer_than_max_chars(self):
        text = "x" * 10 + "\n\n" + "y" * 400
        chunks = chunk_text(text, max_chars=400, overlap=40)
        assert all(len(c) <= 400 for c in chunks)
        assert sum(c.count("x") for c in chunks) >= 10
        assert sum(c.count("y") for c in chunks) >= 400

        ja = "これはテスト文です。" * 80
        ja_chunks = chunk_text(ja, max_chars=120, overlap=20)
        assert all(len(c) <= 120 for c in ja_chunks)


class TestWindowsHookPaths:
    def test_backslash_unquoted_recognized_and_replaced(self, monkeypatch):
        assert n3memory.is_own_hook(r"C:\Tools\n3mc-free-antigravity-hook.exe", "PreInvocation") is True
        assert n3memory.is_own_hook(r"C:\Tools\n3mc-free-antigravity-stop-hook.exe", "Stop") is True

        hooks_path = Path(os.environ["N3MC_HOOKS_CONFIG_PATH"])
        hooks_path.parent.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(
            json.dumps(
                {
                    n3memory.HOOK_KEY: {
                        "PreInvocation": [{"type": "command", "command": r"C:\Tools\n3mc-free-antigravity-hook.exe"}],
                        "Stop": [{"type": "command", "command": r"C:\Tools\n3mc-free-antigravity-stop-hook.exe"}],
                    }
                }
            ),
            encoding="utf-8",
        )
        assert n3memory.cmd_init() == 0
        updated = json.loads(hooks_path.read_text(encoding="utf-8"))
        assert len(updated[n3memory.HOOK_KEY]["PreInvocation"]) == 1
        assert len(updated[n3memory.HOOK_KEY]["Stop"]) == 1
        assert updated[n3memory.HOOK_KEY]["PreInvocation"][0]["timeout"] == 120
