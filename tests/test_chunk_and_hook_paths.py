"""Layer 5: チャンク長上限・Windows フックパス認識のテスト（モデル不要）。"""

from __future__ import annotations

import json
from pathlib import Path

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.processor import chunk_text


class TestChunkLimit:
    def test_chunks_never_exceed_max_chars(self):
        # 段落境界 + 長い段落
        src = "x" * 10 + "\n\n" + "y" * 400
        chunks = chunk_text(src, max_chars=400, overlap=40)
        assert all(len(c) <= 400 for c in chunks)
        joined = "".join(chunks)
        assert joined.count("x") >= 10
        assert joined.count("y") >= 400

        # 小さい max_chars と日本語の文
        jp = "これは最初の文です。これは二番目の文です！これは三番目の文ですか？最後に四番目の文が続きます。"
        jp_chunks = chunk_text(jp, max_chars=25, overlap=8)
        assert len(jp_chunks) > 1
        assert all(len(c) <= 25 for c in jp_chunks)


class TestWindowsHookPaths:
    def test_is_own_hook_recognizes_unquoted_backslash_paths(self):
        assert n3memory.is_own_hook(r"C:\Tools\n3mc-free-antigravity-hook.exe", event="PreInvocation")
        assert n3memory.is_own_hook(r"C:\Tools\n3mc-free-antigravity-stop-hook.exe", event="Stop")

    def test_init_replaces_backslash_entry_without_duplicating(self, tmp_path: Path):
        hooks_file = Path(n3memory.HOOKS_CONFIG_PATH)
        hooks_file.parent.mkdir(parents=True, exist_ok=True)
        hooks_file.write_text(
            json.dumps(
                {
                    n3memory.HOOK_KEY: {
                        "PreInvocation": [
                            {"type": "command", "command": r"C:\Tools\n3mc-free-antigravity-hook.exe"}
                        ],
                        "Stop": [
                            {"type": "command", "command": r"C:\Tools\n3mc-free-antigravity-stop-hook.exe"}
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        assert n3memory.cmd_init() == 0
        updated = json.loads(hooks_file.read_text(encoding="utf-8"))
        assert len(updated[n3memory.HOOK_KEY]["PreInvocation"]) == 1
        assert len(updated[n3memory.HOOK_KEY]["Stop"]) == 1
        assert updated[n3memory.HOOK_KEY]["PreInvocation"][0]["timeout"] == 120
        assert updated[n3memory.HOOK_KEY]["Stop"][0]["timeout"] == 120
