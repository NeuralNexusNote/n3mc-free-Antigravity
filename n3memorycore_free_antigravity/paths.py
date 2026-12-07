"""Path resolution and safe child Python invocation for N3MemoryCore (Antigravity Free)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional


def _resolve_home_dir() -> str:
    env_home = os.environ.get("N3MC_FREE_ANTIGRAVITY_HOME")
    if env_home:
        return os.path.abspath(os.path.expanduser(env_home))
    return os.path.abspath(os.path.expanduser(os.path.join("~", ".n3mc-free-antigravity")))


def _resolve_hooks_config_path() -> str:
    env_path = os.environ.get("N3MC_HOOKS_CONFIG_PATH")
    if env_path:
        return os.path.abspath(os.path.expanduser(env_path))
    return os.path.abspath(os.path.expanduser(os.path.join("~", ".gemini", "config", "hooks.json")))


HOME_DIR: str = _resolve_home_dir()
MEMORY_DIR: str = os.path.join(HOME_DIR, ".memory")
DB_PATH: str = os.path.join(MEMORY_DIR, "n3memory.db")
PID_FILE: str = os.path.join(MEMORY_DIR, "n3mc.pid")
AUDIT_LOG: str = os.path.join(MEMORY_DIR, "audit.log")
CONFIG_FILE: str = os.path.join(HOME_DIR, "config.json")
NOTICES_FILE: str = os.path.join(MEMORY_DIR, "notices.json")
SERVER_LOG: str = os.path.join(MEMORY_DIR, "server.log")
SERVER_START_FAILED: str = os.path.join(MEMORY_DIR, "server_start_failed")
TURN_ID_FILE: str = os.path.join(MEMORY_DIR, "turn_id.txt")
CONTEXT_FILE: str = os.path.join(MEMORY_DIR, "memory_context.md")
HOOKS_CONFIG_PATH: str = _resolve_hooks_config_path()


def claude_paths(base_dir: Optional[str] = None) -> Dict[str, str]:
    """プロジェクト固有の .claude/ および .agents/rules/ のパスを解決する。"""
    root = os.path.abspath(base_dir) if base_dir else os.path.abspath(os.getcwd())
    claude_dir = os.path.join(root, ".claude")
    agents_rules_dir = os.path.join(root, ".agents", "rules")
    return {
        "root": root,
        "claude_dir": claude_dir,
        "claude_md": os.path.join(claude_dir, "CLAUDE.md"),
        "agents_rules_dir": agents_rules_dir,
        "behavior_md": os.path.join(agents_rules_dir, "n3mc-behavior.md"),
    }


def python_cmd() -> list[str]:
    """The command that starts a child Python: [sys.executable], plus -P on Python 3.11 and later so
    that the child does not put the current folder on sys.path (see the safe-path block at the top of
    the entry modules). -P is left out when this package itself lives in the current folder (a source
    checkout run in place), because the child could then not find the package."""
    import sys

    cmd = [sys.executable]
    try:
        cwd = os.path.normcase(os.path.abspath(os.getcwd()))
        pkg_parent = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if sys.version_info >= (3, 11) and pkg_parent != cwd:
            cmd.append("-P")
    except Exception:  # noqa: BLE001
        pass
    return cmd
