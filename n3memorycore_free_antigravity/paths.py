"""N3MemoryCore Free for Antigravity のパス解決モジュール."""

from __future__ import annotations

import os
import sys


def _resolve_home_dir() -> str:
    env_home = os.environ.get("N3MC_FREE_ANTIGRAVITY_HOME")
    if env_home:
        return os.path.abspath(os.path.expanduser(env_home))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".n3mc-free-antigravity"))


def hooks_config_path() -> str:
    """Antigravity フック設定ファイル（hooks.json）の絶対パスを返す."""
    override = os.environ.get("N3MC_HOOKS_CONFIG_PATH")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".gemini", "config", "hooks.json"))


HOME_DIR = _resolve_home_dir()
MEMORY_DIR = os.path.join(HOME_DIR, ".memory")
DB_PATH = os.path.join(MEMORY_DIR, "n3memory.db")
PID_FILE = os.path.join(MEMORY_DIR, "n3mc.pid")
AUDIT_LOG = os.path.join(MEMORY_DIR, "audit.log")
CONFIG_FILE = os.path.join(HOME_DIR, "config.json")
NOTICES_FILE = os.path.join(MEMORY_DIR, "notices.json")
SERVER_LOG = os.path.join(MEMORY_DIR, "server.log")
SERVER_START_FAILED = os.path.join(MEMORY_DIR, "server_start_failed")
TURN_ID_FILE = os.path.join(MEMORY_DIR, "turn_id.txt")
CONTEXT_FILE = os.path.join(MEMORY_DIR, "memory_context.md")


def strip_group_other(path: str) -> None:
    """POSIX: take the group and other bits off ``path`` (an earlier version may have made it 0664 / 0775).
    A failing chmod is ignored."""
    if os.name == "nt":
        return
    try:
        mode = os.stat(path).st_mode & 0o777
        if mode & 0o077:
            os.chmod(path, mode & 0o700)
    except OSError:
        pass


def _private_dir(path: str) -> None:
    if path:
        os.makedirs(path, mode=0o700, exist_ok=True)
        strip_group_other(path)


def append_audit_line(path: str, line: str) -> None:
    """Append one line to audit.log, which only the user can read: the log is created 0600, its folder and
    the data folder are kept 0700, and audit.log / audit.log.1 lose group and other bits."""
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.basename(folder) == ".memory":   # the data folder above .memory holds the database too
        _private_dir(os.path.dirname(folder))
    _private_dir(folder)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    strip_group_other(path)
    strip_group_other(path + ".1")


def claude_paths(project_dir: str | None = None) -> dict[str, str]:
    """プロジェクトフォルダ配下のルール・旧設定パスを返す."""
    base = os.path.abspath(project_dir) if project_dir else os.path.abspath(os.getcwd())
    claude_dir = os.path.join(base, ".claude")
    agents_dir = os.path.join(base, ".agents")
    return {
        "project_dir": base,
        "agents_rules_dir": os.path.join(agents_dir, "rules"),
        "behavior_md": os.path.join(agents_dir, "rules", "n3mc-behavior.md"),
        "claude_dir": claude_dir,
        "claude_md": os.path.join(claude_dir, "CLAUDE.md"),
    }


def python_cmd() -> list[str]:
    """子 Python プロセスを起動するコマンドを返す（安全なインポートパス）."""
    cmd = [sys.executable]
    try:
        cwd = os.path.normcase(os.path.abspath(os.getcwd()))
        pkg_parent = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if sys.version_info >= (3, 11) and pkg_parent != cwd:
            cmd.append("-P")
    except Exception:  # noqa: BLE001
        pass
    return cmd
