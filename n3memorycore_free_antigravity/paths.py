"""データフォルダ (~/.n3mc-free-antigravity または $N3MC_FREE_ANTIGRAVITY_HOME) と
Antigravity フック設定ファイル (~/.gemini/config/hooks.json または $N3MC_HOOKS_CONFIG_PATH) を解決する。

コード本体はパッケージ内に、個人データはリポジトリ外に置く。
"""
import os


def _resolve_home_dir() -> str:
    env = os.environ.get("N3MC_FREE_ANTIGRAVITY_HOME")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".n3mc-free-antigravity"))


def _resolve_hooks_config_file() -> str:
    env = os.environ.get("N3MC_HOOKS_CONFIG_PATH")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.abspath(os.path.join(os.path.expanduser("~"), ".gemini", "config", "hooks.json"))


HOME_DIR = _resolve_home_dir()
MEMORY_DIR = os.path.join(HOME_DIR, ".memory")
CONFIG_FILE = os.path.join(HOME_DIR, "config.json")
CONFIG_LOCK = os.path.join(MEMORY_DIR, "config.lock")
DB_PATH = os.path.join(MEMORY_DIR, "n3memory.db")
PID_FILE = os.path.join(MEMORY_DIR, "n3mc.pid")
AUDIT_LOG = os.path.join(MEMORY_DIR, "audit.log")
SERVER_LOG = os.path.join(MEMORY_DIR, "server.log")
SERVER_START_FAILED = os.path.join(MEMORY_DIR, "server_start_failed")
NOTICES_FILE = os.path.join(MEMORY_DIR, "notices.json")
TURN_ID_FILE = os.path.join(MEMORY_DIR, "turn_id.txt")
VEC_MODEL_FILE = os.path.join(MEMORY_DIR, "vec_model.txt")
# memory_context.md は現在書き込まない。旧版の後片付け専用。
CONTEXT_FILE = os.path.join(MEMORY_DIR, "memory_context.md")
CONTEXT_RETIRED_MARKER = os.path.join(MEMORY_DIR, ".memory_context_retired")
HOOKS_CONFIG_FILE = _resolve_hooks_config_file()


def antigravity_paths(project_dir=None) -> dict:
    """プロジェクト固有の .agents/ パスを解決する。"""
    base = os.path.abspath(project_dir if project_dir is not None else os.getcwd())
    agents_dir = os.path.join(base, ".agents")
    rules_dir = os.path.join(agents_dir, "rules")
    return {
        "project": base,
        "agents_dir": agents_dir,
        "claude_dir": agents_dir,
        "rules_dir": rules_dir,
        "behavior_md": os.path.join(rules_dir, "n3mc-behavior.md"),
        "claude_md": os.path.join(base, ".claude", "CLAUDE.md"),
    }


def claude_paths(project_dir=None) -> dict:
    """互換性のためのエイリアス（Antigravity 版では .agents/ を指す）。"""
    return antigravity_paths(project_dir)


def python_cmd():
    """子 Python プロセスを起動するコマンドを返す。
    Python 3.11 以降ではカレントディレクトリを sys.path に載せないよう -P を付ける
    （ただしこのパッケージ自体がカレントディレクトリにあるチェックアウト実行時は除く）。
    """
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
