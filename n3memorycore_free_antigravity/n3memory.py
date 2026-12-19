"""N3MemoryCore Free for Antigravity — メイン CLI および常駐 FastAPI サーバー."""

import os as _os
import sys as _sys

if __name__ == "__main__":
    # Safe import path. Started as `python -m <package>.<module>`, Python has put the current folder
    # first on sys.path, so a file there named like a module imported below would run inside this
    # program. Drop that entry, unless this package itself lives in the current folder (a source
    # checkout run in place). Nothing else may be imported before this block.
    try:
        _cwd = _os.path.normcase(_os.path.abspath(_os.getcwd()))
        _pkg_parent = _os.path.normcase(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        if _sys.path and _os.path.normcase(_os.path.abspath(_sys.path[0])) == _cwd and _pkg_parent != _cwd:
            del _sys.path[0]
    except Exception:  # noqa: BLE001
        pass

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from uuid_extensions import uuid7

import n3memorycore_free_antigravity
from . import __version__, exclusion
from .core import processor
from .core.database import (
    FTS_TEXT_RULES,
    _FTS_PUNCT_RE,
    bigram_text,
    check_exact_duplicate,
    count_memories,
    delete_meta,
    find_unindexed_memories,
    fts_index_text,
    get_all_memories,
    get_connection,
    get_memories_by_turn_id,
    get_meta,
    init_db,
    insert_memory,
    insert_memory_once,
    migrate_schema,
    search_vector,
    serialize_vector,
    set_meta,
    strip_fts_punctuation,
    vec_table_dim,
)
from .core.processor import (
    NO_RESULTS,
    _fmt_saved,
    add_chunk_prefixes,
    chunk_text,
    cosine_sim_from_l2,
    embed_passage,
    hybrid_search,
    purify_text,
    render_memory_context,
    render_placeholder,
    sanitize_surrogates,
    set_embed_model,
)
from .paths import (
    AUDIT_LOG,
    CONFIG_FILE,
    CONTEXT_FILE,
    DB_PATH,
    HOME_DIR,
    MEMORY_DIR,
    NOTICES_FILE,
    PID_FILE,
    SERVER_LOG,
    SERVER_START_FAILED,
    TURN_ID_FILE,
    append_audit_line,
    claude_paths,
    hooks_config_path,
    python_cmd,
)

AGENT_NAME = "antigravity"
HOOK_KEY = "n3memorycore-free-antigravity"
HOOK_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT = 5.0
HTTP_TIMEOUT = 30.0
SERVER_WAIT_SECONDS = 60.0
SERVER_START_COOLDOWN_SECONDS = 300.0
AUDIT_ROTATE_BYTES = 50 * 1024 * 1024
HOUSEKEEPING_MAX_AGE_SECONDS = 30 * 86400
TRANSCRIPT_MAX_READ_BYTES = 5 * 1024 * 1024

DEFAULT_CONFIG: dict[str, Any] = {
    "owner_id": None,
    "local_id": None,
    "bind_host": "127.0.0.1",
    "server_port": 18527,
    "connect_server_port": None,
    "connect_server_root": None,
    "embed_model": "intfloat/multilingual-e5-base",
    "half_life_days": 90,
    "bm25_min_threshold": 0.1,
    "search_result_limit": 20,
    "min_score": 0.2,
    "search_query_max_chars": 2000,
    "vector_min_cos": 0.85,
    "relative_min_score_ratio": 0.6,
    "min_results": 3,
    "pair_top_n": 3,
    "pair_max_chars": 3000,
    "version_order_enabled": True,
    "version_sim_threshold": 0.98,
    "version_min_chars": 100,
    "reply_sim_rerank_enabled": False,
    "reply_sim_alpha": 0.3,
    "reply_sim_floor": 0.80,
    "reply_sim_span": 0.15,
    "weak_related_bonus": 0.025,
    "pair_dedupe_enabled": True,
    # Search precision improvements (CPU-only, backwards-compatible; set False to disable)
    "fts_stopwords": True,
    "fact_evidence_gate_enabled": True,
}

_SYSTEM_PROMPT_PREFIXES = (
    "<task-notification>",
    "<agent-message from=",
    "<system-reminder>",
)

_BEHAVIOR_MD_MARKER = "<!-- n3mc-free-antigravity-behavior v5 -->"
_KNOWN_BEHAVIOR_MD_HASHES = frozenset(
    {
        "ade0a59b94f59f9a",
        "34ed39efe5a3833d",
        "5af3c015c06c62c1",
        "ed71d5f581ff7d49",
        "46fb0b4810bf85a7",
        "70ad83a599fd29c4",  # v4
    }
)
_BEHAVIOR_MD_CONTENT = (
    "<!-- n3mc-free-antigravity-behavior v5 -->\n"
    "# N3MemoryCore Behavioral Guidelines\n"
    "\n"
    "These guidelines apply to every Antigravity session in this project. They are\n"
    "loaded automatically from `.agents/rules/` at session start.\n"
    "\n"
    "## Fully Automatic Saving\n"
    "All conversations are saved by hooks (PreInvocation + Stop). Do NOT call\n"
    "`--buffer` manually. Every non-empty user message is recorded, and of each\n"
    "Antigravity response the last message; there is no length filter. Make NO\n"
    "acknowledgement when a save succeeds — silence is correct.\n"
    "\n"
    "## What Is Not Saved\n"
    "A record is not a full copy of the session. Fenced code blocks are saved as\n"
    "`[code omitted]`. Of each Antigravity turn only the last message is saved: earlier\n"
    "messages, tool calls and their output (command output, file contents) are not.\n"
    "A turn the user asks not to save and a message that holds a credential are not\n"
    "saved. When you need code or output that a record mentions, read the file or\n"
    "run the command again.\n"
    "\n"
    "## Recalled Memory Context\n"
    "Every turn, the PreInvocation hook adds a `# Recalled Memory Context` block\n"
    "to your context. Read `## Top matches` first; use\n"
    "`## Previous matching Q-A exchanges` as supporting context. When several\n"
    "versions of the same content appear, the one with the newest `saved` time is\n"
    "the current one. If the block contains a `> ⚠️ N3MC notice:` line, tell the\n"
    "user what it says.\n"
    "\n"
    "## Weak Matches\n"
    "Records under `## Possibly related (weak matches — may be unrelated)` did not\n"
    "pass the relevance floors and are often unrelated. Use one only when it is\n"
    "actually relevant to the question; if it is not, ignore it and do not mention\n"
    "it.\n"
    "\n"
    "## Active RAG\n"
    "When prior context would help, run a search proactively. **Always invoke via\n"
    '`{cli} --search "<keywords>"`**: the Python that has N3MC, by its full path.\n'
    "Do NOT use the bare `n3mc-free-antigravity` console script, `python` or\n"
    "`python3`: in the subprocess Antigravity spawns, the Python `Scripts/`\n"
    "directory may be missing from `PATH`, and `python` may be missing or another\n"
    "Python (only a Microsoft Store shortcut on Windows, no `python` command on\n"
    "Linux, another venv). When a line shown to you gives a command that starts\n"
    "with `python -m` or `python3 -m`, run it with the full-path form above instead.\n"
    "\n"
    "## Cut Exchanges\n"
    "A Q-A exchange may end with a line like\n"
    "`_(N more chunk(s) of this exchange omitted. Full text: ...)_`. If the omitted\n"
    "part is needed for your answer, run the command shown there\n"
    "(`{cli} --show-turn <turn_id>`) and read the full\n"
    "text before answering.\n"
    "\n"
    "## Recall Acknowledgment\n"
    "When recalled memory actually shapes your reply (you are recalling something\n"
    "saved earlier), open the reply with a short acknowledgment in the user's\n"
    'language — e.g. "Pulling this from earlier memory in this session." or\n'
    "「前回の回答がメモリに保存されています。」 If no relevant memory was found,\n"
    "or it did not influence your answer, do NOT announce anything.\n"
    "\n"
    "## Fatal-Failure Warning\n"
    "If a save fails physically, surface the warning prominently:\n"
    "> ⚠️ Physical save failed. Current memories may be lost.\n"
)

SHELL_SPECIAL = frozenset(" \t'\"&|;<>()$`\\!#*?[]{}~")
_SESSION_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)

_PROCESS_SESSION_ID = str(uuid.uuid4())
_FOREIGN_SERVER_ROOT: str | None = None
_QUICK_CHECK_DONE = False
_SERVER_LISTEN_PORT: int | None = None
_SERVER_CONFIG: dict[str, Any] = {}
_SERVER_CODE_VERSION: str = ""
_LAST_CONFIG_BYTES_FOR_VERSION: bytes | None = None

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# ユーティリティ（アトミック書込・ロック・通知・監査ログ）
# ---------------------------------------------------------------------------


def _atomic_write_text(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _append_audit_stage(record: dict[str, Any]) -> None:
    try:
        rec = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), **record}
        append_audit_line(AUDIT_LOG, json.dumps(rec, ensure_ascii=True))
    except Exception as exc:  # noqa: BLE001
        print(f"N3MC: audit.log write failed: {exc}", file=sys.stderr)


@contextlib.contextmanager
def _file_lock(lock_path: str, retry_interval: float, max_wait: float, stale_after: float):
    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    acquired = False
    deadline = time.monotonic() + max_wait
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                st = os.stat(lock_path)
                if (time.time() - st.st_mtime) > stale_after:
                    os.unlink(lock_path)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                break
            time.sleep(retry_interval)
        except OSError:
            break
    try:
        yield acquired
    finally:
        if acquired:
            try:
                os.unlink(lock_path)
            except OSError:
                pass


def _read_notices_unlocked() -> dict[str, dict[str, Any]]:
    try:
        with open(NOTICES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001
        pass
    return {}


def _write_notices_unlocked(data: dict[str, dict[str, Any]]) -> None:
    try:
        _atomic_write_text(NOTICES_FILE, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        print(f"N3MC: notices.json write failed: {exc}", file=sys.stderr)


def _notify(key: str, message: str) -> None:
    print(f"N3MC notice ({key}): {message}", file=sys.stderr)
    lock_path = NOTICES_FILE + ".lock"
    changed = False
    with _file_lock(lock_path, retry_interval=0.02, max_wait=2.0, stale_after=10.0):
        data = _read_notices_unlocked()
        cur = data.get(key)
        if not (isinstance(cur, dict) and cur.get("message") == message):
            data[key] = {"message": message, "last_shown": None}
            _write_notices_unlocked(data)
            changed = True
    if changed:
        _append_audit_stage({"hook": "notice", "key": key, "message": message})


def _clear_notice(key: str) -> None:
    lock_path = NOTICES_FILE + ".lock"
    with _file_lock(lock_path, retry_interval=0.02, max_wait=2.0, stale_after=10.0):
        data = _read_notices_unlocked()
        if key in data:
            del data[key]
            _write_notices_unlocked(data)


def _take_notices() -> list[str]:
    lock_path = NOTICES_FILE + ".lock"
    now = time.time()
    shown: list[str] = []
    with _file_lock(lock_path, retry_interval=0.02, max_wait=2.0, stale_after=10.0):
        data = _read_notices_unlocked()
        dirty = False
        for key, item in list(data.items()):
            if not isinstance(item, dict):
                continue
            msg = item.get("message")
            if not isinstance(msg, str) or not msg:
                continue
            last_shown = item.get("last_shown")
            if isinstance(last_shown, bool) or not isinstance(last_shown, (int, float)):
                last_shown_num = None
            else:
                last_shown_num = float(last_shown)
            if last_shown_num is None or (now - last_shown_num) >= 86400.0:
                shown.append(msg)
                item["last_shown"] = now
                dirty = True
        if dirty:
            _write_notices_unlocked(data)
    return shown


# ---------------------------------------------------------------------------
# config.json 読み込み・検証・ID 復旧・code_version
# ---------------------------------------------------------------------------


def _config_value_ok(key: str, value: Any) -> bool:
    if key not in DEFAULT_CONFIG:
        return True
    default = DEFAULT_CONFIG[key]
    if default is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(value, bool):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if key == "server_port":
        return isinstance(value, int) and 1 <= value <= 65535
    if key == "search_result_limit":
        return isinstance(value, int) and 1 <= value <= 1365
    if key in ("pair_top_n", "pair_max_chars", "search_query_max_chars", "version_min_chars"):
        return isinstance(value, int) and value >= 1
    if key == "min_results":
        return isinstance(value, int) and value >= 0
    if key in ("half_life_days", "reply_sim_span"):
        return isinstance(value, (int, float)) and float(value) > 0.0
    if key == "bm25_min_threshold":
        return isinstance(value, (int, float)) and float(value) >= 0.0
    if key in (
        "min_score",
        "vector_min_cos",
        "relative_min_score_ratio",
        "version_sim_threshold",
        "reply_sim_alpha",
        "reply_sim_floor",
        "weak_related_bonus",
    ):
        return isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0
    return isinstance(value, (int, float))


def _recover_id_from_db(column: str) -> str | None:
    if not os.path.isfile(DB_PATH):
        return None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        try:
            row = conn.execute(
                f"SELECT {column} FROM memories WHERE {column} IS NOT NULL "
                f"GROUP BY {column} ORDER BY COUNT(*) DESC LIMIT 1"
            ).fetchone()
            return str(row[0]) if row and row[0] else None
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        return None


def _read_config_file() -> tuple[bytes | None, dict[str, Any] | None, str | None]:
    """config.json を読む（作成直後の空ファイルには 2 秒以内リトライ）."""
    if not os.path.exists(CONFIG_FILE):
        return None, None, None
    attempts = 0
    while True:
        try:
            raw_bytes = pathlib.Path(CONFIG_FILE).read_bytes()
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                return raw_bytes, None, "the top level is not a JSON object"
            return raw_bytes, parsed, None
        except Exception as exc:  # noqa: BLE001
            attempts += 1
            try:
                mtime = os.path.getmtime(CONFIG_FILE)
            except OSError:
                mtime = 0.0
            if attempts < 20 and (time.time() - mtime) < 2.0:
                time.sleep(0.05)
                continue
            return (
                pathlib.Path(CONFIG_FILE).read_bytes() if os.path.exists(CONFIG_FILE) else None,
                None,
                f"{type(exc).__name__}: {exc}",
            )


def _load_config() -> dict[str, Any]:
    """config.json を読み込み、欠損キーを補完し、型検証を行う."""
    global _LAST_CONFIG_BYTES_FOR_VERSION
    os.makedirs(HOME_DIR, exist_ok=True)
    os.makedirs(MEMORY_DIR, exist_ok=True)

    # ファイルがない場合は排他作成
    if not os.path.exists(CONFIG_FILE):
        new_cfg = dict(DEFAULT_CONFIG)
        new_cfg["owner_id"] = _recover_id_from_db("owner_id") or str(uuid.uuid4())
        new_cfg["local_id"] = _recover_id_from_db("local_id") or str(uuid.uuid4())
        text = json.dumps(new_cfg, indent=2, ensure_ascii=False) + "\n"
        try:
            with open(CONFIG_FILE, "x", encoding="utf-8") as f:
                f.write(text)
            _LAST_CONFIG_BYTES_FOR_VERSION = text.encode("utf-8")
            _clear_notice("config_unreadable")
            _clear_notice("config_type")
            return new_cfg
        except FileExistsError:
            pass

    raw_bytes, parsed, err = _read_config_file()
    if err is not None or parsed is None:
        _LAST_CONFIG_BYTES_FOR_VERSION = raw_bytes
        _notify(
            "config_unreadable",
            f"{CONFIG_FILE} cannot be read ({err}). N3MC runs with default settings and did not change the file. "
            "Fix the file; the notice disappears once it can be read.",
        )
        fallback = dict(DEFAULT_CONFIG)
        fallback["owner_id"] = _recover_id_from_db("owner_id") or str(uuid.uuid4())
        fallback["local_id"] = _recover_id_from_db("local_id") or str(uuid.uuid4())
        return fallback

    _clear_notice("config_unreadable")

    # owner_id / local_id の欠損補完は config.lock で直列化
    needs_ids = not parsed.get("owner_id") or not parsed.get("local_id")
    missing_defaults = [k for k in DEFAULT_CONFIG if k not in parsed]

    if needs_ids or missing_defaults:
        lock_path = os.path.join(MEMORY_DIR, "config.lock")
        with _file_lock(lock_path, retry_interval=0.05, max_wait=10.0, stale_after=10.0):
            raw_bytes2, parsed2, err2 = _read_config_file()
            if err2 is None and parsed2 is not None:
                parsed = parsed2
                raw_bytes = raw_bytes2
            updated = dict(parsed)
            changed = False
            if not updated.get("owner_id"):
                updated["owner_id"] = _recover_id_from_db("owner_id") or str(uuid.uuid4())
                changed = True
            if not updated.get("local_id"):
                updated["local_id"] = _recover_id_from_db("local_id") or str(uuid.uuid4())
                changed = True
            for k, v in DEFAULT_CONFIG.items():
                if k not in updated:
                    updated[k] = v
                    changed = True
            if changed:
                text = json.dumps(updated, indent=2, ensure_ascii=False) + "\n"
                _atomic_write_text(CONFIG_FILE, text)
                parsed = updated
                raw_bytes = text.encode("utf-8")

    _LAST_CONFIG_BYTES_FOR_VERSION = raw_bytes

    effective = dict(DEFAULT_CONFIG)
    bad_keys: list[str] = []
    for k, v in parsed.items():
        if k in DEFAULT_CONFIG:
            if _config_value_ok(k, v):
                effective[k] = v
            else:
                bad_keys.append(k)
        else:
            effective[k] = v

    if bad_keys:
        bad_keys.sort()
        _notify(
            "config_type",
            f"{CONFIG_FILE}: these settings have a wrong type or a value out of range and were ignored "
            f"(the defaults are used): {', '.join(bad_keys)}. Write numbers without quotes.",
        )
    else:
        _clear_notice("config_type")

    return effective


def compute_code_version(config_bytes: bytes | None = None) -> str:
    """パッケージ内全 .py ファイルと config.json の内容から 16 桁の SHA-256 を算出する."""
    pkg_dir = pathlib.Path(n3memorycore_free_antigravity.__file__).resolve().parent
    h = hashlib.sha256()
    py_files = sorted(
        p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts
    )
    for p in py_files:
        rel = p.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")

    raw = config_bytes
    if raw is None and os.path.exists(CONFIG_FILE):
        try:
            raw = pathlib.Path(CONFIG_FILE).read_bytes()
        except OSError:
            raw = b""
    if raw:
        try:
            obj = json.loads(raw.decode("utf-8"))
            h.update(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        except Exception:  # noqa: BLE001
            h.update(raw)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# 接続モード（§3 "Connecting to another N3MC server on the same PC (optional)"）
# ---------------------------------------------------------------------------


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _resolve_connection_mode(cfg: dict[str, Any]) -> tuple[str, int | None, str | None]:
    """('standalone' | 'connected', port, root) を返す."""
    port = cfg.get("connect_server_port")
    root = cfg.get("connect_server_root")
    if port is None and root is None:
        _clear_notice("connection_incomplete")
        return "standalone", None, None

    port_ok = isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535
    root_ok = (
        isinstance(root, str)
        and bool(root.strip())
        and os.path.isabs(os.path.expanduser(root))
        and _norm_path(os.path.expanduser(root)) != _norm_path(HOME_DIR)
    )
    if port_ok and root_ok:
        _clear_notice("connection_incomplete")
        return "connected", int(port), os.path.abspath(os.path.expanduser(root))

    _notify(
        "connection_incomplete",
        "connect_server_port and connect_server_root must both be set to valid values to share another "
        "N3MC server's memory. This folder keeps its own memory until then.",
    )
    return "standalone", None, None


def _check_connected_target(port: int, expected_root: str) -> bool:
    """接続先の GET /health を確認し、root が一致するか検証する."""
    try:
        health = _get(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(health, dict):
        return False
    actual_root = health.get("root")
    if not isinstance(actual_root, str) or not actual_root:
        return False
    return _norm_path(actual_root) == _norm_path(expected_root)


def _detect_project_name(project_dir: str | None) -> str | None:
    if not project_dir or not os.path.isdir(project_dir):
        return None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return os.path.basename(os.path.normpath(proc.stdout.strip()))
    except Exception:  # noqa: BLE001
        pass
    return os.path.basename(os.path.normpath(os.path.abspath(project_dir)))


# ---------------------------------------------------------------------------
# DB 破損検出と復旧（WAL/SHM ハードリンク保持・quarantine-pending）
# ---------------------------------------------------------------------------


def _is_corruption_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.OperationalError):
        return False
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    msg = str(exc).lower()
    return "file is not a database" in msg or "malformed" in msg


def _quarantine_pending_path() -> str:
    return DB_PATH + ".quarantine-pending"


def _sidecar_hold_path(sidecar: str) -> str:
    return sidecar + ".n3mc-hold"


def _copy_file_via_open(src: str, dst: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst))
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".n3mc-hold-")
    try:
        with open(src, "rb") as rf, os.fdopen(fd, "wb") as wf:
            while True:
                buf = rf.read(65536)
                if not buf:
                    break
                wf.write(buf)
        os.replace(tmp, dst)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _hold_sidecars() -> None:
    for suffix in ("-wal", "-shm"):
        sc = DB_PATH + suffix
        hold = _sidecar_hold_path(sc)
        if not os.path.exists(sc) or os.path.exists(hold):
            continue
        try:
            os.link(sc, hold)
        except FileExistsError:
            continue
        except OSError:
            try:
                _copy_file_via_open(sc, hold)
            except OSError:
                pass


def _cleanup_holds() -> None:
    if os.path.exists(_quarantine_pending_path()):
        return
    for suffix in ("-wal", "-shm"):
        hold = _sidecar_hold_path(DB_PATH + suffix)
        if os.path.exists(hold):
            try:
                os.unlink(hold)
            except OSError:
                pass


def _move_sidecars_to_backup(backup_path: str) -> list[tuple[str, str, str]]:
    failures: list[tuple[str, str, str]] = []
    for suffix in ("-wal", "-shm"):
        sc = DB_PATH + suffix
        hold = _sidecar_hold_path(sc)
        dst = backup_path + suffix
        if os.path.exists(sc):
            try:
                os.replace(sc, dst)
                if os.path.exists(hold):
                    try:
                        os.unlink(hold)
                    except OSError:
                        pass
            except OSError as exc:
                failures.append((sc, dst, str(exc)))
        elif os.path.exists(hold) and not os.path.exists(dst):
            try:
                os.replace(hold, dst)
            except OSError as exc:
                failures.append((hold, dst, str(exc)))
    return failures


def _finish_pending_quarantine() -> None:
    pending_path = _quarantine_pending_path()
    if not os.path.exists(pending_path):
        return
    try:
        info = json.loads(pathlib.Path(pending_path).read_text(encoding="utf-8"))
        backup_path = str(info["backup"])
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Invalid quarantine-pending file: {exc}") from exc

    failures = _move_sidecars_to_backup(backup_path)
    if failures:
        desc = "; ".join(f"{s} -> {d} ({e})" for s, d, e in failures)
        _notify(
            "db_quarantine_incomplete",
            f"Could not move WAL/SHM sidecar(s) next to {backup_path}: {desc}",
        )
        raise OSError(f"DB quarantine incomplete: {desc}")

    try:
        os.unlink(pending_path)
    except OSError:
        pass
    _cleanup_holds()
    _clear_notice("db_quarantine_incomplete")
    _emit_db_corrupt_notice(backup_path)


def _emit_db_corrupt_notice(backup_path: str) -> None:
    msg = (
        f"The memory DB failed its integrity check and was set aside as {backup_path}. "
        f"A new empty DB is in use. To recover records: sqlite3 {backup_path} .recover | sqlite3 recovered.db"
    )
    print(f"N3MC WARNING: {msg}", file=sys.stderr)
    _notify("db_corrupt", msg)


def _next_corrupt_backup_path() -> str:
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    base = f"{DB_PATH}.corrupt-{stamp}"
    cand = f"{base}.bak"
    n = 2
    while os.path.exists(cand):
        cand = f"{base}-{n}.bak"
        n += 1
    return cand


def _handle_corrupt_db() -> sqlite3.Connection:
    backup_path = _next_corrupt_backup_path()
    pending_path = _quarantine_pending_path()
    _atomic_write_text(pending_path, json.dumps({"backup": backup_path}) + "\n")
    try:
        if os.path.exists(DB_PATH):
            os.replace(DB_PATH, backup_path)
    except OSError:
        try:
            os.unlink(pending_path)
        except OSError:
            pass
        raise

    failures = _move_sidecars_to_backup(backup_path)
    if failures:
        desc = "; ".join(f"{s} -> {d} ({e})" for s, d, e in failures)
        _notify(
            "db_quarantine_incomplete",
            f"Could not move WAL/SHM sidecar(s) next to {backup_path}: {desc}",
        )
        raise OSError(f"DB quarantine incomplete: {desc}")

    try:
        os.unlink(pending_path)
    except OSError:
        pass
    _cleanup_holds()
    _clear_notice("db_quarantine_incomplete")
    _emit_db_corrupt_notice(backup_path)

    conn = get_connection(DB_PATH)
    init_db(conn)
    return conn


def _connect_checked(pragma: str | None = None) -> sqlite3.Connection:
    """DB を開き、必要なら integrity_check / quick_check と破損復旧を行う."""
    global _QUICK_CHECK_DONE
    _finish_pending_quarantine()
    _hold_sidecars()

    run_pragma = pragma
    if run_pragma == "quick_check" and _QUICK_CHECK_DONE:
        run_pragma = None

    conn: sqlite3.Connection | None = None
    try:
        conn = get_connection(DB_PATH)
        if run_pragma:
            rows = conn.execute(f"PRAGMA {run_pragma};").fetchall()
            ok = len(rows) == 1 and str(rows[0][0]).lower() == "ok"
            if not ok:
                conn.close()
                conn = None
                return _handle_corrupt_db()
            if run_pragma == "quick_check":
                _QUICK_CHECK_DONE = True
        init_db(conn)
        _cleanup_holds()
        return conn
    except Exception as exc:  # noqa: BLE001
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if _is_corruption_error(exc):
            return _handle_corrupt_db()
        raise


# ---------------------------------------------------------------------------
# HTTP 通信（プロキシ不使用・Origin なし）
# ---------------------------------------------------------------------------


def _get(url: str, timeout: float = HEALTH_TIMEOUT) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post(url: str, body: dict[str, Any] | None = None, timeout: float = HTTP_TIMEOUT) -> dict[str, Any]:
    data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _request_shutdown(port: int, root: str) -> bool:
    try:
        res = _post(f"http://127.0.0.1:{port}/shutdown", {"root": root}, timeout=HEALTH_TIMEOUT)
        return isinstance(res, dict) and res.get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# 常駐サーバー管理（ensure_server / _start_server）
# ---------------------------------------------------------------------------


def _health_decision(health: dict[str, Any] | None, expected_version: str | None = None) -> str:
    if health is None or not isinstance(health, dict):
        return "none"
    h_root = health.get("root")
    if not h_root:
        return "legacy"
    if _norm_path(str(h_root)) != _norm_path(HOME_DIR):
        return "foreign"
    ver = expected_version if expected_version is not None else compute_code_version(_LAST_CONFIG_BYTES_FOR_VERSION)
    if health.get("code_version") == ver:
        return "ok"
    return "stale"


def _is_own_server_process(pid: int | None, port: int | None = None) -> tuple[bool, int | None]:
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        return False, pid

    target_pid = pid
    if target_pid is None and port is not None:
        try:
            for c in psutil.net_connections(kind="inet"):
                if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
                    target_pid = c.pid
                    break
        except Exception:  # noqa: BLE001
            return False, None
    if target_pid is None:
        return False, None

    try:
        proc = psutil.Process(target_pid)
        cmdline = " ".join(proc.cmdline())
        if "n3memorycore_free_antigravity.n3memory" not in cmdline or "--run-server" not in cmdline:
            return False, target_pid
        env = proc.environ()
        proc_home = env.get("N3MC_FREE_ANTIGRAVITY_HOME")
        resolved = (
            os.path.abspath(os.path.expanduser(proc_home))
            if proc_home
            else os.path.abspath(os.path.join(os.path.expanduser("~"), ".n3mc-free-antigravity"))
        )
        return _norm_path(resolved) == _norm_path(HOME_DIR), target_pid
    except Exception:  # noqa: BLE001
        return False, target_pid


def _remove_pid_if_matches(pid: int | None) -> None:
    if pid is None or not os.path.exists(PID_FILE):
        return
    try:
        content = pathlib.Path(PID_FILE).read_text(encoding="utf-8").strip()
        if content == str(pid):
            os.unlink(PID_FILE)
    except OSError:
        pass


def _wait_port_free(port: int, max_wait: float = 15.0) -> bool:
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        try:
            _get(f"http://127.0.0.1:{port}/health", timeout=1.0)
        except Exception:  # noqa: BLE001
            return True
        time.sleep(0.3)
    return False


def _stop_stale_server(port: int, health: dict[str, Any] | None) -> bool:
    pid = health.get("pid") if isinstance(health, dict) else None
    if _request_shutdown(port, HOME_DIR):
        if _wait_port_free(port, 15.0):
            _remove_pid_if_matches(pid)
            return True

    # すでに別プロセスが止めたか再確認
    try:
        _get(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT)
    except Exception:  # noqa: BLE001
        _remove_pid_if_matches(pid)
        return True

    # v1.3.x 等のレガシーサーバーのみ psutil で検証後に終了
    if isinstance(health, dict) and not health.get("root"):
        is_own, verified_pid = _is_own_server_process(pid, port=port)
        if is_own and verified_pid is not None:
            try:
                import psutil  # type: ignore[import-not-found]

                p = psutil.Process(verified_pid)
                p.terminate()
                try:
                    p.wait(timeout=5)
                except psutil.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
                _remove_pid_if_matches(verified_pid)
                return True
            except Exception:  # noqa: BLE001
                return False
    return False


def _server_cwd() -> str:
    """常駐サーバーの作業フォルダを返す（チェックアウト直実行時以外は HOME_DIR）."""
    try:
        cwd = _norm_path(os.getcwd())
        pkg_parent = _norm_path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if cwd == pkg_parent:
            return os.path.abspath(os.getcwd())
    except Exception:  # noqa: BLE001
        pass
    os.makedirs(HOME_DIR, exist_ok=True)
    return os.path.abspath(HOME_DIR)


def _check_server_moved_port(pid: int, current_port: int) -> bool:
    """PID プロセスが別ポートで待ち受けていれば /shutdown で停止する."""
    try:
        import psutil  # type: ignore[import-not-found]

        proc = psutil.Process(pid)
        conns = proc.net_connections(kind="inet")
    except Exception:  # noqa: BLE001
        return False

    stopped_any = False
    for c in conns:
        if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port != current_port:
            other_port = int(c.laddr.port)
            try:
                h = _get(f"http://127.0.0.1:{other_port}/health", timeout=HEALTH_TIMEOUT)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(h, dict) and isinstance(h.get("root"), str) and _norm_path(h["root"]) == _norm_path(HOME_DIR):
                _request_shutdown(other_port, HOME_DIR)
                _wait_port_free(other_port, 15.0)
                _remove_pid_if_matches(pid)
                stopped_any = True
    return stopped_any


def _wait_for_starting(port: int, expected_version: str) -> bool:
    global _FOREIGN_SERVER_ROOT
    deadline = time.monotonic() + SERVER_WAIT_SECONDS
    for _ in range(120):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            h = _get(f"http://127.0.0.1:{port}/health", timeout=min(HEALTH_TIMEOUT, remaining))
            dec = _health_decision(h, expected_version)
            if dec in ("ok", "stale"):
                _clear_notice("stale_server")
                _clear_notice("port_conflict")
                _clear_notice("server_start_failed")
                if os.path.exists(SERVER_START_FAILED):
                    try:
                        os.unlink(SERVER_START_FAILED)
                    except OSError:
                        pass
                return True
            if dec in ("foreign", "legacy"):
                _FOREIGN_SERVER_ROOT = (
                    str(h.get("root")) if isinstance(h, dict) and h.get("root")
                    else "(unknown: the server did not report its folder)"
                )
                _emit_port_conflict_notice(port, _FOREIGN_SERVER_ROOT)
                return False
        except Exception:  # noqa: BLE001
            pass
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    return False


def _emit_port_conflict_notice(port: int, root: str) -> None:
    _notify(
        "port_conflict",
        f"Port {port} is used by the N3MC server of another folder ({root}). "
        f"Memories of this folder ({HOME_DIR}) are saved directly and not searched until the port is free. "
        "Give each N3MC folder its own server_port in its config.json.",
    )


def _start_server(port: int, expected_version: str) -> bool:
    global _FOREIGN_SERVER_ROOT
    os.makedirs(MEMORY_DIR, exist_ok=True)

    # 失敗クールダウン（5分以内は起動しない）
    if os.path.exists(SERVER_START_FAILED):
        try:
            age = time.time() - os.path.getmtime(SERVER_START_FAILED)
            if age < SERVER_START_COOLDOWN_SECONDS:
                return False
        except OSError:
            pass

    # PID ファイルを排他作成で予約
    try:
        with open(PID_FILE, "x", encoding="utf-8"):
            pass
    except OSError:
        return _handle_existing_pid_file(port, expected_version)

    # server.log が 1MB 超なら切り詰め
    if os.path.exists(SERVER_LOG):
        try:
            if os.path.getsize(SERVER_LOG) > 1024 * 1024:
                with open(SERVER_LOG, "wb"):
                    pass
        except OSError:
            pass

    env = dict(os.environ)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = os.path.abspath(HOME_DIR)
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True

    log_fh = None
    try:
        log_fh = open(SERVER_LOG, "ab")
        proc = subprocess.Popen(
            [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--run-server"],
            stderr=log_fh,
            stdout=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            cwd=_server_cwd(),
            env=env,
            **kwargs,
        )
    except Exception as exc:  # noqa: BLE001
        if log_fh is not None:
            log_fh.close()
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        print(f"N3MC: failed to spawn memory server: {exc}", file=sys.stderr)
        return False
    finally:
        if log_fh is not None:
            log_fh.close()

    try:
        with open(PID_FILE, "w", encoding="utf-8") as f:
            f.write(str(proc.pid))
    except OSError:
        pass

    deadline = time.monotonic() + SERVER_WAIT_SECONDS
    for _ in range(120):
        rc = proc.poll()
        if rc is not None:
            _notify(
                "server_start_failed",
                f"The N3MC memory server could not start (exit code {rc}). See {SERVER_LOG} for the reason.",
            )
            try:
                _atomic_write_text(SERVER_START_FAILED, str(time.time()))
            except OSError:
                pass
            _remove_pid_if_matches(proc.pid)
            return False

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            h = _get(f"http://127.0.0.1:{port}/health", timeout=min(HEALTH_TIMEOUT, remaining))
            dec = _health_decision(h, expected_version)
            if dec in ("ok", "stale"):
                _clear_notice("stale_server")
                _clear_notice("port_conflict")
                _clear_notice("server_start_failed")
                if os.path.exists(SERVER_START_FAILED):
                    try:
                        os.unlink(SERVER_START_FAILED)
                    except OSError:
                        pass
                return True
            if dec in ("foreign", "legacy"):
                _FOREIGN_SERVER_ROOT = (
                    str(h.get("root")) if isinstance(h, dict) and h.get("root")
                    else "(unknown: the server did not report its folder)"
                )
                _emit_port_conflict_notice(port, _FOREIGN_SERVER_ROOT)
                return False
        except Exception:  # noqa: BLE001
            pass

        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)

    return False


def _handle_existing_pid_file(port: int, expected_version: str) -> bool:
    try:
        raw = pathlib.Path(PID_FILE).read_text(encoding="utf-8").strip()
        mtime = os.path.getmtime(PID_FILE)
    except OSError:
        return False

    if not raw or not raw.isdigit():
        if (time.time() - mtime) < SERVER_WAIT_SECONDS:
            return _wait_for_starting(port, expected_version)
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        return _start_server(port, expected_version)

    pid = int(raw)
    try:
        import psutil  # type: ignore[import-not-found]
        _ = psutil
    except ImportError:
        if (time.time() - mtime) < SERVER_WAIT_SECONDS:
            return _wait_for_starting(port, expected_version)
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        return _start_server(port, expected_version)

    is_own, _ = _is_own_server_process(pid)
    if is_own:
        if _check_server_moved_port(pid, port):
            return _start_server(port, expected_version)
        return _wait_for_starting(port, expected_version)

    # 死んだ PID または別プロセス
    try:
        os.unlink(PID_FILE)
    except OSError:
        pass
    return _start_server(port, expected_version)


def ensure_server(cfg: dict[str, Any]) -> bool:
    """常駐サーバーの稼働とバージョンを確認し、必要なら入れ替え・起動を行う."""
    global _FOREIGN_SERVER_ROOT
    _FOREIGN_SERVER_ROOT = None
    port = int(cfg.get("server_port", 18527))
    expected_version = compute_code_version(_LAST_CONFIG_BYTES_FOR_VERSION)

    try:
        health = _get(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT)
    except Exception:  # noqa: BLE001
        health = None

    dec = _health_decision(health, expected_version)
    if dec == "ok":
        _clear_notice("stale_server")
        _clear_notice("port_conflict")
        _clear_notice("server_start_failed")
        return True

    if dec == "foreign":
        _FOREIGN_SERVER_ROOT = str(health.get("root")) if isinstance(health, dict) else "(unknown)"
        _emit_port_conflict_notice(port, _FOREIGN_SERVER_ROOT)
        return False

    if dec == "legacy":
        if _stop_stale_server(port, health):
            return _start_server(port, expected_version)
        _FOREIGN_SERVER_ROOT = "(unknown: the server did not report its folder)"
        _emit_port_conflict_notice(port, _FOREIGN_SERVER_ROOT)
        return False

    if dec == "stale":
        if _stop_stale_server(port, health):
            return _start_server(port, expected_version)
        # 止められなかったと決める前にもう一度 /health を確認
        try:
            h2 = _get(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT)
        except Exception:  # noqa: BLE001
            h2 = None
        dec2 = _health_decision(h2, expected_version)
        if dec2 == "none":
            return _start_server(port, expected_version)
        if dec2 == "ok":
            return True
        _notify(
            "stale_server",
            "Cannot stop the old server. Another N3MC folder may be using the same `server_port`. "
            "Check `server_port` in each folder's `config.json` and restart manually.",
        )
        return True

    # dec == "none"
    if os.path.exists(PID_FILE):
        return _handle_existing_pid_file(port, expected_version)
    return _start_server(port, expected_version)


# ---------------------------------------------------------------------------
# 時間範囲パース（§3.6 --since / --until）
# ---------------------------------------------------------------------------


def _parse_time_bound(val: str, *, is_until: bool = False, flag_name: str = "--since") -> str:
    raw = (val or "").strip()
    date_only = bool(re.match(r"^\d{4}-\d{2}-\d{2}$", raw))
    try:
        s = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.datetime.fromisoformat(s)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"{flag_name}: cannot read {val!r} (use 2026-11-13 or 2026-11-13T09:00)"
        ) from exc

    if date_only:
        if is_until:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        else:
            dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)

    if dt.tzinfo is None:
        try:
            dt = dt.astimezone()
        except (OSError, OverflowError, ValueError):
            dt = dt.replace(tzinfo=datetime.timezone.utc)

    try:
        utc_dt = dt.astimezone(datetime.timezone.utc)
        return utc_dt.isoformat()
    except (OSError, OverflowError, ValueError):
        if is_until:
            return "9999-12-31T23:59:59.999999+00:00"
        return "0001-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# FastAPI アプリケーション
# ---------------------------------------------------------------------------


class BufferRequest(BaseModel):
    content: str
    agent_name: str | None = None
    local_id: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    project: str | None = None


class SearchRequest(BaseModel):
    query: str
    session_id: str | None = None
    since: str | None = None
    until: str | None = None


class RepairRequest(BaseModel):
    max_records: int | None = None


class ShutdownRequest(BaseModel):
    root: str


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    global _SERVER_CONFIG, _SERVER_CODE_VERSION, _SERVER_LISTEN_PORT
    cfg = _load_config()
    _SERVER_CONFIG = cfg
    _SERVER_CODE_VERSION = compute_code_version(_LAST_CONFIG_BYTES_FOR_VERSION)
    if _SERVER_LISTEN_PORT is None:
        _SERVER_LISTEN_PORT = int(cfg.get("server_port", 18527))
    set_embed_model(str(cfg.get("embed_model", processor.DEFAULT_EMBED_MODEL)))
    conn = _connect_checked("integrity_check")
    conn.close()
    try:
        processor.get_model()
    except Exception:  # noqa: BLE001
        pass
    yield


app = FastAPI(title="N3MemoryCore Free for Antigravity", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def _security_middleware(request: Request, call_next):
    # Origin ヘッダーは値にかかわらず 403
    if "origin" in request.headers:
        return JSONResponse(status_code=403, content={"detail": "Origin header not allowed"})

    host = (request.headers.get("host") or "").strip().lower()
    listen_port = _SERVER_LISTEN_PORT
    if listen_port is None:
        listen_port = int(_SERVER_CONFIG.get("server_port", 18527))
    allowed = {
        f"127.0.0.1:{listen_port}",
        f"localhost:{listen_port}",
    }
    if host not in allowed:
        return JSONResponse(status_code=403, content={"detail": f"Host not allowed: {host}"})

    return await call_next(request)


@app.get("/health")
def api_health() -> dict[str, Any]:
    ver = _SERVER_CODE_VERSION or compute_code_version(_LAST_CONFIG_BYTES_FOR_VERSION)
    return {
        "status": "ok",
        "root": os.path.abspath(HOME_DIR),
        "code_version": ver,
        "pid": os.getpid(),
    }


@app.post("/buffer")
def api_buffer(req: BufferRequest) -> dict[str, Any]:
    cfg = _SERVER_CONFIG or _load_config()
    text = purify_text(req.content)
    if not text.strip():
        return {"status": "skipped", "count": 0, "reason": "empty"}

    conn = _connect_checked(None)
    try:
        if check_exact_duplicate(conn, text, turn_id=req.turn_id):
            _clear_notice("save_failed")
            return {"status": "skipped", "count": 0, "reason": "exact_duplicate"}

        embedding: list[float] | None = None
        try:
            embedding = embed_passage(text)
        except Exception:  # noqa: BLE001
            embedding = None

        before = count_memories(conn)
        rec_id = str(uuid7())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rowid = insert_memory_once(
            conn,
            rec_id,
            text,
            ts,
            str(cfg["owner_id"]),
            embedding=embedding,
            local_id=req.local_id or cfg.get("local_id"),
            agent_name=req.agent_name,
            session_id=req.session_id or _PROCESS_SESSION_ID,
            turn_id=req.turn_id,
        )
        if rowid is None:
            _clear_notice("save_failed")
            return {"status": "skipped", "count": 0, "reason": "exact_duplicate"}
        after = count_memories(conn)
        if after <= before:
            return {"status": "error", "message": "record count did not change after INSERT"}
        _clear_notice("save_failed")
        return {"status": "ok", "count": 1}
    finally:
        conn.close()


@app.post("/search")
def api_search(req: SearchRequest) -> dict[str, Any]:
    cfg = _SERVER_CONFIG or _load_config()
    since_iso: str | None = None
    until_iso: str | None = None
    try:
        if req.since:
            since_iso = _parse_time_bound(req.since, is_until=False, flag_name="--since")
        if req.until:
            until_iso = _parse_time_bound(req.until, is_until=True, flag_name="--until")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if since_iso and until_iso and since_iso > until_iso:
        raise HTTPException(status_code=400, detail="--since is later than --until")

    conn = _connect_checked(None)
    try:
        return hybrid_search(
            conn,
            sanitize_surrogates(req.query),
            cfg,
            session_id=req.session_id or _PROCESS_SESSION_ID,
            since=since_iso,
            until=until_iso,
        )
    finally:
        conn.close()


def _check_and_init_embed_meta(conn: sqlite3.Connection, cfg: dict[str, Any]) -> None:
    configured = str(cfg.get("embed_model", processor.DEFAULT_EMBED_MODEL))
    recorded = get_meta(conn, "embed_model")
    if not recorded:
        vec_count_row = conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()
        vec_count = int(vec_count_row[0]) if vec_count_row else 0
        chosen = configured
        if vec_count > 0:
            legacy_marker = os.path.join(MEMORY_DIR, "vec_model.txt")
            if os.path.isfile(legacy_marker):
                try:
                    txt = pathlib.Path(legacy_marker).read_text(encoding="utf-8").strip()
                    if txt:
                        chosen = txt
                except OSError:
                    pass
        dim = vec_table_dim(conn) or 768
        set_meta(conn, "embed_model", chosen, commit=False)
        set_meta(conn, "embed_dim", str(dim), commit=False)
        set_meta(conn, "embed_model_at", datetime.datetime.now(datetime.timezone.utc).isoformat(), commit=True)
        recorded = chosen

    if recorded != configured:
        total = count_memories(conn)
        _notify(
            "embed_model_mismatch",
            f"The stored vectors were made with {recorded}, but config.json sets embed_model to {configured}. "
            f"Search quality is degraded until they are re-made: run n3mc-free-antigravity --reembed "
            f"(it re-embeds all {total} records with {configured}), or set embed_model back to {recorded}.",
        )
    else:
        _clear_notice("embed_model_mismatch")


def _run_repair(conn: sqlite3.Connection, cfg: dict[str, Any], max_records: int | None = None) -> int:
    """FTS 句読点掃除・FTS テキスト再構築・バイグラム補完・未インデックス修復を実行する."""
    _check_and_init_embed_meta(conn, cfg)
    budget = max_records if (max_records is not None and max_records > 0) else None
    repaired_total = 0

    def remaining_budget(default_batch: int = 200) -> int:
        if budget is None:
            return default_batch
        return min(default_batch, budget)

    def consume(n: int) -> None:
        nonlocal budget
        if budget is not None:
            budget = max(0, budget - n)

    # 1. FTS 句読点掃除（1 回限りのマイグレーション、カーソル付き）
    if get_meta(conn, "fts_punct_cleaned") != "1":
        cursor_str = get_meta(conn, "fts_punct_cursor")
        last_rowid = int(cursor_str) if (cursor_str and cursor_str.isdigit()) else 0
        while budget is None or budget > 0:
            lim = remaining_budget(200)
            if lim <= 0:
                break
            rows = conn.execute(
                "SELECT m.rowid, m.content, mf.content FROM memories m "
                "LEFT JOIN memories_fts mf ON mf.rowid = m.rowid "
                "WHERE m.rowid > ? ORDER BY m.rowid ASC LIMIT ?",
                (last_rowid, lim),
            ).fetchall()
            if not rows:
                set_meta(conn, "fts_punct_cleaned", "1", commit=False)
                delete_meta(conn, "fts_punct_cursor", commit=True)
                break
            consume(len(rows))
            try:
                for r in rows:
                    rid, orig, fts_val = int(r[0]), str(r[1]), r[2]
                    last_rowid = rid
                    if fts_val is not None and _FTS_PUNCT_RE.search(str(fts_val)):
                        conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (rid,))
                        conn.execute(
                            "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                            (rid, strip_fts_punctuation(fts_index_text(orig))),
                        )
                        repaired_total += 1
                set_meta(conn, "fts_punct_cursor", str(last_rowid), commit=True)
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                raise RuntimeError(f"repair stopped after {repaired_total} record(s): {exc}") from exc
            if len(rows) < lim:
                set_meta(conn, "fts_punct_cleaned", "1", commit=False)
                delete_meta(conn, "fts_punct_cursor", commit=True)
                break

    # 2. FTS テキスト規則再構築（FTS_TEXT_RULES）
    if get_meta(conn, "fts_text_rules") != FTS_TEXT_RULES:
        cursor_str = get_meta(conn, "fts_text_cursor")
        last_rowid = int(cursor_str) if (cursor_str and cursor_str.isdigit()) else 0
        while budget is None or budget > 0:
            lim = remaining_budget(200)
            if lim <= 0:
                break
            rows = conn.execute(
                "SELECT rowid, content FROM memories WHERE rowid > ? ORDER BY rowid ASC LIMIT ?",
                (last_rowid, lim),
            ).fetchall()
            if not rows:
                set_meta(conn, "fts_text_rules", FTS_TEXT_RULES, commit=False)
                delete_meta(conn, "fts_text_cursor", commit=True)
                break
            consume(len(rows))
            try:
                for r in rows:
                    rid, orig = int(r[0]), str(r[1])
                    last_rowid = rid
                    idx_txt = fts_index_text(orig)
                    conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (rid,))
                    conn.execute(
                        "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                        (rid, strip_fts_punctuation(idx_txt)),
                    )
                    conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rid,))
                    conn.execute(
                        "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
                        (rid, bigram_text(idx_txt)),
                    )
                    repaired_total += 1
                set_meta(conn, "fts_text_cursor", str(last_rowid), commit=True)
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                raise RuntimeError(f"repair stopped after {repaired_total} record(s): {exc}") from exc
            if len(rows) < lim:
                set_meta(conn, "fts_text_rules", FTS_TEXT_RULES, commit=False)
                delete_meta(conn, "fts_text_cursor", commit=True)
                break

    # 3. 未インデックス（memories_vec / memories_fts / memories_fts_bi）のバッチ修復
    while budget is None or budget > 0:
        lim = remaining_budget(200)
        if lim <= 0:
            break
        unindexed = find_unindexed_memories(conn, limit=lim)
        if not unindexed:
            if get_meta(conn, "fts_bigram") != "1":
                set_meta(conn, "fts_bigram", "1", commit=True)
            break
        consume(len(unindexed))

        # 書き込みロック外で埋め込みを一括計算
        if conn.in_transaction:
            conn.commit()
        vec_missing_ids = {
            int(r[0])
            for r in conn.execute(
                f"SELECT rowid FROM memories WHERE rowid IN ({','.join('?' for _ in unindexed)}) "
                "AND rowid NOT IN (SELECT rowid FROM memories_vec)",
                [u["rowid"] for u in unindexed],
            ).fetchall()
        }
        computed_vecs: dict[int, bytes] = {}
        for u in unindexed:
            if u["rowid"] in vec_missing_ids:
                try:
                    computed_vecs[u["rowid"]] = serialize_vector(embed_passage(u["content"]))
                except Exception:  # noqa: BLE001
                    pass

        batch_changed = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for u in unindexed:
                rid = u["rowid"]
                row_check = conn.execute(
                    "SELECT id, content FROM memories WHERE rowid = ?", (rid,)
                ).fetchone()
                if row_check is None or row_check[0] != u["id"]:
                    continue
                idx_txt = fts_index_text(str(row_check[1]))
                row_changed = False
                if conn.execute("SELECT 1 FROM memories_fts WHERE rowid = ?", (rid,)).fetchone() is None:
                    conn.execute(
                        "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                        (rid, strip_fts_punctuation(idx_txt)),
                    )
                    row_changed = True
                if conn.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rid,)).fetchone() is None:
                    conn.execute(
                        "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
                        (rid, bigram_text(idx_txt)),
                    )
                    row_changed = True
                if rid in computed_vecs and conn.execute("SELECT 1 FROM memories_vec WHERE rowid = ?", (rid,)).fetchone() is None:
                    conn.execute(
                        "INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                        (rid, computed_vecs[rid]),
                    )
                    row_changed = True
                if row_changed:
                    batch_changed += 1
                    repaired_total += 1
            conn.commit()
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            raise RuntimeError(f"repair stopped after {repaired_total} record(s): {exc}") from exc

        if batch_changed == 0:
            break

    # バイグラム欠損がすべて埋まったら fts_bigram=1 を記録
    if get_meta(conn, "fts_bigram") != "1":
        rem = conn.execute(
            "SELECT 1 FROM memories m WHERE m.rowid NOT IN (SELECT rowid FROM memories_fts_bi) LIMIT 1"
        ).fetchone()
        if rem is None:
            set_meta(conn, "fts_bigram", "1", commit=True)

    return repaired_total


@app.post("/repair")
def api_repair(req: RepairRequest | None = None) -> dict[str, Any]:
    cfg = _SERVER_CONFIG or _load_config()
    max_rec = req.max_records if req is not None else None
    conn = _connect_checked(None)
    try:
        try:
            count = _run_repair(conn, cfg, max_records=max_rec)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"status": "ok", "count": count}
    finally:
        conn.close()


@app.get("/list")
def api_list() -> dict[str, Any]:
    conn = _connect_checked(None)
    try:
        rows = get_all_memories(conn)
        records = [
            {
                "id": r["id"],
                "content": r["content"],
                "timestamp": r["timestamp"],
                "agent_name": r.get("agent_name"),
            }
            for r in rows
        ]
        return {"records": records, "total": len(records)}
    finally:
        conn.close()


@app.post("/shutdown")
def api_shutdown(req: ShutdownRequest) -> dict[str, Any]:
    if _norm_path(req.root) != _norm_path(HOME_DIR):
        raise HTTPException(status_code=403, detail="root mismatch")

    def _delayed_exit():
        time.sleep(0.3)
        _remove_pid_if_matches(os.getpid())
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"status": "ok"}


@app.delete("/delete/{record_id}")
def api_delete(record_id: str):
    raise HTTPException(status_code=403, detail="Pro feature")


@app.post("/gc")
def api_gc():
    raise HTTPException(status_code=403, detail="Pro feature")


@app.post("/import")
def api_import():
    raise HTTPException(status_code=403, detail="Pro feature")


# ---------------------------------------------------------------------------
# 直接保存フォールバック・保存共通ヘルパー
# ---------------------------------------------------------------------------


def _buffer_direct(
    content: str,
    cfg: dict[str, Any],
    *,
    agent_name: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> tuple[bool, bool]:
    """サーバー不在時の直接 SQLite 保存. (succeeded, skipped) を返す."""
    text = purify_text(content)
    if not text.strip():
        return True, True
    try:
        conn = _connect_checked("quick_check")
        try:
            before = count_memories(conn)
            rowid = insert_memory_once(
                conn,
                str(uuid7()),
                text,
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
                str(cfg["owner_id"]),
                embedding=None,
                local_id=cfg.get("local_id"),
                agent_name=agent_name,
                session_id=session_id or _PROCESS_SESSION_ID,
                turn_id=turn_id,
            )
            if rowid is None:
                _clear_notice("save_failed")
                return True, True
            if count_memories(conn) <= before:
                raise RuntimeError("record count did not change after INSERT")
            _clear_notice("save_failed")
            return True, False
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        print("> ⚠️ Physical save failed. Current memories may be lost.", file=sys.stderr)
        _notify(
            "save_failed",
            f"A record could not be saved ({type(exc).__name__}: {exc}). "
            "Current memories may be lost; if it happens again, check that no other program holds the memory database.",
        )
        return False, False


def _save_record(
    content: str,
    cfg: dict[str, Any],
    *,
    agent_name: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
    project: str | None = None,
    server_ok: bool | None = None,
    connected_port: int | None = None,
) -> bool:
    """レコードをサーバーまたは接続先へ保存し、単独モード失敗時は _buffer_direct へフォールバック."""
    if connected_port is not None:
        body: dict[str, Any] = {
            "content": content,
            "agent_name": agent_name,
            "local_id": cfg.get("local_id"),
            "session_id": session_id or os.environ.get("N3MC_SESSION_ID") or _PROCESS_SESSION_ID,
            "turn_id": turn_id,
        }
        if project:
            body["project"] = project
        try:
            res = _post(f"http://127.0.0.1:{connected_port}/buffer", body, timeout=HTTP_TIMEOUT)
            return isinstance(res, dict) and res.get("status") in ("ok", "skipped")
        except Exception as exc:  # noqa: BLE001
            print(f"N3MC: connected server /buffer failed: {exc}", file=sys.stderr)
            return False

    port = int(cfg.get("server_port", 18527))
    use_server = ensure_server(cfg) if server_ok is None else server_ok
    if use_server:
        body = {
            "content": content,
            "agent_name": agent_name,
            "local_id": cfg.get("local_id"),
            "session_id": session_id or os.environ.get("N3MC_SESSION_ID") or _PROCESS_SESSION_ID,
            "turn_id": turn_id,
        }
        try:
            res = _post(f"http://127.0.0.1:{port}/buffer", body, timeout=HTTP_TIMEOUT)
            if isinstance(res, dict) and res.get("status") in ("ok", "skipped"):
                _clear_notice("save_failed")
                return True
        except Exception:  # noqa: BLE001
            pass

    ok, _ = _buffer_direct(
        content, cfg, agent_name=agent_name, session_id=session_id, turn_id=turn_id
    )
    return ok


# ---------------------------------------------------------------------------
# フック入出力・トランスクリプト・ターン管理（§4 ②・§4.5）
# ---------------------------------------------------------------------------


def _is_antigravity_payload(payload: dict[str, Any]) -> bool:
    if "conversationId" in payload or "lastUserInput" in payload:
        return True
    ev = payload.get("hookEventName")
    return ev in {"PreInvocation", "Stop", "SessionStart", "PostInvocation"}


def _session_suffix(session_id: str) -> str:
    cleaned = _SESSION_SAFE_RE.sub("_", session_id)[:64]
    if cleaned != session_id:
        h = hashlib.sha256(session_id.encode("utf-8", errors="replace")).hexdigest()[:16]
        return f"{cleaned}-{h}"
    return cleaned


def _turn_id_path(session_id: str | None) -> str:
    if session_id:
        return os.path.join(MEMORY_DIR, f"turn_id_{_session_suffix(session_id)}.txt")
    return TURN_ID_FILE


def _turn_key_path(session_id: str | None) -> str:
    suffix = _session_suffix(session_id) if session_id else "default"
    return os.path.join(MEMORY_DIR, f"turn_key_{suffix}.txt")


def _turn_pending_path(session_id: str | None) -> str:
    suffix = _session_suffix(session_id) if session_id else "default"
    return os.path.join(MEMORY_DIR, f"turn_pending_{suffix}.txt")


def _read_turn_id(session_id: str | None) -> str | None:
    p = _turn_id_path(session_id)
    try:
        if os.path.isfile(p):
            val = pathlib.Path(p).read_text(encoding="utf-8", errors="replace").strip()
            return val or None
    except OSError:
        pass
    return None


def _write_turn_id(session_id: str | None, turn_id: str) -> bool:
    p = _turn_id_path(session_id)
    try:
        _atomic_write_text(p, turn_id)
        return True
    except OSError:
        return False


def _read_turn_key(session_id: str | None) -> str | None:
    p = _turn_key_path(session_id)
    try:
        if os.path.isfile(p):
            val = pathlib.Path(p).read_text(encoding="utf-8", errors="replace").strip()
            return val or None
    except OSError:
        pass
    return None


def _write_turn_key(session_id: str | None, key: str) -> bool:
    try:
        _atomic_write_text(_turn_key_path(session_id), key)
        return True
    except OSError:
        return False


def _read_turn_pending(session_id: str | None) -> dict[str, Any] | None:
    p = _turn_pending_path(session_id)
    try:
        if not os.path.isfile(p):
            return None
        raw = pathlib.Path(p).read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return None
        if raw.startswith("{"):
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        # 旧形式（生の UUID 文字列のみ）
        return {"turn_id": raw, "turn_key": None, "prev_turn_id": None, "turn_id_written": False}
    except Exception:  # noqa: BLE001
        return None


def _write_turn_pending(session_id: str | None, data: dict[str, Any]) -> bool:
    try:
        _atomic_write_text(_turn_pending_path(session_id), json.dumps(data, ensure_ascii=True))
        return True
    except OSError:
        return False


def _delete_turn_pending(session_id: str | None) -> None:
    p = _turn_pending_path(session_id)
    try:
        if os.path.exists(p):
            os.unlink(p)
    except OSError:
        pass


def _record_turn_exclusion(session_id: str | None, prev_turn_id: str | None) -> tuple[bool, bool, bool]:
    """除外ターンを skip-<UUID4> + skip_ マーカー（＋補助マーカー・旧 ID 除去）で記録する."""
    skip_tid = f"skip-{uuid.uuid4()}"
    tid_written = _write_turn_id(session_id, skip_tid)
    marker_written = exclusion.write_skip_marker(session_id, skip_tid, memory_dir=MEMORY_DIR)
    exclusion.write_compact_skip_marker(session_id, skip_tid, memory_dir=MEMORY_DIR)
    prev_marked = False
    if tid_written:
        _delete_turn_pending(session_id)
    else:
        # 古い有効 turn_id への誤帰属を防ぐため、可能なら旧 turn_id ファイルを除去する
        try:
            old_p = _turn_id_path(session_id)
            if os.path.exists(old_p):
                os.unlink(old_p)
        except OSError:
            pass
        prev_marked = exclusion.write_skip_marker(session_id, prev_turn_id or "", memory_dir=MEMORY_DIR)
        exclusion.write_compact_skip_marker(session_id, prev_turn_id or "", memory_dir=MEMORY_DIR)
        exclusion.write_session_exclusion_flag(session_id, memory_dir=MEMORY_DIR)
    if not tid_written or not marker_written:
        _append_audit_stage(
            {
                "stage": "exclusion_write_failed",
                "turn_id_written": tid_written,
                "marker_written": marker_written,
                "previous_turn_marked": prev_marked,
            }
        )
        if not tid_written and not prev_marked:
            _notify("exclusion_write_failed", exclusion.EXCLUSION_WRITE_FAILED_NOTICE)
    return tid_written, marker_written, prev_marked


def _record_turn_disconnected(session_id: str | None, prev_turn_id: str | None) -> None:
    """接続先サーバー不通のターンを disconnected-<UUID4> として隔離し、旧 turn_id への誤紐付けを防ぐ."""
    disc_tid = f"disconnected-{uuid.uuid4()}"
    tid_written = _write_turn_id(session_id, disc_tid)
    exclusion.write_disconnected_marker(session_id, disc_tid, memory_dir=MEMORY_DIR)
    _delete_turn_pending(session_id)
    if not tid_written:
        try:
            old_p = _turn_id_path(session_id)
            if os.path.exists(old_p):
                os.unlink(old_p)
        except OSError:
            pass
        exclusion.write_disconnected_marker(session_id, prev_turn_id or "", memory_dir=MEMORY_DIR)
        exclusion.write_disconnected_marker(session_id, "", memory_dir=MEMORY_DIR)


def _read_tail_lines_lf(path: str) -> list[str]:
    """ファイルの末尾最大 5MB を読み込み、LF のみで分割する（U+2028/U+2029/U+0085 では分割しない）."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size > TRANSCRIPT_MAX_READ_BYTES:
            f.seek(size - TRANSCRIPT_MAX_READ_BYTES)
            data = f.read()
            nl = data.find(b"\n")
            if nl != -1:
                data = data[nl + 1 :]
        else:
            data = f.read()
    text = data.decode("utf-8", errors="replace")
    lines = text.split("\n")
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines if ln.strip()]


def _load_full_step_content(transcript_path: str, step_index: Any) -> str | None:
    full_path = os.path.join(os.path.dirname(os.path.abspath(transcript_path)), "transcript_full.jsonl")
    if not os.path.isfile(full_path):
        return None
    try:
        for ln in _read_tail_lines_lf(full_path):
            try:
                obj = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(obj, dict) and obj.get("step_index") == step_index:
                c = obj.get("content")
                if isinstance(c, str):
                    return c
    except OSError:
        return None
    return None


def _parse_antigravity_transcript_checked(
    transcript_path: str,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """(rows, had_nonempty_lines, had_parse_error) を返す."""
    raw_lines = _read_tail_lines_lf(transcript_path)
    rows: list[dict[str, Any]] = []
    had_error = False
    for ln in raw_lines:
        try:
            obj = json.loads(ln)
        except Exception:  # noqa: BLE001
            had_error = True
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            had_error = True
    return rows, bool(raw_lines), had_error


def _parse_antigravity_transcript(transcript_path: str) -> list[dict[str, Any]]:
    rows, _, _ = _parse_antigravity_transcript_checked(transcript_path)
    return rows


def _resolve_planner_content(transcript_path: str, row: dict[str, Any]) -> str:
    content = row.get("content")
    trunc = row.get("truncated_fields")
    if isinstance(trunc, list) and "content" in trunc:
        full = _load_full_step_content(transcript_path, row.get("step_index"))
        if full is not None:
            content = full
    return content if isinstance(content, str) else ""


def _extract_last_user_step_index(transcript_path: str | None) -> int | None:
    if not transcript_path or not os.path.isfile(transcript_path):
        return None
    try:
        rows = _parse_antigravity_transcript(transcript_path)
    except OSError:
        return None
    for row in reversed(rows):
        if row.get("type") == "USER_INPUT" and isinstance(row.get("step_index"), int):
            return int(row["step_index"])
    return None


def _extract_assistant_for_stop(transcript_path: str | None) -> str | None:
    """Stop フック用: 最後の USER_INPUT より後の最後の非空 PLANNER_RESPONSE を返す."""
    if not transcript_path or not os.path.isfile(transcript_path):
        return None
    try:
        rows = _parse_antigravity_transcript(transcript_path)
    except OSError:
        return None
    last_user_idx = -1
    for i, r in enumerate(rows):
        if r.get("type") == "USER_INPUT":
            last_user_idx = i
    target_rows = rows[last_user_idx + 1 :] if last_user_idx >= 0 else rows
    for r in reversed(target_rows):
        if r.get("type") == "PLANNER_RESPONSE":
            txt = _resolve_planner_content(transcript_path, r)
            if txt.strip():
                return sanitize_surrogates(txt)
    return None


def _extract_assistant_for_preinvocation_checked(
    transcript_path: str | None,
) -> tuple[str | None, str | None]:
    """(reply, unreadable_reason) を返す."""
    if not transcript_path or not os.path.isfile(transcript_path):
        return None, "file not found"
    try:
        rows, had_lines, had_err = _parse_antigravity_transcript_checked(transcript_path)
    except OSError:
        return None, "read error"
    if had_lines and not rows:
        return None, "invalid jsonl"
    if rows and not any(isinstance(r.get("type"), str) for r in rows):
        return None, "unexpected structure"
    user_indices = [i for i, r in enumerate(rows) if r.get("type") == "USER_INPUT"]
    if len(user_indices) < 2:
        return None, ("corrupt jsonl" if had_err else None)
    start = user_indices[-2] + 1
    end = user_indices[-1]
    for r in reversed(rows[start:end]):
        if r.get("type") == "PLANNER_RESPONSE":
            txt = _resolve_planner_content(transcript_path, r)
            if txt.strip():
                return sanitize_surrogates(txt), None
    return None, ("corrupt jsonl" if had_err else None)


def _extract_assistant_for_preinvocation(transcript_path: str | None) -> str | None:
    """PreInvocation 補完用: 最後から 2 番目と最後の USER_INPUT の間の最後の非空 PLANNER_RESPONSE を返す."""
    reply, _ = _extract_assistant_for_preinvocation_checked(transcript_path)
    return reply


def _extract_claude_transcript_reply_checked(
    transcript_path: str | None, current_prompt: str = ""
) -> tuple[str | None, str | None]:
    """Claude Code 互換 JSONL トランスクリプトから前回の assistant 応答と失敗理由を返す."""
    if not transcript_path or not os.path.isfile(transcript_path):
        return None, "file not found"
    try:
        lines = _read_tail_lines_lf(transcript_path)
    except OSError:
        return None, "read error"

    entries: list[dict[str, Any]] = []
    had_err = False
    for ln in lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                entries.append(obj)
            else:
                had_err = True
        except Exception:  # noqa: BLE001
            had_err = True
            continue
    if lines and not entries:
        return None, "invalid jsonl"
    if entries and not any(isinstance(e.get("type"), str) for e in entries):
        return None, "unexpected structure"
    if not entries:
        return None, None

    def _entry_text(obj: dict[str, Any]) -> str:
        msg = obj.get("message")
        content = msg.get("content") if isinstance(msg, dict) else obj.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    parts.append(p["text"])
            return "\n".join(parts)
        return ""

    def _is_real_user_entry(obj: dict[str, Any]) -> bool:
        if obj.get("type") != "user" or obj.get("isMeta") or obj.get("isSidechain"):
            return False
        msg = obj.get("message")
        content = msg.get("content") if isinstance(msg, dict) else obj.get("content")
        if isinstance(content, list) and content and all(
            isinstance(p, dict) and p.get("type") == "tool_result" for p in content
        ):
            return False
        txt = _entry_text(obj).strip()
        if not txt:
            return False
        if txt.startswith("[Request interrupted by user") or txt.startswith("<command-") or txt.startswith("<local-command-"):
            return False
        if txt.lower().startswith("<system-reminder>") and "</system-reminder>" in txt.lower():
            rest = exclusion.strip_leading_system_reminders(txt)
            if not rest or any(rest.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
                return False
            return True
        if any(txt.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
            return False
        return True

    # 末尾の 1 行が今回のプロンプトならスキップ（それより前の同一文はスキップしない）
    idx = len(entries) - 1
    if idx >= 0 and _is_real_user_entry(entries[idx]):
        tail_txt = _entry_text(entries[idx]).strip()
        if not current_prompt or tail_txt == current_prompt.strip() or exclusion.strip_leading_system_reminders(tail_txt) == current_prompt.strip():
            idx -= 1

    while idx >= 0:
        e = entries[idx]
        idx -= 1
        if e.get("isSidechain") or e.get("isMeta"):
            continue
        if _is_real_user_entry(e):
            return None, ("corrupt jsonl" if had_err else None)
        if e.get("type") == "assistant":
            msg = e.get("message")
            content = msg.get("content") if isinstance(msg, dict) else e.get("content")
            if isinstance(content, list):
                text_blocks = [
                    p["text"]
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) and p["text"].strip()
                ]
                if text_blocks:
                    return sanitize_surrogates(text_blocks[-1]), None
            elif isinstance(content, str) and content.strip():
                return sanitize_surrogates(content), None
    return None, ("corrupt jsonl" if had_err else None)


def _extract_claude_transcript_reply(transcript_path: str | None, current_prompt: str = "") -> str | None:
    """Claude Code 互換 JSONL トランスクリプトから前回の assistant 応答を抽出する."""
    reply, _ = _extract_claude_transcript_reply_checked(transcript_path, current_prompt=current_prompt)
    return reply


def _compute_turn_key(prompt: str, transcript_path: str | None, initial_num_steps: Any) -> str:
    h = hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()[:16]
    step_idx = _extract_last_user_step_index(transcript_path)
    if step_idx is not None:
        return f"step:{step_idx}:{h}"
    if isinstance(initial_num_steps, int) and not isinstance(initial_num_steps, bool):
        return f"init:{initial_num_steps}:{h}"
    return f"hash:{h}"


def _turn_key_has_position(key: str | None) -> bool:
    return bool(key and (key.startswith("step:") or key.startswith("init:")))


def _turn_key_hash(key: str | None) -> str:
    if not key:
        return ""
    return key.rsplit(":", 1)[-1]


def _print_hook_output(markdown: str, is_antigravity: bool) -> None:
    if is_antigravity:
        envelope = {
            "injectSteps": [{"systemMessage": {"systemMessage": markdown}}],
            "terminationBehavior": "",
        }
        print(json.dumps(envelope, ensure_ascii=False))
    else:
        sys.stdout.write(markdown)
        sys.stdout.flush()


def _extract_text(raw_prompt: Any) -> str:
    return exclusion.extract_text(raw_prompt)


def _strip_images(payload: Any) -> str:
    return exclusion.strip_images(payload)


def cmd_hook_submit(raw_stdin: str) -> int:
    try:
        parsed = json.loads(raw_stdin) if raw_stdin.strip() else {}
    except Exception:  # noqa: BLE001
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    payload: dict[str, Any] = sanitize_surrogates(parsed)

    is_ag = _is_antigravity_payload(payload)
    agent_name = AGENT_NAME if is_ag else "claude-code"
    assistant_role = "assistant" if is_ag else "claude"
    session_id_raw = payload.get("conversationId") if is_ag else payload.get("session_id")
    session_id = str(session_id_raw) if session_id_raw else None
    transcript_path = payload.get("transcriptPath") if is_ag else payload.get("transcript_path")
    transcript_path = str(transcript_path) if isinstance(transcript_path, str) and transcript_path else None

    raw_user = payload.get("lastUserInput") if is_ag else (payload.get("prompt") if "prompt" in payload else payload.get("message"))
    user_text = _extract_text(raw_user)

    # 先頭 <system-reminder> ブロックの剥がし
    if user_text.lstrip().lower().startswith("<system-reminder>") and "</system-reminder>" in user_text.lower():
        user_text = exclusion.strip_leading_system_reminders(user_text)

    # システム入力スキップ
    stripped_user = user_text.strip()
    if stripped_user and any(stripped_user.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
        _append_audit_stage({"hook": "PreInvocation", "stage": "skipped", "reason": "system_prompt"})
        if is_ag:
            print("{}")
        else:
            print(NO_RESULTS)
        return 0

    # 再呼び出し抑止（Antigravity のみ、サーバー接続前に判定）
    inv_num_raw = payload.get("invocationNum")
    inv_num = inv_num_raw if (isinstance(inv_num_raw, int) and not isinstance(inv_num_raw, bool)) else 0
    cur_key = _compute_turn_key(user_text, transcript_path, payload.get("initialNumSteps")) if is_ag else None
    prev_key = _read_turn_key(session_id) if is_ag else None

    if is_ag and prev_key:
        is_reinvoke = False
        if _turn_key_has_position(cur_key) and _turn_key_has_position(prev_key) and cur_key == prev_key:
            is_reinvoke = True
        elif inv_num >= 1 and _turn_key_hash(cur_key) == _turn_key_hash(prev_key):
            is_reinvoke = True
        if is_reinvoke:
            if exclusion.current_event_excluded(payload, user_text):
                cur_tid = _read_turn_id(session_id)
                pending_re = _read_turn_pending(session_id)
                pending_tid = str(pending_re["turn_id"]) if (pending_re and pending_re.get("turn_id")) else None
                m1 = exclusion.write_skip_marker(session_id, cur_tid or "", memory_dir=MEMORY_DIR)
                m2 = True
                if pending_tid and pending_tid != cur_tid:
                    m2 = exclusion.write_skip_marker(session_id, pending_tid, memory_dir=MEMORY_DIR)
                if not (m1 and m2):
                    _append_audit_stage(
                        {"stage": "exclusion_write_failed", "turn_id_written": False, "marker_written": False, "previous_turn_marked": False}
                    )
                    if not (m1 or m2):
                        _notify("exclusion_write_failed", exclusion.EXCLUSION_WRITE_FAILED_NOTICE)
            print("{}")
            return 0

    # 保存拒否・資格情報チェック
    prev_tid_before = _read_turn_id(session_id)
    if exclusion.current_event_excluded(payload, user_text):
        _record_turn_exclusion(session_id, prev_tid_before)
        notices = [exclusion.EXCLUSION_NOTICE] + _take_notices()
        _print_hook_output(render_placeholder(NO_RESULTS, notices=notices), is_ag)
        return 0

    cfg = _load_config()
    mode, conn_port, conn_root = _resolve_connection_mode(cfg)
    connected_port: int | None = None
    server_ok = False
    foreign_conflict = False

    if mode == "connected" and conn_port is not None and conn_root is not None:
        if _check_connected_target(conn_port, conn_root):
            connected_port = conn_port
            _clear_notice("shared_server_unavailable")
        else:
            msg = (
                f"The N3MC server set in connect_server_port/connect_server_root "
                f"({conn_root}, port {conn_port}) is not answering or belongs to another folder. "
                "This turn was neither searched nor saved; it is kept only in audit.log."
            )
            _notify("shared_server_unavailable", msg)
            _record_turn_disconnected(session_id, prev_tid_before)
            if is_ag and cur_key:
                _write_turn_key(session_id, cur_key)
            notices = _take_notices()
            _print_hook_output(
                render_placeholder(
                    "_(memory search unavailable: the connected N3MC server is not available)_",
                    notices=notices,
                ),
                is_ag,
            )
            return 0
    else:
        server_ok = ensure_server(cfg)
        foreign_conflict = _FOREIGN_SERVER_ROOT is not None

    # プロジェクト名解決（接続モード時の project フィールド送信用）
    proj_dir = payload.get("cwd")
    if not proj_dir and isinstance(payload.get("workspacePaths"), list) and payload["workspacePaths"]:
        proj_dir = payload["workspacePaths"][0]
    if not proj_dir:
        proj_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    project_name = _detect_project_name(str(proj_dir)) if proj_dir else None

    # 1. --repair（単独モードかつサーバー稼働時のみ、最大 200 件）
    if connected_port is None and server_ok:
        try:
            rep = _post(
                f"http://127.0.0.1:{int(cfg['server_port'])}/repair",
                {"max_records": 200},
                timeout=HTTP_TIMEOUT,
            )
            if isinstance(rep, dict) and int(rep.get("count", 0)) > 0:
                print(f"N3MC: Repaired {rep['count']} record(s)", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"N3MC: pre-search repair failed: {exc}", file=sys.stderr)

    # ターン UUID とリトライ管理（turn_pending）
    pending = _read_turn_pending(session_id) if is_ag else None
    if is_ag and pending and pending.get("turn_key") == cur_key and pending.get("turn_id"):
        new_turn_id = str(pending["turn_id"])
        salvage_prev_tid = pending.get("prev_turn_id")
    else:
        new_turn_id = str(uuid.uuid4())
        if is_ag and pending and pending.get("turn_id") and pending.get("turn_id") != prev_tid_before:
            salvage_prev_tid = str(pending["turn_id"])
        else:
            salvage_prev_tid = prev_tid_before

    # 2. 前回応答の補完保存
    extra_notices: list[str] = []
    prev_reply: str | None = None
    if payload.get("last_assistant_message") is not None:
        prev_reply = _strip_images(payload.get("last_assistant_message"))
    elif transcript_path:
        if os.path.isfile(transcript_path):
            prev_reply, unreadable_reason = (
                _extract_assistant_for_preinvocation_checked(transcript_path)
                if is_ag
                else _extract_claude_transcript_reply_checked(transcript_path, current_prompt=user_text)
            )
            if unreadable_reason is not None:
                _append_audit_stage(
                    {"hook": "PreInvocation", "stage": "transcript_unreadable", "reason": unreadable_reason}
                )
        else:
            _append_audit_stage(
                {"hook": "PreInvocation", "stage": "transcript_unreadable", "reason": "file not found"}
            )
    else:
        _append_audit_stage(
            {"hook": "PreInvocation", "stage": "transcript_unreadable", "reason": "no transcript_path"}
        )

    if prev_reply and prev_reply.strip():
        if exclusion.is_turn_disconnected(session_id, salvage_prev_tid, memory_dir=MEMORY_DIR):
            pass
        else:
            prev_excl, prev_excl_reason = exclusion.evaluate_turn_exclusion(
                payload,
                session_id,
                salvage_prev_tid,
                reply_text=prev_reply,
                for_previous_turn=True,
                memory_dir=MEMORY_DIR,
                notices_file=NOTICES_FILE,
                audit_log=AUDIT_LOG,
            )
            if prev_excl:
                if prev_excl_reason in ("unverified_exclusion", "unverified_turn"):
                    extra_notices.append(exclusion.EXCLUSION_WRITE_FAILED_NOTICE)
                else:
                    extra_notices.append(exclusion.EXCLUSION_NOTICE)
            else:
                salvage_tid = salvage_prev_tid or str(uuid.uuid4())
                purified_prev = purify_text(prev_reply)
                for chunk in add_chunk_prefixes(chunk_text(purified_prev, max_chars=400, overlap=40), assistant_role):
                    _save_record(
                        chunk,
                        cfg,
                        agent_name=agent_name,
                        session_id=session_id,
                        turn_id=salvage_tid,
                        project=project_name,
                        server_ok=server_ok,
                        connected_port=connected_port,
                    )

    # 3. 検索＆レンダリング（例外が起きてもステップ 4 の保存は必ず実行する）
    if not stripped_user:
        notices = extra_notices + _take_notices()
        out_md = render_placeholder(NO_RESULTS, notices=notices)
    elif foreign_conflict:
        notices = extra_notices + _take_notices()
        out_md = render_placeholder(
            f"_(memory search unavailable: another N3MC folder's server is using port {int(cfg['server_port'])})_",
            notices=notices,
        )
    elif connected_port is None and not server_ok:
        notices = extra_notices + _take_notices()
        out_md = render_placeholder(
            "_(memory search unavailable: the memory server is still starting)_",
            notices=notices,
        )
    else:
        target_port = connected_port if connected_port is not None else int(cfg["server_port"])
        try:
            q_max = int(cfg.get("search_query_max_chars", 2000))
            data = _post(
                f"http://127.0.0.1:{target_port}/search",
                {"query": user_text[:q_max], "session_id": session_id or _PROCESS_SESSION_ID},
                timeout=HTTP_TIMEOUT,
            )
            notices = extra_notices + _take_notices()
            out_md = render_memory_context(
                user_text[:q_max],
                data,
                notices=notices,
                dedupe_pairs=bool(cfg.get("pair_dedupe_enabled", True)),
            )
        except Exception as exc:  # noqa: BLE001
            notices = extra_notices + _take_notices()
            out_md = render_placeholder(
                f"_(memory search unavailable: {type(exc).__name__})_",
                notices=notices,
            )

    _print_hook_output(out_md, is_ag)

    # 4. turn_pending / turn_id 記録とユーザー発言保存
    pending_written = True
    if is_ag:
        pending_written = _write_turn_pending(
            session_id,
            {
                "turn_id": new_turn_id,
                "turn_key": cur_key,
                "prev_turn_id": salvage_prev_tid,
                "turn_id_written": False,
            },
        )
    tid_written = _write_turn_id(session_id, new_turn_id)
    if tid_written:
        exclusion.clear_session_exclusion_flag(session_id, memory_dir=MEMORY_DIR)
        exclusion.clear_disconnected_marker(session_id, "", memory_dir=MEMORY_DIR)
        _clear_notice("exclusion_write_failed")
    else:
        _append_audit_stage(
            {"hook": "PreInvocation", "stage": "turn_id_write_failed", "turn_pending_written": pending_written}
        )
        if not pending_written:
            _notify(
                "turn_id_write_failed",
                "Could not persist turn_id or turn_pending (the data folder may not be writable); user message was not saved.",
            )
            return 1

    failed = 0
    if stripped_user:
        purified_user = purify_text(user_text)
        for chunk in add_chunk_prefixes(chunk_text(purified_user, max_chars=400, overlap=40), "user"):
            ok = _save_record(
                chunk,
                cfg,
                agent_name=agent_name,
                session_id=session_id,
                turn_id=new_turn_id,
                project=project_name,
                server_ok=server_ok,
                connected_port=connected_port,
            )
            if not ok:
                failed += 1

    if is_ag and tid_written and failed == 0 and cur_key:
        _write_turn_key(session_id, cur_key)
        _delete_turn_pending(session_id)

    return 0 if failed == 0 else 1


def cmd_save_antigravity_turn(raw_stdin: str) -> int:
    try:
        parsed = json.loads(raw_stdin) if raw_stdin.strip() else {}
    except Exception:  # noqa: BLE001
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    payload: dict[str, Any] = sanitize_surrogates(parsed)

    is_ag = _is_antigravity_payload(payload)
    agent_name = AGENT_NAME if is_ag else "claude-code"
    assistant_role = "assistant" if is_ag else "claude"
    session_id_raw = payload.get("conversationId") if is_ag else payload.get("session_id")
    session_id = str(session_id_raw) if session_id_raw else None

    # ensure_server の前に turn_id と turn_pending を読み取る
    turn_id_from_file = _read_turn_id(session_id)
    pending = _read_turn_pending(session_id) if is_ag else None
    unconfirmed_pending_tid: str | None = None
    if is_ag and pending and pending.get("turn_id") and pending.get("turn_id") != turn_id_from_file:
        unconfirmed_pending_tid = str(pending["turn_id"])

    raw_turn_id = unconfirmed_pending_tid if unconfirmed_pending_tid is not None else turn_id_from_file

    # 接続不通（監査のみ）ターンは復旧後も保存・送信しない
    if exclusion.is_turn_disconnected(session_id, raw_turn_id, memory_dir=MEMORY_DIR):
        if is_ag:
            print(json.dumps({"decision": "stop"}))
        return 0

    # 応答テキストの抽出
    reply_text: str | None = None
    if payload.get("last_assistant_message") is not None:
        reply_text = _strip_images(payload.get("last_assistant_message"))
    else:
        extracted = exclusion.extract_stop_reply_text(payload)
        reply_text = sanitize_surrogates(extracted) if extracted else None

    # 共通除外判定ゲート（既存除外・同一ターン USER_INPUT の拒否/秘密・応答の秘密・検証不能時の安全側スキップ）
    should_excl, excl_reason = exclusion.evaluate_turn_exclusion(
        payload,
        session_id,
        raw_turn_id,
        reply_text=reply_text,
        for_previous_turn=False,
        memory_dir=MEMORY_DIR,
        notices_file=NOTICES_FILE,
        audit_log=AUDIT_LOG,
    )
    if should_excl:
        if excl_reason in ("user_refusal_or_secret", "reply_secret"):
            exclusion.write_compact_skip_marker(session_id, raw_turn_id or "", memory_dir=MEMORY_DIR)
            if not exclusion.write_skip_marker(session_id, raw_turn_id or "", memory_dir=MEMORY_DIR):
                _append_audit_stage(
                    {"stage": "exclusion_write_failed", "turn_id_written": False, "marker_written": False, "previous_turn_marked": False}
                )
                _notify("exclusion_write_failed", exclusion.EXCLUSION_WRITE_FAILED_NOTICE)
        elif excl_reason in ("unverified_exclusion", "unverified_turn"):
            _append_audit_stage({"hook": "Stop", "stage": "exclusion_unverified_skipped", "reason": excl_reason})
            _notify("exclusion_write_failed", exclusion.EXCLUSION_WRITE_FAILED_NOTICE)
        if is_ag:
            print(json.dumps({"decision": "stop"}))
        return 0

    if unconfirmed_pending_tid is not None:
        if not _write_turn_id(session_id, unconfirmed_pending_tid):
            _append_audit_stage({"hook": "Stop", "stage": "turn_id_write_failed"})
            _notify(
                "turn_id_write_failed",
                "Could not confirm pending turn_id on Stop; reply save skipped to avoid pairing with a stale turn.",
            )
            return 1
        turn_id = unconfirmed_pending_tid
    else:
        turn_id = turn_id_from_file or str(uuid.uuid4())

    if not reply_text or not reply_text.strip():
        if is_ag:
            print(json.dumps({"decision": "stop"}))
        return 0

    cfg = _load_config()
    mode, conn_port, conn_root = _resolve_connection_mode(cfg)
    connected_port: int | None = None
    server_ok = False

    if mode == "connected" and conn_port is not None and conn_root is not None:
        if _check_connected_target(conn_port, conn_root):
            connected_port = conn_port
            _clear_notice("shared_server_unavailable")
        else:
            _notify(
                "shared_server_unavailable",
                f"The N3MC server set in connect_server_port/connect_server_root "
                f"({conn_root}, port {conn_port}) is not answering or belongs to another folder. "
                "This turn was neither searched nor saved; it is kept only in audit.log.",
            )
            if is_ag:
                print(json.dumps({"decision": "stop"}))
            return 1
    else:
        server_ok = ensure_server(cfg)

    proj_dir = payload.get("cwd")
    if not proj_dir and isinstance(payload.get("workspacePaths"), list) and payload["workspacePaths"]:
        proj_dir = payload["workspacePaths"][0]
    if not proj_dir:
        proj_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    project_name = _detect_project_name(str(proj_dir)) if proj_dir else None

    purified = purify_text(reply_text)
    failed = 0
    for chunk in add_chunk_prefixes(chunk_text(purified, max_chars=400, overlap=40), assistant_role):
        ok = _save_record(
            chunk,
            cfg,
            agent_name=agent_name,
            session_id=session_id,
            turn_id=turn_id,
            project=project_name,
            server_ok=server_ok,
            connected_port=connected_port,
        )
        if not ok:
            failed += 1

    if unconfirmed_pending_tid is not None and failed == 0:
        if pending and pending.get("turn_key"):
            _write_turn_key(session_id, str(pending["turn_key"]))
        _delete_turn_pending(session_id)

    if is_ag:
        print(json.dumps({"decision": "stop"}))
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------------------
# --stop（行動指針ファイル整備・旧 memory_context.md 片付け・ハウスキーピング）
# ---------------------------------------------------------------------------


def _resolve_project_dir(hook_payload: dict[str, Any] | None) -> str:
    candidates: list[str] = []
    if isinstance(hook_payload, dict):
        cwd_val = hook_payload.get("cwd")
        if isinstance(cwd_val, str) and cwd_val.strip():
            candidates.append(cwd_val)
        ws = hook_payload.get("workspacePaths")
        if isinstance(ws, list) and ws and isinstance(ws[0], str) and ws[0].strip():
            candidates.append(ws[0])
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    if env_dir and env_dir.strip():
        candidates.append(env_dir)
    candidates.append(os.getcwd())

    for c in candidates:
        expanded = os.path.abspath(os.path.expanduser(c))
        if os.path.isdir(expanded):
            return expanded
    return os.path.abspath(os.getcwd())


def _is_home_folder(folder: str) -> bool:
    return os.path.normcase(os.path.realpath(folder)) == os.path.normcase(
        os.path.realpath(os.path.expanduser("~"))
    )


CLI_MODULE = "n3memorycore_free_antigravity.n3memory"
# The command form written into the rules file (cli_form() of any Python path).
_CLI_FORM_RE = re.compile(r'(?:"[^"\n]*"|[^\s`"]+) -m n3memorycore_free_antigravity\.n3memory')


def cli_form() -> str:
    """The command form the rules file gives the agent: this Python, by its full path."""
    return f"{shell_path(sys.executable)} -m {CLI_MODULE}"


def _render_behavior_md() -> str:
    """The template with {cli} replaced by this installation's command form."""
    return _BEHAVIOR_MD_CONTENT.replace("{cli}", cli_form())


def _strip_cli_form(text: str) -> str:
    """The text with every command form taken out (put back as {cli})."""
    return _CLI_FORM_RE.sub("{cli}", text.replace("\r\n", "\n"))


def _ensure_behavior_md(project_dir: str) -> str:
    _clear_notice("behavior_md_edited")
    paths_map = claude_paths(project_dir)
    behavior_md = paths_map["behavior_md"]
    path_hash = hashlib.sha256(os.path.abspath(behavior_md).encode("utf-8", errors="replace")).hexdigest()[:12]
    notice_key = f"behavior_md_edited:{path_hash}"
    rendered = _render_behavior_md()

    if not os.path.exists(behavior_md):
        os.makedirs(os.path.dirname(behavior_md), exist_ok=True)
        _atomic_write_text(behavior_md, rendered)
        _clear_notice(notice_key)
        return "written"

    with open(behavior_md, "r", encoding="utf-8", errors="replace") as f:
        existing = f.read()

    no_bom = existing[1:] if existing.startswith("\ufeff") else existing
    norm = no_bom.replace("\r\n", "\n")
    if norm == rendered:
        _clear_notice(notice_key)
        return "current"

    stripped = _strip_cli_form(norm)
    hashes = {hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in (norm, stripped)}
    if stripped == _BEHAVIOR_MD_CONTENT or hashes & _KNOWN_BEHAVIOR_MD_HASHES:
        stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        shutil.copy2(behavior_md, f"{behavior_md}.bak-n3mc-{stamp}")
        _atomic_write_text(behavior_md, rendered)
        _clear_notice(notice_key)
        return "replaced"

    if norm.split("\n", 1)[0] == _BEHAVIOR_MD_MARKER:
        _clear_notice(notice_key)
        return "current"

    _notify(
        notice_key,
        f"The rules file {os.path.abspath(behavior_md)} has been edited by hand, so it was not updated. "
        "Merge the new template manually if needed.",
    )
    return "edited"


_IMPORT_LINE_RE = re.compile(r"^[ \t]*@([^\n]*memory_context\.md)[ \t]*$")
_N3MC_COMMENT_PREFIXES = (
    "# N3MemoryCore —",
    "# N3MemoryCore -",
    "# Path resolves to",
    "# If you have not yet run",
)


def _retire_memory_context(project_dir: str) -> None:
    paths_map = claude_paths(project_dir)
    claude_md = paths_map["claude_md"]

    if os.path.isfile(claude_md):
        try:
            raw_bytes = pathlib.Path(claude_md).read_bytes()
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            print(f"N3MC: skipped non-UTF-8 {claude_md}: {exc}", file=sys.stderr)
        else:
            has_bom = text.startswith("\ufeff")
            body = text[1:] if has_bom else text
            eol = "\r\n" if "\r\n" in body else "\n"
            lines = body.split(eol)
            target_norm = os.path.normcase(os.path.normpath(CONTEXT_FILE))

            remove_indices: set[int] = set()
            for idx, ln in enumerate(lines):
                m = _IMPORT_LINE_RE.match(ln)
                if not m:
                    continue
                ref = m.group(1).strip()
                expanded = os.path.expanduser(ref)
                if not os.path.isabs(expanded):
                    continue
                if os.path.normcase(os.path.normpath(expanded)) == target_norm:
                    remove_indices.add(idx)
                    j = idx - 1
                    while j >= 0:
                        prev = lines[j].strip()
                        if prev == "" or any(prev.startswith(p) for p in _N3MC_COMMENT_PREFIXES):
                            remove_indices.add(j)
                            j -= 1
                        else:
                            break

            if remove_indices:
                stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                shutil.copy2(claude_md, f"{claude_md}.bak-n3mc-{stamp}")
                new_lines = [ln for i, ln in enumerate(lines) if i not in remove_indices]
                new_text = ("\ufeff" if has_bom else "") + eol.join(new_lines)
                _atomic_write_text(claude_md, new_text)

    retired_marker = os.path.join(MEMORY_DIR, ".memory_context_retired")
    if not os.path.exists(retired_marker) and os.path.isfile(CONTEXT_FILE):
        try:
            os.unlink(CONTEXT_FILE)
            os.makedirs(MEMORY_DIR, exist_ok=True)
            with open(retired_marker, "w", encoding="utf-8") as f:
                f.write("1\n")
        except OSError as exc:
            print(f"N3MC: failed to retire memory_context.md: {exc}", file=sys.stderr)


def _housekeeping() -> None:
    now = time.time()
    if os.path.isdir(MEMORY_DIR):
        for name in os.listdir(MEMORY_DIR):
            if (
                (name.startswith("turn_id_") and name.endswith(".txt"))
                or (name.startswith("turn_key_") and name.endswith(".txt"))
                or (name.startswith("turn_pending_") and name.endswith(".txt"))
                or name.startswith("skip_")
                or name.startswith("x_")
                or name.startswith("xe_")
                or name.startswith("d_")
            ):
                p = os.path.join(MEMORY_DIR, name)
                try:
                    if os.path.isfile(p) and (now - os.path.getmtime(p)) > HOUSEKEEPING_MAX_AGE_SECONDS:
                        os.unlink(p)
                except OSError:
                    pass

    if os.path.isfile(AUDIT_LOG):
        try:
            if os.path.getsize(AUDIT_LOG) > AUDIT_ROTATE_BYTES:
                os.replace(AUDIT_LOG, AUDIT_LOG + ".1")
        except OSError as exc:
            print(f"N3MC: audit.log rotation failed: {exc}", file=sys.stderr)


def cmd_stop(hook_input: bool = False) -> int:
    payload: dict[str, Any] | None = None
    if hook_input:
        try:
            raw_bytes = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8", errors="replace")
            raw = raw_bytes.decode("utf-8", errors="replace").strip()
            if raw:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    payload = obj
        except Exception:  # noqa: BLE001
            payload = None

    project_dir = _resolve_project_dir(payload)
    if not _is_home_folder(project_dir):
        try:
            _ensure_behavior_md(project_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"N3MC: --stop behavior_md error: {exc}", file=sys.stderr)
        try:
            _retire_memory_context(project_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"N3MC: --stop retire error: {exc}", file=sys.stderr)

    try:
        _housekeeping()
    except Exception as exc:  # noqa: BLE001
        print(f"N3MC: --stop housekeeping error: {exc}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# --init（フック登録：~/.gemini/config/hooks.json）
# ---------------------------------------------------------------------------


def shell_path(p: str | pathlib.Path) -> str:
    """フォワードスラッシュ正規化し、SHELL_SPECIAL を含む場合のみ引用符とエスケープを付与する."""
    s = pathlib.Path(p).as_posix()
    if not any(c in SHELL_SPECIAL for c in s):
        return s
    for ch in ("\\", '"', "$", "`"):
        s = s.replace(ch, "\\" + ch)
    return f'"{s}"'


def resolve_cmd(script_name: str) -> str:
    """実行中 Python の scripts フォルダ → PATH → python -m の順でフックコマンドを解決する."""
    folders: list[str | None] = [sysconfig.get_path("scripts")]
    try:
        folders.append(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))
    except (KeyError, ValueError):
        pass
    for folder in folders:
        if not folder:
            continue
        for name in (script_name + ".exe", script_name):
            cand = pathlib.Path(folder) / name
            if cand.is_file():
                return shell_path(cand)

    exe = shutil.which(script_name)
    if exe:
        return shell_path(exe)

    module = {
        "n3mc-free-antigravity-hook": "n3memorycore_free_antigravity.n3mc_hook",
        "n3mc-free-antigravity-stop-hook": "n3memorycore_free_antigravity.n3mc_stop_hook",
    }[script_name]
    dash_p = " -P" if sys.version_info >= (3, 11) else ""
    return f"{shell_path(sys.executable)}{dash_p} -m {module}"


def is_own_hook(command: str, event: str) -> bool:
    """指定のフックコマンド文字列がこのパッケージ自身のフックかを判定する."""
    if not isinstance(command, str) or not command.strip():
        return False
    ours = {
        "PreInvocation": ("n3mc-free-antigravity-hook", "n3memorycore_free_antigravity.n3mc_hook", "n3mc_hook.py"),
        "Stop": ("n3mc-free-antigravity-stop-hook", "n3memorycore_free_antigravity.n3mc_stop_hook", "n3mc_stop_hook.py"),
    }
    if event not in ours:
        return False
    exe_name, mod_name, py_name = ours[event]
    pkg_dir = os.path.normcase(os.path.abspath(os.path.dirname(n3memorycore_free_antigravity.__file__)))

    # Windows バックスラッシュを / として分割
    norm_cmd = command.replace("\\", "/")
    try:
        tokens = shlex.split(norm_cmd)
    except ValueError:
        tokens = norm_cmd.split()
    if not tokens:
        return False

    first_base = os.path.basename(tokens[0]).lower()
    if first_base in (exe_name.lower(), f"{exe_name.lower()}.exe"):
        return True

    for i, t in enumerate(tokens):
        if t == "-m" and i + 1 < len(tokens) and tokens[i + 1] == mod_name:
            return True
        if os.path.basename(t).lower() == py_name.lower():
            d = os.path.normcase(os.path.abspath(os.path.dirname(os.path.expanduser(t))))
            if d == pkg_dir:
                return True
    return False


def _is_legacy_antigravity_cmd(cmd: Any) -> bool:
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    norm_cmd = cmd.replace("\\", "/")
    try:
        tokens = shlex.split(norm_cmd)
    except ValueError:
        tokens = norm_cmd.split()
    if not tokens:
        return False
    first_base = os.path.basename(tokens[0]).lower()
    if first_base in {"n3mc-hook", "n3mc-hook.exe", "n3mc-stop-hook", "n3mc-stop-hook.exe"}:
        return True
    for i, t in enumerate(tokens):
        if t == "-m" and i + 1 < len(tokens) and tokens[i + 1].lower() in {
            "n3memorycore.n3mc_hook",
            "n3memorycore.n3mc_stop_hook",
        }:
            return True
    return False


def cmd_init() -> int:
    # 1. データフォルダ・config.json・DB 初期化（DB を開けなければ hooks.json には一切触れない）
    try:
        os.makedirs(HOME_DIR, exist_ok=True)
        os.makedirs(MEMORY_DIR, exist_ok=True)
        _load_config()
        conn = get_connection(DB_PATH)
        try:
            init_db(conn)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        print(
            f"N3MC: failed to initialize DB at {DB_PATH} ({exc}); the hooks were not registered.",
            file=sys.stderr,
        )
        return 1

    # 2. hooks.json 読み込み（読めないファイルには一切触れない）
    hooks_file = pathlib.Path(hooks_config_path())
    if hooks_file.exists():
        try:
            raw = hooks_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(
                f"{hooks_file} is not UTF-8 text. Nothing was changed. "
                "Save it as UTF-8, then run n3mc-free-antigravity --init again.",
                file=sys.stderr,
            )
            return 1
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(
                f"{hooks_file} is not valid JSON ({exc}). Nothing was changed. "
                "Fix the file, then run n3mc-free-antigravity --init again.",
                file=sys.stderr,
            )
            return 1
        if not isinstance(data, dict):
            print(f"{hooks_file} has an unexpected structure. Nothing was changed.", file=sys.stderr)
            return 1
        before = json.loads(raw)
    else:
        raw, data, before = None, {}, None

    # 3. 旧 "n3memorycore" キーの安全整理
    if "n3memorycore" in data:
        legacy_block = data["n3memorycore"]
        all_legacy = False
        if isinstance(legacy_block, dict):
            all_cmds: list[Any] = []
            for ev_list in legacy_block.values():
                if isinstance(ev_list, list):
                    for item in ev_list:
                        if isinstance(item, dict):
                            all_cmds.append(item.get("command"))
            if all_cmds and all(_is_legacy_antigravity_cmd(c) for c in all_cmds):
                all_legacy = True
        if all_legacy:
            del data["n3memorycore"]
        else:
            print("Another N3MC hook is registered under 'n3memorycore' and was left in place.")

    # 4. HOOK_KEY 配下の PreInvocation / Stop を冪等にマージ
    ours_map = {
        "PreInvocation": "n3mc-free-antigravity-hook",
        "Stop": "n3mc-free-antigravity-stop-hook",
    }
    existing_block = data.get(HOOK_KEY)
    new_block: dict[str, Any] = dict(existing_block) if isinstance(existing_block, dict) else {}
    for event, exe_name in ours_map.items():
        prev_entries = new_block.get(event)
        kept: list[Any] = []
        if isinstance(prev_entries, list):
            for item in prev_entries:
                if not isinstance(item, dict):
                    kept.append(item)
                    continue
                cmd_val = item.get("command")
                if isinstance(cmd_val, str) and is_own_hook(cmd_val, event):
                    continue
                kept.append(item)
        kept.append(
            {
                "type": "command",
                "command": resolve_cmd(exe_name),
                "timeout": HOOK_TIMEOUT_SECONDS,
            }
        )
        new_block[event] = kept
    data[HOOK_KEY] = new_block

    # 5. 変更がある場合のみバックアップ＋アトミック置換
    if data != before:
        hooks_file.parent.mkdir(parents=True, exist_ok=True)
        if raw is not None:
            stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            shutil.copy2(hooks_file, hooks_file.with_name(f"hooks.json.bak-n3mc-{stamp}"))
        _atomic_write_text(str(hooks_file), json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    print("N3MemoryCore initialized. Saving will start from the next session.")
    return 0


# ---------------------------------------------------------------------------
# その他 CLI サブコマンド（--buffer / --search / --list / --recall-thread / --show-turn / --repair / --reembed / --run-server）
# ---------------------------------------------------------------------------


def _format_tsv_content(content: str) -> str:
    return content[:80].replace("\r", " ").replace("\n", " ").replace("\t", " ")


def cmd_list(since: str | None = None, until: str | None = None, fmt: str = "tsv") -> int:
    if not os.path.isfile(DB_PATH):
        print(f"No DB found at {DB_PATH}", file=sys.stderr)
        return 1
    try:
        since_iso = _parse_time_bound(since, is_until=False, flag_name="--since") if since else None
        until_iso = _parse_time_bound(until, is_until=True, flag_name="--until") if until else None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if since_iso and until_iso and since_iso > until_iso:
        print("--since is later than --until", file=sys.stderr)
        return 2

    conn = _connect_checked(None)
    try:
        rows = get_all_memories(conn, since=since_iso, until=until_iso)
    finally:
        conn.close()

    if fmt == "jsonl":
        for r in rows:
            print(
                json.dumps(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "agent_name": r.get("agent_name"),
                        "content": r["content"],
                    },
                    ensure_ascii=False,
                )
            )
    else:
        for r in rows:
            agent = r.get("agent_name") or "-"
            print(f"{r['id']}\t{r['timestamp']}\t{agent}\t{_format_tsv_content(str(r['content']))}")
        print(f"Total: {len(rows)} records")
    return 0


def cmd_show_turn(turn_id: str) -> int:
    if not os.path.isfile(DB_PATH):
        print(f"No DB found at {DB_PATH}", file=sys.stderr)
        return 1
    conn = _connect_checked(None)
    try:
        rows = get_memories_by_turn_id(conn, turn_id)
    finally:
        conn.close()
    for r in rows:
        print(f"--- {r['id']} saved={_fmt_saved(str(r['timestamp']))} ---")
        print(r["content"])
    print(f"Total: {len(rows)} records")
    return 0


def cmd_recall_thread(turn_id: str, before_n: int = 2, after_n: int = 2, fmt: str = "tsv") -> int:
    if not os.path.isfile(DB_PATH):
        print(f"No DB found at {DB_PATH}", file=sys.stderr)
        return 1
    conn = _connect_checked(None)
    try:
        origin_rows = conn.execute(
            "SELECT rowid, session_id FROM memories WHERE turn_id = ? ORDER BY rowid ASC",
            (turn_id,),
        ).fetchall()
        if not origin_rows:
            if fmt != "jsonl":
                print("Total: 0 records")
            return 0
        min_rid = int(origin_rows[0][0])
        max_rid = int(origin_rows[-1][0])
        sess = origin_rows[0][1]

        selected_tids: list[str] = []
        if sess is not None:
            if before_n > 0:
                prev_rows = conn.execute(
                    """
                    SELECT turn_id, MAX(rowid) AS mr
                      FROM memories
                     WHERE session_id = ? AND turn_id IS NOT NULL AND turn_id != ?
                     GROUP BY turn_id
                    HAVING mr < ?
                     ORDER BY mr DESC
                     LIMIT ?
                    """,
                    (sess, turn_id, min_rid, before_n),
                ).fetchall()
                selected_tids.extend(reversed([str(r[0]) for r in prev_rows]))
            selected_tids.append(turn_id)
            if after_n > 0:
                next_rows = conn.execute(
                    """
                    SELECT turn_id, MIN(rowid) AS mr
                      FROM memories
                     WHERE session_id = ? AND turn_id IS NOT NULL AND turn_id != ?
                     GROUP BY turn_id
                    HAVING mr > ?
                     ORDER BY mr ASC
                     LIMIT ?
                    """,
                    (sess, turn_id, max_rid, after_n),
                ).fetchall()
                selected_tids.extend([str(r[0]) for r in next_rows])
        else:
            selected_tids = [turn_id]

        # SQLite バインド変数上限対策として 8 件ずつ取得し rowid 昇順に並べる
        all_rows: list[dict[str, Any]] = []
        for i in range(0, len(selected_tids), 8):
            batch = selected_tids[i : i + 8]
            ph = ",".join("?" for _ in batch)
            fetched = conn.execute(
                f"SELECT rowid, id, content, timestamp, agent_name, turn_id FROM memories WHERE turn_id IN ({ph})",
                batch,
            ).fetchall()
            for r in fetched:
                all_rows.append({k: r[k] for k in r.keys()})
        all_rows.sort(key=lambda x: int(x["rowid"]))
    finally:
        conn.close()

    if fmt == "jsonl":
        for r in all_rows:
            print(
                json.dumps(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "agent_name": r.get("agent_name"),
                        "turn_id": r.get("turn_id"),
                        "content": r["content"],
                    },
                    ensure_ascii=False,
                )
            )
    else:
        for r in all_rows:
            agent = r.get("agent_name") or "-"
            print(f"{r['id']}\t{r['timestamp']}\t{agent}\t{_format_tsv_content(str(r['content']))}")
        print(f"Total: {len(all_rows)} records")
    return 0


def cmd_buffer(text_arg: str, agent_id: str | None = None) -> int:
    text = sys.stdin.read() if text_arg == "-" else text_arg
    text = sanitize_surrogates(text)
    cfg = _load_config()
    mode, conn_port, conn_root = _resolve_connection_mode(cfg)
    connected_port: int | None = None
    if mode == "connected" and conn_port is not None and conn_root is not None:
        if _check_connected_target(conn_port, conn_root):
            connected_port = conn_port
            _clear_notice("shared_server_unavailable")
        else:
            _notify(
                "shared_server_unavailable",
                f"The N3MC server set in connect_server_port/connect_server_root "
                f"({conn_root}, port {conn_port}) is not answering or belongs to another folder. "
                "This turn was neither searched nor saved; it is kept only in audit.log.",
            )
            return 1

    ok = _save_record(
        text,
        cfg,
        agent_name=agent_id or AGENT_NAME,
        session_id=os.environ.get("N3MC_SESSION_ID") or _PROCESS_SESSION_ID,
        turn_id=None,
        connected_port=connected_port,
    )
    return 0 if ok else 1


def cmd_search(query: str, since: str | None = None, until: str | None = None) -> int:
    try:
        since_iso = _parse_time_bound(since, is_until=False, flag_name="--since") if since else None
        until_iso = _parse_time_bound(until, is_until=True, flag_name="--until") if until else None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if since_iso and until_iso and since_iso > until_iso:
        print("--since is later than --until", file=sys.stderr)
        return 2

    q = sanitize_surrogates(query or "").strip()
    cfg = _load_config()
    mode, conn_port, conn_root = _resolve_connection_mode(cfg)

    if not q:
        sys.stdout.write(render_placeholder(NO_RESULTS, notices=_take_notices()))
        return 0

    if mode == "connected" and conn_port is not None and conn_root is not None:
        if not _check_connected_target(conn_port, conn_root):
            _notify(
                "shared_server_unavailable",
                f"The N3MC server set in connect_server_port/connect_server_root "
                f"({conn_root}, port {conn_port}) is not answering or belongs to another folder. "
                "This turn was neither searched nor saved; it is kept only in audit.log.",
            )
            sys.stdout.write(
                render_placeholder(
                    "_(memory search unavailable: the connected N3MC server is not available)_",
                    notices=_take_notices(),
                )
            )
            return 0
        target_port = conn_port
        _clear_notice("shared_server_unavailable")
    else:
        server_ok = ensure_server(cfg)
        if _FOREIGN_SERVER_ROOT is not None:
            sys.stdout.write(
                render_placeholder(
                    f"_(memory search unavailable: another N3MC folder's server is using port {int(cfg['server_port'])})_",
                    notices=_take_notices(),
                )
            )
            return 0
        if not server_ok:
            sys.stdout.write(
                render_placeholder(
                    "_(memory search unavailable: the memory server is still starting)_",
                    notices=_take_notices(),
                )
            )
            return 0
        target_port = int(cfg["server_port"])

    try:
        q_max = int(cfg.get("search_query_max_chars", 2000))
        body: dict[str, Any] = {
            "query": q[:q_max],
            "session_id": os.environ.get("N3MC_SESSION_ID") or _PROCESS_SESSION_ID,
        }
        if since:
            body["since"] = since
        if until:
            body["until"] = until
        data = _post(f"http://127.0.0.1:{target_port}/search", body, timeout=HTTP_TIMEOUT)
        sys.stdout.write(
            render_memory_context(
                q[:q_max],
                data,
                notices=_take_notices(),
                dedupe_pairs=bool(cfg.get("pair_dedupe_enabled", True)),
            )
        )
    except Exception as exc:  # noqa: BLE001
        sys.stdout.write(
            render_placeholder(
                f"_(memory search unavailable: {type(exc).__name__})_",
                notices=_take_notices(),
            )
        )
    return 0


def cmd_repair() -> int:
    cfg = _load_config()
    mode, _, _ = _resolve_connection_mode(cfg)
    if mode == "connected":
        print(
            "This command works on this folder's own memory; it is not available while "
            "connect_server_port and connect_server_root are set.",
            file=sys.stderr,
        )
        return 1

    server_ok = ensure_server(cfg)
    if _FOREIGN_SERVER_ROOT is not None:
        print(
            f"N3MC: --repair skipped because another folder's server ({_FOREIGN_SERVER_ROOT}) holds port {int(cfg['server_port'])}.",
            file=sys.stderr,
        )
        return 0
    if not server_ok:
        print("N3MC: --repair failed: memory server is unavailable.", file=sys.stderr)
        return 1

    try:
        res = _post(f"http://127.0.0.1:{int(cfg['server_port'])}/repair", {}, timeout=300.0)
        count = int(res.get("count", 0)) if isinstance(res, dict) else 0
        if count > 0:
            print(f"Repaired {count} record(s)")
        return 0
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = body.get("detail", str(exc))
        except Exception:  # noqa: BLE001
            detail = str(exc)
        print(f"N3MC: --repair failed: {detail}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"N3MC: --repair failed: {exc}", file=sys.stderr)
        return 1


def cmd_reembed() -> int:
    cfg = _load_config()
    mode, _, _ = _resolve_connection_mode(cfg)
    if mode == "connected":
        print(
            "This command works on this folder's own memory; it is not available while "
            "connect_server_port and connect_server_root are set.",
            file=sys.stderr,
        )
        return 1

    port = int(cfg.get("server_port", 18527))
    try:
        health = _get(f"http://127.0.0.1:{port}/health", timeout=HEALTH_TIMEOUT)
    except Exception:  # noqa: BLE001
        health = None

    if isinstance(health, dict) and isinstance(health.get("root"), str) and _norm_path(health["root"]) == _norm_path(HOME_DIR):
        stopped = _stop_stale_server(port, health)
        if not stopped:
            print(
                "N3MC: --reembed: the memory server of this folder could not be stopped, so nothing was changed.",
                file=sys.stderr,
            )
            return 1

    model_name = str(cfg.get("embed_model", processor.DEFAULT_EMBED_MODEL))
    set_embed_model(model_name)
    probe = embed_passage("probe")
    probe_dim = len(probe)

    conn = _connect_checked(None)
    try:
        table_dim = vec_table_dim(conn)
        if table_dim is not None and probe_dim != table_dim:
            print(
                f"N3MC: --reembed: {model_name} makes {probe_dim}-dimensional vectors but memories_vec has {table_dim}; "
                'a different dimension needs the manual procedure in §3 "Embeddings".',
                file=sys.stderr,
            )
            return 1

        if get_meta(conn, "reembed_model") == model_name:
            cur_str = get_meta(conn, "reembed_cursor")
            last_rowid = int(cur_str) if (cur_str and cur_str.isdigit()) else 0
        else:
            last_rowid = 0
            set_meta(conn, "reembed_model", model_name, commit=True)

        total = count_memories(conn)
        done = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE rowid <= ?", (last_rowid,)).fetchone()[0]
        )

        while True:
            rows = conn.execute(
                "SELECT rowid, content FROM memories WHERE rowid > ? ORDER BY rowid ASC LIMIT 200",
                (last_rowid,),
            ).fetchall()
            if not rows:
                break
            blobs = [(int(r[0]), serialize_vector(embed_passage(str(r[1])))) for r in rows]
            conn.execute("BEGIN IMMEDIATE")
            try:
                for rid, blob in blobs:
                    conn.execute("DELETE FROM memories_vec WHERE rowid = ?", (rid,))
                    conn.execute("INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)", (rid, blob))
                    last_rowid = rid
                set_meta(conn, "reembed_cursor", str(last_rowid), commit=False)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            done += len(rows)
            print(f"Re-embedded {done} / {total}", file=sys.stderr)

        set_meta(conn, "embed_model", model_name, commit=False)
        set_meta(conn, "embed_dim", str(probe_dim), commit=False)
        set_meta(conn, "embed_model_at", datetime.datetime.now(datetime.timezone.utc).isoformat(), commit=False)
        delete_meta(conn, "reembed_model", commit=False)
        delete_meta(conn, "reembed_cursor", commit=True)
        _clear_notice("embed_model_mismatch")
        print(f"Re-embedded {total} record(s) with {model_name}.")
        return 0
    finally:
        conn.close()


def cmd_run_server() -> int:
    global _SERVER_LISTEN_PORT
    import uvicorn  # type: ignore[import-not-found]

    cfg = _load_config()
    bind_host = str(cfg.get("bind_host", "127.0.0.1"))
    port = int(cfg.get("server_port", 18527))
    _SERVER_LISTEN_PORT = port
    if bind_host != "127.0.0.1":
        print(
            f"N3MC WARNING: bind_host is set to '{bind_host}' (not 127.0.0.1). "
            "The server has no authentication; exposing it on a network is unsafe.",
            file=sys.stderr,
        )
    os.makedirs(MEMORY_DIR, exist_ok=True)
    try:
        with open(PID_FILE, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except OSError:
        pass
    try:
        uvicorn.run(app, host=bind_host, port=port, log_level="error")
    finally:
        _remove_pid_if_matches(os.getpid())
    return 0


# ---------------------------------------------------------------------------
# CLI エントリポイント
# ---------------------------------------------------------------------------

_KNOWN_FLAGS = frozenset(
    {
        "--init",
        "--buffer",
        "--agent-id",
        "--search",
        "--since",
        "--until",
        "--list",
        "--format",
        "--recall-thread",
        "--before",
        "--after",
        "--show-turn",
        "--stop",
        "--hook-input",
        "--repair",
        "--reembed",
        "--hook-submit",
        "--save-antigravity-turn",
        "--save-claude-turn",
        "--run-server",
        "-h",
        "--help",
        "--version",
    }
)


def _preprocess_argv(argv: list[str]) -> list[str]:
    """--search や --buffer の値として '-' 始まりの文字列（例: '--force'）を受け取れるようにする."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("--search", "--buffer") and i + 1 < len(argv):
            nxt = argv[i + 1]
            if nxt.startswith("-") and nxt != "-" and nxt not in _KNOWN_FLAGS:
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="n3mc-free-antigravity", description="N3MemoryCore Free for Antigravity")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--init", action="store_true", help="Initialize data folder, DB, and Antigravity hooks")
    p.add_argument("--buffer", metavar="TEXT", help="Save a record ('-' to read stdin)")
    p.add_argument("--agent-id", metavar="NAME", default=None, help="Display label for agent_name")
    p.add_argument("--search", metavar="QUERY", help="Search memories")
    p.add_argument("--since", metavar="DATE", default=None, help="Lower time bound (ISO 8601 / date)")
    p.add_argument("--until", metavar="DATE", default=None, help="Upper time bound (ISO 8601 / date)")
    p.add_argument("--list", action="store_true", help="List saved records")
    p.add_argument("--format", choices=("tsv", "jsonl"), default="tsv", help="Output format for --list/--recall-thread")
    p.add_argument("--recall-thread", metavar="TURN_ID", help="Reconstruct surrounding conversation thread")
    p.add_argument("--before", type=int, default=2, help="Turns before target in --recall-thread")
    p.add_argument("--after", type=int, default=2, help="Turns after target in --recall-thread")
    p.add_argument("--show-turn", metavar="TURN_ID", help="Show full text of a turn_id")
    p.add_argument("--stop", action="store_true", help="Run Stop-hook cleanup")
    p.add_argument("--hook-input", action="store_true", help="Read Stop-hook JSON from stdin for --stop")
    p.add_argument("--repair", action="store_true", help="Repair unindexed records and run FTS migrations")
    p.add_argument("--reembed", action="store_true", help="Re-embed all records with configured embed_model")
    p.add_argument("--hook-submit", action="store_true", help="PreInvocation hook handler (reads stdin JSON)")
    p.add_argument("--save-antigravity-turn", action="store_true", help="Stop hook reply saver (reads stdin JSON)")
    p.add_argument("--save-claude-turn", action="store_true", help="Compatibility alias for --save-antigravity-turn")
    p.add_argument("--run-server", action="store_true", help="Run resident FastAPI server")
    return p


def main(argv: list[str] | None = None) -> int:
    for _stream_name in ("stdin", "stdout", "stderr"):
        _s = getattr(sys, _stream_name, None)
        if _s is not None and hasattr(_s, "reconfigure"):
            try:
                _s.reconfigure(encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_preprocess_argv(raw_argv))

    if args.init:
        return cmd_init()
    if args.run_server:
        return cmd_run_server()
    if args.hook_submit:
        raw_bytes = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8", errors="replace")
        return cmd_hook_submit(raw_bytes.decode("utf-8", errors="replace"))
    if args.save_antigravity_turn or args.save_claude_turn:
        raw_bytes = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8", errors="replace")
        return cmd_save_antigravity_turn(raw_bytes.decode("utf-8", errors="replace"))
    if args.stop:
        return cmd_stop(hook_input=args.hook_input)
    if args.buffer is not None:
        return cmd_buffer(args.buffer, agent_id=args.agent_id)
    if args.search is not None:
        return cmd_search(args.search, since=args.since, until=args.until)
    if args.list:
        return cmd_list(since=args.since, until=args.until, fmt=args.format)
    if args.show_turn is not None:
        return cmd_show_turn(args.show_turn)
    if args.recall_thread is not None:
        return cmd_recall_thread(args.recall_thread, before_n=args.before, after_n=args.after, fmt=args.format)
    if args.repair:
        return cmd_repair()
    if args.reembed:
        return cmd_reembed()

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
