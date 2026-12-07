"""N3MemoryCore (N3MC) v1.9.5 — メイン CLI & 常駐 FastAPI サーバー (Antigravity Free Edition)."""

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

from contextlib import asynccontextmanager
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from uuid_extensions import uuid7

from . import __version__
from . import exclusion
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
    HOOKS_CONFIG_PATH,
    MEMORY_DIR,
    NOTICES_FILE,
    PID_FILE,
    SERVER_LOG,
    SERVER_START_FAILED,
    TURN_ID_FILE,
    claude_paths,
    python_cmd,
)

# --- 定数 ---

DEFAULT_CONFIG: Dict[str, Any] = {
    "owner_id": None,
    "local_id": None,
    "bind_host": "127.0.0.1",
    "server_port": 18527,
    "embed_model": "intfloat/multilingual-e5-base",
    "half_life_days": 90,
    "bm25_min_threshold": 0.1,
    "bm25_norm_scale": 8.0,
    "search_result_limit": 20,
    "min_score": 0.2,
    "search_query_max_chars": 2000,
    "vector_min_cos": 0.815,
    "cross_lang_cos_delta": 0.015,
    "vector_min_margin": 0.015,
    "hybrid_min_cos": 0.795,
    "hybrid_min_bm25": 7.0,
    "fts_only_min_bm25": 12.0,
    "fts_only_min_cos": 0.75,
    "relative_min_score_ratio": 0.6,
    "min_results": 3,
    "pair_top_n": 3,
    "pair_max_chars": 3000,
    "version_order_enabled": True,
    "version_sim_threshold": 0.92,
    "version_min_chars": 40,
    "reply_sim_rerank_enabled": False,
    "reply_sim_alpha": 0.3,
    "reply_sim_floor": 0.80,
    "reply_sim_span": 0.15,
    "weak_related_bonus": 0.025,
    "pair_dedupe_enabled": True,
    "fact_evidence_gate_enabled": True,
}

HEALTH_TIMEOUT = 5.0
SHUTDOWN_TIMEOUT = 5.0
POST_TIMEOUT = 30.0
SERVER_WAIT_SECONDS = 60.0
SERVER_START_COOLDOWN_SECONDS = 300.0
SERVER_LOG_MAX_BYTES = 1 * 1024 * 1024
AUDIT_LOG_MAX_BYTES = 50 * 1024 * 1024
TRANSCRIPT_MAX_BYTES = 5 * 1024 * 1024
HOOK_KEY = "n3memorycore-free-antigravity"
HOOK_TIMEOUT_SECONDS = 120
OURS = {
    "PreInvocation": ("n3mc-free-antigravity-hook", "n3memorycore_free_antigravity.n3mc_hook"),
    "Stop": ("n3mc-free-antigravity-stop-hook", "n3memorycore_free_antigravity.n3mc_stop_hook"),
}
SHELL_SPECIAL = frozenset(" \t'\"&|;<>()$`\\!#*?[]{}~")

_SYSTEM_PROMPT_PREFIXES = (
    "<task-notification>",
    "<agent-message from=",
    "<system-reminder>",
)

_BEHAVIOR_MD_MARKER = "<!-- n3mc-free-antigravity-behavior v3 -->"
_KNOWN_BEHAVIOR_MD_HASHES = {
    "ade0a59b94f59f9a",
    "34ed39efe5a3833d",
    "5af3c015c06c62c1",
}

_BEHAVIOR_MD_CONTENT = """<!-- n3mc-free-antigravity-behavior v3 -->
# N3MemoryCore Behavioral Guidelines

These guidelines apply to every Antigravity session in this project. They are
loaded automatically from `.agents/rules/` at session start.

## Fully Automatic Saving
All conversations are saved by hooks (PreInvocation + Stop). Do NOT call
`--buffer` manually. Every non-empty user message and Antigravity response is
recorded character-for-character; there is no length filter and no skip-pattern
filter. Make NO acknowledgement when a save succeeds — silence is correct.

## Recalled Memory Context
Every turn, the PreInvocation hook adds a `# Recalled Memory Context` block
to your context. Read `## Top matches` first; use
`## Previous matching Q-A exchanges` as supporting context. When several
versions of the same content appear, the one with the newest `saved` time is
the current one. If the block contains a `> ⚠️ N3MC notice:` line, tell the
user what it says.

## Weak Matches
Records under `## Possibly related (weak matches — may be unrelated)` did not
pass the relevance floors and are often unrelated. Use one only when it is
actually relevant to the question; if it is not, ignore it and do not mention
it.

## Active RAG
When prior context would help, run a search proactively. **Always invoke via
`python -m n3memorycore_free_antigravity.n3memory --search "<keywords>"`**, NOT the bare `n3mc-free-antigravity`
console script. Antigravity spawns a subprocess whose `PATH` does not
reliably include the Python `Scripts/` directory where the `n3mc-free-antigravity` entry-point
lives. `python -m` resolves through the Python interpreter (which is on `PATH`)
and is portable across venvs and platforms.

## Cut Exchanges
A Q-A exchange may end with a line like
`_(N more chunk(s) of this exchange omitted. Full text: ...)_`. If the omitted
part is needed for your answer, run the command shown there
(`python -m n3memorycore_free_antigravity.n3memory --show-turn <turn_id>`) and read the full
text before answering.

## Recall Acknowledgment
When recalled memory actually shapes your reply (you are recalling something
saved earlier), open the reply with a short acknowledgment in the user's
language — e.g. "Pulling this from earlier memory in this session." or
「前回の回答がメモリに保存されています。」 If no relevant memory was found,
or it did not influence your answer, do NOT announce anything.

## Fatal-Failure Warning
If a save fails physically, surface the warning prominently:
> ⚠️ Physical save failed. Current memories may be lost.
"""

# プロセス内状態
_PROCESS_SESSION_ID: str = str(uuid.uuid4())
_FOREIGN_SERVER_ROOT: Optional[str] = None
_QUICK_CHECK_DONE: bool = False
_SERVER_CONFIG: Dict[str, Any] = dict(DEFAULT_CONFIG)
_SERVER_CODE_VERSION: str = ""
_SERVER_LISTENING_PORT: int = DEFAULT_CONFIG["server_port"]
_ALLOW_TESTSERVER_HOST: bool = False


# --- ユーティリティ ---


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(p)))


def _atomic_write_bytes(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_n3mc_", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_text(path: str, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _append_audit_record(record: Dict[str, Any]) -> None:
    """audit.log へ 1 行追記する（ensure_ascii=True で単独サロゲートにも安全）。"""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(AUDIT_LOG)), exist_ok=True)
        line = json.dumps(record, ensure_ascii=True) + "\n"
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as exc:
        print(f"N3MC: failed to write audit.log: {exc}", file=sys.stderr)


# --- ロック付きファイル操作（notices.json / config.lock） ---


class _FileLock:
    def __init__(self, lock_path: str, timeout: float = 2.0, interval: float = 0.02, stale_age: float = 10.0):
        self.lock_path = lock_path
        self.timeout = timeout
        self.interval = interval
        self.stale_age = stale_age
        self.acquired = False

    def __enter__(self) -> bool:
        parent = os.path.dirname(os.path.abspath(self.lock_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                self.acquired = True
                return True
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(self.lock_path)
                    if age > self.stale_age:
                        os.unlink(self.lock_path)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    return False
                time.sleep(self.interval)
            except OSError:
                return False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.acquired:
            try:
                os.unlink(self.lock_path)
            except OSError:
                pass
            self.acquired = False


# --- 知らせ（notices.json） ---


def _read_notices_unlocked() -> Dict[str, Dict[str, Any]]:
    if not os.path.exists(NOTICES_FILE):
        return {}
    try:
        with open(NOTICES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _write_notices_unlocked(data: Dict[str, Dict[str, Any]]) -> None:
    try:
        _atomic_write_text(NOTICES_FILE, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    except Exception as exc:
        print(f"N3MC: failed to write notices.json: {exc}", file=sys.stderr)


def _notify(key: str, message: str) -> None:
    """人が対応すべき知らせを stderr・audit.log・notices.json に記録する。"""
    print(f"N3MC notice [{key}]: {message}", file=sys.stderr)
    lock_path = NOTICES_FILE + ".lock"
    audit_needed = False
    with _FileLock(lock_path, timeout=2.0, interval=0.02, stale_age=10.0):
        data = _read_notices_unlocked()
        existing = data.get(key)
        if existing and existing.get("message") == message:
            return
        data[key] = {"message": message, "last_shown": None}
        _write_notices_unlocked(data)
        audit_needed = True
    if audit_needed:
        _append_audit_record(
            {
                "ts": _utc_now_iso(),
                "hook": "notice",
                "key": key,
                "message": message,
            }
        )


def _clear_notice(key: str) -> None:
    """原因が解消された知らせを notices.json から削除する。"""
    if not os.path.exists(NOTICES_FILE):
        return
    lock_path = NOTICES_FILE + ".lock"
    with _FileLock(lock_path, timeout=2.0, interval=0.02, stale_age=10.0):
        data = _read_notices_unlocked()
        if key in data:
            del data[key]
            _write_notices_unlocked(data)


def _take_notices() -> List[str]:
    """1 日 1 回表示すべき知らせを取り出し、last_shown を更新する。"""
    if not os.path.exists(NOTICES_FILE):
        return []
    now = time.time()
    shown: List[str] = []
    lock_path = NOTICES_FILE + ".lock"
    with _FileLock(lock_path, timeout=2.0, interval=0.02, stale_age=10.0):
        data = _read_notices_unlocked()
        changed = False
        for key, entry in data.items():
            msg = entry.get("message")
            if not isinstance(msg, str) or not msg:
                continue
            raw_ts = entry.get("last_shown")
            last_shown: Optional[float] = None
            if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
                last_shown = float(raw_ts)
            if last_shown is None or (now - last_shown) >= 86400.0:
                shown.append(msg)
                entry["last_shown"] = now
                changed = True
        if changed:
            _write_notices_unlocked(data)
    return shown


# --- config.json の検証・読み込み・復旧 ---


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _config_value_ok(key: str, value: Any) -> bool:
    """§3.5 の型・範囲チェック。"""
    if key not in DEFAULT_CONFIG:
        return True
    default = DEFAULT_CONFIG[key]
    if default is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)

    if key == "server_port":
        return _is_strict_int(value) and 1 <= value <= 65535
    if key == "search_result_limit":
        return _is_strict_int(value) and 1 <= value <= 1365
    if key in ("pair_top_n", "pair_max_chars", "search_query_max_chars", "version_min_chars"):
        return _is_strict_int(value) and value >= 1
    if key == "min_results":
        return _is_strict_int(value) and value >= 0
    if key in ("half_life_days", "reply_sim_span", "bm25_norm_scale"):
        return _is_strict_number(value) and float(value) > 0.0
    if key in ("bm25_min_threshold", "hybrid_min_bm25", "fts_only_min_bm25"):
        return _is_strict_number(value) and float(value) >= 0.0
    if key in (
        "min_score",
        "vector_min_cos",
        "cross_lang_cos_delta",
        "vector_min_margin",
        "hybrid_min_cos",
        "fts_only_min_cos",
        "relative_min_score_ratio",
        "version_sim_threshold",
        "reply_sim_alpha",
        "reply_sim_floor",
        "weak_related_bonus",
    ):
        return _is_strict_number(value) and 0.0 <= float(value) <= 1.0
    return True


def _recover_ids_from_db() -> Tuple[Optional[str], Optional[str]]:
    """既存 DB の最頻出 owner_id / local_id を取得する。"""
    if not os.path.exists(DB_PATH):
        return (None, None)
    try:
        conn = sqlite3.connect(DB_PATH, timeout=2.0)
        try:
            owner = None
            local = None
            r1 = conn.execute(
                "SELECT owner_id FROM memories WHERE owner_id IS NOT NULL "
                "GROUP BY owner_id ORDER BY COUNT(*) DESC LIMIT 1"
            ).fetchone()
            if r1:
                owner = r1[0]
            try:
                r2 = conn.execute(
                    "SELECT local_id FROM memories WHERE local_id IS NOT NULL "
                    "GROUP BY local_id ORDER BY COUNT(*) DESC LIMIT 1"
                ).fetchone()
                if r2:
                    local = r2[0]
            except sqlite3.OperationalError:
                pass
            return (owner, local)
        finally:
            conn.close()
    except Exception:
        return (None, None)


def _read_config_file() -> Tuple[Optional[bytes], Optional[Dict[str, Any]], Optional[str]]:
    """config.json を読む。作成直後（mtime 2秒以内）の空ファイルは最大20回リトライする。
    戻り値: (raw_bytes, parsed_dict_or_None, error_reason_or_None)
    """
    if not os.path.exists(CONFIG_FILE):
        return (None, None, None)

    attempts = 1
    try:
        if (time.time() - os.path.getmtime(CONFIG_FILE)) <= 2.0:
            attempts = 20
    except OSError:
        attempts = 1

    last_bytes: Optional[bytes] = None
    last_err: Optional[str] = None
    for i in range(attempts):
        try:
            with open(CONFIG_FILE, "rb") as f:
                raw = f.read()
            last_bytes = raw
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                return (raw, None, "the top level is not a JSON object")
            return (raw, parsed, None)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if i + 1 < attempts:
                time.sleep(0.05)
                continue
    return (last_bytes, None, last_err or "unknown error")


def _load_config_with_bytes() -> Tuple[Dict[str, Any], bytes]:
    """config.json を読み込み・補完し、(有効設定辞書, code_version 用の設定バイト列) を返す。"""
    os.makedirs(HOME_DIR, exist_ok=True)
    os.makedirs(MEMORY_DIR, exist_ok=True)

    # ファイルが存在しない場合は排他作成
    if not os.path.exists(CONFIG_FILE):
        db_owner, db_local = _recover_ids_from_db()
        init_cfg = dict(DEFAULT_CONFIG)
        init_cfg["owner_id"] = db_owner or str(uuid.uuid4())
        init_cfg["local_id"] = db_local or str(uuid.uuid4())
        payload_bytes = (json.dumps(init_cfg, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        try:
            with open(CONFIG_FILE, "xb") as f:
                f.write(payload_bytes)
                f.flush()
                os.fsync(f.fileno())
            _clear_notice("config_unreadable")
            _clear_notice("config_type")
            return (init_cfg, payload_bytes)
        except FileExistsError:
            pass
        except Exception as exc:
            _notify(
                "config_unreadable",
                f"{CONFIG_FILE} cannot be read ({type(exc).__name__}: {exc}). "
                "N3MC runs with default settings and did not change the file. "
                "Fix the file; the notice disappears once it can be read.",
            )
            return (init_cfg, b"")

    raw_bytes, parsed, err = _read_config_file()
    if err is not None or parsed is None:
        _notify(
            "config_unreadable",
            f"{CONFIG_FILE} cannot be read ({err}). "
            "N3MC runs with default settings and did not change the file. "
            "Fix the file; the notice disappears once it can be read.",
        )
        db_owner, db_local = _recover_ids_from_db()
        fallback = dict(DEFAULT_CONFIG)
        fallback["owner_id"] = db_owner or str(uuid.uuid4())
        fallback["local_id"] = db_local or str(uuid.uuid4())
        return (fallback, raw_bytes or b"")

    _clear_notice("config_unreadable")

    # owner_id / local_id または既定キーが不足している場合は補完する
    missing_ids = not parsed.get("owner_id") or not parsed.get("local_id")
    missing_defaults = any(k not in parsed for k in DEFAULT_CONFIG if k not in ("owner_id", "local_id"))

    if missing_ids or missing_defaults:
        lock_path = os.path.join(MEMORY_DIR, "config.lock")
        with _FileLock(lock_path, timeout=10.0, interval=0.05, stale_age=10.0):
            # ロック内で読み直し
            r_bytes2, parsed2, err2 = _read_config_file()
            if err2 is None and parsed2 is not None:
                parsed = parsed2
                raw_bytes = r_bytes2
            need_write = False
            if not parsed.get("owner_id") or not parsed.get("local_id"):
                db_owner, db_local = _recover_ids_from_db()
                if not parsed.get("owner_id"):
                    parsed["owner_id"] = db_owner or str(uuid.uuid4())
                    need_write = True
                if not parsed.get("local_id"):
                    parsed["local_id"] = db_local or str(uuid.uuid4())
                    need_write = True
            for k, v in DEFAULT_CONFIG.items():
                if k not in parsed:
                    parsed[k] = v
                    need_write = True
            if need_write:
                new_bytes = (json.dumps(parsed, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                try:
                    _atomic_write_bytes(CONFIG_FILE, new_bytes)
                    raw_bytes = new_bytes
                except Exception as exc:
                    print(f"N3MC: failed to update config.json: {exc}", file=sys.stderr)

    # 型・範囲の検証（不正なキーだけ既定値を使い、ファイルは書き換えない）
    effective: Dict[str, Any] = dict(DEFAULT_CONFIG)
    bad_keys: List[str] = []
    for k, v in parsed.items():
        if k in DEFAULT_CONFIG:
            if _config_value_ok(k, v):
                effective[k] = v
            else:
                bad_keys.append(k)
        else:
            effective[k] = v

    if bad_keys:
        keys_str = ", ".join(sorted(bad_keys))
        _notify(
            "config_type",
            f"{CONFIG_FILE}: these settings have a wrong type or a value out of range "
            f"and were ignored (the defaults are used): {keys_str}. Write numbers without quotes.",
        )
    else:
        _clear_notice("config_type")

    return (effective, raw_bytes or b"")


def _load_config() -> Dict[str, Any]:
    cfg, _ = _load_config_with_bytes()
    return cfg


def _is_connect_mode(cfg: Dict[str, Any]) -> bool:
    port = cfg.get("connect_server_port")
    root = cfg.get("connect_server_root")
    return _is_strict_int(port) and 1 <= port <= 65535 and isinstance(root, str) and bool(root.strip())


# --- code_version 計算 ---


def compute_code_version(config_bytes: Optional[bytes] = None) -> str:
    """パッケージ全 .py と config.json から 16 桁の SHA-256 ハッシュを算出する。"""
    h = hashlib.sha256()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    py_files: List[Tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, pkg_dir).replace("\\", "/")
                py_files.append((rel, full))
    py_files.sort(key=lambda x: x[0])
    for rel, full in py_files:
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        try:
            with open(full, "rb") as f:
                h.update(f.read())
        except OSError:
            pass
        h.update(b"\x00")

    if config_bytes is None:
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "rb") as f:
                    config_bytes = f.read()
            except OSError:
                config_bytes = b""
        else:
            config_bytes = b""

    try:
        parsed_cfg = json.loads(config_bytes.decode("utf-8"))
        norm_cfg = json.dumps(parsed_cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
        h.update(norm_cfg)
    except Exception:
        h.update(config_bytes)

    return h.hexdigest()[:16]


# --- DB 破損検出・退避（§3.5） ---


def _is_corruption_error(exc: BaseException) -> bool:
    if isinstance(exc, sqlite3.OperationalError):
        return False
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    msg = str(exc).lower()
    return "file is not a database" in msg or "malformed" in msg


def _quarantine_pending_path() -> str:
    return DB_PATH + ".quarantine-pending"


def _sidecar_paths(base_db: str) -> Tuple[str, str]:
    return (base_db + "-wal", base_db + "-shm")


def _hold_path(sidecar: str) -> str:
    return sidecar + ".n3mc-hold"


def _create_sidecar_holds() -> None:
    """DB を開く前に -wal / -shm の控え (.n3mc-hold) を作成する。既存なら触らない。"""
    for sc in _sidecar_paths(DB_PATH):
        if not os.path.exists(sc):
            continue
        hold = _hold_path(sc)
        if os.path.exists(hold):
            continue
        try:
            os.link(sc, hold)
        except FileExistsError:
            continue
        except OSError:
            # ハードリンク不可時は通常 open() で一時ファイルに写し os.replace（shutil.copy2 禁止）
            try:
                parent = os.path.dirname(os.path.abspath(hold))
                fd, tmp = tempfile.mkstemp(prefix=".tmp_hold_", dir=parent)
                try:
                    with open(sc, "rb") as src, os.fdopen(fd, "wb") as dst:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            dst.write(chunk)
                    if not os.path.exists(hold):
                        os.replace(tmp, hold)
                    else:
                        os.unlink(tmp)
                except Exception:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
            except OSError:
                pass


def _cleanup_sidecar_holds() -> None:
    """pending が無いときだけ .n3mc-hold ファイルを削除する。"""
    if os.path.exists(_quarantine_pending_path()):
        return
    for sc in _sidecar_paths(DB_PATH):
        hold = _hold_path(sc)
        if os.path.exists(hold):
            try:
                os.unlink(hold)
            except OSError:
                pass


def _unique_corrupt_backup_path() -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    base = f"{DB_PATH}.corrupt-{ts}"
    cand = f"{base}.bak"
    n = 2
    while os.path.exists(cand):
        cand = f"{base}-{n}.bak"
        n += 1
    return cand


def _move_sidecars_to_backup(backup_path: str) -> None:
    """-wal / -shm（またはその控え）を backup_path の隣へ移動する。失敗時は通知して送出。"""
    for suffix in ("-wal", "-shm"):
        sc = DB_PATH + suffix
        hold = _hold_path(sc)
        dst = backup_path + suffix
        src = sc if os.path.exists(sc) else (hold if os.path.exists(hold) else None)
        if src is None:
            continue
        try:
            os.replace(src, dst)
        except OSError as exc:
            _notify(
                "db_quarantine_incomplete",
                f"Could not move {src} to {dst} ({type(exc).__name__}: {exc}). "
                f"The DB quarantine for {backup_path} is incomplete; close other programs holding the DB.",
            )
            raise
        # 両方あった場合、残った控えを消す
        if src == sc and os.path.exists(hold):
            try:
                os.unlink(hold)
            except OSError:
                pass


def _finish_pending_quarantine() -> None:
    """未完了の退避があれば完了させる。まだ移せない場合は例外を送出。"""
    pending_file = _quarantine_pending_path()
    if not os.path.exists(pending_file):
        return
    try:
        with open(pending_file, "r", encoding="utf-8") as f:
            info = json.load(f)
        backup_path = info.get("backup", "")
    except Exception:
        backup_path = ""

    if backup_path:
        _move_sidecars_to_backup(backup_path)
    try:
        os.unlink(pending_file)
    except OSError:
        pass
    _cleanup_sidecar_holds()
    _clear_notice("db_quarantine_incomplete")
    if backup_path:
        _notify(
            "db_corrupt",
            f"The memory DB failed its integrity check and was set aside as {backup_path}. "
            f"A new empty DB is in use. To recover records: sqlite3 {backup_path} .recover | sqlite3 recovered.db",
        )


def _quarantine_corrupt_db() -> str:
    """破損 DB とサイドカーを退避し、新しい空 DB の準備を整える。"""
    backup_path = _unique_corrupt_backup_path()
    pending_file = _quarantine_pending_path()
    _atomic_write_text(pending_file, json.dumps({"backup": backup_path}, ensure_ascii=False))
    try:
        if os.path.exists(DB_PATH):
            os.replace(DB_PATH, backup_path)
    except OSError:
        try:
            os.unlink(pending_file)
        except OSError:
            pass
        raise

    _move_sidecars_to_backup(backup_path)
    try:
        os.unlink(pending_file)
    except OSError:
        pass
    _cleanup_sidecar_holds()
    _clear_notice("db_quarantine_incomplete")
    _notify(
        "db_corrupt",
        f"The memory DB failed its integrity check and was set aside as {backup_path}. "
        f"A new empty DB is in use. To recover records: sqlite3 {backup_path} .recover | sqlite3 recovered.db",
    )
    return backup_path


def _connect_checked(pragma: Optional[str] = None) -> sqlite3.Connection:
    """DB を開き、必要なら PRAGMA integrity_check / quick_check を実行。破損時は退避して再作成する。"""
    os.makedirs(MEMORY_DIR, exist_ok=True)
    _finish_pending_quarantine()
    _create_sidecar_holds()

    conn: Optional[sqlite3.Connection] = None
    corrupt = False
    try:
        conn = get_connection(DB_PATH)
        if pragma:
            rows = conn.execute(f"PRAGMA {pragma};").fetchall()
            if not rows or str(rows[0][0]).lower() != "ok":
                corrupt = True
    except Exception as exc:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            conn = None
        if _is_corruption_error(exc):
            corrupt = True
        else:
            raise

    if corrupt:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _quarantine_corrupt_db()
        conn = get_connection(DB_PATH)
        init_db(conn)
        return conn

    assert conn is not None
    _cleanup_sidecar_holds()
    init_db(conn)
    return conn


# --- HTTP クライアント（プロキシ迂回・Origin なし） ---


def _open_no_proxy(req: urllib.request.Request, timeout: float) -> Tuple[int, bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return (resp.status, resp.read())


def _get(port: int, path: str, timeout: float = HEALTH_TIMEOUT) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, method="GET")
    req.add_header("Host", f"127.0.0.1:{port}")
    status, body = _open_no_proxy(req, timeout=timeout)
    if status < 200 or status >= 300:
        raise RuntimeError(f"HTTP {status}")
    return json.loads(body.decode("utf-8"))


def _post(port: int, path: str, payload: Dict[str, Any], timeout: float = POST_TIMEOUT) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Host", f"127.0.0.1:{port}")
    status, body = _open_no_proxy(req, timeout=timeout)
    if status < 200 or status >= 300:
        raise RuntimeError(f"HTTP {status}")
    return json.loads(body.decode("utf-8"))


def _get_health(port: int, timeout: float = HEALTH_TIMEOUT) -> Optional[Dict[str, Any]]:
    try:
        data = _get(port, "/health", timeout=timeout)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _request_shutdown(port: int, root: str) -> bool:
    try:
        res = _post(port, "/shutdown", {"root": root}, timeout=SHUTDOWN_TIMEOUT)
        return isinstance(res, dict) and res.get("status") == "ok"
    except Exception:
        return False


# --- サーバー判定・プロセス検証・起動・停止 ---


def _health_decision(health: Optional[Dict[str, Any]], expected_code_version: Optional[str] = None) -> str:
    """/health 応答から 'ok' / 'stale' / 'foreign' / 'legacy' / 'none' を返す。"""
    if health is None:
        return "none"
    root = health.get("root")
    if not root:
        return "legacy"
    if _norm_path(str(root)) != _norm_path(HOME_DIR):
        return "foreign"
    expected = expected_code_version if expected_code_version is not None else compute_code_version()
    if health.get("code_version") == expected:
        return "ok"
    return "stale"


def _is_own_server_process(pid: int) -> bool:
    """psutil により PID がこの HOME_DIR の N3MC サーバーか確認する。"""
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return False
        cmdline = proc.cmdline()
        if not cmdline:
            return False
        cmd_joined = " ".join(cmdline)
        if "n3memorycore_free_antigravity.n3memory" not in cmd_joined or "--run-server" not in cmdline:
            return False
        env = proc.environ()
        env_home = env.get("N3MC_FREE_ANTIGRAVITY_HOME")
        if env_home:
            proc_root = _norm_path(env_home)
        else:
            proc_root = _norm_path(os.path.join("~", ".n3mc-free-antigravity"))
        return proc_root == _norm_path(HOME_DIR)
    except Exception:
        return False


def _find_listening_pid(port: int) -> Optional[int]:
    try:
        import psutil
    except ImportError:
        return None
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port and conn.pid:
                return int(conn.pid)
    except Exception:
        pass
    return None


def _find_listening_ports_of_pid(pid: int) -> List[int]:
    try:
        import psutil
    except ImportError:
        return []
    ports: List[int] = []
    try:
        proc = psutil.Process(pid)
        for conn in proc.net_connections(kind="inet"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr:
                ports.append(int(conn.laddr.port))
    except Exception:
        pass
    return ports


def _remove_pid_if_matches(target_pid: Optional[int]) -> None:
    if not os.path.exists(PID_FILE):
        return
    if target_pid is None:
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        return
    try:
        with open(PID_FILE, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        if txt == str(target_pid):
            os.unlink(PID_FILE)
    except OSError:
        pass


def _wait_port_free(port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _get_health(port, timeout=1.0) is None:
            return True
        time.sleep(0.3)
    return _get_health(port, timeout=1.0) is None


def _stop_stale_server(port: int, health: Optional[Dict[str, Any]]) -> bool:
    """古い自サーバーを停止する。成功で True、止められなければ False。"""
    pid = health.get("pid") if isinstance(health, dict) else None
    has_root = bool(health.get("root")) if isinstance(health, dict) else False

    if has_root:
        if _request_shutdown(port, HOME_DIR):
            if _wait_port_free(port, timeout=15.0):
                if isinstance(pid, int):
                    _remove_pid_if_matches(pid)
                return True
        return False

    # v1.3.x 以前の legacy サーバー: psutil で確認できたときだけ終了
    if not isinstance(pid, int):
        pid = _find_listening_pid(port)
    if pid is None or not _is_own_server_process(pid):
        return False

    try:
        import psutil

        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except psutil.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        _remove_pid_if_matches(pid)
        return _wait_port_free(port, timeout=5.0)
    except Exception:
        return False


def _server_cwd() -> str:
    """サーバーの作業フォルダ。ソースチェックアウトのその場実行時のみそのフォルダ、それ以外は HOME_DIR。"""
    try:
        cwd = os.path.normcase(os.path.abspath(os.getcwd()))
        pkg_parent = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if pkg_parent == cwd:
            return os.path.abspath(os.getcwd())
    except Exception:
        pass
    os.makedirs(HOME_DIR, exist_ok=True)
    return HOME_DIR


def _is_pid_file_starting() -> Tuple[bool, Optional[int]]:
    """PID ファイルが起動中の自サーバーを示しているかを返す (is_starting, pid)。"""
    if not os.path.exists(PID_FILE):
        return (False, None)
    try:
        mtime = os.path.getmtime(PID_FILE)
        age = time.time() - mtime
    except OSError:
        return (False, None)

    try:
        with open(PID_FILE, "r", encoding="utf-8") as f:
            txt = f.read().strip()
    except OSError:
        return (age < SERVER_WAIT_SECONDS, None)

    if not txt:
        # 予約から書き込みまでの空ファイルは 60 秒未満なら起動中扱い
        return (age < SERVER_WAIT_SECONDS, None)

    try:
        pid = int(txt)
    except ValueError:
        return (age < SERVER_WAIT_SECONDS, None)

    try:
        import psutil  # noqa: F401
    except ImportError:
        return (age < SERVER_WAIT_SECONDS, pid)

    if _is_own_server_process(pid):
        return (True, pid)
    return (False, pid)


def _wait_for_starting(port: int, pid: Optional[int]) -> bool:
    """起動中の自サーバーが /health に応答するまで時計ベースで最大 60 秒待つ。"""
    global _FOREIGN_SERVER_ROOT
    # まず別ポートで待ち受けていないか確認（server_port 変更時）
    if pid is not None:
        other_ports = [p for p in _find_listening_ports_of_pid(pid) if p != port]
        for op in other_ports:
            h = _get_health(op, timeout=HEALTH_TIMEOUT)
            if h and h.get("root") and _norm_path(str(h["root"])) == _norm_path(HOME_DIR):
                _request_shutdown(op, HOME_DIR)
                _wait_port_free(op, timeout=15.0)
                _remove_pid_if_matches(pid)
                return False  # 呼び出し元が新ポートで起動する

    deadline = time.monotonic() + SERVER_WAIT_SECONDS
    for _ in range(120):
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        h = _get_health(port, timeout=min(HEALTH_TIMEOUT, rem))
        if h is not None:
            dec = _health_decision(h)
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
                froot = h.get("root") or "(unknown: the server did not report its folder)"
                _FOREIGN_SERVER_ROOT = str(froot)
                _notify(
                    "port_conflict",
                    f"Port {port} is used by the N3MC server of another folder ({froot}). "
                    f"Memories of this folder ({HOME_DIR}) are saved directly and not searched until the port is free. "
                    "Give each N3MC folder its own server_port in its config.json.",
                )
                return False
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.5, rem))
    return False


def _start_server(port: int) -> bool:
    """PID ファイルを排他予約して常駐サーバーをバックグラウンド起動し、応答を待つ。"""
    global _FOREIGN_SERVER_ROOT
    os.makedirs(MEMORY_DIR, exist_ok=True)

    # 失敗クールダウン（5 分未満）
    if os.path.exists(SERVER_START_FAILED):
        try:
            age = time.time() - os.path.getmtime(SERVER_START_FAILED)
            if age < SERVER_START_COOLDOWN_SECONDS:
                return False
        except OSError:
            pass

    # 0. PID ファイル排他予約
    try:
        with open(PID_FILE, "x", encoding="utf-8"):
            pass
    except FileExistsError:
        is_starting, pid = _is_pid_file_starting()
        if is_starting:
            return _wait_for_starting(port, pid)
        return False
    except OSError as exc:
        print(f"N3MC: failed to reserve PID file: {exc}", file=sys.stderr)
        return False

    # server.log が 1 MB 超なら切り詰め
    try:
        if os.path.exists(SERVER_LOG) and os.path.getsize(SERVER_LOG) > SERVER_LOG_MAX_BYTES:
            with open(SERVER_LOG, "wb"):
                pass
    except OSError:
        pass

    env = dict(os.environ)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = os.path.abspath(HOME_DIR)

    kwargs: Dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True

    log_file = None
    try:
        log_file = open(SERVER_LOG, "ab")
        proc = subprocess.Popen(
            [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--run-server"],
            stderr=log_file,
            stdout=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            cwd=_server_cwd(),
            env=env,
            **kwargs,
        )
    except Exception as exc:
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
        print(f"N3MC: failed to start memory server: {exc}", file=sys.stderr)
        return False
    finally:
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

    # 予約したプロセスが子 PID を書く
    try:
        _atomic_write_text(PID_FILE, str(proc.pid))
    except OSError:
        pass

    deadline = time.monotonic() + SERVER_WAIT_SECONDS
    for _ in range(120):
        rc = proc.poll()
        if rc is not None:
            _remove_pid_if_matches(proc.pid)
            try:
                _atomic_write_text(SERVER_START_FAILED, _utc_now_iso())
            except OSError:
                pass
            _notify(
                "server_start_failed",
                f"The N3MC memory server could not start (exit code {rc}). "
                f"See {SERVER_LOG} for the reason.",
            )
            return False

        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        h = _get_health(port, timeout=min(HEALTH_TIMEOUT, rem))
        if h is not None:
            dec = _health_decision(h)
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
            froot = h.get("root") or "(unknown: the server did not report its folder)"
            _FOREIGN_SERVER_ROOT = str(froot)
            _notify(
                "port_conflict",
                f"Port {port} is used by the N3MC server of another folder ({froot}). "
                f"Memories of this folder ({HOME_DIR}) are saved directly and not searched until the port is free. "
                "Give each N3MC folder its own server_port in its config.json.",
            )
            return False

        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.5, rem))

    # 60 秒経過しても生存中 → まだ起動中（モデルダウンロード等）
    return False


def ensure_server(cfg: Optional[Dict[str, Any]] = None) -> bool:
    """常駐サーバーが利用可能であることを保証する。接続モード時は相手を確認のみ。"""
    global _FOREIGN_SERVER_ROOT
    _FOREIGN_SERVER_ROOT = None
    if cfg is None:
        cfg = _load_config()

    # 接続モード（§3.7）
    if _is_connect_mode(cfg):
        c_port = int(cfg["connect_server_port"])
        c_root = str(cfg["connect_server_root"])
        h = _get_health(c_port, timeout=HEALTH_TIMEOUT)
        if h is not None and h.get("root") and _norm_path(str(h["root"])) == _norm_path(c_root):
            _clear_notice("connect_server_unavailable")
            return True
        _notify(
            "connect_server_unavailable",
            "Connected N3MC server is not reachable.",
        )
        return False

    port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    health = _get_health(port, timeout=HEALTH_TIMEOUT)
    dec = _health_decision(health)

    if dec == "ok":
        _clear_notice("stale_server")
        _clear_notice("port_conflict")
        _clear_notice("server_start_failed")
        if os.path.exists(SERVER_START_FAILED):
            try:
                os.unlink(SERVER_START_FAILED)
            except OSError:
                pass
        return True

    if dec == "stale":
        if _stop_stale_server(port, health):
            return _start_server(port)
        # 止められなかったと決める前に /health を再確認
        h2 = _get_health(port, timeout=HEALTH_TIMEOUT)
        dec2 = _health_decision(h2)
        if dec2 == "ok":
            _clear_notice("stale_server")
            return True
        if dec2 == "none":
            return _start_server(port)
        _notify(
            "stale_server",
            "The old N3MC server could not be stopped. Another N3MC folder may be using the same server_port. "
            "Check server_port in each folder's config.json and restart the server manually.",
        )
        # 同じ root の自サーバーなので使い続ける
        return dec2 == "stale"

    if dec == "foreign":
        froot = health.get("root") if isinstance(health, dict) else "(unknown)"
        _FOREIGN_SERVER_ROOT = str(froot)
        _notify(
            "port_conflict",
            f"Port {port} is used by the N3MC server of another folder ({froot}). "
            f"Memories of this folder ({HOME_DIR}) are saved directly and not searched until the port is free. "
            "Give each N3MC folder its own server_port in its config.json.",
        )
        return False

    if dec == "legacy":
        if _stop_stale_server(port, health):
            return _start_server(port)
        froot = "(unknown: the server did not report its folder)"
        _FOREIGN_SERVER_ROOT = froot
        _notify(
            "port_conflict",
            f"Port {port} is used by the N3MC server of another folder ({froot}). "
            f"Memories of this folder ({HOME_DIR}) are saved directly and not searched until the port is free. "
            "Give each N3MC folder its own server_port in its config.json.",
        )
        return False

    # dec == "none": PID ファイルを確認
    is_starting, pid = _is_pid_file_starting()
    if is_starting:
        ok = _wait_for_starting(port, pid)
        if ok:
            return True
        # 別ポートの自サーバーを止めた直後なら PID ファイルは消えているので起動へ
        if not os.path.exists(PID_FILE):
            return _start_server(port)
        return False

    # 死んだ・別プロセスの PID ファイルは消して起動
    if os.path.exists(PID_FILE):
        try:
            os.unlink(PID_FILE)
        except OSError:
            pass
    return _start_server(port)


# --- 時間境界の解析（§3.6） ---


def _parse_time_bound(raw: Optional[str], *, is_until: bool = False, flag_name: str = "--since") -> Optional[str]:
    """日付・ISO 8601 日時を UTC の ISO 8601 文字列に正規化する。不正時は ValueError。"""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        raise ValueError(f"{flag_name}: cannot read {raw!r} (use 2026-11-13 or 2026-11-13T09:00)")

    # 日付のみ (YYYY-MM-DD)
    date_only = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s))
    try:
        if date_only:
            d = datetime.date.fromisoformat(s)
            t = datetime.time(23, 59, 59, 999999) if is_until else datetime.time(0, 0, 0, 0)
            dt = datetime.datetime.combine(d, t)
        else:
            norm = s
            if norm.endswith("Z") or norm.endswith("z"):
                norm = norm[:-1] + "+00:00"
            dt = datetime.datetime.fromisoformat(norm)
    except Exception:
        raise ValueError(f"{flag_name}: cannot read {raw!r} (use 2026-11-13 or 2026-11-13T09:00)")

    if dt.tzinfo is not None:
        try:
            utc_dt = dt.astimezone(datetime.timezone.utc)
        except (OSError, OverflowError, ValueError):
            utc_dt = (
                datetime.datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=datetime.timezone.utc)
                if dt.year >= 5000
                else datetime.datetime(1, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
            )
        return utc_dt.isoformat()

    # オフセットなし → ローカルタイムゾーンで読んで UTC へ（Windows の範囲外 OSError 時は UTC 扱い）
    try:
        local_dt = dt.astimezone()
        utc_dt = local_dt.astimezone(datetime.timezone.utc)
        return utc_dt.isoformat()
    except (OSError, OverflowError, ValueError):
        return dt.replace(tzinfo=datetime.timezone.utc).isoformat()


# --- FastAPI アプリケーション ---


class BufferRequest(BaseModel):
    content: str
    agent_name: Optional[str] = None
    local_id: Optional[str] = None
    session_id: Optional[str] = None
    turn_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    since: Optional[str] = None
    until: Optional[str] = None


class RepairRequest(BaseModel):
    max_records: Optional[int] = None


class ShutdownRequest(BaseModel):
    root: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _SERVER_CONFIG, _SERVER_CODE_VERSION, _SERVER_LISTENING_PORT
    cfg, cfg_bytes = _load_config_with_bytes()
    _SERVER_CONFIG = cfg
    _SERVER_CODE_VERSION = compute_code_version(cfg_bytes)
    _SERVER_LISTENING_PORT = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    set_embed_model(str(cfg.get("embed_model", DEFAULT_CONFIG["embed_model"])))

    # 起動時 DB 整合性チェック
    conn = _connect_checked("integrity_check")
    conn.close()

    # モデルプリロード
    try:
        processor.get_model(str(cfg.get("embed_model", DEFAULT_CONFIG["embed_model"])))
    except Exception as exc:
        print(f"N3MC: preload model failed (will degrade until available): {exc}", file=sys.stderr)

    yield


app = FastAPI(title="N3MemoryCore Free (Antigravity)", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def _host_and_origin_guard(request: Request, call_next: Any):
    # Origin ヘッダーがあれば値に関係なく（null 含む）403
    if "origin" in request.headers:
        return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
    host = (request.headers.get("host") or "").strip().lower()
    allowed = {
        f"127.0.0.1:{_SERVER_LISTENING_PORT}",
        f"localhost:{_SERVER_LISTENING_PORT}",
    }
    if _ALLOW_TESTSERVER_HOST:
        allowed.add("testserver")
    if host not in allowed:
        return JSONResponse(status_code=403, content={"detail": "Forbidden host"})
    return await call_next(request)


@app.get("/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "root": os.path.abspath(HOME_DIR),
        "code_version": _SERVER_CODE_VERSION or compute_code_version(),
        "pid": os.getpid(),
    }


@app.post("/buffer")
def api_buffer(req: BufferRequest) -> Dict[str, Any]:
    cfg = _SERVER_CONFIG
    cleaned = purify_text(req.content or "").strip()
    if not cleaned:
        return {"status": "skipped", "count": 0, "reason": "empty"}

    conn = _connect_checked(None)
    try:
        if check_exact_duplicate(conn, cleaned, turn_id=req.turn_id):
            return {"status": "skipped", "count": 0, "reason": "exact_duplicate"}

        embedding: Optional[List[float]] = None
        try:
            embedding = embed_passage(cleaned)
        except Exception as exc:
            print(f"N3MC: embed_passage failed in /buffer (saving without vector): {exc}", file=sys.stderr)

        before = count_memories(conn)
        rid = str(uuid7())
        ts = _utc_now_iso()
        owner_id = str(cfg.get("owner_id") or "")
        local_id = req.local_id or cfg.get("local_id")
        sess_id = req.session_id or _PROCESS_SESSION_ID

        rowid = insert_memory_once(
            conn,
            rid,
            cleaned,
            ts,
            owner_id,
            embedding=embedding,
            local_id=local_id,
            agent_name=req.agent_name,
            session_id=sess_id,
            turn_id=req.turn_id,
        )
        if rowid is None:
            return {"status": "skipped", "count": 0, "reason": "exact_duplicate"}

        after = count_memories(conn)
        if after <= before:
            return {"status": "error", "message": "record count did not change after INSERT"}
        return {"status": "ok", "count": 1}
    finally:
        conn.close()


@app.post("/search")
def api_search(req: SearchRequest) -> Dict[str, Any]:
    try:
        since_utc = _parse_time_bound(req.since, is_until=False, flag_name="--since")
        until_utc = _parse_time_bound(req.until, is_until=True, flag_name="--until")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if since_utc and until_utc and since_utc > until_utc:
        raise HTTPException(status_code=400, detail="--since is later than --until")

    cfg = _SERVER_CONFIG
    query = sanitize_surrogates(req.query or "")
    sess_id = req.session_id or _PROCESS_SESSION_ID
    conn = _connect_checked(None)
    try:
        return hybrid_search(conn, query, cfg, session_id=sess_id, since=since_utc, until=until_utc)
    finally:
        conn.close()


def _check_and_record_embed_meta(conn: sqlite3.Connection, cfg: Dict[str, Any]) -> None:
    configured = str(cfg.get("embed_model", DEFAULT_CONFIG["embed_model"]))
    recorded = get_meta(conn, "embed_model")
    dim = vec_table_dim(conn)
    if recorded is None:
        vec_cnt = conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
        chosen = configured
        if vec_cnt > 0:
            legacy_file = os.path.join(MEMORY_DIR, "vec_model.txt")
            if os.path.exists(legacy_file):
                try:
                    with open(legacy_file, "r", encoding="utf-8") as f:
                        txt = f.read().strip()
                    if txt:
                        chosen = txt
                except OSError:
                    pass
        set_meta(conn, "embed_model", chosen, commit=False)
        if dim is not None:
            set_meta(conn, "embed_dim", str(dim), commit=False)
        set_meta(conn, "embed_model_at", _utc_now_iso(), commit=True)
        recorded = chosen
    elif get_meta(conn, "embed_dim") is None and dim is not None:
        set_meta(conn, "embed_dim", str(dim), commit=True)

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


@app.post("/repair")
def api_repair(req: Optional[RepairRequest] = None) -> Dict[str, Any]:
    cfg = _SERVER_CONFIG
    max_records = req.max_records if (req is not None and req.max_records is not None) else None
    remaining = max_records if max_records is not None else None
    changed_count = 0

    conn = _connect_checked(None)
    try:
        _check_and_record_embed_meta(conn, cfg)

        def _batch_limit() -> int:
            if remaining is None:
                return 200
            return min(200, remaining)

        # 1. FTS 句読点クリーニング（一度きり・キーセット方式）
        if get_meta(conn, "fts_punct_cleaned") != "1":
            cursor_str = get_meta(conn, "fts_punct_cursor")
            last_rowid = int(cursor_str) if (cursor_str and cursor_str.isdigit()) else 0
            while remaining is None or remaining > 0:
                lim = _batch_limit()
                if lim <= 0:
                    break
                rows = conn.execute(
                    """
                    SELECT m.rowid, m.content, mf.content AS fts_content
                    FROM memories AS m
                    LEFT JOIN memories_fts AS mf ON mf.rowid = m.rowid
                    WHERE m.rowid > ?
                    ORDER BY m.rowid ASC
                    LIMIT ?
                    """,
                    (last_rowid, lim),
                ).fetchall()
                if not rows:
                    set_meta(conn, "fts_punct_cleaned", "1", commit=False)
                    delete_meta(conn, "fts_punct_cursor", commit=True)
                    break
                if remaining is not None:
                    remaining -= len(rows)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    for r in rows:
                        rowid = int(r["rowid"])
                        last_rowid = rowid
                        fts_c = r["fts_content"]
                        if fts_c is not None and _FTS_PUNCT_RE.search(fts_c):
                            cleaned = strip_fts_punctuation(fts_index_text(r["content"]))
                            conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (rowid,))
                            conn.execute(
                                "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                                (rowid, cleaned),
                            )
                            changed_count += 1
                    set_meta(conn, "fts_punct_cursor", str(last_rowid), commit=False)
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    raise HTTPException(
                        status_code=500,
                        detail=f"repair stopped after {changed_count} record(s): {exc}",
                    )

        # 2. FTS テキストルール再構築（FTS_TEXT_RULES）
        if (remaining is None or remaining > 0) and get_meta(conn, "fts_text_rules") != FTS_TEXT_RULES:
            cursor_str = get_meta(conn, "fts_text_cursor")
            last_rowid = int(cursor_str) if (cursor_str and cursor_str.isdigit()) else 0
            while remaining is None or remaining > 0:
                lim = _batch_limit()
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
                if remaining is not None:
                    remaining -= len(rows)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    for r in rows:
                        rowid = int(r["rowid"])
                        last_rowid = rowid
                        idx_txt = fts_index_text(r["content"])
                        conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (rowid,))
                        conn.execute(
                            "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                            (rowid, strip_fts_punctuation(idx_txt)),
                        )
                        conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rowid,))
                        conn.execute(
                            "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
                            (rowid, bigram_text(idx_txt)),
                        )
                        changed_count += 1
                    set_meta(conn, "fts_text_cursor", str(last_rowid), commit=False)
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    raise HTTPException(
                        status_code=500,
                        detail=f"repair stopped after {changed_count} record(s): {exc}",
                    )

        # 3. 古い行のバイグラム索引補完（fts_bigram）
        if (remaining is None or remaining > 0) and get_meta(conn, "fts_bigram") != "1":
            while remaining is None or remaining > 0:
                lim = _batch_limit()
                if lim <= 0:
                    break
                rows = conn.execute(
                    """
                    SELECT m.rowid, m.content
                    FROM memories AS m
                    WHERE m.rowid NOT IN (SELECT rowid FROM memories_fts_bi)
                    ORDER BY m.rowid ASC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
                if not rows:
                    set_meta(conn, "fts_bigram", "1", commit=True)
                    break
                if remaining is not None:
                    remaining -= len(rows)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    for r in rows:
                        rowid = int(r["rowid"])
                        exists = conn.execute(
                            "SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)
                        ).fetchone()
                        if not exists:
                            conn.execute(
                                "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
                                (rowid, bigram_text(fts_index_text(r["content"]))),
                            )
                            changed_count += 1
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    raise HTTPException(
                        status_code=500,
                        detail=f"repair stopped after {changed_count} record(s): {exc}",
                    )

        # 4. 未インデックスレコード修復（埋め込みはトランザクション外、書き込みは BEGIN IMMEDIATE で再確認）
        while remaining is None or remaining > 0:
            lim = _batch_limit()
            if lim <= 0:
                break
            batch = find_unindexed_memories(conn, limit=lim)
            if not batch:
                break
            if remaining is not None:
                remaining -= len(batch)

            # 開いているトランザクションがあればコミット
            if conn.in_transaction:
                conn.commit()

            # 欠損確認とトランザクション外での埋め込み計算
            planned: List[Tuple[int, str, str, Optional[List[float]]]] = []
            for rec in batch:
                rowid = int(rec["rowid"])
                has_vec = conn.execute("SELECT 1 FROM memories_vec WHERE rowid = ?", (rowid,)).fetchone()
                vec: Optional[List[float]] = None
                if not has_vec:
                    try:
                        vec = embed_passage(rec["content"])
                    except Exception:
                        vec = None
                planned.append((rowid, rec["id"], rec["content"], vec))

            batch_changed = 0
            try:
                conn.execute("BEGIN IMMEDIATE")
                for rowid, rec_id, content, vec in planned:
                    cur_mem = conn.execute(
                        "SELECT id, content FROM memories WHERE rowid = ?", (rowid,)
                    ).fetchone()
                    if cur_mem is None or cur_mem["id"] != rec_id:
                        continue
                    row_modified = False
                    if not conn.execute("SELECT 1 FROM memories_fts WHERE rowid = ?", (rowid,)).fetchone():
                        conn.execute(
                            "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                            (rowid, strip_fts_punctuation(fts_index_text(content))),
                        )
                        row_modified = True
                    if not conn.execute("SELECT 1 FROM memories_fts_bi WHERE rowid = ?", (rowid,)).fetchone():
                        conn.execute(
                            "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
                            (rowid, bigram_text(fts_index_text(content))),
                        )
                        row_modified = True
                    if vec is not None and not conn.execute(
                        "SELECT 1 FROM memories_vec WHERE rowid = ?", (rowid,)
                    ).fetchone():
                        conn.execute(
                            "INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                            (rowid, serialize_vector(vec)),
                        )
                        row_modified = True
                    if row_modified:
                        batch_changed += 1
                        changed_count += 1
                conn.commit()
            except Exception as exc:
                conn.rollback()
                raise HTTPException(
                    status_code=500,
                    detail=f"repair stopped after {changed_count} record(s): {exc}",
                )

            if batch_changed == 0:
                break

        return {"status": "ok", "count": changed_count}
    finally:
        conn.close()


@app.get("/list")
def api_list() -> Dict[str, Any]:
    conn = _connect_checked(None)
    try:
        rows = get_all_memories(conn)
        records = [
            {
                "id": r["id"],
                "content": r["content"],
                "timestamp": r["timestamp"],
                "agent_name": r["agent_name"],
            }
            for r in rows
        ]
        return {"records": records, "total": len(records)}
    finally:
        conn.close()


@app.post("/shutdown")
def api_shutdown(req: ShutdownRequest) -> Dict[str, Any]:
    if _norm_path(req.root) != _norm_path(HOME_DIR):
        raise HTTPException(status_code=403, detail="Root mismatch")

    def _exit_soon() -> None:
        time.sleep(0.3)
        _remove_pid_if_matches(os.getpid())
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"status": "ok"}


@app.delete("/delete/{record_id}")
def api_delete(record_id: str) -> Dict[str, Any]:
    raise HTTPException(status_code=403, detail="Pro feature")


@app.post("/gc")
def api_gc() -> Dict[str, Any]:
    raise HTTPException(status_code=403, detail="Pro feature")


@app.post("/import")
def api_import() -> Dict[str, Any]:
    raise HTTPException(status_code=403, detail="Pro feature")


# --- 保存ヘルパー（HTTP + _buffer_direct フォールバック） ---


def _buffer_direct(
    content: str,
    cfg: Dict[str, Any],
    *,
    agent_name: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> Tuple[str, int]:
    """HTTP 不通時に埋め込みなしで直接 SQLite に物理保存する。戻り値: ('ok'|'skipped'|'error', count)"""
    global _QUICK_CHECK_DONE
    cleaned = purify_text(content or "").strip()
    if not cleaned:
        return ("skipped", 0)
    try:
        pragma = None if _QUICK_CHECK_DONE else "quick_check"
        conn = _connect_checked(pragma)
        _QUICK_CHECK_DONE = True
        try:
            if check_exact_duplicate(conn, cleaned, turn_id=turn_id):
                _clear_notice("save_failed")
                return ("skipped", 0)
            before = count_memories(conn)
            rowid = insert_memory_once(
                conn,
                str(uuid7()),
                cleaned,
                _utc_now_iso(),
                str(cfg.get("owner_id") or ""),
                embedding=None,
                local_id=cfg.get("local_id"),
                agent_name=agent_name,
                session_id=session_id or _PROCESS_SESSION_ID,
                turn_id=turn_id,
            )
            if rowid is None:
                _clear_notice("save_failed")
                return ("skipped", 0)
            after = count_memories(conn)
            if after <= before:
                raise RuntimeError("record count did not change after INSERT")
            _clear_notice("save_failed")
            return ("ok", 1)
        finally:
            conn.close()
    except Exception as exc:
        print("> ⚠️ Physical save failed. Current memories may be lost.", file=sys.stderr)
        print(f"N3MC: direct save failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        _notify(
            "save_failed",
            f"A record could not be saved ({type(exc).__name__}: {exc}). "
            "Current memories may be lost; if it happens again, check that no other program holds the memory database.",
        )
        return ("error", 0)


def _save_record(
    content: str,
    cfg: Dict[str, Any],
    *,
    server_ok: bool,
    agent_name: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> Tuple[str, int]:
    """サーバー経由または直接保存で 1 件保存する。接続モード時はローカル DB へフォールバックしない。"""
    cleaned = purify_text(content or "").strip()
    if not cleaned:
        return ("skipped", 0)

    connect_mode = _is_connect_mode(cfg)
    port = int(cfg["connect_server_port"]) if connect_mode else int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))

    if server_ok:
        payload: Dict[str, Any] = {"content": cleaned}
        if agent_name is not None:
            payload["agent_name"] = agent_name
        if session_id is not None:
            payload["session_id"] = session_id
        elif os.environ.get("N3MC_SESSION_ID"):
            payload["session_id"] = os.environ["N3MC_SESSION_ID"]
        if turn_id is not None:
            payload["turn_id"] = turn_id
        try:
            res = _post(port, "/buffer", payload, timeout=POST_TIMEOUT)
            status = res.get("status")
            if status in ("ok", "skipped"):
                _clear_notice("save_failed")
                return (status, int(res.get("count", 0)))
            # HTTP 200 で status == "error" → フォールバック扱い
        except Exception as exc:
            print(f"N3MC: /buffer HTTP failed ({exc})", file=sys.stderr)

    if connect_mode:
        # 接続モード時は記憶分裂を防ぐためローカル DB へ書かない（§3.7）
        _notify("connect_server_unavailable", "Connected N3MC server is not reachable.")
        return ("error", 0)

    return _buffer_direct(
        cleaned,
        cfg,
        agent_name=agent_name,
        session_id=session_id or os.environ.get("N3MC_SESSION_ID"),
        turn_id=turn_id,
    )


# --- セッション用ファイル名・ターン管理（§4 ②, §5.4） ---


def _safe_session_token(session_id: Optional[str]) -> Optional[str]:
    if not session_id:
        return None
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    truncated = sanitized[:64]
    if truncated != session_id:
        suffix = hashlib.sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
        return f"{truncated}-{suffix}"
    return truncated


def _turn_id_path(session_id: Optional[str]) -> str:
    tok = _safe_session_token(session_id)
    if not tok:
        return TURN_ID_FILE
    return os.path.join(MEMORY_DIR, f"turn_id_{tok}.txt")


def _turn_key_path(session_id: Optional[str]) -> str:
    tok = _safe_session_token(session_id)
    if not tok:
        return os.path.join(MEMORY_DIR, "turn_key.txt")
    return os.path.join(MEMORY_DIR, f"turn_key_{tok}.txt")


def _turn_pending_path(session_id: Optional[str]) -> str:
    tok = _safe_session_token(session_id)
    if not tok:
        return os.path.join(MEMORY_DIR, "turn_pending.txt")
    return os.path.join(MEMORY_DIR, f"turn_pending_{tok}.txt")


def _read_turn_id(session_id: Optional[str]) -> Optional[str]:
    path = _turn_id_path(session_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            val = f.read().strip()
        return val or None
    except OSError:
        return None


def _write_turn_id(session_id: Optional[str], turn_id: str) -> bool:
    try:
        _atomic_write_text(_turn_id_path(session_id), turn_id)
        return True
    except OSError:
        return False


def _read_turn_key(session_id: Optional[str]) -> Optional[str]:
    path = _turn_key_path(session_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _write_turn_key(session_id: Optional[str], key: str) -> None:
    try:
        _atomic_write_text(_turn_key_path(session_id), key)
    except OSError:
        pass


def _read_turn_pending(session_id: Optional[str]) -> Optional[Dict[str, Any]]:
    path = _turn_pending_path(session_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        if not txt:
            return None
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                return obj
        except Exception:
            # 旧形式（UUID 文字列のみ）は別発言へ流用しないよう turn_key=None として扱う
            return {"turn_id": txt, "turn_key": None, "prev_turn_id": None}
    except OSError:
        pass
    return None


def _write_turn_pending(session_id: Optional[str], data: Dict[str, Any]) -> bool:
    try:
        _atomic_write_text(_turn_pending_path(session_id), json.dumps(data, ensure_ascii=False))
        return True
    except OSError:
        return False


def _delete_turn_pending(session_id: Optional[str]) -> None:
    path = _turn_pending_path(session_id)
    if os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


# --- Antigravity / Claude Code トランスクリプト解析（§4 ②, §4.5） ---


def _is_antigravity_payload(payload: Dict[str, Any]) -> bool:
    if "conversationId" in payload or "lastUserInput" in payload:
        return True
    ev = payload.get("hookEventName")
    if isinstance(ev, str) and ev in ("PreInvocation", "Stop", "SessionStart", "PostInvocation"):
        return True
    return False


def _read_jsonl_tail(path: str, max_bytes: int = TRANSCRIPT_MAX_BYTES) -> List[Dict[str, Any]]:
    """JSONL ファイルの末尾最大 max_bytes を読み、LF のみで行分割して JSON dict のリストを返す。"""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - max_bytes)
        f.seek(start)
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if start > 0 and lines:
        lines = lines[1:]  # 途中から読んだ先頭行を捨てる
    objs: List[Dict[str, Any]] = []
    for ln in lines:
        ln = ln.rstrip("\r")
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                objs.append(obj)
        except Exception:
            continue
    return objs


def _resolve_full_content(transcript_path: str, step_index: Any) -> Optional[str]:
    """truncated_fields に 'content' があるとき同フォルダの transcript_full.jsonl から全文を取得する。"""
    if step_index is None:
        return None
    full_path = os.path.join(os.path.dirname(os.path.abspath(transcript_path)), "transcript_full.jsonl")
    if not os.path.isfile(full_path):
        return None
    try:
        entries = _read_jsonl_tail(full_path)
        for obj in reversed(entries):
            if obj.get("step_index") == step_index:
                c = obj.get("content")
                if isinstance(c, str):
                    return c
    except Exception:
        return None
    return None


def _get_entry_content(transcript_path: str, entry: Dict[str, Any]) -> str:
    content = entry.get("content")
    trunc = entry.get("truncated_fields")
    if isinstance(trunc, list) and "content" in trunc:
        full = _resolve_full_content(transcript_path, entry.get("step_index"))
        if full is not None:
            return full
    return content if isinstance(content, str) else ""


def _extract_user_request_tag(content: str) -> str:
    m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", content, re.DOTALL)
    if m:
        return m.group(1)
    idx = content.find("<ADDITIONAL_METADATA>")
    if idx != -1:
        return content[:idx].strip()
    return content


def _extract_last_user_from_transcript(transcript_path: Optional[str]) -> Optional[str]:
    """Antigravity トランスクリプトの最後の USER_INPUT から利用者発言を抽出する（lastUserInput 省略時のフォールバック）。"""
    if not transcript_path or not os.path.isfile(transcript_path):
        return None
    try:
        entries = _read_jsonl_tail(transcript_path)
        for obj in reversed(entries):
            if obj.get("type") == "USER_INPUT":
                txt = _get_entry_content(transcript_path, obj)
                if txt:
                    return sanitize_surrogates(_extract_user_request_tag(txt))
                return ""
    except Exception:
        return None
    return None


def _last_user_step_index(transcript_path: Optional[str]) -> Optional[int]:
    if not transcript_path or not os.path.isfile(transcript_path):
        return None
    try:
        entries = _read_jsonl_tail(transcript_path)
        for obj in reversed(entries):
            if obj.get("type") == "USER_INPUT":
                si = obj.get("step_index")
                if isinstance(si, int) and not isinstance(si, bool):
                    return si
    except Exception:
        return None
    return None


def _extract_assistant_for_stop(transcript_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Antigravity Stop 用: 最後の USER_INPUT より後の最後の空でない PLANNER_RESPONSE を抽出。"""
    if not transcript_path:
        return (None, "no transcript_path")
    if not os.path.isfile(transcript_path):
        return (None, "transcript file not found")
    try:
        entries = _read_jsonl_tail(transcript_path)
    except Exception as exc:
        return (None, f"{type(exc).__name__}: {exc}")

    last_user_pos = -1
    for i, obj in enumerate(entries):
        if obj.get("type") == "USER_INPUT":
            last_user_pos = i

    search_slice = entries[last_user_pos + 1 :] if last_user_pos >= 0 else entries
    for obj in reversed(search_slice):
        if obj.get("type") == "PLANNER_RESPONSE":
            txt = _get_entry_content(transcript_path, obj)
            if txt and txt.strip():
                return (sanitize_surrogates(txt), None)
    return (None, None)


def _extract_assistant_for_preinvocation(transcript_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Antigravity PreInvocation 救出用: 最後から 1 つ前と最後の USER_INPUT の間の最後の空でない PLANNER_RESPONSE。"""
    if not transcript_path:
        return (None, "no transcript_path")
    if not os.path.isfile(transcript_path):
        return (None, "transcript file not found")
    try:
        entries = _read_jsonl_tail(transcript_path)
    except Exception as exc:
        return (None, f"{type(exc).__name__}: {exc}")

    user_positions = [i for i, obj in enumerate(entries) if obj.get("type") == "USER_INPUT"]
    if len(user_positions) < 2:
        return (None, None)
    start_pos = user_positions[-2] + 1
    end_pos = user_positions[-1]
    for obj in reversed(entries[start_pos:end_pos]):
        if obj.get("type") == "PLANNER_RESPONSE":
            txt = _get_entry_content(transcript_path, obj)
            if txt and txt.strip():
                return (sanitize_surrogates(txt), None)
    return (None, None)


def _extract_claude_transcript_assistant(transcript_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Claude Code JSONL トランスクリプトから直近の assistant 応答を抽出する。"""
    if not transcript_path:
        return (None, "no transcript_path")
    if not os.path.isfile(transcript_path):
        return (None, "transcript file not found")
    try:
        entries = _read_jsonl_tail(transcript_path)
    except Exception as exc:
        return (None, f"{type(exc).__name__}: {exc}")

    for obj in reversed(entries):
        if obj.get("isSidechain") or obj.get("isMeta"):
            continue
        if obj.get("type") != "assistant":
            continue
        msg = obj.get("message")
        raw_content = msg.get("content") if isinstance(msg, dict) else obj.get("content")
        txt = exclusion.extract_text(raw_content)
        if not txt or not txt.strip():
            continue
        stripped = txt.lstrip()
        if (
            stripped.startswith("[Request interrupted by user")
            or stripped.startswith("<command-")
            or stripped.startswith("<local-command-")
        ):
            continue
        return (sanitize_surrogates(txt), None)
    return (None, None)


def _make_turn_key(payload: Dict[str, Any], prompt_text: str, transcript_path: Optional[str]) -> str:
    h = hashlib.sha256(prompt_text.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
    step_idx = _last_user_step_index(transcript_path)
    if step_idx is not None:
        return f"step:{step_idx}:{h}"
    init_steps = payload.get("initialNumSteps")
    if isinstance(init_steps, int) and not isinstance(init_steps, bool):
        return f"init:{init_steps}:{h}"
    return f"hash:{h}"


def _parse_invocation_num(payload: Dict[str, Any]) -> int:
    val = payload.get("invocationNum")
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return 0


def _is_reinvocation(cur_key: str, prev_key: Optional[str], invocation_num: int) -> bool:
    if not prev_key:
        return False
    cur_positional = cur_key.startswith("step:") or cur_key.startswith("init:")
    prev_positional = prev_key.startswith("step:") or prev_key.startswith("init:")
    if cur_positional and prev_positional and cur_key == prev_key:
        return True
    if invocation_num >= 1:
        cur_hash = cur_key.rsplit(":", 1)[-1]
        prev_hash = prev_key.rsplit(":", 1)[-1]
        if cur_hash == prev_hash:
            return True
    return False


def _record_turn_exclusion(session_id: Optional[str], prev_turn_id: Optional[str]) -> Tuple[bool, List[str]]:
    """除外をディスクに記録する。戻り値: (any_recorded, extra_notices)。"""
    skip_tid = f"skip-{uuid.uuid4()}"
    tid_ok = _write_turn_id(session_id, skip_tid)
    marker_ok = exclusion.write_skip_marker(session_id, skip_tid, memory_dir=MEMORY_DIR)
    if tid_ok:
        _delete_turn_pending(session_id)
    prev_marked = False
    if not tid_ok:
        prev_marked = exclusion.write_skip_marker(session_id, prev_turn_id or "", memory_dir=MEMORY_DIR)

    notices: List[str] = []
    if not tid_ok or not marker_ok:
        _append_audit_record(
            {
                "ts": _utc_now_iso(),
                "hook": "exclusion",
                "stage": "exclusion_write_failed",
                "turn_id_written": tid_ok,
                "marker_written": marker_ok,
                "previous_turn_marked": prev_marked,
            }
        )
    effective_recorded = tid_ok or prev_marked
    if not effective_recorded:
        notices.append(
            "The exclusion of this turn could not be recorded (the data folder could not be written), "
            "so its reply may still be saved. Check that the N3MC data folder is writable."
        )
    return (effective_recorded, notices)


# --- フック登録（§4 ① --init） ---


def shell_path(p: Any) -> str:
    s = pathlib.Path(p).as_posix()
    if not any(c in SHELL_SPECIAL for c in s):
        return s
    for ch in ("\\", '"', "$", "`"):
        s = s.replace(ch, "\\" + ch)
    return f'"{s}"'


def resolve_cmd(script_name: str) -> str:
    folders = [sysconfig.get_path("scripts")]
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


def is_own_hook(cmd: Any, event: Optional[str] = None) -> bool:
    r"""command 文字列がこの製品のフック（.exe あり/なし、\ 区切り、-m 形式）かを判定する。"""
    if not isinstance(cmd, str):
        return False
    norm = cmd.replace("\\", "/").lower()
    targets: List[Tuple[str, str]] = (
        [OURS[event]] if (event and event in OURS) else list(OURS.values())
    )
    for script_name, mod_name in targets:
        if mod_name.lower() in norm:
            return True
        if re.search(rf"(?:^|[/\"\s]){re.escape(script_name.lower())}(?:\.exe)?(?:[\"\s]|$)", norm):
            return True
    return False


def _is_legacy_antigravity_hook(cmd: Any) -> bool:
    if not isinstance(cmd, str):
        return False
    norm = cmd.replace("\\", "/").lower()
    return (
        "n3memorycore.n3mc_hook" in norm
        or "n3memorycore.n3mc_stop_hook" in norm
        or bool(re.search(r"(?:^|[/\"\s])n3mc-(?:stop-)?hook(?:\.exe)?(?:[\"\s]|$)", norm))
    )


def _hooks_file_path() -> pathlib.Path:
    env_p = os.environ.get("N3MC_HOOKS_CONFIG_PATH")
    if env_p:
        return pathlib.Path(os.path.abspath(os.path.expanduser(env_p)))
    return pathlib.Path(HOOKS_CONFIG_PATH)


def cmd_init() -> int:
    """~/.n3mc-free-antigravity/・config.json・DB を作成し、~/.gemini/config/hooks.json に冪等登録する。"""
    # 1. データフォルダ・config.json・DB の準備（失敗時は hooks.json に触れず exit 1）
    try:
        os.makedirs(HOME_DIR, exist_ok=True)
        os.makedirs(MEMORY_DIR, exist_ok=True)
        _load_config()
        conn = get_connection(DB_PATH)
        try:
            init_db(conn)
        finally:
            conn.close()
    except Exception as exc:
        print(
            f"N3MC: failed to initialize DB at {DB_PATH} ({type(exc).__name__}: {exc}); "
            "the hooks were not registered.",
            file=sys.stderr,
        )
        return 1

    # 2. hooks.json の読み込みと検証
    hooks_file = _hooks_file_path()
    existing: Dict[str, Any] = {}
    if hooks_file.exists():
        try:
            raw_text = hooks_file.read_text(encoding="utf-8")
            parsed = json.loads(raw_text) if raw_text.strip() else {}
            if not isinstance(parsed, dict):
                print(
                    f"N3MC: {hooks_file} top level is not a JSON object; the hooks were not registered.",
                    file=sys.stderr,
                )
                return 1
            existing = parsed
        except Exception as exc:
            print(
                f"N3MC: cannot read {hooks_file} ({type(exc).__name__}: {exc}); the hooks were not registered.",
                file=sys.stderr,
            )
            return 1

    new_data = json.loads(json.dumps(existing))

    # 旧 "n3memorycore" キーが旧 Antigravity 版のフックのみを含む場合は削除
    if "n3memorycore" in new_data and isinstance(new_data["n3memorycore"], dict):
        old_block = new_data["n3memorycore"]
        all_cmds: List[Any] = []
        for ev_list in old_block.values():
            if isinstance(ev_list, list):
                for item in ev_list:
                    if isinstance(item, dict):
                        all_cmds.append(item.get("command"))
        if all_cmds and all(_is_legacy_antigravity_hook(c) for c in all_cmds):
            del new_data["n3memorycore"]
        elif all_cmds:
            print(
                "N3MC: existing 'n3memorycore' key in hooks.json contains other commands; keeping it untouched.",
                file=sys.stderr,
            )

    # 自分のフックブロックを構築（同じキー配下の他エントリは残し、自分の古いエントリは置換）
    our_block = new_data.get(HOOK_KEY)
    if not isinstance(our_block, dict):
        our_block = {}
    else:
        our_block = dict(our_block)

    for event, (script_name, _mod_name) in OURS.items():
        desired_cmd = resolve_cmd(script_name)
        desired_entry = {
            "type": "command",
            "command": desired_cmd,
            "timeout": HOOK_TIMEOUT_SECONDS,
        }
        cur_list = our_block.get(event)
        if not isinstance(cur_list, list):
            our_block[event] = [desired_entry]
        else:
            kept: List[Any] = []
            replaced = False
            for item in cur_list:
                if isinstance(item, dict) and is_own_hook(item.get("command"), event=event):
                    if not replaced:
                        kept.append(desired_entry)
                        replaced = True
                else:
                    kept.append(item)
            if not replaced:
                kept.append(desired_entry)
            our_block[event] = kept

    new_data[HOOK_KEY] = our_block

    # 変更がなければ書き込まない（冪等）
    if new_data == existing and hooks_file.exists():
        print("Saving will start from the next session.")
        return 0

    # 既存ファイルがあれば控えを取ってからアトミックに置換
    hooks_file.parent.mkdir(parents=True, exist_ok=True)
    if hooks_file.exists():
        ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        bak = hooks_file.parent / f"{hooks_file.name}.bak-n3mc-{ts}"
        shutil.copy2(hooks_file, bak)

    _atomic_write_text(str(hooks_file), json.dumps(new_data, ensure_ascii=False, indent=2) + "\n")
    print("Saving will start from the next session.")
    return 0


# --- --stop 関連（_ensure_behavior_md, _retire_memory_context, 後片付け） ---


def _resolve_project_dir(hook_payload: Optional[Dict[str, Any]] = None) -> str:
    """§4 --stop の優先順でプロジェクトフォルダを解決する。"""
    candidates: List[Optional[str]] = []
    if isinstance(hook_payload, dict):
        cwd_val = hook_payload.get("cwd")
        if isinstance(cwd_val, str) and cwd_val.strip():
            candidates.append(cwd_val)
        ws = hook_payload.get("workspacePaths")
        if isinstance(ws, list) and ws and isinstance(ws[0], str) and ws[0].strip():
            candidates.append(ws[0])
    env_proj = os.environ.get("CLAUDE_PROJECT_DIR")
    if env_proj and env_proj.strip():
        candidates.append(env_proj)
    candidates.append(os.getcwd())

    for cand in candidates:
        if cand and os.path.isdir(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.getcwd())


def _is_home_dir(path: str) -> bool:
    return os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(os.path.expanduser("~")))


def _ensure_behavior_md(project_dir: str) -> None:
    """<project>/.agents/rules/n3mc-behavior.md を用意・更新する。"""
    _clear_notice("behavior_md_edited")
    paths_info = claude_paths(project_dir)
    behavior_md = paths_info["behavior_md"]
    abs_path = os.path.abspath(behavior_md)
    path_hash = hashlib.sha256(_norm_path(abs_path).encode("utf-8")).hexdigest()[:12]
    notice_key = f"behavior_md_edited:{path_hash}"

    if not os.path.exists(abs_path):
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        _atomic_write_text(abs_path, _BEHAVIOR_MD_CONTENT)
        _clear_notice(notice_key)
        return

    with open(abs_path, "r", encoding="utf-8") as f:
        existing = f.read().lstrip("\ufeff")

    first_line = existing.splitlines()[0].strip() if existing.splitlines() else ""
    if first_line == _BEHAVIOR_MD_MARKER:
        _clear_notice(notice_key)
        return

    norm_lf = existing.replace("\r\n", "\n").replace("\r", "\n")
    digest = hashlib.sha256(norm_lf.encode("utf-8")).hexdigest()[:16]
    if digest in _KNOWN_BEHAVIOR_MD_HASHES:
        ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        bak = f"{abs_path}.bak-n3mc-{ts}"
        shutil.copy2(abs_path, bak)
        _atomic_write_text(abs_path, _BEHAVIOR_MD_CONTENT)
        _clear_notice(notice_key)
        return

    _notify(
        notice_key,
        f"The rules file {abs_path} has been edited by hand, so it was not updated. "
        "Merge the new template manually if needed.",
    )


_IMPORT_CANDIDATE_RE = re.compile(r"^[ \t]*@[^\n]*memory_context\.md[ \t]*$")
_N3MC_COMMENT_PREFIXES = (
    "# N3MemoryCore —",
    "# N3MemoryCore -",
    "# Path resolves to",
    "# If you have not yet run",
)


def _retire_memory_context(project_dir: str) -> None:
    """CLAUDE.md からこのインストール自身の CONTEXT_FILE の @import 行を取り除き、旧ファイルを削除する。"""
    paths_info = claude_paths(project_dir)
    claude_md = paths_info["claude_md"]

    if os.path.isfile(claude_md):
        try:
            raw_bytes = open(claude_md, "rb").read()
            has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
            text = (raw_bytes[3:] if has_bom else raw_bytes).decode("utf-8")
        except UnicodeDecodeError as exc:
            print(f"N3MC: skipping non-UTF-8 {claude_md}: {exc}", file=sys.stderr)
            text = None
            has_bom = False

        if text is not None:
            eol = "\r\n" if "\r\n" in text else "\n"
            lines = text.split("\n")
            target_norm = os.path.normcase(os.path.normpath(os.path.abspath(CONTEXT_FILE)))
            remove_indices: set[int] = set()

            for i, raw_line in enumerate(lines):
                stripped_cr = raw_line.rstrip("\r")
                if not _IMPORT_CANDIDATE_RE.match(stripped_cr):
                    continue
                at_idx = stripped_cr.find("@")
                cand_path = stripped_cr[at_idx + 1 :].strip()
                expanded = os.path.expanduser(cand_path)
                if not os.path.isabs(expanded):
                    continue
                if os.path.normcase(os.path.normpath(expanded)) != target_norm:
                    continue
                remove_indices.add(i)
                # 直前に続く N3MC コメント塊と間の空行も取り除く
                j = i - 1
                pending_blanks: List[int] = []
                while j >= 0:
                    prev = lines[j].rstrip("\r").strip()
                    if not prev:
                        pending_blanks.append(j)
                        j -= 1
                        continue
                    if any(prev.startswith(p) for p in _N3MC_COMMENT_PREFIXES):
                        remove_indices.add(j)
                        remove_indices.update(pending_blanks)
                        pending_blanks.clear()
                        j -= 1
                        continue
                    break

            if remove_indices:
                ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                shutil.copy2(claude_md, f"{claude_md}.bak-n3mc-{ts}")
                kept = [ln.rstrip("\r") for idx, ln in enumerate(lines) if idx not in remove_indices]
                out_text = eol.join(kept)
                out_bytes = (b"\xef\xbb\xbf" if has_bom else b"") + out_text.encode("utf-8")
                _atomic_write_bytes(claude_md, out_bytes)

    retired_marker = os.path.join(MEMORY_DIR, ".memory_context_retired")
    if not os.path.exists(retired_marker) and os.path.exists(CONTEXT_FILE):
        try:
            os.unlink(CONTEXT_FILE)
            _atomic_write_text(retired_marker, _utc_now_iso())
        except OSError as exc:
            print(f"N3MC: failed to retire {CONTEXT_FILE}: {exc}", file=sys.stderr)


def _housekeep_memory_dir() -> None:
    """30 日より古い turn_id/turn_key/turn_pending/skip_ を削除し、audit.log を 50 MB でローテーションする。"""
    now = time.time()
    max_age = 30 * 86400.0
    if os.path.isdir(MEMORY_DIR):
        for name in os.listdir(MEMORY_DIR):
            is_temp = (
                (name.startswith("turn_id_") and name.endswith(".txt"))
                or (name.startswith("turn_key_") and name.endswith(".txt"))
                or (name.startswith("turn_pending_") and name.endswith(".txt"))
                or name.startswith("skip_")
            )
            if not is_temp:
                continue
            full = os.path.join(MEMORY_DIR, name)
            try:
                if os.path.isfile(full) and (now - os.path.getmtime(full)) > max_age:
                    os.unlink(full)
            except OSError:
                pass

    if os.path.exists(AUDIT_LOG):
        try:
            if os.path.getsize(AUDIT_LOG) > AUDIT_LOG_MAX_BYTES:
                os.replace(AUDIT_LOG, AUDIT_LOG + ".1")
        except OSError as exc:
            print(f"N3MC: failed to rotate audit.log: {exc}", file=sys.stderr)


def cmd_stop(hook_input: bool = False) -> int:
    payload: Optional[Dict[str, Any]] = None
    if hook_input:
        try:
            raw = sys.stdin.read()
            if raw.strip():
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    payload = obj
        except Exception:
            payload = None

    project_dir = _resolve_project_dir(payload)
    if not _is_home_dir(project_dir):
        try:
            _ensure_behavior_md(project_dir)
        except Exception as exc:
            print(f"N3MC: --stop _ensure_behavior_md failed: {exc}", file=sys.stderr)
        try:
            _retire_memory_context(project_dir)
        except Exception as exc:
            print(f"N3MC: --stop _retire_memory_context failed: {exc}", file=sys.stderr)

    try:
        _housekeep_memory_dir()
    except Exception as exc:
        print(f"N3MC: --stop housekeeping failed: {exc}", file=sys.stderr)
    return 0


# --- 読み取り系 CLI（--list, --show-turn, --recall-thread） ---


def _open_readonly_db(cfg: Dict[str, Any]) -> Tuple[Optional[sqlite3.Connection], str]:
    """単独モードなら DB_PATH、接続モードなら connect_server_root/.memory/n3memory.db を開く。"""
    if _is_connect_mode(cfg):
        target = os.path.join(os.path.abspath(os.path.expanduser(str(cfg["connect_server_root"]))), ".memory", "n3memory.db")
        if not os.path.isfile(target):
            print(f"No DB found at {target}", file=sys.stderr)
            return (None, target)
        uri = pathlib.Path(target).as_uri() + "?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            return (conn, target)
        except Exception as exc:
            print(f"N3MC: failed to open connected DB at {target}: {exc}", file=sys.stderr)
            return (None, target)

    if not os.path.isfile(DB_PATH):
        print(f"No DB found at {DB_PATH}", file=sys.stderr)
        return (None, DB_PATH)
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return (conn, DB_PATH)


def _format_tsv_row(rec: Dict[str, Any]) -> str:
    agent = rec.get("agent_name") or "-"
    snippet = (rec.get("content") or "")[:80].replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return f"{rec['id']}\t{rec['timestamp']}\t{agent}\t{snippet}"


def cmd_list(since: Optional[str] = None, until: Optional[str] = None, fmt: str = "tsv") -> int:
    try:
        since_utc = _parse_time_bound(since, is_until=False, flag_name="--since")
        until_utc = _parse_time_bound(until, is_until=True, flag_name="--until")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if since_utc and until_utc and since_utc > until_utc:
        print("--since is later than --until", file=sys.stderr)
        return 2

    cfg = _load_config()
    conn, _ = _open_readonly_db(cfg)
    if conn is None:
        return 1
    try:
        rows = get_all_memories(conn, since=since_utc, until=until_utc)
    finally:
        conn.close()

    if fmt == "jsonl":
        for r in rows:
            print(
                json.dumps(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "agent_name": r["agent_name"],
                        "content": r["content"],
                    },
                    ensure_ascii=False,
                )
            )
    else:
        for r in rows:
            print(_format_tsv_row(r))
        print(f"Total: {len(rows)} records")
    return 0


def cmd_show_turn(turn_id: str) -> int:
    cfg = _load_config()
    conn, _ = _open_readonly_db(cfg)
    if conn is None:
        return 1
    try:
        rows = get_memories_by_turn_id(conn, turn_id)
    finally:
        conn.close()

    user_rows = [r for r in rows if r["content"].startswith("[user")]
    other_rows = [r for r in rows if not r["content"].startswith("[user")]
    ordered = user_rows + other_rows
    for r in ordered:
        print(f"--- {r['id']} saved={_fmt_saved(r['timestamp'])} ---")
        print(r["content"])
    print(f"Total: {len(ordered)} records")
    return 0


def cmd_recall_thread(turn_id: str, before: int = 2, after: int = 2, fmt: str = "tsv") -> int:
    cfg = _load_config()
    conn, _ = _open_readonly_db(cfg)
    if conn is None:
        return 1
    try:
        anchor = conn.execute(
            "SELECT MIN(rowid) AS min_r, MAX(rowid) AS max_r, session_id FROM memories WHERE turn_id = ?",
            (turn_id,),
        ).fetchone()
        if anchor is None or anchor["min_r"] is None:
            if fmt != "jsonl":
                print("Total: 0 records")
            return 0

        min_r = int(anchor["min_r"])
        max_r = int(anchor["max_r"])
        sess_id = anchor["session_id"]

        chosen_tids: List[str] = [turn_id]
        if sess_id is not None:
            if before > 0:
                prev_rows = conn.execute(
                    """
                    SELECT turn_id
                    FROM memories
                    WHERE session_id = ? AND turn_id IS NOT NULL AND turn_id != ?
                    GROUP BY turn_id
                    HAVING MAX(rowid) < ?
                    ORDER BY MAX(rowid) DESC
                    LIMIT ?
                    """,
                    (sess_id, turn_id, min_r, before),
                ).fetchall()
                chosen_tids = [r["turn_id"] for r in reversed(prev_rows)] + chosen_tids
            if after > 0:
                next_rows = conn.execute(
                    """
                    SELECT turn_id
                    FROM memories
                    WHERE session_id = ? AND turn_id IS NOT NULL AND turn_id != ?
                    GROUP BY turn_id
                    HAVING MIN(rowid) > ?
                    ORDER BY MIN(rowid) ASC
                    LIMIT ?
                    """,
                    (sess_id, turn_id, max_r, after),
                ).fetchall()
                chosen_tids = chosen_tids + [r["turn_id"] for r in next_rows]

        # SQLite バインド変数上限対策: 1 回に最大 8 turn_id
        records: List[Dict[str, Any]] = []
        for i in range(0, len(chosen_tids), 8):
            chunk = chosen_tids[i : i + 8]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT rowid, id, content, timestamp, agent_name, turn_id
                FROM memories
                WHERE turn_id IN ({ph})
                ORDER BY rowid ASC
                """,
                chunk,
            ).fetchall()
            records.extend(dict(r) for r in rows)
        records.sort(key=lambda x: x["rowid"])
    finally:
        conn.close()

    if fmt == "jsonl":
        for r in records:
            print(
                json.dumps(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "agent_name": r["agent_name"],
                        "turn_id": r["turn_id"],
                        "content": r["content"],
                    },
                    ensure_ascii=False,
                )
            )
    else:
        for r in records:
            print(_format_tsv_row(r))
        print(f"Total: {len(records)} records")
    return 0


# --- 書き込み・検索・修復系 CLI ---


def cmd_buffer(text: str, agent_id: Optional[str] = None) -> int:
    if text == "-":
        text = sys.stdin.read()
    text = sanitize_surrogates(text)
    cfg = _load_config()
    server_ok = ensure_server(cfg)
    status, _ = _save_record(
        text,
        cfg,
        server_ok=server_ok,
        agent_name=agent_id,
        session_id=os.environ.get("N3MC_SESSION_ID"),
        turn_id=None,
    )
    if status == "error" and _is_connect_mode(cfg):
        if text.strip() and not (exclusion.is_save_refusal(text) or exclusion.has_secrets(text)):
            _append_audit_record(
                {
                    "ts": _utc_now_iso(),
                    "hook": "buffer",
                    "stage": "connect_save_failed",
                    "content": text,
                }
            )
    return 0 if status in ("ok", "skipped") else 1


def _do_search_and_render(
    query: str,
    cfg: Dict[str, Any],
    *,
    server_ok: bool,
    session_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    extra_notices: Optional[List[str]] = None,
    dedupe_pairs: bool = False,
) -> str:
    notices = _take_notices()
    if extra_notices:
        notices = list(notices) + list(extra_notices)

    q = sanitize_surrogates(query or "").strip()
    if not q:
        return render_placeholder(NO_RESULTS, notices=notices)

    if _FOREIGN_SERVER_ROOT is not None:
        port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
        return render_placeholder(
            f"_(memory search unavailable: another N3MC folder's server is using port {port})_",
            notices=notices,
        )

    if not server_ok:
        if _is_connect_mode(cfg):
            if "Connected N3MC server is not reachable." not in notices:
                notices.append("Connected N3MC server is not reachable.")
            return render_placeholder("_(memory search unavailable: connected server is not reachable)_", notices=notices)
        return render_placeholder("_(memory search unavailable: the memory server is still starting)_", notices=notices)

    port = int(cfg["connect_server_port"]) if _is_connect_mode(cfg) else int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    payload: Dict[str, Any] = {"query": q}
    if session_id:
        payload["session_id"] = session_id
    elif os.environ.get("N3MC_SESSION_ID"):
        payload["session_id"] = os.environ["N3MC_SESSION_ID"]
    if since is not None:
        payload["since"] = since
    if until is not None:
        payload["until"] = until

    try:
        data = _post(port, "/search", payload, timeout=POST_TIMEOUT)
        return render_memory_context(q, data, notices=notices, dedupe_pairs=dedupe_pairs)
    except Exception as exc:
        return render_placeholder(f"_(memory search unavailable: {type(exc).__name__})_", notices=notices)


def cmd_search(query: str, since: Optional[str] = None, until: Optional[str] = None) -> int:
    try:
        since_utc = _parse_time_bound(since, is_until=False, flag_name="--since")
        until_utc = _parse_time_bound(until, is_until=True, flag_name="--until")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if since_utc and until_utc and since_utc > until_utc:
        print("--since is later than --until", file=sys.stderr)
        return 2

    cfg = _load_config()
    server_ok = ensure_server(cfg)
    out = _do_search_and_render(
        query,
        cfg,
        server_ok=server_ok,
        since=since_utc,
        until=until_utc,
        dedupe_pairs=False,
    )
    sys.stdout.write(out)
    return 0


def cmd_repair() -> int:
    cfg = _load_config()
    if _is_connect_mode(cfg):
        return 0
    server_ok = ensure_server(cfg)
    if _FOREIGN_SERVER_ROOT is not None:
        print(
            f"N3MC: --repair skipped because port {cfg.get('server_port')} is used by another folder ({_FOREIGN_SERVER_ROOT}).",
            file=sys.stderr,
        )
        return 0
    if not server_ok:
        print("N3MC: --repair skipped because the memory server is unavailable.", file=sys.stderr)
        return 1
    port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    try:
        res = _post(port, "/repair", {}, timeout=600.0)
        cnt = int(res.get("count", 0))
        if cnt > 0:
            print(f"Repaired {cnt} record(s)")
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("detail", body)
        except Exception:
            detail = body
        print(f"N3MC: --repair failed: {detail}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"N3MC: --repair failed: {exc}", file=sys.stderr)
        return 1


def cmd_reembed() -> int:
    """全レコードを設定の embed_model で CLI プロセス内で再埋め込みする（§3.5）。"""
    cfg = _load_config()
    if _is_connect_mode(cfg):
        print("N3MC: --reembed is not supported in connect mode.", file=sys.stderr)
        return 1

    port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    h = _get_health(port, timeout=HEALTH_TIMEOUT)
    if h is not None and _health_decision(h) in ("ok", "stale"):
        _stop_stale_server(port, h)
        h_after = _get_health(port, timeout=HEALTH_TIMEOUT)
        if h_after is not None and _health_decision(h_after) in ("ok", "stale"):
            print(
                "N3MC: --reembed: the memory server of this folder could not be stopped, so nothing was changed.",
                file=sys.stderr,
            )
            return 1

    model_name = str(cfg.get("embed_model", DEFAULT_CONFIG["embed_model"]))
    set_embed_model(model_name)
    try:
        probe = embed_passage("probe", model_name=model_name)
    except Exception as exc:
        print(f"N3MC: --reembed: failed to load model '{model_name}': {exc}", file=sys.stderr)
        return 1

    conn = _connect_checked(None)
    try:
        table_dim = vec_table_dim(conn)
        if table_dim is not None and len(probe) != table_dim:
            print(
                f"N3MC: --reembed: {model_name} makes {len(probe)}-dimensional vectors "
                f"but memories_vec has {table_dim}; a different dimension needs the manual procedure in §3 \"Embeddings\".",
                file=sys.stderr,
            )
            return 1

        total = count_memories(conn)
        if get_meta(conn, "reembed_model") == model_name:
            cur_str = get_meta(conn, "reembed_cursor")
            last_rowid = int(cur_str) if (cur_str and cur_str.isdigit()) else 0
        else:
            last_rowid = 0
            set_meta(conn, "reembed_model", model_name, commit=False)
            delete_meta(conn, "reembed_cursor", commit=True)

        done = conn.execute("SELECT COUNT(*) FROM memories WHERE rowid <= ?", (last_rowid,)).fetchone()[0]

        while True:
            rows = conn.execute(
                "SELECT rowid, content FROM memories WHERE rowid > ? ORDER BY rowid ASC LIMIT 200",
                (last_rowid,),
            ).fetchall()
            if not rows:
                break
            vecs = [(int(r["rowid"]), embed_passage(r["content"], model_name=model_name)) for r in rows]
            conn.execute("BEGIN IMMEDIATE")
            try:
                for rowid, vec in vecs:
                    conn.execute("DELETE FROM memories_vec WHERE rowid = ?", (rowid,))
                    conn.execute(
                        "INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
                        (rowid, serialize_vector(vec)),
                    )
                    last_rowid = rowid
                set_meta(conn, "reembed_cursor", str(last_rowid), commit=False)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            done += len(vecs)
            print(f"Re-embedded {done} / {total}", file=sys.stderr)

        set_meta(conn, "embed_model", model_name, commit=False)
        if table_dim is not None:
            set_meta(conn, "embed_dim", str(table_dim), commit=False)
        set_meta(conn, "embed_model_at", _utc_now_iso(), commit=False)
        delete_meta(conn, "reembed_model", commit=False)
        delete_meta(conn, "reembed_cursor", commit=True)
        _clear_notice("embed_model_mismatch")
        print(f"Re-embedded {total} record(s) with {model_name}.")
        return 0
    finally:
        conn.close()


# --- --hook-submit & --save-antigravity-turn / --save-claude-turn ---


def _save_chunked_message(
    text: str,
    role: str,
    cfg: Dict[str, Any],
    *,
    server_ok: bool,
    agent_name: str,
    session_id: Optional[str],
    turn_id: str,
) -> Tuple[int, int]:
    """全文に purify_text をかけてからチャンク分割し保存する。戻り値: (saved_or_skipped, failed)"""
    purified = purify_text(text).strip()
    if not purified:
        return (0, 0)
    chunks = chunk_text(purified, max_chars=400, overlap=40)
    prefixed = add_chunk_prefixes(chunks, role)
    ok_count = 0
    fail_count = 0
    for item in prefixed:
        st, _ = _save_record(
            item,
            cfg,
            server_ok=server_ok,
            agent_name=agent_name,
            session_id=session_id,
            turn_id=turn_id,
        )
        if st in ("ok", "skipped"):
            ok_count += 1
        else:
            fail_count += 1
    return (ok_count, fail_count)


def _emit_preinvocation_output(markdown: str, is_antigravity: bool) -> None:
    if is_antigravity:
        out = {
            "injectSteps": [{"systemMessage": {"systemMessage": markdown}}],
            "terminationBehavior": "",
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(markdown)


def cmd_hook_submit() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    payload = sanitize_surrogates(payload)
    is_ag = _is_antigravity_payload(payload)
    agent_name = "antigravity" if is_ag else "claude-code"
    assistant_role = "assistant" if is_ag else "claude"
    session_id = payload.get("conversationId") if is_ag else payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        session_id = None
    transcript_path = payload.get("transcriptPath") if is_ag else payload.get("transcript_path")
    if not isinstance(transcript_path, str):
        transcript_path = None

    # テキスト抽出とシステム入力判定
    raw_input = payload.get("lastUserInput") if is_ag else payload.get("prompt")
    if raw_input is None:
        raw_input = payload.get("message")
    if raw_input is None and is_ag and "lastUserInput" not in payload:
        raw_input = _extract_last_user_from_transcript(transcript_path)
    extracted = exclusion.extract_text(raw_input)
    stripped_lead = extracted.lstrip()

    # 先頭 <system-reminder> の処理
    is_system_input = False
    user_text = extracted
    if stripped_lead.lower().startswith("<system-reminder>"):
        if "</system-reminder>" not in stripped_lead.lower():
            is_system_input = True
        else:
            remainder = exclusion.strip_leading_system_reminders(extracted)
            if not remainder or any(remainder.lstrip().startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
                is_system_input = True
            else:
                user_text = remainder
    elif any(stripped_lead.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
        is_system_input = True

    if is_system_input:
        _append_audit_record(
            {"ts": _utc_now_iso(), "hook": "PreInvocation", "stage": "skipped", "reason": "system_prompt"}
        )
        if is_ag:
            sys.stdout.write("{}\n")
        else:
            sys.stdout.write(render_placeholder(NO_RESULTS, notices=_take_notices()))
        return 0

    # Antigravity 呼び直し判定（サーバー確認・接続先確認より前に実行）
    cur_key: Optional[str] = None
    if is_ag:
        cur_key = _make_turn_key(payload, user_text, transcript_path)
        prev_key = _read_turn_key(session_id)
        inv_num = _parse_invocation_num(payload)
        if _is_reinvocation(cur_key, prev_key, inv_num):
            # 呼び直し時でも新しい資格情報・保存拒否を評価し、進行中ターンに skip_ マーカーを記録
            if exclusion.current_event_excluded(payload, user_text=user_text):
                cur_tid = _read_turn_id(session_id)
                if not exclusion.write_skip_marker(session_id, cur_tid or "", memory_dir=MEMORY_DIR):
                    _append_audit_record(
                        {
                            "ts": _utc_now_iso(),
                            "hook": "exclusion",
                            "stage": "exclusion_write_failed",
                            "turn_id_written": False,
                            "marker_written": False,
                            "previous_turn_marked": False,
                        }
                    )
                    _notify(
                        "exclusion_write_failed",
                        "The exclusion of this turn could not be recorded (the data folder could not be written), "
                        "so its reply may still be saved. Check that the N3MC data folder is writable.",
                    )
            sys.stdout.write("{}\n")
            return 0

    # 保存拒否・資格情報チェック
    prev_turn_id_before = _read_turn_id(session_id)
    if exclusion.current_event_excluded(payload, user_text=user_text):
        _, excl_notices = _record_turn_exclusion(session_id, prev_turn_id_before)
        notices = ["This turn was excluded from memory (a save refusal or a credential was detected)."] + excl_notices
        _emit_preinvocation_output(render_placeholder(NO_RESULTS, notices=notices), is_ag)
        return 0

    cfg = _load_config()
    server_ok = ensure_server(cfg)
    extra_notices: List[str] = []

    # 1. /repair（接続モード・別フォルダサーバー時はスキップ、上限 200 件）
    if server_ok and not _is_connect_mode(cfg) and _FOREIGN_SERVER_ROOT is None:
        port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
        try:
            rep = _post(port, "/repair", {"max_records": 200}, timeout=POST_TIMEOUT)
            cnt = int(rep.get("count", 0))
            if cnt > 0:
                print(f"N3MC: Repaired {cnt} record(s)", file=sys.stderr)
        except Exception as exc:
            print(f"N3MC: /repair in --hook-submit failed: {exc}", file=sys.stderr)

    # 再試行チェック（turn_pending_<session>.txt）
    pending = _read_turn_pending(session_id)
    pending_tid_existing = (
        str(pending["turn_id"]) if isinstance(pending, dict) and pending.get("turn_id") else None
    )
    if is_ag and pending and pending.get("turn_key") == cur_key and pending_tid_existing:
        new_turn_id = pending_tid_existing
        prev_tid_for_rescue = pending.get("prev_turn_id")
        pending_written = True
    else:
        new_turn_id = str(uuid.uuid4())
        # 前ターンの turn_id 更新が未完了のまま残っていれば、前回応答の補完保存先にはその未完了 turn_id を使う
        if pending_tid_existing and pending_tid_existing != prev_turn_id_before:
            prev_tid_for_rescue = pending_tid_existing
        else:
            prev_tid_for_rescue = prev_turn_id_before
        pending_written = _write_turn_pending(
            session_id,
            {
                "turn_id": new_turn_id,
                "turn_key": cur_key,
                "prev_turn_id": prev_tid_for_rescue,
                "turn_id_written": False,
            },
        )

    # 2. 前回応答の補完保存
    prev_reply: Optional[str] = None
    if "last_assistant_message" in payload and payload["last_assistant_message"] is not None:
        cand_reply = exclusion.extract_text(payload["last_assistant_message"])
        if cand_reply and cand_reply.strip():
            prev_reply = cand_reply
    if prev_reply is None:
        if is_ag:
            prev_reply, tr_err = _extract_assistant_for_preinvocation(transcript_path)
        else:
            prev_reply, tr_err = _extract_claude_transcript_assistant(transcript_path)
        if tr_err:
            _append_audit_record(
                {
                    "ts": _utc_now_iso(),
                    "hook": "PreInvocation",
                    "stage": "transcript_unreadable",
                    "reason": tr_err,
                }
            )

    total_failed = 0
    if prev_reply and prev_reply.strip():
        if exclusion.is_turn_excluded(session_id, prev_tid_for_rescue, memory_dir=MEMORY_DIR) or exclusion.has_secrets(
            prev_reply
        ):
            extra_notices.append("The previous reply was excluded from memory (a save refusal or a credential was detected).")
        else:
            rescue_tid = prev_tid_for_rescue or str(uuid.uuid4())
            _, f_cnt = _save_chunked_message(
                prev_reply,
                assistant_role,
                cfg,
                server_ok=server_ok,
                agent_name=agent_name,
                session_id=session_id,
                turn_id=rescue_tid,
            )
            total_failed += f_cnt

    # 3. 検索と描画（例外が起きても Step 4 は必ず実行）
    dedupe_pairs = bool(cfg.get("pair_dedupe_enabled", True))
    try:
        rendered = _do_search_and_render(
            user_text,
            cfg,
            server_ok=server_ok,
            session_id=session_id,
            extra_notices=extra_notices,
            dedupe_pairs=dedupe_pairs,
        )
    except Exception as exc:
        rendered = render_placeholder(
            f"_(memory search unavailable: {type(exc).__name__})_",
            notices=_take_notices() + extra_notices,
        )

    # 4. 新しい turn_id を書き込み、ユーザー発言を保存（画像のみのときも turn_id は更新）
    turn_id_written = _write_turn_id(session_id, new_turn_id)
    if turn_id_written:
        exclusion.clear_empty_turn_skip_marker(session_id, memory_dir=MEMORY_DIR)
        _clear_notice("turn_id_write_failed")
        if user_text and user_text.strip():
            _, f_cnt = _save_chunked_message(
                user_text,
                "user",
                cfg,
                server_ok=server_ok,
                agent_name=agent_name,
                session_id=session_id,
                turn_id=new_turn_id,
            )
            total_failed += f_cnt
        # 完了時のターンキー確定（永続 turn_id が確定し、全チャンク成功または接続先停止での早期終了時のみ）
        if total_failed == 0 or (_is_connect_mode(cfg) and not server_ok):
            if is_ag and cur_key:
                _write_turn_key(session_id, cur_key)
            _delete_turn_pending(session_id)
    else:
        # 永続 turn_id の書き込みに失敗したため完了扱いを避け、再試行可能な pending を保持する
        _append_audit_record(
            {
                "ts": _utc_now_iso(),
                "hook": "PreInvocation",
                "stage": "turn_id_write_failed",
                "pending_written": pending_written,
            }
        )
        if pending_written:
            # pending に新 turn_id が残っているため、ユーザー発言は新 turn_id で保存し、Stop/再試行で復旧可能にする
            if user_text and user_text.strip():
                _, f_cnt = _save_chunked_message(
                    user_text,
                    "user",
                    cfg,
                    server_ok=server_ok,
                    agent_name=agent_name,
                    session_id=session_id,
                    turn_id=new_turn_id,
                )
                total_failed += f_cnt
            notice_msg = (
                "The current turn ID file could not be updated; completion was deferred so the next reply "
                "will not be attached to an earlier turn. Check that the N3MC data folder is writable."
            )
        else:
            # pending も書けない場合は復旧不能なため、ユーザー発言の保存を見送り本文なしで通知する
            notice_msg = (
                "Could not save this turn because the turn ID could not be persisted (the data folder "
                "could not be written). Check that the N3MC data folder is writable."
            )
        _notify("turn_id_write_failed", notice_msg)
        rendered = f"> Note: {notice_msg}\n\n{rendered}"

    _emit_preinvocation_output(rendered, is_ag)
    return 0


def cmd_save_turn() -> int:
    """--save-antigravity-turn / --save-claude-turn: Stop フックから応答を保存する。"""
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    payload = sanitize_surrogates(payload)
    is_ag = _is_antigravity_payload(payload)
    agent_name = "antigravity" if is_ag else "claude-code"
    assistant_role = "assistant" if is_ag else "claude"
    session_id = payload.get("conversationId") if is_ag else payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        session_id = None

    # 重要: turn_id と pending は設定読み込みと ensure_server より前に読む（§4.5）
    # 仮 UUID の発番は除外判定の後に行う（空 turn_id マーカーとの照合を正確にするため）
    raw_turn_id = _read_turn_id(session_id)
    pending = _read_turn_pending(session_id)
    pending_tid = (
        str(pending["turn_id"]) if isinstance(pending, dict) and pending.get("turn_id") else None
    )
    is_unconfirmed_pending = bool(
        pending_tid
        and (
            pending_tid != raw_turn_id
            or (isinstance(pending, dict) and pending.get("turn_id_written") is False)
        )
    )

    # 応答本文の抽出
    reply_text: Optional[str] = None
    if "last_assistant_message" in payload and payload["last_assistant_message"] is not None:
        cand_reply = exclusion.extract_text(payload["last_assistant_message"])
        if cand_reply and cand_reply.strip():
            reply_text = cand_reply
    if reply_text is None:
        tpath = payload.get("transcriptPath") if is_ag else payload.get("transcript_path")
        if isinstance(tpath, str) and tpath:
            if is_ag:
                reply_text, _ = _extract_assistant_for_stop(tpath)
            else:
                reply_text, _ = _extract_claude_transcript_assistant(tpath)

    # 除外チェック（既存 skip マーカー or 保存拒否/資格情報）
    if exclusion.is_turn_excluded(session_id, raw_turn_id, memory_dir=MEMORY_DIR):
        return 0
    if is_unconfirmed_pending and exclusion.is_turn_excluded(session_id, pending_tid, memory_dir=MEMORY_DIR):
        return 0
    effective_tid_for_excl = pending_tid if is_unconfirmed_pending else raw_turn_id
    if exclusion.stop_event_excluded(payload, assistant_text=reply_text):
        if not exclusion.write_skip_marker(session_id, effective_tid_for_excl or "", memory_dir=MEMORY_DIR):
            _append_audit_record(
                {
                    "ts": _utc_now_iso(),
                    "hook": "exclusion",
                    "stage": "exclusion_write_failed",
                    "turn_id_written": False,
                    "marker_written": False,
                    "previous_turn_marked": False,
                }
            )
            _notify(
                "exclusion_write_failed",
                "The exclusion of this turn could not be recorded (the data folder could not be written), "
                "so its reply may still be saved. Check that the N3MC data folder is writable.",
            )
        return 0

    if not reply_text or not reply_text.strip():
        return 0

    if is_unconfirmed_pending:
        # 前回の PreInvocation で永続 turn_id の書き込みが未完了だった場合、古い raw_turn_id は絶対に採用しない
        if not _write_turn_id(session_id, pending_tid):
            _append_audit_record(
                {
                    "ts": _utc_now_iso(),
                    "hook": "Stop",
                    "stage": "turn_id_write_failed",
                }
            )
            _notify(
                "turn_id_write_failed",
                "Could not confirm the current turn ID (the data folder could not be written); "
                "the reply was not saved to avoid attaching it to an earlier turn. "
                "Check that the N3MC data folder is writable.",
            )
            return 1
        exclusion.clear_empty_turn_skip_marker(session_id, memory_dir=MEMORY_DIR)
        _clear_notice("turn_id_write_failed")
        turn_id = pending_tid
    else:
        turn_id = raw_turn_id or str(uuid.uuid4())

    cfg = _load_config()
    server_ok = ensure_server(cfg)
    _, fail_cnt = _save_chunked_message(
        reply_text,
        assistant_role,
        cfg,
        server_ok=server_ok,
        agent_name=agent_name,
        session_id=session_id,
        turn_id=turn_id,
    )
    if fail_cnt == 0 and is_unconfirmed_pending:
        pending_key = pending.get("turn_key") if isinstance(pending, dict) else None
        if is_ag and isinstance(pending_key, str) and pending_key:
            _write_turn_key(session_id, pending_key)
        _delete_turn_pending(session_id)
    return 0 if fail_cnt == 0 else 1


def cmd_run_server() -> int:
    import uvicorn

    cfg, cfg_bytes = _load_config_with_bytes()
    global _SERVER_CONFIG, _SERVER_CODE_VERSION, _SERVER_LISTENING_PORT
    _SERVER_CONFIG = cfg
    _SERVER_CODE_VERSION = compute_code_version(cfg_bytes)
    host = str(cfg.get("bind_host", "127.0.0.1"))
    port = int(cfg.get("server_port", DEFAULT_CONFIG["server_port"]))
    _SERVER_LISTENING_PORT = port

    if host != "127.0.0.1":
        print(
            f"Warning: bind_host is set to '{host}' (not 127.0.0.1). "
            "The N3MC server has no authentication.",
            file=sys.stderr,
        )

    # 自分の PID で PID ファイルを上書き
    try:
        os.makedirs(MEMORY_DIR, exist_ok=True)
        _atomic_write_text(PID_FILE, str(os.getpid()))
    except OSError:
        pass

    try:
        uvicorn.run(app, host=host, port=port, log_level="error")
    finally:
        _remove_pid_if_matches(os.getpid())
    return 0


# --- CLI エントリポイント ---


def main(argv: Optional[Sequence[str]] = None) -> None:
    for _stream_name in ("stdin", "stdout", "stderr"):
        _s = getattr(sys, _stream_name, None)
        if _s is not None and hasattr(_s, "reconfigure"):
            try:
                _s.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        prog="n3mc-free-antigravity",
        description="N3MemoryCore (Antigravity Free Edition) CLI",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--init", action="store_true", help="Initialize data directory and register Antigravity hooks")
    group.add_argument("--buffer", metavar="TEXT", help="Save a record (use '-' for stdin)")
    group.add_argument("--search", metavar="QUERY", help="Search memories")
    group.add_argument("--list", action="store_true", help="List all memories")
    group.add_argument("--recall-thread", metavar="TURN_ID", help="Reconstruct surrounding turns")
    group.add_argument("--show-turn", metavar="TURN_ID", help="Show full text of a turn")
    group.add_argument("--repair", action="store_true", help="Repair unindexed records and run migrations")
    group.add_argument("--reembed", action="store_true", help="Re-embed all records with configured embed_model")
    group.add_argument("--stop", action="store_true", help="Session stop housekeeping")
    group.add_argument("--hook-submit", action="store_true", help="PreInvocation hook handler")
    group.add_argument("--save-antigravity-turn", action="store_true", help="Stop hook reply saver")
    group.add_argument("--save-claude-turn", action="store_true", help="Alias for --save-antigravity-turn")
    group.add_argument("--run-server", action="store_true", help="Run persistent FastAPI server")

    parser.add_argument("--agent-id", dest="agent_id", default=None, help="Agent display name (agent_name)")
    parser.add_argument("--since", default=None, help="Start time bound (YYYY-MM-DD or ISO 8601)")
    parser.add_argument("--until", default=None, help="End time bound (YYYY-MM-DD or ISO 8601)")
    parser.add_argument("--before", type=int, default=2, help="Turns before target in --recall-thread")
    parser.add_argument("--after", type=int, default=2, help="Turns after target in --recall-thread")
    parser.add_argument("--format", choices=("tsv", "jsonl"), default="tsv", help="Output format")
    parser.add_argument("--hook-input", action="store_true", help="Read Stop hook JSON from stdin in --stop")

    args = parser.parse_args(argv)

    rc = 0
    if args.init:
        rc = cmd_init()
    elif args.buffer is not None:
        rc = cmd_buffer(args.buffer, agent_id=args.agent_id)
    elif args.search is not None:
        rc = cmd_search(args.search, since=args.since, until=args.until)
    elif args.list:
        rc = cmd_list(since=args.since, until=args.until, fmt=args.format)
    elif args.recall_thread is not None:
        rc = cmd_recall_thread(args.recall_thread, before=args.before, after=args.after, fmt=args.format)
    elif args.show_turn is not None:
        rc = cmd_show_turn(args.show_turn)
    elif args.repair:
        rc = cmd_repair()
    elif args.reembed:
        rc = cmd_reembed()
    elif args.stop:
        rc = cmd_stop(hook_input=args.hook_input)
    elif args.hook_submit:
        rc = cmd_hook_submit()
    elif args.save_antigravity_turn or args.save_claude_turn:
        rc = cmd_save_turn()
    elif args.run_server:
        rc = cmd_run_server()

    raise SystemExit(rc)


if __name__ == "__main__":
    main()
