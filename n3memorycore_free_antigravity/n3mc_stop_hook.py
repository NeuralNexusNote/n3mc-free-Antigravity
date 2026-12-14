"""N3MemoryCore Free for Antigravity — Stop フックエントリポイント."""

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

for _stream_name in ("stdin", "stdout", "stderr"):
    _s = getattr(_sys, _stream_name, None)
    if _s is not None and hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

from . import exclusion
from .paths import AUDIT_LOG, MEMORY_DIR, TURN_ID_FILE, python_cmd

_SESSION_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _session_suffix(session_id: str) -> str:
    cleaned = _SESSION_SAFE_RE.sub("_", session_id)[:64]
    if cleaned != session_id:
        h = hashlib.sha256(session_id.encode("utf-8", errors="replace")).hexdigest()[:16]
        return f"{cleaned}-{h}"
    return cleaned


def _read_current_turn_id(session_id: str | None) -> str | None:
    try:
        mdir = os.path.dirname(AUDIT_LOG) or MEMORY_DIR
        if session_id:
            p = os.path.join(mdir, f"turn_id_{_session_suffix(session_id)}.txt")
        else:
            p = os.path.join(mdir, os.path.basename(TURN_ID_FILE))
        if os.path.isfile(p):
            val = open(p, "r", encoding="utf-8", errors="replace").read().strip()
            return val or None
    except OSError:
        pass
    return None


def _write_audit(raw_text: str, payload: Any) -> None:
    try:
        parent = os.path.dirname(AUDIT_LOG)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "hook": "Stop",
            "raw": raw_text[:4096],
            "payload": payload,
        }
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    except Exception as exc:  # noqa: BLE001
        print(f"N3MC: audit.log write failed: {exc}", file=sys.stderr)


def _run_save_turn(raw_stdin: str) -> int:
    proc = subprocess.run(
        [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--save-antigravity-turn"],
        input=raw_stdin,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return int(proc.returncode)


def _run_stop(raw_stdin: str) -> int:
    proc = subprocess.run(
        [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--stop", "--hook-input"],
        input=raw_stdin,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return int(proc.returncode)


def main() -> int:
    raw_bytes = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8", errors="replace")
    raw_stdin = raw_bytes.decode("utf-8", errors="replace")

    payload: Any
    parsed_dict: dict[str, Any] | None = None
    try:
        parsed = json.loads(raw_stdin)
        payload = parsed
        if isinstance(parsed, dict):
            parsed_dict = parsed
    except Exception:  # noqa: BLE001
        payload = {"raw": raw_stdin}

    skip_audit = False
    if parsed_dict is not None:
        is_ag = exclusion.is_antigravity_payload(parsed_dict)
        sess = parsed_dict.get("conversationId") if is_ag else parsed_dict.get("session_id")
        sess_str = str(sess) if sess else None
        mdir = os.path.dirname(AUDIT_LOG) or MEMORY_DIR
        cur_tid = exclusion.resolve_stop_turn_id(
            sess_str, is_ag, memory_dir=mdir, turn_id_file=TURN_ID_FILE
        )
        should_exclude, _excl_reason = exclusion.evaluate_turn_exclusion(
            parsed_dict,
            sess_str,
            cur_tid,
            for_previous_turn=False,
            memory_dir=mdir,
            notices_file=os.path.join(mdir, "notices.json"),
            audit_log=AUDIT_LOG,
        )
        if should_exclude:
            skip_audit = True
    else:
        if exclusion.has_secrets(raw_stdin):
            skip_audit = True

    if not skip_audit:
        _write_audit(raw_stdin, payload)

    rc = _run_save_turn(raw_stdin)
    _run_stop(raw_stdin)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
