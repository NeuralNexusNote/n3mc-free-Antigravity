"""Stop フックエントリポイント: 除外判定 → audit.log 書き込み → --save-antigravity-turn → --stop --hook-input。"""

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

import sys

for _stream_name in ("stdin", "stdout", "stderr"):
    _s = getattr(sys, _stream_name, None)
    if _s is not None and hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8")
        except Exception:
            pass

import datetime
import hashlib
import json
import os
import re
import subprocess
from typing import Any, Optional

from . import exclusion
from .paths import AUDIT_LOG, MEMORY_DIR, TURN_ID_FILE, python_cmd


def _is_antigravity_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if "conversationId" in payload or "lastUserInput" in payload:
        return True
    ev = payload.get("hookEventName")
    return isinstance(ev, str) and ev in ("PreInvocation", "Stop", "SessionStart", "PostInvocation")


def _read_current_turn_id(session_id: Optional[str]) -> Optional[str]:
    if not session_id:
        path = TURN_ID_FILE
    else:
        sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
        truncated = sanitized[:64]
        if truncated != session_id:
            suffix = hashlib.sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
            tok = f"{truncated}-{suffix}"
        else:
            tok = truncated
        path = os.path.join(MEMORY_DIR, f"turn_id_{tok}.txt")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _write_audit(raw_stdin: str, payload: Any) -> None:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(AUDIT_LOG)), exist_ok=True)
        record = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "hook": "Stop",
            "raw": raw_stdin[:4096],
            "payload": payload,
        }
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
    except Exception as exc:
        print(f"N3MC: failed to write audit.log: {exc}", file=sys.stderr)


def main() -> None:
    raw = sys.stdin.read()
    parsed: Any = None
    is_json_dict = False
    try:
        parsed = json.loads(raw) if raw.strip() else {}
        if isinstance(parsed, dict):
            is_json_dict = True
    except Exception:
        parsed = {"raw": raw}

    is_ag = _is_antigravity_payload(parsed)

    # 除外判定（監査ログより前）
    skip_audit = False
    if is_json_dict:
        session_id = parsed.get("conversationId") if is_ag else parsed.get("session_id")
        if not isinstance(session_id, str):
            session_id = None
        cur_tid = _read_current_turn_id(session_id)
        reply_txt = (
            exclusion.extract_text(parsed.get("last_assistant_message"))
            if "last_assistant_message" in parsed and parsed.get("last_assistant_message") is not None
            else None
        )
        if not reply_txt:
            tpath = parsed.get("transcriptPath") if is_ag else parsed.get("transcript_path")
            if isinstance(tpath, str) and tpath:
                reply_txt = exclusion.extract_stop_reply_from_transcript(tpath, is_antigravity=is_ag)
        if exclusion.is_turn_excluded(session_id, cur_tid, memory_dir=MEMORY_DIR) or exclusion.stop_event_excluded(
            parsed, assistant_text=reply_txt
        ):
            skip_audit = True
    else:
        if exclusion.has_secrets(raw):
            skip_audit = True

    if not skip_audit:
        _write_audit(raw, parsed)

    # 1. 応答保存（同期・ブロッキング）
    res_save = subprocess.run(
        [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--save-antigravity-turn"],
        input=raw,
        text=True,
        encoding="utf-8",
        errors="surrogatepass",
    )

    # 2. セッション終了クリーンアップ（同期・ブロッキング）
    subprocess.run(
        [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--stop", "--hook-input"],
        input=raw,
        text=True,
        encoding="utf-8",
        errors="surrogatepass",
    )

    if is_ag:
        sys.stdout.write(json.dumps({"decision": "stop"}) + "\n")

    raise SystemExit(res_save.returncode)


if __name__ == "__main__":
    main()
