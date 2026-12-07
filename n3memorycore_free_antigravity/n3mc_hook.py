"""PreInvocation フックエントリポイント: 除外判定 → audit.log 書き込み → --hook-submit 呼び出し。"""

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
import json
import os
import subprocess
from typing import Any, Dict, Optional

from . import exclusion
from .paths import AUDIT_LOG, MEMORY_DIR, TURN_ID_FILE, python_cmd


def _read_prev_turn_id(session_id: Optional[str]) -> Optional[str]:
    if not session_id:
        path = TURN_ID_FILE
    else:
        import hashlib
        import re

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
            "hook": "PreInvocation",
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

    # Step 0 の前に除外判定（保存拒否・資格情報なら audit.log に残さない）
    skip_audit = False
    audit_payload: Any = parsed
    audit_raw = raw

    if is_json_dict:
        if exclusion.current_event_excluded(parsed):
            skip_audit = True
        elif "last_assistant_message" in parsed and parsed["last_assistant_message"] is not None:
            # 前回応答のみ除外対象（前のターンが skip、または last_assistant_message に秘密・拒否）
            session_id = parsed.get("conversationId") or parsed.get("session_id")
            if not isinstance(session_id, str):
                session_id = None
            prev_tid = _read_prev_turn_id(session_id)
            prev_txt = exclusion.extract_text(parsed["last_assistant_message"])
            if (
                exclusion.is_turn_excluded(session_id, prev_tid, memory_dir=MEMORY_DIR)
                or exclusion.has_secrets(prev_txt)
            ):
                redacted = {k: v for k, v in parsed.items() if k != "last_assistant_message"}
                audit_payload = redacted
                audit_raw = json.dumps(redacted, ensure_ascii=True)
    else:
        if exclusion.is_save_refusal(raw) or exclusion.has_secrets(raw):
            skip_audit = True

    if not skip_audit:
        _write_audit(audit_raw, audit_payload)

    res = subprocess.run(
        [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", "--hook-submit"],
        input=raw,
        text=True,
        encoding="utf-8",
        errors="surrogatepass",
    )
    raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
