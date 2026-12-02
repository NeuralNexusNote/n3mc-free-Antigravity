"""PreInvocation フックエントリ: 除外チェック後に audit.log を追記し、`--hook-submit` を実行する。"""
import os as _os
import sys as _sys

if __name__ == "__main__":
    # 安全なインポートパス: `python -m <package>.<module>` 実行時にカレントディレクトリが
    # sys.path[0] に載るのを防ぐ（ただしこのパッケージ自体があるチェックアウト実行時は除く）。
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

import json
import os
import subprocess
from datetime import datetime, timezone

from . import exclusion
from .paths import AUDIT_LOG, python_cmd

HOOK_NAME = "PreInvocation"
RAW_MAX = 4096


def _audit_raw(raw):
    """--hook-submit と同じ除外ルールで audit.log 向けのテキストを返す。"""
    try:
        payload = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(payload, dict):
        return raw
    if exclusion.current_event_excluded(payload):
        return None
    if exclusion.prev_reply_excluded(payload):
        return json.dumps(exclusion.without_prev_reply(payload), ensure_ascii=False)
    return raw


def _write_audit(raw):
    """Step 0: いかなる処理よりも先に audit.log へ追記する。"""
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = {"raw": raw}
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "hook": HOOK_NAME,
        "raw": raw[:RAW_MAX],
        "payload": payload,
    }
    try:
        os.makedirs(os.path.dirname(AUDIT_LOG), exist_ok=True)
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            # 単独サロゲートでも UTF-8 書き込みエラーにならないよう ensure_ascii=True
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"N3MC: audit.log could not be written ({type(e).__name__}: {e})", file=sys.stderr)


def _run(flag, raw):
    try:
        proc = subprocess.run(
            [*python_cmd(), "-m", "n3memorycore_free_antigravity.n3memory", flag],
            input=raw.encode("utf-8", errors="surrogatepass"),
            check=False,
        )
        return proc.returncode
    except Exception as e:  # noqa: BLE001
        print(f"N3MC: {flag} could not be run ({type(e).__name__}: {e})", file=sys.stderr)
        return 1


def main():
    raw = sys.stdin.read()
    audit = _audit_raw(raw)
    if audit is not None:
        _write_audit(audit)
    return _run("--hook-submit", raw)


if __name__ == "__main__":
    sys.exit(main())
