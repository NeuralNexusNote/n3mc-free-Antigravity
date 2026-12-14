"""保存拒否と資格情報の除外判定（標準ライブラリと paths のみ使用）."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from . import paths

EXCLUSION_NOTICE = (
    "This turn was excluded from memory (a save refusal or a credential was detected)."
)
EXCLUSION_WRITE_FAILED_NOTICE = (
    "The exclusion of this turn could not be recorded (the data folder could not be written), "
    "so its reply may still be saved. Check that the N3MC data folder is writable."
)

# 先頭の <system-reminder>...</system-reminder> ブロック除去
_LEADING_SYSTEM_REMINDER_RE = re.compile(
    r"^\s*<system-reminder>.*?</system-reminder>\s*",
    re.DOTALL | re.IGNORECASE,
)

# 文分割（改行・Unicode 改行・日本語句点・英語文末記号）
_SENTENCE_SPLIT_RE = re.compile(
    r"[\r\n\u2028\u2029\u0085]+|(?<=[。！？])|(?<=[.!?])\s+"
)

# 日本語：明示的な保存拒否（節単位の線形走査で O(N) 保証）
_JA_CONV_SUBJECT_RE = re.compile(
    r"(?:この(?:会話|やりと?り|チャット|ターン|発言|メッセージ|返答|応答|内容|話)|"
    r"いまの(?:会話|話|内容)|今の(?:会話|話|内容)|"
    r"オフレコ|秘密にして|内緒にして)"
)
_JA_REFUSAL_VERB_RE = re.compile(
    r"(?:保存(?:は)?(?:やめて|しないで|しない|するな|不要|なし|禁止)|"
    r"記憶(?:は)?(?:しないで|やめて|するな|しない)|"
    r"覚え(?:ないで|るな)|記録(?:は)?(?:しないで|やめて|するな))"
)
_JA_END_REFUSAL_RE = re.compile(
    r"(?:保存(?:は)?(?:やめて|しないで|するな)(?:ください|下さい|くれ)?|"
    r"覚え(?:ないで|るな)(?:ください|下さい|くれ)?|"
    r"記憶(?:しないで|やめて)(?:ください|下さい|くれ)?|"
    r"記録(?:しないで|やめて)(?:ください|下さい|くれ)?)"
    r"\s*[。！!？?]*$"
)
_JA_OFF_RECORD_RE = re.compile(r"(?:オフレコ(?:で|にして|お願い)|off\s+the\s+record)", re.IGNORECASE)

# 日本語：同一節内の実装・ファイル出力依頼（コード・ファイル・ログ・DB 等への保存禁止）
_JA_CODE_SUBJECT_RE = re.compile(
    r"(?:関数|メソッド|コード|プログラム|スクリプト|テスト|処理|結果|出力|データ|"
    r"ファイル|一時ファイル|ログ|ディスク|DB|データベース|キャッシュ|変数|状態|"
    r"平文|テキスト|JSON|CSV|標準出力|メモリ上)"
)
_JA_CLAUSE_SPLIT_RE = re.compile(r"[、,，\r\n\u2028\u2029\u0085。！？]")

# 英語：明示的な保存拒否（ストレート/カーリーアポストロフィ対応）
_EN_APOS = r"['’]"
_EN_NEG = rf"(?:do\s+not|don{_EN_APOS}t|never|please\s+do\s+not|please\s+don{_EN_APOS}t|stop)"
_EN_VERB = r"(?:save|store|record|remember|log|keep)"
_EN_CONV_TARGET = (
    r"(?:this\s+(?:conversation|chat|turn|message|prompt|reply|response|exchange|session)|"
    r"these\s+(?:messages|turns)|our\s+conversation|what\s+i\s+(?:just\s+)?said)"
)
_EN_BARE_TARGET_END = r"(?:this|it)\s*(?:to\s+memory|in\s+memory)?\s*[.!]*$"
_EN_EXPLICIT_CONV_REFUSAL_RE = re.compile(
    rf"\b{_EN_NEG}\s+{_EN_VERB}\s+{_EN_CONV_TARGET}\b|"
    r"\boff\s+the\s+record\b|"
    r"\bforget\s+this\s+(?:conversation|turn|message|chat)\b",
    re.IGNORECASE,
)
_EN_BARE_REFUSAL_RE = re.compile(
    rf"\b{_EN_NEG}\s+{_EN_VERB}\s+{_EN_BARE_TARGET_END}",
    re.IGNORECASE,
)
_EN_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:why|how|when|where|what|does|do|did|is|are|can|could|should|would)\b",
    re.IGNORECASE,
)
_EN_NON_CONV_DEST_RE = re.compile(
    r"\b(?:to\s+disk|to\s+a?\s*file|in\s+plain\s*text|in\s+the\s+file|to\s+stdout|in\s+a\s+temp(?:orary)?\s+file)\b",
    re.IGNORECASE,
)

# 資格情報パターン
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_SERVICE_TOKEN_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_\-]{16,}|"
    r"sk-ant-[A-Za-z0-9_\-]{16,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"gho_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_\-]{20,}|"
    r"xox[baprs]-[0-9A-Za-z\-]{16,}"
    r")\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9._\-+/=]{12,})\b", re.IGNORECASE)

# キー名 + 区切り（= / : / ：）の頭部（値本体は括弧・引用符の対応を見て線形抽出し A1/A2 を両立）
_SECRET_KEY_HEAD_RE = re.compile(
    r'(?:(?<![A-Za-z0-9_])["\'`]?'
    r'(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|'
    r'client[_-]?secret|secret[_-]?key|private[_-]?key|token|secret|password|passwd|pwd)'
    r'["\'`]?'
    r'|パスワード|シークレット|APIキー|アクセストークン|秘密鍵)'
    r'[ \t]*(?:[:：=])[ \t]*',
    re.IGNORECASE,
)

# ダミー・環境変数・コード式パターン（秘密とみなさない）
_ENV_REF_RE = re.compile(
    r"^(?:\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%|os\.environ\b|process\.env\b|env\.)",
    re.IGNORECASE,
)
_DUMMY_RE = re.compile(
    r"^(?:x{4,}|\*{4,}|<[^>]+>|your[_-]?[a-z0-9_-]+|changeme|placeholder|example|dummy|test|none|null|true|false|redacted)$",
    re.IGNORECASE,
)
_IDENT_LOWER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_IDENT_TITLE_RE = re.compile(r"^[A-Z][a-z0-9_]*$")
_IDENT_UPPER_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_IDENT_ANY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLAIN_WORD_RE = re.compile(r"^(?:[a-z]+|[A-Z]+|[A-Z][a-z]+)$")
_NON_SECRET_JA_RE = re.compile(r"(?:環境変数|設定ファイル|から読|を参照|を入力|は不要|なし)")


def _is_clean_code_ident(seg: str) -> bool:
    """JWT 等のランダム混在文字列を除いた通常のコード識別子か O(len) で判定する."""
    return bool(
        _IDENT_LOWER_RE.match(seg)
        or _IDENT_UPPER_RE.match(seg)
        or _IDENT_TITLE_RE.match(seg)
    )


def _is_code_expression(val: str) -> bool:
    """関数呼び出し・添字・型注記・属性チェーンなどのコード式か 1 回の線形走査で判定する."""
    s = (val or "").strip()
    n = len(s)
    if n < 2:
        return False
    if not (s[0].isalpha() or s[0] == "_"):
        return False

    # 先頭の識別子チェーン（a.b.c）を走査
    i = 0
    segs: list[str] = []
    while i < n:
        start = i
        if not (s[i].isalpha() or s[i] == "_"):
            return False
        i += 1
        while i < n and (s[i].isalnum() or s[i] == "_"):
            i += 1
        segs.append(s[start:i])
        if i < n and s[i] == ".":
            i += 1
            if i >= n:
                return False
            continue
        break

    # 識別子チェーンのみで終わる場合: 2 セグメント以上かつ全セグメントが通常識別子なら属性参照
    if i == n:
        return len(segs) >= 2 and all(_is_clean_code_ident(seg) for seg in segs)

    # 括弧呼び出し・添字・型注記（例: fn(a, b), Dict[str, Any], resp.json()["token"]）
    if s[i] not in "([":
        return False

    has_group = False
    while i < n:
        ch = s[i]
        if ch in "([":
            open_ch = ch
            close_ch = ")" if ch == "(" else "]"
            depth = 1
            in_quote: str | None = None
            i += 1
            while i < n and depth > 0:
                c = s[i]
                if in_quote is not None:
                    if c == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if c == in_quote:
                        in_quote = None
                else:
                    if c in ("'", '"'):
                        in_quote = c
                    elif c == open_ch:
                        depth += 1
                    elif c == close_ch:
                        depth -= 1
                i += 1
            if depth != 0 or in_quote is not None:
                return False
            has_group = True
        elif ch == ".":
            i += 1
            if i >= n or not (s[i].isalpha() or s[i] == "_"):
                return False
            while i < n and (s[i].isalnum() or s[i] == "_"):
                i += 1
        else:
            return False
    return has_group


def _extract_assigned_value(text: str, start: int) -> str:
    """代入区切りの直後から、引用符・括弧の対応を見て値またはコード式全体を線形抽出する."""
    n = len(text)
    if start >= n or text[start] in "\r\n":
        return ""
    first = text[start]
    if first in ('"', "'", "`"):
        q = first
        i = start + 1
        while i < n and text[i] not in "\r\n":
            if text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if text[i] == q:
                return text[start + 1 : i]
            i += 1
        return text[start + 1 : i]

    i = start
    depth_p = 0
    depth_b = 0
    depth_c = 0
    in_quote: str | None = None
    while i < n and text[i] not in "\r\n":
        c = text[i]
        if in_quote is not None:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == in_quote:
                in_quote = None
            i += 1
            continue
        if c in ("'", '"'):
            if depth_p + depth_b + depth_c > 0:
                in_quote = c
                i += 1
                continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            if depth_p == 0:
                break
            depth_p -= 1
        elif c == "[":
            depth_b += 1
        elif c == "]":
            if depth_b == 0:
                break
            depth_b -= 1
        elif c == "{":
            depth_c += 1
        elif c == "}":
            if depth_c == 0:
                break
            depth_c -= 1
        elif depth_p == 0 and depth_b == 0 and depth_c == 0:
            if c in " \t,;":
                break
        i += 1
    return text[start:i]


def strip_images(payload: Any) -> str:
    """マルチモーダル配列から text パートだけを抽出し、文字列はそのまま返す."""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        parts: list[str] = []
        for item in payload:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _is_multimodal_array(obj: Any) -> bool:
    return (
        isinstance(obj, list)
        and len(obj) > 0
        and all(isinstance(el, dict) and isinstance(el.get("type"), str) for el in obj)
    )


def extract_text(raw_prompt: Any) -> str:
    """フック入力の prompt / lastUserInput からテキストを抽出する."""
    if raw_prompt is None:
        return ""
    if isinstance(raw_prompt, list):
        return strip_images(raw_prompt)
    if isinstance(raw_prompt, str):
        stripped = raw_prompt.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except Exception:  # noqa: BLE001
                return raw_prompt
            if _is_multimodal_array(parsed):
                return strip_images(parsed)
        return raw_prompt
    return ""


def strip_leading_system_reminders(text: str) -> str:
    """先頭に連続する <system-reminder>...</system-reminder> ブロックを取り除く."""
    if not text:
        return ""
    cur = text
    while True:
        m = _LEADING_SYSTEM_REMINDER_RE.match(cur)
        if not m:
            break
        cur = cur[m.end():]
    return cur.strip()


def extract_user_text(payload: dict[str, Any]) -> str:
    """ペイロードからユーザー発言本文を取り出し、先頭 system-reminder を除去する."""
    if not isinstance(payload, dict):
        return ""
    raw = payload.get("lastUserInput")
    if raw is None:
        raw = payload.get("prompt")
    if raw is None:
        raw = payload.get("message")
    text = extract_text(raw)
    if text.lstrip().lower().startswith("<system-reminder>"):
        # 閉じタグがない場合は除去せずそのまま返す（システム入力としてスキップさせる）
        if "</system-reminder>" in text.lower():
            return strip_leading_system_reminders(text)
    return text


def _is_secret_looking_value(val: str) -> bool:
    v = (val or "").strip()
    if len(v) < 6:
        return False
    if _ENV_REF_RE.match(v) or _DUMMY_RE.match(v) or _NON_SECRET_JA_RE.search(v):
        return False
    if _is_code_expression(v):
        return False
    if len(v) < 16 and _PLAIN_WORD_RE.match(v):
        return False
    # 16文字以上、数字または記号を含む、または大文字小文字が混在
    if len(v) >= 16:
        return True
    has_digit_or_sym = bool(re.search(r"[0-9_\-!@#$%^&*+=/?~]", v))
    has_mixed_case = bool(re.search(r"[a-z]", v) and re.search(r"[A-Z]", v) and not re.match(r"^[A-Z][a-z]+$", v))
    return has_digit_or_sym or has_mixed_case


def has_secrets(text: str) -> bool:
    """文字列に秘密情報・資格情報が含まれるか判定する."""
    if not text or not isinstance(text, str):
        return False
    if _PRIVATE_KEY_RE.search(text):
        return True
    if _SERVICE_TOKEN_RE.search(text):
        return True
    for m in _BEARER_RE.finditer(text):
        if _is_secret_looking_value(m.group(1)):
            return True
    for m in _SECRET_KEY_HEAD_RE.finditer(text):
        val = _extract_assigned_value(text, m.end())
        if _is_secret_looking_value(val):
            return True
    return False


def _is_sentence_save_refusal(sentence: str) -> bool:
    s = sentence.strip()
    if not s:
        return False
    # 英語の疑問文（Why does the hook never save ...?）は拒否ではない
    if _EN_QUESTION_PREFIX_RE.match(s) and s.endswith("?"):
        return False
    # 英語：会話を名指しした明示的拒否（this conversation 等）は保存先指定語より優先する
    if _EN_EXPLICIT_CONV_REFUSAL_RE.search(s):
        return True
    # 英語の保存先指定（Don't save it to disk, ... / Never store it in plain text.）は拒否ではない
    if _EN_NON_CONV_DEST_RE.search(s):
        return False
    if _EN_BARE_REFUSAL_RE.search(s):
        return True
    # 日本語：節単位の線形走査で明示的な会話・応答の保存拒否を優先判定
    if _JA_OFF_RECORD_RE.search(s):
        return True
    has_conv_subject = False
    for clause in _JA_CLAUSE_SPLIT_RE.split(s):
        if not clause:
            continue
        c_has_conv = bool(_JA_CONV_SUBJECT_RE.search(clause))
        if c_has_conv:
            has_conv_subject = True
            if _JA_REFUSAL_VERB_RE.search(clause):
                return True
    if _JA_END_REFUSAL_RE.search(s):
        if not has_conv_subject:
            for clause in _JA_CLAUSE_SPLIT_RE.split(s):
                if re.search(r"(?:保存|記憶|記録|覚え)", clause) and _JA_CODE_SUBJECT_RE.search(clause):
                    return False
        return True
    return False


def is_save_refusal(text: str) -> bool:
    """ユーザー発言に保存拒否の指示が含まれるか文ごとに判定する."""
    if not text or not isinstance(text, str):
        return False
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if _is_sentence_save_refusal(sentence):
            return True
    return False


def _iter_strings(obj: Any, skip_keys: set[str] | None = None):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if skip_keys and k in skip_keys:
                continue
            if isinstance(k, str) and isinstance(v, str):
                yield f"{k}: {v}"
            yield from _iter_strings(v, skip_keys=skip_keys)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item, skip_keys=skip_keys)


def payload_has_secrets(payload: Any, *, skip_keys: set[str] | None = None) -> bool:
    """ペイロード内の全文字列（入れ子・キー値ペア含む）に資格情報があるか調べる."""
    for s in _iter_strings(payload, skip_keys=skip_keys):
        if has_secrets(s):
            return True
    return False


def current_event_excluded(payload: dict[str, Any], user_text: str | None = None) -> bool:
    """PreInvocation イベント（発言＋イベント他項目、last_assistant_message除く）が除外対象か判定する."""
    text = extract_user_text(payload) if user_text is None else user_text
    if is_save_refusal(text):
        return True
    if has_secrets(text):
        return True
    if isinstance(payload, dict) and payload_has_secrets(payload, skip_keys={"last_assistant_message"}):
        return True
    return False


def skip_marker_path(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> str:
    """除外マーカーファイル `.memory/skip_<sha256>` のパスを返す."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    raw = f"{session_id or ''}\x00{turn_id or ''}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(raw).hexdigest()
    return os.path.join(mdir, f"skip_{digest}")


def compact_skip_marker_path(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> str:
    """長いパス環境向けの短い除外マーカー `.memory/x_<sha256[:12]>` のパスを返す."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    raw = f"{session_id or ''}\x00{turn_id or ''}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return os.path.join(mdir, f"x_{digest}")


def session_exclusion_flag_path(session_id: str | None, memory_dir: str | None = None) -> str:
    """セッション単位の未確定除外フラグ `.memory/xe_<sha256[:12]>` のパスを返す."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    raw = (session_id or "").encode("utf-8", errors="replace")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return os.path.join(mdir, f"xe_{digest}")


def disconnected_marker_path(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> str:
    """接続不通ターンのマーカー `.memory/d_<sha256[:16]>` のパスを返す."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    raw = f"{session_id or ''}\x00{turn_id or ''}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return os.path.join(mdir, f"d_{digest}")


def write_skip_marker(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> bool:
    """除外マーカーを作成する. 成功すれば True."""
    try:
        mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
        os.makedirs(mdir, exist_ok=True)
        path = skip_marker_path(session_id, turn_id, memory_dir=mdir)
        with open(path, "wb"):
            pass
        return True
    except OSError:
        return False


def write_compact_skip_marker(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> bool:
    """短い補助除外マーカーを作成する. 成功すれば True."""
    try:
        mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
        os.makedirs(mdir, exist_ok=True)
        path = compact_skip_marker_path(session_id, turn_id, memory_dir=mdir)
        with open(path, "wb"):
            pass
        return True
    except OSError:
        return False


def write_session_exclusion_flag(session_id: str | None, memory_dir: str | None = None) -> bool:
    """セッション単位の未確定除外フラグを作成する."""
    try:
        mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
        os.makedirs(mdir, exist_ok=True)
        path = session_exclusion_flag_path(session_id, memory_dir=mdir)
        with open(path, "wb"):
            pass
        return True
    except OSError:
        return False


def clear_session_exclusion_flag(session_id: str | None, memory_dir: str | None = None) -> None:
    """セッション単位の未確定除外フラグおよび空 turn_id の補助マーカーを削除する."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    for p in (
        session_exclusion_flag_path(session_id, memory_dir=mdir),
        compact_skip_marker_path(session_id, "", memory_dir=mdir),
        skip_marker_path(session_id, "", memory_dir=mdir),
    ):
        try:
            if os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


def write_disconnected_marker(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> bool:
    """接続不通ターンマーカーを作成する."""
    try:
        mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
        os.makedirs(mdir, exist_ok=True)
        path = disconnected_marker_path(session_id, turn_id, memory_dir=mdir)
        with open(path, "wb"):
            pass
        return True
    except OSError:
        return False


def clear_disconnected_marker(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> None:
    """接続不通ターンマーカーを削除する."""
    try:
        p = disconnected_marker_path(session_id, turn_id, memory_dir=memory_dir)
        if os.path.exists(p):
            os.unlink(p)
    except OSError:
        pass


def is_turn_disconnected(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> bool:
    """指定された (session_id, turn_id) が接続不通（監査のみ）ターンか判定する."""
    if isinstance(turn_id, str) and turn_id.startswith("disconnected-"):
        return True
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    try:
        if os.path.exists(disconnected_marker_path(session_id, turn_id, memory_dir=mdir)):
            return True
        if not turn_id and os.path.exists(disconnected_marker_path(session_id, "", memory_dir=mdir)):
            return True
    except OSError:
        return False
    return False


def is_turn_excluded(session_id: str | None, turn_id: str | None, memory_dir: str | None = None) -> bool:
    """指定された (session_id, turn_id) が除外対象か判定する."""
    if isinstance(turn_id, str) and turn_id.startswith("skip-"):
        return True
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    try:
        if os.path.exists(skip_marker_path(session_id, turn_id, memory_dir=mdir)):
            return True
        if os.path.exists(compact_skip_marker_path(session_id, turn_id, memory_dir=mdir)):
            return True
        if not turn_id and os.path.exists(session_exclusion_flag_path(session_id, memory_dir=mdir)):
            return True
        return False
    except OSError:
        return False


_SESSION_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_TRANSCRIPT_MAX_BYTES = 5 * 1024 * 1024


def _session_suffix(session_id: str) -> str:
    cleaned = _SESSION_SAFE_RE.sub("_", session_id)[:64]
    if cleaned != session_id:
        h = hashlib.sha256(session_id.encode("utf-8", errors="replace")).hexdigest()[:16]
        return f"{cleaned}-{h}"
    return cleaned


def is_antigravity_payload(payload: dict[str, Any]) -> bool:
    """ペイロードが Antigravity 形式かどうか判定する."""
    if "conversationId" in payload or "lastUserInput" in payload:
        return True
    return payload.get("hookEventName") in {"PreInvocation", "Stop", "SessionStart", "PostInvocation"}


def resolve_stop_turn_id(
    session_id: str | None,
    is_antigravity: bool,
    memory_dir: str | None = None,
    turn_id_file: str | None = None,
) -> str | None:
    """Stop 時点の実効 turn_id（未確定 turn_pending があれば優先）を返す."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    tfile = turn_id_file if turn_id_file is not None else paths.TURN_ID_FILE
    tid_from_file: str | None = None
    try:
        p = (
            os.path.join(mdir, f"turn_id_{_session_suffix(session_id)}.txt")
            if session_id
            else os.path.join(mdir, os.path.basename(tfile))
        )
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                val = f.read().strip()
            tid_from_file = val or None
    except OSError:
        tid_from_file = None

    if is_antigravity:
        suffix = _session_suffix(session_id) if session_id else "default"
        pending_path = os.path.join(mdir, f"turn_pending_{suffix}.txt")
        try:
            if os.path.isfile(pending_path):
                with open(pending_path, "r", encoding="utf-8", errors="replace") as f:
                    raw = f.read().strip()
                if raw.startswith("{"):
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and obj.get("turn_id") and obj.get("turn_id") != tid_from_file:
                        return str(obj["turn_id"])
                elif raw and raw != tid_from_file:
                    return raw
        except Exception:  # noqa: BLE001
            pass

    return tid_from_file


def _read_tail_lines_lf(path: str) -> list[str]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size > _TRANSCRIPT_MAX_BYTES:
            f.seek(size - _TRANSCRIPT_MAX_BYTES)
            data = f.read()
            nl = data.find(b"\n")
            if nl != -1:
                data = data[nl + 1 :]
        else:
            data = f.read()
    text = data.decode("utf-8", errors="replace")
    return [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n") if ln.strip()]


def _extract_ag_stop_reply(transcript_path: str) -> str:
    if not os.path.isfile(transcript_path):
        return ""
    try:
        rows = [
            obj
            for ln in _read_tail_lines_lf(transcript_path)
            if isinstance((obj := json.loads(ln)), dict)
        ]
    except Exception:  # noqa: BLE001
        rows = []
        try:
            for ln in _read_tail_lines_lf(transcript_path):
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except Exception:  # noqa: BLE001
                    continue
        except OSError:
            return ""
    last_user_idx = -1
    for i, r in enumerate(rows):
        if r.get("type") == "USER_INPUT":
            last_user_idx = i
    target = rows[last_user_idx + 1 :] if last_user_idx >= 0 else rows
    for r in reversed(target):
        if r.get("type") == "PLANNER_RESPONSE":
            content = r.get("content")
            trunc = r.get("truncated_fields")
            if isinstance(trunc, list) and "content" in trunc:
                full_path = os.path.join(os.path.dirname(os.path.abspath(transcript_path)), "transcript_full.jsonl")
                if os.path.isfile(full_path):
                    try:
                        for fln in _read_tail_lines_lf(full_path):
                            try:
                                fobj = json.loads(fln)
                            except Exception:  # noqa: BLE001
                                continue
                            if isinstance(fobj, dict) and fobj.get("step_index") == r.get("step_index"):
                                fc = fobj.get("content")
                                if isinstance(fc, str):
                                    content = fc
                                    break
                    except OSError:
                        pass
            if isinstance(content, str) and content.strip():
                return content
    return ""


def _extract_cc_stop_reply(transcript_path: str) -> str:
    if not os.path.isfile(transcript_path):
        return ""
    try:
        lines = _read_tail_lines_lf(transcript_path)
    except OSError:
        return ""
    entries: list[dict[str, Any]] = []
    for ln in lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                entries.append(obj)
        except Exception:  # noqa: BLE001
            continue
    for e in reversed(entries):
        if e.get("isSidechain") or e.get("isMeta"):
            continue
        if e.get("type") == "user":
            msg = e.get("message")
            c = msg.get("content") if isinstance(msg, dict) else e.get("content")
            if isinstance(c, list) and c and all(isinstance(p, dict) and p.get("type") == "tool_result" for p in c):
                continue
            return ""
        if e.get("type") == "assistant":
            msg = e.get("message")
            c = msg.get("content") if isinstance(msg, dict) else e.get("content")
            if isinstance(c, list):
                texts = [
                    p["text"]
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) and p["text"].strip()
                ]
                if texts:
                    return texts[-1]
            elif isinstance(c, str) and c.strip():
                return c
    return ""


def extract_stop_reply_text(payload: dict[str, Any]) -> str:
    """Stop ペイロードまたはトランスクリプトからアシスタント応答テキストを抽出する."""
    if not isinstance(payload, dict):
        return ""
    if payload.get("last_assistant_message") is not None:
        return strip_images(payload.get("last_assistant_message"))
    is_ag = is_antigravity_payload(payload)
    tpath = payload.get("transcriptPath") if is_ag else payload.get("transcript_path")
    if not isinstance(tpath, str) or not tpath:
        return ""
    return _extract_ag_stop_reply(tpath) if is_ag else _extract_cc_stop_reply(tpath)


_USER_REQUEST_TAG_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)


def _clean_ag_user_content(content: str) -> str:
    s = content or ""
    m = _USER_REQUEST_TAG_RE.search(s)
    if m:
        s = m.group(1)
    else:
        meta_idx = s.find("<ADDITIONAL_METADATA>")
        if meta_idx != -1:
            s = s[:meta_idx]
    return strip_leading_system_reminders(s).strip()


def _load_full_step_content_ex(transcript_path: str, step_index: Any) -> str | None:
    full_path = os.path.join(os.path.dirname(os.path.abspath(transcript_path)), "transcript_full.jsonl")
    if not os.path.isfile(full_path):
        return None
    try:
        for fln in _read_tail_lines_lf(full_path):
            try:
                fobj = json.loads(fln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(fobj, dict) and fobj.get("step_index") == step_index:
                fc = fobj.get("content")
                if isinstance(fc, str):
                    return fc
    except OSError:
        return None
    return None


def _extract_ag_turn_user_input(transcript_path: str, *, for_previous_turn: bool = False) -> tuple[str | None, bool]:
    """Antigravity の transcript.jsonl から対象ターンの USER_INPUT 本文を抽出する."""
    if not os.path.isfile(transcript_path):
        return None, False
    rows: list[dict[str, Any]] = []
    try:
        for ln in _read_tail_lines_lf(transcript_path):
            try:
                obj = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except OSError:
        return None, False

    user_indices = [i for i, r in enumerate(rows) if r.get("type") == "USER_INPUT"]
    if for_previous_turn:
        if len(user_indices) < 2:
            return None, False
        target_row = rows[user_indices[-2]]
    else:
        if not user_indices:
            return None, False
        target_row = rows[user_indices[-1]]

    content = target_row.get("content")
    trunc = target_row.get("truncated_fields")
    if isinstance(trunc, list) and "content" in trunc:
        full_c = _load_full_step_content_ex(transcript_path, target_row.get("step_index"))
        if full_c is not None:
            content = full_c
    if not isinstance(content, str):
        return "", True
    return _clean_ag_user_content(content), True


def _extract_cc_turn_user_input(transcript_path: str, *, for_previous_turn: bool = False) -> tuple[str | None, bool]:
    """Claude Code 形式の transcript_path から対象ターンのユーザー発言を抽出する."""
    if not os.path.isfile(transcript_path):
        return None, False
    entries: list[dict[str, Any]] = []
    try:
        for ln in _read_tail_lines_lf(transcript_path):
            try:
                obj = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    except OSError:
        return None, False

    user_texts: list[str] = []
    for e in entries:
        if e.get("isSidechain") or e.get("isMeta"):
            continue
        if e.get("type") != "user":
            continue
        msg = e.get("message")
        c = msg.get("content") if isinstance(msg, dict) else e.get("content")
        if isinstance(c, list) and c and all(isinstance(p, dict) and p.get("type") == "tool_result" for p in c):
            continue
        txt = strip_leading_system_reminders(strip_images(c)).strip()
        if txt:
            user_texts.append(txt)

    if for_previous_turn:
        if len(user_texts) < 2:
            return None, False
        return user_texts[-2], True
    if not user_texts:
        return None, False
    return user_texts[-1], True


def extract_turn_user_input(
    payload: dict[str, Any], *, for_previous_turn: bool = False
) -> tuple[str | None, bool]:
    """ペイロードの transcriptPath/transcript_path から対象ターンのユーザー発言を抽出する."""
    if not isinstance(payload, dict):
        return None, False
    is_ag = is_antigravity_payload(payload)
    tpath = payload.get("transcriptPath") if is_ag else payload.get("transcript_path")
    if not isinstance(tpath, str) or not tpath:
        return None, False
    return (
        _extract_ag_turn_user_input(tpath, for_previous_turn=for_previous_turn)
        if is_ag
        else _extract_cc_turn_user_input(tpath, for_previous_turn=for_previous_turn)
    )


def has_unverified_exclusion_failure(
    session_id: str | None,
    *,
    memory_dir: str | None = None,
    notices_file: str | None = None,
    audit_log: str | None = None,
) -> bool:
    """除外状態の書き込み失敗が未解消のまま残っているか判定する."""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    try:
        if os.path.exists(session_exclusion_flag_path(session_id, memory_dir=mdir)):
            return True
    except OSError:
        pass

    nfile = notices_file if notices_file is not None else os.path.join(mdir, "notices.json")
    try:
        if os.path.isfile(nfile):
            with open(nfile, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if isinstance(data, dict) and "exclusion_write_failed" in data:
                return True
    except Exception:  # noqa: BLE001
        pass

    alog = audit_log if audit_log is not None else os.path.join(mdir, "audit.log")
    try:
        if os.path.isfile(alog):
            tail = _read_tail_lines_lf(alog)[-20:]
            for ln in reversed(tail):
                try:
                    obj = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("stage") == "exclusion_write_failed":
                    return True
                if obj.get("hook") == "PreInvocation" and "payload" in obj:
                    return False
    except Exception:  # noqa: BLE001
        pass
    return False


def evaluate_turn_exclusion(
    payload: dict[str, Any] | None,
    session_id: str | None,
    raw_turn_id: str | None,
    *,
    reply_text: str | None = None,
    for_previous_turn: bool = False,
    memory_dir: str | None = None,
    notices_file: str | None = None,
    audit_log: str | None = None,
) -> tuple[bool, str]:
    """Stop 監査前・保存前・次回前回答補完前の共通除外判定ゲート.

    Returns:
        (should_exclude, reason)
        reason は "" / "turn_excluded" / "user_refusal_or_secret" / "reply_secret" /
        "unverified_exclusion" / "unverified_turn" のいずれか。
    """
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    if is_turn_excluded(session_id, raw_turn_id, memory_dir=mdir):
        return True, "turn_excluded"

    p_dict = payload if isinstance(payload, dict) else {}

    # 同一ターンの USER_INPUT を transcript から抽出し、ユーザー発言に対して拒否・秘密を評価
    turn_user_text, transcript_verified = extract_turn_user_input(
        p_dict, for_previous_turn=for_previous_turn
    )
    if turn_user_text:
        if is_save_refusal(turn_user_text) or has_secrets(turn_user_text):
            return True, "user_refusal_or_secret"

    # Stop ペイロード自体の lastUserInput 拒否・イベント秘密チェック
    if not for_previous_turn and p_dict and current_event_excluded(p_dict):
        return True, "user_refusal_or_secret"

    # 応答本文に対しては資格情報のみ検査（一般的な禁止表現は拒否扱いしない）
    rtxt = reply_text if reply_text is not None else extract_stop_reply_text(p_dict)
    if rtxt and has_secrets(rtxt):
        return True, "reply_secret"

    # ターンおよび除外状態を検証できない場合は安全側に倒して本文の記録を見送る
    if not transcript_verified:
        if has_unverified_exclusion_failure(
            session_id, memory_dir=mdir, notices_file=notices_file, audit_log=audit_log
        ):
            return True, "unverified_exclusion"
        if not for_previous_turn and raw_turn_id is None:
            is_ag = is_antigravity_payload(p_dict)
            tpath = p_dict.get("transcriptPath") if is_ag else p_dict.get("transcript_path")
            if isinstance(tpath, str) and tpath.strip():
                return True, "unverified_turn"

    return False, ""
