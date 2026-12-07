"""保存拒否・資格情報除外の判定と除外マーカー管理（標準ライブラリと paths のみ使用）。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Iterable, Optional

from . import paths

# Unicode 改行を含む行区切り
_UNICODE_LINEBREAK_RE = re.compile(r"[\r\n\u0085\u2028\u2029]+")
# 先頭に連続する <system-reminder>...</system-reminder>
_LEADING_SYSTEM_REMINDER_RE = re.compile(
    r"^\s*<system-reminder>.*?</system-reminder>\s*",
    re.DOTALL | re.IGNORECASE,
)

# --- テキスト抽出（エントリポイントと --hook-submit で共有） ---


def strip_images(payload: Any) -> str:
    """マルチモーダル配列（type=='text' の部分と文字列要素）からテキストのみを抽出する。"""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        parts: list[str] = []
        for item in payload:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    t = item.get("text")
                    if isinstance(t, str) and t:
                        parts.append(t)
        return "\n".join(parts)
    return ""


def _is_multimodal_block_list(obj: Any) -> bool:
    """空でないリストかつ全要素が文字列の 'type' キーを持つ dict であるとき True。"""
    if not isinstance(obj, list) or not obj:
        return False
    return all(isinstance(el, dict) and isinstance(el.get("type"), str) for el in obj)


def extract_text(raw: Any) -> str:
    """文字列・マルチモーダル配列・マルチモーダル配列の JSON 文字列からテキストを取り出す。"""
    if raw is None:
        return ""
    if isinstance(raw, list):
        return strip_images(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except Exception:
                return raw
            if _is_multimodal_block_list(parsed):
                return strip_images(parsed)
        return raw
    return ""


def strip_leading_system_reminders(text: str) -> str:
    """先頭に続けて並ぶ <system-reminder>...</system-reminder> の塊をすべて取り除く。"""
    if not text:
        return ""
    cur = text
    while True:
        m = _LEADING_SYSTEM_REMINDER_RE.match(cur)
        if not m:
            break
        cur = cur[m.end():]
    return cur.strip()


def extract_user_text(payload: Any) -> str:
    """フックイベント JSON から利用者発言のテキストを取り出し、先頭の system-reminder 塊を除く。"""
    if not isinstance(payload, dict):
        return ""
    raw = payload.get("lastUserInput")
    if raw is None:
        raw = payload.get("prompt")
    if raw is None:
        raw = payload.get("message")
    text = extract_text(raw)
    if text.lstrip().lower().startswith("<system-reminder>"):
        # 閉じタグがある場合だけ除去する
        if "</system-reminder>" in text.lower():
            return strip_leading_system_reminders(text)
    return text


# --- 保存拒否の判定 ---

_JA_REFUSAL_END = r"(?=[。！!？?\r\n\u0085\u2028\u2029]|です(?:[。！!？?\s\r\n\u0085\u2028\u2029]|$)|$)"
_JA_EXPLICIT_REFUSAL_END = r"(?=[。！!？?\s\r\n\u0085\u2028\u2029]|です(?:[。！!？?\s\r\n\u0085\u2028\u2029]|$)|$)"

_EN_REFUSAL_PATTERNS = [
    # "don't / do not / never save/remember/record/store/log/keep this (conversation/turn/reply/...) [in/to memory]"
    # 対象が this/that/it だけのときや保存先・方法が後ろに続く文は除外するため、文末・句読点終端を要求する
    re.compile(
        r"(?:^|[.!?\r\n\u0085\u2028\u2029]\s*)(?:please\s+)?(?:do\s+not|don['’]t|never)\s+"
        r"(?:save|remember|record|store|log|keep)\s+"
        r"(?:(?:this|that)\s+(?:conversation|chat|turn|reply|response|message|exchange|prompt|session)|"
        r"this|that|it|anything|our\s+conversation|my\s+(?:message|reply))"
        r"(?:\s+(?:in|to)\s+memory)?(?=\s*(?:[.!?,;\r\n\u0085\u2028\u2029]|$))",
        re.IGNORECASE,
    ),
    # "off the record"
    re.compile(r"\boff\s+the\s+record\b", re.IGNORECASE),
    # "do not put/keep/save/store/add this/that/it in/to memory"
    re.compile(
        r"\b(?:do\s+not|don['’]t|never)\s+(?:put|keep|save|store|add)\s+(?:this|that|it)\s+(?:in|to)\s+memory\b",
        re.IGNORECASE,
    ),
]

_EN_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:why|how|when|where|what|does|did|do|is|are|was|were|can|could|would|should)\b",
    re.IGNORECASE,
)

# 行内を文単位に分割（日本語の句点・感嘆符・疑問符、英語の .!? + 空白）
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])|(?<=[.!?])\s+")

# 日本語: 実装依頼（関数・コード・結果・ファイル・ログ・ブラウザ等）の除外判定用
# 句点・感嘆符・疑問符・読点・改行を越えない同一節内のみに限定する
_JA_CODE_SUBJECT_RE = re.compile(
    r"(?:この|その|該当の?)?(?:関数|メソッド|クラス|コード|スクリプト|処理|結果|ファイル|データ|値|ログ|変数|配列|オブジェクト|ブラウザ|トークン)"
    r"(?:は|には|を|に|の)[^。！？!?、,\r\n\u0085\u2028\u2029]*(?:保存|記録|記憶)しないで"
)

# 独立した明示的な保存拒否（会話・返答そのものを指す表現・オフレコ）
_JA_EXPLICIT_REFUSAL_PATTERNS = [
    re.compile(
        r"(?:この(?:会話|やり取り|やりとり|ターン|発言|メッセージ|返答|回答|内容|話)|これ|今回|今の(?:話|会話|やり取り))"
        r"(?:の|は|を)?(?:保存|記憶|記録)(?:は|を)?"
        r"(?:しないで(?:ください|ほしい|ね|よ)?|やめて(?:ください)?|止めて(?:ください)?|不要|なし|禁止)"
        + _JA_EXPLICIT_REFUSAL_END
    ),
    re.compile(r"オフレコ(?:で|にして|お願い)"),
]

# 対象を書かずに言い切る表現（文頭から始まり、文末で終わる）
_JA_IMPLICIT_REFUSAL_PATTERNS = [
    re.compile(
        r"^\s*"
        r"(?:(?:記憶に|メモリに)残さないで|覚えないで|記憶しないで|記録しないで|保存しないで)"
        r"(?:ください|ほしい|ね|よ)?"
        + _JA_REFUSAL_END
    ),
]

# 後方互換のための統合リスト
_JA_REFUSAL_PATTERNS = _JA_EXPLICIT_REFUSAL_PATTERNS + _JA_IMPLICIT_REFUSAL_PATTERNS


def _iter_sentences(text: str) -> Iterable[str]:
    """テキストを行区切り（Unicode 改行含む）と文区切りで文単位に分割する。"""
    for line in _UNICODE_LINEBREAK_RE.split(text):
        line = line.strip()
        if not line:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(line):
            sent = sent.strip()
            if sent:
                yield sent


def is_save_refusal(text: str) -> bool:
    """日本語・英語の明示的な保存拒否かを文単位で判定する。質問やコード実装依頼は False。"""
    if not text or not text.strip():
        return False
    for sent in _iter_sentences(text):
        # 英語の疑問文（質問）は英語拒否パターンをスキップ
        is_en_question = (sent.endswith("?") or sent.endswith("？")) and bool(_EN_QUESTION_PREFIX_RE.match(sent))
        if not is_en_question:
            for pat in _EN_REFUSAL_PATTERNS:
                if pat.search(sent):
                    return True
        # 日本語: 独立した明示的拒否は実装依頼より優先する
        for pat in _JA_EXPLICIT_REFUSAL_PATTERNS:
            if pat.search(sent):
                return True
        # 同一節内の実装依頼（関数・ファイル・結果等）は対象省略拒否から除外
        if _JA_CODE_SUBJECT_RE.search(sent):
            continue
        for pat in _JA_IMPLICIT_REFUSAL_PATTERNS:
            if pat.search(sent):
                return True
    return False


# --- 資格情報の判定 ---

_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")

_SERVICE_TOKEN_PATTERNS = [
    re.compile(r"\bsk-(?:ant-[A-Za-z0-9_-]{16,}|proj-[A-Za-z0-9_-]{16,}|[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
]

_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9._~+/=-]{16,})", re.IGNORECASE)

_SECRET_KEY_NAME_RE = re.compile(
    r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|secret[_-]?key|private[_-]?key|secret|password|passwd|pwd|"
    r"token|パスワード|シークレット|APIキー|アクセストークン)",
    re.IGNORECASE,
)

# テキスト中のキー=値 / "key": "value" / key: `value` / パスワード：値 形式
# 英語キー名の直前に英数字・_ を許さない（max_token 等を除外）
_ASSIGNMENT_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:["'`]?)(?P<key>api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"""
    r"""client[_-]?secret|secret[_-]?key|private[_-]?key|secret|password|passwd|pwd|"""
    r"""token|パスワード|シークレット|APIキー|アクセストークン)(?:["'`]?)"""
    r"""\s*(?:[:=：]|は)\s*"""
    r"""(?P<val>"[^"\r\n]+"|'[^'\r\n]+'|`[^`\r\n]+`|[^\s,;\r\n]+)""",
    re.IGNORECASE,
)

_CODE_FUNC_CALL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*\(")
_CODE_ATTR_CHAIN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")

_DUMMY_PREFIXES = (
    "your_", "your-", "replace_", "replace-", "example", "dummy", "placeholder",
    "changeme", "change_me", "change-me", "redacted", "sample_", "test_key",
    "xxx", "todo", "<",
)

_ENV_REF_RE = re.compile(
    r"^(?:\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%|"
    r"os\.environ|os\.getenv|process\.env|ENV\[)",
    re.IGNORECASE,
)


def _looks_like_secret_value(raw_val: str, *, allow_code_like: bool = False) -> bool:
    """§4.5 の規則に従い、値が『秘密らしい値』かを判定する。"""
    if not raw_val:
        return False
    val = raw_val.strip()
    # 外側の引用符・バッククォートを剥がす
    was_quoted = False
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"', "`"):
        val = val[1:-1].strip()
        was_quoted = True

    # コードの式（関数呼び出し・添字/型注釈・属性参照）は秘密らしい値にしない
    if not allow_code_like and not was_quoted:
        if _CODE_FUNC_CALL_RE.match(val) or val.endswith(")"):
            return False
        if "[" in val and "]" in val:
            return False
        if _CODE_ATTR_CHAIN_RE.fullmatch(val):
            return False

    # 末尾の句読点を落とす
    val = val.rstrip(".,;)]}")
    if len(val) < 6:
        return False
    # 空白や非 ASCII（日本語の説明文など）を含む場合は秘密値ではない
    if any(ch.isspace() or ord(ch) > 127 for ch in val):
        return False
    # 環境変数参照は除外
    if _ENV_REF_RE.match(val):
        return False
    lower = val.lower()
    if any(lower.startswith(p) for p in _DUMMY_PREFIXES):
        return False
    # 同一文字の繰り返し（xxxxxx, ****** 等）はダミー
    if len(set(lower)) <= 2:
        return False

    # §4.5: 6文字以上で、
    # (1) 数字か記号を含む
    has_digit_or_sym = any(not ch.isalpha() for ch in val)
    if has_digit_or_sym:
        return True
    # (2) 語の中で大文字と小文字が混ざる（先頭だけ大文字 Titlecase は普通の語なので除外）
    has_upper = any(ch.isupper() for ch in val)
    has_lower = any(ch.islower() for ch in val)
    if has_upper and has_lower:
        is_title_only = val[0].isupper() and val[1:].islower()
        if not is_title_only:
            return True
    # (3) 16文字以上
    if len(val) >= 16:
        return True
    return False


def has_secrets(text: str) -> bool:
    """テキスト内に秘密鍵・サービストークン・Bearer・秘密らしい代入値があるか判定する。"""
    if not text:
        return False
    if _PRIVATE_KEY_RE.search(text):
        return True
    for pat in _SERVICE_TOKEN_PATTERNS:
        if pat.search(text):
            return True
    for m in _BEARER_RE.finditer(text):
        if _looks_like_secret_value(m.group(1), allow_code_like=True):
            return True
    for m in _ASSIGNMENT_RE.finditer(text):
        if _looks_like_secret_value(m.group("val")):
            return True
    return False


def payload_has_secrets(obj: Any, *, exclude_keys: Iterable[str] = ()) -> bool:
    """イベント JSON 全体（入れ子の dict/list を含む）に資格情報があるか判定する。"""
    excluded = set(exclude_keys)

    def _walk(node: Any, key_name: Optional[str] = None) -> bool:
        if isinstance(node, str):
            if key_name and _SECRET_KEY_NAME_RE.fullmatch(key_name.strip()):
                if _looks_like_secret_value(node):
                    return True
            return has_secrets(node)
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and k in excluded:
                    continue
                if _walk(v, key_name=k if isinstance(k, str) else None):
                    return True
            return False
        if isinstance(node, list):
            for item in node:
                if _walk(item):
                    return True
            return False
        return False

    return _walk(obj)


def current_event_excluded(payload: Any, user_text: Optional[str] = None) -> bool:
    """PreInvocation イベント（今のターン）が除外対象かを判定する。
    last_assistant_message は前ターンの応答なのでここからは除く。
    """
    text = extract_user_text(payload) if user_text is None else user_text
    if is_save_refusal(text) or has_secrets(text):
        return True
    if payload_has_secrets(payload, exclude_keys=("last_assistant_message",)):
        return True
    return False


TRANSCRIPT_TAIL_MAX_BYTES = 5 * 1024 * 1024


def _read_jsonl_tail_dicts(path: str, max_bytes: int = TRANSCRIPT_TAIL_MAX_BYTES) -> list[dict[str, Any]]:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - max_bytes)
        f.seek(start)
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if start > 0 and lines:
        lines = lines[1:]
    objs: list[dict[str, Any]] = []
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


def _resolve_ag_full_content(transcript_path: str, step_index: Any) -> Optional[str]:
    if step_index is None:
        return None
    full_path = os.path.join(os.path.dirname(os.path.abspath(transcript_path)), "transcript_full.jsonl")
    if not os.path.isfile(full_path):
        return None
    try:
        for obj in reversed(_read_jsonl_tail_dicts(full_path)):
            if obj.get("step_index") == step_index:
                c = obj.get("content")
                if isinstance(c, str):
                    return c
    except Exception:
        return None
    return None


def extract_stop_reply_from_transcript(transcript_path: Optional[str], *, is_antigravity: bool) -> Optional[str]:
    """Stop フック用にトランスクリプトから直近の応答テキストを抽出する（標準ライブラリのみ）。"""
    if not transcript_path or not os.path.isfile(transcript_path):
        return None
    try:
        entries = _read_jsonl_tail_dicts(transcript_path)
    except Exception:
        return None

    if is_antigravity:
        last_user_pos = -1
        for i, obj in enumerate(entries):
            if obj.get("type") == "USER_INPUT":
                last_user_pos = i
        search_slice = entries[last_user_pos + 1 :] if last_user_pos >= 0 else entries
        for obj in reversed(search_slice):
            if obj.get("type") == "PLANNER_RESPONSE":
                content = obj.get("content")
                trunc = obj.get("truncated_fields")
                if isinstance(trunc, list) and "content" in trunc:
                    full = _resolve_ag_full_content(transcript_path, obj.get("step_index"))
                    if full is not None:
                        content = full
                if isinstance(content, str) and content.strip():
                    return content
        return None

    for obj in reversed(entries):
        if obj.get("isSidechain") or obj.get("isMeta"):
            continue
        if obj.get("type") != "assistant":
            continue
        msg = obj.get("message")
        raw_content = msg.get("content") if isinstance(msg, dict) else obj.get("content")
        txt = extract_text(raw_content)
        if not txt or not txt.strip():
            continue
        stripped = txt.lstrip()
        if (
            stripped.startswith("[Request interrupted by user")
            or stripped.startswith("<command-")
            or stripped.startswith("<local-command-")
        ):
            continue
        return txt
    return None


def stop_event_excluded(payload: Any, assistant_text: Optional[str] = None) -> bool:
    """Stop イベントの応答が資格情報（または利用者発言の保存拒否）により除外対象かを判定する。
    返答本文には保存拒否の判定をかけない（§4.5）。
    """
    if isinstance(payload, dict):
        user_txt = extract_user_text(payload)
        if user_txt and is_save_refusal(user_txt):
            return True
    if assistant_text and has_secrets(assistant_text):
        return True
    if payload_has_secrets(payload):
        return True
    return False


# --- 除外マーカー管理 ---


def skip_marker_path(session_id: Optional[str], turn_id: Optional[str], memory_dir: Optional[str] = None) -> str:
    """(session_id, turn_id) に対応する .memory/skip_<sha256> のパスを返す。"""
    mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
    raw = f"{session_id or ''}\x00{turn_id or ''}".encode("utf-8", errors="surrogatepass")
    digest = hashlib.sha256(raw).hexdigest()
    return os.path.join(mdir, f"skip_{digest}")


def write_skip_marker(session_id: Optional[str], turn_id: Optional[str], memory_dir: Optional[str] = None) -> bool:
    """除外マーカーファイルを作成する。成功で True、失敗で False。"""
    try:
        mdir = memory_dir if memory_dir is not None else paths.MEMORY_DIR
        os.makedirs(mdir, exist_ok=True)
        path = skip_marker_path(session_id, turn_id, memory_dir=mdir)
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return True
    except Exception:
        return False


def clear_empty_turn_skip_marker(session_id: Optional[str], memory_dir: Optional[str] = None) -> None:
    """新しい turn_id の書き込み成功時に、古い空 turn_id フォールバックマーカーがあれば削除する。"""
    path = skip_marker_path(session_id, "", memory_dir=memory_dir)
    if os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def is_turn_excluded(session_id: Optional[str], turn_id: Optional[str], memory_dir: Optional[str] = None) -> bool:
    """turn_id が 'skip-' で始まるか、対応する (session_id, turn_id) の skip_ マーカーが存在すれば True。
    注意: turn_id が非空の通常ターンでは空文字マーカーを参照しない（セッション全体の誤除外を防止）。
    """
    if turn_id and turn_id.startswith("skip-"):
        return True
    path = skip_marker_path(session_id, turn_id, memory_dir=memory_dir)
    if os.path.exists(path):
        return True
    return False
