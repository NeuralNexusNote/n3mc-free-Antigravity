"""Processing layer: embeddings, ranking, chunking, purify and rendering of the recalled context."""
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone

from .database import (
    get_connection,
    init_db,
    insert_memory,
    search_vector,
    search_fts,
    search_fts_bigram,
    get_all_memories,
    delete_memory,
    count_memories,
    check_exact_duplicate,
    find_unindexed_memories,
    serialize_vector,        # used by /repair
    get_memories_by_turn_id, # used by Q-A pairing
    strip_fts_punctuation,   # used by the /repair FTS migration
    get_vector,
    fts_terms,
    bigram_terms,
    bigram_text,
    fts_index_text,
)

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-base"
MODEL_RETRY_SECONDS = 60

W_COS = 0.7
W_KEYWORD = 0.3
B_SESSION_MATCH = 1.0
B_SESSION_MISMATCH = 0.6
WEAK_MIN_FILTER_SCORE = 1e-6

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

_model = None
_model_name = None
_configured_model = DEFAULT_EMBED_MODEL
_model_failed_at = None
_model_failed_name = None
_model_last_error = None


def set_embed_model(name):
    """Set the model named by config.json (embed_model). There is no environment override."""
    global _configured_model
    _configured_model = name or DEFAULT_EMBED_MODEL


def _load_model(name):
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(name)
    except Exception as load_error:  # noqa: BLE001
        # Hub metadata requests can fail even when the complete model is cached: look for the same
        # model's local snapshot without any network access and load from that path.
        try:
            from huggingface_hub import snapshot_download
            cached_path = snapshot_download(name, local_files_only=True)
        except Exception:  # noqa: BLE001
            raise load_error from None
        return SentenceTransformer(cached_path)


def get_model(name=None):
    """Load the embedding model once. After a failure, raise at once for MODEL_RETRY_SECONDS."""
    global _model, _model_name, _model_failed_at, _model_failed_name, _model_last_error
    name = name or _configured_model
    if _model is not None and _model_name == name:
        return _model
    if (_model_failed_at is not None and _model_failed_name == name
            and time.monotonic() - _model_failed_at < MODEL_RETRY_SECONDS):
        raise RuntimeError(f"embedding model unavailable (retry later): {_model_last_error}")
    try:
        model = _load_model(name)
    except Exception as e:  # noqa: BLE001
        _model_failed_at = time.monotonic()
        _model_failed_name = name
        _model_last_error = f"{type(e).__name__}: {e}"
        print(f"N3MC: the embedding model {name} could not be loaded ({_model_last_error})", file=sys.stderr)
        raise
    _model, _model_name = model, name
    _model_failed_at = None
    return model


def _encode(text, name=None):
    vec = get_model(name).encode(text, normalize_embeddings=True)
    return [float(x) for x in vec]


def embed_passage(content, name=None):
    return _encode("passage: " + content, name)


def embed_query(keyword, name=None):
    return _encode("query: " + keyword, name)


# ---------------------------------------------------------------------------
# Ranking math
# ---------------------------------------------------------------------------

def cosine_sim_from_l2(l2_distance) -> float:
    return max(0.0, 1.0 - (l2_distance ** 2) / 2.0)


def _parse_ts(ts):
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def compute_time_decay(timestamp, half_life_days=90, now=None) -> float:
    dt = _parse_ts(timestamp)
    if dt is None:
        return 1.0
    now = now or datetime.now(timezone.utc)
    days = max(0.0, (now - dt).total_seconds() / 86400.0)
    return 2.0 ** (-days / float(half_life_days))


def keyword_relevance(bm25_score, max_abs, threshold=0.1, small_db=False) -> float:
    """Normalize a raw FTS5 bm25() value (negative = better) into [0, 1]."""
    raw = -float(bm25_score)
    if small_db:
        if max_abs <= 0:
            return 0.0
        return max(0.0, min(1.0, raw / max_abs))
    if abs(bm25_score) < threshold:
        return 0.0
    return max(0.0, min(1.0, raw / max(1.0, max_abs)))


def b_session(record_session, current_session) -> float:
    if current_session is not None and record_session == current_session:
        return B_SESSION_MATCH
    return B_SESSION_MISMATCH


def combined_score(cos_sim, kw, decay, bias):
    filter_score = cos_sim * W_COS + kw * W_KEYWORD
    return filter_score * decay * bias, filter_score


# ---------------------------------------------------------------------------
# Text: surrogates, purify, chunking
# ---------------------------------------------------------------------------

def _sanitize_str(s: str) -> str:
    if not any(0xD800 <= ord(c) <= 0xDFFF for c in s):
        return s
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        o = ord(c)
        if 0xD800 <= o <= 0xDBFF and i + 1 < n and 0xDC00 <= ord(s[i + 1]) <= 0xDFFF:
            out.append(chr(0x10000 + ((o - 0xD800) << 10) + (ord(s[i + 1]) - 0xDC00)))
            i += 2
            continue
        if 0xD800 <= o <= 0xDFFF:
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def sanitize_surrogates(obj):
    """Remove lone surrogates from strings, recursively through dicts and lists."""
    if obj is None:
        return None
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, dict):
        return {sanitize_surrogates(k): sanitize_surrogates(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_surrogates(v) for v in obj]
    return obj


# Fences are whole lines. Opening: up to 3 spaces, 3+ backticks, an optional info string without
# backticks. Closing: only backticks, at least as many as the opening (spaces around allowed).
_FENCE_OPEN_RE = re.compile(r" {0,3}(`{3,})[^`]*")
_FENCE_CLOSE_RE = re.compile(r"[ \t]*(`{3,})[ \t\r]*")
_CODE_OMITTED = "[code omitted]"


def _replace_code_blocks(text):
    """Replace each closed fenced block (opening line .. first closing line) with [code omitted].
    A ``` in the middle of a line, or a shorter ``` line inside code, is not a fence; an opening
    line that is never closed is left as it is and the search goes on from the next line."""
    lines = text.split("\n")
    n = len(lines)
    close_width = [0] * n
    for k, line in enumerate(lines):
        m = _FENCE_CLOSE_RE.fullmatch(line)
        if m:
            close_width[k] = len(m.group(1))
    widest_after = [0] * (n + 1)  # widest closing fence at line k or later
    for k in range(n - 1, -1, -1):
        widest_after[k] = max(close_width[k], widest_after[k + 1])
    out = []
    i = 0
    while i < n:
        m = _FENCE_OPEN_RE.fullmatch(lines[i])
        if m:
            width = len(m.group(1))
            if widest_after[i + 1] >= width:
                j = i + 1
                while close_width[j] < width:
                    j += 1
                out.append(_CODE_OMITTED)
                i = j + 1
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def purify_text(text) -> str:
    if not text:
        return "" if text is None else sanitize_surrogates(text)
    return _replace_code_blocks(sanitize_surrogates(text))


_SENTENCE_RE = re.compile(r'(?<=[.!?])\s+|(?<=[。！？])')


def _split_sentences(paragraph):
    return [s.strip() for s in _SENTENCE_RE.split(paragraph) if s and s.strip()]


def _hard_windows(text, max_chars, overlap):
    if len(text) <= max_chars:
        return [text]
    step = max(1, max_chars - overlap)
    out = []
    i = 0
    while i < len(text):
        out.append(text[i:i + max_chars])
        if i + max_chars >= len(text):
            break
        i += step
    return out


def chunk_text(text, max_chars=400, overlap=40) -> list:
    """Split text into overlapping chunks: paragraph -> sentence -> hard window.
    No chunk is longer than max_chars; every character of the text is kept in order."""
    if text is None:
        return []
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    # pieces: (separator before the piece, piece, is_window)
    pieces = []
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    for pi, para in enumerate(paragraphs):
        psep = "\n\n" if pi > 0 else ""
        if len(para) <= max_chars:
            pieces.append((psep, para, False))
            continue
        for si, sent in enumerate(_split_sentences(para)):
            ssep = psep if si == 0 else " "
            if len(sent) <= max_chars:
                pieces.append((ssep, sent, False))
            else:
                for wi, win in enumerate(_hard_windows(sent, max_chars, overlap)):
                    pieces.append((ssep if wi == 0 else "", win, True))
    chunks, cur = [], ""
    for sep, piece, is_window in pieces:
        if not cur:
            cur = piece
            continue
        if not is_window and len(cur) + len(sep) + len(piece) <= max_chars:
            cur = cur + sep + piece
            continue
        chunks.append(cur)
        if is_window:
            cur = piece  # hard windows already overlap each other
            continue
        sep2 = sep if sep else " "
        room = max_chars - len(piece) - len(sep2)
        tail_len = min(overlap, room, len(cur))
        if tail_len > 0:
            cur = cur[-tail_len:] + sep2 + piece
        else:
            cur = piece
    if cur:
        chunks.append(cur)
    return chunks


def add_chunk_prefixes(chunks, role) -> list:
    if len(chunks) == 1:
        return [f"[{role}] {chunks[0]}"]
    n = len(chunks)
    return [f"[{role} {i}/{n}] {c}" for i, c in enumerate(chunks, 1)]


# ---------------------------------------------------------------------------
# Cross-encoder rerank (CPU only, not in the specification)
# ---------------------------------------------------------------------------

DEFAULT_RERANK_MODEL = "hotchpotch/japanese-reranker-xsmall-v2"
_reranker = None
_rerank_name = DEFAULT_RERANK_MODEL
_rerank_failed_at = None
_RERANK_PREFIX_RE = re.compile(r"^\[(?:user|claude|assistant|note)(?: \d+/\d+)?\] ?")


def set_rerank_model(name):
    """Set the model named by config.json (rerank_model). A changed name drops the loaded model."""
    global _rerank_name, _reranker, _rerank_failed_at
    name = name or DEFAULT_RERANK_MODEL
    if name != _rerank_name:
        _rerank_name, _reranker, _rerank_failed_at = name, None, None


def _load_reranker(name):
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(name, max_length=512, device="cpu")
    except Exception as load_error:  # noqa: BLE001
        try:
            from huggingface_hub import snapshot_download
            cached_path = snapshot_download(name, local_files_only=True)
        except Exception:  # noqa: BLE001
            raise load_error from None
        return CrossEncoder(cached_path, max_length=512, device="cpu")


def get_reranker():
    """Load the cross-encoder once (CPU). After a failed load, raise at once for MODEL_RETRY_SECONDS."""
    global _reranker, _rerank_failed_at
    if _reranker is not None:
        return _reranker
    if _rerank_failed_at is not None and time.monotonic() - _rerank_failed_at < MODEL_RETRY_SECONDS:
        raise RuntimeError("rerank model unavailable")
    try:
        _reranker = _load_reranker(_rerank_name)
        _rerank_failed_at = None
        return _reranker
    except Exception as e:  # noqa: BLE001
        _rerank_failed_at = time.monotonic()
        print(f"N3MC: could not load the rerank model {_rerank_name} ({type(e).__name__}: {e}); "
              "results keep their order", file=sys.stderr)
        raise


def rerank_query_text(query, max_chars):
    """The query the cross-encoder reads: whole when short, else its first and last halves of max_chars."""
    q = (query or "").strip()
    if len(q) <= max_chars:
        return q
    half = max(1, max_chars // 2)
    return q[:half] + " … " + q[-half:]


def rerank_scores(query, texts):
    """Relevance of each text to the query (floats; higher = more relevant)."""
    scores = get_reranker().predict([(query, t) for t in texts], batch_size=16)
    return [float(x) for x in scores]


def _rerank_by_cross_encoder(results, query, cfg):
    """Reorder the rows by alpha * cross-encoder score + (1 - alpha) * filter_score / top filter_score. Only the
    order changes (score and filter_score stay); the model's score goes into the internal value rerank_score.
    A failure of any kind returns the rows as they were (and with no rerank_score)."""
    if len(results) < 2:
        return results
    try:
        alpha = float(_cfg(cfg, "rerank_alpha"))
        q = rerank_query_text(query, int(_cfg(cfg, "rerank_query_chars")))
        ce = rerank_scores(q, [_RERANK_PREFIX_RE.sub("", r["content"], count=1) for r in results])
        top = max(r["filter_score"] for r in results) or 1.0
        blend = {id(r): alpha * c + (1 - alpha) * r["filter_score"] / top for r, c in zip(results, ce)}
        out = sorted(results, key=lambda r: (blend[id(r)], r.get("timestamp") or "", r.get("id") or ""),
                     reverse=True)
        for r, c in zip(results, ce):
            r["rerank_score"] = round(float(c), 6)
        return out
    except Exception as e:  # noqa: BLE001
        if "rerank model unavailable" not in str(e):
            print(f"Warning: rerank skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return results


# A question that asks for a stored fact (WH-questions, counters/units, or polar fact checks), while excluding
# indefinite forms (いつか, どこか, 何か, 何度も, 誰でも ...) and polite requests / permissions / suggestions.
_WH_FACT_RE = re.compile(
    r"いつ(?!か|でも|も|までも)|いくつ(?!か|でも|も)|(?:誰|だれ|どなた)(?!か|でも|も)"
    r"|どこ(?!か|でも|にも|も)|どちら|どっち|いくら(?!でも|か)"
    r"|(?:なぜ|なんで|どうして)(?!も|か)|何度(?!も|か|でも)"
    r"|何(?=[A-Za-z%％０-９0-9]|日|時|分|秒|ミリ|週|年|月|ヶ|か(?:月|所)|カ(?:月|所)|箇|世|期|番|人|名|円|ドル|回|件|個|つ"
    r"|歳|才|色|語|階|台|枚|本|社|文字|バイト|ビット|行|列|桁|ページ|ポート|スレッド|コア|ノード|トークン|チャンク|次元|層|段階"
    r"|種|通り|倍|割|パーセント|点|問|位|級|段|冊|巻|話|部|章|条|号|室|棟|駅|線|便|泊|杯|匹|頭|センチ|メートル|キロ|グラム|リットル"
    r"|だっけ|でした|でしょう|ですか|ますか|だった|なの|と(?:言|い|呼|書)|って|の|を|に|で(?!も)|が|は|[?？]|$)"
    r"|なに(?!か|も|より)"
    r"|なん(?=日|時|分|秒|週|年|月|番|人|名|円|回|件|個|歳|才|色|語|階|台|枚|本|社|文字|行|ページ|種|通り|倍|割|点|問|位|冊|号|駅"
    r"|だっけ|でした|でしょう|ですか|だった|なの|て(?:言|い|呼)|と(?:言|い|呼)|[?？]|$)"
    r"|(?<!な)どの(?!よう)|(?:どのくらい|どれくらい|どのぐらい|どれぐらい)"
    r"|どれ(?=が|を|に|で|は|です|くらい|ぐらい|だっけ|[?？]|$)|は[?？]?$"
    r"|\b(?:who|whom|whose|when|where|which|what|why)\b"
    r"|\bhow\s+(?:much|many|long|old|often|far|tall|big|large|small|fast|high|deep|wide|heavy|early|late|soon"
    r"|did|does|do|is|are|was|were|has|have|had)\b",
    re.I,
)
_POLAR_FACT_RE = re.compile(
    r"(?:ですか|ますか|ましたか|でしたか|ありますか|ありましたか|いますか|いましたか|ないですか|ありませんか"
    r"|だっけ|だったっけ|でしたっけ|ましたっけ|ますっけ|たっけ|るっけ|んですか|のですか|でしょうか)[?？]?$"
    r"|(?i:^(?:did|does|is|are|was|were|has|have|had)\b)"
    r"|(?i:^do\s+(?!(?:not|n't|you\s+(?:want|need|think|mind|like)|we\s+(?:need|want|have\s+to))\b)[a-z]+)"
    r"|^(?:[Ww]ould|[Cc]ould|[Cc]an)\s+(?!(?i:you|we|i|it|there|anyone|somebody|someone)\b)[A-Z]\w+"
)
_NON_FACT_REQUEST_RE = re.compile(
    r"(?:て|で)(?:もらえ|いただけ|くれ|ほしい|みても)|お願い(?:します|できます|いたし)|ください"
    r"|ましょうか|ませんか[?？]?$"
    r"|(?:しても|でも|て)(?:いい|よい|よろしい|大丈夫|構いません|問題ない)"
    r"|(?:いい|よい|よろしい|大丈夫|構いません)(?:ですか|でしょうか)[?？]?$"
    r"|何か.*(?:案|方法|アイデア|提案|意見)|どう(?:やって|すれば|したら)"
    r"|^(?:can|could|would|will)\s+(?:you|we|i)\b|^shall\s+(?:we|i)\b"
    r"|^(?:is\s+it|would\s+it\s+be)\s+(?:ok|okay|fine|alright|possible|better)\b",
    re.I,
)
_FACT_QUESTION_RE = _WH_FACT_RE  # kept for backwards compatibility if inspected
FACT_QUESTION_MAX_CHARS = 120
# Kana and kanji (CJK ideographs, their extensions and compatibility forms, half-width katakana)
_KANA_KANJI_RE = re.compile(r"[぀-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿ｦ-ﾟ]")

# --- Fact-evidence anchor & attribution consistency (CPU only) -------------------------------------------------

_ROLE_TAG_RE = re.compile(r"^\[(?P<role>user|claude|assistant|note)(?: \d+/\d+)?\] ?")
_MEMORY_MISS_REPLY_RE = re.compile(
    r"(?:記憶|記録|メモリ|履歴|情報)(?:を|の)?(?:確認しました|探しました|検索しました)?(?:が[、,\s]*)?"
    r"(?:[^。.\n]{0,50})?(?:記憶|記録|メモリ|情報|記載|言及)(?:は|が|には|に)"
    r"(?:ありません|見つかりません|見当たりません|残っていません|登録されていません|ございません)"
    r"|No relevant memories found"
    r"|\b(?:i\s+(?:don't|do\s+not)\s+have\s+(?:any\s+|a\s+)?(?:record|memory|information)"
    r"|there\s+is\s+no\s+(?:stored\s+)?(?:record|memory|information)"
    r"|not\s+(?:found|mentioned)\s+in\s+(?:my\s+|the\s+)?(?:stored\s+)?(?:records?|memor(?:y|ies)))\b",
    re.I,
)
_UNIT_OR_ORDINAL_RE = re.compile(
    r"^\d+(?:ms|ns|us|s|sec|secs|min|mins|h|hr|hrs|d|w|wk|wks|mo|mos|yr|yrs|"
    r"b|kb|mb|gb|tb|pb|kib|mib|gib|px|pt|em|rem|vh|vw|fps|hz|khz|mhz|ghz|"
    r"v|kv|w|kw|mw|a|ma|km|m|cm|mm|nm|mi|ft|in|yd|kg|g|mg|lb|lbs|oz|l|ml|"
    r"st|nd|rd|th|am|pm|k|x)$",
    re.I,
)
_GENERIC_JA_ASCII_NOUNS = frozenset({
    "api", "url", "uri", "db", "id", "ids", "os", "ui", "ux", "pc", "it", "ai", "llm", "pr", "qa", "ci", "cd",
    "server", "servers", "client", "clients", "port", "ports", "cache", "memory", "timeout", "token", "tokens",
    "user", "users", "test", "tests", "file", "files", "folder", "config", "error", "errors", "login", "password",
    "backup", "session", "key", "keys", "node", "nodes", "cluster", "version", "model", "models", "vector", "index",
    "query", "table", "tables", "column", "host", "proxy", "thread", "process", "queue", "event", "hook", "hooks",
    "rule", "rules", "skill", "skills", "plugin", "agent", "branch", "commit", "deploy", "build", "release", "data",
    "code", "system", "service", "project", "status", "result", "option", "default", "local", "remote", "admin",
    "member", "team", "group", "plan", "phase", "step", "stage", "mode", "type", "list", "item", "page", "view",
    "form", "button", "link", "path", "root", "home", "app", "web", "dev", "env", "log", "logs", "doc", "docs",
    "max", "min", "http", "https", "json", "yaml", "csv", "sql", "cli", "sdk", "mcp", "cpu", "gpu", "ram", "ssd",
})
_JA_PERSON_GENERIC = frozenset({
    "皆", "みな", "お客", "お客様", "担当", "担当者", "お医者", "店員", "誰", "どなた", "何名", "何人",
    "相手", "ユーザー", "ユーザ", "オーナー", "メンバー", "クライアント", "メーカー", "ベンダー", "サポート",
})
_JA_ORG_WH_RE = re.compile(r"(?:何|なん|どの|どこ|だれ|誰|某|同|当|弊社|自社|御社|貴社|他社|各)")
_CONTRAST_GROUPS = (
    (r"ステージング|\bstaging\b|\bstg\b", r"本番|プロダクション|\bproduction\b|\bprod\b",
     r"開発環境|ローカル環境|\bdev(?:elopment)?\s+env"),
    (r"上限|最大|最高|最長|\bmax(?:imum)?\b", r"下限|最小|最低|最短|\bmin(?:imum)?\b"),
    (r"インバウンド|受信|上り|\binbound\b|\bingress\b", r"アウトバウンド|送信|下り|\boutbound\b|\begress\b"),
    (r"インポート|取り込み|\bimport\b", r"エクスポート|書き出し|\bexport\b"),
    (r"携帯|スマホ|\bmobile\b|\bcell(?:ular)?\b", r"内線|\bextension\b"),
    (r"\bwindows\b|\bwin1[01]\b", r"\bmacos\b|\bosx\b|mac環境", r"\blinux\b|\bubuntu\b|\bdebian\b",
     r"\bios\b|\biphone\b|\bipad\b", r"\bandroid\b"),
    (r"祖父|おじいちゃん|おじいさん|\bgrandpa\b|\bgrandfather\b|\bgranddad\b",
     r"祖母|おばあちゃん|おばあさん|\bgrandma\b|\bgrandmother\b"),
    (r"(?<![祖叔伯神])父(?:親)?|お父さん|\bfather\b|\bdad\b",
     r"(?<![祖叔伯分])母(?![国語体数])|母親|お母さん|\bmother\b|\bmom\b"),
    (r"兄|弟|\bbrothers?\b", r"姉|妹|\bsisters?\b"),
    (r"夫|主人|旦那|\bhusband\b", r"妻|奥さん|\bwife\b"),
    (r"息子|長男|次男|\bsons?\b", r"娘|長女|次女|\bdaughters?\b"),
    (r"叔父|伯父|\buncle\b", r"叔母|伯母|\baunt\b"),
)
_STRICT_TECH_ENV_RE = re.compile(
    r"ステージング|\bstaging\b|\bstg環境\b|検証環境|\bmacos\b|\bwindows\b|\blinux\b|\bubuntu\b|\bios\b|\bandroid\b",
    re.I,
)
_EN_NON_ENTITY = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "did", "does", "do", "is", "are", "was", "were", "has", "have", "had",
    "would", "could", "can", "should", "will", "shall", "may", "might", "must",
    "the", "this", "that", "these", "those", "there", "here", "their", "they", "them",
    "she", "her", "hers", "he", "him", "his", "you", "your", "our", "us", "we", "its",
    "and", "but", "for", "nor", "yet", "from", "with", "into", "onto", "upon", "over",
    "under", "after", "before", "during", "since", "until", "while", "about", "above",
    "below", "between", "among", "through", "across", "around", "against", "without",
    "within", "according", "based", "compared", "besides", "despite", "although",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "spring", "summer", "autumn", "fall", "winter", "christmas", "easter", "halloween",
    "thanksgiving", "new", "old", "first", "second", "third", "last", "next", "previous",
    "any", "all", "both", "each", "some", "many", "most", "other", "another", "dr", "mr", "mrs", "ms",
})
_EN_SPEAKER_RE = re.compile(r"(?:Speaker:\s*|—\s*)([A-Z][a-z]{2,})\s*[:\n]\s*(.*)", re.S)
_JA_SPEAKER_RE = re.compile(r"(?:^|\n)\s*(?:\[[^\]]+\]\s*)?([一-龥々ヶァ-ヴーA-Za-z]{1,12})\s*[:：]\s*(.*)", re.S)


def is_fact_question(query):
    """A short question (1-120 characters) that asks for a stored fact (not a request or an opinion)."""
    q = (query or "").strip()
    if not (0 < len(q) <= FACT_QUESTION_MAX_CHARS):
        return False
    if _WH_FACT_RE.search(q):
        return True
    if _NON_FACT_REQUEST_RE.search(q):
        return False
    return bool(_POLAR_FACT_RE.search(q))


def evidence_floor(query, cfg):
    """evidence_min_rerank for a question with kana or kanji, evidence_min_rerank_latin for one with neither:
    the rerank model gives the right English rows lower scores."""
    if _KANA_KANJI_RE.search(query or ""):
        return float(_cfg(cfg, "evidence_min_rerank"))
    return float(_cfg(cfg, "evidence_min_rerank_latin"))


def _extract_en_primary_entities(qn):
    """Extract capitalized English proper names acting as possessors (<Name>'s) or primary subjects."""
    q_unquoted = re.sub(r'"[^"]+"|“[^”]+”', " ", qn)
    names = []
    for m in re.finditer(r"\b([A-Z][a-z]{2,})'s\b", q_unquoted):
        w = m.group(1)
        if w.lower() not in _EN_NON_ENTITY and w not in names:
            names.append(w)
    for m in re.finditer(
        r"\b(?:did|does|do|is|are|was|were|has|have|had|would|could|can|will)\s+([A-Z][a-z]{2,})"
        r"(?:\s+and\s+([A-Z][a-z]{2,}))?\b",
        q_unquoted,
    ):
        for g in (m.group(1), m.group(2)):
            if g and g.lower() not in _EN_NON_ENTITY and g not in names:
                names.append(g)
    if not names:
        rest = re.sub(r"^\s*\S+\s*", "", q_unquoted)
        caps = []
        for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", rest):
            w = m.group(1)
            if w.lower() not in _EN_NON_ENTITY and w not in caps:
                caps.append(w)
        if len(caps) == 1:
            names = caps
    return names


def _en_person_regex(person):
    p = re.escape(person)
    alts = [p]
    if len(person) <= 4:
        alts.append(p + r"[a-z]{1,5}")
    elif len(person) >= 6:
        alts.append(re.escape(person[:3]))
        alts.append(re.escape(person[:4]))
    return r"\b(?:" + "|".join(alts) + r")\b"


def _is_non_evidence_turn(chunks):
    """True when a turn holds only user question(s) and/or explicit 'no record found' assistant replies."""
    if not chunks:
        return False
    user_bodies, reply_bodies = [], []
    for raw in chunks:
        m = _ROLE_TAG_RE.match(raw or "")
        role = m.group("role") if m else None
        if role == "note" or role is None:
            return False
        body = (raw[m.end():] if m else raw).strip()
        if role == "user":
            user_bodies.append(body)
        else:
            reply_bodies.append(body)
    if reply_bodies:
        return all(len(b) <= 280 and bool(_MEMORY_MISS_REPLY_RE.search(b)) for b in reply_bodies)
    if not user_bodies:
        return False
    for b in user_bodies:
        # Multi-sentence user messages may contain declarative context alongside a question.
        parts = [p.strip() for p in re.split(r"[。！!]\s*|\.\s+|\n+", b) if p.strip()]
        if len(parts) != 1:
            return False
        if not (b.endswith(("?", "？")) or is_fact_question(b)):
            return False
        if re.search(r"(?:です|ました|した|である|ます)[。.]?$", b):
            return False
    return True


def _turn_chunks_map(conn, results):
    """Map turn_id -> list of raw chunk contents (from conn when available, else from results)."""
    by_turn = {}
    tids = sorted({r.get("turn_id") for r in results if r.get("turn_id")})
    if conn is not None and tids:
        try:
            ph = ",".join("?" * len(tids))
            cur = conn.execute(
                f"SELECT turn_id, content FROM memories WHERE turn_id IN ({ph}) ORDER BY timestamp ASC, rowid ASC",
                tids,
            )
            for tid, content in cur.fetchall():
                by_turn.setdefault(tid, []).append(content or "")
        except Exception:  # noqa: BLE001
            by_turn = {}
    for r in results:
        tid = r.get("turn_id")
        if tid and tid not in by_turn:
            by_turn[tid] = [x.get("content") or "" for x in results if x.get("turn_id") == tid]
    return by_turn


def _row_conflicts_with_query(chunks, query_nfkc, is_ja_query, en_names):
    """True when the candidate turn contradicts an explicit non-paraphrasable anchor of the fact question."""
    if _is_non_evidence_turn(chunks):
        return True
    tn = unicodedata.normalize("NFKC", "\n".join(chunks))
    tn_low = tn.casefold()

    # 1. Quoted identifiers (Japanese brackets and backticks)
    for m in re.finditer(r"「([^」]{2,40})」|『([^』]{2,40})』|`([^`\n]{2,40})`", query_nfkc):
        lit = next(g for g in m.groups() if g)
        if lit.casefold() not in tn_low:
            return True

    # 2. Version tags & mixed alphanumeric codes (excluding units/ordinals like 30s, 16GB, 1st)
    for m in re.finditer(r"\bv\d+(?:\.\d+)+\b", query_nfkc, flags=re.I):
        if m.group(0).casefold() not in tn_low:
            return True
    for m in re.finditer(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{2,}\b", query_nfkc):
        tok = m.group(0)
        if not _UNIT_OR_ORDINAL_RE.match(tok) and tok.casefold() not in tn_low:
            return True

    # 3. Embedded product / code identifiers inside Japanese queries (CamelCase, snake/kebab, or proper tool names)
    if is_ja_query:
        for m in re.finditer(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_-]{2,}(?![A-Za-z0-9_-])", query_nfkc):
            tok = m.group(0)
            low = tok.casefold()
            if low in _GENERIC_JA_ASCII_NOUNS:
                continue
            has_internal_upper = any(c.isupper() for c in tok[1:])
            has_sep = "_" in tok or "-" in tok
            is_cap_proper = tok[0].isupper() and len(tok) >= 4
            if (has_internal_upper or has_sep or is_cap_proper) and low not in tn_low:
                return True

    # 4. Explicit designator labels (プロジェクトB, B案, 第2期, Plan B, Phase 2 ...)
    for m in re.finditer(
        r"(プロジェクト|プラン|フェーズ|ステップ|パターン|ステージ|ケース|サーバー|ノード|クラスタ|テナント|ブランチ|スプリント|案|方式|系統|号機)"
        r"\s*([A-Za-z0-9]{1,8})(?![A-Za-z0-9])",
        query_nfkc,
    ):
        if not re.search(re.escape(m.group(1)) + r"\s*" + re.escape(m.group(2)), tn, flags=re.I):
            return True
    for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z0-9]{1,4})\s*(案|方式|系統|組|班|号機|棟)", query_nfkc):
        if not re.search(re.escape(m.group(1)) + r"\s*" + re.escape(m.group(2)), tn, flags=re.I):
            return True
    for m in re.finditer(r"第\s*(\d+|[一二三四五六七八九十]+)\s*(期|弾|世代|フェーズ|章|部|四半期)", query_nfkc):
        if not re.search(r"第\s*" + re.escape(m.group(1)) + r"\s*" + re.escape(m.group(2)), tn):
            return True
    for m in re.finditer(r"\b(?i:project|plan|phase|step|stage|option|tier|sprint|room|branch)\s+([A-Z0-9]{1,6})\b",
                         query_nfkc):
        noun, desig = m.group(0).split(None, 1)
        if desig in ("A", "I") and noun.lower() not in ("plan", "option", "phase", "tier", "project", "stage"):
            continue
        if not re.search(r"\b" + re.escape(noun) + r"\s+" + re.escape(desig) + r"\b", tn, flags=re.I):
            return True

    # 5. 4-digit year mismatch (when no relative year phrase appears in the turn)
    for m in re.finditer(r"((?:19|20)\d{2})\s*年", query_nfkc):
        yr = m.group(1)
        if yr not in tn and not re.search(r"昨年|去年|一昨年|来年|再来年|今年|当年|前年|翌年", tn):
            return True
    if not is_ja_query:
        q_years = set(re.findall(r"\b((?:19|20)\d{2})\b", query_nfkc))
        if len(q_years) == 1:
            yr = next(iter(q_years))
            if yr not in tn and not re.search(
                r"\b(?:last|next|this|previous|following)\s+year\b|\byears?\s+(?:ago|later)\b", tn, flags=re.I
            ):
                if "Session date:" in tn:
                    body_no_hdr = re.sub(r"Session date:[^\n]*", "", tn)
                    if set(re.findall(r"\b((?:19|20)\d{2})\b", body_no_hdr)) - {yr}:
                        return True
                else:
                    return True

    # 6. Contrastive qualifier conflict & strict technical environment/OS presence
    for grp in _CONTRAST_GROUPS:
        q_sides = [i for i, pat in enumerate(grp) if re.search(pat, query_nfkc, flags=re.I)]
        if len(q_sides) == 1:
            qi = q_sides[0]
            if not re.search(grp[qi], tn, flags=re.I):
                if any(re.search(pat, tn, flags=re.I) for j, pat in enumerate(grp) if j != qi):
                    return True
    for m in _STRICT_TECH_ENV_RE.finditer(query_nfkc):
        tok = m.group(0).casefold()
        if "stg" in tok or "ステージング" in tok or "staging" in tok:
            if not re.search(r"ステージング|\bstaging\b|\bstg\b", tn, flags=re.I):
                return True
        elif tok not in tn_low:
            return True

    # 7. Japanese titled person / organization / location anchors + speaker-vocative attribution
    ja_persons = []
    for m in re.finditer(
        r"([一-龥々ヶ]{1,6}|[ァ-ヴー]{2,10})(?:さん|氏|様|君|ちゃん|先生|博士|教授|部長|課長|社長|係長|主任)",
        query_nfkc,
    ):
        name = m.group(1)
        if name not in _JA_PERSON_GENERIC and not _JA_ORG_WH_RE.search(name):
            if name not in tn:
                return True
            if name not in ja_persons:
                ja_persons.append(name)
    for m in re.finditer(
        r"([一-龥々ヶァ-ヴーA-Za-z0-9]{2,10})(?:株式会社|大学|病院|銀行|空港|駅|支店|営業所)",
        query_nfkc,
    ):
        stem = m.group(1)
        if not _JA_ORG_WH_RE.search(stem) and stem.casefold() not in tn_low:
            return True
    for m in re.finditer(r"([一-龥]{1,4}科)(?=検診|受診|診察|予約|医|医院|クリニック)", query_nfkc):
        dept = m.group(1)
        if not _JA_ORG_WH_RE.search(dept) and dept not in tn:
            return True
    if len(ja_persons) == 1:
        person = ja_persons[0]
        ms = _JA_SPEAKER_RE.search(tn)
        if ms:
            speaker, body = ms.group(1), ms.group(2)
            if speaker.lower() not in ("user", "claude", "assistant", "note", "speaker", "session") \
                    and person not in speaker and speaker not in query_nfkc:
                voc_ja = (
                    re.escape(person)
                    + r"(?:さん|氏|様|君|ちゃん|先生|部長|課長|社長)?[、,！!。\s]*"
                    + r"(?:確認ありがとう(?:ございます)?|ご確認ありがとう(?:ございます)?|ありがとう(?:ございます)?"
                    + r"|お疲れ(?:様|さま)(?:です|でした)?|おはよう(?:ございます)?|こんにちは|こんばんは|すみません|失礼(?:します|いたします))"
                    + r"[。！!、,\s]*"
                )
                cleaned_ja = re.sub(voc_ja, " ", body)
                if person not in cleaned_ja and re.search(r"私|僕|俺|自分|当方", cleaned_ja):
                    return True

    # 8. English single-person speaker attribution conflict (skip `Who/Whom ...` questions asking for another actor)
    if len(en_names) == 1 and not re.match(r"(?i:who|whom)\b", query_nfkc):
        person = en_names[0]
        pat = _en_person_regex(person)
        ms = _EN_SPEAKER_RE.search(tn)
        if ms:
            speaker, body = ms.group(1), ms.group(2)
            spk_pat = _en_person_regex(speaker)
            if not re.search(pat, speaker, flags=re.I) and not re.search(spk_pat, query_nfkc, flags=re.I):
                voc_en = (
                    r"(?:^|[.!?]\s*)(?:thanks(?:\s+so\s+much|\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|"
                    r"hey|hi|hello|yep|yeah|yes|no|wow|congrats|congratulations|sorry|agreed)"
                    r"(?:,\s*|\s+)" + pat + r"\s*[!.,?]"
                    r"|,\s*" + pat + r"\s*[!?.]"
                )
                cleaned_en = re.sub(voc_en, " ", body, flags=re.I)
                has_self = bool(re.search(
                    r"\b(?:i'm|i've|i'll|i'd|my|me|mine|myself|i\s+(?!bet\b|think\b|hope\b|guess\b|wonder\b)\w+)\b",
                    cleaned_en, flags=re.I,
                ))
                if not re.search(pat, cleaned_en, flags=re.I) and has_self:
                    return True
    return False


def _session_mentions_en_person(conn, session_ids, person):
    """Check if `person` (or its 3-4 char stem) appears anywhere in the given session_ids in SQLite."""
    if conn is None or not session_ids:
        return False
    pat = _en_person_regex(person)
    stem = person[:3] if len(person) >= 3 else person
    try:
        ph = ",".join("?" * len(session_ids))
        cur = conn.execute(
            f"SELECT content FROM memories WHERE session_id IN ({ph}) AND content LIKE ?",
            [*session_ids, f"%{stem}%"],
        )
        return any(re.search(pat, row[0] or "", flags=re.I) for row in cur)
    except Exception:  # noqa: BLE001
        return False


def _filter_fact_candidates(results, query, conn=None):
    """Return the subset of `results` consistent with explicit anchors and attribution of `query`."""
    if not results:
        return []
    qn = unicodedata.normalize("NFKC", (query or "").strip())
    is_ja = bool(_KANA_KANJI_RE.search(qn))
    en_names = _extract_en_primary_entities(qn)
    by_turn = _turn_chunks_map(conn, results)

    kept = []
    turn_text_cache = {}
    for r in results:
        tid = r.get("turn_id")
        chunks = by_turn.get(tid) if tid else [r.get("content") or ""]
        if not _row_conflicts_with_query(chunks, qn, is_ja, en_names):
            kept.append(r)
            turn_text_cache[id(r)] = "\n".join(chunks)

    if en_names and kept:
        sids = sorted({r.get("session_id") for r in kept if r.get("session_id")})
        for person in en_names:
            pat = _en_person_regex(person)
            if any(re.search(pat, turn_text_cache[id(r)], flags=re.I) for r in kept):
                continue
            if not _session_mentions_en_person(conn, sids, person):
                return []
    return kept


def _reranker_ready():
    """True when the cross-encoder can be loaded; False (with warning once) when unavailable."""
    try:
        get_reranker()
        return True
    except Exception as e:  # noqa: BLE001
        if "rerank model unavailable" not in str(e):
            print(f"Warning: evidence check skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return False


def _score_missing_single_row(results, query, cfg):
    """Ensure a single-row result list gets a cross-encoder rerank_score. Return False if reranker is unavailable."""
    scored = [r["rerank_score"] for r in results if "rerank_score" in r]
    if scored:
        return True
    if len(results) != 1:
        return False  # several rows and no score: the rerank failed
    r = results[0]
    try:
        q = rerank_query_text(query, int(_cfg(cfg, "rerank_query_chars")))
        r["rerank_score"] = round(float(rerank_scores(q, [_RERANK_PREFIX_RE.sub("", r["content"], count=1)])[0]), 6)
        return True
    except Exception as e:  # noqa: BLE001
        if "rerank model unavailable" not in str(e):
            print(f"Warning: evidence check skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return False


def _rescue_split_turn_score(kept, query, cfg, conn, scored_pool=()):
    """When user question and assistant answer live in separate chunks of the same turn_id, score the joined Q-A exchange."""
    if conn is None or not kept:
        return None
    by_turn = _turn_chunks_map(conn, kept[:3])
    joined_texts = []
    seen_tids = set()
    for r in kept[:3]:
        tid = r.get("turn_id")
        if not tid or tid in seen_tids:
            continue
        seen_tids.add(tid)
        chunks = by_turn.get(tid)
        if not chunks or len(chunks) < 2:
            continue
        roles = {m.group("role") for c in chunks if (m := _ROLE_TAG_RE.match(c or ""))}
        if "user" in roles and (roles & {"claude", "assistant"}):
            cleaned = "\n".join(_RERANK_PREFIX_RE.sub("", c, count=1) for c in chunks)
            joined_texts.append(cleaned[:1200])
    if not joined_texts:
        return None
    try:
        q = rerank_query_text(query, int(_cfg(cfg, "rerank_query_chars")))
        return max(float(x) for x in rerank_scores(q, joined_texts))
    except Exception:  # noqa: BLE001
        return None


def _no_evidence(results, query, cfg, conn=None):
    """True when the query is a fact question and no anchor-consistent row reaches evidence_floor() by the rerank model.
    A single row (the rerank does not run for one) is scored here. No judgement when the rerank is off or failed."""
    if not (_cfg(cfg, "evidence_gate_enabled") and _cfg(cfg, "rerank_enabled")) or not is_fact_question(query):
        return False
    if not _score_missing_single_row(results, query, cfg):
        return False
    kept = _filter_fact_candidates(results, query, conn=conn)
    if not kept:
        return True
    floor = evidence_floor(query, cfg)
    scored = [r["rerank_score"] for r in kept if "rerank_score" in r]
    if not scored:
        return False
    if max(scored) >= floor:
        return False
    joined_best = _rescue_split_turn_score(kept, query, cfg, conn, scored_pool=results)
    return joined_best is None or joined_best < floor


# ---------------------------------------------------------------------------
# Hybrid search
# ---------------------------------------------------------------------------

_DEFAULTS = {
    "half_life_days": 90, "bm25_min_threshold": 0.1, "search_result_limit": 20, "min_score": 0.2,
    "vector_min_cos": 0.82, "relative_min_score_ratio": 0.6, "min_results": 3, "pair_top_n": 3,
    "pair_max_chars": 3000, "version_order_enabled": True, "version_sim_threshold": 0.98,
    "version_min_chars": 100, "reply_sim_rerank_enabled": False, "reply_sim_alpha": 0.3,
    "reply_sim_floor": 0.80, "reply_sim_span": 0.15, "weak_related_bonus": 0.025,
    # Search improvements (CPU only, not in the specification). The specification's behaviour comes
    # back with n3memory.SPEC_SEARCH_SETTINGS (vector_min_cos 0.85, fts_stopwords false, 0 for the rest).
    "fts_stopwords": True, "kw_only_min_terms": 3, "top_matches_max": 5, "top_matches_session_max": 2,
    "cross_lang_min_cos": 0.80, "semantic_rescue_min_cos": 0.80, "semantic_rescue_margin": 0.02,
    # Cross-encoder rerank (§5 step 5b), no evidence for a fact question (step 6b), no chunk twice (§5 render)
    "rerank_enabled": True, "rerank_alpha": 0.6, "rerank_query_chars": 300, "rerank_candidates": 20,
    "evidence_gate_enabled": True, "evidence_min_rerank": 0.1, "evidence_min_rerank_latin": 0.02,
    "pair_dedupe_enabled": True,
}

def _cfg(cfg, key):
    if cfg and key in cfg:
        return cfg[key]
    return _DEFAULTS[key]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cos(a, b):
    na = math.sqrt(_dot(a, a))
    nb = math.sqrt(_dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return _dot(a, b) / (na * nb)


def _query_term_count(terms):
    """How many distinct question terms there are (trigram and bigram terms, case ignored)."""
    tri, bi = terms
    return len({t.lower() for t in tri} | {t.lower() for t in bi})


def _matched_terms(content, terms):
    """How many distinct question terms (trigram terms, bigram terms) occur in the record. The words
    N3MC writes (the role prefix, `[code omitted]`) are left out, as in the FTS index."""
    tri, bi = terms
    text = fts_index_text(content)
    low = strip_fts_punctuation(text).lower()
    toks = set(bigram_text(text).lower().split())
    hit = {t.lower() for t in tri if t.lower() in low}
    hit |= {t.lower() for t in bi if t.lower() in toks}
    return len(hit)


_CJK_LETTER_RE = re.compile(r'[぀-ヿ㐀-鿿가-힯]')
_ROLE_PREFIX_RE = re.compile(r'^\[(?:user|claude|assistant)(?: \d+/\d+)?\] ')


def _is_cjk_text(text):
    """True when CJK characters are a fifth or more of the letters (role prefix left out)."""
    body = _ROLE_PREFIX_RE.sub('', text or '')
    letters = [ch for ch in body if ch.isalpha()]
    if not letters:
        return False
    return sum(1 for ch in letters if _CJK_LETTER_RE.match(ch)) * 5 >= len(letters)


def _order_key(r):
    return (r["score"], r.get("timestamp") or "", r.get("id") or "")


def _first_row_key(conn, turn_id, cache):
    if turn_id not in cache:
        row = conn.execute("SELECT timestamp, id FROM memories WHERE turn_id = ? ORDER BY rowid LIMIT 1",
                           (turn_id,)).fetchone()
        cache[turn_id] = (row[0], row[1]) if row else ("", "")
    return cache[turn_id]


def _representative_vector(conn, turn_id, min_chars):
    rows = conn.execute("SELECT rowid, content FROM memories WHERE turn_id = ? ORDER BY rowid",
                        (turn_id,)).fetchall()
    for rowid, content in rows:
        if (content.startswith("[claude") or content.startswith("[assistant")) and len(content) >= min_chars:
            return get_vector(conn, rowid)  # the first such row; None when it has no vector
    return None


def _order_versions_newest_first(conn, results, cfg):
    """Group turns whose representative [claude row vectors are nearly identical and put the newest
    version at the highest position of the group. Positions keep their score and filter_score."""
    threshold = _cfg(cfg, "version_sim_threshold")
    min_chars = _cfg(cfg, "version_min_chars")
    turns = []
    for r in results:
        t = r.get("turn_id")
        if t and t not in turns:
            turns.append(t)
    reps = {}
    for t in turns:
        v = _representative_vector(conn, t, min_chars)
        if v is not None:
            reps[t] = v
    keys = list(reps)
    parent = {t: t for t in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if _cos(reps[keys[i]], reps[keys[j]]) >= threshold:
                parent[find(keys[i])] = find(keys[j])
    groups = {}
    for t in keys:
        groups.setdefault(find(t), []).append(t)
    cache = {}
    out = list(results)
    for members in groups.values():
        if len(members) < 2:
            continue
        member_set = set(members)
        positions = [i for i, r in enumerate(out) if r.get("turn_id") in member_set]
        ordered_turns = sorted(members, key=lambda t: _first_row_key(conn, t, cache), reverse=True)
        rows_by_turn = {t: [out[i] for i in positions if out[i].get("turn_id") == t] for t in members}
        new_rows = [row for t in ordered_turns for row in rows_by_turn[t]]
        slots = [(out[i]["score"], out[i]["filter_score"]) for i in positions]
        for pos, row, (score, fscore) in zip(positions, new_rows, slots):
            moved = dict(row)
            moved["score"] = score
            moved["filter_score"] = fscore
            moved["_version_group"] = True
            out[pos] = moved
    return out


def rerank_by_reply_similarity(conn, results, query_vec, cfg):
    """2b: mix the score with how close the turn's [claude reply is to the question (stored vectors only)."""
    if not results or query_vec is None:
        return results
    try:
        alpha = _cfg(cfg, "reply_sim_alpha")
        floor = _cfg(cfg, "reply_sim_floor")
        span = _cfg(cfg, "reply_sim_span")
        turns = sorted({r["turn_id"] for r in results if r.get("turn_id")})
        reply_vecs = {}
        if turns:
            marks = ",".join("?" * len(turns))
            rows = conn.execute(
                f"SELECT m.turn_id, v.embedding FROM memories m JOIN memories_vec v ON v.rowid = m.rowid "
                f"WHERE m.turn_id IN ({marks}) AND (m.content LIKE '[claude%' OR m.content LIKE '[assistant%')", turns).fetchall()
            from .database import deserialize_vector
            acc = {}
            for t, blob in rows:
                vec = deserialize_vector(blob)
                if t not in acc:
                    acc[t] = [0.0] * len(vec)
                    reply_vecs[t] = 0
                acc[t] = [a + b for a, b in zip(acc[t], vec)]
                reply_vecs[t] += 1
            reply_vecs = {t: [x / reply_vecs[t] for x in acc[t]] for t in acc}
        top = max(r["score"] for r in results) or 1.0
        out = []
        for r in results:
            rr = dict(r)
            comp = 0.0
            v = reply_vecs.get(r.get("turn_id"))
            if v is not None:
                comp = max(0.0, (_cos(v, query_vec) - floor) / span)
            rr["score"] = (1 - alpha) * r["score"] / top + alpha * comp
            out.append(rr)
        out.sort(key=_order_key, reverse=True)
        return out
    except Exception:  # noqa: BLE001
        return results


_RANK_KEYS = ("score", "filter_score", "cos_sim", "keyword_relevance", "_version_group", "rerank_score")


def _collapse_identical_content(results):
    """Keep one row per identical content at the highest position, with the newest record's data."""
    by_content = {}
    for r in results:
        by_content.setdefault(r["content"], []).append(r)
    out, done = [], set()
    for r in results:
        c = r["content"]
        if c in done:
            continue
        done.add(c)
        group = by_content[c]
        if len(group) == 1:
            out.append(r)
            continue
        newest = max(group, key=lambda g: (g.get("timestamp") or "", g.get("id") or ""))
        # The ranking values stay with the position; every other value comes from the newest record, so the
        # row's id, time, session and agent all name the same record.
        merged = dict(newest)
        for k in _RANK_KEYS:
            if k in r:
                merged[k] = r[k]
            else:
                merged.pop(k, None)
        out.append(merged)
    return out


def _cap_per_turn(results, limit, cap=2, session_id=None, session_cap=0):
    """At most `cap` rows per turn_id and `limit` rows in all, in the order given. With `session_id`
    and `session_cap` (> 0), the rows of that session take at most `session_cap` places while rows of
    other sessions can fill them; places still free afterwards go to the further rows of that session."""
    counts, chosen, held = {}, set(), []
    in_session = 0

    def take(i, r):
        t = r.get("turn_id")
        if t is not None:
            if counts.get(t, 0) >= cap:
                return
            counts[t] = counts.get(t, 0) + 1
        chosen.add(i)

    for i, r in enumerate(results):
        if len(chosen) >= limit:
            break
        t = r.get("turn_id")
        if t is not None and counts.get(t, 0) >= cap:
            continue
        if session_id and session_cap > 0 and r.get("session_id") == session_id:
            if in_session >= session_cap:
                held.append((i, r))
                continue
            in_session += 1
        take(i, r)
    for i, r in held:
        if len(chosen) >= limit:
            break
        take(i, r)
    return [r for i, r in enumerate(results) if i in chosen]


def _build_pairs(conn, results, cfg):
    top_n = _cfg(cfg, "pair_top_n")
    max_chars = _cfg(cfg, "pair_max_chars")
    pairs, omitted = {}, {}
    seen = []
    for r in results:
        if r.get("weak"):
            continue
        t = r.get("turn_id")
        if t and t not in seen:
            seen.append(t)
        if len(seen) >= top_n:
            break
    total = 0
    for t in seen[:top_n]:
        siblings = get_memories_by_turn_id(conn, t)
        if not siblings:
            continue
        rows = []
        stop = False
        for i, s in enumerate(siblings):
            if total + len(s["content"]) > max_chars:
                omitted[t] = len(siblings) - i
                stop = True
                break
            total += len(s["content"])
            rows.append({"id": s["id"], "content": s["content"], "timestamp": s["timestamp"]})
        if rows:
            pairs[t] = rows
        if stop:
            break
    return pairs, omitted


def _public_row(r, weak=False):
    return {
        "id": r["id"], "content": r["content"], "score": r["score"], "timestamp": r["timestamp"],
        "turn_id": r.get("turn_id"), "weak": weak, "agent_name": r.get("agent_name"),
        "session_id": r.get("session_id"), "filter_score": r["filter_score"],
        "cos_sim": r.get("cos_sim", 0.0), "keyword_relevance": r.get("keyword_relevance", 0.0),
    }


def _related_evidence_bonus(query, top_matches, pool, weight, stopwords=False):
    """Step 7, the related-term bonus: terms shared by two or more distinct turns among the first
    three results, and not in the question, point to the other records of the same story. Each weak
    candidate gets `weight` x the sum of its two highest IDFs of such terms, the IDF taken over the
    results and the weak candidates only (no extra SQL, no model call)."""
    seeds = {}
    for row in top_matches[:3]:
        if row.get("turn_id"):
            seeds.setdefault(row["turn_id"], row)
    if len(seeds) < 2 or not pool:
        return {}

    def terms(row):
        return set(bigram_terms(fts_index_text(row["content"]).casefold(), stopwords))

    query_terms = set(bigram_terms(query.casefold(), stopwords))
    support = Counter(term for row in seeds.values() for term in terms(row) - query_terms)
    corroborated = {term for term, count in support.items() if count >= 2}
    if not corroborated:
        return {}
    candidates = {row["rowid"]: terms(row) & corroborated for row in [*top_matches, *pool]}
    frequency = Counter(term for matched in candidates.values() for term in matched)
    total = len(candidates)
    weights = {term: math.log1p((total - count + 0.5) / (count + 0.5))
               for term, count in frequency.items() if count <= total / 4}
    return {rid: weight * sum(sorted((weights[t] for t in matched if t in weights), reverse=True)[:2])
            for rid, matched in candidates.items() if matched}


def hybrid_search(conn, query, cfg=None, session_id=None, since=None, until=None, query_vec=None,
                  embed_fn=None):
    """Vector + FTS search with the ranking formula and the result shaping of §5.
    Returns {"results", "pairs", "pairs_omitted"}."""
    empty ={"results": [], "pairs": {}, "pairs_omitted": {}}
    if not query or not query.strip():
        return empty
    limit = int(_cfg(cfg, "search_result_limit"))
    k = 3 * limit
    if query_vec is None:
        try:
            query_vec = (embed_fn or embed_query)(query)
        except Exception as e:  # noqa: BLE001
            query_vec = None
            print(f"Warning: vector search degraded (embed_query failed: {type(e).__name__}: {e})",
                  file=sys.stderr)
    vec_rows = []
    if query_vec is not None:
        try:
            vec_rows = search_vector(conn, query_vec, k, since, until)
        except Exception as e:  # noqa: BLE001
            print(f"Warning: vector search failed ({type(e).__name__}: {e})", file=sys.stderr)
            vec_rows = []
    # fts_stopwords: English function words are not keyword terms (not in the specification)
    stop = bool(_cfg(cfg, "fts_stopwords"))
    try:
        tri_rows = search_fts(conn, query, k, since, until, stopwords=stop)
    except Exception as e:  # noqa: BLE001
        print(f"Warning: keyword search failed ({type(e).__name__}: {e})", file=sys.stderr)
        tri_rows = []
    try:
        bi_rows = search_fts_bigram(conn, query, k, since, until, stopwords=stop)
    except Exception as e:  # noqa: BLE001
        print(f"Warning: bigram keyword search failed ({type(e).__name__}: {e})", file=sys.stderr)
        bi_rows = []

    small_db = count_memories(conn) <= 2
    threshold = _cfg(cfg, "bm25_min_threshold")
    kw = {}
    rows_by_rowid = {}
    for table_rows in (tri_rows, bi_rows):
        if not table_rows:
            continue
        max_abs = max(-r["bm25"] for r in table_rows)
        for r in table_rows:
            rel = keyword_relevance(r["bm25"], max_abs, threshold, small_db)
            kw[r["rowid"]] = max(kw.get(r["rowid"], 0.0), rel)
            rows_by_rowid.setdefault(r["rowid"], r)
    real_cos = {}
    for r in vec_rows:
        real_cos[r["rowid"]] = cosine_sim_from_l2(r["distance"])
        rows_by_rowid.setdefault(r["rowid"], r)

    vmin = _cfg(cfg, "vector_min_cos")
    half_life = _cfg(cfg, "half_life_days")
    min_score = _cfg(cfg, "min_score")
    now = datetime.now(timezone.utc)

    def make(rowid, cos_value):
        base = rows_by_rowid[rowid]
        kr = kw.get(rowid, 0.0)
        decay = compute_time_decay(base["timestamp"], half_life, now)
        bias = b_session(base.get("session_id"), session_id)
        score, fscore = combined_score(cos_value, kr, decay, bias)
        d = {k2: base.get(k2) for k2 in ("rowid", "id", "content", "timestamp", "agent_name",
                                         "session_id", "turn_id")}
        d.update(score=score, filter_score=fscore, cos_sim=cos_value, keyword_relevance=kr)
        return d

    # cross_lang_min_cos (not in the specification; 0 = off): the best vector hit written in the
    # other script (CJK or not) counts as a vector match from this cosine on. e5 gives a question and
    # a record in different languages a lower cosine than a same-language pair, so vector_min_cos
    # alone never lets them through.
    cross_floor = float(_cfg(cfg, "cross_lang_min_cos") or 0)
    cross_best = None
    if cross_floor and real_cos:
        q_cjk = _is_cjk_text(query)
        other = [(c, rid) for rid, c in real_cos.items()
                 if c < vmin and _is_cjk_text(rows_by_rowid[rid]["content"]) != q_cjk]
        if other:
            c_top, rid_top = max(other)
            if c_top >= cross_floor:
                cross_best = rid_top
    # semantic rescue (not in the specification; semantic_rescue_min_cos 0 = off): the closest exchange
    # counts as a vector match below vector_min_cos when its cosine is at least semantic_rescue_min_cos
    # and beats every other exchange by semantic_rescue_margin. A question with an answer usually has
    # one exchange clearly ahead; for a question without one, the nearest records lie close together.
    rescue_floor = float(_cfg(cfg, "semantic_rescue_min_cos") or 0)
    rescued = None
    if rescue_floor and real_cos:
        best = {}
        for rid, c in real_cos.items():
            key = rows_by_rowid[rid].get("turn_id") or ("row", rid)
            if key not in best or c > best[key][0]:
                best[key] = (c, rid)
        ranked = sorted(best.values(), reverse=True)
        top_c, top_rid = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        if vmin > top_c >= rescue_floor and top_c - second >= float(_cfg(cfg, "semantic_rescue_margin")):
            rescued = top_rid
    # kw_only_min_terms (not in the specification; 0 or 1 = off): a row found only by the keywords
    # goes to Top matches only when it holds that many distinct question terms; otherwise it can
    # still be a weak match. A question with fewer terms needs all of its terms ("Lincoln", "Lemon
    # Squeezy"): otherwise no keyword row could ever reach Top matches.
    min_terms = int(_cfg(cfg, "kw_only_min_terms") or 0)
    q_terms = (fts_terms(query, stop), bigram_terms(query, stop)) if min_terms > 1 else None
    if q_terms:
        min_terms = min(min_terms, _query_term_count(q_terms))

    main, weak_pool = [], {}
    for rowid in rows_by_rowid:
        rc = real_cos.get(rowid)
        in_fts = rowid in kw
        if rc is not None and (rc >= vmin or rowid == cross_best or rowid == rescued):
            cand = make(rowid, rc)
        elif in_fts:
            if q_terms and _matched_terms(rows_by_rowid[rowid]["content"], q_terms) < min_terms:
                weak_pool[rowid] = make(rowid, rc or 0.0)
                continue
            cand = make(rowid, 0.0)  # an FTS-only hit
        else:
            weak_pool[rowid] = make(rowid, rc or 0.0)  # step 1: below vector_min_cos
            continue
        if cand["filter_score"] < min_score:  # step 2
            weak_pool[rowid] = make(rowid, rc if rc is not None else 0.0)
            continue
        main.append(cand)
    main.sort(key=_order_key, reverse=True)

    if _cfg(cfg, "reply_sim_rerank_enabled"):  # 2b
        main = rerank_by_reply_similarity(conn, main, query_vec, cfg)
    if _cfg(cfg, "version_order_enabled"):  # 3
        try:
            main = _order_versions_newest_first(conn, main, cfg)
        except Exception as e:  # noqa: BLE001
            print(f"Warning: version ordering skipped ({type(e).__name__}: {e})", file=sys.stderr)
    ratio = _cfg(cfg, "relative_min_score_ratio")  # 4
    if main and ratio > 0:
        top = max(r["filter_score"] for r in main)
        kept = []
        for r in main:
            if r["filter_score"] >= ratio * top or r.get("_version_group"):
                kept.append(r)
            else:
                rc = real_cos.get(r["rowid"])
                weak_pool[r["rowid"]] = make(r["rowid"], rc if rc is not None else 0.0)
        main = kept
    main = _collapse_identical_content(main)  # 5
    if _cfg(cfg, "rerank_enabled") and len(main) > 1:  # 5b: the first rerank_candidates rows, then the rest
        n_rerank = max(2, int(_cfg(cfg, "rerank_candidates")))
        head = _rerank_by_cross_encoder(main[:n_rerank], query, cfg)
        if head != main[:n_rerank]:
            main = head + main[n_rerank:]
            if _cfg(cfg, "version_order_enabled"):   # the rerank moved rows: versions newest-first again
                try:
                    main = _order_versions_newest_first(conn, main, cfg)
                except Exception as e:  # noqa: BLE001
                    print(f"Warning: version ordering skipped ({type(e).__name__}: {e})", file=sys.stderr)
    # top_matches_max (not in the specification; 0 = none): a cap on Top matches only
    strong_cap = min(limit, int(_cfg(cfg, "top_matches_max") or 0) or limit)
    # top_matches_session_max (not in the specification; 0 = none): the rows of the current session
    # are already in Claude's context, so they take at most this many Top matches slots and the
    # other sessions fill the rest; slots the other sessions leave free go back to the current
    # session (its older part may have been compacted out of the context). A search without
    # session_id has no current session.
    session_cap = int(_cfg(cfg, "top_matches_session_max") or 0)
    target = min(int(_cfg(cfg, "min_results")), limit)  # 7
    weak_rows = []
    # 6 & 6b: for a fact question (when the rerank model ran), drop candidate rows that contradict explicit
    # query anchors/attribution before capping Top matches; if no consistent row reaches evidence_floor(),
    # move the leading rows to weak matches instead so no merely-related record is shown as Top matches.
    gate_active = bool(main) and _cfg(cfg, "evidence_gate_enabled") and _cfg(cfg, "rerank_enabled") and is_fact_question(query)
    no_evidence = False
    if gate_active and (any("rerank_score" in r for r in main) or (len(main) == 1 and _reranker_ready())):
        fallback_main = _cap_per_turn(main, strong_cap, session_id=session_id, session_cap=session_cap)
        scored_pool = [r for r in main if "rerank_score" in r] or list(main[:1])
        kept_scored = _filter_fact_candidates(scored_pool, query, conn=conn)
        if len(kept_scored) == 1 and "rerank_score" not in kept_scored[0]:
            if not _score_missing_single_row(kept_scored, query, cfg):
                main = fallback_main
                kept_scored = None
        if kept_scored is not None:
            kept_ids = {id(r) for r in kept_scored}
            for r in scored_pool:
                if id(r) not in kept_ids and r.get("rowid") is not None:
                    rc = real_cos.get(r["rowid"])
                    weak_pool.setdefault(r["rowid"], make(r["rowid"], rc if rc is not None else 0.0))
            kept_capped = _cap_per_turn(kept_scored, strong_cap, session_id=session_id, session_cap=session_cap)
            floor = evidence_floor(query, cfg)
            scored_vals = [r["rerank_score"] for r in kept_capped if "rerank_score" in r]
            has_strong = bool(scored_vals) and max(scored_vals) >= floor
            if not has_strong and kept_capped:
                joined_best = _rescue_split_turn_score(kept_capped, query, cfg, conn, scored_pool=scored_pool)
                has_strong = joined_best is not None and joined_best >= floor
            if not has_strong:
                no_evidence = True
                demoted, main = fallback_main[:max(0, target)], []
                for w in demoted:
                    w["_weak"] = True
                weak_rows.extend(demoted)
            else:
                main = kept_capped
    else:
        main = _cap_per_turn(main, strong_cap, session_id=session_id, session_cap=session_cap)  # 6
    if target > 0 and len(main) + len(weak_rows) < target:
        in_main = {r["rowid"] for r in main + weak_rows}
        pool = [w for rid, w in weak_pool.items() if rid not in in_main
                and w["filter_score"] >= WEAK_MIN_FILTER_SCORE]
        # related-term bonus (weak_related_bonus, 0 = off): words that distinct leading results
        # share lift the weak candidates of the same story (a fact told over several exchanges)
        weight = float(_cfg(cfg, "weak_related_bonus") or 0)
        bonus = _related_evidence_bonus(query, main + weak_rows, pool, weight, stop) if weight > 0 else {}
        pool.sort(key=lambda w: (w["filter_score"] + bonus.get(w["rowid"], 0.0), w.get("timestamp") or "",
                                 w.get("id") or ""), reverse=True)
        contents = {r["content"] for r in main + weak_rows}
        counts = {}
        for r in main + weak_rows:
            if r.get("turn_id") is not None:
                counts[r["turn_id"]] = counts.get(r["turn_id"], 0) + 1
        for w in pool:
            if len(main) + len(weak_rows) >= target:
                break
            if w["content"] in contents:
                continue
            t = w.get("turn_id")
            if t is not None and counts.get(t, 0) >= 2:
                continue
            contents.add(w["content"])
            if t is not None:
                counts[t] = counts.get(t, 0) + 1
            w["_weak"] = True
            weak_rows.append(w)

    results = [_public_row(r) for r in main] + [_public_row(r, weak=True) for r in weak_rows]
    pairs, omitted = _build_pairs(conn, results, cfg)  # 8
    out = {"results": results, "pairs": pairs, "pairs_omitted": omitted}
    if no_evidence:
        out["no_evidence"] = True
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt_saved(ts) -> str:
    dt = _parse_ts(ts)
    if dt is None:
        return str(ts)
    try:
        local = dt.astimezone()
    except (OSError, OverflowError, ValueError):
        local = dt
    return f"{local:%Y-%m-%d %H:%M} (UTC{local:%z})"


HEADER = "# Recalled Memory Context"
NO_RESULTS = "_No relevant memories found._"
NO_EVIDENCE_NOTE = ("_(No stored record answers this question; the rows below are only related. "
                    "Do not take a date, number or decision from them as the answer.)_")
VERSION_NOTE = ("_If several versions of the same content appear, the one with the newest `saved` "
                "time is the current one._")


def _notice_lines(notices):
    return "".join(f"> ⚠️ N3MC notice: {m}\n\n" for m in (notices or []))


def _turn_mark(r):
    """` turn=<turn_id>` for a record that has one, so a hit can be opened with --show-turn / --recall-thread."""
    t = r.get("turn_id")
    return f" turn={t}" if t else ""


def render_memory_context(query, data, notices=None, dedupe_pairs=False, allow_show_turn=True) -> str:
    results = (data or {}).get("results") or []
    pairs = (data or {}).get("pairs") or {}
    omitted = (data or {}).get("pairs_omitted") or {}
    strong = [r for r in results if not r.get("weak")]
    weak = [r for r in results if r.get("weak")]
    out = [f"{HEADER}\nSearch query: {query}\n\n", _notice_lines(notices)]
    n = 0
    shown_top = {}
    if strong:
        out.append("## Top matches (use these to answer the question)\n\n")
        out.append(VERSION_NOTE + "\n\n")
        for r in strong:
            n += 1
            shown_top.setdefault(r.get("id"), n)
            out.append(f"## [{n}] score={r['score']:.4f} saved={_fmt_saved(r['timestamp'])} "
                       f"{r.get('agent_name') or '-'}{_turn_mark(r)}\n{r['content']}\n\n")
    else:
        out.append(NO_RESULTS + "\n")
        if (data or {}).get("no_evidence"):
            out.append(NO_EVIDENCE_NOTE + "\n")
        out.append("\n")
    if weak:
        out.append("## Possibly related (weak matches — may be unrelated)\n\n")
        for r in weak:
            n += 1
            out.append(f"## [{n}] score={r['score']:.4f} saved={_fmt_saved(r['timestamp'])} "
                       f"{r.get('agent_name') or '-'}{_turn_mark(r)}\n{r['content']}\n\n")
    turn_ids = list(pairs)
    for t in omitted:
        if t not in turn_ids:
            turn_ids.append(t)
    if turn_ids:
        out.append("## Previous matching Q-A exchanges (supplementary context)\n\n")
        for t in turn_ids:
            rows = pairs.get(t) or []
            saved = f" saved={_fmt_saved(rows[0]['timestamp'])}" if rows else ""
            out.append(f"### turn_id: {t}{saved}\n")
            for row in rows:
                # a chunk already printed under Top matches is not printed twice (pair_dedupe_enabled)
                k = shown_top.get(row.get("id")) if dedupe_pairs else None
                out.append((row["content"] if k is None else f"_(shown above as [{k}])_") + "\n")
            if t in omitted:
                if allow_show_turn:
                    out.append(f"_({omitted[t]} more chunk(s) of this exchange omitted. Full text: "
                               f"`python -m n3memorycore_free_antigravity.n3memory --show-turn {t}`)_\n")
                else:
                    out.append(f"_({omitted[t]} more chunk(s) of this exchange omitted.)_\n")
            out.append("\n")
    return "".join(out).rstrip("\n") + "\n"


def render_placeholder(text, notices=None) -> str:
    """Output without results: the header, the notices, then the placeholder line."""
    return f"{HEADER}\n\n{_notice_lines(notices)}{text}\n"
