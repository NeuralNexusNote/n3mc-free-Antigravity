"""N3MemoryCore Free for Antigravity の埋め込み・検索・順位付け・整形層."""

from __future__ import annotations

import math
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any

from .database import (
    _EN_FTS_STOPWORDS,
    bigram_query_terms,
    bigram_text,
    build_bigram_query,
    check_exact_duplicate,
    count_memories,
    delete_memory,
    deserialize_vector,
    find_unindexed_memories,
    fts_index_text,
    fts_query_terms,
    get_all_memories,
    get_connection,
    get_memories_by_turn_id,
    get_vector,
    init_db,
    insert_memory,
    search_fts,
    search_fts_bigram,
    search_vector,
    serialize_vector,
    strip_fts_punctuation,
)

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-base"
MODEL_RETRY_SECONDS = 60
NO_RESULTS = "_No relevant memories found._"

_EMBED_MODEL_NAME: str = DEFAULT_EMBED_MODEL
_MODEL_INSTANCE: Any = None
_MODEL_LOADED_NAME: str | None = None
_MODEL_LAST_FAILED_AT: float | None = None
_MODEL_LAST_FAILED_ERR: Exception | None = None

_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,})([^`]*)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
_SURROGATE_PAIR_RE = re.compile(r"([\ud800-\udbff])([\udc00-\udfff])")
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _combine_surrogate_pair(match: re.Match[str]) -> str:
    hi = ord(match.group(1)) - 0xD800
    lo = ord(match.group(2)) - 0xDC00
    return chr(0x10000 + (hi << 10) + lo)


def set_embed_model(name: str) -> None:
    """使用する埋め込みモデル名を設定する."""
    global _EMBED_MODEL_NAME, _MODEL_INSTANCE, _MODEL_LOADED_NAME, _MODEL_LAST_FAILED_AT, _MODEL_LAST_FAILED_ERR
    if name and name != _EMBED_MODEL_NAME:
        _EMBED_MODEL_NAME = name
        _MODEL_INSTANCE = None
        _MODEL_LOADED_NAME = None
        _MODEL_LAST_FAILED_AT = None
        _MODEL_LAST_FAILED_ERR = None


def _load_model(name: str) -> Any:
    """SentenceTransformer をロードする. 失敗時は完全なローカルスナップショットへフォールバック."""
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    try:
        return SentenceTransformer(name)
    except Exception as orig_exc:  # noqa: BLE001
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            local_path = snapshot_download(name, local_files_only=True)
            if local_path:
                return SentenceTransformer(local_path)
        except Exception:  # noqa: BLE001
            pass
        raise orig_exc


def get_model(name: str | None = None) -> Any:
    """埋め込みモデルをキャッシュ付きで取得する（失敗後 60 秒は再試行しない）."""
    global _MODEL_INSTANCE, _MODEL_LOADED_NAME, _MODEL_LAST_FAILED_AT, _MODEL_LAST_FAILED_ERR
    target = name or _EMBED_MODEL_NAME
    if _MODEL_INSTANCE is not None and _MODEL_LOADED_NAME == target:
        return _MODEL_INSTANCE

    now = time.monotonic()
    if (
        _MODEL_LAST_FAILED_AT is not None
        and _MODEL_LOADED_NAME == target
        and (now - _MODEL_LAST_FAILED_AT) < MODEL_RETRY_SECONDS
    ):
        raise RuntimeError(f"Embedding model unavailable (cooldown): {_MODEL_LAST_FAILED_ERR}")

    try:
        model = _load_model(target)
        _MODEL_INSTANCE = model
        _MODEL_LOADED_NAME = target
        _MODEL_LAST_FAILED_AT = None
        _MODEL_LAST_FAILED_ERR = None
        return model
    except Exception as exc:  # noqa: BLE001
        _MODEL_INSTANCE = None
        _MODEL_LOADED_NAME = target
        _MODEL_LAST_FAILED_AT = now
        _MODEL_LAST_FAILED_ERR = exc
        print(f"N3MC: failed to load embedding model '{target}': {exc}", file=sys.stderr)
        raise


def embed_passage(text: str) -> list[float]:
    """保存用テキストを 'passage: ' 接頭辞付き・L2 正規化で埋め込む."""
    model = get_model()
    vec = model.encode("passage: " + (text or ""), normalize_embeddings=True)
    return [float(x) for x in vec]


def embed_query(text: str) -> list[float]:
    """検索クエリを 'query: ' 接頭辞付き・L2 正規化で埋め込む."""
    model = get_model()
    vec = model.encode("query: " + (text or ""), normalize_embeddings=True)
    return [float(x) for x in vec]


def sanitize_surrogates(obj: Any) -> Any:
    """単独サロゲートを文字列・dict・list から再帰的に除去する（揃ったサロゲート対はその文字にする）."""
    if obj is None:
        return None
    if isinstance(obj, str):
        combined = _SURROGATE_PAIR_RE.sub(_combine_surrogate_pair, obj)
        return _LONE_SURROGATE_RE.sub("", combined)
    if isinstance(obj, dict):
        return {sanitize_surrogates(k): sanitize_surrogates(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_surrogates(v) for v in obj]
    return obj


def purify_text(text: str) -> str:
    """単独サロゲートを除去し、閉じたフェンスコードブロックを [code omitted] に置換する."""
    if not text:
        return ""
    cleaned = sanitize_surrogates(text)
    lines = cleaned.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        line_no_cr = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        m = _OPEN_FENCE_RE.match(line_no_cr)
        if m:
            ticks = len(m.group(1))
            close_idx = -1
            for j in range(i + 1, n):
                cand = lines[j][:-1] if lines[j].endswith("\r") else lines[j]
                stripped = cand.strip(" \t")
                if len(stripped) >= ticks and set(stripped) == {"`"}:
                    close_idx = j
                    break
            if close_idx != -1:
                out.append("[code omitted]")
                i = close_idx + 1
                continue
        out.append(raw_line)
        i += 1
    return "\n".join(out)


def _hard_window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    step = max(1, max_chars - min(overlap, max_chars - 1))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _overlap_tail(cur: str, n: int) -> str:
    """The last ``n`` characters of ``cur``; when that cut falls inside an ASCII word, the tail starts after
    its first whitespace instead (the overlap starts at a word). A tail without whitespace is kept."""
    if n <= 0:
        return ""
    tail = cur[-n:]
    if len(cur) > n and _is_ascii_word_char(cur[-n - 1]) and _is_ascii_word_char(tail[0]):
        for i, ch in enumerate(tail):
            if ch.isspace():
                return tail[i:].lstrip()
    return tail


def _pack_units(units: list[str], sep: str, max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for unit in units:
        if not unit:
            continue
        if len(unit) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_hard_window(unit, max_chars, overlap))
            continue
        if not cur:
            cur = unit
        elif len(cur) + len(sep) + len(unit) <= max_chars:
            cur = cur + sep + unit
        else:
            chunks.append(cur)
            # オーバーラップ＋区切り＋次ユニットが max_chars を超えないように短縮し、語の途中から始めない
            tail = _overlap_tail(cur, min(overlap, max_chars - len(unit) - len(sep)))
            cur = (tail + sep + unit) if tail else unit
    if cur:
        chunks.append(cur)
    return chunks


def chunk_text(text: str, max_chars: int = 400, overlap: int = 40) -> list[str]:
    """テキストを段落→文→ハードウィンドウ階層で max_chars 以内に分割する."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return _hard_window(text, max_chars, overlap)

    # 段落単位で max_chars を超えるものは文単位へ分解
    flat_units: list[str] = []
    use_para_sep = True
    for p in paragraphs:
        if len(p) <= max_chars:
            flat_units.append(p)
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip()]
            if len(sents) > 1:
                use_para_sep = False
                for s in sents:
                    if len(s) <= max_chars:
                        flat_units.append(s)
                    else:
                        flat_units.extend(_hard_window(s, max_chars, overlap))
            else:
                flat_units.extend(_hard_window(p, max_chars, overlap))

    sep = "\n\n" if use_para_sep else " "
    return _pack_units(flat_units, sep, max_chars, overlap)


def add_chunk_prefixes(chunks: list[str], role: str) -> list[str]:
    """チャンクへ [role] または [role i/N] 接頭辞を付与する."""
    n = len(chunks)
    if n == 0:
        return []
    if n == 1:
        return [f"[{role}] {chunks[0]}"]
    return [f"[{role} {i}/{n}] {c}" for i, c in enumerate(chunks, start=1)]


def cosine_sim_from_l2(l2_distance: float) -> float:
    """L2 正規化ベクトルのユークリッド距離からコサイン類似度を算出する."""
    val = 1.0 - (float(l2_distance) ** 2) / 2.0
    return max(0.0, val)


def compute_time_decay(
    ts: str,
    half_life_days: float,
    now: datetime | None = None,
) -> float:
    """半減期 half_life_days に基づく時間減衰係数を算出する."""
    if not ts or half_life_days <= 0:
        return 1.0
    try:
        s = str(ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = now if now is not None else datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        days = max(0.0, (ref - dt).total_seconds() / 86400.0)
        return float(2.0 ** (-days / float(half_life_days)))
    except Exception:  # noqa: BLE001
        return 1.0


def keyword_relevance(
    bm25: float,
    max_abs: float,
    threshold: float,
    small_db: bool = False,
) -> float:
    """FTS5 の負の bm25() スコアを [0.0, 1.0] に正規化する."""
    abs_val = -float(bm25)
    if abs_val <= 0.0 or max_abs <= 0.0:
        return 0.0
    if small_db:
        return min(1.0, abs_val / max_abs)
    if abs_val < float(threshold):
        return 0.0
    return min(1.0, abs_val / max(1.0, float(max_abs)))


def b_session(record_session: str | None, current_session: str | None) -> float:
    """Free 版のセッション一致バイアス（一致=1.0、不一致または NULL=0.6）."""
    if current_session is not None and record_session == current_session:
        return 1.0
    return 0.6


def combined_score(
    cos_sim: float,
    keyword_relevance_val: float,
    time_decay_val: float,
    b_session_val: float,
) -> tuple[float, float]:
    """(score, filter_score) の組を返す."""
    filter_score = float(cos_sim) * 0.7 + float(keyword_relevance_val) * 0.3
    score = filter_score * float(time_decay_val) * float(b_session_val)
    return score, filter_score


def _fmt_saved(ts: str) -> str:
    """UTC ISO タイムスタンプをローカル時刻 'YYYY-MM-DD HH:MM (UTC±hhmm)' へ整形する."""
    if not ts:
        return "-"
    try:
        s = str(ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone()
        offset = local_dt.strftime("%z") or "+0000"
        return f"{local_dt.strftime('%Y-%m-%d %H:%M')} (UTC{offset})"
    except Exception:  # noqa: BLE001
        return str(ts)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _vec_cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, _dot(a, b) / (na * nb)))


def _is_assistant_row(content: str) -> bool:
    c = str(content or "")
    return c.startswith("[assistant") or c.startswith("[claude")


def _rerank_by_reply_similarity(
    conn: Any,
    results: list[dict[str, Any]],
    query_vec: list[float] | None,
    cfg: dict[str, Any],
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    if not results or query_vec is None or not cfg.get("reply_sim_rerank_enabled", False):
        return results
    turn_ids = list({r["turn_id"] for r in results if r.get("turn_id")})
    if not turn_ids:
        return results
    try:
        placeholders = ",".join("?" for _ in turn_ids)
        clauses = [f"m.turn_id IN ({placeholders})"]
        params: list[Any] = list(turn_ids)
        if since is not None:
            clauses.append("m.timestamp >= ?")
            params.append(since)
        if until is not None:
            clauses.append("m.timestamp <= ?")
            params.append(until)
        where = " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT m.turn_id, m.content, mv.embedding
              FROM memories m
              JOIN memories_vec mv ON mv.rowid = m.rowid
             WHERE {where}
            """,
            params,
        ).fetchall()
    except Exception:  # noqa: BLE001
        return results

    vecs_by_turn: dict[str, list[list[float]]] = {}
    for row in rows:
        tid, content, blob = row[0], row[1], row[2]
        if _is_assistant_row(content) and blob is not None:
            vecs_by_turn.setdefault(tid, []).append(deserialize_vector(bytes(blob)))

    alpha = float(cfg.get("reply_sim_alpha", 0.3))
    floor = float(cfg.get("reply_sim_floor", 0.80))
    span = float(cfg.get("reply_sim_span", 0.15))
    best_score = max((float(r["score"]) for r in results), default=0.0)
    if best_score <= 0.0 or span <= 0.0:
        return results

    for r in results:
        tid = r.get("turn_id")
        vecs = vecs_by_turn.get(tid) if tid else None
        if not vecs:
            cos_r = 0.0
        else:
            dim = len(vecs[0])
            avg = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
            cos_r = _vec_cosine(avg, query_vec)
        norm_s = float(r["score"]) / best_score
        reply_term = max(0.0, (cos_r - floor) / span)
        r["score"] = (1.0 - alpha) * norm_s + alpha * reply_term

    results.sort(key=lambda r: (r["score"], r.get("timestamp", ""), r.get("id", "")), reverse=True)
    return results


def _order_versions_newest_first(
    conn: Any,
    results: list[dict[str, Any]],
    cfg: dict[str, Any],
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """同じ内容の新しい版を上に並べる（§5 手順 3）."""
    if not results or not cfg.get("version_order_enabled", True):
        return results
    threshold = float(cfg.get("version_sim_threshold", 0.98))
    min_chars = int(cfg.get("version_min_chars", 100))

    turn_ids: list[str] = []
    seen_tids: set[str] = set()
    for r in results:
        tid = r.get("turn_id")
        if tid and tid not in seen_tids:
            seen_tids.add(tid)
            turn_ids.append(tid)
    if len(turn_ids) < 2:
        return results

    rep_vec: dict[str, list[float]] = {}
    turn_key: dict[str, tuple[str, str]] = {}
    for tid in turn_ids:
        siblings = get_memories_by_turn_id(conn, tid, since=since, until=until)
        if not siblings:
            continue
        turn_key[tid] = (str(siblings[0].get("timestamp", "")), str(siblings[0].get("id", "")))
        for s in siblings:
            if _is_assistant_row(s.get("content", "")) and len(str(s.get("content", ""))) >= min_chars:
                vec = get_vector(conn, int(s["rowid"]))
                if vec is not None:
                    rep_vec[tid] = vec
                    break

    valid_tids = [t for t in turn_ids if t in rep_vec]
    if len(valid_tids) < 2:
        return results

    # Union-Find で推移的にグループ化
    parent = {t: t for t in valid_tids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(valid_tids)):
        for j in range(i + 1, len(valid_tids)):
            ta, tb = valid_tids[i], valid_tids[j]
            if _vec_cosine(rep_vec[ta], rep_vec[tb]) >= threshold:
                ra, rb = find(ta), find(tb)
                if ra != rb:
                    parent[rb] = ra

    groups: dict[str, list[str]] = {}
    for t in valid_tids:
        groups.setdefault(find(t), []).append(t)

    out = list(results)
    for members in groups.values():
        if len(members) < 2:
            continue
        member_set = set(members)
        positions = [idx for idx, r in enumerate(out) if r.get("turn_id") in member_set]
        if len(positions) < 2:
            continue
        saved_scores = [(out[p]["score"], out[p]["filter_score"]) for p in positions]
        rows_by_tid: dict[str, list[dict[str, Any]]] = {}
        for p in positions:
            r = out[p]
            rows_by_tid.setdefault(r["turn_id"], []).append(r)

        ordered_tids = sorted(rows_by_tid.keys(), key=lambda t: turn_key.get(t, ("", "")), reverse=True)
        reordered_rows: list[dict[str, Any]] = []
        for t in ordered_tids:
            for r in rows_by_tid[t]:
                r["_version_group"] = True
                reordered_rows.append(r)

        for pos, row, (pos_score, pos_filter) in zip(positions, reordered_rows, saved_scores):
            row["score"] = pos_score
            row["filter_score"] = pos_filter
            out[pos] = row

    return out


# 手順 4b: 答えのある往復。返答は 。!！?？ の続き・改行・空白の前の ASCII の "." で部分に分ける("1.5" は分けない)。
# 部分の終わり(終わりの空白・閉じかっこ・閉じ引用符を除く)が ? か ？ なら、疑問符で終わる("!?" と "?!" も同じ)。
_ROLE_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
_PART_SPLIT_RE = re.compile(r"(?<=[。!！?？])(?![。!！?？)）」』】〕\]}\"'”’》〉])|\n|(?<=\.)\s")
_PART_TRAIL = " \t\r\n\u3000)）」』】〕]}\"'”’》〉"


def _strip_role(content: str | None) -> str:
    return _ROLE_PREFIX_RE.sub("", content or "", count=1).strip()


def _ends_with_question(part: str) -> bool:
    s = part.rstrip(_PART_TRAIL)
    if not s:
        return False
    if s[-1] in "?？":
        return True
    return s[-1] in "!！" and len(s) >= 2 and s[-2] in "?？"


def _is_question_row(content: str | None) -> bool:
    return str(content or "").startswith("[user") and _ends_with_question(_strip_role(content))


def reply_tier(reply: str | None) -> int:
    """1: 返答があり、終わりが疑問符でない。2: 疑問符で終わるが、その前に疑問符で終わらない部分がある。
    3: 返答がない、または返答のすべての部分が疑問符で終わる(聞き返しだけ)。"""
    parts = [x.strip() for x in _PART_SPLIT_RE.split(reply or "") if x and x.strip()]
    if not parts:
        return 3
    if not _ends_with_question(parts[-1]):
        return 1
    return 3 if all(_ends_with_question(x) for x in parts) else 2


def _reply_tiers(
    conn: Any, turn_ids: Any, since: str | None = None, until: str | None = None
) -> dict[str, int]:
    """候補の往復の返答を、検索と同じ期間で 1 回の SQL で読み、往復ごとの段を返す."""
    texts: dict[str, list[str]] = {str(t): [] for t in turn_ids}
    extra, params = "", []
    if since is not None:
        extra += " AND timestamp >= ?"
        params.append(since)
    if until is not None:
        extra += " AND timestamp <= ?"
        params.append(until)
    tids = list(texts)
    for i in range(0, len(tids), 500):
        part = tids[i:i + 500]
        q = ",".join("?" * len(part))
        for tid, c in conn.execute(
            f"SELECT turn_id, content FROM memories WHERE turn_id IN ({q}){extra} ORDER BY rowid",
            part + params,
        ):
            if _is_assistant_row(c):
                texts[str(tid)].append(_strip_role(c))
    return {t: reply_tier("\n".join(v)) for t, v in texts.items()}


def _answered_choice(
    conn: Any, results: list[dict[str, Any]], query: str, since: str | None, until: str | None
) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]]]:
    """決まり 1: 同じ文の質問の行([user] で疑問符で終わる)は、いちばん小さい段の往復のうち新しいものを代表にする。
    決まり 2: 検索の問いと同じ文の質問で、往復がすべて段 3 なら、その往復の行は通常の行にしない。
    戻り値は (質問の本文 → 代表の行の id, 残す行, 弱い候補に移す行)。"""
    q = (query or "").strip()
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        c = str(r.get("content", ""))
        if r.get("turn_id") is not None and _is_question_row(c):
            groups.setdefault(c, []).append(r)
    asked = {c for c in groups if _strip_role(c) == q}
    todo = {c: rows for c, rows in groups.items() if len(rows) >= 2 or c in asked}
    if not todo:
        return {}, results, []
    tiers = _reply_tiers(conn, {str(r["turn_id"]) for rows in todo.values() for r in rows}, since, until)
    rep: dict[str, str] = {}
    drop: set[str] = set()
    for c, rows in todo.items():
        best = min(tiers.get(str(r["turn_id"]), 3) for r in rows)
        if c in asked:
            drop.update(str(r["turn_id"]) for r in rows if tiers.get(str(r["turn_id"]), 3) == 3)
            if best == 3:
                continue
        rep[c] = str(max(
            (r for r in rows if tiers.get(str(r["turn_id"]), 3) == best),
            key=lambda x: (str(x.get("timestamp", "")), str(x.get("id", ""))),
        )["id"])
    kept = [r for r in results if str(r.get("turn_id")) not in drop or r.get("turn_id") is None]
    moved = [r for r in results if r.get("turn_id") is not None and str(r.get("turn_id")) in drop]
    return rep, kept, moved


def _collapse_identical_content(
    results: list[dict[str, Any]], rep: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """完全に同じ content を最上位位置へ 1 件に集約し、順位値以外は最新レコードから取る
    (rep にある質問は、その代表の行から取る)."""
    rep = rep or {}
    by_content: dict[str, list[int]] = {}
    for idx, r in enumerate(results):
        by_content.setdefault(str(r.get("content", "")), []).append(idx)

    ranking_keys = ("score", "filter_score", "cos_sim", "keyword_relevance", "_version_group")
    collapsed: list[dict[str, Any]] = []
    emitted: set[str] = set()
    for idx, r in enumerate(results):
        content = str(r.get("content", ""))
        if content in emitted:
            continue
        emitted.add(content)
        idxs = by_content[content]
        if len(idxs) == 1:
            collapsed.append(r)
            continue
        top_row = results[idxs[0]]
        chosen = [results[i] for i in idxs if str(results[i].get("id")) == rep.get(content)]
        newest_row = chosen[0] if chosen else max(
            (results[i] for i in idxs),
            key=lambda x: (str(x.get("timestamp", "")), str(x.get("id", ""))),
        )
        merged = dict(newest_row)
        for k in ranking_keys:
            if k in top_row:
                merged[k] = top_row[k]
            else:
                merged.pop(k, None)
        collapsed.append(merged)
    return collapsed


def _bigram_terms(text: str) -> set[str]:
    q = build_bigram_query(fts_index_text(text))
    if not q:
        return set()
    terms: set[str] = set()
    for part in q.split(" OR "):
        t = part.strip().strip('"').replace('""', '"').lower()
        if t:
            terms.add(t)
    return terms


def _compute_weak_related_bonuses(
    normal_results: list[dict[str, Any]],
    weak_candidates: list[dict[str, Any]],
    query: str,
    bonus_weight: float,
) -> dict[str, float]:
    """弱い候補の関連語 IDF 加点を計算する（§5 手順 7）."""
    if bonus_weight <= 0.0 or not weak_candidates:
        return {}
    seed_rows: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for r in normal_results[:3]:
        tid = r.get("turn_id")
        if tid and tid not in seen_tids:
            seen_tids.add(tid)
            seed_rows.append(r)
    if len(seed_rows) < 2:
        return {}

    query_terms = _bigram_terms(query)
    term_seed_counts: dict[str, int] = {}
    for sr in seed_rows:
        for t in _bigram_terms(str(sr.get("content", ""))):
            if t not in query_terms:
                term_seed_counts[t] = term_seed_counts.get(t, 0) + 1

    related_terms = {t for t, cnt in term_seed_counts.items() if cnt >= 2}
    if not related_terms:
        return {}

    all_rows = list(normal_results) + list(weak_candidates)
    n_total = len(all_rows)
    if n_total == 0:
        return {}

    row_terms: list[set[str]] = []
    df_counts: dict[str, int] = {}
    for r in all_rows:
        rt = _bigram_terms(str(r.get("content", ""))) & related_terms
        row_terms.append(rt)
        for t in rt:
            df_counts[t] = df_counts.get(t, 0) + 1

    idf_map: dict[str, float] = {}
    for t, df in df_counts.items():
        if df <= n_total / 4.0:
            idf_map[t] = math.log(1.0 + (n_total - df + 0.5) / (df + 0.5))

    bonuses: dict[str, float] = {}
    offset = len(normal_results)
    for i, cand in enumerate(weak_candidates):
        rt = row_terms[offset + i]
        idfs = sorted((idf_map[t] for t in rt if t in idf_map), reverse=True)
        if idfs:
            bonuses[str(cand["id"])] = bonus_weight * sum(idfs[:2])
    return bonuses


# ---------------------------------------------------------------------------
# CPU 根拠検証ゲート（未登録事実に対する関連記録の誤提示抑止）
# ---------------------------------------------------------------------------

_FACT_QUERY_JA_RE = re.compile(
    r"(?:[?？]\s*$|"
    r"(?:何|なに|なんの|どこ|いつ|誰|だれ|どなた|いくら|いくつ|どの|どれ|なぜ|"
    r"教えて|おしえて|知りたい|わかる|分かる|確認したい|したっけ|だっけ|ですか|ますか|でしょうか))"
)
_FACT_QUERY_EN_RE = re.compile(
    r"(?:\?\s*$|^\s*(?:what|which|who|whom|whose|where|when|why|how)\b)",
    re.IGNORECASE,
)
_INTERROGATIVE_USER_RE = re.compile(
    r"(?:[?？]\s*[。！!]*$|"
    r"(?:ですか|ますか|でしょうか|かな|っけ|かい|教えて(?:ください)?)\s*[。！!]*$|"
    r"^\s*(?:what|which|who|where|when|why|how|is|are|do|does|did|can|could|would|should)\b)",
    re.IGNORECASE,
)
_JA_TRAILING_BOILERPLATE_RE = re.compile(
    r"(?:について(?:も)?|に関して)?\s*(?:は|って|を|が)?\s*"
    r"(?:何(?:曜日|番|日|時(?:間)?|度|分|秒|件|個|人|名|円|割|%|回|年|月|歳)?|"
    r"なに|どこ|いつ|誰|だれ|いくら|いくつ|どのくらい|どれくらい|どう|"
    r"教えて(?:ください|下さい)?|おしえて(?:ください)?|知りたい(?:です)?|わかる|分かる|"
    r"したっけ|だっけ|ですか|ますか|でしょうか|かな|かい)+\s*[?？。！!]*$"
)

_QUOTED_ENTITY_RE = re.compile(r"[「『]([^」』]{2,32})[」』]")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]*")
_KATAKANA_RUN_RE = re.compile(r"[\u30a1-\u30faー]{2,}")
_KANJI_RUN_RE = re.compile(r"[\u3005-\u3007\u3400-\u9fff\uf900-\ufaff]+")

_EN_GENERIC_QUERY_WORDS = frozenset(
    {
        "app", "application", "call", "called", "change", "charge", "check", "choose", "chosen",
        "code", "config", "configuration", "current", "currently", "data", "date", "default",
        "detail", "details", "does", "file", "files", "find", "give", "info", "information",
        "item", "items", "kind", "latest", "level", "list", "made", "main", "make", "many",
        "maximum", "mean", "minimum", "mode", "much", "name", "named", "number", "option",
        "options", "part", "person", "primary", "project", "rule", "rules", "select", "selected",
        "server", "service", "set", "setting", "settings", "show", "size", "status", "support",
        "supported", "system", "team", "text", "thing", "time", "tool", "total", "type", "unit",
        "user", "users", "value", "values", "version", "versions", "way", "work", "works",
    }
)

_JA_SKIP_1CHAR_KANJI = frozenset(
    "何誰私僕俺今前後中上下内外用版系側時日年月分秒回件個人名数値度番目方事物所場点他各全"
    "教知使動決聞見出入作書読置取持行来言思"
)
_JA_META_NOUNS = frozenset(
    {
        "名前", "氏名", "番号", "方法", "手順", "設定", "内容", "詳細", "情報",
        "一覧", "種類", "理由", "数値", "値", "数", "件数", "回数", "台数", "対象",
    }
)
_JA_HONORIFIC_SUFFIX_RE = re.compile(r"(?:さん|様|氏|君|ちゃん|先生|殿)$")

# 同義語表には依存せず（空表）、否定根拠ベースで判定する
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {}

# 対比される環境・プラットフォームのスコープ定義: (クエリ検出正規表現, 根拠必須正規表現, 対立語正規表現)
_EXCLUSIVE_SCOPES: tuple[tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str] | None], ...] = (
    (
        re.compile(r"(?:\bstaging\b|\bstg\b|ステージング|検証環境)", re.IGNORECASE),
        re.compile(r"(?:\bstaging\b|\bstg\b|ステージング|検証環境)", re.IGNORECASE),
        None,
    ),
    (
        re.compile(r"(?:\bdev(?:elopment)?\s+env(?:ironment)?\b|開発環境)", re.IGNORECASE),
        re.compile(r"(?:\bdev(?:elopment)?\b|開発環境)", re.IGNORECASE),
        None,
    ),
    (
        re.compile(r"(?:\bproduction\b|本番環境)", re.IGNORECASE),
        re.compile(r"(?:\bproduction\b|\bprod\b|本番)", re.IGNORECASE),
        re.compile(r"(?:\bstaging\b|\bstg\b|ステージング|検証環境|開発環境)", re.IGNORECASE),
    ),
    (
        re.compile(r"\bios\b", re.IGNORECASE),
        re.compile(r"\b(?:ios|iphone|ipad|apple|swift)\b", re.IGNORECASE),
        None,
    ),
    (
        re.compile(r"\bandroid\b", re.IGNORECASE),
        re.compile(r"\b(?:android|kotlin)\b", re.IGNORECASE),
        None,
    ),
)

# 質問が要求する回答値の型: (クエリ検出正規表現, assertive_text に必須の根拠正規表現)
_TYPED_FACT_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        # 金額・料金・費用
        re.compile(
            r"(?:参加費|受講料|会費|月額|年額|料金|価格|費用|値段|予算|いくら|"
            r"\b(?:price|pricing|cost|fee|tuition|salary)\b)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:[0-9０-９][0-9０-９,，.]*\s*(?:円|万円|ドル|ユーロ|USD|JPY|EUR)|"
            r"[¥$€£]\s*[0-9]|[0-9]\s*(?:usd|jpy|eur)\b|"
            r"無料|無償|有償|参加費|受講料|料金|価格|費用|月額|年額|\bfree\b)",
            re.IGNORECASE,
        ),
    ),
    (
        # 時刻・スケジュール（何時間＝期間 は除外。日本語直結の 04:30 です 等も拾うため \b を使わない）
        re.compile(
            r"(?:何時(?!間)|時刻|チェックイン|チェックアウト|\bwhat\s+time\b)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:(?<![0-9])\d{1,2}:\d{2}(?![0-9])|\d{1,2}\s*時|午前|午後|深夜|早朝|正午|\b(?:am|pm|jst|utc)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        # 電話番号・メールアドレス・連絡先
        re.compile(
            r"(?:電話番号|携帯番号|携帯電話番号|メールアドレス|\b(?:phone\s+number|email\s+address)\b)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+|(?<![0-9])0\d{1,4}-\d{1,4}-\d{3,4}(?![0-9])|"
            r"電話|メール|\b(?:tel|email|mailto)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        # 特定役職者名
        re.compile(r"(店長|市長|社長|院長|校長|創業者|代表者)"),
        re.compile(r"(?:店長|市長|社長|院長|校長|創業者|代表者)"),
    ),
)


def _is_fact_query(query: str) -> bool:
    q = (query or "").strip()
    if not q or len(q) > 240 or q.count("\n") > 2:
        return False
    return bool(_FACT_QUERY_JA_RE.search(q) or _FACT_QUERY_EN_RE.search(q))


def _is_interrogative_user_chunk(raw_content: str) -> bool:
    c = str(raw_content or "")
    if not c.startswith("[user"):
        return False
    body = fts_index_text(c).strip()
    if not body:
        return True
    return bool(_INTERROGATIVE_USER_RE.search(body))


def _ascii_word_present(word_low: str, text_low: str, ascii_set: set[str]) -> bool:
    if word_low in ascii_set:
        return True
    if any(ch in word_low for ch in ".-+"):
        return word_low in text_low
    if len(word_low) >= 4:
        stem = word_low[:-1] if word_low.endswith("s") else word_low
        if len(stem) >= 4 and any(w == stem or w.startswith(stem) or stem.startswith(w) for w in ascii_set if len(w) >= 4):
            return True
    return False


def _unit_matches_text(unit: str, text_low: str, ascii_set: set[str]) -> bool:
    u = unit.strip()
    if not u:
        return True
    u_low = u.lower()

    # 同義語・略語展開チェック
    syns = _CONCEPT_SYNONYMS.get(u_low) or _CONCEPT_SYNONYMS.get(u)
    if syns:
        for s in syns:
            s_low = s.lower()
            if s_low.isascii() and s_low.isalpha() and len(s_low) <= 3:
                if s_low in ascii_set:
                    return True
            elif s_low in text_low:
                return True

    # ASCII 識別子・英単語
    if u_low.isascii():
        return _ascii_word_present(u_low, text_low, ascii_set)

    # カタカナ語（部分サフィックス『ジョン』『エンド』の誤一致を防ぐため語全体で照合）
    if _KATAKANA_RUN_RE.fullmatch(u):
        if u_low in text_low:
            return True
        # 5文字以上の複合カタカナ語は先頭4文字以上の語幹一致も許容（例: ライブラ ↔ ライブラリ）
        if len(u_low) >= 5 and u_low[:4] in text_low:
            return True
        return False

    # 漢字連なり・引用固有表現
    if u_low in text_low:
        return True
    # 3文字以上で末尾に役割・方向接尾辞（担当者→担当、通知先→通知、発行元→発行）が付く名詞
    if len(u) >= 3 and _KANJI_RUN_RE.fullmatch(u) and u[-1] in "者先元用側内外":
        stem_k = u[:-1]
        if len(stem_k) >= 2 and stem_k not in _JA_META_NOUNS and stem_k in text_low:
            return True
    # 4文字以上の複合漢字名詞（例: 有効期限、状態管理、災害復旧）は末尾2文字の主辞または同義語で照合
    if len(u) >= 4 and _KANJI_RUN_RE.fullmatch(u):
        head_noun = u[-2:]
        if head_noun not in _JA_META_NOUNS and head_noun in text_low:
            return True
        head_syns = _CONCEPT_SYNONYMS.get(head_noun)
        if head_syns and any(s.lower() in text_low for s in head_syns):
            return True
    return False


def _extract_content_units(segment: str, *, drop_meta_if_other: bool = True) -> list[str]:
    """テキスト断片から固有表現・ASCII 語・カタカナ語・漢字名詞を順序付きで抽出する."""
    s = _JA_TRAILING_BOILERPLATE_RE.sub("", (segment or "").strip())
    s = _JA_HONORIFIC_SUFFIX_RE.sub("", s)
    if not s:
        return []

    units: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        k = tok.lower()
        if k and k not in seen:
            seen.add(k)
            units.append(tok)

    for m in _QUOTED_ENTITY_RE.finditer(s):
        _add(m.group(1).strip())

    # 引用符内を空白に置換してから残りの語を抽出
    rem = _QUOTED_ENTITY_RE.sub(" ", s)

    for m in _ASCII_TOKEN_RE.finditer(rem):
        w = m.group(0)
        wl = w.lower()
        if wl in _EN_FTS_STOPWORDS or wl in _EN_GENERIC_QUERY_WORDS:
            continue
        if len(w) >= 2:
            _add(w)

    for m in _KATAKANA_RUN_RE.finditer(rem):
        _add(m.group(0))

    for m in _KANJI_RUN_RE.finditer(rem):
        krun = _JA_HONORIFIC_SUFFIX_RE.sub("", m.group(0))
        if not krun:
            continue
        if len(krun) == 1:
            if krun in _JA_SKIP_1CHAR_KANJI:
                continue
            # ひらがな送り仮名が直後に続く 1 文字漢字は動詞・形容詞語幹（集まる、開く、待つ等）なので除外
            # ただし格助詞・係助詞（はがのをにでへとも）が続く場合は 1 文字名詞として残す
            if (
                m.end() < len(rem)
                and "\u3041" <= rem[m.end()] <= "\u3096"
                and rem[m.end()] not in "はがのをにでへとも"
            ):
                continue
        if krun.startswith("何") and len(krun) <= 3:
            continue
        _add(krun)

    if drop_meta_if_other and len(units) > 1:
        non_meta = [u for u in units if u not in _JA_META_NOUNS]
        if non_meta:
            units = non_meta
    return units


def _extract_hard_identifiers(query: str) -> list[str]:
    """質問中に明示された固有名詞・技術識別子（略語・CamelCase・引用名等）を抽出する."""
    ids: list[str] = []
    for m in _QUOTED_ENTITY_RE.finditer(query):
        val = m.group(1).strip()
        if len(val) >= 2:
            ids.append(val)

    for m in _ASCII_TOKEN_RE.finditer(query):
        tok = m.group(0)
        low = tok.lower()
        if low in _EN_FTS_STOPWORDS or low in _EN_GENERIC_QUERY_WORDS:
            continue
        # 3文字以上の大文字略語（DSN, SSH, VPN, API 等。2文字の一般カテゴリ OS/UI/DB 等は具体値で言い換えられるため除外）
        is_acronym = len(tok) >= 3 and tok.isupper()
        is_mixed_or_digit = (
            any(c.isdigit() for c in tok)
            or any(c in tok for c in "._")
            or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok))
        )
        # 文頭以外の先頭大文字固有名詞（例: Sentry, Kafka, Helm, Swift, Kotlin, Android, Redis）
        is_mid_proper = m.start() > 0 and tok[0].isupper() and len(tok) >= 3
        if is_acronym or is_mixed_or_digit or is_mid_proper:
            ids.append(tok)
    return ids


_JA_REL_MODIFIER_RE = re.compile(r"(?:に関連する|に関する|についての|における|に対する|に伴う|向けの)")
_UNDECIDED_STATEMENT_RE = re.compile(
    r"(?:まだ決まっていません|決まっていません|決まっていない|未定(?:です)?|未確定(?:です)?|不明(?:です)?|"
    r"未設定(?:です)?|設定されていません|\b(?:not\s+yet\s+decided|undecided|tbd|unknown)\b)",
    re.IGNORECASE,
)
_CURRENT_VALUE_QUERY_RE = re.compile(
    r"(?:現在の|最新の|今の|現行の|\b(?:current|currently|latest)\b)",
    re.IGNORECASE,
)
_HISTORY_QUERY_RE = re.compile(
    r"(?:以前|過去|旧|昔|変更前|履歴|経緯|\b(?:previous|previously|former|history|past|old)\b)",
    re.IGNORECASE,
)
_FACT_STMT_KEY_RE = re.compile(r"^(.{2,80}?)は([^は。！？\n]{1,80}?)(?:です|だ)?[。！!]?$")


def _strip_undecided_sentences(text: str) -> str:
    """未定・未確定を述べるだけの文を根拠テキストから除外する."""
    if not text or not _UNDECIDED_STATEMENT_RE.search(text):
        return text
    parts = re.split(r"(?<=[。！？.!?\n])", text)
    kept = [s for s in parts if s.strip() and not _UNDECIDED_STATEMENT_RE.search(s)]
    return "".join(kept).strip()


def _is_current_value_query(q_text: str) -> bool:
    return bool(_CURRENT_VALUE_QUERY_RE.search(q_text or "")) and not bool(_HISTORY_QUERY_RE.search(q_text or ""))


def _is_history_query(q_text: str) -> bool:
    return bool(_HISTORY_QUERY_RE.search(q_text or ""))


def _extract_fact_stmt_key(content: str) -> str | None:
    """短文の事実陳述（『XのYはZです。』）から正規化した『対象＋属性』キーを抽出する."""
    body = fts_index_text(str(content or "")).strip()
    if not body or "\n" in body or len(body) > 120:
        return None
    m = _FACT_STMT_KEY_RE.match(body)
    if not m:
        return None
    key = re.sub(r"\s+", "", m.group(1)).strip()
    return key if len(key) >= 3 else None


def _annotate_superseded_versions(strong: list[dict[str, Any]], q_text: str) -> list[dict[str, Any]]:
    """同一（対象＋属性）の複数版がある場合に新旧順を整え、現在値質問では旧値に過去フラグを付与する."""
    if len(strong) < 2 or _is_history_query(q_text):
        return strong
    is_current_q = _is_current_value_query(q_text)

    groups: dict[str, list[int]] = {}
    for idx, r in enumerate(strong):
        key = _extract_fact_stmt_key(str(r.get("content", "")))
        if key:
            groups.setdefault(key, []).append(idx)

    out = list(strong)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        # タイムスタンプ昇順／降順を逆順投入に依存せず timestamp 降順で整列
        saved_slots = [(out[i]["score"], out[i]["filter_score"]) for i in idxs]
        rows_sorted = sorted(
            (out[i] for i in idxs),
            key=lambda r: (str(r.get("timestamp", "")), str(r.get("id", ""))),
            reverse=True,
        )
        newest_ts = str(rows_sorted[0].get("timestamp", ""))
        for pos, row, (sc, fsc) in zip(idxs, rows_sorted, saved_slots):
            row["score"] = sc
            row["filter_score"] = fsc
            if is_current_q and str(row.get("timestamp", "")) < newest_ts:
                row["superseded"] = True
            out[pos] = row
    return out


def _fts_only_passes_coverage(
    content: str,
    q_text: str,
    q_all_terms: set[str],
    q_units: list[str],
    actual_cos: float,
) -> bool:
    """ベクトル下限未満（FTS のみヒット）の候補が十分なクエリ内容語カバレッジを持つか判定する."""
    idx_txt = fts_index_text(content)
    txt_low = idx_txt.lower()
    ascii_set = {m.group(0).lower() for m in _ASCII_TOKEN_RE.finditer(idx_txt)}

    # 内容ユニット（カタカナ語全体・漢字名詞・英単語）がある場合はそれでカバレッジ判定
    if q_units:
        unit_hits = sum(1 for u in q_units if _unit_matches_text(u, txt_low, ascii_set))
        if len(q_units) == 1:
            return unit_hits >= 1
        # 多言語埋め込み類似度が一定以上（>=0.76）かつ実内容語（全語一致）が 1 語以上一致する場合は
        # 言い換え・日英横断候補として後段の否定根拠ゲート（手順 3b）へ通す
        if unit_hits >= 1 and actual_cos >= 0.76:
            return True
        if len(q_units) == 2:
            return unit_hits >= 2
        return unit_hits >= 2 and (unit_hits / float(len(q_units))) >= 0.50

    if not q_all_terms:
        return True
    low_clean = strip_fts_punctuation(idx_txt).lower()
    bi_toks = set(bigram_text(idx_txt).lower().split())
    matched = sum(1 for t in q_all_terms if t in bi_toks or (len(t) >= 3 and t in low_clean))
    n_terms = len(q_all_terms)
    if n_terms == 1:
        return matched >= 1
    return matched >= 2 and (matched / float(n_terms)) >= 0.45


def _candidate_has_fact_evidence(
    q_text: str,
    assertive_text: str,
    full_turn_text: str,
    actual_cos: float,
) -> bool:
    """事実質問に対し、『答えられない』明確な否定根拠がある候補だけを降格する."""
    effective_assert = _strip_undecided_sentences(assertive_text)
    if not effective_assert.strip():
        return False

    assert_low = effective_assert.lower()
    full_low = full_turn_text.lower()
    assert_ascii = {m.group(0).lower() for m in _ASCII_TOKEN_RE.finditer(effective_assert)}
    full_ascii = {m.group(0).lower() for m in _ASCII_TOKEN_RE.finditer(full_turn_text)}

    q_has_cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", q_text))
    c_has_cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", full_turn_text))

    # 1. 環境・プラットフォームの排他スコープ矛盾
    for q_pat, req_pat, contrast_pat in _EXCLUSIVE_SCOPES:
        if q_pat.search(q_text):
            if contrast_pat is None:
                if not req_pat.search(effective_assert):
                    return False
            else:
                if contrast_pat.search(effective_assert) and not req_pat.search(effective_assert):
                    return False

    # 2. 引用固有名は常に必須。ASCII 識別子は同一スクリプト間（言語横断を除く）でのみ必須とする
    for m_q in _QUOTED_ENTITY_RE.finditer(q_text):
        q_ent = m_q.group(1).strip()
        if len(q_ent) >= 2 and not _unit_matches_text(q_ent, full_low, full_ascii):
            return False

    # 英語クエリ→日本語記録のときだけカタカナ転写され得るため ASCII 識別子必須を外し、それ以外は必須とする
    if q_has_cjk or not c_has_cjk:
        for ident in _extract_hard_identifiers(q_text):
            if not _unit_matches_text(ident, full_low, full_ascii):
                return False

    # 3. 要求される回答値の型（金額・時刻・連絡先・特定役職名）の明確な不一致
    for q_type_re, ans_evidence_re in _TYPED_FACT_RULES:
        m_role = q_type_re.search(q_text)
        if m_role:
            if m_role.lastindex and m_role.group(1):
                if m_role.group(1) not in effective_assert:
                    return False
            elif not ans_evidence_re.search(effective_assert):
                return False

    # 4. 英語＋日本語固有名の混在質問（例: "Which typeface was chosen for 浅葱?"）
    if q_has_cjk and _ASCII_TOKEN_RE.search(q_text) and _FACT_QUERY_EN_RE.search(q_text):
        all_mixed_units = _extract_content_units(q_text, drop_meta_if_other=True)
        cjk_units = [u for u in all_mixed_units if not u.isascii()]
        if cjk_units and not any(_unit_matches_text(u, full_low, full_ascii) for u in cjk_units):
            return False
        return True

    # 5. 日本語どうしの事実質問（言語横断 ja-en は表層語不一致で落とさない）
    if q_has_cjk and c_has_cjk:
        cleaned_q = _JA_TRAILING_BOILERPLATE_RE.sub("", q_text.strip())

        # 5a. 背景修飾句（「〜に関連する」「〜に関する」等）がある場合、後ろの要求属性ヘッドが不在なら明確に未登録
        rel_parts = _JA_REL_MODIFIER_RE.split(cleaned_q)
        if len(rel_parts) >= 2:
            head_attr_units = _extract_content_units(rel_parts[-1], drop_meta_if_other=True)
            bg_first = rel_parts[0].split("の")[0].strip() if "の" in rel_parts[0] else rel_parts[0].strip()
            subj_units = _extract_content_units(bg_first, drop_meta_if_other=True)
            if subj_units and actual_cos < 0.91:
                if not any(_unit_matches_text(u, full_low, full_ascii) for u in subj_units):
                    return False
            if head_attr_units:
                if not any(_unit_matches_text(u, assert_low, assert_ascii) for u in head_attr_units):
                    return False
            return True

        # 5b. 「主題 の 属性」構造（指示詞・疑問詞の「どの/どこの/この/その/あの/くらいの」等は分割しない）
        _genitive_parts = [
            p.strip()
            for p in re.split(r"(?<![こそあど])(?<!どこ)(?<!どれ)(?<!くらい)(?<!ほど)(?<!ため)(?<!もの)の", cleaned_q)
            if p.strip()
        ]
        if len(_genitive_parts) >= 2 and not re.search(r"[はがをにでへ]", _genitive_parts[0]):
            no_parts = _genitive_parts
            subj_units = _extract_content_units(no_parts[0], drop_meta_if_other=True)
            last_units = _extract_content_units(no_parts[-1], drop_meta_if_other=False)
            if len(no_parts) >= 3 and (not last_units or all(u in _JA_META_NOUNS for u in last_units)):
                attr_units = _extract_content_units(" ".join(no_parts[1:]), drop_meta_if_other=True)
            else:
                attr_units = _extract_content_units(no_parts[-1], drop_meta_if_other=True)

            # 主題が候補ターンにまったく含まれない場合は別対象（超高類似度 >=0.91 のみ許容）
            if subj_units and actual_cos < 0.91:
                if not any(_unit_matches_text(u, full_low, full_ascii) for u in subj_units):
                    return False

            # 単一事実文で別属性を述べている場合、またはベクトル下限未満（<0.85）で属性語が一切出現しない
            # 主題のみ一致候補は未登録属性として降格する
            if attr_units and (_extract_fact_stmt_key(effective_assert) is not None or actual_cos < 0.85):
                if not any(_unit_matches_text(u, assert_low, assert_ascii) for u in attr_units):
                    return False
            return True

        return True

    # 6. 英語どうしの事実質問（言い換えを落とさないよう、全語不一致かつ中類似度以下のみ降格）
    if not q_has_cjk and not c_has_cjk:
        en_units = _extract_content_units(q_text, drop_meta_if_other=True)
        if en_units and actual_cos < 0.88:
            if not any(_unit_matches_text(u, full_low, full_ascii) for u in en_units):
                return False

    return True


def _filter_unsupported_fact_hits(
    conn: Any,
    strong: list[dict[str, Any]],
    weak_pool: dict[str, dict[str, Any]],
    meta_by_id: dict[str, dict[str, Any]],
    raw_cos_by_id: dict[str, float],
    kw_by_id: dict[str, float],
    make_row_fn: Any,
    q_text: str,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """事実質問で裏づけを欠く候補を強い一致から外し weak_pool へ降格する."""
    if not strong or not _is_fact_query(q_text):
        return strong

    turn_cache: dict[str, tuple[str, str]] = {}

    def _get_turn_texts(row: dict[str, Any]) -> tuple[str, str]:
        tid = row.get("turn_id")
        if tid:
            if tid not in turn_cache:
                siblings = get_memories_by_turn_id(conn, str(tid), since=since, until=until)
                if not siblings:
                    siblings = [row]
                assertive_parts = [
                    fts_index_text(str(s.get("content", "")))
                    for s in siblings
                    if not _is_interrogative_user_chunk(str(s.get("content", "")))
                ]
                full_parts = [fts_index_text(str(s.get("content", ""))) for s in siblings]
                turn_cache[tid] = ("\n".join(assertive_parts), "\n".join(full_parts))
            return turn_cache[tid]

        raw_c = str(row.get("content", ""))
        cleaned_c = fts_index_text(raw_c)
        assert_c = "" if _is_interrogative_user_chunk(raw_c) else cleaned_c
        return assert_c, cleaned_c

    # 同一（対象＋属性）キーを持つ新旧候補は組で判定する（片方だけ通れば全件を通し、全件不通過なら全件を下げる）
    row_keys: list[str | None] = [_extract_fact_stmt_key(str(r.get("content", ""))) for r in strong]
    raw_pass: list[bool] = []
    passed_keys: set[str] = set()
    for r, key in zip(strong, row_keys):
        rid = str(r["id"])
        actual_cos = raw_cos_by_id.get(rid, float(r.get("cos_sim", 0.0)))
        assert_txt, full_txt = _get_turn_texts(r)
        ok = _candidate_has_fact_evidence(q_text, assert_txt, full_txt, actual_cos)
        raw_pass.append(ok)
        if ok and key:
            passed_keys.add(key)

    kept: list[dict[str, Any]] = []
    kept_ids: set[str] = set()
    for r, key, ok in zip(strong, row_keys, raw_pass):
        rid = str(r["id"])
        if ok or (key is not None and key in passed_keys):
            kept.append(r)
            kept_ids.add(rid)
        else:
            base = meta_by_id.get(rid, r)
            weak_pool[rid] = make_row_fn(base, raw_cos_by_id.get(rid, 0.0), kw_by_id.get(rid, 0.0))

    # 通過した（対象＋属性）組について、cos しきい値割れで weak_pool に落ちていた同組の別版（新版等）も救済する
    if passed_keys:
        for wid in list(weak_pool.keys()):
            if wid in kept_ids:
                continue
            wrow = weak_pool[wid]
            wkey = _extract_fact_stmt_key(str(wrow.get("content", "")))
            if wkey and wkey in passed_keys:
                kept.append(wrow)
                kept_ids.add(wid)
                del weak_pool[wid]

    return kept


def hybrid_search(
    conn: Any,
    query: str,
    cfg: dict[str, Any],
    session_id: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """ベクトル＋FTS5（trigram + bigram）のハイブリッド検索と §5 整形を実行する."""
    q_max = int(cfg.get("search_query_max_chars", 2000))
    q_text = (query or "").strip()[:q_max]
    if not q_text:
        return {"results": [], "pairs": {}, "pairs_omitted": {}}

    limit = int(cfg.get("search_result_limit", 20))
    k_fetch = max(1, min(3 * limit, 4096))
    half_life = float(cfg.get("half_life_days", 90))
    bm25_thresh = float(cfg.get("bm25_min_threshold", 0.1))
    min_score = float(cfg.get("min_score", 0.2))
    vector_min_cos = float(cfg.get("vector_min_cos", 0.85))
    rel_ratio = float(cfg.get("relative_min_score_ratio", 0.6))
    min_results = int(cfg.get("min_results", 3))
    weak_bonus_weight = float(cfg.get("weak_related_bonus", 0.025))
    pair_top_n = int(cfg.get("pair_top_n", 3))
    pair_max_chars = int(cfg.get("pair_max_chars", 3000))
    use_stopwords = bool(cfg.get("fts_stopwords", True))
    gate_enabled = bool(cfg.get("fact_evidence_gate_enabled", True))

    small_db = count_memories(conn) <= 2
    now = datetime.now(timezone.utc)

    # ベクトル検索
    query_vec: list[float] | None = None
    vec_rows: list[dict[str, Any]] = []
    try:
        query_vec = embed_query(q_text)
        vec_rows = search_vector(conn, query_vec, limit=k_fetch, since=since, until=until)
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: vector search degraded (embed_query failed: {exc})", file=sys.stderr)
        query_vec = None
        vec_rows = []

    # FTS 検索（trigram + bigram）
    fts_rows: list[dict[str, Any]] = []
    try:
        try:
            fts_rows = search_fts(conn, q_text, limit=k_fetch, since=since, until=until, stopwords=use_stopwords)
        except TypeError:
            fts_rows = search_fts(conn, q_text, limit=k_fetch, since=since, until=until)
    except Exception:  # noqa: BLE001
        fts_rows = []

    bi_rows: list[dict[str, Any]] = []
    try:
        try:
            bi_rows = search_fts_bigram(conn, q_text, limit=k_fetch, since=since, until=until, stopwords=use_stopwords)
        except TypeError:
            bi_rows = search_fts_bigram(conn, q_text, limit=k_fetch, since=since, until=until)
    except Exception:  # noqa: BLE001
        bi_rows = []

    # BM25 正規化（テーブルごとに最大値で正規化し、両方ヒット時は高い方を採用）
    kw_by_id: dict[str, float] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}

    for table_rows in (fts_rows, bi_rows):
        if not table_rows:
            continue
        max_abs = max((-float(r["bm25"]) for r in table_rows), default=0.0)
        for r in table_rows:
            rid = str(r["id"])
            meta_by_id.setdefault(rid, r)
            rel = keyword_relevance(float(r["bm25"]), max_abs, bm25_thresh, small_db=small_db)
            if rel > kw_by_id.get(rid, 0.0):
                kw_by_id[rid] = rel

    raw_cos_by_id: dict[str, float] = {}
    for r in vec_rows:
        rid = str(r["id"])
        meta_by_id.setdefault(rid, r)
        raw_cos_by_id[rid] = cosine_sim_from_l2(float(r["distance"]))

    # 手順 1 & 2: ベクトル候補下限、スコア計算、min_score フィルタ
    strong: list[dict[str, Any]] = []
    weak_pool: dict[str, dict[str, Any]] = {}

    def _make_row(base: dict[str, Any], cos_val: float, kw_val: float) -> dict[str, Any]:
        td = compute_time_decay(str(base.get("timestamp", "")), half_life, now=now)
        bs = b_session(base.get("session_id"), session_id)
        sc, fsc = combined_score(cos_val, kw_val, td, bs)
        return {
            "rowid": base.get("rowid"),
            "id": base["id"],
            "content": base["content"],
            "timestamp": base["timestamp"],
            "agent_name": base.get("agent_name"),
            "session_id": base.get("session_id"),
            "turn_id": base.get("turn_id"),
            "score": sc,
            "filter_score": fsc,
            "cos_sim": cos_val,
            "keyword_relevance": kw_val,
            "weak": False,
        }

    q_cov_terms: set[str] = set()
    q_cov_units: list[str] = []
    if gate_enabled:
        q_cov_terms = {t.lower() for t in fts_query_terms(q_text, stopwords=True)} | {
            t.lower() for t in bigram_query_terms(q_text, stopwords=True)
        }
        q_cov_units = _extract_content_units(q_text, drop_meta_if_other=True)

    for rid, base in meta_by_id.items():
        actual_cos = raw_cos_by_id.get(rid, 0.0)
        kw_val = kw_by_id.get(rid, 0.0)
        in_vec = rid in raw_cos_by_id
        in_fts = rid in kw_by_id

        # 手順 1: vector_min_cos 未満のベクトル候補は捨てる（FTS ヒット時は cos=0.0 で残る）
        if in_vec and actual_cos < vector_min_cos:
            weak_pool[rid] = _make_row(base, actual_cos, kw_val)
            if not in_fts:
                continue
            eff_cos = 0.0
        else:
            eff_cos = actual_cos

        # FTS のみヒット（eff_cos == 0.0）の場合、部分 N-gram や機能語 1 語の一致による昇格を抑制
        if gate_enabled and eff_cos == 0.0 and in_fts:
            cov_cos = actual_cos
            if not in_vec and query_vec is not None and base.get("rowid") is not None:
                try:
                    cand_vec = get_vector(conn, int(base["rowid"]))
                    if cand_vec is not None:
                        cov_cos = _vec_cosine(query_vec, cand_vec)
                        raw_cos_by_id[rid] = cov_cos
                except Exception:  # noqa: BLE001
                    pass
            if not _fts_only_passes_coverage(
                str(base.get("content", "")), q_text, q_cov_terms, q_cov_units, cov_cos
            ):
                weak_pool[rid] = _make_row(base, cov_cos, kw_val)
                continue

        row = _make_row(base, eff_cos, kw_val)
        if row["filter_score"] < min_score:
            weak_pool[rid] = _make_row(base, actual_cos, kw_val)
            continue
        strong.append(row)

    strong.sort(key=lambda r: (r["score"], r.get("timestamp", ""), r.get("id", "")), reverse=True)

    # 手順 2b: 返答類似度リランク（既定 off）
    strong = _rerank_by_reply_similarity(conn, strong, query_vec, cfg, since=since, until=until)

    # 手順 3: 同じ内容の版の並べ替え
    strong = _order_versions_newest_first(conn, strong, cfg, since=since, until=until)

    # 手順 3b: 未登録事実に対する CPU 根拠検証ゲート（裏づけを欠く候補は相対足切り前に weak_pool へ降格）
    if gate_enabled:
        strong = _filter_unsupported_fact_hits(
            conn,
            strong,
            weak_pool,
            meta_by_id,
            raw_cos_by_id,
            kw_by_id,
            _make_row,
            q_text,
            since=since,
            until=until,
        )
        strong = _annotate_superseded_versions(strong, q_text)

    # 手順 4: 相対の足切り
    if strong and rel_ratio > 0.0:
        top_filter = max(float(r["filter_score"]) for r in strong)
        cutoff = rel_ratio * top_filter
        kept: list[dict[str, Any]] = []
        for r in strong:
            if r.get("_version_group") or float(r["filter_score"]) >= cutoff:
                kept.append(r)
            else:
                rid = str(r["id"])
                weak_pool[rid] = _make_row(
                    meta_by_id[rid], raw_cos_by_id.get(rid, 0.0), kw_by_id.get(rid, 0.0)
                )
        strong = kept

    # 手順 4b: 同じ文の質問の、答えのある往復(返答は検索と同じ期間で読む)
    rep_rows: dict[str, str] = {}
    if strong:
        rep_rows, strong, moved = _answered_choice(conn, strong, q_text, since, until)
        for r in moved:
            rid = str(r["id"])
            weak_pool[rid] = _make_row(meta_by_id[rid], raw_cos_by_id.get(rid, 0.0), kw_by_id.get(rid, 0.0))

    # 手順 5: 完全に同じ content の集約
    strong = _collapse_identical_content(strong, rep_rows)

    # 手順 6: turn_id ごとの 2 件上限と search_result_limit
    final_results: list[dict[str, Any]] = []
    turn_counts: dict[str, int] = {}
    for r in strong:
        tid = r.get("turn_id")
        if tid is not None:
            if turn_counts.get(tid, 0) >= 2:
                continue
            turn_counts[tid] = turn_counts.get(tid, 0) + 1
        final_results.append(r)
        if len(final_results) >= limit:
            break

    # 手順 7: 弱い候補による最低件数の補充
    target_min = min(min_results, limit)
    if min_results > 0 and len(final_results) < target_min:
        existing_ids = {str(r["id"]) for r in final_results}
        existing_contents = {str(r["content"]) for r in final_results}
        eligible_weak = [
            c
            for rid, c in weak_pool.items()
            if rid not in existing_ids and float(c["filter_score"]) >= 1e-6
        ]
        bonuses = _compute_weak_related_bonuses(final_results, eligible_weak, q_text, weak_bonus_weight)
        eligible_weak.sort(
            key=lambda c: (
                float(c["filter_score"]) + bonuses.get(str(c["id"]), 0.0),
                str(c.get("timestamp", "")),
                str(c.get("id", "")),
            ),
            reverse=True,
        )
        for cand in eligible_weak:
            if len(final_results) >= target_min:
                break
            content = str(cand["content"])
            if content in existing_contents:
                continue
            tid = cand.get("turn_id")
            if tid is not None and turn_counts.get(tid, 0) >= 2:
                continue
            cand["weak"] = True
            cand["_weak"] = True
            final_results.append(cand)
            existing_contents.add(content)
            if tid is not None:
                turn_counts[tid] = turn_counts.get(tid, 0) + 1

    # 手順 8: Q-A 往復の選択（weak は除外）
    pairs: dict[str, list[dict[str, Any]]] = {}
    pairs_omitted: dict[str, int] = {}
    selected_tids: list[str] = []
    seen_pair_tids: set[str] = set()
    for r in final_results:
        if r.get("weak"):
            continue
        tid = r.get("turn_id")
        if tid and tid not in seen_pair_tids:
            seen_pair_tids.add(tid)
            selected_tids.append(tid)
            if len(selected_tids) >= pair_top_n:
                break

    total_chars = 0
    stop_pairs = False
    for tid in selected_tids:
        if stop_pairs:
            break
        siblings = get_memories_by_turn_id(conn, tid, since=since, until=until)
        added: list[dict[str, Any]] = []
        omitted = 0
        for idx, s in enumerate(siblings):
            clen = len(str(s.get("content", "")))
            if total_chars + clen > pair_max_chars:
                omitted = len(siblings) - idx
                stop_pairs = True
                break
            added.append(
                {
                    "id": s["id"],
                    "content": s["content"],
                    "timestamp": s["timestamp"],
                }
            )
            total_chars += clen
        if added:
            pairs[tid] = added
        if omitted > 0:
            pairs_omitted[tid] = omitted

    # 内部キーを整理
    clean_results: list[dict[str, Any]] = []
    for r in final_results:
        item: dict[str, Any] = {
            "id": r["id"],
            "content": r["content"],
            "score": float(r["score"]),
            "timestamp": r["timestamp"],
            "turn_id": r.get("turn_id"),
            "weak": bool(r.get("weak", False)),
            "agent_name": r.get("agent_name"),
            "session_id": r.get("session_id"),
            "filter_score": float(r["filter_score"]),
            "cos_sim": float(r["cos_sim"]),
            "keyword_relevance": float(r["keyword_relevance"]),
        }
        if r.get("superseded"):
            item["superseded"] = True
        clean_results.append(item)

    return {"results": clean_results, "pairs": pairs, "pairs_omitted": pairs_omitted}


def render_placeholder(text: str, notices: list[str] | None = None) -> str:
    """検索結果なしのプレースホルダー（および通知）を描画する."""
    lines = ["# Recalled Memory Context", ""]
    if notices:
        for msg in notices:
            lines.append(f"> ⚠️ N3MC notice: {msg}")
        lines.append("")
    lines.append(text)
    return "\n".join(lines) + "\n"


def render_memory_context(
    query: str,
    data: dict[str, Any],
    notices: list[str] | None = None,
    dedupe_pairs: bool = False,
) -> str:
    """ハイブリッド検索結果を # Recalled Memory Context Markdown へ整形する."""
    results: list[dict[str, Any]] = list(data.get("results") or [])
    pairs: dict[str, list[dict[str, Any]]] = dict(data.get("pairs") or {})
    pairs_omitted: dict[str, int] = dict(data.get("pairs_omitted") or {})

    strong = [r for r in results if not r.get("weak")]
    weak = [r for r in results if r.get("weak")]

    lines = ["# Recalled Memory Context", f"Search query: {query}", ""]
    if notices:
        for msg in notices:
            lines.append(f"> ⚠️ N3MC notice: {msg}")
        lines.append("")

    shown_num_by_id: dict[str, int] = {}
    counter = 0

    if strong:
        lines.append("## Top matches (use these to answer the question)")
        lines.append("")
        lines.append(
            "_If several versions of the same content appear, the one with the newest `saved` time is the current one._"
        )
        lines.append("")
        for r in strong:
            counter += 1
            shown_num_by_id[str(r["id"])] = counter
            agent = r.get("agent_name") or "-"
            tid_part = f" turn={r['turn_id']}" if r.get("turn_id") else ""
            past_part = " [past]" if r.get("superseded") else ""
            lines.append(
                f"## [{counter}] score={float(r['score']):.4f} saved={_fmt_saved(str(r.get('timestamp', '')))} {agent}{tid_part}{past_part}"
            )
            lines.append(str(r.get("content", "")))
            lines.append("")
    else:
        lines.append(NO_RESULTS)
        lines.append("")

    if weak:
        lines.append("## Possibly related (weak matches — may be unrelated)")
        lines.append("")
        for r in weak:
            counter += 1
            agent = r.get("agent_name") or "-"
            tid_part = f" turn={r['turn_id']}" if r.get("turn_id") else ""
            lines.append(
                f"## [{counter}] score={float(r['score']):.4f} saved={_fmt_saved(str(r.get('timestamp', '')))} {agent}{tid_part}"
            )
            lines.append(str(r.get("content", "")))
            lines.append("")

    all_pair_tids = list(pairs.keys())
    for tid in pairs_omitted:
        if tid not in pairs:
            all_pair_tids.append(tid)

    if all_pair_tids:
        lines.append("## Previous matching Q-A exchanges (supplementary context)")
        lines.append("")
        for tid in all_pair_tids:
            rows = pairs.get(tid, [])
            saved_part = (
                f" saved={_fmt_saved(str(rows[0].get('timestamp', '')))}"
                if rows
                else ""
            )
            lines.append(f"### turn_id: {tid}{saved_part}")
            for row in rows:
                rid = str(row.get("id", ""))
                if dedupe_pairs and rid in shown_num_by_id:
                    lines.append(f"_(shown above as [{shown_num_by_id[rid]}])_")
                else:
                    lines.append(str(row.get("content", "")))
            if tid in pairs_omitted and pairs_omitted[tid] > 0:
                lines.append(
                    f"_({pairs_omitted[tid]} more chunk(s) of this exchange omitted. "
                    f"Full text: `python -m n3memorycore_free_antigravity.n3memory --show-turn {tid}`)_"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
