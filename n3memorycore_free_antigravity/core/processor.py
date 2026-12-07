"""埋め込み生成・ランキング計算・テキスト浄化・チャンク分割・描画。"""

from __future__ import annotations

import datetime
import math
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .database import (
    _EN_STOPWORDS,
    check_exact_duplicate,
    count_memories,
    delete_memory,
    deserialize_vector,
    extract_bigram_tokens,
    find_unindexed_memories,
    fts_index_text,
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
MODEL_RETRY_SECONDS = 60.0
NO_RESULTS = "_No relevant memories found._"

_model_lock = threading.Lock()
_configured_model_name: str = DEFAULT_EMBED_MODEL
_loaded_model: Any = None
_loaded_model_name: Optional[str] = None
_last_load_failure_ts: Optional[float] = None
_last_load_error: Optional[Exception] = None

# サロゲート処理用
_SURROGATE_PAIR_RE = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

# フェンス検出用（§5.4）
_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,})[^`]*$")
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*(`{3,})[ \t]*$")

# 文分割（§5.1）
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])|(?<=[.!?])\s+")


def set_embed_model(name: str) -> None:
    """config.json の embed_model を設定する。"""
    global _configured_model_name, _loaded_model, _loaded_model_name, _last_load_failure_ts, _last_load_error
    with _model_lock:
        if name and name != _configured_model_name:
            _configured_model_name = name
            if _loaded_model_name != name:
                _loaded_model = None
                _loaded_model_name = None
            _last_load_failure_ts = None
            _last_load_error = None


def _load_model(name: str) -> Any:
    """SentenceTransformer をロードする。失敗時はオフラインのローカルスナップショットを試す。"""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(name)
    except Exception as orig_exc:
        try:
            from huggingface_hub import snapshot_download

            snap_path = snapshot_download(name, local_files_only=True)
            if snap_path:
                return SentenceTransformer(snap_path)
        except Exception:
            pass
        raise orig_exc


def get_model(name: Optional[str] = None) -> Any:
    """埋め込みモデルを取得する。失敗後は MODEL_RETRY_SECONDS 秒間再試行しない。"""
    global _loaded_model, _loaded_model_name, _last_load_failure_ts, _last_load_error
    target = name or _configured_model_name
    with _model_lock:
        if _loaded_model is not None and _loaded_model_name == target:
            return _loaded_model
        now = time.monotonic()
        if (
            _last_load_failure_ts is not None
            and _last_load_error is not None
            and (now - _last_load_failure_ts) < MODEL_RETRY_SECONDS
        ):
            raise _last_load_error
        try:
            model = _load_model(target)
        except Exception as exc:
            _last_load_failure_ts = time.monotonic()
            _last_load_error = exc
            print(f"N3MC: failed to load embedding model '{target}': {exc}", file=sys.stderr)
            raise
        _loaded_model = model
        _loaded_model_name = target
        _last_load_failure_ts = None
        _last_load_error = None
        return model


def embed_passage(text: str, model_name: Optional[str] = None) -> List[float]:
    """保存用テキストに 'passage: ' を付けて L2 正規化済みベクトルを生成する。"""
    model = get_model(model_name)
    vec = model.encode("passage: " + (text or ""), normalize_embeddings=True)
    return [float(x) for x in vec]


def embed_query(text: str, model_name: Optional[str] = None) -> List[float]:
    """検索クエリに 'query: ' を付けて L2 正規化済みベクトルを生成する。"""
    model = get_model(model_name)
    vec = model.encode("query: " + (text or ""), normalize_embeddings=True)
    return [float(x) for x in vec]


# --- サロゲート除去・テキスト浄化・チャンク分割 ---


def _sanitize_str(s: str) -> str:
    if not s or not _LONE_SURROGATE_RE.search(s):
        return s

    # そろったサロゲート対を通常の Unicode 文字に復元してから孤立サロゲートを除く
    def _combine(m: re.Match[str]) -> str:
        hi = ord(m.group(0)[0])
        lo = ord(m.group(0)[1])
        cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
        return chr(cp)

    combined = _SURROGATE_PAIR_RE.sub(_combine, s)
    return _LONE_SURROGATE_RE.sub("", combined)


def sanitize_surrogates(obj: Any) -> Any:
    """文字列・dict・list から再帰的に孤立サロゲートを取り除く。"""
    if obj is None:
        return None
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, list):
        return [sanitize_surrogates(item) for item in obj]
    if isinstance(obj, dict):
        return {
            (sanitize_surrogates(k) if isinstance(k, str) else k): sanitize_surrogates(v)
            for k, v in obj.items()
        }
    return obj


def _split_crlf_lines_keepends(s: str) -> List[str]:
    """CRLF / LF / CR のみで行分割し（U+2028 等の Unicode 改行は分割しない）、行末文字を保持する。"""
    if not s:
        return []
    parts = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)", s)
    consumed = sum(len(p) for p in parts)
    if consumed < len(s):
        parts.append(s[consumed:])
    return parts


def purify_text(text: str) -> str:
    """孤立サロゲートを除き、閉じた複数行バッククォートコードブロックを [code omitted] に置換する。"""
    if not text:
        return ""
    clean = _sanitize_str(text)
    lines = _split_crlf_lines_keepends(clean)
    out: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        line_no_eol = line.rstrip("\r\n")
        m_open = _OPEN_FENCE_RE.match(line_no_eol)
        if m_open:
            fence_len = len(m_open.group(1))
            # 閉じフェンスを探す
            close_idx = -1
            for j in range(i + 1, n):
                cand = lines[j].rstrip("\r\n")
                m_close = _CLOSE_FENCE_RE.match(cand)
                if m_close and len(m_close.group(1)) >= fence_len:
                    close_idx = j
                    break
            if close_idx != -1:
                # 閉じ行の末尾の改行を残す
                close_line = lines[close_idx]
                eol = close_line[len(close_line.rstrip("\r\n")) :]
                out.append("[code omitted]" + eol)
                i = close_idx + 1
                continue
        out.append(line)
        i += 1
    return "".join(out)


def _hard_window(text: str, max_chars: int, overlap: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    step = max(1, max_chars - max(0, min(overlap, max_chars - 1)))
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunks.append(text[start:end])
        if end >= n:
            break
        start += step
    return chunks


def _pack_units(units: List[str], sep: str, max_chars: int, overlap: int) -> List[str]:
    """単位リストを max_chars 以下に収まるようパックし、チャンク境界に overlap を付ける。"""
    chunks: List[str] = []
    current = ""
    for unit in units:
        if not unit:
            continue
        if len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # 長すぎる単位はハード窓へ
            sub_chunks = _hard_window(unit, max_chars, overlap)
            chunks.extend(sub_chunks)
            continue
        if not current:
            current = unit
            continue
        candidate = current + sep + unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            # 前のチャンクの末尾から overlap を取るが、max_chars を超えないように縮める
            if overlap > 0 and len(unit) < max_chars:
                avail = max_chars - len(unit) - len(sep)
                if avail > 0:
                    tail = current[-min(overlap, avail) :]
                    current = tail + sep + unit
                else:
                    current = unit
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 400, overlap: int = 40) -> List[str]:
    """長文を段落 → 文 → ハード窓の優先順位で max_chars 以下のチャンクに分割する。"""
    if not text or not text.strip():
        return []
    if max_chars <= 0:
        return [text]
    if len(text) <= max_chars:
        return [text]

    # 段落に分割（空行）
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text) if p.strip()]
    if len(paragraphs) > 1:
        # 長い段落は文分割してから扱う
        expanded: List[Tuple[str, str]] = []  # (text, sep_to_next)
        # まず段落単位で収まるものはそのまま、超える段落は文で分割
        all_chunks: List[str] = []
        pending_paras: List[str] = []
        for p in paragraphs:
            if len(p) <= max_chars:
                pending_paras.append(p)
            else:
                if pending_paras:
                    all_chunks.extend(_pack_units(pending_paras, "\n\n", max_chars, overlap))
                    pending_paras = []
                # 段落内を文分割
                sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip()]
                if len(sents) > 1:
                    all_chunks.extend(_pack_units(sents, " ", max_chars, overlap))
                else:
                    all_chunks.extend(_hard_window(p, max_chars, overlap))
        if pending_paras:
            all_chunks.extend(_pack_units(pending_paras, "\n\n", max_chars, overlap))
        # 最終安全チェック: どのチャンクも max_chars 以下
        final_chunks: List[str] = []
        for c in all_chunks:
            if len(c) <= max_chars:
                final_chunks.append(c)
            else:
                final_chunks.extend(_hard_window(c, max_chars, overlap))
        return final_chunks

    # 単一段落: 文で分割
    single = paragraphs[0] if paragraphs else text
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(single) if s.strip()]
    if len(sents) > 1:
        return _pack_units(sents, " ", max_chars, overlap)
    return _hard_window(single, max_chars, overlap)


def add_chunk_prefixes(chunks: List[str], role: str) -> List[str]:
    """単一チャンクなら '[role] '、複数なら '[role i/N] ' を付与する。"""
    n = len(chunks)
    if n == 0:
        return []
    if n == 1:
        return [f"[{role}] {chunks[0]}"]
    return [f"[{role} {i}/{n}] {c}" for i, c in enumerate(chunks, start=1)]


# --- スコアリング数学 ---


def cosine_sim_from_l2(l2_distance: float) -> float:
    """L2 正規化済みベクトルの L2 距離からコサイン類似度を算出する。"""
    return max(0.0, 1.0 - (float(l2_distance) ** 2) / 2.0)


def compute_time_decay(
    ts: str,
    half_life_days: float,
    now: Optional[datetime.datetime] = None,
) -> float:
    """半減期 half_life_days の時間減衰係数を返す。読めない ts では 1.0。"""
    if not ts or not isinstance(ts, str):
        return 1.0
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        ref = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=datetime.timezone.utc)
        days = max(0.0, (ref - dt).total_seconds() / 86400.0)
        return float(2.0 ** (-days / float(half_life_days)))
    except Exception:
        return 1.0


def keyword_relevance(
    bm25: float,
    max_abs: float,
    threshold: float,
    small_db: bool = False,
    norm_scale: float = 1.0,
) -> float:
    """FTS5 BM25 スコアを [0.0, 1.0] に正規化する。"""
    abs_val = -float(bm25)
    if abs_val <= 0.0:
        return 0.0
    if small_db:
        if max_abs <= 0.0:
            return 0.0
        return min(1.0, abs_val / float(max_abs))
    if abs_val < float(threshold):
        return 0.0
    denom = max(float(norm_scale), float(max_abs))
    return min(1.0, abs_val / denom)


def b_session(record_session: Optional[str], current_session: Optional[str]) -> float:
    """セッション一致なら 1.0、不一致または NULL なら 0.6。"""
    if current_session is not None and record_session == current_session:
        return 1.0
    return 0.6


def combined_score(
    cos_sim: float,
    keyword_rel: float,
    time_decay_val: float,
    b_session_val: float,
) -> Tuple[float, float]:
    """(score, filter_score) を返す。"""
    filter_score = float(cos_sim) * 0.7 + float(keyword_rel) * 0.3
    score = filter_score * float(time_decay_val) * float(b_session_val)
    return (score, filter_score)


# --- 検索結果の整形ヘルパー ---


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _cos_vecs(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, _dot(a, b) / (na * nb))


def _is_assistant_content(content: str) -> bool:
    return content.startswith("[assistant") or content.startswith("[claude")


def _reply_sim_rerank(
    conn: Any,
    items: List[Dict[str, Any]],
    query_vec: Optional[Sequence[float]],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """手順 2b: 返答との類似度でスコアを再計算して並べ直す。"""
    if not items or query_vec is None:
        return items
    turn_ids = sorted({it["turn_id"] for it in items if it.get("turn_id")})
    if not turn_ids:
        return items
    alpha = float(cfg.get("reply_sim_alpha", 0.3))
    floor = float(cfg.get("reply_sim_floor", 0.80))
    span = float(cfg.get("reply_sim_span", 0.15))
    if span <= 0.0:
        return items
    try:
        placeholders = ",".join("?" for _ in turn_ids)
        rows = conn.execute(
            f"""
            SELECT m.turn_id, m.content, mv.embedding
            FROM memories AS m
            JOIN memories_vec AS mv ON mv.rowid = m.rowid
            WHERE m.turn_id IN ({placeholders})
            """,
            turn_ids,
        ).fetchall()
    except Exception:
        return items

    vecs_by_turn: Dict[str, List[List[float]]] = {}
    for r in rows:
        if _is_assistant_content(r["content"]) and r["embedding"] is not None:
            vecs_by_turn.setdefault(r["turn_id"], []).append(deserialize_vector(r["embedding"]))

    if not vecs_by_turn:
        return items

    reply_cos_by_turn: Dict[str, float] = {}
    for tid, vecs in vecs_by_turn.items():
        dim = len(vecs[0])
        avg = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
        reply_cos_by_turn[tid] = _cos_vecs(avg, query_vec)

    top_score = max(it["score"] for it in items)
    if top_score <= 0.0:
        return items

    new_items = []
    for it in items:
        copy_it = dict(it)
        tid = copy_it.get("turn_id")
        if tid and tid in reply_cos_by_turn:
            rcos = reply_cos_by_turn[tid]
            reply_term = max(0.0, (rcos - floor) / span)
            copy_it["score"] = (1.0 - alpha) * (copy_it["score"] / top_score) + alpha * reply_term
        else:
            copy_it["score"] = (1.0 - alpha) * (copy_it["score"] / top_score)
        new_items.append(copy_it)

    new_items.sort(key=lambda x: (x["score"], x["timestamp"], x["id"]), reverse=True)
    return new_items


_CJK_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def _is_cross_script(query: str, content: str) -> bool:
    """クエリと記録本文で CJK 文字の有無が異なる（言語横断）かを判定する。"""
    return bool(_CJK_SCRIPT_RE.search(query or "")) != bool(
        _CJK_SCRIPT_RE.search(fts_index_text(content))
    )


def _order_versions_newest_first(
    conn: Any,
    items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """手順 3: 同じ内容の新しい版を上に並べる（記録は消さない）。"""
    if len(items) < 2:
        return items
    threshold = float(cfg.get("version_sim_threshold", 0.92))
    min_chars = int(cfg.get("version_min_chars", 40))

    turn_ids = sorted({it["turn_id"] for it in items if it.get("turn_id")})
    if len(turn_ids) < 2:
        return items

    rep_vec: Dict[str, List[float]] = {}
    turn_first_key: Dict[str, Tuple[str, str]] = {}

    for tid in turn_ids:
        siblings = get_memories_by_turn_id(conn, tid)
        if not siblings:
            continue
        first = siblings[0]
        turn_first_key[tid] = (first["timestamp"], first["id"])
        for sib in siblings:
            if _is_assistant_content(sib["content"]) and len(sib["content"]) >= min_chars:
                v = get_vector(conn, sib["rowid"])
                if v is not None:
                    rep_vec[tid] = v
                break

    eligible = sorted(rep_vec.keys())
    if len(eligible) < 2:
        return items

    # Union-Find で推移的にグループ化
    parent = {tid: tid for tid in eligible}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            t1, t2 = eligible[i], eligible[j]
            if _cos_vecs(rep_vec[t1], rep_vec[t2]) >= threshold:
                _union(t1, t2)

    groups: Dict[str, List[str]] = {}
    for tid in eligible:
        groups.setdefault(_find(tid), []).append(tid)

    multi_groups = [g for g in groups.values() if len(g) >= 2]
    if not multi_groups:
        return items

    result = [dict(it) for it in items]
    for grp in multi_groups:
        grp_set = set(grp)
        # このグループに属する結果の位置と行を集める
        positions = [idx for idx, it in enumerate(result) if it.get("turn_id") in grp_set]
        if len(positions) < 2:
            continue
        # 位置が持つ score / filter_score を保持
        slot_scores = [(result[p]["score"], result[p]["filter_score"]) for p in positions]
        # 往復を新しい順に並べる（同じ往復の行どうしの順は維持）
        sorted_tids = sorted(grp, key=lambda t: turn_first_key.get(t, ("", "")), reverse=True)
        reordered_rows: List[Dict[str, Any]] = []
        for tid in sorted_tids:
            for p in positions:
                if result[p].get("turn_id") == tid:
                    row_copy = dict(result[p])
                    row_copy["_version_group"] = True
                    reordered_rows.append(row_copy)
        for pos, row_obj, (sc, fsc) in zip(positions, reordered_rows, slot_scores):
            row_obj["score"] = sc
            row_obj["filter_score"] = fsc
            result[pos] = row_obj

    return result


def _collapse_identical_content(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """手順 5: content が完全に同じ結果は最初の位置に 1 件残し、メタデータは最新記録から取る。"""
    if len(items) < 2:
        return items
    rank_keys = ("score", "filter_score", "cos_sim", "keyword_relevance", "_version_group")
    seen_idx: Dict[str, int] = {}
    newest_by_content: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []

    for it in items:
        c = it["content"]
        if c not in seen_idx:
            seen_idx[c] = len(out)
            newest_by_content[c] = it
            out.append(dict(it))
        else:
            prev = newest_by_content[c]
            if (it["timestamp"], it["id"]) > (prev["timestamp"], prev["id"]):
                newest_by_content[c] = it

    for c, idx in seen_idx.items():
        newest = newest_by_content[c]
        slot = out[idx]
        merged = dict(newest)
        for rk in rank_keys:
            if rk in slot:
                merged[rk] = slot[rk]
            elif rk in merged:
                del merged[rk]
        out[idx] = merged
    return out


def _compute_weak_related_bonuses(
    strong_results: List[Dict[str, Any]],
    weak_candidates: List[Dict[str, Any]],
    query: str,
    weight: float,
) -> Dict[str, float]:
    """手順 7: 上位 3 件の別々の 2 往復以上が共有する関連語による加点を計算する。"""
    if weight <= 0.0 or not strong_results or not weak_candidates:
        return {}
    # 先頭 3 行のうち turn_id のある行を turn_id ごとに最初の 1 行だけ取る
    seed_rows: List[Dict[str, Any]] = []
    seen_turns: set[str] = set()
    for r in strong_results[:3]:
        tid = r.get("turn_id")
        if tid and tid not in seen_turns:
            seen_turns.add(tid)
            seed_rows.append(r)
    if len(seed_rows) < 2:
        return {}

    query_tokens = {t.lower() for t in extract_bigram_tokens(fts_index_text(query), max_terms=None)}

    def _row_tokens(content: str) -> set[str]:
        return {t.lower() for t in extract_bigram_tokens(fts_index_text(content), max_terms=None)}

    # 種の往復の 2 つ以上に現れ、質問にない語を関連語とする
    seed_df: Dict[str, int] = {}
    for r in seed_rows:
        for tok in _row_tokens(r["content"]):
            if tok not in query_tokens:
                seed_df[tok] = seed_df.get(tok, 0) + 1
    related_terms = {tok for tok, cnt in seed_df.items() if cnt >= 2}
    if not related_terms:
        return {}

    # 強い結果 + 採用できる弱い候補を合わせた N 行で df / IDF を計算
    all_rows = list(strong_results) + list(weak_candidates)
    n_total = len(all_rows)
    if n_total == 0:
        return {}

    df: Dict[str, int] = {}
    weak_tok_map: Dict[str, set[str]] = {}
    for r in all_rows:
        toks = _row_tokens(r["content"]) & related_terms
        for t in toks:
            df[t] = df.get(t, 0) + 1
        weak_tok_map[r["id"]] = toks

    idf: Dict[str, float] = {}
    for t, count in df.items():
        if count <= n_total / 4.0:
            idf[t] = math.log(1.0 + (n_total - count + 0.5) / (count + 0.5))

    if not idf:
        return {}

    bonuses: Dict[str, float] = {}
    for wc in weak_candidates:
        toks = weak_tok_map.get(wc["id"], set())
        scores = sorted((idf[t] for t in toks if t in idf), reverse=True)
        if scores:
            bonuses[wc["id"]] = weight * sum(scores[:2])
    return bonuses


# --- 手順 5b: 未登録事実への関連記録誤提示を抑止する CPU 根拠検証 ---

_JA_ACTION_REQ_RE = re.compile(
    r"(?:して|やって|作って|書いて|直して|修正して|追加して|削除して|変更して|更新して|実装して|"
    r"試して|確認して|見て|整理して|まとめて|反映して)"
    r"(?:ください|もらえ|くれ|ほしい|いただけ|[。！!]?$)|"
    r"(?:しても|やっても)(?:いい|よい|大丈夫)(?:ですか|[？?])"
)
_EN_ACTION_REQ_RE = re.compile(
    r"^\s*(?:please\b|(?:can|could|would|will)\s+you\b|let'?s\b|"
    r"(?:summarise|summarize|update|fix|create|write|add|remove|delete|implement|refactor)\b)",
    re.IGNORECASE,
)
_JA_FACT_QUESTION_RE = re.compile(
    r"(?:何|なに|なんの|なぜ|なんで|どうして|いつ|どこ|どれ|どの|どっち|どちら|"
    r"誰|だれ|いくら|いくつ|どのくらい|どれくらい)|"
    r"[？?]$|(?:ですか|ますか|ましたか|でしたか|だっけ|っけ|かな|かしら)[。！!]?$|"
    r"を教えて(?:ください)?[。！!]?$"
)
_EN_FACT_QUESTION_RE = re.compile(
    r"^\s*(?:(?:what|which|who|whom|whose|when|where|why|how)\b|"
    r"(?:is|are|was|were|do|does|did|has|have|had|can|could|should|would)\b.+\?\s*$)",
    re.IGNORECASE,
)
_PROCEDURAL_QUERY_RE = re.compile(
    r"(?:手順|やり方|直し方|設定方法|変更方法|\bhow\s+to\b)",
    re.IGNORECASE,
)
_EVIDENCE_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+|\r?\n")
_DECLARATIVE_USER_RE = re.compile(
    r"(?:です|ます|でした|ました|である|だ[。！!]|にした|にします|に決めた|に決めました|を採用)[。！!]?$|"
    r"\b(?:is|are|was|were|chose|uses?|runs?|keeps?|allows?|moved)\b",
    re.IGNORECASE,
)
_QUOTED_IDENT_RE = re.compile(
    r"「([^」]{2,40})」|『([^』]{2,40})』|`([^`]{2,40})`|(?<![A-Za-z0-9])\"([^\"]{2,40})\"(?![A-Za-z0-9])"
)
_MIXED_CASE_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z]+[A-Za-z0-9]*)(?![A-Za-z0-9])"
)
_ALNUM_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:v\d+(?:\.\d+)+|[A-Za-z]{2,}\d+[A-Za-z0-9]*|\d+[A-Za-z]{2,}[A-Za-z0-9]*)(?![A-Za-z0-9])"
)
_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:px|pt|em|rem|ms|sec|s|min|m|hr|hrs|h|b|kb|mb|gb|tb|kib|mib|gib|tib|hz|fps|am|pm|st|nd|rd|th)$",
    re.IGNORECASE,
)
_UPPER_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,6}(?![A-Za-z0-9])")
_UPPER_SKIP = frozenset(
    {
        "WHAT", "WHICH", "WHO", "WHOM", "WHOSE", "WHEN", "WHERE", "WHY", "HOW",
        "AND", "OR", "NOT", "THE", "FOR", "ARE", "WAS", "WERE", "DID", "DOES", "CAN",
    }
)
_MID_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_EN_PROPER_SKIP = frozenset(
    {
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    }
)
_CATEGORY_INSTANCE_PATTERNS: Dict[str, re.Pattern[str]] = {
    "os": re.compile(
        r"\b(?:os|windows(?:-\w+)?|linux|ubuntu|debian|macos|darwin|centos|rhel|alpine|android|ios)\b",
        re.IGNORECASE,
    ),
    "aws": re.compile(
        r"\b(?:aws|amazon|s3|ec2|ecs|eks|rds|lambda|cloudfront|dynamodb|route\s*53|iam|"
        r"[a-z]{2}-(?:north|south|east|west|central)[a-z]*-\d)\b",
        re.IGNORECASE,
    ),
    "gcp": re.compile(
        r"\b(?:gcp|google\s+cloud|bigquery|gke|gcs|cloud\s+run|firestore)\b",
        re.IGNORECASE,
    ),
    "db": re.compile(
        r"\b(?:db|database|postgres\w*|mysql|mariadb|sqlite\w*|redis|mongodb|dynamodb|oracle)\b|データベース",
        re.IGNORECASE,
    ),
    "url": re.compile(r"https?://|\b[a-z0-9-]+(?:\.[a-z0-9-]+){2,}\b", re.IGNORECASE),
    "uri": re.compile(r"https?://|\b[a-z0-9-]+(?:\.[a-z0-9-]+){2,}\b", re.IGNORECASE),
    "cdn": re.compile(r"\b(?:cdn|cloudfront|cloudflare|fastly|akamai)\b", re.IGNORECASE),
}
_CONTRASTING_PAIRS: Tuple[Tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"\bios\b", re.IGNORECASE), re.compile(r"\bandroid\b", re.IGNORECASE)),
    (
        re.compile(r"\binbound\b|インバウンド", re.IGNORECASE),
        re.compile(r"\boutbound\b|アウトバウンド", re.IGNORECASE),
    ),
    (
        re.compile(r"ステージング|\bstaging\b|\bstg\b", re.IGNORECASE),
        re.compile(r"本番|\bprod(?:uction)?\b", re.IGNORECASE),
    ),
)

_TYPED_FACT_RULES: Tuple[Tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    # 時刻（何時 / what time）
    (
        re.compile(
            r"何時(?!間|代|期)|"
            r"(?:開始|終了|開館|閉館|開店|閉店|開場|閉場|集合|出発|到着|チェックイン|チェックアウト|バックアップ)"
            r"(?:の)?(?:時刻|時間)(?:は|って何時|を教えて)|"
            r"\bwhat\s+time\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\d{1,2}\s*[:：]\s*\d{2}|(?:\d+|[一二三四五六七八九十〇零]+)\s*時(?!間|代|点|期)|"
            r"\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)\b|正午|深夜|午前|午後|\b(?:noon|midnight)\b|"
            r"24\s*時間|未定|\bundecided\b",
            re.IGNORECASE,
        ),
    ),
    # 金額・料金・予算（いくら / how much）
    (
        re.compile(
            r"いくら|何円|何ドル|"
            r"(?:料金|価格|費用|単価|予算|参加費|会費|月額|年額|家賃|運賃)(?:は[？?]?$|はいくら|って何円|を教えて)|"
            r"\bhow\s+much\b[^?\n]{0,80}\b(?:cost|price|fee|budget|rent|fare|spend|pay|allow|can)\b|"
            r"\bwhat(?:'s|\s+is|\s+was)\s+the\s+(?:[a-z]+\s+){0,2}(?:price|fee|cost|budget)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"[$€£¥￥]\s*\d|"
            r"[\d一二三四五六七八九十百千万億.,]+\s*(?:万?\s*円|ドル|ユーロ|ポンド|yen\b|dollars?\b|euros?\b|pounds?\b)|"
            r"\b(?:USD|JPY|EUR|GBP)\s*\d|\d\s*(?:USD|JPY|EUR|GBP)\b|"
            r"無料|無償|タダ|\bfree\b|\bno\s+charge\b|未定|\bundecided\b",
            re.IGNORECASE,
        ),
    ),
    # 割合・税率（何% / 消費税率 / what percentage）
    (
        re.compile(
            r"何\s*[％%]|何パーセント|(?:消費税率|税率|割引率|還元率)(?:は[？?]?$|を教えて)|\bwhat\s+percentage\b",
            re.IGNORECASE,
        ),
        re.compile(r"\d+(?:\.\d+)?\s*(?:[％%]|パーセント|percent\b|割)|0\.\d+|未定|\bundecided\b", re.IGNORECASE),
    ),
    # 文字数（何文字 / how many characters / password length）
    (
        re.compile(
            r"何文字|\bhow\s+many\s+characters\b|\bhow\s+long\b[^?\n]{0,40}\bpassword\b",
            re.IGNORECASE,
        ),
        re.compile(r"(?:\d+|[一二三四五六七八九十百]+)\s*(?:文字|字|characters?|chars?)\b", re.IGNORECASE),
    ),
    # ピクセル数（何ピクセル / 何px）
    (
        re.compile(r"何\s*(?:ピクセル|px)\b|\bhow\s+many\s+pixels\b", re.IGNORECASE),
        re.compile(r"\d+\s*(?:px|ピクセル|pixels?)\b", re.IGNORECASE),
    ),
    # ファイルサイズ上限（ファイル...サイズ / biggest file / maximum upload size）
    (
        re.compile(
            r"ファイル[^？?\n]{0,16}サイズ|(?:上限|最大)サイズ[^？?\n]{0,12}ファイル|"
            r"\bbiggest\s+file\b|\bmax(?:imum)?\s+(?:file|upload)\s+size\b",
            re.IGNORECASE,
        ),
        re.compile(r"\d+(?:\.\d+)?\s*(?:[KMGT]i?B|bytes?|バイト)\b|無制限|\bunlimited\b", re.IGNORECASE),
    ),
    # 曜日（何曜日 / which weekday）
    (
        re.compile(
            r"何曜日|いけない曜日|\b(?:which|what)\s+(?:weekday|day\s+of\s+the\s+week)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"[月火水木金土日]曜|\b(?:mon|tue|tues|wed|wednes|thu|thur|thurs|fri|sat|satur|sun)(?:day)?s?\b|"
            r"毎日|平日|週末|\b(?:daily|weekdays?|weekends?)\b",
            re.IGNORECASE,
        ),
    ),
    # 電話番号
    (
        re.compile(
            r"(?:電話番号|連絡先番号|内線番号)(?:は[？?]?$|を教えて)|\b(?:phone|telephone|extension)\s+number\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?<!\d)\+?(?:\d[ ()\-‐‑–—]{0,2}){3,14}\d(?!\d)|"
            r"(?:電話|連絡先|内線).*(?:なし|未登録|非公開|ありません)|\b(?:unlisted|none)\b",
            re.IGNORECASE,
        ),
    ),
    # メールアドレス
    (
        re.compile(r"メールアドレス(?:は[？?]?$|を教えて)|\be-?mail\s+address\b", re.IGNORECASE),
        re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|メールアドレス.*(?:なし|未登録|ありません)", re.IGNORECASE),
    ),
    # 日数・回数・人数・世代数
    (
        re.compile(
            r"何日間?|何回|何人(?:ですか|いますか|まで|[？?]|$)|"
            r"\bhow\s+many\s+(?:days|generations|calls|requests|people|staff|employees|members|times)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:\d+|[一二三四五六七八九十百千万]+)\s*"
            r"(?:日|日間|営業日|週間|週|か月|ヶ月|カ月|月|年|回|度|リクエスト|件|人|名|世代|"
            r"generations?|days?|weeks?|months?|years?|calls?|requests?|people|staff|employees|members|times)|"
            r"ひとり|ふたり|毎日|毎週|毎月|無制限|\bunlimited\b",
            re.IGNORECASE,
        ),
    ),
)

_JA_TEMPORAL_OR_DEICTIC = frozenset(
    {
        "今日", "明日", "昨日", "今週", "来週", "先週", "今月", "来月", "先月",
        "今年", "来年", "昨年", "去年", "毎日", "毎週", "毎月", "毎年",
        "現在", "今", "次", "前回", "今回", "私", "僕", "俺", "自分", "うち", "弊社", "当社", "社内",
        "未登録",
    }
)
_JA_INTERROGATIVE_SEGS = frozenset({"どこ", "どの", "何", "なに", "なん", "誰", "だれ", "いつ", "どれ", "どちら"})
_JA_META_ATTRS = frozenset(
    {
        "名前", "氏名", "名称", "呼び名", "ルール", "決まり", "設定", "方法", "やり方", "手順",
        "書き方", "付け方", "使い方", "扱い", "意味", "理由", "内容", "詳細", "情報", "一覧",
        "種類", "値", "測定値", "番号", "型番", "時刻", "時間", "日程", "スケジュール", "場所",
        "先", "こと", "もの",
    }
)
_JA_CLAUSAL_END_RE = re.compile(
    r"(?:する|なる|いる|ある|れる|られる|せる|させる|できる|ない|たい|た|だ|いく|くる|おく|みる)$"
)
_JA_CLAUSE_PARTICLE_RE = re.compile(r"[がをにでへと]")
_JA_KANJI_RUN_RE = re.compile(r"[\u3400-\u9fff\u3005-\u3007]+")
_JA_KATA_RUN_RE = re.compile(r"[\u30a0-\u30ffー]{2,}")
_JA_ASCII_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]+")
_JA_GENERIC_KANJI_1 = frozenset({"物", "事", "者", "人", "方", "所", "先", "側", "用", "化", "性", "的"})
_JA_KANJI_3_SUFFIX = frozenset(
    {"録", "者", "層", "率", "額", "費", "料", "代", "室", "店", "社", "局", "部", "課", "長", "員", "名", "値", "税"}
)
_JA_GENERIC_PREFIX_2 = frozenset({"利用", "使用", "基本", "現在", "標準", "通常", "初期", "最大", "最小", "上限", "下限"})
_JA_FACET_VALUE_PATTERNS: Tuple[Tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"年齢"), re.compile(r"\d+\s*(?:代|歳|才)")),
    (
        re.compile(r"頻度"),
        re.compile(r"毎日|毎週|毎月|毎年|四半期|半期|週に|月に|年に|日に|(?:\d+|[一二三四五六七八九十]+)(?:回|度)"),
    ),
    (re.compile(r"ポート"), re.compile(r"\b\d{2,5}\b")),
    (re.compile(r"期限|締切|申込|申し込み"), re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日|\d+\s*日")),
)

_EN_META_WORDS = frozenset(
    {
        "name", "named", "names", "called", "call", "rule", "rules", "setting", "settings",
        "policy", "policies", "info", "information", "detail", "details", "value", "values",
        "tool", "tools", "service", "services", "system", "option", "options", "kind", "type",
        "way", "method", "format", "thing", "one", "person", "people",
        "pick", "picked", "chose", "choose", "carry", "carries", "manage", "manages",
        "serve", "serves", "hold", "holds", "handle", "handles", "store", "stores",
        "include", "includes", "support", "supported", "minimum", "maximum",
        "biggest", "largest", "smallest", "current", "currently", "large", "small",
    }
)
_EN_VALUE_NOUN_PATTERNS: Dict[str, re.Pattern[str]] = {
    "hostname": re.compile(r"\b(?:hostname|host|domain)\b|\b[a-z0-9-]+(?:\.[a-z0-9-]+){2,}\b", re.IGNORECASE),
    "domain": re.compile(r"\b(?:domain|hostname)\b|\b[a-z0-9-]+(?:\.[a-z0-9-]+){2,}\b", re.IGNORECASE),
    "region": re.compile(
        r"\bregion\b|\b[a-z]{2}-(?:north|south|east|west|central)[a-z]*-\d\b",
        re.IGNORECASE,
    ),
    "rate": re.compile(r"\brate\b|\b0\.\d+\b|\d+(?:\.\d+)?\s*%", re.IGNORECASE),
    "port": re.compile(r"\bport\b|\b:\d{2,5}\b", re.IGNORECASE),
    "carrier": re.compile(
        r"\b(?:carrier|courier|ship(?:s|ped|ping|ments?)?|deliver(?:s|ed|y|ies)?|freight|dhl|fedex|ups)\b",
        re.IGNORECASE,
    ),
    "courier": re.compile(
        r"\b(?:carrier|courier|ship(?:s|ped|ping|ments?)?|deliver(?:s|ed|y|ies)?|freight|dhl|fedex|ups)\b",
        re.IGNORECASE,
    ),
    "color": re.compile(
        r"\b(?:colou?rs?|red|blue|green|yellow|orange|purple|pink|brown|black|white|gr[ae]y|"
        r"navy|teal|cyan|magenta|gold|silver|ivory|beige|sand|coral|amber|indigo|violet|crimson|emerald)\b|"
        r"#[0-9a-f]{3,6}\b",
        re.IGNORECASE,
    ),
    "colors": re.compile(
        r"\b(?:colou?rs?|red|blue|green|yellow|orange|purple|pink|brown|black|white|gr[ae]y|"
        r"navy|teal|cyan|magenta|gold|silver|ivory|beige|sand|coral|amber|indigo|violet|crimson|emerald)\b|"
        r"#[0-9a-f]{3,6}\b",
        re.IGNORECASE,
    ),
}
_EN_WHICH_HEAD_RE = re.compile(
    r"^\s*(?:which|what)\s+(?:(?:minimum|maximum|current|default|primary|main|official|shipping|delivery|cloud)\s+)*"
    r"([A-Za-z][A-Za-z0-9_-]{1,24})\b",
    re.IGNORECASE,
)
_EN_POSSESSIVE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]+(?:\s+[A-Za-z][A-Za-z0-9_-]+)?)'s\s+([^?.!]+)",
    re.IGNORECASE,
)


def _is_fact_question(query: str) -> bool:
    """短文の直接的な事実質問かどうかを判定する（作業依頼・キーワード検索は除外）。"""
    q = (query or "").strip()
    if not q or "\n" in q or "\r" in q or len(q) > 200:
        return False
    if _CJK_SCRIPT_RE.search(q):
        if _JA_ACTION_REQ_RE.search(q):
            return False
        return bool(_JA_FACT_QUESTION_RE.search(q))
    if _EN_ACTION_REQ_RE.search(q):
        return False
    return bool(_EN_FACT_QUESTION_RE.search(q))


def _ascii_ident_matches(ident: str, full_lower: str, full_words: Sequence[str]) -> bool:
    il = ident.lower()
    cat_pat = _CATEGORY_INSTANCE_PATTERNS.get(il)
    if cat_pat is not None and cat_pat.search(full_lower):
        return True
    if len(il) <= 3:
        for w in full_words:
            if w == il or il in re.split(r"[._-]", w):
                return True
        return False
    if il in full_lower:
        return True
    if len(il) >= 5:
        stem = il[:5]
        for w in full_words:
            if w.startswith(stem) or (len(w) >= 5 and il.startswith(w)):
                return True
    return False


def _ja_segment_stems(seg: str) -> List[str]:
    """日本語の名詞句セグメントから照合用の語幹候補を抽出する。"""
    s = seg.strip()
    s = re.sub(r"^(?:お|ご)", "", s)
    s = re.sub(r"(?:さん|様|氏|殿|ちゃん|くん)$", "", s)
    stems: List[str] = []
    for m in _JA_ASCII_RUN_RE.finditer(s):
        stems.append(m.group(0).lower())
    for m in _JA_KATA_RUN_RE.finditer(s):
        stems.append(m.group(0).lower())
    for m in _JA_KANJI_RUN_RE.finditer(s):
        k = m.group(0)
        if len(k) == 1:
            if k not in _JA_GENERIC_KANJI_1:
                stems.append(k)
        elif len(k) == 2:
            stems.append(k)
        elif len(k) == 3:
            stems.append(k)
            if k[2] in _JA_KANJI_3_SUFFIX:
                stems.append(k[:2])
        else:
            stems.append(k)
            if k[:2] not in _JA_GENERIC_PREFIX_2:
                stems.append(k[:2])
            else:
                stems.append(k[-2:])
    return stems


def _ja_segment_matches(seg: str, text: str) -> bool:
    tl = text.lower()
    for pat_q, pat_v in _JA_FACET_VALUE_PATTERNS:
        if pat_q.search(seg) and pat_v.search(text):
            return True
    stems = _ja_segment_stems(seg)
    if not stems:
        return True
    return any(st in tl for st in stems)


def _extract_ja_entity_facet_segments(query: str) -> Tuple[List[str], bool]:
    """日本語の『主題 の 属性』質問から実質セグメント列と名前・人物質問フラグを返す。"""
    q = re.sub(r"[？?。！!]+$", "", query.strip()).strip()
    asks_name_or_who = bool(re.search(r"の(?:名前|氏名|名称)|誰|だれ", q))

    m_teach = re.search(r"^(.+?)を教えて(?:ください)?$", q)
    if m_teach:
        topic = m_teach.group(1).strip()
    else:
        q_clean = re.sub(r"(?:ですか|ますか|でしたか|ましたか|だっけ|っけ|かな|かしら)$", "", q).strip()
        # 主題提示の「は」「って」「とは」で主題部を切り出す
        m_top = re.match(r"^(.+?)(?:とは|って|は)(.*)$", q_clean)
        if not m_top:
            return ([], asks_name_or_who)
        topic = m_top.group(1).strip()

    if "の" not in topic:
        return ([], asks_name_or_who)

    raw_parts = [p.strip() for p in topic.split("の") if p.strip()]
    if len(raw_parts) < 2:
        return ([], asks_name_or_who)

    # 連体修飾ではなく準体助詞・節を含む「の」（〜するの、〜で避けるべき…）は対象外
    for idx, part in enumerate(raw_parts[:-1]):
        if _JA_CLAUSAL_END_RE.search(part) or _JA_CLAUSE_PARTICLE_RE.search(part):
            return ([], asks_name_or_who)
    if _JA_CLAUSE_PARTICLE_RE.search(raw_parts[-1]):
        return ([], asks_name_or_who)

    segs = [
        p
        for p in raw_parts
        if p not in _JA_TEMPORAL_OR_DEICTIC and p not in _JA_INTERROGATIVE_SEGS
    ]
    while len(segs) >= 2 and segs[-1] in _JA_META_ATTRS:
        segs.pop()
    return (segs, asks_name_or_who)


def _en_word_matches(word: str, text_lower: str, text_words: Sequence[str], assertion_text: str) -> bool:
    wl = word.lower()
    val_pat = _EN_VALUE_NOUN_PATTERNS.get(wl)
    if val_pat is not None and (val_pat.search(assertion_text) or val_pat.search(text_lower)):
        return True
    cat_pat = _CATEGORY_INSTANCE_PATTERNS.get(wl)
    if cat_pat is not None and cat_pat.search(text_lower):
        return True
    if wl in text_lower:
        return True
    if len(wl) >= 4:
        plen = 4 if len(wl) <= 5 else 5
        stem = wl[:plen]
        for tw in text_words:
            if tw.startswith(stem) or (len(tw) >= 4 and wl.startswith(tw[:4])):
                return True
    return False


def _filter_unsupported_fact_hits(
    conn: Any,
    q_text: str,
    strong: List[Dict[str, Any]],
    weak_pool: Dict[str, Dict[str, Any]],
    records_by_id: Dict[str, Dict[str, Any]],
    raw_cos_by_id: Dict[str, float],
    kw_rel_by_id: Dict[str, float],
    query_vec: Optional[Sequence[float]],
    make_item_fn: Any,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """手順 5b: 事実質問に対し、尋ねられた識別子・属性・値型の根拠を欠く候補を弱い候補へ降格する。"""
    if not strong or not _is_fact_question(q_text):
        return strong

    # 強い候補に含まれる turn_id の兄弟行と埋め込みを 1 回の SQL で取得
    turn_ids = sorted({it["turn_id"] for it in strong if it.get("turn_id")})
    rows_by_turn: Dict[str, List[Dict[str, Any]]] = {}
    if turn_ids:
        try:
            placeholders = ",".join("?" for _ in turn_ids)
            fetched = conn.execute(
                f"""
                SELECT m.rowid, m.id, m.content, m.timestamp, m.turn_id, mv.embedding
                FROM memories AS m
                LEFT JOIN memories_vec AS mv ON mv.rowid = m.rowid
                WHERE m.turn_id IN ({placeholders})
                ORDER BY m.rowid ASC
                """,
                turn_ids,
            ).fetchall()
            for r in fetched:
                ts = r["timestamp"]
                if since and ts < since:
                    continue
                if until and ts > until:
                    continue
                rows_by_turn.setdefault(r["turn_id"], []).append(
                    {
                        "rowid": r["rowid"],
                        "id": r["id"],
                        "content": r["content"],
                        "timestamp": ts,
                        "turn_id": r["turn_id"],
                        "embedding": r["embedding"],
                    }
                )
        except Exception:
            return strong

    # クエリ側の明示識別子抽出
    quoted_idents: List[str] = []
    for m in _QUOTED_IDENT_RE.finditer(q_text):
        val = next((g for g in m.groups() if g), "")
        if val:
            quoted_idents.append(val.strip())

    universal_ascii_idents: List[str] = []
    for m in _MIXED_CASE_IDENT_RE.finditer(q_text):
        universal_ascii_idents.append(m.group(0))
    for m in _ALNUM_IDENT_RE.finditer(q_text):
        tok = m.group(0)
        if not _UNIT_TOKEN_RE.match(tok):
            universal_ascii_idents.append(tok)

    q_has_cjk = bool(_CJK_SCRIPT_RE.search(q_text))
    if q_has_cjk:
        for m in _MID_PROPER_NOUN_RE.finditer(q_text):
            tok = m.group(0)
            if tok not in _EN_PROPER_SKIP and tok.lower() not in _EN_STOPWORDS:
                universal_ascii_idents.append(tok)
    same_script_ascii_idents: List[str] = []
    for m in _UPPER_ACRONYM_RE.finditer(q_text):
        tok = m.group(0)
        if tok not in _UPPER_SKIP:
            same_script_ascii_idents.append(tok)
    if not q_has_cjk:
        first_space = q_text.strip().find(" ")
        tail_q = q_text.strip()[first_space + 1 :] if first_space != -1 else ""
        for m in _MID_PROPER_NOUN_RE.finditer(tail_q):
            tok = m.group(0)
            if tok not in _EN_PROPER_SKIP and tok.lower() not in _EN_STOPWORDS:
                same_script_ascii_idents.append(tok)

    is_procedural = bool(_PROCEDURAL_QUERY_RE.search(q_text))
    active_typed_rules = (
        []
        if is_procedural
        else [val_re for q_re, val_re in _TYPED_FACT_RULES if q_re.search(q_text)]
    )

    ja_segs, ja_asks_name_or_who = _extract_ja_entity_facet_segments(q_text) if q_has_cjk else ([], False)

    en_substantive: List[str] = []
    en_which_head: Optional[str] = None
    en_poss_pair: Optional[Tuple[List[str], List[str]]] = None
    if not q_has_cjk:
        for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", q_text):
            wl = w.lower()
            if wl not in _EN_STOPWORDS and wl not in _EN_META_WORDS:
                if wl not in en_substantive:
                    en_substantive.append(wl)
        m_wh = _EN_WHICH_HEAD_RE.search(q_text)
        if m_wh:
            cand_h = m_wh.group(1).lower()
            if cand_h not in _EN_STOPWORDS and cand_h not in _EN_META_WORDS:
                en_which_head = cand_h
        m_poss = _EN_POSSESSIVE_RE.search(q_text)
        if m_poss:
            owner_w = [
                w.lower()
                for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", m_poss.group(1))
                if w.lower() not in _EN_STOPWORDS
            ]
            facet_w = [
                w.lower()
                for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", m_poss.group(2))
                if w.lower() not in _EN_STOPWORDS and w.lower() not in _EN_META_WORDS
            ]
            if owner_w and facet_w:
                en_poss_pair = (owner_w, facet_w)

    turn_decision_cache: Dict[str, bool] = {}

    def _is_supported(item: Dict[str, Any]) -> bool:
        tid = item.get("turn_id")
        cache_key = f"turn:{tid}" if tid else f"id:{item['id']}"
        if cache_key in turn_decision_cache:
            return turn_decision_cache[cache_key]

        turn_rows = rows_by_turn.get(tid) if tid and tid in rows_by_turn else [item]
        full_parts: List[str] = []
        assert_parts: List[str] = []
        reply_cos_vals: List[float] = []

        has_assistant_row = any(_is_assistant_content(r["content"]) for r in turn_rows)

        for r in turn_rows:
            raw_c = r["content"]
            clean_c = fts_index_text(raw_c)
            full_parts.append(clean_c)
            is_asst = _is_assistant_content(raw_c)
            is_user = raw_c.startswith("[user")

            if query_vec is not None and (is_asst or not has_assistant_row):
                blob = r.get("embedding")
                if blob is not None:
                    reply_cos_vals.append(_cos_vecs(query_vec, deserialize_vector(blob)))
                elif r["id"] in raw_cos_by_id:
                    reply_cos_vals.append(raw_cos_by_id[r["id"]])

            for sent in _EVIDENCE_SENT_SPLIT_RE.split(clean_c):
                s_strip = sent.strip()
                if not s_strip or s_strip.endswith(("?", "？")):
                    continue
                if is_asst or not is_user or _DECLARATIVE_USER_RE.search(s_strip):
                    assert_parts.append(s_strip)

        full_text = " ".join(full_parts)
        assertion_text = " ".join(assert_parts)
        full_lower = full_text.lower()
        full_words = re.findall(r"[a-z0-9][a-z0-9._-]*", full_lower)
        max_reply_cos = max(reply_cos_vals) if reply_cos_vals else float(item.get("cos_sim", 0.0))
        cross_script = _is_cross_script(q_text, full_text)

        # 1. 引用識別子・技術識別子・対立環境チェック
        for qi in quoted_idents:
            if qi.lower() not in full_lower:
                turn_decision_cache[cache_key] = False
                return False

        for ident in universal_ascii_idents:
            if not _ascii_ident_matches(ident, full_lower, full_words):
                turn_decision_cache[cache_key] = False
                return False

        if not cross_script:
            for ident in same_script_ascii_idents:
                if not _ascii_ident_matches(ident, full_lower, full_words):
                    turn_decision_cache[cache_key] = False
                    return False

        for pat_a, pat_b in _CONTRASTING_PAIRS:
            q_a, q_b = bool(pat_a.search(q_text)), bool(pat_b.search(q_text))
            if q_a and not q_b:
                if pat_b.search(full_text) and not pat_a.search(full_text):
                    turn_decision_cache[cache_key] = False
                    return False
            elif q_b and not q_a:
                if pat_a.search(full_text) and not pat_b.search(full_text):
                    turn_decision_cache[cache_key] = False
                    return False

        # 2. 値型が定まる事実質問の値存在チェック（質問文ではなく平叙の主張文で照合）
        for val_re in active_typed_rules:
            if not assertion_text or not val_re.search(assertion_text):
                turn_decision_cache[cache_key] = False
                return False

        # 3. 同一文字体系での主題・属性（エンティティ・ファセット）裏づけチェック
        if not cross_script:
            if q_has_cjk and len(ja_segs) >= 2:
                subjects = ja_segs[:-1]
                facet = ja_segs[-1]
                subj_hit = any(_ja_segment_matches(s, full_text) for s in subjects)
                facet_ok = bool(assertion_text) and _ja_segment_matches(facet, assertion_text)
                facet_lex_in_full = any(st in full_lower for st in _ja_segment_stems(facet))
                cos_cap = 0.865 if ja_asks_name_or_who else 0.855
                if subj_hit and not facet_ok and max_reply_cos < cos_cap:
                    # 主題のみ一致し、尋ねられた属性が主張文に存在しない
                    turn_decision_cache[cache_key] = False
                    return False
                if not subj_hit and (facet_lex_in_full or bool(active_typed_rules)) and max_reply_cos < 0.85:
                    # 属性語または値型だけ一致し、純粋名詞の主題がまったく一致しない別対象の記録
                    pure_noun_subj = all(not re.search(r"[\u3040-\u309f]", s) for s in subjects)
                    if pure_noun_subj:
                        turn_decision_cache[cache_key] = False
                        return False
            elif not q_has_cjk and en_substantive:
                assert_lower = assertion_text.lower()
                assert_words = re.findall(r"[a-z0-9][a-z0-9._-]*", assert_lower)
                if en_which_head and max_reply_cos < 0.855:
                    if not _en_word_matches(en_which_head, full_lower, full_words, assertion_text):
                        turn_decision_cache[cache_key] = False
                        return False
                if en_poss_pair and max_reply_cos < 0.855:
                    owner_w, facet_w = en_poss_pair
                    if any(_en_word_matches(ow, full_lower, full_words, assertion_text) for ow in owner_w):
                        if not any(_en_word_matches(fw, assert_lower, assert_words, assertion_text) for fw in facet_w):
                            turn_decision_cache[cache_key] = False
                            return False
                if len(en_substantive) >= 2 and max_reply_cos < 0.855:
                    matched_en = [
                        w
                        for w in en_substantive
                        if _en_word_matches(w, full_lower, full_words, assertion_text)
                    ]
                    if not matched_en:
                        turn_decision_cache[cache_key] = False
                        return False

        turn_decision_cache[cache_key] = True
        return True

    kept_strong: List[Dict[str, Any]] = []
    for it in strong:
        if _is_supported(it):
            kept_strong.append(it)
        else:
            rid = it["id"]
            rec = records_by_id.get(rid)
            if rec is not None:
                weak_pool[rid] = make_item_fn(rec, raw_cos_by_id.get(rid, 0.0), kw_rel_by_id.get(rid, 0.0))
            else:
                weak_pool[rid] = it
    return kept_strong


def hybrid_search(
    conn: Any,
    query: str,
    cfg: Dict[str, Any],
    session_id: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> Dict[str, Any]:
    """ハイブリッド検索（ベクトル + FTS5 trigram + FTS5 bigram）を実行する。"""
    if not query or not query.strip():
        return {"results": [], "pairs": {}, "pairs_omitted": {}}

    max_q = int(cfg.get("search_query_max_chars", 2000))
    q_text = query[:max_q]

    limit = int(cfg.get("search_result_limit", 20))
    half_life = float(cfg.get("half_life_days", 90))
    bm25_thresh = float(cfg.get("bm25_min_threshold", 0.1))
    bm25_norm_scale = float(cfg.get("bm25_norm_scale", 8.0))
    min_score = float(cfg.get("min_score", 0.2))
    vector_min_cos = float(cfg.get("vector_min_cos", 0.815))
    cross_lang_cos_delta = float(cfg.get("cross_lang_cos_delta", 0.015))
    vector_min_margin = float(cfg.get("vector_min_margin", 0.015))
    hybrid_min_cos = float(cfg.get("hybrid_min_cos", 0.795))
    hybrid_min_bm25 = float(cfg.get("hybrid_min_bm25", 7.0))
    fts_only_min_bm25 = float(cfg.get("fts_only_min_bm25", 12.0))
    fts_only_min_cos = float(cfg.get("fts_only_min_cos", 0.75))
    rel_ratio = float(cfg.get("relative_min_score_ratio", 0.6))
    min_results = int(cfg.get("min_results", 3))
    pair_top_n = int(cfg.get("pair_top_n", 3))
    pair_max_chars = int(cfg.get("pair_max_chars", 3000))
    version_order_enabled = bool(cfg.get("version_order_enabled", True))
    reply_sim_enabled = bool(cfg.get("reply_sim_rerank_enabled", False))
    weak_related_bonus = float(cfg.get("weak_related_bonus", 0.025))
    fact_evidence_gate = bool(cfg.get("fact_evidence_gate_enabled", True))

    k = min(4095, max(1, 3 * limit))
    total_records = count_memories(conn)
    small_db = total_records <= 2

    # 1. ベクトル検索
    query_vec: Optional[List[float]] = None
    vec_rows: List[Dict[str, Any]] = []
    try:
        query_vec = embed_query(q_text)
        vec_rows = search_vector(conn, query_vec, k=k, since=since, until=until)
    except Exception as exc:
        print(f"Warning: vector search degraded (embed_query failed: {exc})", file=sys.stderr)
        query_vec = None
        vec_rows = []

    # ベクトル背景基準（10 ターン以上の候補があるとき 5 位ターンの cos_sim）
    baseline_cos = 0.0
    if vec_rows and vector_min_margin > 0.0:
        turn_cos: List[float] = []
        seen_turn_ids: set[str] = set()
        for r in vec_rows:
            tid = r.get("turn_id") or r["id"]
            if tid in seen_turn_ids:
                continue
            seen_turn_ids.add(tid)
            turn_cos.append(cosine_sim_from_l2(r["distance"]))
        if len(turn_cos) >= 10:
            baseline_cos = turn_cos[4]

    # 2. FTS 検索（trigram + bigram、それぞれ例外耐性あり）
    fts_rows: List[Dict[str, Any]] = []
    try:
        fts_rows = search_fts(conn, q_text, limit=k, since=since, until=until)
    except Exception:
        fts_rows = []

    bi_rows: List[Dict[str, Any]] = []
    try:
        bi_rows = search_fts_bigram(conn, q_text, limit=k, since=since, until=until)
    except Exception:
        bi_rows = []

    # 表ごとの最大 -bm25
    fts_max_abs = max((-float(r["bm25"]) for r in fts_rows), default=0.0)
    bi_max_abs = max((-float(r["bm25"]) for r in bi_rows), default=0.0)

    # 候補の統合（id ごと）
    records_by_id: Dict[str, Dict[str, Any]] = {}
    raw_cos_by_id: Dict[str, float] = {}
    kw_rel_by_id: Dict[str, float] = {}
    raw_bm25_by_id: Dict[str, float] = {}

    for r in vec_rows:
        rid = r["id"]
        records_by_id[rid] = r
        raw_cos_by_id[rid] = cosine_sim_from_l2(r["distance"])

    eff_norm_scale = 1.0 if (small_db or query_vec is None) else max(1.0, bm25_norm_scale)

    for r in fts_rows:
        rid = r["id"]
        if rid not in records_by_id:
            records_by_id[rid] = r
        ab = -float(r["bm25"])
        raw_bm25_by_id[rid] = max(raw_bm25_by_id.get(rid, 0.0), ab)
        rel = keyword_relevance(r["bm25"], fts_max_abs, bm25_thresh, small_db=small_db, norm_scale=eff_norm_scale)
        kw_rel_by_id[rid] = max(kw_rel_by_id.get(rid, 0.0), rel)

    for r in bi_rows:
        rid = r["id"]
        if rid not in records_by_id:
            records_by_id[rid] = r
        ab = -float(r["bm25"])
        raw_bm25_by_id[rid] = max(raw_bm25_by_id.get(rid, 0.0), ab)
        rel = keyword_relevance(r["bm25"], bi_max_abs, bm25_thresh, small_db=small_db, norm_scale=eff_norm_scale)
        kw_rel_by_id[rid] = max(kw_rel_by_id.get(rid, 0.0), rel)

    if not records_by_id:
        return {"results": [], "pairs": {}, "pairs_omitted": {}}

    now = datetime.datetime.now(datetime.timezone.utc)

    # 手順 1 & 2: vector_min_cos（言語横断補正・背景差・ハイブリッド併用）・スコア計算・min_score
    strong: List[Dict[str, Any]] = []
    weak_pool: Dict[str, Dict[str, Any]] = {}

    def _make_item(rec: Dict[str, Any], cos_val: float, kw_val: float) -> Dict[str, Any]:
        td = compute_time_decay(rec["timestamp"], half_life, now=now)
        bs = b_session(rec.get("session_id"), session_id)
        sc, fsc = combined_score(cos_val, kw_val, td, bs)
        return {
            "id": rec["id"],
            "rowid": rec.get("rowid"),
            "content": rec["content"],
            "timestamp": rec["timestamp"],
            "agent_name": rec.get("agent_name"),
            "session_id": rec.get("session_id"),
            "turn_id": rec.get("turn_id"),
            "cos_sim": cos_val,
            "keyword_relevance": kw_val,
            "score": sc,
            "filter_score": fsc,
            "weak": False,
        }

    for rid, rec in records_by_id.items():
        actual_cos = raw_cos_by_id.get(rid, 0.0)
        kw_val = kw_rel_by_id.get(rid, 0.0)
        raw_bm25 = raw_bm25_by_id.get(rid, 0.0)
        has_fts = rid in kw_rel_by_id and kw_val > 0.0

        # ベクトル検索が利用不可（モデル未ロード等）のときは FTS のみで従来どおり評価
        if query_vec is None:
            item = _make_item(rec, 0.0, kw_val)
            if item["filter_score"] >= min_score:
                strong.append(item)
            else:
                weak_pool[rid] = item
            continue

        # 手順 1: ベクトル閾値（言語横断補正）+ 背景差（margin）+ ハイブリッド併用
        eff_min_cos = (
            max(0.0, vector_min_cos - cross_lang_cos_delta)
            if _is_cross_script(q_text, rec["content"])
            else vector_min_cos
        )
        margin_ok = (
            baseline_cos == 0.0
            or actual_cos >= 0.85
            or (actual_cos - baseline_cos) >= vector_min_margin
        )
        vec_pass = (rid in raw_cos_by_id) and (actual_cos >= eff_min_cos) and margin_ok
        hybrid_pass = (
            (rid in raw_cos_by_id)
            and (actual_cos >= hybrid_min_cos)
            and (raw_bm25 >= hybrid_min_bm25)
            and margin_ok
        )

        if vec_pass or hybrid_pass:
            item = _make_item(rec, actual_cos, kw_val)
            if item["filter_score"] >= min_score:
                strong.append(item)
            else:
                weak_pool[rid] = item
            continue

        # ベクトル条件を満たさない場合、強い固有語一致（高 BM25 かつ極端に無関係でない）のみ FTS 単独昇格を許可
        fts_only_pass = (
            has_fts
            and (small_db or raw_bm25 >= fts_only_min_bm25)
            and (actual_cos >= fts_only_min_cos or rid not in raw_cos_by_id)
        )
        if fts_only_pass:
            item = _make_item(rec, 0.0, kw_val)
            if item["filter_score"] >= min_score:
                strong.append(item)
            else:
                weak_pool[rid] = _make_item(rec, actual_cos, kw_val)
        else:
            weak_pool[rid] = _make_item(rec, actual_cos, kw_val)

    # score 降順（同点は timestamp, id 降順）
    strong.sort(key=lambda x: (x["score"], x["timestamp"], x["id"]), reverse=True)

    # 手順 2b: 返答類似度リランク（既定 off）
    if reply_sim_enabled and strong:
        strong = _reply_sim_rerank(conn, strong, query_vec, cfg)

    # 手順 3: 同じ内容の版の並べ替え
    if version_order_enabled and strong:
        strong = _order_versions_newest_first(conn, strong, cfg)

    # 手順 4: 相対の足切り
    if strong and rel_ratio > 0.0:
        max_fsc = max(it["filter_score"] for it in strong)
        cutoff = max_fsc * rel_ratio
        kept: List[Dict[str, Any]] = []
        for it in strong:
            if it["filter_score"] >= cutoff or it.get("_version_group"):
                kept.append(it)
            else:
                rid = it["id"]
                if rid in raw_cos_by_id and raw_cos_by_id[rid] < vector_min_cos:
                    weak_pool[rid] = _make_item(records_by_id[rid], raw_cos_by_id[rid], kw_rel_by_id.get(rid, 0.0))
                else:
                    weak_pool[rid] = it
        strong = kept

    # 手順 5: 完全に同じ content の集約
    strong = _collapse_identical_content(strong)

    # 手順 5b: 未登録事実への関連記録誤提示を抑止する CPU 根拠検証
    if fact_evidence_gate and strong:
        strong = _filter_unsupported_fact_hits(
            conn,
            q_text,
            strong,
            weak_pool,
            records_by_id,
            raw_cos_by_id,
            kw_rel_by_id,
            query_vec,
            _make_item,
            since=since,
            until=until,
        )

    # 手順 6: turn_id ごと最大 2 件 & search_result_limit
    final_results: List[Dict[str, Any]] = []
    turn_counts: Dict[str, int] = {}
    seen_contents: set[str] = set()
    seen_ids: set[str] = set()

    for it in strong:
        if len(final_results) >= limit:
            break
        tid = it.get("turn_id")
        if tid is not None:
            if turn_counts.get(tid, 0) >= 2:
                continue
            turn_counts[tid] = turn_counts.get(tid, 0) + 1
        final_results.append(it)
        seen_contents.add(it["content"])
        seen_ids.add(it["id"])

    # 手順 7: 弱い候補による最低件数の補充
    target_min = min(min_results, limit)
    if target_min > 0 and len(final_results) < target_min and weak_pool:
        eligible_weak = [
            it
            for rid, it in weak_pool.items()
            if rid not in seen_ids and it["filter_score"] >= 1e-6
        ]
        if eligible_weak:
            bonuses = _compute_weak_related_bonuses(
                final_results, eligible_weak, q_text, weak_related_bonus
            )
            eligible_weak.sort(
                key=lambda x: (
                    x["filter_score"] + bonuses.get(x["id"], 0.0),
                    x["timestamp"],
                    x["id"],
                ),
                reverse=True,
            )
            for wc in eligible_weak:
                if len(final_results) >= target_min:
                    break
                if wc["content"] in seen_contents:
                    continue
                tid = wc.get("turn_id")
                if tid is not None and turn_counts.get(tid, 0) >= 2:
                    continue
                w_copy = dict(wc)
                w_copy["weak"] = True
                w_copy["_weak"] = True
                final_results.append(w_copy)
                seen_contents.add(w_copy["content"])
                seen_ids.add(w_copy["id"])
                if tid is not None:
                    turn_counts[tid] = turn_counts.get(tid, 0) + 1

    # 手順 8: Q-A の往復の選択（weak でない行のみ）
    pairs: Dict[str, List[Dict[str, Any]]] = {}
    pairs_omitted: Dict[str, int] = {}

    if pair_top_n > 0 and pair_max_chars > 0:
        selected_turns: List[str] = []
        for it in final_results:
            if it.get("weak") or it.get("_weak"):
                continue
            tid = it.get("turn_id")
            if tid and tid not in selected_turns:
                selected_turns.append(tid)
                if len(selected_turns) >= pair_top_n:
                    break

        total_pair_chars = 0
        budget_exhausted = False
        for tid in selected_turns:
            if budget_exhausted:
                break
            siblings = get_memories_by_turn_id(conn, tid)
            if not siblings:
                continue
            # 並び順: [user] → [assistant]/[claude]、各ロール内は rowid 順
            user_rows = [s for s in siblings if s["content"].startswith("[user")]
            other_rows = [s for s in siblings if not s["content"].startswith("[user")]
            ordered = user_rows + other_rows

            included: List[Dict[str, Any]] = []
            for idx, sib in enumerate(ordered):
                c_len = len(sib["content"])
                if total_pair_chars + c_len > pair_max_chars:
                    omitted_count = len(ordered) - idx
                    pairs_omitted[tid] = omitted_count
                    budget_exhausted = True
                    break
                total_pair_chars += c_len
                included.append(
                    {
                        "id": sib["id"],
                        "content": sib["content"],
                        "timestamp": sib["timestamp"],
                    }
                )
            if included:
                pairs[tid] = included

    # 出力用リスト整形
    cleaned_results: List[Dict[str, Any]] = []
    for it in final_results:
        cleaned_results.append(
            {
                "id": it["id"],
                "content": it["content"],
                "score": round(float(it["score"]), 4),
                "filter_score": round(float(it["filter_score"]), 4),
                "cos_sim": round(float(it["cos_sim"]), 4),
                "keyword_relevance": round(float(it["keyword_relevance"]), 4),
                "timestamp": it["timestamp"],
                "turn_id": it.get("turn_id"),
                "agent_name": it.get("agent_name"),
                "session_id": it.get("session_id"),
                "weak": bool(it.get("weak", False)),
            }
        )

    return {
        "results": cleaned_results,
        "pairs": pairs,
        "pairs_omitted": pairs_omitted,
    }


# --- レンダリング ---


def _fmt_saved(ts: Optional[str]) -> str:
    """UTC の ISO 8601 タイムスタンプをローカル時刻 'YYYY-MM-DD HH:MM (UTC±hhmm)' に変換する。"""
    if not ts:
        return "-"
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        local_dt = dt.astimezone()
        offset = local_dt.strftime("%z")  # +0900
        return f"{local_dt.strftime('%Y-%m-%d %H:%M')} (UTC{offset})"
    except Exception:
        return str(ts)


def _format_notice_lines(notices: Optional[Sequence[str]]) -> List[str]:
    if not notices:
        return []
    return [f"> ⚠️ N3MC notice: {msg}" for msg in notices if msg]


def render_placeholder(text: str, notices: Optional[Sequence[str]] = None) -> str:
    """結果のないときのプレースホルダー Markdown を生成する。"""
    lines = ["# Recalled Memory Context", ""]
    n_lines = _format_notice_lines(notices)
    if n_lines:
        lines.extend(n_lines)
        lines.append("")
    lines.append(text)
    return "\n".join(lines) + "\n"


def render_memory_context(
    query: str,
    data: Dict[str, Any],
    notices: Optional[Sequence[str]] = None,
    dedupe_pairs: bool = False,
) -> str:
    """hybrid_search の結果から '# Recalled Memory Context' Markdown を描画する。"""
    results: List[Dict[str, Any]] = data.get("results") or []
    pairs: Dict[str, List[Dict[str, Any]]] = data.get("pairs") or {}
    pairs_omitted: Dict[str, int] = data.get("pairs_omitted") or {}

    strong = [r for r in results if not r.get("weak")]
    weak = [r for r in results if r.get("weak")]

    lines: List[str] = ["# Recalled Memory Context"]
    if query:
        lines.append(f"Search query: {query}")
    lines.append("")

    n_lines = _format_notice_lines(notices)
    if n_lines:
        lines.extend(n_lines)
        lines.append("")

    if not strong and not weak:
        lines.append(NO_RESULTS)
        return "\n".join(lines) + "\n"

    idx = 0
    shown_id_to_num: Dict[str, int] = {}

    if strong:
        lines.append("## Top matches (use these to answer the question)")
        lines.append("")
        lines.append(
            "_If several versions of the same content appear, the one with the newest `saved` time is the current one._"
        )
        lines.append("")
        for r in strong:
            idx += 1
            shown_id_to_num[r["id"]] = idx
            agent = r.get("agent_name") or "-"
            turn_part = f" turn={r['turn_id']}" if r.get("turn_id") else ""
            lines.append(
                f"## [{idx}] score={float(r['score']):.4f} saved={_fmt_saved(r.get('timestamp'))} {agent}{turn_part}"
            )
            lines.append(r["content"])
            lines.append("")
    else:
        lines.append(NO_RESULTS)
        lines.append("")

    if weak:
        lines.append("## Possibly related (weak matches — may be unrelated)")
        lines.append("")
        for r in weak:
            idx += 1
            agent = r.get("agent_name") or "-"
            turn_part = f" turn={r['turn_id']}" if r.get("turn_id") else ""
            lines.append(
                f"## [{idx}] score={float(r['score']):.4f} saved={_fmt_saved(r.get('timestamp'))} {agent}{turn_part}"
            )
            lines.append(r["content"])
            lines.append("")

    # Q-A 往復セクション（pairs または pairs_omitted がある turn_id）
    pair_tids: List[str] = []
    for tid in pairs.keys():
        if tid not in pair_tids:
            pair_tids.append(tid)
    for tid in pairs_omitted.keys():
        if tid not in pair_tids:
            pair_tids.append(tid)

    if pair_tids:
        lines.append("## Previous matching Q-A exchanges (supplementary context)")
        lines.append("")
        for tid in pair_tids:
            siblings = pairs.get(tid) or []
            if siblings:
                saved_str = _fmt_saved(siblings[0].get("timestamp"))
                lines.append(f"### turn_id: {tid} saved={saved_str}")
            else:
                lines.append(f"### turn_id: {tid}")
            for sib in siblings:
                if dedupe_pairs and sib["id"] in shown_id_to_num:
                    lines.append(f"_(shown above as [{shown_id_to_num[sib['id']]}])_")
                else:
                    lines.append(sib["content"])
            omitted = pairs_omitted.get(tid, 0)
            if omitted > 0:
                lines.append(
                    f"_({omitted} more chunk(s) of this exchange omitted. Full text: "
                    f"`python -m n3memorycore_free_antigravity.n3memory --show-turn {tid}`)_"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
