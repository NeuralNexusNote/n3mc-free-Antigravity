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
