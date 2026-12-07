"""SQLite + sqlite-vec + FTS5 データベース層。"""

from __future__ import annotations

import os
import re
import sqlite3
import struct
from typing import Any, Dict, List, Optional, Sequence

import sqlite_vec

BUSY_TIMEOUT_SECONDS = 10
EMBED_DIM = 768
FTS_TEXT_RULES = "3"

_FTS_PUNCT_RE = re.compile(
    r'[「」『』【】（）()\[\]{}<>〈〉《》・、。,.!！?？;；:：\-―─…\'\"\u201c\u201d\u2018\u2019]'
)
_FTS_ROLE_PREFIX_RE = re.compile(r"^\[(?:user|claude|assistant)(?: \d+/\d+)?\] ?")
_FTS_MAX_TERMS = 40
_FTS_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CJK_CHAR_RE = re.compile(r"[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_CJK_RUN_RE = re.compile(r"[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_HIRAGANA_ONLY_RE = re.compile(r"^[\u3040-\u309f\u30fc]+$")
_EN_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "for", "on", "at", "by", "from", "with", "about", "as", "into",
        "or", "and", "but", "not", "no", "if", "so", "than", "then",
        "it", "its", "this", "that", "these", "those",
        "we", "our", "us", "you", "your", "they", "their", "them", "he", "she", "his", "her", "my", "me",
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
        "do", "does", "did", "have", "has", "had",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "any", "some", "all", "many", "much", "more", "most", "other", "else", "something",
        "get", "got", "use", "used", "using", "make", "made",
    }
)
_VEC_DIM_RE = re.compile(r"float\s*\[\s*(\d+)\s*\]", re.IGNORECASE)


def strip_fts_punctuation(text: str) -> str:
    """FTS 登録・検索用に句読点を除去し、空白を正規化する。"""
    cleaned = _FTS_PUNCT_RE.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def fts_index_text(content: str) -> str:
    """N3MC 自身の役割接頭辞と [code omitted] を除いた索引テキストを返す。"""
    return _FTS_ROLE_PREFIX_RE.sub("", content or "", count=1).replace("[code omitted]", " ")


def _build_fts_query(query: str) -> str:
    """FTS5 trigram MATCH クエリを構築する。"""
    terms: List[str] = []
    seen: set[str] = set()
    cleaned = _FTS_PUNCT_RE.sub(" ", _FTS_CTRL_RE.sub(" ", query or ""))
    words = cleaned.split()
    non_stop = [w for w in words if w.lower() not in _EN_STOPWORDS]
    target_words = non_stop if non_stop else words
    for word in target_words:
        if len(word) > 3 and _CJK_CHAR_RE.search(word):
            grams = [word[i : i + 3] for i in range(len(word) - 2)]
            grams = [g for g in grams if not _HIRAGANA_ONLY_RE.match(g)]
        elif len(word) >= 3:
            grams = [word]
        else:
            grams = []
        for g in grams:
            if g not in seen:
                seen.add(g)
                terms.append(g)
    terms = terms[:_FTS_MAX_TERMS]
    if not terms:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def bigram_text(text: str) -> str:
    """strip_fts_punctuation の後、CJK 連続部を 2 文字バイグラムに展開する。"""
    stripped = strip_fts_punctuation(text)
    if not stripped:
        return ""
    tokens: List[str] = []
    for word in stripped.split():
        pos = 0
        for m in _CJK_RUN_RE.finditer(word):
            if m.start() > pos:
                non_cjk = word[pos : m.start()]
                if non_cjk:
                    tokens.append(non_cjk)
            run = m.group(0)
            if len(run) >= 2:
                for i in range(len(run) - 1):
                    tokens.append(run[i : i + 2])
            else:
                tokens.append(run)
            pos = m.end()
        if pos < len(word):
            tail = word[pos:]
            if tail:
                tokens.append(tail)
    return " ".join(tokens)


def extract_bigram_tokens(query: str, max_terms: Optional[int] = _FTS_MAX_TERMS) -> List[str]:
    """クエリ（または索引文）からバイグラム検索用の語リストを抽出する。"""
    cleaned = _FTS_PUNCT_RE.sub(" ", _FTS_CTRL_RE.sub(" ", query or ""))
    raw_tokens: List[str] = []
    for word in cleaned.split():
        pos = 0
        for m in _CJK_RUN_RE.finditer(word):
            if m.start() > pos:
                non_cjk = word[pos : m.start()]
                if len(non_cjk) >= 2:
                    raw_tokens.append(non_cjk)
            run = m.group(0)
            if len(run) >= 2:
                for i in range(len(run) - 1):
                    raw_tokens.append(run[i : i + 2])
            else:
                raw_tokens.append(run)
            pos = m.end()
        if pos < len(word):
            tail = word[pos:]
            if len(tail) >= 2:
                raw_tokens.append(tail)

    # 重複除去（順序維持）
    deduped: List[str] = []
    seen: set[str] = set()
    for t in raw_tokens:
        if t not in seen:
            seen.add(t)
            deduped.append(t)

    # ひらがなだけの語と英語機能語は、他の語が残るなら捨てる
    filtered = [
        t
        for t in deduped
        if not _HIRAGANA_ONLY_RE.match(t) and t.lower() not in _EN_STOPWORDS
    ]
    if not filtered:
        filtered = [t for t in deduped if not _HIRAGANA_ONLY_RE.match(t)]
    chosen = filtered if filtered else deduped
    if max_terms is not None:
        return chosen[:max_terms]
    return chosen


def build_bigram_query(query: str) -> str:
    """CJK バイグラム FTS5 (unicode61) 用の MATCH クエリを構築する。"""
    terms = extract_bigram_tokens(query, max_terms=_FTS_MAX_TERMS)
    if not terms:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def serialize_vector(vec: Sequence[float]) -> bytes:
    """float リストを sqlite-vec 用の little-endian float32 バイト列に変換する。"""
    return struct.pack(f"<{len(vec)}f", *vec)


def deserialize_vector(blob: bytes) -> List[float]:
    """float32 バイト列を float リストへ復元する。"""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _load_vec_extension(conn: sqlite3.Connection) -> None:
    """sqlite-vec 拡張を冪等にロードする。"""
    try:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            try:
                conn.enable_load_extension(False)
            except Exception:
                pass
    except Exception as exc:
        msg = str(exc).lower()
        if "already" in msg or "duplicate" in msg:
            return
        raise RuntimeError(
            f"Failed to load sqlite-vec extension: {exc}. Recovery: pip install sqlite-vec"
        ) from exc


def get_connection(db_path: str) -> sqlite3.Connection:
    """剛性 PRAGMA と sqlite-vec 拡張を適用した SQLite 接続を返す。"""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=BUSY_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA synchronous = FULL;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA wal_autocheckpoint = 1000;")
        _load_vec_extension(conn)
    except Exception:
        conn.close()
        raise
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """スキーマ作成と冪等マイグレーションを実行する。"""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id         TEXT PRIMARY KEY,
            content    TEXT NOT NULL,
            timestamp  TEXT NOT NULL,
            owner_id   TEXT NOT NULL,
            local_id   TEXT,
            agent_name TEXT,
            session_id TEXT,
            turn_id    TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            tokenize='trigram'
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_bi USING fts5(
            content,
            tokenize='unicode61'
        )
        """
    )
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            embedding float[{EMBED_DIM}]
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()
    migrate_schema(conn)


def migrate_schema(conn: sqlite3.Connection) -> None:
    """既存 DB に対し不足カラム・インデックス・trigram FTS5・meta を冪等に追加する。"""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
    for col in ("local_id", "agent_name", "session_id", "turn_id"):
        if col not in cols:
            conn.execute(f"ALTER TABLE memories ADD COLUMN {col} TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_turn_id ON memories(turn_id)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_bi USING fts5(
            content,
            tokenize='unicode61'
        )
        """
    )

    # memories_fts のトークナイザー確認（porter unicode61 等なら trigram で再作成）
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts'"
    ).fetchone()
    if row and row["sql"]:
        sql_lower = row["sql"].lower()
        if "trigram" not in sql_lower:
            conn.execute("DROP TABLE memories_fts")
            conn.execute(
                """
                CREATE VIRTUAL TABLE memories_fts USING fts5(
                    content,
                    tokenize='trigram'
                )
                """
            )
            # 全レコードを再インデックス
            last_rowid = 0
            while True:
                batch = conn.execute(
                    "SELECT rowid, content FROM memories WHERE rowid > ? ORDER BY rowid LIMIT 200",
                    (last_rowid,),
                ).fetchall()
                if not batch:
                    break
                for rec in batch:
                    idx_txt = fts_index_text(rec["content"])
                    conn.execute(
                        "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                        (rec["rowid"], strip_fts_punctuation(idx_txt)),
                    )
                    last_rowid = rec["rowid"]
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    """meta テーブルからキーの値を取得する。なければ None。"""
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row is not None else None
    except sqlite3.OperationalError:
        return None


def set_meta(conn: sqlite3.Connection, key: str, value: str, commit: bool = True) -> None:
    """meta テーブルにキーと値を保存する。"""
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )
    if commit:
        conn.commit()


def delete_meta(conn: sqlite3.Connection, key: str, commit: bool = True) -> None:
    """meta テーブルからキーを削除する。"""
    conn.execute("DELETE FROM meta WHERE key = ?", (key,))
    if commit:
        conn.commit()


def vec_table_dim(conn: sqlite3.Connection) -> Optional[int]:
    """memories_vec の定義 SQL から float[N] の次元数を読み取る。"""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
    ).fetchone()
    if not row or not row["sql"]:
        return None
    m = _VEC_DIM_RE.search(row["sql"])
    return int(m.group(1)) if m else None


def get_vector(conn: sqlite3.Connection, rowid: int) -> Optional[List[float]]:
    """指定 rowid のベクトルを取得する。なければ None。"""
    row = conn.execute(
        "SELECT embedding FROM memories_vec WHERE rowid = ?", (rowid,)
    ).fetchone()
    if row is None or row["embedding"] is None:
        return None
    return deserialize_vector(row["embedding"])


def check_exact_duplicate(
    conn: sqlite3.Connection, content: str, turn_id: Optional[str] = None
) -> bool:
    """完全一致の重複レコードがあるかを判定する。"""
    if turn_id is not None:
        row = conn.execute(
            "SELECT 1 FROM memories WHERE content = ? AND turn_id = ? LIMIT 1",
            (content, turn_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT 1 FROM memories WHERE content = ? LIMIT 1",
            (content,),
        ).fetchone()
    return row is not None


def _insert_memory_impl(
    conn: sqlite3.Connection,
    record_id: str,
    content: str,
    timestamp: str,
    owner_id: str,
    embedding: Optional[Sequence[float]] = None,
    *,
    local_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO memories(id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (record_id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id),
    )
    rowid = cur.lastrowid
    assert rowid is not None
    idx_txt = fts_index_text(content)
    conn.execute(
        "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
        (rowid, strip_fts_punctuation(idx_txt)),
    )
    conn.execute(
        "INSERT INTO memories_fts_bi(rowid, content) VALUES (?, ?)",
        (rowid, bigram_text(idx_txt)),
    )
    if embedding is not None:
        conn.execute(
            "INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
            (rowid, serialize_vector(embedding)),
        )
    return int(rowid)


def insert_memory(
    conn: sqlite3.Connection,
    record_id: str,
    content: str,
    timestamp: str,
    owner_id: str,
    embedding: Optional[Sequence[float]] = None,
    *,
    local_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> int:
    """1 件のレコードを即時に物理保存（INSERT + COMMIT）し rowid を返す。"""
    try:
        rowid = _insert_memory_impl(
            conn,
            record_id,
            content,
            timestamp,
            owner_id,
            embedding=embedding,
            local_id=local_id,
            agent_name=agent_name,
            session_id=session_id,
            turn_id=turn_id,
        )
        conn.commit()
        return rowid
    except Exception:
        conn.rollback()
        raise


def insert_memory_once(
    conn: sqlite3.Connection,
    record_id: str,
    content: str,
    timestamp: str,
    owner_id: str,
    embedding: Optional[Sequence[float]] = None,
    *,
    local_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> Optional[int]:
    """BEGIN IMMEDIATE の中で重複を再確認してから 1 件保存する。重複なら None。"""
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        if check_exact_duplicate(conn, content, turn_id=turn_id):
            conn.rollback()
            return None
        rowid = _insert_memory_impl(
            conn,
            record_id,
            content,
            timestamp,
            owner_id,
            embedding=embedding,
            local_id=local_id,
            agent_name=agent_name,
            session_id=session_id,
            turn_id=turn_id,
        )
        conn.commit()
        return rowid
    except Exception:
        conn.rollback()
        raise


def delete_memory(conn: sqlite3.Connection, memory_id: str) -> bool:
    """指定 ID のレコードを 4 テーブルすべてから同一トランザクションで削除する。"""
    _load_vec_extension(conn)
    row = conn.execute("SELECT rowid FROM memories WHERE id = ?", (memory_id,)).fetchone()
    if row is None:
        return False
    rowid = row["rowid"]
    try:
        conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM memories_fts_bi WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM memories_vec WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM memories WHERE rowid = ?", (rowid,))
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def count_memories(conn: sqlite3.Connection) -> int:
    """memories テーブルの総件数を返す。"""
    row = conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
    return int(row["cnt"]) if row is not None else 0


def get_all_memories(
    conn: sqlite3.Connection,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """全レコードを rowid 昇順で返す（オプションで時間範囲フィルタ）。"""
    clauses: List[str] = []
    params: List[Any] = []
    if since is not None:
        clauses.append("timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("timestamp <= ?")
        params.append(until)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        f"""
        SELECT rowid, id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id
        FROM memories
        {where}
        ORDER BY rowid ASC
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def get_memories_by_turn_id(conn: sqlite3.Connection, turn_id: str) -> List[Dict[str, Any]]:
    """指定 turn_id のレコードを rowid 昇順で返す。"""
    rows = conn.execute(
        """
        SELECT rowid, id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id
        FROM memories
        WHERE turn_id = ?
        ORDER BY rowid ASC
        """,
        (turn_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def find_unindexed_memories(conn: sqlite3.Connection, limit: int = 200) -> List[Dict[str, Any]]:
    """memories_vec / memories_fts / memories_fts_bi のいずれかが欠けているレコードを返す。
    LEFT JOIN は vec0 で O(N) になるため NOT IN 副問い合わせを使用する（§5.2）。
    """
    rows = conn.execute(
        """
        SELECT m.rowid, m.id, m.content
        FROM memories AS m
        WHERE m.rowid NOT IN (SELECT rowid FROM memories_vec)
           OR m.rowid NOT IN (SELECT rowid FROM memories_fts)
           OR m.rowid NOT IN (SELECT rowid FROM memories_fts_bi)
        ORDER BY m.rowid ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def _search_vector_exact(
    conn: sqlite3.Connection,
    vec_bytes: bytes,
    k: int,
    since: Optional[str],
    until: Optional[str],
) -> List[Dict[str, Any]]:
    """rowid IN 付き KNN が使えない場合の全件距離計算フォールバック。"""
    clauses: List[str] = []
    params: List[Any] = [vec_bytes]
    if since is not None:
        clauses.append("m.timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("m.timestamp <= ?")
        params.append(until)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(k)
    rows = conn.execute(
        f"""
        SELECT m.rowid, m.id, m.content, m.timestamp, m.owner_id, m.local_id,
               m.agent_name, m.session_id, m.turn_id,
               vec_distance_l2(mv.embedding, ?) AS distance
        FROM memories_vec AS mv
        JOIN memories AS m ON m.rowid = mv.rowid
        {where}
        ORDER BY distance ASC
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def search_vector(
    conn: sqlite3.Connection,
    query_vec: Sequence[float],
    k: int = 20,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """sqlite-vec による KNN ベクトル検索（時間範囲指定時は 2 段階絞り込み）。"""
    if k <= 0:
        return []
    vec_bytes = serialize_vector(query_vec)

    if since is None and until is None:
        rows = conn.execute(
            """
            SELECT mv.rowid, mv.distance
            FROM memories_vec AS mv
            WHERE mv.embedding MATCH ? AND k = ?
            ORDER BY mv.distance ASC
            """,
            (vec_bytes, k),
        ).fetchall()
    else:
        clauses: List[str] = []
        sub_params: List[Any] = []
        if since is not None:
            clauses.append("timestamp >= ?")
            sub_params.append(since)
        if until is not None:
            clauses.append("timestamp <= ?")
            sub_params.append(until)
        where_sub = " AND ".join(clauses)
        try:
            rows = conn.execute(
                f"""
                SELECT rowid, distance
                FROM memories_vec
                WHERE embedding MATCH ? AND k = ?
                  AND rowid IN (SELECT rowid FROM memories WHERE {where_sub})
                ORDER BY distance ASC
                """,
                [vec_bytes, k, *sub_params],
            ).fetchall()
        except sqlite3.OperationalError:
            return _search_vector_exact(conn, vec_bytes, k, since, until)

    if not rows:
        return []
    dist_by_rowid = {int(r["rowid"]): float(r["distance"]) for r in rows}
    rowids = list(dist_by_rowid.keys())
    placeholders = ",".join("?" for _ in rowids)
    mem_rows = conn.execute(
        f"""
        SELECT rowid, id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id
        FROM memories
        WHERE rowid IN ({placeholders})
        """,
        rowids,
    ).fetchall()
    results: List[Dict[str, Any]] = []
    for r in mem_rows:
        d = dict(r)
        d["distance"] = dist_by_rowid[int(r["rowid"])]
        results.append(d)
    results.sort(key=lambda x: x["distance"])
    return results


def _search_fts_table(
    conn: sqlite3.Connection,
    table: str,
    fts_query: str,
    limit: int,
    since: Optional[str],
    until: Optional[str],
) -> List[Dict[str, Any]]:
    if not fts_query or limit <= 0:
        return []
    clauses = [f"{table} MATCH ?"]
    params: List[Any] = [fts_query]
    if since is not None:
        clauses.append("m.timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("m.timestamp <= ?")
        params.append(until)
    params.append(limit)
    rows = conn.execute(
        f"""
        SELECT m.rowid, m.id, m.content, m.timestamp, m.owner_id, m.local_id,
               m.agent_name, m.session_id, m.turn_id,
               bm25({table}) AS bm25
        FROM {table}
        JOIN memories AS m ON m.rowid = {table}.rowid
        WHERE {' AND '.join(clauses)}
        ORDER BY bm25 ASC
        LIMIT ?
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 20,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """FTS5 trigram テーブルでキーワード検索を行う。"""
    fts_query = _build_fts_query(query)
    return _search_fts_table(conn, "memories_fts", fts_query, limit, since, until)


def search_fts_bigram(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 20,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """CJK バイグラム FTS5 (memories_fts_bi) テーブルでキーワード検索を行う。"""
    bi_query = build_bigram_query(query)
    return _search_fts_table(conn, "memories_fts_bi", bi_query, limit, since, until)
