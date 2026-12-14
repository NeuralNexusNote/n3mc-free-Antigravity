"""N3MemoryCore Free for Antigravity の SQLite + sqlite-vec + FTS5 DB 層."""

from __future__ import annotations

import os
import re
import sqlite3
import struct
from typing import Any

BUSY_TIMEOUT_SECONDS = 10
EMBED_DIM = 768
FTS_TEXT_RULES = "3"
_FTS_MAX_TERMS = 40

_FTS_PUNCT_RE = re.compile(
    r'[「」『』【】（）()\[\]{}<>〈〉《》・、。,.!！?？;；:：\-―─…\'\"“”‘’]'
)
_FTS_ROLE_PREFIX_RE = re.compile(r"^\[(?:user|claude|assistant)(?: \d+/\d+)?\] ?")
_FTS_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CJK_CHAR_RE = re.compile(r"[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_CJK_RUN_RE = re.compile(r"[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_HIRAGANA_ONLY_RE = re.compile(r"^[\u3040-\u309fー]+$")

_EN_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "both", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "each", "for", "from", "get", "got",
        "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "just", "know", "let", "may", "me", "might", "more",
        "most", "much", "must", "my", "need", "no", "not", "now", "of", "on", "once", "only",
        "onto", "or", "other", "our", "ours", "out", "over", "please", "same", "shall", "she",
        "should", "so", "some", "such", "tell", "than", "that", "the", "their", "theirs", "them",
        "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
        "up", "upon", "use", "used", "using", "very", "want", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "whose", "why", "will", "with", "within",
        "without", "would", "yes", "yet", "you", "your", "yours",
    }
)

_JA_FTS_NOISE_GRAMS = frozenset(
    {
        "教えて", "おしえ", "しえて", "知りた", "りたい", "につい", "ついて",
        "ですか", "ますか", "ました", "しょう", "ょうか", "は何で", "は何番",
        "は何日", "は何時", "は何度", "はどこ", "はいつ", "は誰で", "はいく",
        "教えてく", "知ってい",
    }
)


def strip_fts_punctuation(text: str) -> str:
    """FTS5 用の句読点・記号除去を行う."""
    cleaned = _FTS_PUNCT_RE.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def fts_index_text(content: str) -> str:
    """N3MC が付与した役割接頭辞と [code omitted] を除いた索引対象テキストを返す."""
    return _FTS_ROLE_PREFIX_RE.sub("", content or "", count=1).replace("[code omitted]", " ")


def bigram_text(text: str) -> str:
    """CJK 連続文字列を 2 文字バイグラムへ展開し、非 CJK 語はそのまま残す."""
    cleaned = strip_fts_punctuation(text)
    if not cleaned:
        return ""
    tokens: list[str] = []
    for word in cleaned.split():
        pos = 0
        for m in _CJK_RUN_RE.finditer(word):
            if m.start() > pos:
                tokens.append(word[pos : m.start()])
            run = m.group(0)
            if len(run) >= 2:
                for i in range(len(run) - 1):
                    tokens.append(run[i : i + 2])
            else:
                tokens.append(run)
            pos = m.end()
        if pos < len(word):
            tokens.append(word[pos:])
    return " ".join(tokens)


def fts_query_terms(query: str, stopwords: bool = False) -> list[str]:
    """trigram FTS5 クエリ用の語リストを返す."""
    terms: list[str] = []
    seen: set[str] = set()
    cleaned = _FTS_PUNCT_RE.sub(" ", _FTS_CTRL_RE.sub(" ", query or ""))
    for word in cleaned.split():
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
    if stopwords and terms:
        filtered = [
            t
            for t in terms
            if t.lower() not in _EN_FTS_STOPWORDS and t not in _JA_FTS_NOISE_GRAMS
        ]
        if filtered:
            terms = filtered
    return terms[:_FTS_MAX_TERMS]


def _build_fts_query(query: str, stopwords: bool = False) -> str:
    """trigram FTS5 用の MATCH クエリを構築する（各語を引用符で囲み OR 結合）."""
    terms = fts_query_terms(query, stopwords=stopwords)
    if not terms:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def bigram_query_terms(query: str, stopwords: bool = False) -> list[str]:
    """CJK バイグラム FTS5 クエリ用の語リストを返す."""
    cleaned = _FTS_PUNCT_RE.sub(" ", _FTS_CTRL_RE.sub(" ", query or ""))
    raw_tokens: list[str] = []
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
            non_cjk = word[pos:]
            if len(non_cjk) >= 2:
                raw_tokens.append(non_cjk)

    non_hira = [t for t in raw_tokens if not _HIRAGANA_ONLY_RE.match(t)]
    chosen = non_hira if non_hira else raw_tokens
    terms: list[str] = []
    seen: set[str] = set()
    for t in chosen:
        if t not in seen:
            seen.add(t)
            terms.append(t)
    if stopwords and terms:
        filtered = [t for t in terms if t.lower() not in _EN_FTS_STOPWORDS]
        if filtered:
            terms = filtered
    return terms[:_FTS_MAX_TERMS]


def build_bigram_query(query: str, stopwords: bool = False) -> str:
    """CJK バイグラム FTS5 用の MATCH クエリを構築する."""
    terms = bigram_query_terms(query, stopwords=stopwords)
    if not terms:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def serialize_vector(vec: Any) -> bytes:
    """浮動小数点ベクトルを little-endian float32 バイナリへ変換する."""
    vals = [float(x) for x in vec]
    return struct.pack(f"<{len(vals)}f", *vals)


def deserialize_vector(blob: bytes) -> list[float]:
    """little-endian float32 バイナリを浮動小数点リストへ復元する."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _load_vec_extension(conn: sqlite3.Connection) -> None:
    """sqlite-vec 拡張を冪等にロードする."""
    try:
        import sqlite_vec  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"sqlite-vec is not installed ({exc}). Recovery: pip install sqlite-vec"
        ) from exc
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).lower()
        if "already" in msg or "duplicate" in msg:
            return
        raise RuntimeError(
            f"Failed to load sqlite-vec extension ({exc}). Recovery: pip install sqlite-vec"
        ) from exc
    finally:
        try:
            conn.enable_load_extension(False)
        except Exception:  # noqa: BLE001
            pass


def get_connection(db_path: str) -> sqlite3.Connection:
    """SQLite 接続を開き、剛性 PRAGMA と sqlite-vec 拡張を設定する."""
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
    """テーブル・仮想テーブル・インデックスを初期化し、スキーマ移行を実行する."""
    _load_vec_extension(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id          TEXT PRIMARY KEY,
            content     TEXT NOT NULL,
            timestamp   TEXT NOT NULL,
            owner_id    TEXT NOT NULL,
            local_id    TEXT,
            agent_name  TEXT,
            session_id  TEXT,
            turn_id     TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            tokenize='trigram'
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_bi USING fts5(
            content,
            tokenize='unicode61'
        );
        """
    )
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            embedding float[{EMBED_DIM}]
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.commit()
    migrate_schema(conn)


def migrate_schema(conn: sqlite3.Connection) -> None:
    """欠損カラム・インデックスの追加と旧 FTS5 トークナイザからの移行を冪等に行う."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
    for col in ("local_id", "agent_name", "session_id", "turn_id"):
        if col not in cols:
            conn.execute(f"ALTER TABLE memories ADD COLUMN {col} TEXT;")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_turn_id ON memories(turn_id);")

    # 旧 porter unicode61 の FTS5 を trigram へ移行
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts'"
    ).fetchone()
    if row and row[0] and "porter" in row[0].lower():
        conn.execute("DROP TABLE memories_fts;")
        conn.execute(
            "CREATE VIRTUAL TABLE memories_fts USING fts5(content, tokenize='trigram');"
        )
        all_rows = conn.execute("SELECT rowid, content FROM memories ORDER BY rowid").fetchall()
        for r in all_rows:
            conn.execute(
                "INSERT INTO memories_fts(rowid, content) VALUES (?, ?)",
                (r[0], strip_fts_punctuation(fts_index_text(r[1]))),
            )
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    """meta テーブルから値を取得する."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row is not None else None


def set_meta(conn: sqlite3.Connection, key: str, value: str, commit: bool = True) -> None:
    """meta テーブルへ値を書き込む."""
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
        (key, str(value)),
    )
    if commit:
        conn.commit()


def delete_meta(conn: sqlite3.Connection, key: str, commit: bool = True) -> None:
    """meta テーブルからキーを削除する."""
    conn.execute("DELETE FROM meta WHERE key = ?", (key,))
    if commit:
        conn.commit()


def vec_table_dim(conn: sqlite3.Connection) -> int | None:
    """memories_vec の定義 SQL から float[N] の次元 N を読み取る."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'memories_vec'"
    ).fetchone()
    if not row or not row[0]:
        return None
    m = re.search(r"float\[(\d+)\]", str(row[0]), re.IGNORECASE)
    return int(m.group(1)) if m else None


def check_exact_duplicate(
    conn: sqlite3.Connection,
    content: str,
    turn_id: str | None = None,
) -> bool:
    """完全一致の重複レコードが存在するか調べる（turn_id 指定時は同一 turn_id 内のみ）."""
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


def _insert_memory_body(
    conn: sqlite3.Connection,
    record_id: str,
    content: str,
    timestamp: str,
    owner_id: str,
    embedding: Any = None,
    *,
    local_id: str | None = None,
    agent_name: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO memories (id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (record_id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id),
    )
    rowid = int(cur.lastrowid)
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
        blob = embedding if isinstance(embedding, (bytes, bytearray)) else serialize_vector(embedding)
        conn.execute(
            "INSERT INTO memories_vec(rowid, embedding) VALUES (?, ?)",
            (rowid, blob),
        )
    return rowid


def insert_memory(
    conn: sqlite3.Connection,
    record_id: str,
    content: str,
    timestamp: str,
    owner_id: str,
    embedding: Any = None,
    *,
    local_id: str | None = None,
    agent_name: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> int:
    """1 件の記憶を即時物理保存（INSERT + COMMIT）し、rowid を返す."""
    try:
        rowid = _insert_memory_body(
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
    embedding: Any = None,
    *,
    local_id: str | None = None,
    agent_name: str | None = None,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> int | None:
    """BEGIN IMMEDIATE 内で完全一致重複を再確認してから保存する. 重複時は None."""
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        if check_exact_duplicate(conn, content, turn_id=turn_id):
            conn.rollback()
            return None
        rowid = _insert_memory_body(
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


def delete_memory(conn: sqlite3.Connection, record_id: str) -> bool:
    """4 テーブル（memories, memories_fts, memories_fts_bi, memories_vec）からトランザクション削除する."""
    _load_vec_extension(conn)
    row = conn.execute("SELECT rowid FROM memories WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        return False
    rowid = int(row[0])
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
    """memories テーブルの総件数を返す."""
    row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
    return int(row[0]) if row else 0


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def get_all_memories(
    conn: sqlite3.Connection,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """全レコードを rowid 昇順で取得する（任意で since/until フィルタ）."""
    clauses: list[str] = []
    params: list[Any] = []
    if since is not None:
        clauses.append("timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("timestamp <= ?")
        params.append(until)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"""
        SELECT rowid, id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id
          FROM memories{where}
         ORDER BY rowid ASC
        """,
        params,
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_memories_by_turn_id(
    conn: sqlite3.Connection,
    turn_id: str,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """同一 turn_id のレコードを [user] → [assistant]/[claude] 順（各役割内 rowid 昇順）で返す."""
    clauses = ["turn_id = ?"]
    params: list[Any] = [turn_id]
    if since is not None:
        clauses.append("timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("timestamp <= ?")
        params.append(until)
    where = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT rowid, id, content, timestamp, owner_id, local_id, agent_name, session_id, turn_id
          FROM memories
         WHERE {where}
         ORDER BY rowid ASC
        """,
        params,
    ).fetchall()
    items = [_row_to_dict(r) for r in rows]
    users = [r for r in items if str(r.get("content", "")).startswith("[user")]
    others = [r for r in items if not str(r.get("content", "")).startswith("[user")]
    return users + others


def get_vector(conn: sqlite3.Connection, rowid: int) -> list[float] | None:
    """memories_vec から指定 rowid の保存済みベクトルを返す."""
    row = conn.execute(
        "SELECT embedding FROM memories_vec WHERE rowid = ?",
        (rowid,),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return deserialize_vector(bytes(row[0]))


def find_unindexed_memories(conn: sqlite3.Connection, limit: int = 200) -> list[dict[str, Any]]:
    """vec / fts / fts_bi のいずれかに欠けているレコードを NOT IN サブクエリで検出する."""
    rows = conn.execute(
        """
        SELECT m.rowid, m.id, m.content
          FROM memories m
         WHERE m.rowid NOT IN (SELECT rowid FROM memories_vec)
            OR m.rowid NOT IN (SELECT rowid FROM memories_fts)
            OR m.rowid NOT IN (SELECT rowid FROM memories_fts_bi)
         ORDER BY m.rowid ASC
         LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [{"rowid": int(r[0]), "id": r[1], "content": r[2]} for r in rows]


def _search_vector_exact(
    conn: sqlite3.Connection,
    query_blob: bytes,
    limit: int,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """rowid IN KNN が使えない環境向けの厳密距離計算フォールバック."""
    clauses: list[str] = []
    params: list[Any] = [query_blob]
    if since is not None:
        clauses.append("m.timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("m.timestamp <= ?")
        params.append(until)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)
    rows = conn.execute(
        f"""
        SELECT m.rowid, m.id, m.content, m.timestamp, m.owner_id, m.local_id,
               m.agent_name, m.session_id, m.turn_id,
               vec_distance_l2(mv.embedding, ?) AS distance
          FROM memories m
          JOIN memories_vec mv ON mv.rowid = m.rowid
          {where}
         ORDER BY distance ASC
         LIMIT ?
        """,
        params,
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def search_vector(
    conn: sqlite3.Connection,
    query_vec: Any,
    limit: int = 60,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    """sqlite-vec KNN 検索を実行する（since/until 指定時は対象 rowid 内のみで KNN）."""
    if count_memories(conn) == 0:
        return []
    query_blob = (
        query_vec if isinstance(query_vec, (bytes, bytearray)) else serialize_vector(query_vec)
    )
    k = max(1, min(int(limit), 4096))

    if since is not None or until is not None:
        clauses: list[str] = []
        sub_params: list[Any] = []
        if since is not None:
            clauses.append("timestamp >= ?")
            sub_params.append(since)
        if until is not None:
            clauses.append("timestamp <= ?")
            sub_params.append(until)
        where = " AND ".join(clauses)
        try:
            knn_rows = conn.execute(
                f"""
                SELECT rowid, distance
                  FROM memories_vec
                 WHERE embedding MATCH ?
                   AND k = ?
                   AND rowid IN (SELECT rowid FROM memories WHERE {where})
                """,
                [query_blob, k, *sub_params],
            ).fetchall()
        except sqlite3.OperationalError:
            return _search_vector_exact(conn, query_blob, k, since=since, until=until)
    else:
        knn_rows = conn.execute(
            """
            SELECT rowid, distance
              FROM memories_vec
             WHERE embedding MATCH ?
               AND k = ?
            """,
            (query_blob, k),
        ).fetchall()

    if not knn_rows:
        return []
    dist_by_rowid = {int(r[0]): float(r[1]) for r in knn_rows}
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
    results: list[dict[str, Any]] = []
    for r in mem_rows:
        d = _row_to_dict(r)
        d["distance"] = dist_by_rowid[int(d["rowid"])]
        results.append(d)
    results.sort(key=lambda x: x["distance"])
    return results


def _search_fts_table(
    conn: sqlite3.Connection,
    table_name: str,
    match_query: str,
    limit: int = 60,
    since: str | None = None,
    until: str | None = None,
) -> list[dict[str, Any]]:
    if not match_query:
        return []
    clauses = [f"{table_name} MATCH ?"]
    params: list[Any] = [match_query]
    if since is not None:
        clauses.append("m.timestamp >= ?")
        params.append(since)
    if until is not None:
        clauses.append("m.timestamp <= ?")
        params.append(until)
    params.append(limit)
    where = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT m.rowid, m.id, m.content, m.timestamp, m.owner_id, m.local_id,
               m.agent_name, m.session_id, m.turn_id,
               bm25({table_name}) AS bm25
          FROM {table_name}
          JOIN memories m ON m.rowid = {table_name}.rowid
         WHERE {where}
         ORDER BY bm25 ASC
         LIMIT ?
        """,
        params,
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 60,
    since: str | None = None,
    until: str | None = None,
    stopwords: bool = False,
) -> list[dict[str, Any]]:
    """trigram FTS5 テーブルを検索する."""
    match_q = _build_fts_query(query, stopwords=stopwords)
    return _search_fts_table(conn, "memories_fts", match_q, limit=limit, since=since, until=until)


def search_fts_bigram(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 60,
    since: str | None = None,
    until: str | None = None,
    stopwords: bool = False,
) -> list[dict[str, Any]]:
    """CJK バイグラム FTS5 テーブルを検索する."""
    match_q = build_bigram_query(query, stopwords=stopwords)
    return _search_fts_table(
        conn, "memories_fts_bi", match_q, limit=limit, since=since, until=until
    )
