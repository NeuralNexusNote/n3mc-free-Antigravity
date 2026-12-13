"""Layer 5: 往復重複抑止・同一 content 集約テスト（§7 test_pair_dedupe.py）."""

from __future__ import annotations

from n3memorycore_free_antigravity.core.processor import (
    _collapse_identical_content,
    render_memory_context,
)


def test_no_chunk_twice():
    data = {
        "results": [
            {
                "id": "r1",
                "content": "[user] データベースは PostgreSQL にする",
                "score": 0.85,
                "timestamp": "2026-11-22T06:58:00+00:00",
                "turn_id": "t1",
                "weak": False,
                "agent_name": "antigravity",
            }
        ],
        "pairs": {
            "t1": [
                {"id": "r1", "content": "[user] データベースは PostgreSQL にする", "timestamp": "2026-11-22T06:58:00+00:00"},
                {"id": "r2", "content": "[assistant] 了解しました。", "timestamp": "2026-11-22T06:58:01+00:00"},
            ]
        },
        "pairs_omitted": {},
    }
    md_dedup = render_memory_context("DB", data, dedupe_pairs=True)
    assert "_(shown above as [1])_" in md_dedup
    assert md_dedup.count("データベースは PostgreSQL にする") == 1
    assert "[assistant] 了解しました。" in md_dedup

    md_dup = render_memory_context("DB", data, dedupe_pairs=False)
    assert "_(shown above as [1])_" not in md_dup
    assert md_dup.count("データベースは PostgreSQL にする") == 2


def test_collapsing_identical_content():
    rows = [
        {
            "id": "old-id",
            "rowid": 1,
            "content": "same body",
            "timestamp": "2026-01-01T00:00:00+00:00",
            "turn_id": "t-old",
            "session_id": "s-old",
            "agent_name": "old-agent",
            "score": 0.9,
            "filter_score": 0.95,
            "cos_sim": 0.96,
            "keyword_relevance": 0.8,
        },
        {
            "id": "new-id",
            "rowid": 5,
            "content": "same body",
            "timestamp": "2026-02-01T00:00:00+00:00",
            "turn_id": "t-new",
            "session_id": "s-new",
            "agent_name": "antigravity",
            "score": 0.5,
            "filter_score": 0.6,
            "cos_sim": 0.7,
            "keyword_relevance": 0.2,
        },
    ]
    out = _collapse_identical_content(rows)
    assert len(out) == 1
    row = out[0]
    assert row["id"] == "new-id"
    assert row["turn_id"] == "t-new"
    assert row["session_id"] == "s-new"
    assert row["agent_name"] == "antigravity"
    assert row["rowid"] == 5
    assert row["score"] == 0.9
    assert row["filter_score"] == 0.95
    assert row["cos_sim"] == 0.96
    assert row["keyword_relevance"] == 0.8
