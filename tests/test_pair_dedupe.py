"""Layer 5: 往復の重複省略・同一 content 集約のテスト（モデル不要）。"""

from __future__ import annotations

from n3memorycore_free_antigravity.core.processor import (
    _collapse_identical_content,
    render_memory_context,
)


def test_pair_dedupe_enabled_and_disabled():
    data = {
        "results": [
            {
                "id": "rec-1",
                "content": "[user] 質問です",
                "score": 0.91,
                "timestamp": "2026-11-13T01:00:00+00:00",
                "turn_id": "turn-1",
                "agent_name": "antigravity",
                "weak": False,
            }
        ],
        "pairs": {
            "turn-1": [
                {"id": "rec-1", "content": "[user] 質問です", "timestamp": "2026-11-13T01:00:00+00:00"},
                {"id": "rec-2", "content": "[assistant] 回答です", "timestamp": "2026-11-13T01:00:05+00:00"},
            ]
        },
        "pairs_omitted": {},
    }

    md_dedup = render_memory_context("質問", data, dedupe_pairs=True)
    assert "_(shown above as [1])_" in md_dedup
    assert "[assistant] 回答です" in md_dedup
    assert md_dedup.count("[user] 質問です") == 1

    md_full = render_memory_context("質問", data, dedupe_pairs=False)
    assert "_(shown above as [1])_" not in md_full
    assert md_full.count("[user] 質問です") == 2


def test_collapse_identical_content_preserves_rank_and_takes_newest_metadata():
    older_top = {
        "id": "id-old",
        "rowid": 1,
        "content": "同じ内容のテキスト",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "turn_id": "turn-old",
        "session_id": "sess-old",
        "agent_name": "claude-code",
        "score": 0.95,
        "filter_score": 0.96,
        "cos_sim": 0.98,
        "keyword_relevance": 0.91,
    }
    newer_lower = {
        "id": "id-new",
        "rowid": 9,
        "content": "同じ内容のテキスト",
        "timestamp": "2026-06-01T00:00:00+00:00",
        "turn_id": "turn-new",
        "session_id": "sess-new",
        "agent_name": "antigravity",
        "score": 0.60,
        "filter_score": 0.70,
        "cos_sim": 0.80,
        "keyword_relevance": 0.40,
    }
    collapsed = _collapse_identical_content([older_top, newer_lower])
    assert len(collapsed) == 1
    row = collapsed[0]
    # 順位の値は上の位置のまま
    assert row["score"] == 0.95
    assert row["filter_score"] == 0.96
    assert row["cos_sim"] == 0.98
    assert row["keyword_relevance"] == 0.91
    # それ以外は新しい記録から
    assert row["id"] == "id-new"
    assert row["rowid"] == 9
    assert row["turn_id"] == "turn-new"
    assert row["session_id"] == "sess-new"
    assert row["agent_name"] == "antigravity"
