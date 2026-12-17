"""同じ文の質問の、答えのある往復(手順 4b)。後日の聞き返しで保存済みの答えを失わず、
検索の問いと同じ文の質問で聞き返しだけの往復は、回答の根拠にしない。"""
import math

import pytest

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core import database as db
from n3memorycore_free_antigravity.core import processor

Q = "青空展示の整理番号は？"


def _vec(c: float, axis: int = 1) -> list[float]:
    v = [0.0] * db.EMBED_DIM
    v[0] = c
    v[axis] = math.sqrt(max(0.0, 1.0 - c * c))
    return v


def _cfg(**kw):
    c = dict(n3memory.DEFAULT_CONFIG, vector_min_cos=0.0, min_score=0.0, relative_min_score_ratio=0.0)
    c.update(kw)
    return c


def _exchange(conn, turn, q, a, day, chunks=None, axis=2):
    db.insert_memory(conn, "u-" + turn, "[user] " + q, f"2026-12-1{day}T10:00:00+00:00", "own1",
                     _vec(1.0 if q == Q else 0.3, axis + 50), session_id="s-" + turn, turn_id=turn)
    for k, c in enumerate(chunks or ([] if a is None else ["[claude] " + a])):
        db.insert_memory(conn, f"r{k}-" + turn, c, f"2026-12-1{day}T10:00:0{k + 1}+00:00", "own1",
                         _vec(0.5, axis + k), session_id="s-" + turn, turn_id=turn)


@pytest.fixture
def qvec(monkeypatch):
    monkeypatch.setattr(processor, "embed_query", lambda q: _vec(1.0))


def _normal(r):
    return [x for x in r["results"] if not x.get("weak")]


def _turns(r):
    return list(dict.fromkeys(x.get("turn_id") for x in _normal(r)))


@pytest.mark.parametrize("reply,tier", [
    ("45", 1), ("Friday", 1), ("120名です。ほかに確認しますか？", 2), ("120名です\nほかに確認しますか？", 2),
    ("1. 本館ですか？", 2), ("確認します。どのホールですか？", 2), ("どこの\nホールですか？", 2),
    ("どの件ですか？", 3), ("本館ですか？\n別館ですか？", 3), ("1.5倍ですか？", 3), ("", 3), (None, 3),
    ("本館ですか？」", 3), ("本当ですか?!", 3), ("「どこ？」と聞かれました。", 1), ("Which one do you mean?", 3),
])
def test_reply_tier(reply, tier):
    assert processor.reply_tier(reply) == tier


def test_counter_question_does_not_hide_the_stored_answer(db_conn, qvec):
    _exchange(db_conn, "g", Q, "45", 1)
    _exchange(db_conn, "f", Q, "どの件ですか？", 6, axis=4)
    r = processor.hybrid_search(db_conn, Q, _cfg())
    q_rows = [x for x in _normal(r) if x["content"] == "[user] " + Q]
    assert q_rows and q_rows[0]["turn_id"] == "g"
    assert "f" not in _turns(r) and "f" not in r["pairs"]
    assert "[claude] 45" in [x["content"] for x in r["pairs"]["g"]]


def test_newer_answer_wins_over_older_answer(db_conn, qvec):
    _exchange(db_conn, "g", Q, "45", 1)
    _exchange(db_conn, "h", Q, "46", 2, axis=4)
    _exchange(db_conn, "f", Q, "どの件ですか？", 3, axis=6)
    r = processor.hybrid_search(db_conn, Q, _cfg())
    assert [x for x in _normal(r) if x["content"] == "[user] " + Q][0]["turn_id"] == "h"


def test_only_counter_questions_are_no_basis(db_conn, qvec):
    _exchange(db_conn, "f", Q, "どの件ですか？", 1)
    _exchange(db_conn, "n", Q, None, 2, axis=4)
    r = processor.hybrid_search(db_conn, Q, _cfg())
    assert "f" not in _turns(r) and "n" not in _turns(r)
    assert "f" not in r["pairs"] and "n" not in r["pairs"]


def test_identical_non_question_still_collapses_to_newest():
    rows = [{"id": "a", "content": "[user] お願いします", "timestamp": "1", "turn_id": "a", "score": 1.0},
            {"id": "b", "content": "[user] お願いします", "timestamp": "2", "turn_id": "b", "score": 0.5}]
    assert processor._collapse_identical_content(rows)[0]["id"] == "b"


def test_split_reply_is_judged_by_its_end(db_conn):
    _exchange(db_conn, "s", Q, None, 1, chunks=["[claude 1/2] どの件ですか？", "[claude 2/2] 45番です。"])
    assert processor._reply_tiers(db_conn, ["s"]) == {"s": 1}
    assert processor._reply_tiers(db_conn, ["s"], since="2026-12-11T10:00:02+00:00") == {"s": 1}
    assert processor._reply_tiers(db_conn, ["s"], until="2026-12-11T10:00:01+00:00") == {"s": 3}
