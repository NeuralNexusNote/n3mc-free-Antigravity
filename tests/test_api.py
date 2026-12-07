"""Layer 3: FastAPI エンドポイントテスト（TestClient + 実モデル）。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import get_connection, init_db, insert_memory
from uuid_extensions import uuid7


@pytest.fixture
def client(loaded_model, monkeypatch):
    monkeypatch.setattr(n3memory, "_ALLOW_TESTSERVER_HOST", True)
    with TestClient(n3memory.app) as c:
        yield c


class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "root" in body and "code_version" in body and "pid" in body


class TestBuffer:
    def test_save_content(self, client):
        r = client.post("/buffer", json={"content": "坂本龍馬は土佐藩出身の志士です。"})
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "count": 1}

    def test_empty_content_skipped(self, client):
        r = client.post("/buffer", json={"content": "   "})
        assert r.status_code == 200
        assert r.json()["status"] == "skipped"
        assert r.json()["reason"] == "empty"

    def test_agent_name_saved(self, client):
        r = client.post("/buffer", json={"content": "agent tag check", "agent_name": "antigravity"})
        assert r.status_code == 200
        lst = client.get("/list").json()
        assert lst["records"][-1]["agent_name"] == "antigravity"

    def test_exact_dedup(self, client):
        r1 = client.post("/buffer", json={"content": "duplicate line", "turn_id": "t-dup"})
        r2 = client.post("/buffer", json={"content": "duplicate line", "turn_id": "t-dup"})
        assert r1.json()["status"] == "ok"
        assert r2.json()["status"] == "skipped"
        assert r2.json()["reason"] == "exact_duplicate"

    def test_code_block_purified(self, client):
        r = client.post("/buffer", json={"content": "説明:\n```python\nx = 1\n```\n以上"})
        assert r.status_code == 200
        lst = client.get("/list").json()
        assert "[code omitted]" in lst["records"][-1]["content"]
        assert "x = 1" not in lst["records"][-1]["content"]


class TestSearch:
    def test_empty_db_search(self, client):
        r = client.post("/search", json={"query": "何か探す"})
        assert r.status_code == 200
        assert r.json()["results"] == []

    def test_save_then_search(self, client):
        client.post("/buffer", json={"content": "ソラニアは雲の上に浮かぶ架空の浮遊都市です。"})
        r = client.post("/search", json={"query": "ソラニア 浮遊都市"})
        assert r.status_code == 200
        res = r.json()["results"]
        assert len(res) >= 1
        assert "ソラニア" in res[0]["content"]

    def test_empty_query(self, client):
        r = client.post("/search", json={"query": "   "})
        assert r.status_code == 200
        assert r.json() == {"results": [], "pairs": {}, "pairs_omitted": {}}

    def test_score_returned(self, client):
        client.post("/buffer", json={"content": "Abraham Lincoln was the 16th president."})
        r = client.post("/search", json={"query": "Abraham Lincoln"})
        assert r.status_code == 200
        assert r.json()["results"][0]["score"] > 0.0


class TestRepair:
    def test_repair_runs(self, client):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        insert_memory(conn, str(uuid7()), "unindexed record", "2026-01-01T00:00:00+00:00", "o1", None)
        conn.close()

        r1 = client.post("/repair", json={})
        assert r1.status_code == 200
        assert r1.json()["count"] >= 1

        r2 = client.post("/repair", json={})
        assert r2.status_code == 200
        assert r2.json()["count"] == 0

    def test_count_excludes_unrepaired_records(self, client, monkeypatch):
        # 初回のメタ書き込みを済ませる
        client.post("/repair", json={})
        conn = get_connection(n3memory.DB_PATH)
        insert_memory(conn, str(uuid7()), "cannot embed me", "2026-01-01T00:00:00+00:00", "o1", None)
        conn.close()

        def _fail_embed(text):
            raise RuntimeError("model unavailable")

        monkeypatch.setattr(n3memory, "embed_passage", _fail_embed)
        r = client.post("/repair", json={})
        assert r.status_code == 200
        assert r.json()["count"] == 0


class TestList:
    def test_list_returns_records(self, client):
        r = client.get("/list")
        assert r.status_code == 200
        assert r.json() == {"records": [], "total": 0}

    def test_list_after_save(self, client):
        client.post("/buffer", json={"content": "item one"})
        client.post("/buffer", json={"content": "item two"})
        r = client.get("/list")
        assert r.status_code == 200
        assert r.json()["total"] == 2


class TestDelete:
    def test_delete_returns_403(self, client):
        r = client.delete("/delete/some-id")
        assert r.status_code == 403

    def test_delete_nonexistent_also_403(self, client):
        r = client.delete("/delete/does-not-exist")
        assert r.status_code == 403

    def test_delete_detail_is_pro(self, client):
        r = client.delete("/delete/some-id")
        assert r.json()["detail"] == "Pro feature"


class TestGC:
    def test_gc_returns_403(self, client):
        assert client.post("/gc").status_code == 403

    def test_gc_detail_is_pro(self, client):
        assert client.post("/gc").json()["detail"] == "Pro feature"


class TestImport:
    def test_import_returns_403(self, client):
        assert client.post("/import").status_code == 403

    def test_import_with_data_returns_403(self, client):
        assert client.post("/import", json={"records": [{"content": "x"}]}).status_code == 403

    def test_import_detail_is_pro(self, client):
        assert client.post("/import").json()["detail"] == "Pro feature"
