"""Layer 3: FastAPI エンドポイントテスト（§7 test_api.py, 22 テスト）."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import get_connection, init_db, insert_memory


@pytest.fixture
def client(loaded_model):
    with TestClient(n3memory.app, base_url="http://127.0.0.1:18527") as c:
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
        r = client.post("/buffer", json={"content": "hello api"})
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "count": 1}

    def test_empty_content_skipped(self, client):
        r = client.post("/buffer", json={"content": "   "})
        assert r.status_code == 200
        assert r.json()["status"] == "skipped"

    def test_agent_name_saved(self, client):
        client.post("/buffer", json={"content": "tagged text", "agent_name": "antigravity"})
        lst = client.get("/list").json()
        assert lst["records"][0]["agent_name"] == "antigravity"

    def test_exact_dedup(self, client):
        r1 = client.post("/buffer", json={"content": "same line"})
        r2 = client.post("/buffer", json={"content": "same line"})
        assert r1.json()["status"] == "ok"
        assert r2.json()["status"] == "skipped"
        assert r2.json()["reason"] == "exact_duplicate"

    def test_code_block_purified(self, client):
        client.post("/buffer", json={"content": "Intro\n```python\nsecret_code()\n```\nOutro"})
        lst = client.get("/list").json()
        assert lst["records"][0]["content"] == "Intro\n[code omitted]\nOutro"


class TestSearch:
    def test_empty_db_search(self, client):
        r = client.post("/search", json={"query": "anything"})
        assert r.status_code == 200
        assert r.json()["results"] == []

    def test_save_then_search(self, client):
        client.post("/buffer", json={"content": "坂本龍馬は土佐藩出身の幕末の志士です。"})
        r = client.post("/search", json={"query": "坂本龍馬"})
        assert r.status_code == 200
        assert len(r.json()["results"]) >= 1
        assert "坂本龍馬" in r.json()["results"][0]["content"]

    def test_empty_query(self, client):
        r = client.post("/search", json={"query": ""})
        assert r.status_code == 200
        assert r.json()["results"] == []

    def test_score_returned(self, client):
        client.post("/buffer", json={"content": "Abraham Lincoln was the 16th president."})
        r = client.post("/search", json={"query": "Abraham Lincoln"})
        assert r.status_code == 200
        assert r.json()["results"][0]["score"] > 0


class TestRepair:
    def test_repair_runs(self, client):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        insert_memory(conn, "no-vec-1", "repair target", "2026-01-01T00:00:00+00:00", "own1", None)
        conn.close()
        r1 = client.post("/repair", json={})
        assert r1.status_code == 200
        assert r1.json()["count"] >= 1
        r2 = client.post("/repair", json={})
        assert r2.status_code == 200
        assert r2.json()["count"] == 0

    def test_count_excludes_unrepaired_records(self, client, monkeypatch):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        insert_memory(conn, "no-vec-2", "cannot embed", "2026-01-01T00:00:00+00:00", "own1", None)
        conn.close()
        # 初回の fts メタは埋めておく
        client.post("/repair", json={})
        conn = get_connection(n3memory.DB_PATH)
        insert_memory(conn, "no-vec-3", "cannot embed 2", "2026-01-01T00:00:01+00:00", "own1", None)
        conn.close()
        monkeypatch.setattr(n3memory, "embed_passage", lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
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
        r = client.get("/list")
        assert r.status_code == 200
        assert r.json()["total"] == 1


class TestDelete:
    def test_delete_returns_403(self, client):
        r = client.delete("/delete/some-id")
        assert r.status_code == 403

    def test_delete_nonexistent_also_403(self, client):
        r = client.delete("/delete/does-not-exist")
        assert r.status_code == 403

    def test_delete_detail_is_pro(self, client):
        r = client.delete("/delete/some-id")
        assert "pro" in r.json()["detail"].lower()


class TestGC:
    def test_gc_returns_403(self, client):
        assert client.post("/gc").status_code == 403

    def test_gc_detail_is_pro(self, client):
        assert "pro" in client.post("/gc").json()["detail"].lower()


class TestImport:
    def test_import_returns_403(self, client):
        assert client.post("/import").status_code == 403

    def test_import_with_data_returns_403(self, client):
        assert client.post("/import", json={"records": []}).status_code == 403

    def test_import_detail_is_pro(self, client):
        assert "pro" in client.post("/import").json()["detail"].lower()
