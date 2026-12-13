"""接続モード（同じ PC の他 N3MC サーバー共有）のテスト（§7 test_connected_mode.py）."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from n3memorycore_free_antigravity import n3memory
from n3memorycore_free_antigravity.core.database import count_memories, get_connection, init_db


def _write_cfg(data: dict[str, Any]) -> None:
    Path(n3memory.CONFIG_FILE).write_text(json.dumps(data), encoding="utf-8")


class TestConnectConfig:
    def test_default_is_standalone(self):
        cfg = n3memory._load_config()
        mode, port, root = n3memory._resolve_connection_mode(cfg)
        assert mode == "standalone" and port is None and root is None
        assert "connection_incomplete" not in n3memory._read_notices_unlocked()

    def test_one_key_only_is_standalone_with_notice(self, tmp_path: Path):
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18521
        cfg["connect_server_root"] = None
        mode, _, _ = n3memory._resolve_connection_mode(cfg)
        assert mode == "standalone"
        assert "connection_incomplete" in n3memory._read_notices_unlocked()

    def test_invalid_values_are_standalone_with_notice(self):
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18521
        cfg["connect_server_root"] = "relative/path"
        mode, _, _ = n3memory._resolve_connection_mode(cfg)
        assert mode == "standalone"
        assert "connection_incomplete" in n3memory._read_notices_unlocked()

    def test_own_root_is_standalone_with_notice(self):
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18521
        cfg["connect_server_root"] = n3memory.HOME_DIR
        mode, _, _ = n3memory._resolve_connection_mode(cfg)
        assert mode == "standalone"
        assert "connection_incomplete" in n3memory._read_notices_unlocked()

    def test_notice_cleared_when_valid(self, tmp_path: Path):
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 18521
        cfg["connect_server_root"] = None
        n3memory._resolve_connection_mode(cfg)
        assert "connection_incomplete" in n3memory._read_notices_unlocked()

        target_root = tmp_path / "other_n3mc"
        target_root.mkdir()
        cfg["connect_server_root"] = str(target_root)
        mode, port, root = n3memory._resolve_connection_mode(cfg)
        assert mode == "connected" and port == 18521 and root == str(target_root)
        assert "connection_incomplete" not in n3memory._read_notices_unlocked()


class TestConnectedSaveSearch:
    def test_search_and_save_go_to_target(self, tmp_path: Path, monkeypatch, capsys):
        target_root = tmp_path / "shared_target"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19999
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        calls: list[tuple[str, dict[str, Any]]] = []

        def fake_get(url: str, timeout: float = 5.0):
            if url == "http://127.0.0.1:19999/health":
                return {"status": "ok", "root": str(target_root), "code_version": "other", "pid": 999}
            raise ConnectionRefusedError(url)

        def fake_post(url: str, body: dict[str, Any] | None = None, timeout: float = 30.0):
            calls.append((url, dict(body or {})))
            if url.endswith("/search"):
                return {"results": [], "pairs": {}, "pairs_omitted": {}}
            if url.endswith("/buffer"):
                return {"status": "ok", "count": 1}
            raise AssertionError(f"Unexpected POST: {url}")

        monkeypatch.setattr(n3memory, "_get", fake_get)
        monkeypatch.setattr(n3memory, "_post", fake_post)

        ev = json.dumps(
            {"conversationId": "conv-1", "hookEventName": "PreInvocation", "lastUserInput": "hello shared"}
        )
        assert n3memory.cmd_hook_submit(ev) == 0
        assert any(u == "http://127.0.0.1:19999/search" for u, _ in calls)
        buf_calls = [b for u, b in calls if u == "http://127.0.0.1:19999/buffer"]
        assert len(buf_calls) == 1
        assert buf_calls[0]["agent_name"] == "antigravity"
        assert buf_calls[0]["session_id"] == "conv-1"
        assert buf_calls[0]["turn_id"]
        assert buf_calls[0]["local_id"] == cfg["local_id"]
        assert "owner_id" not in buf_calls[0]

    def test_save_body_has_ids_without_owner(self, tmp_path: Path, monkeypatch):
        target_root = tmp_path / "shared_target2"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19998
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        posted: list[dict[str, Any]] = []
        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda url, timeout=5.0: {"status": "ok", "root": str(target_root), "code_version": "x", "pid": 1},
        )
        monkeypatch.setattr(
            n3memory,
            "_post",
            lambda url, body=None, timeout=30.0: (posted.append(dict(body or {})), {"status": "ok", "count": 1})[1],
        )
        assert n3memory.cmd_buffer("manual shared note") == 0
        assert len(posted) == 1
        assert "owner_id" not in posted[0]
        assert posted[0]["local_id"] == cfg["local_id"]

    def test_own_db_not_written(self, tmp_path: Path, monkeypatch):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()

        target_root = tmp_path / "shared_target3"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19997
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda url, timeout=5.0: {"status": "ok", "root": str(target_root), "code_version": "x", "pid": 1},
        )
        monkeypatch.setattr(n3memory, "_post", lambda url, body=None, timeout=30.0: {"status": "ok", "count": 1})
        assert n3memory.cmd_buffer("should not enter local db") == 0

        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 0
        conn.close()

    def test_audit_log_still_written(self, tmp_path: Path, monkeypatch):
        # audit.log は n3mc_hook.py 側で書かれることを確認
        from n3memorycore_free_antigravity import n3mc_hook
        import io

        ev = json.dumps({"conversationId": "c-aud", "hookEventName": "PreInvocation", "lastUserInput": "audit check"})
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(ev.encode("utf-8")), encoding="utf-8"))
        monkeypatch.setattr(n3mc_hook, "_run_hook_submit", lambda _: 0)
        assert n3mc_hook.main() == 0
        assert Path(n3mc_hook.AUDIT_LOG).is_file()


class TestConnectedUnavailable:
    def test_no_answer_no_fallback(self, tmp_path: Path, monkeypatch, capsys):
        conn = get_connection(n3memory.DB_PATH)
        init_db(conn)
        conn.close()

        target_root = tmp_path / "down_target"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19996
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        ev = json.dumps({"conversationId": "c-down", "hookEventName": "PreInvocation", "lastUserInput": "hello"})
        assert n3memory.cmd_hook_submit(ev) == 0
        out = capsys.readouterr().out
        assert "memory search unavailable: the connected N3MC server is not available" in out
        assert "shared_server_unavailable" in n3memory._read_notices_unlocked()

        conn = get_connection(n3memory.DB_PATH)
        assert count_memories(conn) == 0
        conn.close()

    def test_root_mismatch_no_fallback(self, tmp_path: Path, monkeypatch, capsys):
        target_root = tmp_path / "expected_root"
        wrong_root = tmp_path / "wrong_root"
        target_root.mkdir()
        wrong_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19995
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        monkeypatch.setattr(
            n3memory,
            "_get",
            lambda url, timeout=5.0: {"status": "ok", "root": str(wrong_root), "code_version": "x", "pid": 1},
        )
        ev = json.dumps({"conversationId": "c-mis", "hookEventName": "PreInvocation", "lastUserInput": "hello"})
        assert n3memory.cmd_hook_submit(ev) == 0
        out = capsys.readouterr().out
        assert "memory search unavailable: the connected N3MC server is not available" in out
        assert "shared_server_unavailable" in n3memory._read_notices_unlocked()


class TestConnectedNoManagement:
    def test_never_starts_or_stops_target(self, tmp_path: Path, monkeypatch):
        target_root = tmp_path / "nomgmt_target"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19994
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        called_start = []
        monkeypatch.setattr(n3memory, "_start_server", lambda *a, **kw: called_start.append(True) or False)
        monkeypatch.setattr(n3memory, "_request_shutdown", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("shutdown called")))

        ev = json.dumps({"conversationId": "c-nm", "hookEventName": "PreInvocation", "lastUserInput": "hi"})
        n3memory.cmd_hook_submit(ev)
        assert called_start == []

    def test_local_commands_refused(self, tmp_path: Path, capsys):
        target_root = tmp_path / "refuse_target"
        target_root.mkdir()
        cfg = n3memory._load_config()
        cfg["connect_server_port"] = 19993
        cfg["connect_server_root"] = str(target_root)
        _write_cfg(cfg)

        assert n3memory.cmd_repair() == 1
        err1 = capsys.readouterr().err
        assert "connect_server_port and connect_server_root are set" in err1

        assert n3memory.cmd_reembed() == 1
        err2 = capsys.readouterr().err
        assert "connect_server_port and connect_server_root are set" in err2
