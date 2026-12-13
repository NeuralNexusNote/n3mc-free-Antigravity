"""共通フィクスチャと実データ保護（§7 必須隔離）."""

from __future__ import annotations

import math
import os
import zlib
from pathlib import Path
from typing import Any

import pytest

from n3memorycore_free_antigravity import exclusion, n3mc_hook, n3mc_stop_hook, n3memory, paths
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import EMBED_DIM, get_connection, init_db
from n3memorycore_free_antigravity.core.processor import get_model

_REAL_HF_HOME = os.environ.get("HF_HOME") or os.path.join(
    os.path.expanduser("~"), ".cache", "huggingface"
)


@pytest.fixture(autouse=True)
def _isolate_n3mc_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """すべてのテストで実データフォルダと実 hooks.json・実サーバーを隔離する."""
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    data_home = tmp_path / "n3mc_data"
    mem_dir = data_home / ".memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    hooks_json = fake_home / ".gemini" / "config" / "hooks.json"

    monkeypatch.setenv("HF_HOME", _REAL_HF_HOME)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("N3MC_FREE_ANTIGRAVITY_HOME", str(data_home))
    monkeypatch.setenv("N3MC_HOOKS_CONFIG_PATH", str(hooks_json))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.delenv("N3MC_SESSION_ID", raising=False)

    # paths モジュール定数
    monkeypatch.setattr(paths, "HOME_DIR", str(data_home))
    monkeypatch.setattr(paths, "MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(paths, "DB_PATH", str(mem_dir / "n3memory.db"))
    monkeypatch.setattr(paths, "PID_FILE", str(mem_dir / "n3mc.pid"))
    monkeypatch.setattr(paths, "AUDIT_LOG", str(mem_dir / "audit.log"))
    monkeypatch.setattr(paths, "CONFIG_FILE", str(data_home / "config.json"))
    monkeypatch.setattr(paths, "NOTICES_FILE", str(mem_dir / "notices.json"))
    monkeypatch.setattr(paths, "SERVER_LOG", str(mem_dir / "server.log"))
    monkeypatch.setattr(paths, "SERVER_START_FAILED", str(mem_dir / "server_start_failed"))
    monkeypatch.setattr(paths, "TURN_ID_FILE", str(mem_dir / "turn_id.txt"))
    monkeypatch.setattr(paths, "CONTEXT_FILE", str(mem_dir / "memory_context.md"))

    # n3memory モジュール定数
    monkeypatch.setattr(n3memory, "HOME_DIR", str(data_home))
    monkeypatch.setattr(n3memory, "MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(n3memory, "DB_PATH", str(mem_dir / "n3memory.db"))
    monkeypatch.setattr(n3memory, "PID_FILE", str(mem_dir / "n3mc.pid"))
    monkeypatch.setattr(n3memory, "AUDIT_LOG", str(mem_dir / "audit.log"))
    monkeypatch.setattr(n3memory, "CONFIG_FILE", str(data_home / "config.json"))
    monkeypatch.setattr(n3memory, "NOTICES_FILE", str(mem_dir / "notices.json"))
    monkeypatch.setattr(n3memory, "SERVER_LOG", str(mem_dir / "server.log"))
    monkeypatch.setattr(n3memory, "SERVER_START_FAILED", str(mem_dir / "server_start_failed"))
    monkeypatch.setattr(n3memory, "TURN_ID_FILE", str(mem_dir / "turn_id.txt"))
    monkeypatch.setattr(n3memory, "CONTEXT_FILE", str(mem_dir / "memory_context.md"))

    # フックモジュールの定数
    monkeypatch.setattr(n3mc_hook, "AUDIT_LOG", str(mem_dir / "audit.log"))
    monkeypatch.setattr(n3mc_hook, "MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(n3mc_hook, "TURN_ID_FILE", str(mem_dir / "turn_id.txt"))
    monkeypatch.setattr(n3mc_stop_hook, "AUDIT_LOG", str(mem_dir / "audit.log"))
    monkeypatch.setattr(n3mc_stop_hook, "MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(n3mc_stop_hook, "TURN_ID_FILE", str(mem_dir / "turn_id.txt"))

    # 状態変数のリセット
    monkeypatch.setattr(n3memory, "_FOREIGN_SERVER_ROOT", None)
    monkeypatch.setattr(n3memory, "_QUICK_CHECK_DONE", False)
    monkeypatch.setattr(n3memory, "_SERVER_CONFIG", {})
    monkeypatch.setattr(n3memory, "_SERVER_CODE_VERSION", "")
    monkeypatch.setattr(n3memory, "_SERVER_LISTEN_PORT", 18527)
    monkeypatch.setattr(n3memory, "_LAST_CONFIG_BYTES_FOR_VERSION", None)

    # 実サーバーへ絶対につながらないように HTTP 送受信を偽物に差し替え
    def _blocked_get(url: str, timeout: float = 5.0) -> dict[str, Any]:
        raise ConnectionRefusedError(f"Blocked real HTTP GET in test: {url}")

    def _blocked_post(url: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        raise ConnectionRefusedError(f"Blocked real HTTP POST in test: {url}")

    monkeypatch.setattr(n3memory, "_get", _blocked_get)
    monkeypatch.setattr(n3memory, "_post", _blocked_post)
    monkeypatch.setattr(n3memory, "_request_shutdown", lambda port, root: False)
    yield


@pytest.fixture
def db_conn(tmp_path: Path):
    conn = get_connection(str(tmp_path / "unit.db"))
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture
def dummy_vec() -> list[float]:
    v = [0.0] * EMBED_DIM
    v[0] = 1.0
    return v


def fake_embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    """zlib.crc32 ベースの決定論的ダミー埋め込みベクトル（L2 正規化済み）."""
    raw = (text or "").encode("utf-8", errors="replace")
    vec = [0.0] * dim
    seed = zlib.crc32(raw) & 0xFFFFFFFF
    for i in range(16):
        idx = (seed + i * 31) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


@pytest.fixture(scope="session")
def loaded_model():
    """実埋め込みモデルをセッション単位で 1 回だけロードする."""
    return get_model()
