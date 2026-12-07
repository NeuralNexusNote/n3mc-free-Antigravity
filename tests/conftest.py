"""共通 pytest フィクスチャ（実データの完全隔離・HF_HOME 固定・決定論的ダミーベクトル）。"""

from __future__ import annotations

import math
import os
import zlib
from pathlib import Path
from typing import List

import pytest

from n3memorycore_free_antigravity import n3mc_hook, n3mc_stop_hook, n3memory, paths
from n3memorycore_free_antigravity.core import processor
from n3memorycore_free_antigravity.core.database import EMBED_DIM, get_connection, init_db
from n3memorycore_free_antigravity.core.processor import get_model

# HOME 差し替え前に本物の HF キャッシュ位置を確定しておく（§7）
_REAL_HF_HOME = os.environ.get("HF_HOME") or os.path.join(
    os.path.expanduser("~"), ".cache", "huggingface"
)


def make_dummy_vector(text: str, dim: int = EMBED_DIM) -> List[float]:
    """テキストから決定論的な L2 正規化済みダミーベクトルを作る。"""
    seed = zlib.crc32((text or "").encode("utf-8", errors="replace")) & 0xFFFFFFFF
    vals: List[float] = []
    state = seed or 1
    for _ in range(dim):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        vals.append((state / 0x7FFFFFFF) * 2.0 - 1.0)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


@pytest.fixture(autouse=True)
def _isolate_n3mc_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """すべてのテストで実データ・実サーバー・実 hooks.json に一切触れないよう隔離する。"""
    fake_user_home = tmp_path / "user_home"
    fake_user_home.mkdir(parents=True, exist_ok=True)
    fake_n3mc_home = tmp_path / "n3mc_home"
    fake_mem_dir = fake_n3mc_home / ".memory"
    fake_mem_dir.mkdir(parents=True, exist_ok=True)
    fake_hooks = fake_user_home / ".gemini" / "config" / "hooks.json"

    # HF_HOME は本物のキャッシュを維持して再ダウンロードを防ぐ
    monkeypatch.setenv("HF_HOME", _REAL_HF_HOME)
    monkeypatch.setenv("HOME", str(fake_user_home))
    monkeypatch.setenv("USERPROFILE", str(fake_user_home))
    monkeypatch.setenv("N3MC_FREE_ANTIGRAVITY_HOME", str(fake_n3mc_home))
    monkeypatch.setenv("N3MC_HOOKS_CONFIG_PATH", str(fake_hooks))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.delenv("N3MC_SESSION_ID", raising=False)

    # paths / n3memory / フックモジュールのパス定数をすべて差し替え
    mapping = {
        "HOME_DIR": str(fake_n3mc_home),
        "MEMORY_DIR": str(fake_mem_dir),
        "DB_PATH": str(fake_mem_dir / "n3memory.db"),
        "PID_FILE": str(fake_mem_dir / "n3mc.pid"),
        "AUDIT_LOG": str(fake_mem_dir / "audit.log"),
        "CONFIG_FILE": str(fake_n3mc_home / "config.json"),
        "NOTICES_FILE": str(fake_mem_dir / "notices.json"),
        "SERVER_LOG": str(fake_mem_dir / "server.log"),
        "SERVER_START_FAILED": str(fake_mem_dir / "server_start_failed"),
        "TURN_ID_FILE": str(fake_mem_dir / "turn_id.txt"),
        "CONTEXT_FILE": str(fake_mem_dir / "memory_context.md"),
        "HOOKS_CONFIG_PATH": str(fake_hooks),
    }
    for attr, val in mapping.items():
        if hasattr(paths, attr):
            monkeypatch.setattr(paths, attr, val)
        if hasattr(n3memory, attr):
            monkeypatch.setattr(n3memory, attr, val)

    monkeypatch.setattr(n3mc_hook, "AUDIT_LOG", mapping["AUDIT_LOG"])
    monkeypatch.setattr(n3mc_hook, "MEMORY_DIR", mapping["MEMORY_DIR"])
    monkeypatch.setattr(n3mc_hook, "TURN_ID_FILE", mapping["TURN_ID_FILE"])
    monkeypatch.setattr(n3mc_stop_hook, "AUDIT_LOG", mapping["AUDIT_LOG"])
    monkeypatch.setattr(n3mc_stop_hook, "MEMORY_DIR", mapping["MEMORY_DIR"])
    monkeypatch.setattr(n3mc_stop_hook, "TURN_ID_FILE", mapping["TURN_ID_FILE"])

    # モジュール状態をリセット
    monkeypatch.setattr(n3memory, "_FOREIGN_SERVER_ROOT", None)
    monkeypatch.setattr(n3memory, "_QUICK_CHECK_DONE", False)
    monkeypatch.setattr(n3memory, "_SERVER_CONFIG", dict(n3memory.DEFAULT_CONFIG))
    monkeypatch.setattr(n3memory, "_SERVER_LISTENING_PORT", n3memory.DEFAULT_CONFIG["server_port"])
    monkeypatch.setattr(n3memory, "_ALLOW_TESTSERVER_HOST", False)
    monkeypatch.setattr(processor, "_configured_model_name", processor.DEFAULT_EMBED_MODEL)
    monkeypatch.setattr(processor, "_loaded_model", processor._loaded_model)
    monkeypatch.setattr(processor, "_loaded_model_name", processor._loaded_model_name)
    monkeypatch.setattr(processor, "_last_load_failure_ts", None)
    monkeypatch.setattr(processor, "_last_load_error", None)

    # 本物のサーバー（18527 等）へ HTTP / shutdown を送らないよう既定で遮断
    def _blocked_http(*args, **kwargs):
        raise ConnectionRefusedError("blocked real HTTP in test")

    monkeypatch.setattr(n3memory, "_get", _blocked_http)
    monkeypatch.setattr(n3memory, "_post", _blocked_http)
    monkeypatch.setattr(n3memory, "_request_shutdown", lambda port, root: False)

    yield tmp_path


@pytest.fixture
def db_conn(tmp_path: Path):
    db_file = str(tmp_path / "isolated.db")
    conn = get_connection(db_file)
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture
def dummy_vec():
    return make_dummy_vector


@pytest.fixture(scope="session")
def loaded_model():
    return get_model()
