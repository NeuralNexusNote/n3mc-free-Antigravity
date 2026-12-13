"""安全なインポートパスのテスト（§7 test_safe_path.py）."""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

import pytest

import n3memorycore_free_antigravity
from n3memorycore_free_antigravity.paths import python_cmd

PKG_DIR = pathlib.Path(n3memorycore_free_antigravity.__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def _entry_modules() -> list[pathlib.Path]:
    res = []
    for p in sorted(PKG_DIR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8")
        if 'if __name__ == "__main__":' in txt:
            res.append(p)
    return res


def test_there_are_entry_modules():
    entries = _entry_modules()
    names = {p.name for p in entries}
    assert "n3memory.py" in names
    assert len(entries) >= 3


@pytest.mark.parametrize("mod_path", _entry_modules(), ids=lambda p: p.name)
def test_entry_module_starts_with_the_safe_path_block(mod_path: pathlib.Path):
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    stmts = tree.body
    idx = 0
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        idx = 1
    assert isinstance(stmts[idx], ast.Import) and stmts[idx].names[0].name == "os" and stmts[idx].names[0].asname == "_os"
    assert isinstance(stmts[idx + 1], ast.Import) and stmts[idx + 1].names[0].name == "sys" and stmts[idx + 1].names[0].asname == "_sys"
    assert isinstance(stmts[idx + 2], ast.If)
    src = ast.get_source_segment(mod_path.read_text(encoding="utf-8"), stmts[idx + 2]) or ""
    assert "del _sys.path[0]" in src


def _write_poison_modules(folder: pathlib.Path, marker: pathlib.Path) -> None:
    for name in ("argparse", "shlex", "queue", "fastapi", "pydantic", "sqlite_vec", "numpy", "uvicorn"):
        (folder / f"{name}.py").write_text(
            f"import pathlib\npathlib.Path({str(marker)!r}).write_text('{name}')\nraise ImportError('poison {name}')\n",
            encoding="utf-8",
        )


def test_files_in_the_current_folder_do_not_run(tmp_path: pathlib.Path):
    work = tmp_path / "poison"
    work.mkdir()
    marker = tmp_path / "marker.txt"
    _write_poison_modules(work, marker)
    env = dict(os.environ)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = str(tmp_path / "data")
    proc = subprocess.run(
        [sys.executable, "-m", "n3memorycore_free_antigravity.n3memory", "--help"],
        cwd=str(work),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout.lower()
    assert not marker.exists()


def test_without_the_block_they_would_run(tmp_path: pathlib.Path):
    work = tmp_path / "poison2"
    work.mkdir()
    marker = tmp_path / "marker2.txt"
    _write_poison_modules(work, marker)
    subprocess.run(
        [sys.executable, "-c", "import shlex"],
        cwd=str(work),
        capture_output=True,
        check=False,
    )
    assert marker.exists()


def test_a_source_checkout_run_in_place_still_works(tmp_path: pathlib.Path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = str(tmp_path / "data")
    proc = subprocess.run(
        [sys.executable, "-m", "n3memorycore_free_antigravity.n3memory", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0


def test_children_are_started_with_dash_P_outside_a_checkout(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    expected = [sys.executable, "-P"] if sys.version_info >= (3, 11) else [sys.executable]
    assert python_cmd() == expected

    monkeypatch.chdir(REPO_ROOT)
    assert python_cmd() == [sys.executable]


def test_no_child_is_started_without_python_cmd():
    for p in PKG_DIR.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        assert "[sys.executable," not in p.read_text(encoding="utf-8"), f"Found raw [sys.executable, in {p}"
