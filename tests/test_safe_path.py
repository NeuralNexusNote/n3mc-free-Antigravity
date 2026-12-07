"""安全なインポートパスのテスト（モデル不要、§7）。"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import n3memorycore_free_antigravity
from n3memorycore_free_antigravity import paths

PKG_DIR = Path(n3memorycore_free_antigravity.__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def _find_entry_modules() -> list[Path]:
    found: list[Path] = []
    for p in sorted(PKG_DIR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        if 'if __name__ == "__main__":' in text or "if __name__ == '__main__':" in text:
            found.append(p)
    return found


def test_there_are_entry_modules():
    mods = _find_entry_modules()
    names = {m.name for m in mods}
    assert "n3memory.py" in names
    assert len(mods) >= 3


def test_entry_module_starts_with_the_safe_path_block():
    mods = _find_entry_modules()
    assert mods
    for mod in mods:
        tree = ast.parse(mod.read_text(encoding="utf-8"), filename=str(mod))
        body = tree.body
        idx = 0
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            idx = 1
        assert len(body) >= idx + 3, f"{mod} too short"
        s1, s2, s3 = body[idx], body[idx + 1], body[idx + 2]
        assert isinstance(s1, ast.Import) and s1.names[0].name == "os" and s1.names[0].asname == "_os"
        assert isinstance(s2, ast.Import) and s2.names[0].name == "sys" and s2.names[0].asname == "_sys"
        assert isinstance(s3, ast.If)
        seg = ast.unparse(s3)
        assert "__name__" in seg and "_sys.path[0]" in seg


def _plant_poison_modules(target_dir: Path, marker: Path) -> None:
    names = [
        "argparse.py",
        "shlex.py",
        "queue.py",
        "fastapi.py",
        "pydantic.py",
        "sqlite_vec.py",
        "numpy.py",
        "uvicorn.py",
    ]
    code = (
        f"import pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('poisoned', encoding='utf-8')\n"
        f"raise ImportError('poison module ran')\n"
    )
    for name in names:
        (target_dir / name).write_text(code, encoding="utf-8")


def test_files_in_the_current_folder_do_not_run(tmp_path: Path):
    work = tmp_path / "hostile_cwd"
    work.mkdir()
    marker = tmp_path / "poison_marker.txt"
    _plant_poison_modules(work, marker)

    env = dict(os.environ)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = str(tmp_path / "data_home")
    res = subprocess.run(
        [sys.executable, "-m", "n3memorycore_free_antigravity.n3memory", "--help"],
        cwd=str(work),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 0, res.stderr
    assert "usage:" in res.stdout.lower()
    assert not marker.exists()


def test_without_the_block_they_would_run(tmp_path: Path):
    work = tmp_path / "hostile_cwd"
    work.mkdir()
    marker = tmp_path / "poison_marker.txt"
    _plant_poison_modules(work, marker)

    res = subprocess.run(
        [sys.executable, "-c", "import shlex"],
        cwd=str(work),
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert marker.exists()


def test_a_source_checkout_run_in_place_still_works(tmp_path: Path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["N3MC_FREE_ANTIGRAVITY_HOME"] = str(tmp_path / "data_home")
    res = subprocess.run(
        [sys.executable, "-m", "n3memorycore_free_antigravity.n3memory", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 0, res.stderr


def test_children_are_started_with_dash_P_outside_a_checkout(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cmd_out = paths.python_cmd()
    if sys.version_info >= (3, 11):
        assert cmd_out == [sys.executable, "-P"]
    else:
        assert cmd_out == [sys.executable]

    monkeypatch.chdir(REPO_ROOT)
    assert paths.python_cmd() == [sys.executable]


def test_no_child_is_started_without_python_cmd():
    for p in sorted(PKG_DIR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        if p.name == "paths.py":
            continue
        text = p.read_text(encoding="utf-8")
        assert "[sys.executable," not in text, f"Found raw [sys.executable, in {p}"
