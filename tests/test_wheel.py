"""The namespace package works from an installed wheel (offline: built and installed locally)."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

CHECK_SCRIPT = """\
import sys

site = sys.argv[1]
sys.path.insert(0, site)

import llama_index.core  # noqa: F401  the other half of the namespace package
from llama_index.tools.flashalpha import FlashAlphaToolError, FlashAlphaToolSpec
import llama_index.tools.flashalpha as m

assert m.__file__.startswith(site), m.__file__
assert issubclass(FlashAlphaToolError, Exception)
spec = FlashAlphaToolSpec(api_key="fa_wheel_sample_key")
print(len(spec.to_tool_list()))
"""


def _child_env(home: Path) -> dict[str, str]:
    """A small, explicit environment for the child processes.

    Only the variables a Python child process needs are passed on, so no
    API key or other credential from the test environment reaches them.
    """
    env = {"HOME": str(home), "PYTHONNOUSERSITE": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    for name in ("PATH", "SYSTEMROOT"):  # SYSTEMROOT: Python on Windows needs it
        value = os.environ.get(name)
        if value:
            env[name] = value
    return env


def test_no_init_in_namespace_folders():
    assert not (ROOT / "llama_index" / "__init__.py").exists()
    assert not (ROOT / "llama_index" / "tools" / "__init__.py").exists()
    assert (ROOT / "llama_index" / "tools" / "flashalpha" / "__init__.py").exists()


def _build_wheel(out_dir: Path, env: dict[str, str]) -> Path:
    pytest.importorskip("hatchling")
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(out_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        env=env,
    )
    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def test_wheel_contents_and_namespace_import(tmp_path):
    env = _child_env(tmp_path)
    wheel = _build_wheel(tmp_path / "dist", env)
    assert wheel.name.startswith("llama_index_tools_flashalpha-0.1.0-")

    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        metadata = next(n for n in names if n.endswith(".dist-info/METADATA"))
        meta = zf.read(metadata).decode()

    assert "llama_index/tools/flashalpha/__init__.py" in names
    assert "llama_index/tools/flashalpha/base.py" in names
    assert "llama_index/__init__.py" not in names
    assert "llama_index/tools/__init__.py" not in names
    assert not any(n.startswith("tests/") for n in names)
    assert "Version: 0.1.0" in meta
    assert "Requires-Dist: llama-index-core>=0.12" in meta
    assert "Requires-Dist: flashalpha>=1.6.0" in meta
    assert "License-Expression: MIT" in meta
    assert "License-File: LICENSE" in meta

    # Install the wheel itself (pip, offline). Its dependencies are the ones
    # already installed for the tests.
    site = tmp_path / "site"
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
            "--no-cache-dir", "--target", str(site), str(wheel),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        env=env,
    )
    assert (site / "llama_index" / "tools" / "flashalpha" / "base.py").exists()
    assert list(site.glob("llama_index_tools_flashalpha-0.1.0.dist-info"))

    script = tmp_path / "check_wheel.py"
    script.write_text(CHECK_SCRIPT, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script), str(site)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.strip() == "5"
