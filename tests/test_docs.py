"""Release hygiene: one version everywhere, house style in the docs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import llama_index.tools.flashalpha as pkg

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
TEXT_FILES = [
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "llms.txt",
    ROOT / "pyproject.toml",
    ROOT / "llama_index" / "tools" / "flashalpha" / "__init__.py",
    ROOT / "llama_index" / "tools" / "flashalpha" / "base.py",
]


def test_version_is_consistent():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    versions = re.findall(r'(?m)^version = "([^"]+)"$', pyproject)
    assert versions == ["0.2.0"]
    assert pkg.__version__ == "0.2.0"
    assert "## [0.2.0]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


@pytest.mark.skipif(tomllib is None, reason="tomllib needs Python 3.11")
def test_metadata_links():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["urls"]["Homepage"] == "https://flashalpha.com"
    assert project["urls"]["Documentation"] == "https://flashalpha.com/docs"
    assert project["authors"] == [{"name": "FlashAlpha"}]
    for word in ("llamaindex", "gamma exposure", "gex", "greeks", "dealer positioning", "options chain",
                 "stock quote", "expected move"):
        assert word in project["keywords"]


def test_house_style():
    for path in TEXT_FILES:
        text = path.read_text(encoding="utf-8")
        assert "—" not in text, f"em dash in {path.name}"
        assert not re.search(r"pre-?computed|\bcached\b", text, re.IGNORECASE), path.name


def test_readme_first_paragraph_and_free_quickstart():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "LlamaIndex tools for options analytics: gamma exposure (GEX), dealer positioning key "
        "levels (call wall, put wall, gamma flip), Black-Scholes Greeks, implied volatility"
    ) in readme
    first_code = readme.split("```python", 1)[1].split("```", 1)[0]
    assert 'print(spec.get_key_levels("AAPL"))' in first_code
    assert len(first_code.strip().splitlines()) < 15
    assert "Sample data" in readme
