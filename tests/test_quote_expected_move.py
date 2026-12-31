"""Offline tests for get_stock_quote and get_expected_move.

The real flashalpha SDK client is used, with its HTTP session replaced by an
in-memory one. Every value is synthetic Sample data (2030 dates), not API output.
"""

from __future__ import annotations

import inspect
import json

import pytest
from flashalpha import FlashAlpha

from conftest import FAKE_KEY, SAMPLE_EXPECTED_MOVE, SAMPLE_QUOTE
from llama_index.tools.flashalpha import FlashAlphaToolError, FlashAlphaToolSpec
from llama_index.tools.flashalpha.base import TIER_FUNCTIONS

OLD_FREE = [
    "get_key_levels",
    "get_option_expirations",
    "get_gamma_exposure",
    "get_bsm_greeks",
    "get_implied_volatility",
]


class _Response:
    def __init__(self, status: int, body: dict) -> None:
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)
        self.headers: dict = {}
        self.content = self.text.encode()
        self.ok = 200 <= status < 300

    def json(self) -> dict:
        return self._body


class _Session:
    """Stands in for requests.Session.get: records each request, returns one answer."""

    def __init__(self, status: int, body: dict) -> None:
        self.status = status
        self.body = body
        self.requests: list[tuple[str, dict | None]] = []

    def get(self, url, params=None, timeout=None, **kwargs):
        self.requests.append((url.split("lab.flashalpha.com", 1)[1], params))
        return _Response(self.status, self.body)


def _spec(monkeypatch, status: int, body: dict, tier: str = "basic"):
    spec = FlashAlphaToolSpec(api_key=FAKE_KEY, tier=tier)
    session = _Session(status, body)
    monkeypatch.setattr(spec._client._session, "get", session.get)
    return spec, session


def _assert_masked(err: FlashAlphaToolError) -> None:
    assert FAKE_KEY not in str(err)
    assert FAKE_KEY not in repr(err)
    assert FAKE_KEY not in repr(vars(err))
    assert err.__cause__ is None
    assert err.__context__ is None
    assert err.__suppress_context__ is True


def _params(params: dict | None) -> dict:
    """The query parameters that are sent: requests drops None values."""
    return {k: v for k, v in (params or {}).items() if v is not None}


# ----------------------------------------------------------------- SDK


def test_sdk_has_the_methods_the_tools_call():
    quote_params = list(inspect.signature(FlashAlpha.stock_quote).parameters)
    assert len(quote_params) >= 2  # self and the ticker
    assert "expiry" in inspect.signature(FlashAlpha.expected_move).parameters


# ------------------------------------------------------------- tiers


def test_tier_lists():
    assert TIER_FUNCTIONS["free"] == OLD_FREE + ["get_stock_quote"]
    assert TIER_FUNCTIONS["basic"] == OLD_FREE + ["get_stock_quote", "get_max_pain", "get_expected_move"]
    assert TIER_FUNCTIONS["growth"] == TIER_FUNCTIONS["basic"] + ["get_exposure_summary"]


@pytest.mark.parametrize("tier, count", [("free", 6), ("basic", 8), ("growth", 9)])
def test_tool_list_lengths_and_old_names_kept(tier, count):
    names = [t.metadata.name for t in FlashAlphaToolSpec(api_key=FAKE_KEY, tier=tier).to_tool_list()]
    assert len(names) == count
    assert names[:5] == OLD_FREE
    if tier != "free":
        assert names.index("get_max_pain") == 6
    if tier == "growth":
        assert names[-1] == "get_exposure_summary"


def test_new_tool_schemas_and_descriptions():
    tools = {t.metadata.name: t for t in FlashAlphaToolSpec(api_key=FAKE_KEY, tier="basic").to_tool_list()}
    quote = tools["get_stock_quote"].metadata
    move = tools["get_expected_move"].metadata
    assert set(quote.fn_schema.model_json_schema()["properties"]) == {"symbol"}
    schema = move.fn_schema.model_json_schema()
    assert set(schema["properties"]) == {"symbol", "expiry"}
    assert schema["required"] == ["symbol"]
    for meta in (quote, move):
        assert len(meta.description) <= 1024
        assert "FlashAlpha" in meta.description and "plan" in meta.description
        assert FAKE_KEY not in json.dumps(meta.to_openai_tool())
    for word in ("ticker", "bid", "ask", "mid", "lastPrice", "lastUpdate", "earlier session", "spread-width"):
        assert word in quote.description, word
    assert "lastPrice equals mid" in quote.description
    for word in ("expiry", "daysToExpiry", "atmIv", "expectedMove", "expectedMovePct",
                 "lowerBound", "upperBound", "camelCase", "decimal", "null", "1-sigma", "Basic"):
        assert word in move.description, word
    lowered = move.description.lower()
    for bad in ("will move", "forecast", "you should", "buy", "sell"):
        assert bad not in lowered


def test_repr_has_no_key():
    spec = FlashAlphaToolSpec(api_key=FAKE_KEY, tier="basic")
    assert FAKE_KEY not in repr(spec)
    assert FAKE_KEY not in str(spec)


# ------------------------------------------------------------- quote


def test_stock_quote_path_and_answer(monkeypatch):
    spec, session = _spec(monkeypatch, 200, SAMPLE_QUOTE, tier="free")
    out = spec.get_stock_quote(" aapl ")
    assert session.requests == [("/stockquote/AAPL", session.requests[0][1])]
    assert _params(session.requests[0][1]) == {}
    assert out["bid"] == 100.0 and out["ask"] == 100.5
    assert out["lastPrice"] == out["mid"]


def test_stock_quote_empty_symbol_sends_nothing(monkeypatch):
    spec, session = _spec(monkeypatch, 200, SAMPLE_QUOTE, tier="free")
    with pytest.raises(FlashAlphaToolError):
        spec.get_stock_quote("  ")
    assert session.requests == []


def test_stock_quote_401_echo_is_masked(monkeypatch):
    body = {"title": "Unauthorized", "status": 401, "detail": f"Invalid API key {FAKE_KEY}"}
    spec, session = _spec(monkeypatch, 401, body, tier="free")
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_stock_quote("AAPL")
    _assert_masked(info.value)
    assert info.value.status_code == 401
    assert len(session.requests) == 1


def test_stock_quote_through_llamaindex(monkeypatch):
    spec, session = _spec(monkeypatch, 200, SAMPLE_QUOTE, tier="free")
    tools = {t.metadata.name: t for t in spec.to_tool_list()}
    out = tools["get_stock_quote"].call(symbol="aapl")
    assert out.raw_output["ticker"] == "AAPL"
    assert session.requests[0][0] == "/stockquote/AAPL"


# ----------------------------------------------------- expected move


def test_expected_move_path_and_expiry_param(monkeypatch):
    spec, session = _spec(monkeypatch, 200, SAMPLE_EXPECTED_MOVE)
    out = spec.get_expected_move("aapl", " 2030-01-18 ")
    path, params = session.requests[0]
    assert path == "/v1/expected-move/AAPL"
    assert _params(params) == {"expiry": "2030-01-18"}
    assert len(session.requests) == 1
    rows = out["expected_moves"]
    assert [r["expiry"] for r in rows] == ["2030-01-18", "2030-02-15"]
    for row in rows:
        assert row["lowerBound"] < out["underlying_price"] < row["upperBound"]


@pytest.mark.parametrize("omitted", [None, "", "   "])
def test_expected_move_without_expiry_sends_no_expiry(monkeypatch, omitted):
    spec, session = _spec(monkeypatch, 200, SAMPLE_EXPECTED_MOVE)
    spec.get_expected_move("AAPL", omitted)
    path, params = session.requests[0]
    assert path == "/v1/expected-move/AAPL"
    assert "expiry" not in _params(params)


@pytest.mark.parametrize(
    "bad",
    ["2030-1-18", "18-01-2030", "2030/01/18", "2030-02-30", "2030-13-01", "next",
     "2030-01-18T00:00", "２０３０-01-18", 20300118, 2030.0118, ["2030-01-18"], True],
)
def test_bad_expiry_sends_no_request(monkeypatch, bad):
    spec, session = _spec(monkeypatch, 200, SAMPLE_EXPECTED_MOVE)
    tools = {t.metadata.name: t for t in spec.to_tool_list()}
    with pytest.raises(FlashAlphaToolError, match="YYYY-MM-DD"):
        tools["get_expected_move"].fn(symbol="AAPL", expiry=bad)
    assert session.requests == []


def test_bad_expiry_does_not_echo_the_value(monkeypatch):
    spec, session = _spec(monkeypatch, 200, SAMPLE_EXPECTED_MOVE)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("AAPL", FAKE_KEY)
    assert FAKE_KEY not in str(info.value)
    assert session.requests == []


def test_expected_move_403_names_basic_and_masks_key(monkeypatch):
    body = {
        "error": "tier_restricted",
        "message": f"This endpoint requires the Basic plan or higher. Key {FAKE_KEY}",
        "current_plan": "Free",
        "required_plan": "Basic",
    }
    spec, session = _spec(monkeypatch, 403, body)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("AAPL")
    err = info.value
    _assert_masked(err)
    assert err.status_code == 403
    assert err.required_plan == "Basic"
    assert "Basic" in str(err)
    assert len(session.requests) == 1


def test_expected_move_403_without_plan_still_names_basic(monkeypatch):
    body = {"error": "tier_restricted", "message": f"Not on your plan ({FAKE_KEY})."}
    spec, session = _spec(monkeypatch, 403, body)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("AAPL")
    err = info.value
    _assert_masked(err)
    assert err.status_code == 403
    assert err.required_plan == "Basic"
    assert "Required plan: Basic or higher." in str(err)


def test_expected_move_403_keeps_a_higher_plan_the_api_names(monkeypatch):
    body = {
        "error": "tier_restricted",
        "message": f"Futures need Growth ({FAKE_KEY}).",
        "current_plan": "Basic",
        "required_plan": "Growth",
    }
    spec, session = _spec(monkeypatch, 403, body)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("ES=F")
    err = info.value
    _assert_masked(err)
    assert err.required_plan == "Growth"
    assert "Required plan: Basic" not in str(err)


@pytest.mark.parametrize(
    "status, body",
    [
        (400, {"error": "invalid_expiry", "message": "expiry is not a valid date"}),
        (404, {"error": "symbol_not_found", "message": "No data for the symbol"}),
    ],
)
def test_expected_move_other_errors_do_not_name_a_plan(monkeypatch, status, body):
    spec, session = _spec(monkeypatch, status, body)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("AAPL", "2030-01-18")
    err = info.value
    _assert_masked(err)
    assert err.status_code == status
    assert err.required_plan is None
    assert "Required plan" not in str(err)
    assert len(session.requests) == 1


def test_expected_move_401_echo_is_masked(monkeypatch):
    body = {"title": "Unauthorized", "status": 401, "detail": f"Invalid API key {FAKE_KEY}"}
    spec, session = _spec(monkeypatch, 401, body)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_expected_move("AAPL", "2030-01-18")
    _assert_masked(info.value)
    assert info.value.status_code == 401
    assert info.value.required_plan is None


def test_readme_examples_match_the_interface_and_sample_data(make_spec):
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    blocks = readme.split("```python")
    assert 'print(spec.get_key_levels("AAPL"))' in blocks[1]  # the Free example stays first
    assert 'spec.get_stock_quote("AAPL")' in blocks[2]
    # Every Free example comes before the first section that needs a higher plan.
    basic_at = readme.index("### Expected move (Basic plan or higher)")
    assert readme.index("### Stock quote (Free key)") < basic_at
    assert readme.index("### GEX by strike (Free key)") < basic_at
    assert readme.index('spec.get_gamma_exposure("AAPL")') < basic_at
    move_block = next(b for b in blocks if 'spec.get_expected_move("AAPL")' in b)
    assert 'FlashAlphaToolSpec(tier="basic")' in move_block.split("```", 1)[0]

    # The README loop, run on the Sample data, prints the README output block.
    spec = make_spec(tier="basic")
    move = spec.get_expected_move("AAPL")
    for row in move["expected_moves"]:
        line = " ".join(
            str(v) for v in (row["expiry"], row["daysToExpiry"], row["expectedMove"],
                             row["lowerBound"], row["upperBound"])
        )
        assert line in readme
    quote = spec.get_stock_quote("AAPL")
    for key, value in quote.items():
        assert f"{key!r}: {value!r}" in readme


def test_fake_client_records_new_calls(make_spec, fake):
    spec = make_spec(tier="basic")
    spec.get_stock_quote("aapl")
    spec.get_expected_move("aapl", "2030-02-15")
    assert fake.calls == [
        ("stock_quote", ("AAPL",), {}),
        ("expected_move", ("AAPL",), {"expiry": "2030-02-15"}),
    ]
