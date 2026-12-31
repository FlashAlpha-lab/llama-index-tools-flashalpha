"""Offline tests for FlashAlphaToolSpec. All data is synthetic Sample data."""

from __future__ import annotations

import json

import pytest
import requests
from flashalpha import AuthenticationError, NotFoundError, TierRestrictedError
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from conftest import FAKE_KEY, FakeClient, sample_gex
from llama_index.tools.flashalpha import FlashAlphaToolError, FlashAlphaToolSpec

FREE = [
    "get_key_levels",
    "get_option_expirations",
    "get_gamma_exposure",
    "get_bsm_greeks",
    "get_implied_volatility",
    "get_stock_quote",
]


# ----------------------------------------------------------------- tiers


def test_is_a_base_tool_spec(make_spec):
    assert isinstance(make_spec(), BaseToolSpec)


@pytest.mark.parametrize(
    "tier, expected",
    [
        ("free", FREE),
        ("basic", FREE + ["get_max_pain", "get_expected_move"]),
        ("growth", FREE + ["get_max_pain", "get_expected_move", "get_exposure_summary"]),
        ("GROWTH", FREE + ["get_max_pain", "get_expected_move", "get_exposure_summary"]),
    ],
)
def test_spec_functions_per_tier(make_spec, tier, expected):
    spec = make_spec(tier=tier)
    assert spec.spec_functions == expected
    assert [t.metadata.name for t in spec.to_tool_list()] == expected


def test_spec_functions_are_per_instance(make_spec):
    growth = make_spec(tier="growth")
    free = make_spec(tier="free")
    assert len(growth.spec_functions) == 9
    assert len(free.spec_functions) == 6
    assert FlashAlphaToolSpec.spec_functions == FREE


def test_default_tier_is_free():
    spec = FlashAlphaToolSpec(api_key=FAKE_KEY)
    assert spec.tier == "free"
    assert spec.max_strikes == 20
    assert len(spec.to_tool_list()) == 6


def test_bad_tier_and_max_strikes():
    with pytest.raises(ValueError):
        FlashAlphaToolSpec(api_key=FAKE_KEY, tier="platinum")
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            FlashAlphaToolSpec(api_key=FAKE_KEY, max_strikes=bad)


# --------------------------------------------------------------- schemas


def test_tool_schemas(make_spec):
    tools = {t.metadata.name: t for t in make_spec(tier="growth").to_tool_list()}
    props = {
        name: tool.metadata.fn_schema.model_json_schema()["properties"]
        for name, tool in tools.items()
    }
    assert set(props["get_key_levels"]) == {"symbol"}
    assert set(props["get_option_expirations"]) == {"symbol"}
    assert set(props["get_gamma_exposure"]) == {"symbol", "expiration"}
    assert set(props["get_bsm_greeks"]) == {"spot", "strike", "dte", "sigma", "option_type"}
    assert set(props["get_implied_volatility"]) == {"spot", "strike", "dte", "price", "option_type"}
    assert set(props["get_max_pain"]) == {"symbol", "expiration"}
    assert set(props["get_exposure_summary"]) == {"symbol"}
    assert set(props["get_stock_quote"]) == {"symbol"}
    assert set(props["get_expected_move"]) == {"symbol", "expiry"}
    schema = tools["get_bsm_greeks"].metadata.fn_schema.model_json_schema()
    assert schema["properties"]["option_type"]["enum"] == ["call", "put"]
    assert set(schema["required"]) == {"spot", "strike", "dte", "sigma"}
    gex_schema = tools["get_gamma_exposure"].metadata.fn_schema.model_json_schema()
    assert gex_schema["required"] == ["symbol"]
    assert "Underlying ticker" in props["get_key_levels"]["symbol"]["description"]


def test_api_key_never_in_tool_schema_or_description(make_spec):
    for tool in make_spec(tier="growth").to_tool_list():
        text = json.dumps(tool.metadata.fn_schema.model_json_schema()) + tool.metadata.description
        assert "api_key" not in text
        assert FAKE_KEY not in text
        assert FAKE_KEY not in json.dumps(tool.metadata.to_openai_tool())


def test_descriptions_fit_openai_limit_and_name_the_plan(make_spec):
    for tool in make_spec(tier="growth").to_tool_list():
        desc = tool.metadata.description
        assert len(desc) <= 1024, (tool.metadata.name, len(desc))
        assert "FlashAlpha" in desc and "plan" in desc
        tool.metadata.to_openai_tool()  # raises when a description is too long


def test_levels_and_gex_docstrings_explain_gamma_flip_and_etfs(make_spec):
    spec = make_spec()
    for fn in (spec.get_key_levels, spec.get_gamma_exposure):
        doc = fn.__doc__
        assert 'gamma_flip_status is "available"' in doc
        assert "ETF" in doc and "Basic" in doc


def test_tool_call_through_llamaindex(make_spec, fake):
    tools = {t.metadata.name: t for t in make_spec().to_tool_list()}
    out = tools["get_key_levels"].call(symbol="aapl")
    assert out.raw_output["levels"]["call_wall"] == 105.0
    assert fake.calls[0] == ("exposure_levels", ("AAPL",), {})


# ------------------------------------------------------------------- GEX


def test_gex_trims_to_largest_abs_net_gex_sorted_by_strike(make_spec, fake):
    out = make_spec(max_strikes=5).get_gamma_exposure("AAPL", "2099-01-16")
    strikes = [row["strike"] for row in out["strikes"]]
    assert strikes == [98.0, 99.0, 100.0, 101.0, 102.0]
    assert out["total_strikes"] == 30
    all_abs = sorted((abs(r["net_gex"]) for r in fake.gex_response["strikes"]), reverse=True)
    assert min(abs(r["net_gex"]) for r in out["strikes"]) >= all_abs[4]
    assert any(r["net_gex"] < 0 for r in out["strikes"])


def test_gex_fields(make_spec):
    out = make_spec().get_gamma_exposure("AAPL", "2099-01-16")
    assert set(out) == {
        "symbol",
        "underlying_price",
        "as_of",
        "expiration",
        "net_gex",
        "gamma_flip",
        "gamma_flip_status",
        "total_strikes",
        "strikes",
    }
    assert out["symbol"] == "AAPL"
    assert out["expiration"] == "2099-01-16"
    assert out["net_gex"] == 1_234_567.0
    assert out["gamma_flip"] == 101.5
    assert len(out["strikes"]) == 20
    assert [r["strike"] for r in out["strikes"]] == sorted(r["strike"] for r in out["strikes"])


def test_gex_fewer_strikes_than_max(make_spec, fake):
    fake.gex_response = sample_gex(n=3)
    out = make_spec(max_strikes=20).get_gamma_exposure("AAPL", "2099-01-16")
    assert [r["strike"] for r in out["strikes"]] == [85.0, 86.0, 87.0]


def test_gex_explicit_expiration_skips_options_call(make_spec, fake):
    make_spec().get_gamma_exposure("aapl", " 2099-02-20 ")
    assert [c[0] for c in fake.calls] == ["gex"]
    assert fake.calls[0] == ("gex", ("AAPL",), {"expiration": "2099-02-20"})


def test_gex_uses_next_expiry_when_expiration_is_none(make_spec, fake):
    out = make_spec().get_gamma_exposure("AAPL")
    assert [c[0] for c in fake.calls] == ["options", "gex"]
    assert fake.calls[1][2] == {"expiration": "2099-01-16"}
    assert out["expiration"] == "2099-01-16"


def test_gex_no_upcoming_expiry_raises(make_spec, fake):
    fake.options_response = {"symbol": "AAPL", "expirations": [{"expiration": "2020-01-17"}]}
    with pytest.raises(FlashAlphaToolError, match="No upcoming option expiration"):
        make_spec().get_gamma_exposure("AAPL")
    assert [c[0] for c in fake.calls] == ["options"]


def test_gex_empty_chain(make_spec, fake):
    fake.gex_response = sample_gex(n=0)
    out = make_spec().get_gamma_exposure("AAPL", "2099-01-16")
    assert out["strikes"] == []
    assert out["total_strikes"] == 0


def test_gex_without_time_zone_data_raises_tool_error(make_spec, fake, monkeypatch):
    from zoneinfo import ZoneInfoNotFoundError

    import llama_index.tools.flashalpha.base as base

    def no_tz(meta):
        raise ZoneInfoNotFoundError("No time zone found with key America/New_York")

    monkeypatch.setattr(base, "next_expiration", no_tz)
    with pytest.raises(FlashAlphaToolError, match="tzdata"):
        make_spec().get_gamma_exposure("AAPL")
    assert [c[0] for c in fake.calls] == ["options"]


def test_gex_flip_without_status_is_kept_and_not_filled_from_levels(make_spec, fake):
    response = sample_gex()
    del response["gamma_flip_status"]
    fake.gex_response = response
    out = make_spec().get_gamma_exposure("AAPL", "2099-01-16")
    assert out["gamma_flip"] == 101.5
    assert out["gamma_flip_status"] is None
    assert [c[0] for c in fake.calls] == ["gex"]


def test_gex_docstring_has_no_levels_fallback(make_spec):
    doc = make_spec().get_gamma_exposure.__doc__
    assert "read it from get_key_levels" not in doc
    assert "unverified" in doc


@pytest.mark.parametrize("bad", [42, 2099.0116, ["2099-01-16"]])
def test_non_string_expiration_rejected_before_any_call(make_spec, fake, bad):
    tools = {t.metadata.name: t for t in make_spec(tier="basic").to_tool_list()}
    for name in ("get_gamma_exposure", "get_max_pain"):
        with pytest.raises(FlashAlphaToolError, match="expiration"):
            tools[name].fn(symbol="AAPL", expiration=bad)
    assert fake.calls == []


def test_blank_expiration_means_omitted(make_spec, fake):
    make_spec(tier="basic").get_max_pain("AAPL", "  ")
    assert fake.calls[0] == ("max_pain", ("AAPL",), {"expiration": None})


def test_null_gamma_flip_is_kept(make_spec, fake):
    fake.gex_response = sample_gex(gamma_flip=None)
    out = make_spec().get_gamma_exposure("AAPL", "2099-01-16")
    assert "gamma_flip" in out and out["gamma_flip"] is None
    assert out["gamma_flip_status"] == "no_root"
    levels = make_spec().get_key_levels("AAPL")["levels"]
    assert "gamma_flip" in levels and levels["gamma_flip"] is None


# ----------------------------------------------------------- other tools


def test_option_expirations_dates_only_sorted(make_spec):
    out = make_spec().get_option_expirations("aapl")
    assert out == {
        "symbol": "AAPL",
        "expirations": ["2020-01-17", "2099-01-16", "2099-02-20"],
        "expiration_count": 3,
    }


def test_greeks_and_iv_pass_inputs(make_spec, fake):
    spec = make_spec()
    spec.get_bsm_greeks(100.0, 105.0, 30, 0.2, option_type="put")
    spec.get_implied_volatility(100.0, 100.0, 30, 2.5)
    assert fake.calls[0] == (
        "greeks",
        (),
        {"spot": 100.0, "strike": 105.0, "dte": 30, "sigma": 0.2, "type": "put"},
    )
    assert fake.calls[1] == (
        "iv",
        (),
        {"spot": 100.0, "strike": 100.0, "dte": 30, "price": 2.5, "type": "call"},
    )


def test_max_pain_keeps_strikes_nearest_max_pain(make_spec, fake):
    out = make_spec(tier="basic", max_strikes=5).get_max_pain("aapl")
    assert fake.calls[0] == ("max_pain", ("AAPL",), {"expiration": None})
    assert [r["strike"] for r in out["pain_curve"]] == [98.0, 99.0, 100.0, 101.0, 102.0]
    assert [r["strike"] for r in out["oi_by_strike"]] == [98.0, 99.0, 100.0, 101.0, 102.0]
    assert out["max_pain_strike"] == 100.0


def test_max_pain_sorted_below_the_cap(make_spec, fake):
    # The fake's pain_curve comes in descending strike order, 41 rows.
    out = make_spec(tier="basic", max_strikes=50).get_max_pain("AAPL")
    strikes = [r["strike"] for r in out["pain_curve"]]
    assert len(strikes) == 41
    assert strikes == sorted(strikes)


def test_exposure_summary(make_spec, fake):
    out = make_spec(tier="growth").get_exposure_summary("spy")
    assert out["symbol"] == "SPY"
    assert fake.calls[0] == ("exposure_summary", ("SPY",), {})


def test_empty_symbol_rejected(make_spec, fake):
    with pytest.raises(FlashAlphaToolError):
        make_spec().get_key_levels("  ")
    assert fake.calls == []


# ----------------------------------------------------- key and errors


def test_key_from_environment(monkeypatch):
    monkeypatch.setenv("FLASHALPHA_API_KEY", FAKE_KEY)
    spec = FlashAlphaToolSpec()
    assert spec._client.api_key == FAKE_KEY


def test_missing_key_raises():
    with pytest.raises(FlashAlphaToolError, match="FLASHALPHA_API_KEY"):
        FlashAlphaToolSpec()


def test_repr_masks_key(make_spec):
    spec = make_spec(tier="basic")
    for text in (repr(spec), str(spec), f"{spec}"):
        assert FAKE_KEY not in text
        assert "basic" in text
    assert "api_key" not in vars(spec)
    assert not hasattr(spec, "api_key")


def _assert_masked(err: FlashAlphaToolError) -> None:
    assert FAKE_KEY not in str(err)
    assert FAKE_KEY not in repr(err)
    assert err.__cause__ is None
    assert err.__suppress_context__ is True
    # The SDK exception, whose text can hold the key, is not kept either.
    assert err.__context__ is None


def test_key_is_stripped(monkeypatch):
    monkeypatch.setenv("FLASHALPHA_API_KEY", f"  {FAKE_KEY}\n")
    spec = FlashAlphaToolSpec()
    assert spec._client.api_key == FAKE_KEY


def test_key_with_line_break_inside_is_masked():
    bad = "fa_bad\nkey_0123456789"
    with pytest.raises(FlashAlphaToolError) as info:
        FlashAlphaToolSpec(api_key=bad)
    msg = str(info.value)
    assert bad not in msg
    assert repr(bad)[1:-1] not in msg
    assert "fa_bad" not in msg and "key_0123456789" not in msg
    assert info.value.__context__ is None
    assert info.value.__suppress_context__ is True


def test_mask_covers_escaped_and_url_encoded_forms():
    from urllib.parse import quote, quote_plus

    from llama_index.tools.flashalpha.base import _mask

    key = "fa_odd/key+with'quote\tand space"
    text = f"a {key} b {key!r} c {quote(key, safe='')} d {quote_plus(key)} e"
    out = _mask(text, key)
    for form in (key, repr(key)[1:-1], quote(key, safe=""), quote_plus(key)):
        assert form not in out
    assert "key+with" not in out and "fa_odd" not in out


def test_bad_tier_error_does_not_echo_the_value():
    with pytest.raises(ValueError) as info:
        FlashAlphaToolSpec(api_key=FAKE_KEY, tier=FAKE_KEY)
    assert FAKE_KEY not in str(info.value)
    assert "free" in str(info.value)


def test_readme_agent_example_constructs():
    """The README FunctionAgent example, with an offline mock LLM in place of OpenAI."""
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.llms import MockLLM

    spec = FlashAlphaToolSpec(api_key=FAKE_KEY)
    agent = FunctionAgent(
        tools=spec.to_tool_list(),
        llm=MockLLM(),
        system_prompt="You explain options analytics from the FlashAlpha tools.",
    )
    assert callable(agent.run)
    assert len(agent.tools) == 6


def test_auth_error_masks_key(make_spec, fake):
    fake.raise_exc = AuthenticationError(f"Invalid API key {FAKE_KEY}.", status_code=401)
    with pytest.raises(FlashAlphaToolError) as info:
        make_spec().get_key_levels("AAPL")
    _assert_masked(info.value)
    assert "***" in str(info.value)
    assert "401" in str(info.value)
    assert info.value.status_code == 401


def test_tier_error_names_plan_and_try_instead(make_spec, fake):
    fake.raise_exc = TierRestrictedError(
        "SPY needs the Basic plan or higher.",
        status_code=403,
        current_plan="Free",
        required_plan="Basic",
        response={
            "error": "symbol_not_in_free_universe",
            "try_instead": "/v1/exposure/gex/AAPL?expiration=YYYY-MM-DD",
        },
    )
    with pytest.raises(FlashAlphaToolError) as info:
        make_spec().get_gamma_exposure("SPY", "2099-01-16")
    err = info.value
    _assert_masked(err)
    text = str(err)
    assert "Required plan: Basic" in text
    assert "Current plan: Free" in text
    assert "Try instead: /v1/exposure/gex/AAPL" in text
    assert err.required_plan == "Basic"
    assert err.try_instead.startswith("/v1/exposure/gex/AAPL")


def test_tier_error_without_try_instead(make_spec, fake):
    fake.raise_exc = TierRestrictedError(
        "This endpoint requires the Growth plan or higher.",
        status_code=403,
        required_plan="Growth",
        response={"error": "tier_restricted", "required_plan": "Growth"},
    )
    with pytest.raises(FlashAlphaToolError) as info:
        make_spec(tier="growth").get_exposure_summary("AAPL")
    assert "Required plan: Growth" in str(info.value)
    assert "Try instead" not in str(info.value)
    assert info.value.try_instead is None


def test_not_found_error(make_spec, fake):
    fake.raise_exc = NotFoundError("No data for ZZZZ.", status_code=404)
    with pytest.raises(FlashAlphaToolError, match="404"):
        make_spec().get_key_levels("ZZZZ")


def test_network_error_masks_key(make_spec, fake):
    fake.raise_exc = requests.ConnectionError(f"failed for {FAKE_KEY}")
    with pytest.raises(FlashAlphaToolError) as info:
        make_spec().get_key_levels("AAPL")
    _assert_masked(info.value)
    assert "Could not reach" in str(info.value)


class _FakeResponse:
    def __init__(self, status: int, body: dict) -> None:
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)
        self.headers: dict = {}

    def json(self) -> dict:
        return self._body


def test_real_sdk_error_path_masks_key(monkeypatch):
    """The real flashalpha client, with its HTTP session replaced offline."""
    spec = FlashAlphaToolSpec(api_key=FAKE_KEY)
    seen: dict = {}

    def fake_get(url, params=None, timeout=None):
        seen["url"] = url
        seen["params"] = params
        return _FakeResponse(401, {"title": "Unauthorized", "status": 401, "detail": f"Invalid API key {FAKE_KEY}"})

    monkeypatch.setattr(spec._client._session, "get", fake_get)
    with pytest.raises(FlashAlphaToolError) as info:
        spec.get_key_levels("AAPL")
    _assert_masked(info.value)
    assert seen["url"].endswith("/v1/exposure/levels/AAPL")


def test_real_sdk_success_path(monkeypatch):
    spec = FlashAlphaToolSpec(api_key=FAKE_KEY, max_strikes=3)
    responses = {
        "/v1/options/AAPL": _FakeResponse(200, {"symbol": "AAPL", "expirations": [{"expiration": "2099-01-16"}]}),
        "/v1/exposure/gex/AAPL": _FakeResponse(200, sample_gex(n=10)),
    }
    seen: list = []

    def fake_get(url, params=None, timeout=None):
        path = url.split("lab.flashalpha.com", 1)[1]
        seen.append((path, params))
        return responses[path]

    monkeypatch.setattr(spec._client._session, "get", fake_get)
    out = spec.get_gamma_exposure("AAPL")
    assert seen[1] == ("/v1/exposure/gex/AAPL", {"expiration": "2099-01-16"})
    assert len(out["strikes"]) == 3


def test_fake_client_is_used(make_spec):
    assert isinstance(make_spec()._client, FakeClient)
