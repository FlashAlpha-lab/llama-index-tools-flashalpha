"""Shared fixtures. Every value here is synthetic Sample data, not API output."""

from __future__ import annotations

from typing import Any

import pytest

from llama_index.tools.flashalpha import FlashAlphaToolSpec

FAKE_KEY = "fa_test_sample_key_0123456789"


def sample_gex(n: int = 30, gamma_flip: float | None = 101.5) -> dict:
    """Sample data: a GEX response with ``n`` strikes around 100."""
    strikes = []
    for i in range(n):
        strike = 85.0 + i
        # Largest |net_gex| near 100, alternating sign.
        size = (n - abs(strike - 100.0)) * 1_000_000
        net = size if i % 2 == 0 else -size
        strikes.append(
            {
                "strike": strike,
                "call_gex": max(net, 0.0),
                "put_gex": min(net, 0.0),
                "net_gex": net,
                "call_oi": 1000 + i,
                "put_oi": 900 + i,
            }
        )
    # Shuffle the order deterministically, the tool must not rely on it.
    strikes = strikes[1::2] + strikes[0::2]
    return {
        "symbol": "AAPL",
        "underlying_price": 100.25,
        "as_of": "2099-01-02T15:00:00Z",
        "gamma_flip": gamma_flip,
        "gamma_flip_status": "available" if gamma_flip is not None else "no_root",
        "net_gex": 1_234_567.0,
        "net_gex_label": "positive",
        "strikes": strikes,
    }


SAMPLE_OPTIONS = {
    "symbol": "AAPL",
    "expirations": [
        {"expiration": "2099-02-20", "strikes": [95.0, 100.0, 105.0]},
        {"expiration": "2020-01-17", "strikes": [95.0, 100.0]},
        {"expiration": "2099-01-16", "strikes": [95.0, 100.0, 105.0]},
    ],
    "expiration_count": 3,
    "total_contracts": 16,
}

SAMPLE_LEVELS = {
    "symbol": "AAPL",
    "underlying_price": 100.25,
    "as_of": "2099-01-02T15:00:00Z",
    "levels": {
        "gamma_flip": None,
        "gamma_flip_status": "no_root",
        "max_positive_gamma": 105.0,
        "max_negative_gamma": 95.0,
        "call_wall": 105.0,
        "put_wall": 95.0,
        "highest_oi_strike": 100.0,
        "zero_dte_magnet": None,
    },
}


SAMPLE_QUOTE = {
    "ticker": "AAPL",
    "bid": 100.0,
    "ask": 100.5,
    "mid": 100.25,
    "lastPrice": 100.25,
    "lastUpdate": "2030-01-02T15:00:00Z",
}

SAMPLE_EXPECTED_MOVE = {
    "symbol": "AAPL",
    "underlying_price": 100.0,
    "as_of": "2030-01-02T15:00:00Z",
    "expected_moves": [
        {
            "expiry": "2030-01-18",
            "daysToExpiry": 16,
            "atmIv": 0.25,
            "expectedMove": 5.0,
            "expectedMovePct": 5.0,
            "lowerBound": 95.0,
            "upperBound": 105.0,
        },
        {
            "expiry": "2030-02-15",
            "daysToExpiry": 44,
            "atmIv": None,
            "expectedMove": 8.0,
            "expectedMovePct": 8.0,
            "lowerBound": 92.0,
            "upperBound": 108.0,
        },
    ],
}


class FakeClient:
    """Stands in for flashalpha.FlashAlpha. Records calls, returns Sample data."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.gex_response: dict = sample_gex()
        self.options_response: dict = SAMPLE_OPTIONS
        self.raise_exc: Exception | None = None

    def _record(self, name: str, args: tuple, kwargs: dict) -> None:
        self.calls.append((name, args, kwargs))
        if self.raise_exc is not None:
            raise self.raise_exc

    def exposure_levels(self, symbol: str) -> dict:
        self._record("exposure_levels", (symbol,), {})
        return dict(SAMPLE_LEVELS, symbol=symbol)

    def options(self, ticker: str) -> dict:
        self._record("options", (ticker,), {})
        return self.options_response

    def gex(self, symbol: str, *, expiration: str | None = None, min_oi: Any = None) -> dict:
        self._record("gex", (symbol,), {"expiration": expiration})
        return self.gex_response

    def greeks(self, **kwargs: Any) -> dict:
        self._record("greeks", (), kwargs)
        return {"theoretical_price": 2.5, "first_order": {"delta": 0.5}}

    def iv(self, **kwargs: Any) -> dict:
        self._record("iv", (), kwargs)
        return {"implied_volatility": 0.2, "implied_volatility_pct": 20.0}

    def max_pain(self, symbol: str, *, expiration: str | None = None) -> dict:
        self._record("max_pain", (symbol,), {"expiration": expiration})
        curve = [
            {"strike": 80.0 + i, "call_pain": i, "put_pain": 50 - i, "total_pain": 50}
            for i in range(41)
        ]
        oi = [{"strike": 80.0 + i, "call_oi": 10, "put_oi": 10} for i in range(41)]
        return {
            "symbol": symbol,
            "underlying_price": 100.25,
            "max_pain_strike": 100.0,
            "pain_curve": list(reversed(curve)),
            "oi_by_strike": oi,
        }

    def stock_quote(self, ticker: str) -> dict:
        self._record("stock_quote", (ticker,), {})
        return dict(SAMPLE_QUOTE, ticker=ticker)

    def expected_move(self, symbol: str, *, expiry: str | None = None) -> dict:
        self._record("expected_move", (symbol,), {"expiry": expiry})
        return dict(SAMPLE_EXPECTED_MOVE, symbol=symbol)

    def exposure_summary(self, symbol: str) -> dict:
        self._record("exposure_summary", (symbol,), {})
        return {"symbol": symbol, "regime": "unknown", "gamma_flip": None}


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see a real key from the environment."""
    monkeypatch.delenv("FLASHALPHA_API_KEY", raising=False)


@pytest.fixture
def fake() -> FakeClient:
    return FakeClient()


@pytest.fixture
def make_spec(fake: FakeClient):
    def _make(tier: str = "free", max_strikes: int = 20) -> FlashAlphaToolSpec:
        spec = FlashAlphaToolSpec(api_key=FAKE_KEY, tier=tier, max_strikes=max_strikes)
        spec._client = fake
        return spec

    return _make
