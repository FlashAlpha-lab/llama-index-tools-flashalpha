"""FlashAlpha tool spec for LlamaIndex: gamma exposure, key levels, Greeks, IV,
stock quotes and expected move.

Every tool calls the FlashAlpha API (https://flashalpha.com/docs) through the
official ``flashalpha`` Python SDK. Values are computed on demand by the API at
request time; nothing is bundled with this package.
"""

# No ``from __future__ import annotations`` here: LlamaIndex builds each tool's
# JSON schema from the real annotations, and string annotations such as
# ``Literal["call", "put"]`` cannot be resolved from its module.

import os
import re
from datetime import date
from typing import Any, Literal
from urllib.parse import quote, quote_plus
from zoneinfo import ZoneInfoNotFoundError

import requests
from flashalpha import FlashAlpha, FlashAlphaError, TierRestrictedError
from flashalpha.cli import next_expiration
from llama_index.core.tools.tool_spec.base import BaseToolSpec

Tier = Literal["free", "basic", "growth"]

ENV_KEY = "FLASHALPHA_API_KEY"

FREE_FUNCTIONS: list[str] = [
    "get_key_levels",
    "get_option_expirations",
    "get_gamma_exposure",
    "get_bsm_greeks",
    "get_implied_volatility",
    "get_stock_quote",
]
BASIC_FUNCTIONS: list[str] = FREE_FUNCTIONS + ["get_max_pain", "get_expected_move"]
GROWTH_FUNCTIONS: list[str] = BASIC_FUNCTIONS + ["get_exposure_summary"]

TIER_FUNCTIONS: dict[str, list[str]] = {
    "free": FREE_FUNCTIONS,
    "basic": BASIC_FUNCTIONS,
    "growth": GROWTH_FUNCTIONS,
}

_MASK = "***"


class FlashAlphaToolError(Exception):
    """An error from the FlashAlpha API, safe to show to a user or an LLM.

    The API key is masked in the message. ``status_code`` is the HTTP status
    when there was one. For a 403, ``required_plan``, ``current_plan`` and
    ``try_instead`` carry the API's hints when it sent them.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        required_plan: str | None = None,
        current_plan: str | None = None,
        try_instead: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.required_plan = required_plan
        self.current_plan = current_plan
        self.try_instead = try_instead


def _mask(text: Any, secret: str | None) -> str:
    """Return ``text`` as a string with every occurrence of ``secret`` masked.

    The repr-escaped and URL-encoded forms of the key are masked too, since an
    exception message can show the key in either form.
    """
    out = str(text)
    if secret:
        forms = {secret, repr(secret)[1:-1], quote(secret, safe=""), quote_plus(secret)}
        for form in sorted(forms, key=len, reverse=True):
            if form:
                out = out.replace(form, _MASK)
    return out


def _expiration(expiration: Any) -> str | None:
    """Return a stripped expiry date, or None when it is omitted or blank."""
    if expiration is None:
        return None
    if not isinstance(expiration, str):
        raise FlashAlphaToolError("expiration must be a yyyy-MM-dd date string or null")
    return expiration.strip() or None


_EXPIRY_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_EXPIRY_ERROR = "expiry must be a YYYY-MM-DD date string such as 2030-01-18, or null"


def _expiry(expiry: Any) -> str | None:
    """Return a checked YYYY-MM-DD expiry, or None when it is omitted or blank.

    The value is never echoed in the error, so a misplaced key cannot show up.
    """
    if expiry is None:
        return None
    if not isinstance(expiry, str):
        raise FlashAlphaToolError(_EXPIRY_ERROR)
    value = expiry.strip()
    if not value:
        return None
    if not _EXPIRY_RE.fullmatch(value):
        raise FlashAlphaToolError(_EXPIRY_ERROR)
    valid = True
    try:
        date.fromisoformat(value)
    except ValueError:
        valid = False
    if not valid:
        raise FlashAlphaToolError(_EXPIRY_ERROR)
    return value


def _symbol(symbol: str) -> str:
    """Normalise a ticker: strip spaces and upper-case it."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise FlashAlphaToolError("symbol must be a non-empty ticker such as 'AAPL'")
    return symbol.strip().upper()


def _abs_net_gex(row: dict) -> float:
    value = row.get("net_gex")
    try:
        return abs(float(value))
    except (TypeError, ValueError):
        return 0.0


def _strike_key(row: dict) -> float:
    try:
        return float(row.get("strike"))
    except (TypeError, ValueError):
        return float("inf")


class FlashAlphaToolSpec(BaseToolSpec):
    """LlamaIndex tools for FlashAlpha options analytics.

    Gamma exposure (GEX) by strike, dealer positioning key levels (call wall,
    put wall, gamma flip), Black-Scholes Greeks, implied volatility, stock
    quotes, max pain and the expected move per expiry. The tools offered
    depend on ``tier``, the FlashAlpha plan of the key:

    - ``"free"``: get_key_levels, get_option_expirations, get_gamma_exposure,
      get_bsm_greeks, get_implied_volatility, get_stock_quote.
    - ``"basic"``: the Free tools plus get_max_pain and get_expected_move.
    - ``"growth"``: the Basic tools plus get_exposure_summary. Alpha and
      Enterprise keys use ``"growth"``.

    Args:
        api_key: FlashAlpha API key. When None, it is read from the
            ``FLASHALPHA_API_KEY`` environment variable.
        tier: The plan of the key: ``"free"``, ``"basic"`` or ``"growth"``.
        max_strikes: How many strikes get_gamma_exposure (and get_max_pain)
            return at most.
    """

    spec_functions = list(FREE_FUNCTIONS)

    def __init__(
        self,
        api_key: str | None = None,
        tier: Tier = "free",
        max_strikes: int = 20,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(ENV_KEY)
        if not key or not str(key).strip():
            raise FlashAlphaToolError(
                f"No FlashAlpha API key: pass api_key or set {ENV_KEY}. "
                "Get a key at https://flashalpha.com"
            )
        tier_name = str(tier).strip().lower()
        if tier_name not in TIER_FUNCTIONS:
            # The given value is not echoed: a misplaced key must not show up here.
            raise ValueError(f"tier must be one of {sorted(TIER_FUNCTIONS)}")
        if isinstance(max_strikes, bool) or not isinstance(max_strikes, int) or max_strikes < 1:
            raise ValueError("max_strikes must be a positive integer")

        # A key read from a file or an environment variable often ends in a
        # line break, which cannot be sent as a header.
        self.__api_key = str(key).strip()
        error: FlashAlphaToolError | None = None
        try:
            self._client = FlashAlpha(self.__api_key)
        except ValueError as exc:
            error = FlashAlphaToolError(_mask(exc, self.__api_key))
        if error is not None:
            # Raised outside the except block so the original exception is not
            # kept as __context__ either.
            raise error from None
        self.tier: str = tier_name
        self.max_strikes: int = max_strikes
        self.spec_functions = list(TIER_FUNCTIONS[tier_name])

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(tier={self.tier!r}, "
            f"max_strikes={self.max_strikes!r}, api_key='***')"
        )

    __str__ = __repr__

    # ------------------------------------------------------------------ helpers

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Call one SDK method and turn its errors into FlashAlphaToolError.

        The new error is raised outside the except block, so the SDK exception
        (whose text or response body can hold the key) is neither its
        __cause__ nor its __context__.
        """
        error: FlashAlphaToolError
        try:
            return getattr(self._client, method)(*args, **kwargs)
        except FlashAlphaError as exc:
            error = self._tool_error(exc)
        except requests.RequestException as exc:
            error = FlashAlphaToolError(
                "Could not reach the FlashAlpha API: "
                + _mask(f"{type(exc).__name__}: {exc}", self.__api_key)
            )
        raise error from None

    def _call_needing(self, plan: str, method: str, *args: Any, **kwargs: Any) -> Any:
        """Like _call, for an endpoint that needs ``plan`` or higher.

        When the API answers 403 without naming a required plan, the error
        names ``plan``, so the caller always learns which plan the tool needs.
        """
        error: FlashAlphaToolError | None = None
        try:
            return self._call(method, *args, **kwargs)
        except FlashAlphaToolError as exc:
            if exc.status_code != 403 or exc.required_plan:
                raise
            error = FlashAlphaToolError(
                f"{exc} Required plan: {plan} or higher.",
                status_code=exc.status_code,
                required_plan=plan,
                current_plan=exc.current_plan,
                try_instead=exc.try_instead,
            )
        raise error from None

    def _tool_error(self, exc: FlashAlphaError) -> FlashAlphaToolError:
        key = self.__api_key
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "response", None)
        body = body if isinstance(body, dict) else {}
        parts = [f"FlashAlpha API error {status}:" if status else "FlashAlpha API error:"]
        parts.append(_mask(exc, key))
        required = current = try_instead = None
        if isinstance(exc, TierRestrictedError) or status == 403:
            required = getattr(exc, "required_plan", None) or body.get("required_plan")
            current = getattr(exc, "current_plan", None) or body.get("current_plan")
            try_instead = body.get("try_instead")
            if required:
                parts.append(f"Required plan: {_mask(required, key)}.")
            if current:
                parts.append(f"Current plan: {_mask(current, key)}.")
            if try_instead:
                parts.append(f"Try instead: {_mask(try_instead, key)}")
        return FlashAlphaToolError(
            " ".join(parts),
            status_code=status,
            required_plan=_mask(required, key) if required else None,
            current_plan=_mask(current, key) if current else None,
            try_instead=_mask(try_instead, key) if try_instead else None,
        )

    # -------------------------------------------------------------- Free tools

    def get_key_levels(self, symbol: str) -> dict:
        """Dealer positioning key levels for one stock (FlashAlpha Free plan).

        Returns symbol, underlying_price, as_of and a levels dict: gamma_flip,
        call_wall (strike with the largest call GEX), put_wall (largest put
        GEX), max_positive_gamma, max_negative_gamma, highest_oi_strike,
        zero_dte_magnet. Any level can be null. Treat gamma_flip as a level only
        when gamma_flip_status is "available"; otherwise it is unverified or
        null. ETF and index symbols (SPY, QQQ, SPX) need the Basic plan and
        futures (ES=F) need Growth; on Free use single stocks such as AAPL.

        Args:
            symbol (str): Underlying ticker, for example "AAPL".
        """
        return self._call("exposure_levels", _symbol(symbol))

    def get_option_expirations(self, symbol: str) -> dict:
        """List the option expiration dates of a symbol (FlashAlpha Free plan).

        Returns symbol, expirations (yyyy-MM-dd dates, earliest first) and
        expiration_count. Use a date from this list as the expiration of
        get_gamma_exposure. ETF and index symbols need the Basic plan.

        Args:
            symbol (str): Underlying ticker, for example "AAPL".
        """
        meta = self._call("options", _symbol(symbol))
        rows = meta.get("expirations") or []
        dates: list[str] = []
        for row in rows:
            value = row.get("expiration") if isinstance(row, dict) else row
            if isinstance(value, str) and value and value not in dates:
                dates.append(value)
        dates.sort()
        return {
            "symbol": meta.get("symbol", _symbol(symbol)),
            "expirations": dates,
            "expiration_count": len(dates),
        }

    def get_gamma_exposure(self, symbol: str, expiration: str | None = None) -> dict:
        """Gamma exposure (GEX) by strike for one expiry (FlashAlpha Free plan).

        Returns symbol, underlying_price, expiration, net_gex, gamma_flip,
        gamma_flip_status, total_strikes and strikes: the strikes with the
        largest |net_gex|, sorted by strike. GEX is dollars of dealer delta to
        hedge per 1% move in spot. Treat gamma_flip as a level only when
        gamma_flip_status is "available"; when gamma_flip_status is null the
        response did not certify it, so treat it as unverified. When expiration
        is omitted, the next listed expiry after today (New York date) is used.
        ETF and index symbols need the Basic plan; futures (ES=F) and a
        same-day (0DTE) expiry need Growth.

        Args:
            symbol (str): Underlying ticker, for example "AAPL".
            expiration (str | None): Expiry as yyyy-MM-dd, or None for the next one.
        """
        sym = _symbol(symbol)
        expiry = _expiration(expiration)
        if not expiry:
            meta = self._call("options", sym)
            tz_missing = False
            try:
                expiry = next_expiration(meta)
            except ZoneInfoNotFoundError:
                # Windows has no system time zone database: it comes from tzdata.
                expiry, tz_missing = None, True
            if tz_missing:
                raise FlashAlphaToolError(
                    "No time zone data for America/New_York to find the next "
                    "expiration: run pip install tzdata, or pass expiration."
                ) from None
            if not expiry:
                raise FlashAlphaToolError(
                    f"No upcoming option expiration is listed for {sym}."
                )
        data = self._call("gex", sym, expiration=expiry)
        rows = [r for r in (data.get("strikes") or []) if isinstance(r, dict)]
        top = sorted(rows, key=_abs_net_gex, reverse=True)[: self.max_strikes]
        top.sort(key=_strike_key)
        return {
            "symbol": data.get("symbol", sym),
            "underlying_price": data.get("underlying_price"),
            "as_of": data.get("as_of"),
            "expiration": data.get("expiration") or expiry,
            "net_gex": data.get("net_gex"),
            "gamma_flip": data.get("gamma_flip"),
            "gamma_flip_status": data.get("gamma_flip_status"),
            "total_strikes": len(rows),
            "strikes": top,
        }

    def get_bsm_greeks(
        self,
        spot: float,
        strike: float,
        dte: float,
        sigma: float,
        option_type: Literal["call", "put"] = "call",
    ) -> dict:
        """Black-Scholes-Merton price and Greeks for one option (FlashAlpha Free plan).

        Pure calculation from the inputs, no market data. Returns
        theoretical_price, first_order (delta, gamma, theta per day, vega per
        1 vol point, rho), second_order (vanna, charm, vomma, dual_delta),
        third_order (speed, zomma, color, ultima) and additional (lambda, veta).

        Args:
            spot (float): Underlying price.
            strike (float): Strike price.
            dte (float): Days to expiration.
            sigma (float): Annualised implied volatility as a decimal, 0.18 = 18%.
            option_type (str): "call" or "put".
        """
        return self._call(
            "greeks", spot=spot, strike=strike, dte=dte, sigma=sigma, type=option_type
        )

    def get_implied_volatility(
        self,
        spot: float,
        strike: float,
        dte: float,
        price: float,
        option_type: Literal["call", "put"] = "call",
    ) -> dict:
        """Implied volatility from an option price (FlashAlpha Free plan).

        Pure calculation from the inputs, no market data. Returns
        implied_volatility (decimal, 0.18 = 18%) and implied_volatility_pct.
        A price outside the arbitrage-free range gives an error.

        Args:
            spot (float): Underlying price.
            strike (float): Strike price.
            dte (float): Days to expiration.
            price (float): Option price, for example the mid.
            option_type (str): "call" or "put".
        """
        return self._call(
            "iv", spot=spot, strike=strike, dte=dte, price=price, type=option_type
        )

    def get_stock_quote(self, symbol: str) -> dict:
        """Latest stock quote for one symbol (FlashAlpha Free plan).

        Returns ticker, bid, ask, mid ((bid + ask) / 2), lastPrice and
        lastUpdate (the quote timestamp). lastPrice equals mid: it is not a
        last-trade print. A stored last-trade price can replace a missing bid
        or ask, so the fields are not always an observed two-sided market. No
        spread-width check is applied before mid is computed. Outside trading
        hours the latest quote can be from an earlier session. ETF and index
        symbols (SPY, QQQ, SPX) need the Basic plan and futures (ES=F) need
        Growth; on Free use single stocks such as AAPL.

        Args:
            symbol (str): Stock ticker, for example "AAPL".
        """
        return self._call("stock_quote", _symbol(symbol))

    # ------------------------------------------------------------- Basic tools

    def get_max_pain(self, symbol: str, expiration: str | None = None) -> dict:
        """Max pain for a symbol (FlashAlpha Basic plan or higher).

        Max pain is the strike where the total intrinsic value paid to option
        holders at expiry is smallest. Returns max_pain_strike, distance from
        spot, put_call_oi_ratio, dealer_alignment (gamma_flip, call_wall,
        put_wall), pin_probability (0-100 score) and, with no expiration,
        max_pain_by_expiration. pain_curve and oi_by_strike keep the strikes
        nearest max_pain_strike, sorted by strike.

        Args:
            symbol (str): Underlying ticker, for example "SPY".
            expiration (str | None): Expiry as yyyy-MM-dd, or None for the full chain.
        """
        sym = _symbol(symbol)
        expiry = _expiration(expiration)
        data = dict(self._call("max_pain", sym, expiration=expiry))
        center = data.get("max_pain_strike")
        for field in ("pain_curve", "oi_by_strike"):
            rows = data.get(field)
            if not isinstance(rows, list):
                continue
            try:
                mid = float(center)
            except (TypeError, ValueError):
                mid = None
            rows = [r for r in rows if isinstance(r, dict)]
            if mid is not None and len(rows) > self.max_strikes:
                rows = sorted(rows, key=lambda r: abs(_strike_key(r) - mid))
            kept = rows[: self.max_strikes]
            kept.sort(key=_strike_key)
            data[field] = kept
        return data

    def get_expected_move(self, symbol: str, expiry: str | None = None) -> dict:
        """Expected move per expiry from ATM implied volatility (FlashAlpha Basic plan or higher).

        Returns symbol, underlying_price, as_of and expected_moves, ordered by
        expiry. Items in expected_moves use camelCase: expiry, daysToExpiry
        (calendar days), atmIv (ATM implied vol as a decimal, or null when it
        cannot be derived), expectedMove (the 1-sigma move in price terms),
        expectedMovePct (expectedMove as a percent of spot), lowerBound (spot
        minus expectedMove) and upperBound (spot plus expectedMove). It
        describes the range implied by option prices, not a prediction. A Free
        key gets a 403 naming the Basic plan.

        Args:
            symbol (str): Underlying ticker, for example "AAPL".
            expiry (str | None): One expiry as YYYY-MM-DD, or None for every upcoming expiry.
        """
        sym = _symbol(symbol)
        checked = _expiry(expiry)
        return self._call_needing("Basic", "expected_move", sym, expiry=checked)

    # ------------------------------------------------------------ Growth tools

    def get_exposure_summary(self, symbol: str) -> dict:
        """Full exposure summary for a symbol (FlashAlpha Growth plan or higher).

        Returns net GEX, DEX, VEX and CHEX totals (exposures), gamma_flip and
        gamma_flip_status, regime (positive_gamma, negative_gamma or unknown),
        interpretation (text notes under gamma, vanna and charm), hedging_estimate (estimated dealer hedging for a
        1% move up or down) and the zero_dte share of GEX. Treat gamma_flip as a
        level only when gamma_flip_status is "available".

        Args:
            symbol (str): Underlying ticker, for example "SPY".
        """
        return self._call("exposure_summary", _symbol(symbol))
