# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2027-01-01

### Added

- `get_stock_quote(symbol)`: `GET /stockquote/{ticker}` through `client.stock_quote`, Free plan. Returns ticker, bid, ask, mid, lastPrice and lastUpdate. The docstring the agent reads gives the API's caveats: lastPrice equals mid, a stored last-trade price can replace a missing side, no spread-width check, and outside trading hours the quote can be from an earlier session.
- `get_expected_move(symbol, expiry=None)`: `GET /v1/expected-move/{symbol}` through `client.expected_move`, Basic plan or higher. `expiry` is checked as a real `YYYY-MM-DD` date before any request. Items in `expected_moves` are camelCase (expiry, daysToExpiry, atmIv, expectedMove, expectedMovePct, lowerBound, upperBound). A 403 always names the Basic plan, also when the API does not send `required_plan`.
- Keywords: stock quote, expected move, llamaindex tools.

### Changed

- Tools per tier: `free` has 6 (the 5 earlier tools plus `get_stock_quote`), `basic` has 8 (adds `get_max_pain` and `get_expected_move`), `growth` has 9 (adds `get_exposure_summary`). The earlier tools keep their names and order.
- `flashalpha>=1.8.1` (was `>=1.6.0`): the release these tools were tested with.

## [0.1.0] - 2026-12-31

### Added

- First release of `llama-index-tools-flashalpha`, a LlamaIndex `BaseToolSpec` for the FlashAlpha options analytics API, built on the official `flashalpha` Python SDK.
- `FlashAlphaToolSpec(api_key=None, tier="free", max_strikes=20)`. The key comes from the argument or `FLASHALPHA_API_KEY` and is never shown in `repr` or in a tool schema. `spec_functions` is set per instance from `tier`.
- Free tools: `get_key_levels`, `get_option_expirations`, `get_gamma_exposure` (next expiry when `expiration` is omitted, trimmed to the `max_strikes` strikes with the largest |net GEX|, sorted by strike), `get_bsm_greeks`, `get_implied_volatility`.
- Basic tool: `get_max_pain`. Growth tool: `get_exposure_summary`.
- `FlashAlphaToolError`: API errors with the key masked. 403 errors name the required plan and `try_instead` when the API sends it.
- Offline tests with synthetic Sample data, CI on Python 3.10 to 3.13, `llms.txt`.
