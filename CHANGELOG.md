# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-31

### Added

- First release of `llama-index-tools-flashalpha`, a LlamaIndex `BaseToolSpec` for the FlashAlpha options analytics API, built on the official `flashalpha` Python SDK.
- `FlashAlphaToolSpec(api_key=None, tier="free", max_strikes=20)`. The key comes from the argument or `FLASHALPHA_API_KEY` and is never shown in `repr` or in a tool schema. `spec_functions` is set per instance from `tier`.
- Free tools: `get_key_levels`, `get_option_expirations`, `get_gamma_exposure` (next expiry when `expiration` is omitted, trimmed to the `max_strikes` strikes with the largest |net GEX|, sorted by strike), `get_bsm_greeks`, `get_implied_volatility`.
- Basic tool: `get_max_pain`. Growth tool: `get_exposure_summary`.
- `FlashAlphaToolError`: API errors with the key masked. 403 errors name the required plan and `try_instead` when the API sends it.
- Offline tests with synthetic Sample data, CI on Python 3.10 to 3.13, `llms.txt`.
