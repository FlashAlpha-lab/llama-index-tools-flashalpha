# llama-index-tools-flashalpha

LlamaIndex tools for options analytics: gamma exposure (GEX), dealer positioning key levels (call wall, put wall, gamma flip), Black-Scholes Greeks, implied volatility. `FlashAlphaToolSpec` gives a LlamaIndex agent tools for options Greeks, GEX by strike, the options chain expirations, stock quotes, max pain, the expected move per expiry and an exposure summary. The values come from the [FlashAlpha](https://flashalpha.com) options analytics API, which computes them on demand. Six tools run on a Free API key.

[![PyPI](https://img.shields.io/pypi/v/llama-index-tools-flashalpha.svg)](https://pypi.org/project/llama-index-tools-flashalpha/)
[![Python](https://img.shields.io/pypi/pyversions/llama-index-tools-flashalpha.svg)](https://pypi.org/project/llama-index-tools-flashalpha/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/FlashAlpha-lab/llama-index-tools-flashalpha/blob/main/LICENSE)

## Install

```bash
pip install llama-index-tools-flashalpha
```

This installs `llama-index-core` and the official [`flashalpha`](https://pypi.org/project/flashalpha/) Python SDK. Get an API key at [flashalpha.com](https://flashalpha.com) and set it in the environment:

```bash
export FLASHALPHA_API_KEY=YOUR_API_KEY
```

## Quickstart (Free key)

```python
from llama_index.tools.flashalpha import FlashAlphaToolSpec

spec = FlashAlphaToolSpec()  # reads FLASHALPHA_API_KEY, tier="free"
print(spec.get_key_levels("AAPL"))
```

Output (Sample data, synthetic values; real responses also carry `endpoint_version` and `data_as_of`):

```text
{'symbol': 'AAPL', 'underlying_price': 100.25, 'as_of': '2099-01-02T15:00:00Z',
 'levels': {'gamma_flip': 98.5, 'gamma_flip_status': 'available',
            'max_positive_gamma': 105.0, 'max_negative_gamma': 95.0,
            'call_wall': 105.0, 'put_wall': 95.0, 'highest_oi_strike': 100.0,
            'zero_dte_magnet': None}}
```

`call_wall` is the strike with the largest call GEX and `put_wall` the strike with the largest put GEX. `gamma_flip` is the underlying price where aggregate gamma exposure crosses from negative to positive. Treat it as a level only when `gamma_flip_status` is `"available"`. Otherwise it is an unverified level or null, and any level can be null.

### Stock quote (Free key)

```python
from llama_index.tools.flashalpha import FlashAlphaToolSpec

spec = FlashAlphaToolSpec()
quote = spec.get_stock_quote("AAPL")  # GET /stockquote/{ticker}
print(quote)
```

Output (Sample data, synthetic values):

```text
{'ticker': 'AAPL', 'bid': 100.0, 'ask': 100.5, 'mid': 100.25,
 'lastPrice': 100.25, 'lastUpdate': '2030-01-02T15:00:00Z'}
```

`mid` is `(bid + ask) / 2` and `lastPrice` equals `mid`: it is not a last-trade print. A stored last-trade price can replace a missing bid or ask, so the fields do not always show an observed two-sided market, and no spread-width check is applied before `mid` is computed. `lastUpdate` is the quote timestamp; outside trading hours the latest quote can be from an earlier session. ETF and index symbols need the Basic plan, as on every endpoint.

### GEX by strike (Free key)

GEX by strike for the next expiry, trimmed to the `max_strikes` strikes with the largest |net GEX| and sorted by strike:

```python
from llama_index.tools.flashalpha import FlashAlphaToolSpec

spec = FlashAlphaToolSpec(max_strikes=10)
gex = spec.get_gamma_exposure("AAPL")  # or expiration="YYYY-MM-DD"
print(gex["expiration"], gex["net_gex"], gex["gamma_flip_status"])
for row in gex["strikes"]:
    print(row["strike"], row["net_gex"])
```

Output (Sample data, synthetic values):

```text
2099-01-16 1234567.0 None
95.0 -12000000.0
100.0 30000000.0
...
```

GEX is dollars of dealer delta to hedge per 1% move in spot (`gamma x OI x multiplier x spot^2 x 0.01`, where `multiplier` is 100 for equities and ETFs and the contract multiplier for futures roots), with calls positive and puts negated. `gamma_flip_status` is `None` when the GEX response does not carry it: the flip in that response is then not certified, so treat it as unverified. The status from `get_key_levels` describes the flip in the levels response, not this expiry's.

### Expected move (Basic plan or higher)

```python
from llama_index.tools.flashalpha import FlashAlphaToolSpec

spec = FlashAlphaToolSpec(tier="basic")
move = spec.get_expected_move("AAPL")  # or expiry="YYYY-MM-DD"
for row in move["expected_moves"]:
    print(row["expiry"], row["daysToExpiry"], row["expectedMove"], row["lowerBound"], row["upperBound"])
```

Output (Sample data, synthetic values):

```text
2030-01-18 16 5.0 95.0 105.0
2030-02-15 44 8.0 92.0 108.0
```

The expected move comes from ATM implied volatility, one row per upcoming expiry in expiry order. The top-level keys are snake_case (`underlying_price`, `as_of`, `expected_moves`); the items use camelCase: `atmIv` is the ATM implied vol as a decimal (or `null` when it cannot be derived), `expectedMove` is the 1-sigma move in price terms, `expectedMovePct` is that move as a percent of spot, and `lowerBound` / `upperBound` are spot minus / plus `expectedMove`. It describes the range option prices imply, not a prediction. `expiry` is checked as a `YYYY-MM-DD` date before any request is sent. A Free key gets a `FlashAlphaToolError` with status 403 that names the Basic plan.

## Use it in an agent

The example uses the agent workflow API of current `llama-index-core` releases and an OpenAI model, so it needs an OpenAI key as well as the FlashAlpha key:

```bash
pip install -U llama-index-core llama-index-llms-openai
export OPENAI_API_KEY=YOUR_OPENAI_API_KEY
```

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI  # pip install llama-index-llms-openai
from llama_index.tools.flashalpha import FlashAlphaToolSpec

agent = FunctionAgent(
    tools=FlashAlphaToolSpec().to_tool_list(),
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="You explain options analytics from the FlashAlpha tools.",
)


async def main() -> None:
    response = await agent.run("What are the call wall, put wall and gamma flip for AAPL?")
    print(response)


asyncio.run(main())
```

Any LlamaIndex LLM that supports function calling works in place of `OpenAI`. The API key is held by the tool spec: it is never part of a tool schema, a tool description or the spec's `repr`.

## Tools and plans

Pass the plan of your key as `tier`, and the spec offers the tools that plan covers (`spec.spec_functions`, `spec.to_tool_list()`). Alpha and Enterprise keys use `tier="growth"`.

| Tool | Endpoint | Plan |
|------|----------|------|
| `get_key_levels(symbol)` | `GET /v1/exposure/levels/{symbol}` | Free |
| `get_option_expirations(symbol)` | `GET /v1/options/{ticker}` | Free |
| `get_gamma_exposure(symbol, expiration=None)` | `GET /v1/exposure/gex/{symbol}?expiration=` | Free (single expiry) |
| `get_bsm_greeks(spot, strike, dte, sigma, option_type="call")` | `GET /v1/pricing/greeks` | Free |
| `get_implied_volatility(spot, strike, dte, price, option_type="call")` | `GET /v1/pricing/iv` | Free |
| `get_stock_quote(symbol)` | `GET /stockquote/{ticker}` | Free |
| `get_max_pain(symbol, expiration=None)` | `GET /v1/maxpain/{symbol}` | Basic |
| `get_expected_move(symbol, expiry=None)` | `GET /v1/expected-move/{symbol}?expiry=` | Basic |
| `get_exposure_summary(symbol)` | `GET /v1/exposure/summary/{symbol}` | Growth |

```python
from llama_index.tools.flashalpha import FlashAlphaToolSpec

spec = FlashAlphaToolSpec()               # 6 tools on a Free key
spec = FlashAlphaToolSpec(tier="basic")   # 8 tools, adds get_max_pain and get_expected_move
spec = FlashAlphaToolSpec(tier="growth")  # 9 tools, adds get_exposure_summary
```

Plan notes from the [FlashAlpha API docs](https://flashalpha.com/docs):

- ETF and index symbols (SPY, QQQ, IWM, SPX, VIX, ...) need the Basic plan or higher. On Free, use single stocks such as AAPL, TSLA or NVDA.
- Futures symbols with the `=F` suffix (ES=F, NQ=F, GC=F) need the Growth plan or higher on every endpoint.
- A same-day (0DTE) expiration filter needs the Growth plan; users who subscribed before 2026-03-20 keep 0DTE access on their current plan. When `expiration` is omitted, `get_gamma_exposure` picks the next listed expiry after today's New York date, so on a Free key it works for a stock the Free plan covers, also when the market is closed.
- `get_max_pain` keeps the `max_strikes` rows of `pain_curve` and `oi_by_strike` nearest the max pain strike, sorted by strike.

## Errors

Every API error is raised as `FlashAlphaToolError`, with the API key masked. A 403 names the plan the call needs and, when the API sends one, a `try_instead` call the current plan covers:

```python
from llama_index.tools.flashalpha import FlashAlphaToolError, FlashAlphaToolSpec

try:
    FlashAlphaToolSpec().get_key_levels("SPY")
except FlashAlphaToolError as err:
    print(err)               # "FlashAlpha API error 403: ..." plus the plan hints the API sent
    print(err.status_code, err.required_plan, err.try_instead)
```

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests run offline with synthetic Sample data: a fake client, or the real SDK with an in-memory HTTP session.

## Links

- FlashAlpha: https://flashalpha.com
- API documentation: https://flashalpha.com/docs
- Glossary of metrics: https://flashalpha.com/docs/glossary.md
- Dealer positioning methodology: https://flashalpha.com/docs/dealer-positioning.md
- Python SDK: https://pypi.org/project/flashalpha/

Search words: LlamaIndex options tools, llama-index tools, gamma exposure, GEX, dealer gamma, dealer positioning, call wall, put wall, gamma flip, options Greeks, Black-Scholes, implied volatility, options chain, max pain, expected move, stock quote, bid ask mid, 0DTE, AI agent options data.

This package describes what the numbers mean and how they are computed. It is not investment advice.

## License

MIT, copyright FlashAlpha. See [LICENSE](https://github.com/FlashAlpha-lab/llama-index-tools-flashalpha/blob/main/LICENSE).
