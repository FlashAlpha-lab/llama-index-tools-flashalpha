"""FlashAlpha options analytics tools for LlamaIndex.

Gamma exposure (GEX), dealer positioning key levels (call wall, put wall, gamma
flip), Black-Scholes Greeks and implied volatility from the FlashAlpha API.

    from llama_index.tools.flashalpha import FlashAlphaToolSpec

    spec = FlashAlphaToolSpec()          # key from FLASHALPHA_API_KEY
    tools = spec.to_tool_list()          # pass to a LlamaIndex agent
"""

from llama_index.tools.flashalpha.base import FlashAlphaToolError, FlashAlphaToolSpec

__version__ = "0.1.0"

__all__ = ["FlashAlphaToolSpec", "FlashAlphaToolError", "__version__"]
