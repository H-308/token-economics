"""What each model costs, and how fast it is.

Prices: dollars per million tokens, Claude API list prices (December 2026). Check
https://platform.claude.com/docs/en/about-claude/pricing before relying on them.

Speeds: used only by the simulated model (LLM_BACKEND=sim), which does not really wait. They are round,
made-up numbers with the right shape: a smaller model starts sooner and writes faster, and reading a prefix
from the cache is much faster than processing it again. With LLM_BACKEND=anthropic the time is measured.
"""

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"

PRICES = {
    #          input   output  cache read  cache write (5 min)
    HAIKU:    (0.10,   0.50,   0.01,       0.125),
    SONNET:   (2.00,  10.00,   0.10,       2.50),
    OPUS:     (4.00,  20.00,   0.20,       5.00),
}

# Simulated speed. first_token: fixed time before the first output token, in seconds.
# prefill_per_1k: seconds to process 1,000 input tokens that are NOT in the cache (cached ones: a tenth of that).
# out_per_s: output tokens per second.
SPEED = {
    HAIKU:  {"first_token": 0.30, "prefill_per_1k": 0.040, "out_per_s": 170},
    SONNET: {"first_token": 0.55, "prefill_per_1k": 0.120, "out_per_s": 75},
    OPUS:   {"first_token": 0.80, "prefill_per_1k": 0.200, "out_per_s": 48},
}

# The minimum prefix that can be cached on these models. A shorter prefix is silently not cached: no error,
# just cache_creation_input_tokens = 0.
MIN_CACHEABLE = 512


def cost_details(model: str, usage: dict) -> dict:
    """usage uses Langfuse's keys: input (uncached input only), output, cache_read_input_tokens,
    cache_creation_input_tokens. Returns the cost of each part and the total, in dollars."""
    p_in, p_out, p_read, p_write = PRICES.get(model, PRICES[SONNET])
    parts = {
        "input": usage.get("input", 0) * p_in,
        "output": usage.get("output", 0) * p_out,
        "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0) * p_read,
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0) * p_write,
    }
    parts = {k: round(v / 1_000_000, 8) for k, v in parts.items() if v}
    parts["total"] = round(sum(parts.values()), 8)
    return parts
