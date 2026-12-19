"""The configurations bench.py measures. A configuration is everything about how the agent runs that is not
the prompt: which model, whether the prompt cache is on, and whether a router picks the model.

    python bench.py --config baseline
    python bench.py --config cached,routed

Add your own: a new entry here, then python bench.py --config <name>.
"""
from research.pricing import HAIKU, OPUS, SONNET

CONFIGS = {
    # what runs in production today: Sonnet for everything, no cache
    "baseline": {"model": SONNET, "cache": False, "router": None},
    # the same, with the prompt cache (step 2)
    "cached":   {"model": SONNET, "cache": True,  "router": None},
    # one model for everything: the cheap one and the strong one (step 3: where does each fail?)
    "haiku":    {"model": HAIKU,  "cache": True,  "router": None},
    "opus":     {"model": OPUS,   "cache": True,  "router": None},
    # route(question) in research/router.py picks Haiku or Sonnet before running (step 3a)
    "routed":   {"model": None,   "cache": True,  "router": "rules"},
    # Haiku first; needs_escalation() decides whether to run again on Sonnet (step 3b)
    "cascade":  {"model": None,   "cache": True,  "router": "cascade"},
}


def get_config(name: str) -> dict:
    if name not in CONFIGS:
        raise SystemExit(f"no configuration {name!r}. Known: {', '.join(CONFIGS)}")
    return {"name": name, **CONFIGS[name]}

# What runs in production. The gate checks this one; changing it is the change a PR proposes.
ACTIVE = "routed"   # lesson 5: routed passes the quality gate and the budget (was "baseline")
