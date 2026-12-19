"""A simulated prompt cache, with the rules of the Claude API, for the simulated model.

The request is a sequence of blocks: tools, then system, then each message. A cache_control marker on a block
(or the top-level cache_control, which marks the last block) is a breakpoint: the prefix up to and including that
block may be written to the cache. A later request whose prefix is byte-for-byte the same, up to some block,
reads that part from the cache instead of processing it again.

- A prefix shorter than MIN_CACHEABLE tokens is never cached (silently: no error).
- An entry lives TTL seconds after it was last written or read.
- Entries belong to one model: a request to another model never reads them.
- One change anywhere in the prefix (a timestamp, an id, a reordered tool) and everything after it is a miss.

Prices of the three kinds of input are in research/pricing.py: a write costs 1.25x a normal input token, a read
a small fraction of it.
"""
import hashlib
import threading
import time

from research.pricing import MIN_CACHEABLE

TTL = 300.0
_store: dict[tuple[str, str], float] = {}
_lock = threading.Lock()


def reset() -> None:
    """A cold cache, e.g. before measuring another configuration."""
    with _lock:
        _store.clear()


def account(model: str, blocks: list[tuple[str, int]], breakpoints: list[int]) -> dict:
    """blocks: (text, tokens) in request order. breakpoints: indexes of the blocks that carry a cache marker.
    Returns {"input": uncached, "cache_read_input_tokens": ..., "cache_creation_input_tokens": ...}."""
    cum_tokens, cum_hash = [], []
    h, n = hashlib.sha256(), 0
    for text, toks in blocks:
        h.update(text.encode("utf-8"))
        h.update(b"\x00")
        n += toks
        cum_tokens.append(n)
        cum_hash.append(h.hexdigest())
    total = n
    marks = sorted(i for i in set(breakpoints) if 0 <= i < len(blocks) and cum_tokens[i] >= MIN_CACHEABLE)
    if not marks:
        return {"input": total, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    now = time.monotonic()
    with _lock:
        # the longest prefix (at any block boundary up to the last marker) that is in the cache and still alive
        hit = -1
        for j in range(marks[-1], -1, -1):
            exp = _store.get((model, cum_hash[j]))
            if exp is not None and exp > now:
                hit = j
                break
        read = cum_tokens[hit] if hit >= 0 else 0
        if hit >= 0:
            _store[(model, cum_hash[hit])] = now + TTL          # a read refreshes the entry
        new = [i for i in marks if i > hit]
        for i in new:
            _store[(model, cum_hash[i])] = now + TTL
        written = (cum_tokens[new[-1]] - read) if new else 0
    return {"input": total - read - written, "cache_read_input_tokens": read, "cache_creation_input_tokens": written}
