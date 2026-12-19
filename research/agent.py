"""The research agent: a model, two tools (search, fetch) and a loop.

    from research.agent import research
    out = research("מה השתנה באחריות על הסוללה בין 2023 ל־2025?", config={"model": "claude-sonnet-5-5",
                                                                      "cache": True, "router": None})

The result is a dict. The evaluators read it:
    report        the answer, with [n] citations and a "מקורות:" list
    citations     [{"n": 1, "doc_id": ..., "url": ...}], parsed from the "מקורות:" list
    fetched       the doc_ids the agent really opened, recorded by the tool code (not what the model says)
    searched      the doc_ids that appeared in search results
    cost_usd      the whole run, in dollars
    latency_s     the whole run, in seconds: every model call, plus the tools (the tools of one step run in parallel)
    tokens        {"input": uncached, "cache_read": ..., "cache_write": ..., "output": ...}
    models        the model of each attempt (a cascade may have two), escalated (True/False) and why
    llm_calls, trace_id

The whole run is one Langfuse trace: an agent observation, a generation per model call, a tool per tool call.
"""
import hashlib
import json
import random
import re

from research.config import LLM_BACKEND, MODEL
from research.corpus import corpus
from research.llm import build_request, make_llm
from research.pricing import HAIKU, SONNET, cost_details
from research.prompts import ACTIVE, first_message, system_prompt
from research.router import needs_escalation, route
from research.tracing import get_langfuse

MAX_STEPS = 6
TOOL_TIME = {"search": 0.25, "fetch": 0.35}   # simulated seconds per tool call (the real backend measures)
DEFAULT_CONFIG = {"name": "baseline", "model": MODEL, "cache": False, "router": None}

TOOLS = [
    {"name": "search", "description": "Search the company documents and the web. Returns up to 5 results: "
                                      "doc_id, title, url and a one-line snippet.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "fetch", "description": "Open one document by doc_id and return its full text, with its url, status "
                                     "(current or superseded) and update date.",
     "input_schema": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}},
]

SOURCE_LINE = re.compile(r"^\s*\[(\d+)\]\s*([\w\-./:]+)", re.M)


def parse_citations(report: str) -> list[dict]:
    """The "מקורות:" list -> [{"n", "doc_id", "url"}]. A doc_id that does not exist keeps url "" (a made-up source)."""
    _, _, tail = report.partition("מקורות:")
    out = []
    for n, ref in SOURCE_LINE.findall(tail):
        ref = ref.rstrip(".,")
        doc = corpus().docs.get(ref) or next((d for d in corpus().docs.values() if d.url == ref), None)
        out.append({"n": int(n), "doc_id": doc.id if doc else ref, "url": doc.url if doc else ""})
    return out


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _attempt(question: str, model: str, cache: bool, prompt_version: str, seed, backend: str, lf) -> dict:
    """One run of the loop on one model."""
    rng = random.Random(_seed(question, prompt_version, seed)) if seed is not None else random.Random()
    clock = random.Random(_seed(question, prompt_version, seed, model, "clock")) if seed is not None else random.Random()
    run_id = f"{random.Random(_seed(question, seed, model, 'run')).getrandbits(32):08x}"
    llm = make_llm(backend, model, rng=rng, clock_rng=clock)
    system = system_prompt(prompt_version, run_id)
    messages: list[dict] = [{"role": "user", "content": first_message(question, run_id)}]
    fetched, searched, pages = [], [], {}
    cost, calls, report, seconds = 0.0, 0, "", 0.0
    toks = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    first_read = None

    for _ in range(MAX_STEPS):
        req = build_request(model, system, messages, TOOLS, cache)
        with lf.start_as_current_observation(as_type="generation", name="research-llm", model=model,
                                             input=messages[-1]["content"]) as gen:
            resp = llm.complete(req)
            costs = cost_details(model, resp.usage)
            gen.update(output=resp.content, usage_details=resp.usage, cost_details=costs,
                       metadata={"latency_s": resp.latency_s, "cache": cache})
        cost += costs["total"]
        seconds += resp.latency_s
        calls += 1
        toks["input"] += resp.usage.get("input", 0)
        toks["cache_read"] += resp.usage.get("cache_read_input_tokens", 0)
        toks["cache_write"] += resp.usage.get("cache_creation_input_tokens", 0)
        toks["output"] += resp.usage.get("output", 0)
        if first_read is None:
            first_read = resp.usage.get("cache_read_input_tokens", 0)
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b["type"] == "tool_use"]
        if not uses:
            report = "\n".join(b["text"] for b in resp.content if b["type"] == "text").strip()
            break
        results, step_time = [], 0.0
        for b in uses:
            with lf.start_as_current_observation(as_type="tool", name=b["name"], input=b["input"]) as span:
                step_time = max(step_time, TOOL_TIME.get(b["name"], 0.3) * clock.lognormvariate(0, 0.3))
                try:
                    if b["name"] == "search":
                        hits = corpus().search(b["input"]["query"])
                        searched += [h["doc_id"] for h in hits]
                        content = json.dumps(hits, ensure_ascii=False)
                    else:
                        content = corpus().fetch(b["input"]["doc_id"])
                        fetched.append(b["input"]["doc_id"])
                        pages[b["input"]["doc_id"]] = content
                    span.update(output=content)
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": content})
                except Exception as e:     # an unknown doc_id, for example
                    span.update(level="ERROR", status_message=str(e))
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": str(e),
                                    "is_error": True})
        seconds += step_time if backend != "anthropic" else 0.0     # the real backend: tools take ~0 here
        messages.append({"role": "user", "content": results})
    else:
        report = "לא הספקתי לסיים את המחקר."
    return {"report": report, "fetched": list(dict.fromkeys(fetched)), "searched": list(dict.fromkeys(searched)),
            "pages": pages, "cost": cost, "seconds": seconds, "calls": calls, "tokens": toks,
            "first_read": first_read or 0, "model": model}


def research(question: str, prompt_version: str = ACTIVE, seed=None, backend: str = LLM_BACKEND,
             config: dict | None = None) -> dict:
    config = {**DEFAULT_CONFIG, **(config or {})}
    lf = get_langfuse()
    with lf.start_as_current_observation(as_type="agent", name="research-agent", input={"question": question},
                                         metadata={"prompt_version": prompt_version, "backend": backend,
                                                   "config": config["name"]}) as root:
        escalated, why = False, ""
        if config["router"] == "cascade":
            attempts = [_attempt(question, HAIKU, config["cache"], prompt_version, seed, backend, lf)]
            first = {"question": question, "report": attempts[0]["report"], "fetched": attempts[0]["fetched"],
                     "citations": parse_citations(attempts[0]["report"])}
            escalated, why = needs_escalation(first)
            if escalated:
                attempts.append(_attempt(question, SONNET, config["cache"], prompt_version, seed, backend, lf))
        else:
            model = route(question) if config["router"] == "rules" else config["model"]
            attempts = [_attempt(question, model, config["cache"], prompt_version, seed, backend, lf)]
        final = attempts[-1]
        # The pages the agent really opened, on the agent observation, so that a managed judge in Langfuse
        # (e.g. "Check Answer Groundedness") can map {{context}} to metadata.sources instead of to the question.
        sources = "\n\n".join(f"[{d}]\n{t}" for d, t in final["pages"].items()) or "(the agent opened no pages)"
        tokens = {k: sum(a["tokens"][k] for a in attempts) for k in attempts[0]["tokens"]}
        root.update(output=final["report"], metadata={
            "prompt_version": prompt_version, "backend": backend, "config": config["name"], "sources": sources,
            "models": [a["model"] for a in attempts], "escalated": escalated, "escalation_reason": why,
            "latency_s": round(sum(a["seconds"] for a in attempts), 3), "tokens": tokens})
        trace_id = lf.get_current_trace_id()

    return {"question": question, "prompt_version": prompt_version, "config": config["name"],
            "report": final["report"], "citations": parse_citations(final["report"]),
            "fetched": final["fetched"], "searched": final["searched"],
            "cost_usd": round(sum(a["cost"] for a in attempts), 6),
            "latency_s": round(sum(a["seconds"] for a in attempts), 3),
            "tokens": tokens, "first_call_cache_read": attempts[0]["first_read"],
            "models": [a["model"] for a in attempts], "escalated": escalated, "escalation_reason": why,
            "llm_calls": sum(a["calls"] for a in attempts), "trace_id": trace_id}
