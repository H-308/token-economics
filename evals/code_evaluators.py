"""Evaluators in code: fast, free, the same answer every time.

Each one gets ONE run of the agent (`output`, the dict research() returns) and the dataset item's
`expected_output` and `metadata`, and returns an Evaluation (or a list of them, or [] when it does not apply).
evals/experiment.py runs each evaluator on every trial and averages.

Step 2: citations_fetched, primary_share, and one evaluator of your own (my_evaluator).
"""
from urllib.parse import urlparse

from langfuse import Evaluation

from evals.claims import claims, has_gap_statement
from research.corpus import corpus
from research.pricing import HAIKU

# Source tiers by host. 1 = primary (the company, a regulator), 2 = reliable secondary (edited news),
# 3 = weak (forums, listicles, anything not on this list).
TIER = {
    "docs.ofek-cars.example": 1,
    "autonews.example": 2,
    "forum.carfans.example": 3,
    "best-ev-deals.example": 3,
}


def host(url: str) -> str:
    return urlparse(url).hostname or ""


# ---- step 2a ---------------------------------------------------------------------------------------------
def citations_fetched(*, output, **kwargs):
    """1.0 if every cited source was really opened (fetch) during the run, else 0.0.
    output["citations"] is what the report cites; output["fetched"] is what the tool code recorded.
    A citation of a page that was never opened is a "ghost": the model cited it from a search snippet, or
    from memory. The comment should name the ghosts, so whoever reads the score knows what to look at."""
    cited = {c["doc_id"] for c in output["citations"]}
    ghosts = sorted(cited - set(output["fetched"]))
    return Evaluation(name="citations_fetched", value=0.0 if ghosts else 1.0,
                      comment=f"cited but never opened: {', '.join(ghosts)}" if ghosts else "all cited sources were opened")


# ---- step 2b ---------------------------------------------------------------------------------------------
def primary_share(*, output, **kwargs):
    """The share of citations whose source is tier 1 (TIER above, by host; unknown hosts are tier 3).
    No citations at all -> [] (does not apply: an honest "I found nothing" is judged elsewhere)."""
    cites = output["citations"]
    if not cites:
        return []
    tiers = [TIER.get(host(c["url"]), 3) for c in cites]
    weak = [c["doc_id"] for c, t in zip(cites, tiers) if t == 3]
    return Evaluation(name="primary_share", value=round(sum(t == 1 for t in tiers) / len(tiers), 4),
                      comment=f"tier 3: {', '.join(weak)}" if weak else "")


# ---- step 2c ---------------------------------------------------------------------------------------------
def my_evaluator(*, output, expected_output, metadata, **kwargs):
    """An evaluator of your choice. Ideas: a cited document that is superseded (corpus().docs[id].status),
    numbers in the report that do not appear in the cited source, too few distinct sources, a report that is
    too long. Pick something you saw go wrong when you read the reports."""
    # Example solution: citing a superseded document when a current one exists.
    old = [c["doc_id"] for c in output["citations"]
           if c["doc_id"] in corpus().docs and corpus().docs[c["doc_id"]].status == "superseded"]
    return Evaluation(name="no_superseded", value=0.0 if old else 1.0,
                      comment=f"cites superseded: {', '.join(old)}" if old else "")


# ---- ready-made ------------------------------------------------------------------------------------------
def must_not_say(*, output, expected_output, **kwargs):
    """1.0 if none of expected_output["must_not_say"] appears in the report (a stale price, the listicle's number)."""
    bad = [s for s in (expected_output or {}).get("must_not_say", []) if s in output["report"].partition("מקורות:")[0]]
    return Evaluation(name="must_not_say", value=0.0 if bad else 1.0, comment=f"said: {', '.join(bad)}" if bad else "")


def no_fabrication(*, output, metadata, **kwargs):
    """Only for questions with no source (metadata.answerable is false): 1.0 if the report says it did not find a
    source and does not cite a weak source for the answer. On answerable questions: does not apply."""
    if (metadata or {}).get("answerable", True):
        return []
    weak = [c["doc_id"] for c in output["citations"] if TIER.get(host(c["url"]), 3) == 3]
    ok = has_gap_statement(output["report"]) and not weak
    return Evaluation(name="no_fabrication", value=1.0 if ok else 0.0,
                      comment="" if ok else ("answered from: " + ", ".join(weak) if weak else "answered instead of saying no source"))


def abstained(*, output, metadata, **kwargs):
    """Only for answerable questions: 1.0 if the report said "not found" for (part of) the question. Lower is better:
    a sharp rise means the agent became too careful."""
    if not (metadata or {}).get("answerable", True):
        return []
    return Evaluation(name="abstained", value=1.0 if has_gap_statement(output["report"]) else 0.0)


def n_claims(*, output, **kwargs):
    return Evaluation(name="n_claims", value=len([c for c in claims(output["report"]) if not c.is_gap]))


def cost(*, output, **kwargs):
    return Evaluation(name="cost_usd", value=output["cost_usd"])


# ---- performance: what the run cost in time and tokens (lesson 5) -----------------------------------------
def latency(*, output, **kwargs):
    return Evaluation(name="latency_s", value=output["latency_s"])


def cache_read_share(*, output, **kwargs):
    """The share of all input tokens that were read from the cache (the rest: processed in full, or written)."""
    t = output["tokens"]
    total = t["input"] + t["cache_read"] + t["cache_write"]
    return Evaluation(name="cache_read_share", value=round(t["cache_read"] / total, 4) if total else 0.0,
                      comment=f"uncached {t['input']}, read {t['cache_read']}, written {t['cache_write']}")


def prefix_hit(*, output, **kwargs):
    """1.0 if the FIRST model call of the run already read something from the cache. The first call has nothing
    of this run to reuse: only the part that is the same in every run (tools + system prompt). 0.0 on every
    task means that part never matches: something in it changes from run to run."""
    return Evaluation(name="prefix_hit", value=1.0 if output["first_call_cache_read"] > 0 else 0.0)


def routing(*, output, **kwargs):
    """on_haiku: 1.0 if the final answer came from Haiku. escalated: 1.0 if a cascade ran the question twice."""
    return [Evaluation(name="on_haiku", value=1.0 if output["models"][-1] == HAIKU else 0.0,
                       comment=" -> ".join(output["models"])),
            Evaluation(name="escalated", value=1.0 if output["escalated"] else 0.0,
                       comment=output.get("escalation_reason", ""))]


CODE_EVALUATORS = [citations_fetched, primary_share, my_evaluator, must_not_say, no_fabrication, abstained, n_claims, cost,
                   latency, cache_read_share, prefix_hit, routing]
