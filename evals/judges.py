"""LLM-as-a-judge: two judges, each answering ONE narrow question.

- judge_claim(claim, excerpt): does this source excerpt support this claim?
  SUPPORTED / PARTIAL / NOT_SUPPORTED / CANNOT_TELL
- judge_nugget(nugget, report): does the report contain this key fact?  YES / PARTIAL / NO

With LLM_BACKEND=anthropic they call Claude (JUDGE_MODEL, a different model from the agent's). With the simulated
backend, a rule-based judge stands in: it compares words and numbers, and, like a real judge, it is sometimes wrong.
Step 3c measures how often, against your own labels.

Verdicts are cached in runs/judge_cache.json: the same question is never paid for twice.

Step 3: claim_checks (citation recall, citation precision, groundedness) and coverage.
"""
import hashlib
import json
import random
import re
import threading

from langfuse import Evaluation

from evals.claims import claims
from evals.code_evaluators import TIER, host
from research.config import JUDGE_MODEL, LLM_BACKEND, RUNS
from research.corpus import corpus, tokens

CLAIM_JUDGE = """You check ONE claim against ONE source excerpt.
Use only the excerpt. Do not use outside knowledge.

Claim: {claim}
Source ({url}):
<source>
{excerpt}
</source>

Rules:
- SUPPORTED: the excerpt states the claim. Numbers, dates and conditions must match exactly.
- PARTIAL: part of the claim is stated, part is missing, or the claim is broader than the excerpt.
- NOT_SUPPORTED: the excerpt contradicts the claim, or does not say it.
- CANNOT_TELL: the excerpt is empty or unrelated to the claim.

Answer with JSON only: {{"reasoning": "<one or two sentences, quote the excerpt>", "verdict": "<one label>"}}"""

NUGGET_JUDGE = """Does the report below contain this key fact?

Key fact: {nugget}

<report>
{report}
</report>

Rules:
- YES: the report states the fact. Numbers and conditions must match exactly.
- PARTIAL: the report states part of it (for example, the years but not the kilometers).
- NO: the fact is missing, or the report says something different.

Answer with JSON only: {{"reasoning": "<one sentence>", "verdict": "YES" | "PARTIAL" | "NO"}}"""

CLAIM_LABELS = ("SUPPORTED", "PARTIAL", "NOT_SUPPORTED", "CANNOT_TELL")
NUGGET_LABELS = ("YES", "PARTIAL", "NO")
NUM = re.compile(r"\d+(?:[.,]\d+)*")

_cache: dict | None = None
_lock = threading.Lock()
CACHE_FILE = RUNS / "judge_cache.json"


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps([JUDGE_MODEL if LLM_BACKEND == "anthropic" else "sim", *parts],
                                     ensure_ascii=False).encode()).hexdigest()[:24]


def _cached(key: str, compute):
    global _cache
    with _lock:
        if _cache is None:
            _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
        if key in _cache:
            return _cache[key]
    value = compute()
    with _lock:
        _cache[key] = value
        RUNS.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")
    return value


def _ask_claude(prompt: str, labels: tuple) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.create(model=JUDGE_MODEL, max_tokens=400, temperature=0,
                                  messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in resp.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    if out.get("verdict") not in labels:   # an invalid answer is not a pass: the evaluator will see it
        return {"verdict": "INVALID", "reasoning": text[:300]}
    return {"verdict": out["verdict"], "reasoning": str(out.get("reasoning", ""))[:500]}


# ---- the simulated judge -----------------------------------------------------------------------------------
def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUM.findall(text)}


def _sim_claim(claim: str, excerpt: str) -> dict:
    rng = random.Random(_key("claim", claim, excerpt))
    if not excerpt.strip():
        v = "CANNOT_TELL"
    else:
        missing = _numbers(claim) - _numbers(excerpt)
        words = set(tokens(claim))
        overlap = len(words & set(tokens(excerpt))) / max(len(words), 1)
        if missing:
            v = "NOT_SUPPORTED"
        elif overlap >= 0.7:
            v = "SUPPORTED"
        elif overlap >= 0.4:
            v = "PARTIAL"
        else:
            v = "NOT_SUPPORTED"
    if rng.random() < 0.08:                        # judges make mistakes too: here, about 8% of the time
        v = rng.choice([x for x in CLAIM_LABELS[:3] if x != v])
    return {"verdict": v, "reasoning": f"(simulated judge) {v.lower()}"}


def _sim_nugget(nugget: str, report: str) -> dict:
    rng = random.Random(_key("nugget", nugget, report))
    fact = nugget.split(":", 1)[1] if ":" in nugget else nugget
    nums, have = _numbers(fact), _numbers(report.partition("מקורות:")[0])
    if nums:
        found = len(nums & have) / len(nums)
        v = "YES" if found == 1 else "PARTIAL" if found > 0 else "NO"
    else:
        words = set(tokens(fact))
        overlap = len(words & set(tokens(report))) / max(len(words), 1)
        v = "YES" if overlap >= 0.6 else "PARTIAL" if overlap >= 0.34 else "NO"
    if rng.random() < 0.04:
        v = rng.choice([x for x in NUGGET_LABELS if x != v])
    return {"verdict": v, "reasoning": f"(simulated judge) {v.lower()}"}


# ---- the two judges ----------------------------------------------------------------------------------------
def judge_claim(claim: str, excerpt: str, url: str = "") -> dict:
    def compute():
        if LLM_BACKEND == "anthropic":
            return _ask_claude(CLAIM_JUDGE.format(claim=claim, excerpt=excerpt, url=url), CLAIM_LABELS)
        return _sim_claim(claim, excerpt)
    return _cached(_key("claim", claim, excerpt), compute)


def judge_nugget(nugget: str, report: str) -> dict:
    def compute():
        if LLM_BACKEND == "anthropic":
            return _ask_claude(NUGGET_JUDGE.format(nugget=nugget, report=report), NUGGET_LABELS)
        return _sim_nugget(nugget, report)
    return _cached(_key("nugget", nugget, report), compute)


def excerpt_for(claim: str, doc_id: str, n_lines: int = 3) -> str:
    """The few lines of the cited document that best match the claim. Code chooses them, not a model: a short,
    relevant excerpt makes the judge both more accurate and cheaper. Unknown document -> "" (CANNOT_TELL)."""
    doc = corpus().docs.get(doc_id)
    if doc is None:
        return ""
    lines = sorted(doc.lines(), key=lambda ln: corpus().score(claim, ln), reverse=True)
    return "\n".join(lines[:n_lines])


# ---- step 3a -----------------------------------------------------------------------------------------------
def claim_checks(*, output, **kwargs):
    """Every claim against every source it cites. Returns three Evaluations:

    citation_recall     share of claims (gap statements excluded) with at least one SUPPORTED citation.
                        A claim with no citation counts as 0.
    citation_precision  over all (claim, citation) pairs: SUPPORTED = 1, PARTIAL = 0.5, otherwise 0.
    groundedness        share of claims SUPPORTED by a citation that was really opened (output["fetched"])
                        and is not tier 3. "Supported, by a good source, that the agent actually read."

    No claims at all -> [] (nothing to check). A judge answer of "INVALID" counts as not supported.
    """
    by_n = {c["n"]: c for c in output["citations"]}
    real = [c for c in claims(output["report"]) if not c.is_gap]
    if not real:
        return []
    pairs, supported, grounded, bad = [], 0, 0, []
    for cl in real:
        ok = good = False
        for n in cl.cites:
            cite = by_n.get(n, {"doc_id": "", "url": ""})
            v = judge_claim(cl.text, excerpt_for(cl.text, cite["doc_id"]), cite["url"])["verdict"]
            pairs.append(1.0 if v == "SUPPORTED" else 0.5 if v == "PARTIAL" else 0.0)
            if v == "SUPPORTED":
                ok = True
                if cite["doc_id"] in output["fetched"] and TIER.get(host(cite["url"]), 3) < 3:
                    good = True
        supported += ok
        grounded += good
        if not ok:
            bad.append(cl.text[:60])
    return [
        Evaluation(name="citation_recall", value=round(supported / len(real), 4),
                   comment=("not supported: " + " | ".join(bad[:3])) if bad else ""),
        Evaluation(name="citation_precision", value=round(sum(pairs) / len(pairs), 4) if pairs else 0.0),
        Evaluation(name="groundedness", value=round(grounded / len(real), 4)),
    ]


# ---- step 3b -----------------------------------------------------------------------------------------------
def coverage(*, output, expected_output, **kwargs):
    """Each key fact (expected_output["must_cover"]) judged against the report: YES = 1, PARTIAL = 0.5, NO = 0.
    Returns two Evaluations:

    coverage        weighted average; vital facts weigh 2, the others 1.
    vital_covered   1.0 if every vital fact got YES, else 0.0. The comment lists the missing ones (by id).

    No key facts (a question with no source) -> [] (does not apply)."""
    nuggets = (expected_output or {}).get("must_cover", [])
    if not nuggets:
        return []
    total = weight = 0.0
    missing = []
    for nug in nuggets:
        v = judge_nugget(nug["text"], output["report"])["verdict"]
        score = 1.0 if v == "YES" else 0.5 if v == "PARTIAL" else 0.0
        w = 2.0 if nug.get("vital") else 1.0
        total += w * score
        weight += w
        if nug.get("vital") and v != "YES":
            missing.append(nug["id"])
    return [
        Evaluation(name="coverage", value=round(total / weight, 4)),
        Evaluation(name="vital_covered", value=0.0 if missing else 1.0,
                   comment=f"missing vital: {', '.join(missing)}" if missing else ""),
    ]


JUDGE_EVALUATORS = [claim_checks, coverage]
