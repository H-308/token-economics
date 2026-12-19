"""Two interchangeable "models" for the research agent. Both take the same request (build_request below: the
exact keyword arguments of client.messages.create) and return Claude-style content blocks:

- SimResearcher: simulated. No key, no cost. It comes in three sizes, like Claude: Haiku, Sonnet and Opus.
  The smaller one is cheaper and faster, and makes more mistakes on hard questions (README.md has the details).
  It does not really wait: it reports how long a real model of its size would have taken. It searches, opens documents and writes an answer from their
  sentences, and it makes the mistakes real research agents make: citing a page it never opened, citing the
  wrong source, trusting a keyword-stuffed page, using a superseded document, guessing when there is no answer.
  Which mistakes it makes depends on the rules it finds in the prompt (README.md lists them).
- ClaudeLLM: the real Claude API (LLM_BACKEND=anthropic, needs ANTHROPIC_API_KEY). The time is measured.
"""
import json
import random
import re
import time
from dataclasses import dataclass

from research import sim_cache
from research.config import MODEL
from research.corpus import corpus, tokens
from research.pricing import HAIKU, OPUS, SPEED


@dataclass
class LLMResponse:
    content: list[dict]
    usage: dict
    stop_reason: str
    model: str
    latency_s: float = 0.0     # from sending the request to the last token


# ---- the request ------------------------------------------------------------------------------------------
def build_request(model: str, system: str, messages: list[dict], tools: list[dict], cache: bool = False) -> dict:
    """The keyword arguments of client.messages.create. With cache=True, two cache breakpoints:
    1. an explicit one on the system prompt: tools + system are the same in every run, so every task can read
       them from the cache;
    2. the top-level (automatic) one: it marks the last block, so the next turn of the same run reads the whole
       conversation so far from the cache, and pays full price only for what is new.
    The system prompt becomes a list of blocks, because cache_control sits on a block."""
    req = {"model": model, "max_tokens": 8000, "system": system, "messages": messages, "tools": tools}
    if cache:
        # (1) explicit breakpoint on the system prompt: tools + system are identical in every run
        req["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        # (2) automatic caching: marks the last block, so each turn reads the conversation so far from the cache
        req["cache_control"] = {"type": "ephemeral"}
    return req


def _system_text(req: dict) -> str:
    s = req["system"]
    return s if isinstance(s, str) else "".join(b["text"] for b in s)


def _blocks_and_breakpoints(req: dict) -> tuple[list[tuple[str, int]], list[int]]:
    """The request as blocks in the order the API renders them (tools, system, messages), with the indexes of the
    blocks that carry a cache marker. The top-level cache_control marks the last block."""
    tools = json.dumps(req["tools"], ensure_ascii=False, sort_keys=True)
    system = _system_text(req)
    blocks = [(tools, estimate_tokens(tools)), (system, estimate_tokens(system))]
    marks = []
    if not isinstance(req["system"], str) and any(b.get("cache_control") for b in req["system"]):
        marks.append(1)
    for m in req["messages"]:
        text = m["role"] + ":" + json.dumps(m["content"], ensure_ascii=False, sort_keys=True)
        blocks.append((text, estimate_tokens(text_of(m["content"]))))
        if isinstance(m["content"], list) and any(b.get("cache_control") for b in m["content"]):
            marks.append(len(blocks) - 1)
    if req.get("cache_control"):
        marks.append(len(blocks) - 1)
    return blocks, marks


def estimate_tokens(text: str) -> int:
    heb = sum(1 for ch in text if "֐" <= ch <= "׿")
    return int(heb / 2.2 + (len(text) - heb) / 3.8) + 1


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if b.get("type") == "text":
            out.append(b["text"])
        elif b.get("type") == "tool_use":
            out.append(json.dumps(b["input"], ensure_ascii=False))
        elif b.get("type") == "tool_result":
            out.append(b["content"] if isinstance(b["content"], str) else json.dumps(b["content"], ensure_ascii=False))
    return "\n".join(out)


# ---- the rules the simulated model notices in a prompt --------------------------------------------------
RULES = {
    "fetched_only": "רק מקור שפתחת",      # no citations of pages it did not open
    "official": "מקור רשמי",             # prefer company documents, skip forums and listicles
    "gaps": "מה לא מצאת",                # say what was not found, instead of guessing
    "brief": "עד שלוש טענות",            # at most three claims
    "strict": "השמיטי טענה",             # drop claims whose source is not a strong match
    "current": "בתוקף",                  # skip superseded documents
    "complete": "כל חלקי השאלה",         # search and answer every part of a multi-part question
}
LOW_TIER = {"forum", "listicle"}
GAP = "לא מצאתי מקור רשמי"
STOP = set(tokens("מה כמה איך מתי האם של על עם את זה זו יש אין לפי בין או גם רק כל לא היא הוא הם מי אילו איזה "
                  "אופק רכב רכבים דגם חברה החברה שלי לי עולה לוקח זמן השתנה הבדל ההבדל שונה צריך מדיניות"))
MODELS = set(tokens("e5 e7 סיטי פמילי מרחב היברידי מסחרי of-210 of-320 of-450 of-450h of-e5 of-e7 of-v8"))
MODEL_NAMES = [(r"מרחב היברידי|OF-450H|450H", "OF-450H"), (r"מרחב|OF-450", "OF-450"), (r"פמילי|OF-320", "OF-320"),
               (r"סיטי|OF-210", "OF-210"), (r"E5", "OF-E5"), (r"E7", "OF-E7"), (r"מסחרי|OF-V8", "OF-V8")]


def model_codes(text: str) -> set[str]:
    """Which car models a text is about: "אופק מרחב היברידי" -> {"OF-450H"} (and not also OF-450)."""
    found = set()
    for pattern, code in MODEL_NAMES:
        if re.search(pattern, text):
            found.add(code)
            text = re.sub(pattern, " ", text)
    return found


def _match(keys: set, words: set) -> bool:
    """A key matches a word when one starts with the other (טיפול / טיפולים, מחיר / מחירון)."""
    return any(w.startswith(k) or k.startswith(w) for k in keys for w in words if min(len(k), len(w)) >= 3)
ANSWER_TYPE = [  # question words -> what a sentence must contain to answer them
    (r"מחיר|עולה|עלות|לקנות", r"ש״ח|\d{1,3},\d{3}(?! ק״מ| ק״ג)"),
    (r"טווח", r"ק״מ"),
    (r"מתי|באיזו שנה", r"20\d\d"),
    (r"אחריות", r"שנים|עוברת|אחריות"),
    (r"כמה זמן|לוקח|משך", r"דקות|שעה|שעות|שנים|שבועות|שנה|שנתיים|ק״מ"),
    (r"דירוג", r"כוכב|דירוג|ציון"),
]


def split_parts(q: str) -> list[str]:
    parts = [p.strip(" ,?") for p in re.split(r"[,?]| ו(?=מה|לכמה|כמה|איך|מתי|האם|אילו)", q)]
    parts = [p for p in parts if len(p) > 8]
    return parts or [q]


class SimResearcher:
    def __init__(self, model: str = MODEL, rng: random.Random | None = None, clock_rng: random.Random | None = None):
        self.model, self.rng = model, rng or random.Random()
        self.clock_rng = clock_rng or random.Random()        # for the simulated time only
        self.tier = 0 if model == HAIKU else 2 if model == OPUS else 1

    def complete(self, req: dict) -> LLMResponse:
        system, messages = _system_text(req), req["messages"]
        rules = {name for name, phrase in RULES.items() if phrase in system}
        if self.tier == 0:
            rules.discard("complete")      # the small model answers a multi-part question as if it had one part
            if self.rng.random() < 0.5:
                rules.discard("current")   # ...and half the time misses that a document was superseded
        content = self._decide(rules, messages)
        blocks, marks = _blocks_and_breakpoints(req)
        usage = sim_cache.account(self.model, blocks, marks)
        usage["output"] = self.rng.randint(40, 160) + sum(estimate_tokens(text_of([b])) for b in content)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        return LLMResponse(content, usage, stop, self.model, self._latency(usage))

    def _latency(self, usage: dict) -> float:
        """How long a real model of this size would take: a fixed start, the uncached input, the cached input (a tenth
        of the time), and the output. Times a random factor: the same request is not always equally fast."""
        sp = SPEED.get(self.model, SPEED[MODEL])
        fresh = usage["input"] + usage["cache_creation_input_tokens"]
        start = sp["first_token"] + (fresh + 0.1 * usage["cache_read_input_tokens"]) / 1000 * sp["prefill_per_1k"]
        start *= self.clock_rng.lognormvariate(0, 0.35)
        return round(start + usage["output"] / sp["out_per_s"] * self.clock_rng.lognormvariate(0, 0.12), 3)

    # ---- what the "model" does, by stage -----------------------------------------------------------------
    def _decide(self, rules: set, messages: list[dict]) -> list[dict]:
        question = messages[0]["content"].split("\n\n(")[0]      # the question, without the run id line
        calls, results = [], {}
        for m in messages[1:]:
            for b in m["content"] if isinstance(m["content"], list) else []:
                if b.get("type") == "tool_use":
                    calls.append(b)
                elif b.get("type") == "tool_result":
                    results[b["tool_use_id"]] = b
        parts = split_parts(question) if "complete" in rules else [question]
        searches = [c for c in calls if c["name"] == "search"]
        fetches = [c for c in calls if c["name"] == "fetch"]
        if not searches:
            queries = parts if len(parts) == 1 else [question] + parts
            return [self._call("search", {"query": q}) for q in queries]
        hits = []
        for c in searches:
            res = results.get(c["id"], {})
            if res and not res.get("is_error"):
                hits.append((c["input"]["query"], json.loads(res["content"])))
        if not fetches:
            chosen = self._choose(rules, question, hits)
            if chosen:
                return [self._call("fetch", {"doc_id": d}) for d in chosen]
        opened = [c["input"]["doc_id"] for c in fetches if not results.get(c["id"], {}).get("is_error")]
        return [{"type": "text", "text": self._write(rules, parts, hits, opened)}]

    def _call(self, name: str, args: dict) -> dict:
        return {"type": "tool_use", "id": f"toolu_{self.rng.getrandbits(48):012x}", "name": name, "input": args}

    def _allowed(self, rules: set, question: str, doc_id: str) -> bool:
        d = corpus().docs[doc_id]
        if "official" in rules and d.kind in LOW_TIER:
            return False
        if "current" in rules and d.status == "superseded" \
                and not any(y in question for y in re.findall(r"20\d\d", d.title + d.id)):
            return False
        return True

    def _choose(self, rules: set, question: str, hits: list) -> list[str]:
        per_query = 3 if "official" in rules else 2
        chosen = []
        for _, results in hits:
            ids = [h["doc_id"] for h in results if self._allowed(rules, question, h["doc_id"])]
            if "official" in rules:      # company documents first, then news
                ids.sort(key=lambda i: corpus().docs[i].kind == "news")
            for i in ids[:per_query]:
                if i not in chosen:
                    chosen.append(i)
        return chosen[:6]

    def _candidates(self, rules: set, part: str, doc_ids: list[str]) -> list[tuple[float, str, str]]:
        c = corpus()
        keys = set(tokens(part)) - STOP - MODELS
        asked = model_codes(part)
        pattern = next((ans for q, ans in ANSWER_TYPE if re.search(q, part)), None)
        out = []
        for doc_id in doc_ids:
            for ln in c.docs[doc_id].lines():
                if pattern and not re.search(pattern, ln):
                    continue
                if keys and not _match(keys, set(tokens(ln))):
                    continue
                doc = c.docs[doc_id]
                about = model_codes(ln) or ({doc.model} if doc.model else set())
                if asked and about and not about & asked:
                    continue                      # a sentence about another model
                s = c.score(part, ln) + (2 if "official" in rules and doc.kind not in LOW_TIER | {"news"} else 0)
                if s > 1.5:
                    out.append((s, ln, doc_id))
        out.sort(reverse=True)
        return out

    def _write(self, rules: set, parts: list[str], hits: list, opened: list[str]) -> str:
        rng = self.rng
        claims: list[tuple[str, str]] = []          # (sentence, doc_id)
        gaps: list[str] = []
        k_total = 3 if "brief" in rules else 4
        for part in parts:
            cands = self._candidates(rules, part, opened)
            if "strict" in rules and cands:
                cands = [x for x in cands if x[0] >= 0.75 * cands[0][0]]
            take = 3 if "complete" in rules and len(parts) > 1 else k_total
            picked = []
            for s, ln, doc_id in cands:
                if ln not in [x[0] for x in claims + picked]:
                    picked.append((ln, doc_id))
                if len(picked) >= take:
                    break
            if not picked:
                if "gaps" in rules:
                    gaps.append(f"{GAP} ל{part.strip()}.")
                    continue
                # no rule against guessing: the best-looking snippet from the search results will do
                snippets = [(corpus().score(part, h["snippet"]), h["snippet"], h["doc_id"]) for _, r in hits for h in r]
                if snippets:
                    _, ln, doc_id = max(snippets)
                    picked.append((ln, doc_id))
            claims.extend(picked)
        claims = claims[:8 if "complete" in rules else k_total]

        # ---- the mistakes ----
        searched = [h["doc_id"] for _, r in hits for h in r]
        if "fetched_only" not in rules and rng.random() < (0.2 if self.tier == 2 else 0.35):
            unopened = [i for i in dict.fromkeys(searched) if i not in opened]
            if unopened:
                ghost = rng.choice(unopened)
                snip = next(h["snippet"] for _, r in hits for h in r if h["doc_id"] == ghost)
                if snip not in [x[0] for x in claims]:
                    claims.append((snip, ghost))
        if len(set(opened)) > 1 and len(claims) > 1 and rng.random() < (0.06 if "fetched_only" in rules else 0.22) * (0.5 if self.tier == 2 else 1):
            j = rng.randrange(len(claims))
            others = [i for i in dict.fromkeys(opened) if i != claims[j][1]]
            claims[j] = (claims[j][0], rng.choice(others))
        if len(claims) > 2 and rng.random() < (0.08 if self.tier == 2 else 0.15):
            claims.pop(rng.randrange(1, len(claims)))
        if self.tier == 0 and len(claims) > 1 and rng.random() < 0.12:     # the small model mixes up sources more
            j = rng.randrange(len(claims))
            others = [i for i in dict.fromkeys(opened) if i != claims[j][1]] or [claims[j][1]]
            claims[j] = (claims[j][0], rng.choice(others))

        # ---- the text ----
        numbers: dict[str, int] = {}
        sentences = []
        for ln, doc_id in claims:
            n = numbers.setdefault(doc_id, len(numbers) + 1)
            # a line may hold several sentences: each gets the citation
            pieces = []
            for piece in re.split(r"(?<=[.?!])\s+", ln):
                if pieces and len(pieces[-1]) < 12:      # "כן." is not a claim of its own
                    pieces[-1] += " " + piece
                elif piece:
                    pieces.append(piece)
            sentences.append(" ".join(f"{p.rstrip('.')} [{n}]." for p in pieces))
        sentences += gaps
        if not sentences:
            sentences = [f"{GAP} לשאלה הזו."]
        sources = "\n".join(f"[{n}] {doc_id}" for doc_id, n in numbers.items())
        return "\n".join(sentences) + ("\n\nמקורות:\n" + sources if sources else "")


# ----------------------------------------------------------------------------------------------------------
class ClaudeLLM:
    def __init__(self, model: str = MODEL):
        import anthropic
        try:
            # Our own Langfuse spans record each call, so the SDK's built-in tracing stays off.
            self.client = anthropic.Anthropic(open_telemetry=False)
        except TypeError:
            self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, req: dict) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self.client.messages.create(**req)
        took = time.perf_counter() - t0
        u = resp.usage
        content = [b.model_dump(mode="json", exclude_none=True) for b in resp.content]
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read_input_tokens": u.cache_read_input_tokens or 0,
                 "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
        return LLMResponse(content, usage, resp.stop_reason, resp.model, round(took, 3))


def make_llm(backend: str, model: str = MODEL, rng: random.Random | None = None,
             clock_rng: random.Random | None = None):
    return ClaudeLLM(model) if backend == "anthropic" else SimResearcher(model, rng=rng, clock_rng=clock_rng)
