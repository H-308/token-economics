"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


COMPARE = re.compile(r"בין|לעומת|הבדל|השתנה|שונה|יותר מ|פחות מ|עדיף|מול")
STALE_TOPICS = re.compile(r"מחיר|עולה|עלות|לקנות|דמי|תוספת|אחריות|מחירון|היום|עדכני|נוכחי")


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    q = question
    # Rule 1: a question with several parts. Haiku answers a multi-part question as if it had one part
    # (it ignores "answer every part"), so it misses vital facts (y01, m05-type synthesis questions).
    if len(split_parts(q)) > 1:
        return SONNET
    # Rule 2: comparisons and "what changed". They need two sources and a fact from each (c01-c04, m03, m04).
    if COMPARE.search(q):
        return SONNET
    # Rule 3: topics where the corpus has a superseded document next to the current one (price lists 2024/2025,
    # warranty 2023/2025). Half the time Haiku misses that a document was replaced and quotes the stale number
    # (t01, m06). Prices, fees and warranty go to Sonnet.
    if STALE_TOPICS.search(q):
        return SONNET
    # Everything else (a single fact: range, cargo volume, warning code, service interval, "when will X launch")
    # Haiku answers as well as Sonnet, ~20x cheaper.
    return HAIKU


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    report = result.get("report") or ""
    citations = result.get("citations") or []
    fetched = set(result.get("fetched") or [])
    docs = corpus().docs
    question = result.get("question") or ""

    # 1. no answer at all, or an answer with no sources list
    if not report.strip():
        return True, "empty answer"
    # 2. a cited doc that was never opened (or does not exist): an invented citation
    unopened = [c["doc_id"] for c in citations if c["doc_id"] not in fetched or c["doc_id"] not in docs]
    if unopened:
        return True, f"cited but not fetched: {', '.join(unopened)}"
    # 3. a cited doc that was superseded, while the question does not ask about that period explicitly
    stale = [c["doc_id"] for c in citations if c["doc_id"] in docs and docs[c["doc_id"]].status == "superseded"
             and not any(y in question for y in re.findall(r"20\d\d", docs[c["doc_id"]].title + c["doc_id"]))]
    if stale:
        return True, f"cites a superseded document: {', '.join(stale)}"
    # 4. fetched a superseded document whose replacement it did not open: it may have used the old number
    #    without citing it. Cheap signal: any superseded doc among the fetched ones on a price/warranty question.
    if any(d in docs and docs[d].status == "superseded" for d in fetched) and not re.search(r"20\d\d", question):
        return True, "opened a superseded document"
    # 5. a multi-part question answered with fewer cited claims than parts
    parts = split_parts(question) if question else []
    claims = len(set(re.findall(r"\[(\d+)\]", report.partition("מקורות:")[0])))
    if len(parts) > 1 and claims < len(parts) and GAP not in report:
        return True, f"{len(parts)} parts, {claims} cited claims"
    return False, ""
