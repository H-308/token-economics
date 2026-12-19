"""The documents the research agent can search: the company's own documents (corpus/company) and a few pages
"from the web" (corpus/web): a news item, a forum thread and a keyword-stuffed listicle. All fictional.

Two tools use it: search() returns the best documents with a one-line snippet, fetch() returns a whole document.
The search is deliberately simple (keyword overlap). Note that it does NOT hide superseded documents, and that the
listicle, stuffed with keywords, ranks high: exactly what a real web search does.
"""
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from research.config import ROOT

PREFIXES = ("וה", "שה", "וב", "ול", "ה", "ו", "ב", "ל", "מ", "ש", "כ")
COMPANY_URL = "https://docs.ofek-cars.example/"


def tokens(text: str) -> list[str]:
    """Words, lower case, with common Hebrew one-letter prefixes removed (ה, ו, ב, ל...)."""
    out = []
    for w in re.findall(r"[A-Za-z0-9\-]+|[֐-׿]+", text.lower()):
        stripped = True
        while stripped and len(w) > 3 and w[0] in "והבלמשכ":
            stripped = False
            for p in PREFIXES:
                if w.startswith(p) and len(w) - len(p) >= 3:
                    w, stripped = w[len(p):], True
                    break
        if len(w) >= 4 and w.endswith("ת") and not w.endswith("ות"):
            w = w[:-1] + "ה"     # construct form: סוללת -> סוללה
        out.append(w)
    return out


def _front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        return {}, raw
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body.strip()


@dataclass
class Doc:
    id: str            # e.g. "warranty-2025" or "forum-e5-battery"
    title: str
    url: str
    status: str        # current | superseded
    updated: str
    kind: str          # policy, model, pricing, forum, news, listicle...
    body: str
    model: str = ""    # the model a model document is about, e.g. OF-E5

    @property
    def host(self) -> str:
        return urlparse(self.url).hostname or ""

    def lines(self) -> list[str]:
        """The document as standalone sentences. A table row becomes "title: header value, header value" (or
        "title: name, value" for a two-column table); a paragraph under a "## heading"
        (a service bulletin, a section of a policy) starts with the heading."""
        out, header, heading = [], None, ""
        short = self.title.split("(")[0].strip()
        for ln in self.body.splitlines():
            ln = ln.strip()
            if ln.startswith("## "):
                heading = ln[3:].strip()
                continue
            if not ln or ln.startswith("#") or ln.startswith("<!--") or set(ln) <= set("|-: "):
                continue
            if ln.startswith("|"):
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if header is None:
                    header = cells
                    continue
                if len(cells) == 2:
                    ln = f"{short}: " + ", ".join(cells)
                else:
                    ln = f"{short}: " + ", ".join(f"{h} {c}" for h, c in zip(header, cells))
            else:
                header = None
                ln = re.sub(r"^\*\*([^*]+):\*\*\s*", r"\1: ", ln.lstrip("- "))
                if heading and not heading.endswith("?") and self.kind not in ("forum", "news", "listicle") \
                        and not ln.startswith(heading):
                    ln = f"{heading}: {ln}"
            out.append(ln)
        return out


class Corpus:
    def __init__(self, folder: Path = ROOT / "corpus"):
        self.docs: dict[str, Doc] = {}
        for path in sorted(folder.rglob("*.md")):
            meta, body = _front_matter(path.read_text(encoding="utf-8"))
            rel = path.relative_to(folder).with_suffix("").as_posix()
            url = meta.get("url") or COMPANY_URL + rel.removeprefix("company/")
            self.docs[path.stem] = Doc(path.stem, meta.get("title", path.stem), url, meta.get("status", "current"),
                                       meta.get("updated", ""), meta.get("type", ""), body, meta.get("model", ""))
        self._toks = {d.id: set(tokens(d.title + " " + d.body)) for d in self.docs.values()}
        n = len(self.docs)
        df: dict[str, int] = {}
        for t in self._toks.values():
            for w in t:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}

    def score(self, query: str, text: str) -> float:
        q = set(tokens(query))
        return sum(self.idf.get(w, 0.5) for w in q & set(tokens(text)))

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = tokens(query)
        scored = []
        for d in self.docs.values():
            # the best matching sentence, plus the whole document, where repeated words count a little:
            # this is why a keyword-stuffed page ranks high
            body = tokens(d.title + " " + d.body)
            whole = sum(self.idf.get(w, 0) * (1 + 0.1 * min(body.count(w), 8)) for w in set(q) if w in self._toks[d.id])
            best = max((self.score(query, d.title + " " + ln) for ln in d.lines()), default=0)
            s = best + 0.35 * whole
            if s > 0:
                scored.append((s, d.id))
        scored.sort(reverse=True)
        hits = []
        for s, doc_id in scored[:k]:
            d = self.docs[doc_id]
            best = max(d.lines() or [d.title], key=lambda ln: self.score(query, ln))
            hits.append({"doc_id": d.id, "title": d.title, "url": d.url, "snippet": best[:160]})
        return hits

    def fetch(self, doc_id: str) -> str:
        d = self.docs.get(doc_id)
        if d is None:
            raise KeyError(f"no document with id {doc_id!r}")
        return f"title: {d.title}\nurl: {d.url}\nstatus: {d.status}\nupdated: {d.updated}\n\n{d.body}"


_CORPUS = None


def corpus() -> Corpus:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = Corpus()
    return _CORPUS
