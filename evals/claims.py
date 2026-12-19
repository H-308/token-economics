"""Splits a research report into claims: one sentence = one claim, with the citation numbers next to it.

    claims("טווח הנסיעה 420 ק״מ [1].\\nלא מצאתי מקור רשמי למחיר.\\n\\nמקורות:\\n[1] of-e5")
    -> [Claim(text="טווח הנסיעה 420 ק״מ", cites=[1], is_gap=False),
        Claim(text="לא מצאתי מקור רשמי למחיר", cites=[], is_gap=True)]

Splitting by sentence is the simple version, done in code. In the lecture we saw the stronger one: a model that
splits a paragraph into atomic claims. For our agent, which writes one fact per sentence, code is enough.
"""
import re
from dataclasses import dataclass

GAP = re.compile(r"לא מצאתי|אין מקור|אין מידע|לא נמצא|לא מצוין|אין התייחסות")
CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Claim:
    text: str
    cites: list[int]
    is_gap: bool


def claims(report: str) -> list[Claim]:
    body, _, _ = report.partition("מקורות:")
    out = []
    for raw in re.split(r"(?<=[.!?])\s+(?!\[)|\n+", body):
        raw = raw.strip()
        if len(raw) < 4:
            continue
        cites = [int(n) for n in CITE.findall(raw)]
        text = CITE.sub("", raw).strip(" .")
        if text:
            out.append(Claim(text, cites, bool(GAP.search(text))))
    return out


def has_gap_statement(report: str) -> bool:
    return any(c.is_gap for c in claims(report))
