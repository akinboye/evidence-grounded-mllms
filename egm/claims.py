"""Split an MLLM answer into atomic claims (proposal Sec. 5.2), keeping character spans so
each claim can be scored with its own token log-probabilities (Sec. 5.3).

Rule-based: sentences, then coordinated clauses ("..., and there is ...") and
"A and B" object lists in existence sentences. Hedges/opinions ("it appears to be a fun day")
are marked as analysis, mirroring M-HalDetect's ANALYSIS label, and are not verified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SENT = re.compile(r"[^.!?]+[.!?]?")
CLAUSE_SPLIT = re.compile(r",?\s+(?:and|while|whereas|but)\s+(?=(?:there|the|a|an|another|some|two|three|it|he|she|they|their|his|her|its|this|these|those)\b)",
                          re.I)
ANALYSIS = re.compile(r"\b(overall|appears to|seems|suggest|creat(es|ing) a|atmosphere|enjoy|perhaps|possibly|"
                      r"likely|might|may be|could be|in summary|showcas)", re.I)
YESNO = re.compile(r"^\s*(yes|no)\b[,.]?\s*", re.I)


@dataclass
class Claim:
    text: str
    start: int
    end: int
    analysis: bool = False


def split_claims(answer: str) -> list[Claim]:
    claims = []
    for m in SENT.finditer(answer):
        sent, s0 = m.group(), m.start()
        lead = len(sent) - len(sent.lstrip())
        sent, s0 = sent.strip(), s0 + lead
        if len(sent) < 3:
            continue
        cuts = [0] + [x.end() for x in CLAUSE_SPLIT.finditer(sent)]
        ends = [x.start() for x in CLAUSE_SPLIT.finditer(sent)] + [len(sent)]
        for a, b in zip(cuts, ends):
            part = sent[a:b].strip(" ,;")
            if len(part) < 3:
                continue
            start = s0 + sent.index(part, a)
            text = part[0].upper() + part[1:]
            if not text.endswith((".", "!", "?")):
                text += "."
            claims.append(Claim(text, start, start + len(part), bool(ANALYSIS.search(part))))
    return claims


def yes_no(answer: str) -> str | None:
    m = YESNO.match(answer)
    return m.group(1).lower() if m else None
