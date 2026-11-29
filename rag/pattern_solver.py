"""Free (no-LLM) backup for common free-form phrasings: percent change / growth of a metric between two years.

Used only when the LLM abstains (or is unavailable) on a question that names a company and fiscal year
("<Company>, annual report (Form 10-K) for fiscal year <FY>: ..."). It never overrides an LLM answer.
"""
import re

from .rules import Result, growth, rounding
from .store import get_store, load_doc

PREFIX = re.compile(r"^(.+?), annual report \(Form 10-K\) for fiscal year ((?:19|20)\d\d):\s*(.*)$", re.S)
PATTERN = re.compile(
    r"(?:percent(?:age)?\s+(?:of\s+(?:the\s+)?)?(?:change|growth|increase|decrease|decline)|growth\s+rate|"
    r"rate\s+of\s+(?:growth|change))\s+(?:in|of)\s+(?:the\s+)?(.+?)\s+(?:from|between)\s+"
    r"((?:19|20)\d\d)\s+(?:to|and)\s+((?:19|20)\d\d)", re.I)
_STOP = {"the", "of", "in", "for", "and", "a", "an", "company", "companys", "its", "s", "to", "on", "at", "by"}


def _toks(s):
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP}


def solve(q):
    m = PREFIX.match(q)
    if not m:
        return None
    st = get_store()
    cs = st.find_companies(m.group(1))
    doc = st.filing(cs[0], int(m.group(2))) if cs else None
    pm = PATTERN.search(m.group(3))
    if not doc or not pm:
        return None
    want = _toks(pm.group(1))
    y_old, y_new = sorted((int(pm.group(2)), int(pm.group(3))))
    if not want or y_old == y_new:
        return None
    cands = []
    for pno, pg in enumerate(load_doc(doc["doc_id"])["pages"], 1):
        rows = {}
        for (k, lab, wi, val, y) in pg["facts"]:
            if y in (y_old, y_new) and not pg["w"][wi][4].endswith("%"):
                rows.setdefault(k, {"label": lab, "cells": {}})["cells"].setdefault(y, (wi, val))
        for k, r in rows.items():
            if len(r["cells"]) < 2:
                continue
            have = _toks(r["label"])
            if not have:
                continue
            cov = len(want & have) / len(want)            # how much of the question's metric the label covers
            prec = len(want & have) / len(have)           # how much of the label is about that metric
            cands.append((cov + 0.5 * prec, cov, pno, k, r["cells"]))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    score, cov, pno, k, cells = cands[0]
    if cov < 0.67:
        return None
    if len(cands) > 1 and cands[1][0] == score:
        a, b = cands[1][4], cells
        if (a[y_old][1], a[y_new][1]) != (b[y_old][1], b[y_new][1]):
            return None                                   # two different rows fit equally well -> do not guess
    (w_old, v_old), (w_new, v_new) = cells[y_old], cells[y_new]
    g = growth(v_old, v_new)
    if g is None:
        return None
    mk = lambda wi, v: {"doc_id": doc["doc_id"], "page": pno, "line": k, "wi": wi, "value": v}
    return Result("pattern_backup", g, cells=[mk(w_new, v_new), mk(w_old, v_old)], citations=[doc["doc_id"]],
                  decimals=rounding(q), reason="rule backup after LLM abstained")
