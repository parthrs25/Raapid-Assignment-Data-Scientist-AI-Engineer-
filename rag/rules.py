"""Rule-based question parser + router + solvers for the templated question families.

Each solver returns a Result; `solve` returns None when no template matches (-> LLM fallback path).
"""
import re
from dataclasses import dataclass, field

from .store import get_store

Y = r"((?:19|20)\d\d)"
Q = r'"([^"]+)"'


@dataclass
class Result:
    route: str
    value: float = None
    abstain: bool = False
    cells: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    reason: str = ""
    decimals: int = None


def _abstain(route, reason):
    return Result(route=route, abstain=True, reason=reason)


def growth(v1, v2):
    if v1 is None or v2 is None or v1 == 0:
        return None
    return (v2 - v1) / abs(v1) * 100.0


def rounding(q):
    ql = q.lower()
    if re.search(r"(?:two|2) decimal", ql):
        return 2
    if re.search(r"(?:one|1) decimal", ql):
        return 1
    if re.search(r"(?:three|3) decimal", ql):
        return 3
    if re.search(r"nearest (?:whole|million|thousand|billion|integer|dollar|percent)", ql):
        return 0
    return None


def _company(st, text):
    cs = st.find_companies(text)
    return cs[0] if cs else None


def _cits(cells, extra=()):
    out = []
    for d in [c["doc_id"] for c in cells] + list(extra):
        if d and d not in out:
            out.append(d)
    return out


# ---------------------------------------------------------------- solvers
def s_growth_gap(m, q, st):
    c, fy, a, b, y1, y2 = _company(st, m.group(1)), int(m.group(2)), m.group(3), m.group(4), int(m.group(5)), int(m.group(6))
    doc = st.filing(c, fy) if c else None
    if not doc:
        return _abstain("growth_gap", "filing not in corpus")
    a1, a2 = st.pair(doc["doc_id"], a, y1, y2)
    b1, b2 = st.pair(doc["doc_id"], b, y1, y2)
    if not all([a1, a2, b1, b2]):
        return _abstain("growth_gap", "operand missing")
    ga, gb = growth(a1["value"], a2["value"]), growth(b1["value"], b2["value"])
    if ga is None or gb is None:
        return _abstain("growth_gap", "zero base")
    cells = [a2, a1, b2, b1]
    return Result("growth_gap", ga - gb, cells=cells, citations=_cits(cells))


def s_cagr(m, q, st):
    a, y1, c, f1, y2, f2 = m.group(1), int(m.group(2)), _company(st, m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
    d1, d2 = (st.filing(c, f1), st.filing(c, f2)) if c else (None, None)
    if not d1 or not d2:
        return _abstain("cagr", "filing not in corpus")
    v1, v2 = st.lookup(d1["doc_id"], a, y1), st.lookup(d2["doc_id"], a, y2)
    if not v1 or not v2 or v1["value"] == 0 or y2 == y1 or (v2["value"] / v1["value"]) < 0:
        return _abstain("cagr", "operand missing")
    val = ((v2["value"] / v1["value"]) ** (1.0 / (y2 - y1)) - 1) * 100
    return Result("cagr", val, cells=[v1, v2], citations=_cits([v1, v2]))


def s_cross_company_growth(m, q, st):
    fy, y1, y2, a, c1, b, c2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6), m.group(7)
    cc1, cc2 = _company(st, c1), _company(st, c2)
    if not cc1 or not cc2:
        return _abstain("xco_growth", "company not in corpus")
    out, cells = [], []
    for cc, lab in ((cc1, a), (cc2, b)):
        d = st.filing(cc, fy)
        if not d:
            return _abstain("xco_growth", "filing not in corpus")
        p1, p2 = st.pair(d["doc_id"], lab, y1, y2)
        if not p1 or not p2:
            return _abstain("xco_growth", "operand missing")
        g = growth(p1["value"], p2["value"])
        if g is None:
            return _abstain("xco_growth", "zero base")
        out.append(g)
        cells += [p2, p1]
    return Result("xco_growth", out[0] - out[1], cells=cells, citations=_cits(cells))


def s_original(m, q, st):
    fy, c, a, y = int(m.group(1)), _company(st, m.group(2)), m.group(3), int(m.group(4))
    d = st.filing(c, fy) if c else None
    if not d:
        return _abstain("original", "filing not in corpus")
    f = st.lookup(d["doc_id"], a, y)
    if not f:
        return _abstain("original", "operand missing")
    return Result("original", f["value"], cells=[f], citations=_cits([f]))


def s_delta(m, q, st):
    c, a, y, fy = _company(st, m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    d = st.filing(c, fy) if c else None
    r = st.restated(c, a, y) if c else None
    if not d or not r:
        return _abstain("delta", "filing or restatement missing")
    o = st.lookup(d["doc_id"], a, y)
    if not o:
        return _abstain("delta", "original operand missing")
    cells = [r, o]
    return Result("delta", r["value"] - o["value"], cells=cells, citations=_cits(cells))


def _latest_value(st, c, a, y):
    r = st.restated(c, a, y)
    if r:
        orig = st.by_id[r["doc_id"]]["supersedes_doc_id"]
        return r, [orig] if orig else []
    for fy in (y, y + 1):
        d = st.filing(c, fy)
        if d:
            f = st.lookup(d["doc_id"], a, y)
            if f:
                return f, []
    return None, []


def s_latest(m, q, st):
    c, a, y = _company(st, m.group(1)), m.group(2), int(m.group(3))
    if not c:
        return _abstain("latest", "company not in corpus")
    f, extra = _latest_value(st, c, a, y)
    if not f:
        return _abstain("latest", "operand missing")
    return Result("latest", f["value"], cells=[f], citations=_cits([f], extra))


def s_entity(m, q, st):
    c, a, fy = _company(st, m.group(1)), m.group(2), int(m.group(3))
    if not c:
        return _abstain("entity", "company not in corpus")
    f, extra = _latest_value(st, c, a, fy)
    if not f:
        return _abstain("entity", "metric not reported by this company")
    return Result("entity", f["value"], cells=[f], citations=_cits([f], extra))


TEMPLATES = [
    (re.compile(r"According to (.+?)'s annual report \(Form 10-K\) for fiscal year " + Y + r", what is the difference, in "
                r"percentage points, between the year-over-year growth rate of " + Q + " and that of " + Q +
                r" from " + Y + r" to " + Y, re.I), s_growth_gap),
    (re.compile(r"Taking " + Q + r" for " + Y + r" from (.+?)'s annual report \(Form 10-K\) for fiscal year " + Y +
                r" and for " + Y + r" from its annual report for fiscal year " + Y, re.I), s_cagr),
    (re.compile(r"Based on each company's annual report for fiscal year " + Y + r", by how many percentage points did the "
                + Y + r"-to-" + Y + r" growth rate of " + Q + r" at (.+?) differ from the growth rate of " + Q +
                r" at (.+?)\?", re.I), s_cross_company_growth),
    (re.compile(r"original annual report \(Form 10-K\) for fiscal year " + Y + r".*?what amount did (.+?) report for "
                + Q + r" for fiscal(?: year)? " + Y, re.I), s_original),
    (re.compile(r"By how much did (.+?)'s later amendment/restatement change " + Q + r" for fiscal(?: year)? " + Y +
                r" compared with the amount originally reported in its fiscal(?: year)? " + Y, re.I), s_delta),
    (re.compile(r"What did (.+?) report as " + Q + r" in its annual report for fiscal year " + Y, re.I), s_entity),
    (re.compile(r"(?:What was|Report|What is the (?:most )?(?:current|latest|up-to-date) figure for|What is) (.+?)'s " + Q +
                r" (?:for|in) fiscal(?: year)? " + Y, re.I), s_latest),
]


def solve(question):
    st = get_store()
    q = norm_quotes(question)
    for pat, fn in TEMPLATES:
        m = pat.search(q)
        if m:
            r = fn(m, q, st)
            r.decimals = rounding(q)
            return r
    return None


def norm_quotes(q):
    q = q.replace("’", "'").replace("‘", "'")
    if '"' not in q:                     # curly quotes are the outer quotes only when no straight ones exist
        q = q.replace("“", '"').replace("”", '"')
    return q
