"""Page retrieval inside metadata-filtered filings: BM25 (lexical). Attack lines are already excluded."""
import math
import re
from collections import Counter

from .store import load_doc

_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of in on for to and or by from with what was is were are did does how much many as at its it "
            "this that which be been percent percentage change total ratio company year years fiscal report annual "
            "form 10-k".split())


def tokens(s):
    return [t for t in _TOK.findall(s.lower()) if t not in _STOP and len(t) > 1]


def bm25_pages(question, doc_ids, k=4, k1=1.4, b=0.75):
    """Top-k (doc_id, page_no, score) across the given filings, cover pages skipped."""
    docs = []
    for d in doc_ids:
        for pno, pg in enumerate(load_doc(d)["pages"], 1):
            if pno == 1 and load_doc(d)["meta"]["doc_type"] == "10-K" and len(load_doc(d)["pages"]) > 1:
                continue      # generated cover page
            docs.append((d, pno, Counter(tokens(pg["text"]))))
    if not docs:
        return []
    N = len(docs)
    avg = sum(sum(c.values()) for _, _, c in docs) / N
    df = Counter()
    for _, _, c in docs:
        df.update(c.keys())
    q = tokens(question)
    scored = []
    for d, p, c in docs:
        L = sum(c.values()) or 1
        s = 0.0
        for t in q:
            if t in c:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * c[t] * (k1 + 1) / (c[t] + k1 * (1 - b + b * L / avg))
        scored.append((d, p, s))
    scored.sort(key=lambda x: -x[2])
    return scored[:k]
