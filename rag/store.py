"""Metadata store: corpus index, company resolver, filing lineage graph, restatement registry, fact lookup."""
import functools
import os
import pickle
import re
from collections import defaultdict

from . import paths
from .pdfindex import load_corpus


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s.lower()).strip(" .:;,$")
    return s


def norm_label(s):
    s = norm(s)
    s = re.sub(r"\s*\((?:\d|[a-z])\)$", "", s)        # trailing footnote marker
    s = re.sub(r"[^a-z0-9%&/()' -]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _subseq(small, big):
    it = iter(big)
    return all(t in it for t in small)


@functools.lru_cache(maxsize=96)
def load_doc(doc_id):
    with open(os.path.join(paths.INDEX_DIR, doc_id + ".pkl"), "rb") as f:
        return pickle.load(f)


class Store:
    def __init__(self):
        self.corpus = load_corpus()
        self.by_id = {m["doc_id"]: m for m in self.corpus}
        self.companies = sorted({m["company"] for m in self.corpus}, key=len, reverse=True)
        self.by_company = defaultdict(list)
        for m in self.corpus:
            self.by_company[m["company"]].append(m)
        # filing lineage graph: original 10-K -> later amendments / restatement notices
        self.amendments = defaultdict(list)
        for m in self.corpus:
            if m["supersedes_doc_id"]:
                self.amendments[m["supersedes_doc_id"]].append(m)
        self.registry = self._build_registry()

    # ---------- entities ----------
    def _aliases(self):
        if hasattr(self, "_alias"):
            return self._alias
        suf = re.compile(r"(?:,?\s+(?:inc\.?|incorporated|corporation|corp\.?|company|co\.?|plc|group|holdings))+$", re.I)
        alias = defaultdict(list)
        for c in self.companies:
            names = {c.lower()}
            base = re.sub(r"^the\s+", "", c.lower())
            names.add(base)
            names.add(suf.sub("", base).strip(" ,"))
            for n in names:
                if len(n) >= 4 and c not in alias[n]:
                    alias[n].append(c)
        self._alias = dict(sorted(alias.items(), key=lambda kv: -len(kv[0])))
        return self._alias

    def find_companies(self, q):
        """Corpus companies named in the question, in order of appearance (exact names first, then short names)."""
        ql, found, taken = q.lower(), [], []
        for n, cs in self._aliases().items():
            for m in re.finditer(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", ql):
                if not any(s <= m.start() < e or s < m.end() <= e for s, e in taken):
                    taken.append((m.start(), m.end()))
                    exact = [c for c in cs if c.lower() == n]
                    for c in exact + [c for c in cs if c not in exact]:
                        found.append((m.start(), c))
        out = []
        for _, c in sorted(found, key=lambda x: x[0]):
            if c not in out:
                out.append(c)
        return out

    def filing(self, company, fy, doc_type="10-K"):
        for m in self.by_company.get(company, []):
            if m["fiscal_year"] == fy and m["doc_type"] == doc_type:
                return m
        return None

    # ---------- restatements ----------
    def _build_registry(self):
        reg = defaultdict(list)
        pat = re.compile(r"^(.*?)\s+Fiscal(?: year)?\s+((?:19|20)\d\d)$", re.I)
        for m in self.corpus:
            if m["doc_type"] not in ("10-K/A", "RESTATEMENT_NOTICE"):
                continue
            d = load_doc(m["doc_id"])
            for pno, pg in enumerate(d["pages"], 1):
                for (k, label, wi, val, _y) in pg["facts"]:
                    mm = pat.match(label)
                    if not mm:
                        continue
                    key = (m["company"], norm_label(mm.group(1)), int(mm.group(2)))
                    reg[key].append({"doc_id": m["doc_id"], "page": pno, "wi": wi, "value": val,
                                     "filing_date": m["filing_date"], "text": pg["w"][wi][4]})
        for k in reg:
            reg[k].sort(key=lambda e: e["filing_date"])
        return reg

    def restated(self, company, label, period):
        """Latest restated value for (company, label, period) or None."""
        hits = self.registry.get((company, norm_label(label), period))
        return hits[-1] if hits else None

    # ---------- table facts ----------
    def facts(self, doc_id, label, year=None):
        """All cells whose row label matches `label` (best match quality first)."""
        want = norm_label(label)
        want_toks = want.split()
        d = load_doc(doc_id)
        out = []
        for pno, pg in enumerate(d["pages"], 1):
            lines = pg["lines"]
            for (k, lab, wi, val, y) in pg["facts"]:
                variants = [norm_label(lab)]
                # row label wrapped over the previous text-only line(s)
                prev = lab
                for j in (k - 1, k - 2):
                    if j < 0 or lines[j]["nums"] or lines[j]["years"] or lines[j]["attack"] \
                            or lines[j + 1]["y0"] - lines[j]["y1"] > 6:
                        break
                    prev = lines[j]["text"] + " " + prev
                    variants.append(norm_label(prev))
                score = 0
                for nl in variants:
                    if not nl:
                        continue
                    if nl == want:
                        score = max(score, 3)
                    elif nl.endswith(want) and len(want) >= 0.6 * len(nl):
                        score = max(score, 2)
                    elif want.endswith(nl) and len(nl) >= 0.75 * len(want):
                        score = max(score, 1)
                    elif len(want_toks) >= 3 and _subseq(want_toks, nl.split()) and nl.split()[-1] == want_toks[-1]:
                        score = max(score, 0.5)     # two-column pages: prose interleaved into the row label
                if not score:
                    continue
                if year is not None and y != year:
                    continue
                out.append({"doc_id": doc_id, "page": pno, "line": k, "wi": wi, "value": val, "year": y,
                            "score": score, "text": pg["w"][wi][4], "label": lab})
        # a '%' cell sharing a year column with an amount cell is a derived column, not the value
        amounts = {(f["page"], f["line"], f["year"]) for f in out if not f["text"].endswith("%")}
        out = [f for f in out if not (f["text"].endswith("%") and (f["page"], f["line"], f["year"]) in amounts)]
        out.sort(key=lambda f: (-f["score"], f["page"], f["line"]))
        return out

    def lookup(self, doc_id, label, year):
        """Best single cell for (label, year) in a document."""
        fs = self.facts(doc_id, label, year)
        return fs[0] if fs else None

    def pair(self, doc_id, label, y1, y2):
        """Two cells (y1, y2) from the same row when possible."""
        a, b = self.facts(doc_id, label, y1), self.facts(doc_id, label, y2)
        for fa in a:
            for fb in b:
                if fa["page"] == fb["page"] and fa["line"] == fb["line"]:
                    return fa, fb
        return (a[0] if a else None), (b[0] if b else None)


@functools.lru_cache(maxsize=1)
def get_store():
    return Store()
