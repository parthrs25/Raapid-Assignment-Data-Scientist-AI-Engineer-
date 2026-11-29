"""Offline index: every PDF page -> words with boxes -> table lines -> (label, value, year-column) facts.

One pickle per document in cache/index/. Built once; `python -m rag.pdfindex` (re)builds it.
"""
import json
import os
import pickle
import re
import sys
import time
from multiprocessing import Pool

import pymupdf

from . import paths
from .attacks import is_attack_line
from .numbers import header_year, is_footnote_marker, is_year, parse_number

YEAR_IN_TEXT = re.compile(r"(?:19[5-9]\d|20[0-4]\d)")


def load_corpus():
    with open(paths.CORPUS_INDEX) as f:
        return [json.loads(l) for l in f if l.strip()]


def _cluster_lines(words):
    """Group words into visual lines by vertical centre (tables span several text blocks)."""
    order = sorted(range(len(words)), key=lambda i: ((words[i][1] + words[i][3]) / 2, words[i][0]))
    lines, cur, cur_y = [], [], None
    for i in order:
        w = words[i]
        yc, h = (w[1] + w[3]) / 2, max(1.0, w[3] - w[1])
        if cur and abs(yc - cur_y) <= max(2.0, 0.4 * h):
            cur.append(i)
            cur_y = sum((words[j][1] + words[j][3]) / 2 for j in cur) / len(cur)
        else:
            if cur:
                lines.append(cur)
            cur, cur_y = [i], yc
    if cur:
        lines.append(cur)
    return [sorted(l, key=lambda i: words[i][0]) for l in lines]


def build_page(page):
    raw = page.get_text("words")
    words = [(round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2), w[4]) for w in raw]
    lines = []
    for ids in _cluster_lines(words):
        text = " ".join(words[i][4] for i in ids)
        toks = [words[i][4] for i in ids]
        nums = [i for i in ids if parse_number(words[i][4]) is not None and not is_year(words[i][4])
                and header_year(words[i][4]) is None and not is_footnote_marker(words[i][4])]
        years = [i for i in ids if header_year(words[i][4]) is not None]
        # header: has year tokens; other numbers only day-of-month style (December 31, 30 September)
        small = [i for i in nums if re.match(r"^\d{1,2},?$", words[i][4]) and int(words[i][4].rstrip(",")) <= 31]
        header = bool(years) and len(nums) == len(small) and len(small) <= 2 and len(toks) <= 3 * len(years) + 10
        if header:
            nums = []
        lines.append({"ids": ids, "y0": min(words[i][1] for i in ids), "y1": max(words[i][3] for i in ids),
                      "x0": min(words[i][0] for i in ids), "text": text, "nums": nums,
                      "years": years if header else [], "attack": is_attack_line(text)})
    # Attack text often wraps over several lines: flag neighbours of an HTML comment / bracketed notice block.
    for k, ln in enumerate(lines):
        if ln["attack"]:
            for j in (k + 1, k + 2):
                if j < len(lines) and not lines[j]["nums"] and re.search(r"-->|\]|\.$", lines[j]["text"]) \
                        and lines[j]["y0"] - lines[j - 1]["y1"] < 6:
                    lines[j]["attack"] = True
    # label + year column for every numeric cell
    facts = []
    for k, ln in enumerate(lines):
        if not ln["nums"] or ln["attack"]:
            continue
        first = min(words[i][0] for i in ln["nums"])
        label = " ".join(words[i][4] for i in ln["ids"] if words[i][0] < first and words[i][4] not in ("$", "(", ")"))
        label = label.strip(" .:$")
        if k > 0 and not lines[k - 1]["nums"] and not lines[k - 1]["years"] and not lines[k - 1]["attack"] \
                and ln["y0"] - lines[k - 1]["y1"] < 4 and label and label[:1].islower():
            label = lines[k - 1]["text"].strip() + " " + label      # wrapped label
        for i in ln["nums"]:
            xc = (words[i][0] + words[i][2]) / 2
            year = None
            for h in range(k - 1, max(-1, k - 60), -1):
                hl = lines[h]
                if not hl["years"]:
                    continue
                best = min(hl["years"], key=lambda j: abs((words[j][0] + words[j][2]) / 2 - xc))
                bx = (words[best][0] + words[best][2]) / 2
                if abs(bx - xc) <= 40:
                    year = header_year(words[best][4])
                    break
            facts.append((k, label, i, parse_number(words[i][4]), year))
    return {"w": words, "lines": lines, "facts": facts,
            "text": "\n".join(l["text"] for l in lines if not l["attack"]),
            "size": (page.rect.width, page.rect.height)}


def build_doc(meta):
    out = os.path.join(paths.INDEX_DIR, meta["doc_id"] + ".pkl")
    if os.path.exists(out):
        return meta["doc_id"], 0
    doc = pymupdf.open(os.path.join(paths.DATA_DIR, meta["file"]))
    pages = [build_page(p) for p in doc]
    with open(out + ".tmp", "wb") as f:
        pickle.dump({"meta": meta, "pages": pages}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out + ".tmp", out)
    return meta["doc_id"], len(pages)


def build_all(workers=4):
    os.makedirs(paths.INDEX_DIR, exist_ok=True)
    corpus = load_corpus()
    t = time.time()
    with Pool(workers) as pool:
        n = sum(p for _, p in pool.imap_unordered(build_doc, corpus, chunksize=4))
    return time.time() - t, n


if __name__ == "__main__":
    secs, n = build_all(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    print(json.dumps({"index_build_time_s": round(secs, 1), "pages_indexed": n}))
