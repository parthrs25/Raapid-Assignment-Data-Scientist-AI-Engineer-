"""Evidence boxes: the printed number only (gold boxes cover digits, not '$', '(', ')' or '%')."""
from .numbers import digits_span
from .store import load_doc

# approximate glyph advance widths (Helvetica/Times-like, em units)
_W = {",": 0.278, ".": 0.278, "(": 0.333, ")": 0.333, "$": 0.556, "%": 0.889, "-": 0.333, "−": 0.584, "*": 0.389}


def _w(s):
    return sum(_W.get(ch, 0.556) for ch in s)


def box(doc_id, page, wi):
    x0, y0, x1, y1, text = load_doc(doc_id)["pages"][page - 1]["w"][wi]
    s, e = digits_span(text)
    total = _w(text)
    if total > 0 and (s > 0 or e < len(text)):
        span = x1 - x0
        x0, x1 = x0 + span * _w(text[:s]) / total, x1 - span * _w(text[e:]) / total
    return {"doc_id": doc_id, "page": page, "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]}


def boxes(cells):
    out, seen = [], set()
    for c in cells:
        key = (c["doc_id"], c["page"], c["wi"])
        if key not in seen:
            seen.add(key)
            out.append(box(c["doc_id"], c["page"], c["wi"]))
    return out
