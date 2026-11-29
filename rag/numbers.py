"""Parsing of printed financial numbers: 1,234.5  (186)  $16,351  89.0%  -5.2  —"""
import re

NUM_TOKEN = re.compile(r"^[\(\[]?[-−–]?\$?[\(]?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)[\)]?%?[\)\]]?[,;:]?\*?$")
YEAR = re.compile(r"^(?:19[5-9]\d|20[0-4]\d)$")


def parse_number(tok):
    """Return float value of a printed number token, or None. Parentheses mean negative."""
    t = tok.strip().replace("−", "-").replace("–", "-")
    m = NUM_TOKEN.match(t)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    neg = t.startswith("-") or t.startswith("(-") or t.startswith("$-") or ("(" in t and ")" in t)
    return -v if neg else v


def digits_span(tok):
    """(start, end) char offsets of the digit part of a token (what the gold boxes cover)."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?|\.\d+", tok)
    if not m:
        return 0, len(tok)
    s, e = m.span()
    while e > s and tok[e - 1] == ",":
        e -= 1
    return s, e


def is_year(tok):
    return bool(YEAR.match(tok.strip().rstrip(",")))


HDR_YEAR = re.compile(r"^(?:FY|Fiscal)?'?((?:19[5-9]\d|20[0-4]\d))(?:\(\w{1,2}\)|\*+|,|:)?$")


def header_year(tok):
    """Year in a column header token: '2001', '2001(1)', 'FY2019', '2008*' -> int, else None."""
    m = HDR_YEAR.match(tok.strip())
    return int(m.group(1)) if m else None


def is_footnote_marker(tok):
    """'(1)', '(a)' style footnote markers are not values."""
    return bool(re.match(r"^\(\d\)$|^\([a-z]\)$", tok.strip()))
