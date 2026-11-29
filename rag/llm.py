"""Gemini client (OpenAI-compatible endpoint) with an on-disk response cache and usage logging.

The API key is never read by this code: the environment's network proxy attaches it (or set GEMINI_API_KEY).
Cached replies make reruns deterministic and let graders reproduce predictions without a key.
"""
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request

from . import paths

URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
MODEL = os.environ.get("RAG_LLM_MODEL", "gemini-3.8-flash")
# USD per 1M tokens (list price); see REPORT.md for the source
PRICE_IN = float(os.environ.get("RAG_LLM_PRICE_IN", "0.30"))
PRICE_OUT = float(os.environ.get("RAG_LLM_PRICE_OUT", "2.50"))
_lock = threading.Lock()


class LLMUnavailable(Exception):
    pass


def _cache_path(key):
    return os.path.join(paths.LLM_CACHE, key[:2], key + ".json")


def chat_json(system, user, max_tokens=1500):
    """Returns (parsed_json, usage_dict). usage carries tokens, cost and whether it was a cache hit."""
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
            "reasoning_effort": os.environ.get("RAG_LLM_REASONING", "low"),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    cp = _cache_path(key)
    if os.path.exists(cp):
        with open(cp) as f:
            rec = json.load(f)
        return rec["parsed"], dict(rec["usage"], cached=True)
    if os.environ.get("RAG_LLM_OFFLINE") == "1":
        raise LLMUnavailable("offline mode and no cached reply")
    key_hdr = os.environ.get("GEMINI_API_KEY", "proxy-injected")
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key_hdr}"})
    last = None
    for attempt in range(8):
        try:
            raw = urllib.request.urlopen(req, timeout=120).read()
            resp = json.loads(raw)
            break
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt + random.random()))
                continue
            raise LLMUnavailable(last)
        except (urllib.error.URLError, TimeoutError) as e:
            last = str(e)
            time.sleep(min(30, 2 ** attempt))
    else:
        raise LLMUnavailable(last)
    content = resp["choices"][0]["message"].get("content") or "{}"
    try:
        parsed = json.loads(content[content.find("{"): content.rfind("}") + 1])
    except ValueError:
        parsed = {}
    u = resp.get("usage") or {}
    pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0) or 0)
    ct = max(ct, int(u.get("total_tokens", 0) or 0) - pt)     # thinking tokens are billed as output
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": pt * PRICE_IN / 1e6 + ct * PRICE_OUT / 1e6,
             "request_id": resp.get("id"), "model": resp.get("model", MODEL)}
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with _lock, open(cp, "w") as f:
        json.dump({"request": body, "parsed": parsed, "raw_content": content, "usage": usage}, f)
    return parsed, dict(usage, cached=False)
