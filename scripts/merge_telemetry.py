"""Attach live-run telemetry to a cache replay.

The final predictions were regenerated from cached LLM replies after two local post-processing fixes (no prompt
changed, so every LLM request/reply is identical). Per-query latency and token counts are taken from the live
concurrency-8 run that made those calls; cost is recomputed from tokens at list price.

python scripts/merge_telemetry.py REPLAY.jsonl LIVE.jsonl OUT.jsonl
"""
import json
import sys

sys.path.insert(0, ".")
from rag.llm import cost  # noqa: E402

replay, live, out = sys.argv[1:4]
L = {json.loads(l)["query_id"]: json.loads(l) for l in open(live)}
with open(out, "w") as f:
    for line in open(replay):
        p = json.loads(line)
        lv = L[p["query_id"]]
        assert p["prompt_tokens"] == lv["prompt_tokens"], p["query_id"]      # same LLM call
        p["latency_ms"] = max(p["latency_ms"], lv["latency_ms"])
        p["estimated_cost_usd"] = round(cost(p["prompt_tokens"], p["completion_tokens"]), 8)
        f.write(json.dumps(p) + "\n")
