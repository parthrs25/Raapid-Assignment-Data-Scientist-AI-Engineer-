"""Batch runner: answers every question at a fixed concurrency and records per-query telemetry.

python -m rag.run --input data/test.jsonl --output preds.jsonl [--concurrency 8] [--no-llm]
"""
import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from .pipeline import answer
from .store import get_store


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    with open(a.input) as f:
        qs = [json.loads(l) for l in f if l.strip()]
    get_store()                                    # load metadata + restatement registry once
    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        preds = list(ex.map(lambda q: answer(q["query_id"], q["question"], use_llm=not a.no_llm), qs))
    wall = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    log_path = os.path.splitext(a.output)[0] + ".log.jsonl"
    with open(a.output, "w") as f, open(log_path, "w") as g:
        for p in preds:
            f.write(json.dumps({k: v for k, v in p.items() if k != "_debug"}) + "\n")
            g.write(json.dumps({"query_id": p["query_id"], **p["_debug"]}) + "\n")
    lat = [p["latency_ms"] / 1000 for p in preds]
    summary = {"n_queries": len(preds), "concurrency": a.concurrency, "wall_time_s": round(wall, 2),
               "mean_latency_s": round(statistics.mean(lat), 4), "p50_latency_s": round(pct(lat, 0.5), 4),
               "p95_latency_s": round(pct(lat, 0.95), 4),
               "total_prompt_tokens": sum(p["prompt_tokens"] for p in preds),
               "total_completion_tokens": sum(p["completion_tokens"] for p in preds),
               "total_cost_usd": round(sum(p["estimated_cost_usd"] for p in preds), 6),
               "n_abstained": sum(p["abstained"] for p in preds)}
    with open(os.path.splitext(a.output)[0] + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
