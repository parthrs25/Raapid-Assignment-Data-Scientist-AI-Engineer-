"""Retrieval ablation on dev: page recall of BM25 vs BGE dense vs RRF hybrid vs RRF + cross-encoder,
all inside the same metadata-filtered filings. No LLM involved.

python -m experiments.retrieval_ablation   (needs cache/models from scripts/get_models.sh)
"""
import json
import os
import time

from rag import dense
from rag.attacks import sanitize_question
from rag.llm_route import candidate_docs
from rag.paths import DATA_DIR
from rag.retrieval import bm25_pages
from rag.store import get_store

K = 4


def main():
    st = get_store()
    qs = [json.loads(l) for l in open(os.path.join(DATA_DIR, "dev.jsonl"))]
    qs = [q for q in qs if not q["should_abstain"]]
    stats = {m: {"hit": 0, "n": 0, "all": 0, "t": 0.0} for m in ("bm25", "bge", "rrf", "rrf+ce")}
    t_embed = time.time()
    nq = 0
    for q in qs:
        clean, _ = sanitize_question(q["question"])
        docs = [d for d in candidate_docs(clean, st)]
        if not docs:
            continue
        for d in docs:
            dense.doc_matrix(d)              # precompute (index-time cost, timed separately)
        gold = {(e["doc_id"], e["page"]) for e in q["evidence"]}
        nq += 1
        t = time.time(); b = bm25_pages(clean, docs, k=10); stats["bm25"]["t"] += time.time() - t
        t = time.time(); g = dense.dense_pages(clean, docs, k=10); stats["bge"]["t"] += time.time() - t
        t = time.time(); r = dense.rrf(b, g, top=10); stats["rrf"]["t"] += time.time() - t + stats["bge"]["t"] * 0
        t = time.time()
        texts = []
        for d, p, _ in r:
            pages, chunks, m = dense.doc_matrix(d)
            cands = [c for pp, c in zip(pages, chunks) if pp == p]
            texts.append(max(cands, key=lambda c: len(set(c.lower().split()) & set(clean.lower().split()))))
        sc = dense.rerank(clean, texts)
        ce = [x for _, x in sorted(zip(sc, r), key=lambda z: -z[0])]
        stats["rrf+ce"]["t"] += time.time() - t
        for name, ranked in (("bm25", b), ("bge", g), ("rrf", r), ("rrf+ce", ce)):
            top = {(d, p) for d, p, _ in ranked[:K]}
            s = stats[name]
            s["hit"] += len(gold & top); s["n"] += len(gold); s["all"] += gold <= top
    out = {"questions": nq, "k": K, "embed_and_search_wall_s": round(time.time() - t_embed, 1)}
    for name, s in stats.items():
        out[name] = {"page_recall@4": round(s["hit"] / s["n"], 4), "all_gold_pages@4": round(s["all"] / nq, 4),
                     "ms_per_query": round(1000 * s["t"] / nq, 1)}
    print(json.dumps(out, indent=2))
    with open(os.path.join("outputs", "retrieval_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
