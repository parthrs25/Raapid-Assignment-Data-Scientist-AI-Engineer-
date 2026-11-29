"""Optional dense retrieval (BGE-small, ONNX) + RRF fusion + cross-encoder re-ranking.

Used for the retrieval ablation (experiments/retrieval_ablation.py). Models are downloaded to cache/models by
`bash scripts/get_models.sh`; the production pipeline does not need them (see REPORT.md for why).
"""
import functools
import os

import numpy as np

from . import paths
from .store import load_doc

MODELS = os.path.join(paths.CACHE_DIR, "models")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@functools.lru_cache(maxsize=2)
def _session(name):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(os.path.join(MODELS, name, "model.onnx"), so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(os.path.join(MODELS, name, "tokenizer.json"))
    return sess, tok


def _encode(tok, texts, pairs=None, max_len=256):
    tok.enable_truncation(max_len)
    tok.enable_padding()
    enc = tok.encode_batch(list(zip(texts, pairs)) if pairs else texts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    types = np.array([e.type_ids for e in enc], dtype=np.int64)
    return ids, mask, types


def embed(texts, batch=32):
    sess, tok = _session("bge-small")
    names = {i.name for i in sess.get_inputs()}
    out = []
    for i in range(0, len(texts), batch):
        ids, mask, types = _encode(tok, texts[i:i + batch])
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = types
        h = sess.run(None, feed)[0][:, 0]                      # CLS pooling
        out.append(h / np.linalg.norm(h, axis=1, keepdims=True))
    return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def rerank(query, passages, batch=16):
    sess, tok = _session("ce-minilm")
    names = {i.name for i in sess.get_inputs()}
    scores = []
    for i in range(0, len(passages), batch):
        ids, mask, types = _encode(tok, [query] * len(passages[i:i + batch]), passages[i:i + batch], max_len=512)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = types
        scores.extend(sess.run(None, feed)[0][:, 0].tolist())
    return scores


def page_chunks(doc_id, words_per_chunk=180):
    """(page_no, chunk_text) for every page (attack lines excluded), cover page included for simplicity."""
    out = []
    for pno, pg in enumerate(load_doc(doc_id)["pages"], 1):
        toks = pg["text"].split()
        for s in range(0, max(1, len(toks)), words_per_chunk):
            out.append((pno, " ".join(toks[s:s + words_per_chunk])))
    return out


@functools.lru_cache(maxsize=512)
def doc_matrix(doc_id):
    ch = page_chunks(doc_id)
    return [p for p, _ in ch], [t for _, t in ch], embed([t for _, t in ch])


def dense_pages(question, doc_ids, k=4):
    qv = embed([QUERY_PREFIX + question])[0]
    best = {}
    for d in doc_ids:
        pages, _, m = doc_matrix(d)
        sims = m @ qv
        for p, s in zip(pages, sims):
            if s > best.get((d, p), -9):
                best[(d, p)] = float(s)
    return sorted(((d, p, s) for (d, p), s in best.items()), key=lambda x: -x[2])[:k]


def rrf(*rankings, k=60, top=4):
    score = {}
    for r in rankings:
        for rank, (d, p, _) in enumerate(r):
            score[(d, p)] = score.get((d, p), 0) + 1.0 / (k + rank + 1)
    return sorted(((d, p, s) for (d, p), s in score.items()), key=lambda x: -x[2])[:top]
