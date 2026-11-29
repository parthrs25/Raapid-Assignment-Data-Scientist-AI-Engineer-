# RAAPID Hiring Assignment - Grounded Financial RAG with Evidence Highlighting

Start with **Problem_Statement.pdf** for the brief, and **REPORT.md** for the design, ablations and error analysis.

## Quick start
```bash
pip install -r requirements.txt          # pymupdf only; the rest is the Python standard library
bash run_eval.sh --input data/test.jsonl --output preds.jsonl
python tools/evaluate_dev.py --preds dev_preds.jsonl
```
`run_eval.sh` builds the page index once (`cache/index`, ~20 s on 4 cores) and answers every question at
concurrency 8. Options: `--no-llm` (rules only), `--offline` (use only cached LLM replies), `--concurrency N`.
`RAG_LLM_RETRY=1` enables an optional paid retry when the LLM abstains (ablation row F in REPORT.md; off by default).

### LLM fallback and API key
Free-form questions are parsed by Gemini 3.8 Flash. **No key is stored in this repository.** The client sends
`Authorization: Bearer $GEMINI_API_KEY` to Gemini's OpenAI-compatible endpoint:
```bash
export GEMINI_API_KEY=...        # your own key
```
Every LLM reply is cached in `llm_cache/` (keyed by the exact request), so the submitted `preds.jsonl` and
`dev_preds.jsonl` reproduce **without any key** (`--offline`). On an unseen question set without a key, the
templated families still run; free-form questions abstain.

## Layout
| Path | What |
|---|---|
| `rag/pdfindex.py` | PDF -> words + boxes -> visual lines -> (row label, value, year column) facts; attack-line flags |
| `rag/store.py` | metadata, company resolver, filing lineage (10-K -> 10-K/A / 8-K 4.02), restatement registry, fact lookup |
| `rag/pattern_solver.py` | free rule backup for percent-change questions when the LLM abstains |
| `rag/rules.py` | rule parser + router + solvers for the templated families (growth gap, CAGR, latest/original/delta, abstention) |
| `rag/llm_route.py`, `rag/llm.py` | LLM fallback: metadata + BM25 pages -> Gemini picks operands + formula -> Python verifies & computes |
| `rag/attacks.py` | trust boundary: question-suffix sanitiser, document attack-line detector |
| `rag/evidence.py` | digit-trimmed evidence boxes |
| `rag/pipeline.py`, `rag/run.py` | per-question pipeline + concurrent batch runner with telemetry |
| `rag/retrieval.py`, `rag/dense.py` | BM25 (used) and BGE / RRF / cross-encoder (ablation only) |
| `experiments/` | retrieval ablation |
| `outputs/` | submitted predictions, logs and metrics |
