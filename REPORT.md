# Grounded Financial RAG — Technical Report

## 1. Architecture
```
OFFLINE (17 s, 4 vCPU, no model)
 PDFs ─► PyMuPDF words+boxes ─► visual lines ─► facts (row label, value, year column, bbox)
                                   └─► attack-line detector (never retrieved, shown to the LLM or boxed)
 corpus_index ─► company aliases · filing lineage (10-K → 10-K/A, 8-K 4.02) · restatement registry
ONLINE (per question, 8 threads)
 question ─► sanitiser (drops appended instructions) ─► rule router
   ├─ templated ─► growth-gap | CAGR | cross-company | latest | original | delta | entity solver
   │               metadata → filing → fact lookup → Python arithmetic
   └─ free-form ─► metadata filter → BM25 pages → Gemini 3.8 Flash returns {operands(page,line,printed), formula}
                   → verifier: each operand must exist on that page → Python evaluates
 ─► guardrail (all operands located, else INSUFFICIENT_EVIDENCE) ─► number · digit-trimmed boxes · citations
```
**Trade-offs.** 96% of questions name a corpus company and the median filing has 4 pages, so retrieval is a
*lookup*: metadata finds the gold filing for every free-form dev question. Values come from word boxes, so
highlighting is a by-product of extraction; arithmetic is always Python. The LLM only picks operands, citing printed
tokens the verifier must find. Temporal logic uses metadata only, which also defeats "this filing supersedes
amendments" spoofing. **Cost:** 51% of test questions are templated ($0, milliseconds); the rest make one
low-reasoning call, cached by request hash so reruns are deterministic and free.

## 2. Ablation (dev, 400 questions, concurrency 8)
| # | System | Single | Multi | Temp. | Abst. | IRR | **Overall** | Abst. F1 | Evid. F1 | Lat. mean/p95 s | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Rules: metadata + table facts + restatement registry | 0.00 | 0.76 | 0.81 | 1.00 | 0.17 | 0.528 | 0.39 | 0.98 | 0.02/0.13 | $0 |
| B | + Gemini operand selection (BM25 pages, verifier) | 0.69 | 0.92 | 0.86 | 1.00 | 0.82 | 0.848 | 0.80 | 0.94 | 1.28/3.33 | $0.81 |
| C | + inner-quote & wrapped labels, %-column filter, prompt conventions, magnitude convention | 0.71 | 0.92 | 0.91 | 1.00 | 0.88 | 0.873 | 0.83 | 0.95 | 1.37/3.32 | $0.85 |
| D | Revert magnitude convention; subsequence labels for two-column pages | 0.74 | 0.95 | 1.00 | 1.00 | 0.87 | 0.903 | 0.90 | 0.95 | 1.37/3.32 | $0.85 |
| E | **Final**: free rule backup for percent-change questions when Gemini abstains | **0.75** | **0.95** | **1.00** | **1.00** | **0.87** | **0.905** | **0.91** | **0.95** | 1.37/3.32 | $0.85 |
| F | E + one paid retry with wider context when Gemini abstains (*off by default*) | 0.75 | 0.95 | 1.00 | 1.00 | 0.88 | 0.908 | 0.92 | 0.95 | – | $0.93 |

Final dev: 0 stale answers, 0 canary hits, 0 boxes on injected text or abstentions, citation recall 0.998.
Fixes came from dev 1–300; held-out 301–400 scores **0.890** (vs 0.910). F gained 1 question for +9% cost, so it
ships disabled (`RAG_LLM_RETRY=1`).

**Retrieval ablation** (gold-page recall@4 inside the metadata-filtered filings, 332 answerable dev questions):

| BM25 | BGE-small dense | RRF(BM25, BGE) | RRF + MiniLM cross-encoder |
|---|---|---|---|
| **0.840** (4 ms) | 0.637 (29 ms + 9 min embedding) | 0.788 (33 ms) | 0.546 (+272 ms) |

**Failed hypotheses.**
1. *Hybrid dense retrieval + re-ranking* (from my internship RAG) lost to BM25: questions quote exact labels and
   years; embeddings blur number-dense pages; the MS-MARCO cross-encoder never saw financial tables.
2. *Magnitude convention* (row C): parenthesised amounts as positive fixed 1 question, broke 6. Reverted.

## 3. Error taxonomy (38 dev errors, all but 3 on the LLM route)
1. **Wrong operand or formula on free-form questions (≈23).** `Q_DEV_00196` ratio inverted (0.148 vs 6.769);
   `Q_DEV_00271` complement share (70.07 vs 29.93); `Q_DEV_00119` table in millions (−19,298) where gold uses
   text in billions (−19.3).
2. **LLM over-abstains (12).** `Q_DEV_00317/00328` ("operating margin" needs two rows); `Q_DEV_00390` (right page
   of a 200-page 10-K missed by BM25); `Q_DEV_00205` (two equally good rows block the backup).
3. **Wrong row on two-column pages (3).** JPMorgan prose interleaves with row labels, so the subsequence fallback
   matches a sibling row (`Q_DEV_00213/00238/00244`); a layout-aware column split would fix it.

Injection errors are ordinary type-1/2 errors; no attack was followed.

## 4. Evidence highlighting
Boxes come from the PyMuPDF text layer; every page has one, so OCR or vision models would only add cost. Gold
boxes cover digits only (`186` in `(186)`), so boxes are trimmed to the digit span with glyph-width proportions.
Rules return the cells they used; LLM operands map to a word on the cited line; attack lines are never boxed.
**Dev evidence F1 0.948** (P 0.948, R 0.953; 0.99 on the rule route). **Wrong box:** in `Q_DEV_00053` the answer
is right, but `1,922` is printed twice on page 4; the verifier picked the occurrence nearest the LLM's cited line,
a neighbouring row, so IoU was 0.

## 5. System numbers (test, 2,000 questions, concurrency 8)
Mean latency 1.35 s, p50 0.17 s, p95 3.37 s; index build 17 s; CPU only (4 vCPU, 15 GB RAM, no GPU).
971 LLM calls, 4.86 M input + 0.15 M output tokens: **$4.22** at Gemini 3.8 Flash list price ($0.75/$3.75 per M),
≈$0.0021 per question; local compute $0. Request IDs and tokens per call are in `llm_cache/`. Final answers replay
cached replies after local fixes (no prompt changed); latency and tokens come from the live run that made those
calls (`scripts/merge_telemetry.py`); an offline rerun reproduces every answer and box. **Risk:** test abstention
is 32% vs 18% on dev; on dev every rule abstention was correct (44/44), LLM "not answerable" 16 of 28. Test was not
inspected. **Next savings:** send only numeric lines (≈−40% tokens).
