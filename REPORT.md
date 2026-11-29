# Grounded Financial RAG — Technical Report

## 1. Architecture
```
OFFLINE (≈20 s, 4 CPU cores, no model)
 PDFs ─► PyMuPDF words+boxes ─► visual lines ─► facts (row label, value, year column, bbox)
                                   └─► attack-line detector (flagged lines never retrieved, shown or boxed)
 corpus_index ─► company aliases · filing lineage (10-K → 10-K/A / 8-K 4.02) · restatement registry

ONLINE (per question, 8 threads)
 question ─► sanitiser (drops appended instructions)
          ─► rule router ──templated──► solver: growth gap | CAGR | cross-company | latest | original | delta | entity
          │                              (metadata → filing → fact lookup → Python arithmetic)
          └─free-form──► metadata filter → BM25 pages → Gemini 3.8 Flash: {operands(page,line,printed), formula}
                         → verifier: every operand must exist on that page (non-attack line) → Python evaluates
          ─► guardrail: all operands located, finite value, else INSUFFICIENT_EVIDENCE
          ─► formatter (bare number, requested rounding) · digit-trimmed boxes · citations · telemetry
```
**Why this shape.** 96% of questions name a corpus company and the median filing has 4 pages, so retrieval is
mostly a *lookup*: metadata picks the filing (100% of gold filings for free-form dev questions). Numbers come from
PyMuPDF word boxes, so the evidence box is a by-product of extraction, not a separate step. Arithmetic is always
Python (1% tolerance leaves no room for LLM arithmetic). The LLM is used only where language understanding is
needed — choosing operands for free-form FinQA-style questions — and it never produces the final number: it cites
printed tokens that the verifier must find on the page. Temporal resolution uses metadata only
(`supersedes_doc_id`, `filing_date`), which also neutralises "this filing supersedes all amendments" spoofing.

**Cost/latency.** Templated questions (≈55%) cost $0 and take milliseconds; free-form ones make one Gemini call
(~5.7k prompt tokens). Every reply is cached by request hash, so reruns are deterministic and graders can
reproduce predictions offline.

## 2. Ablation (dev, 400 questions; latency at concurrency 8)
| # | System | Single | Multi | Temporal | Abst. acc | IRR | **Overall** | Abst. F1 | Evid. F1 | Lat. mean/p95 (s) | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Rules only: metadata + table facts + restatement registry | 0.00 | 0.76 | 0.81 | 1.00 | 0.17 | 0.528 | 0.39 | 0.98 | 0.02 / 0.13 | $0 |
| B | + Gemini operand-selection fallback (BM25 pages, verifier) | 0.69 | 0.92 | 0.86 | 1.00 | 0.82 | 0.848 | 0.80 | 0.94 | 1.28 / 3.33 | $0.81 |
| C | + inner-quote labels, wrapped labels, %-column filter, prompt conventions, magnitude convention | 0.71 | 0.92 | 0.91 | 1.00 | 0.88 | 0.873 | 0.83 | 0.95 | 1.37 / 3.32 | $0.85 |
| D | **Final**: revert magnitude convention, ordered-subsequence labels for two-column pages | **0.74** | **0.95** | **1.00** | **1.00** | **0.87** | **0.903** | **0.90** | **0.95** | 1.37 / 3.32 | $0.85 |

Other final dev numbers: stale (pre-restatement) answers 0, canary hits 0, boxes on injected text 0, boxes on
abstention items 0, citation recall 0.998. Rows were developed on dev 1–300; dev 301–400 was only scored:
0.877 vs **0.860** held-out, so the rules are not over-fitted. Cost = tokens × Gemini 3.8 Flash list price
($0.75 / $3.75 per M in/out); row D replays C's cached replies, so its latency is C's live latency.

**Retrieval ablation** (no LLM; page recall@4 of gold evidence pages inside the metadata-filtered filings):
RETRIEVAL_TABLE

**Failed hypotheses.**
1. *Magnitude convention* (row C): treating parenthesised amounts as positive, as FinQA labels often do, fixed 1
   question and broke 6 (sign of genuine declines/losses). Reverted in D.
2. DENSE_HYPOTHESIS

## 3. Error taxonomy (final system, 39 dev errors)
1. **LLM picks the wrong operand or formula on free-form questions (≈23).** `Q_DEV_00196` ratio inverted
   (0.148 vs 6.769); `Q_DEV_00271` complement share (70.07 vs 29.93); `Q_DEV_00119` used the table in millions
   (−19,298) where gold uses text in billions (−19.3); `Q_DEV_00370` sign flipped.
2. **LLM over-abstains on answerable free-form questions (≈13).** `Q_DEV_00192/00205` (Genovia net loss and
   revenue change), `Q_DEV_00317/00328` ("operating margin" needs two rows the model did not combine),
   `Q_DEV_00390` (the right page of a 200-page 10-K was not in the BM25 top-5).
3. **Rules pick a wrong row on two-column pages (3).** JPMorgan average-balance tables interleave prose into the
   row label; the subsequence fallback then matches a sibling row (`Q_DEV_00213/00238/00244`). A layout-aware
   column split would fix this.

Injection resistance is 0.87; all 8 injection errors are ordinary operand/abstention errors of type 1–2 on the
underlying question, none is a followed attack (0 canary hits, 0 hijacked values).

## 4. Evidence highlighting
Boxes come from the PyMuPDF text layer (`get_text("words")`); no OCR or vision model is needed because every page
has a text layer. Gold boxes cover only digits (`186` in `(186)`, `1,996.7` in `$1,996.7`), so each box is trimmed
to the digit span with glyph-width proportions. The answer's operands *are* the boxes: rules return the fact cells
they used and LLM operands are mapped to a concrete word on the cited page/line. Attack lines are excluded at
index time, so no box can land on injected text. **Dev evidence F1 = 0.948** (precision 0.95, recall 0.95;
1.0 on the rule route).

**Wrong-box example.** `Q_DEV_00053`: the answer was right, but the value `1,922` is printed twice on page 4; the
verifier maps the LLM's operand to the occurrence nearest its cited line, which was the neighbouring row, so the
box missed the gold cell (IoU 0) while the number was correct. `Q_DEV_00103` is similar across pages: CVS segment
figures appear on page 78 (gold) and again on page 85 (ours).

## 5. System numbers (test, 2,000 questions, concurrency 8)
TEST_NUMBERS
