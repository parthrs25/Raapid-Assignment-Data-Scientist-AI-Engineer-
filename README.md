# RAAPID Hiring Assignment - Grounded Financial RAG with Evidence Highlighting

Start with **Problem_Statement.pdf**. It is the full brief.

- `data/corpus/`: filing PDFs; metadata in `data/corpus_index.jsonl`
- `data/dev.jsonl`: 400 development questions with answers, evidence pages and evidence boxes
- `data/test.jsonl`: 2,000 test questions; submit predictions for every `query_id`
- `tools/evaluate_dev.py`: score your dev predictions, answers and evidence boxes (`python tools/evaluate_dev.py --preds dev_preds.jsonl`)
- `tools/highlight_evidence.py`: draw your boxes (and the dev gold boxes) on the PDFs to check them by eye
- `sample_submission/`: format examples. All values are placeholders.

The data is provided solely for this assessment. Please do not redistribute it.
