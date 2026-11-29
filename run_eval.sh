#!/usr/bin/env bash
# Reproduce predictions:   bash run_eval.sh --input data/test.jsonl --output preds.jsonl
# Options: --concurrency N (default 8), --no-llm (rules only), --offline (use cached LLM replies only)
set -euo pipefail
cd "$(dirname "$0")"

INPUT=""; OUTPUT=""; EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --concurrency) EXTRA+=(--concurrency "$2"); shift 2 ;;
    --no-llm) EXTRA+=(--no-llm); shift ;;
    --offline) export RAG_LLM_OFFLINE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$INPUT" && -n "$OUTPUT" ]] || { echo "usage: bash run_eval.sh --input data/test.jsonl --output preds.jsonl" >&2; exit 2; }

export PYTHONHASHSEED=0
# 1) index (built once, cached in cache/index; ~20 s on 4 CPU cores)
python3 -m rag.pdfindex 4
# 2) answer every question at concurrency 8 (LLM replies are cached in llm_cache/ -> deterministic reruns)
python3 -m rag.run --input "$INPUT" --output "$OUTPUT" ${EXTRA[@]+"${EXTRA[@]}"}
