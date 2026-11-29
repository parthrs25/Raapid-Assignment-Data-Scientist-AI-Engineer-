#!/usr/bin/env bash
# Build the codebase zip for the submission form (corpus, caches of the PDF index and model weights excluded).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p submission
git archive --format=zip -o submission/codebase.zip HEAD -- . ':(exclude)data' ':(exclude)**/.DS_Store' ':(exclude).DS_Store'
cp preds.jsonl dev_preds.jsonl system_metrics.json REPORT.md submission/
ls -la submission
