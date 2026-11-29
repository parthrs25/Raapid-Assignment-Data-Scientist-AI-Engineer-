#!/usr/bin/env bash
# Optional: models for the retrieval ablation only (not needed by run_eval.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p cache/models/bge-small cache/models/ce-minilm
for f in onnx/model.onnx tokenizer.json; do
  curl -sSL -o "cache/models/bge-small/$(basename $f)" "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/$f"
  curl -sSL -o "cache/models/ce-minilm/$(basename $f)" "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/main/$f"
done
pip install onnxruntime==1.22.1 tokenizers==0.21.4 numpy
