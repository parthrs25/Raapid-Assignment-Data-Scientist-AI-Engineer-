"""Project-relative paths (no absolute paths; override with env vars)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("RAG_DATA_DIR", os.path.join(ROOT, "data"))
CACHE_DIR = os.environ.get("RAG_CACHE_DIR", os.path.join(ROOT, "cache"))
INDEX_DIR = os.path.join(CACHE_DIR, "index")
CORPUS_INDEX = os.path.join(DATA_DIR, "corpus_index.jsonl")
LLM_CACHE = os.path.join(ROOT, "llm_cache")
