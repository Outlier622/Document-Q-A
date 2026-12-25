"""Fetch the pinned public MS MARCO reranker for offline evaluation."""
from evaluation.fetch_bge import ROOT, fetch_files

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
SHA = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
PATH = ROOT / REVISION

if __name__ == "__main__":
    fetch_files(MODEL, REVISION, SHA, ("config.json", "special_tokens_map.json",
                "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"))
