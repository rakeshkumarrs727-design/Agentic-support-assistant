"""Evaluate retrieval accuracy (hit@1, hit@3) and response relevance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import KB_PATH  # noqa: E402
from app.retriever import KnowledgeBase  # noqa: E402

CASES = [
    ("How do I return a product?", "kb1"),
    ("When will I get my money back?", "kb2"),
    ("How long does express shipping take?", "kb3"),
    ("How can I see live delivery status of my order?", "kb4"),
    ("I forgot my password", "kb5"),
    ("Do you accept UPI payments?", "kb6"),
    ("I want to cancel my order before it ships", "kb7"),
    ("Is there a warranty on electronics?", "kb8"),
    ("How do I delete my account permanently?", "kb9"),
    ("My item arrived damaged", "kb10"),
]

if __name__ == "__main__":
    kb = KnowledgeBase(KB_PATH)
    h1 = h3 = 0
    for q, exp in CASES:
        ids = [h.id for h in kb.search(q, 3)]
        h1 += bool(ids) and ids[0] == exp
        h3 += exp in ids
        print(f"{'OK ' if ids and ids[0]==exp else 'MISS'} {q!r} -> {ids}")
    n = len(CASES)
    print(f"\nHit@1: {h1}/{n} = {h1/n:.0%}   Hit@3: {h3}/{n} = {h3/n:.0%}")
