"""RAG retriever: TF-IDF embeddings + FAISS inner-product index."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem(tok: str) -> str:
    """Very light suffix stripping so 'refunds' matches 'refund'."""
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str):
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


@dataclass
class Hit:
    id: str
    title: str
    text: str
    score: float


class KnowledgeBase:
    def __init__(self, path: Path):
        with open(path, encoding="utf-8") as f:
            self.docs = json.load(f)
        if not self.docs:
            raise ValueError("Knowledge base is empty")
        corpus = [f"{d['title']}. {d['text']}" for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            ngram_range=(1, 2), sublinear_tf=True,
        )
        matrix = self.vectorizer.fit_transform(corpus).toarray().astype("float32")
        faiss.normalize_L2(matrix)  # inner product == cosine similarity
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    def search(self, query: str, k: int = 3) -> List[Hit]:
        vec = self.vectorizer.transform([query]).toarray().astype("float32")
        if not np.any(vec):  # no known words in the query
            return []
        faiss.normalize_L2(vec)
        k = min(k, len(self.docs))
        scores, idxs = self.index.search(vec, k)
        hits = []
        for s, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            d = self.docs[i]
            hits.append(Hit(d["id"], d["title"], d["text"], float(s)))
        return hits
