"""Optional LLM answer generation. Falls back to extractive answers offline."""
from typing import List, Optional

from .config import OPENAI_API_KEY, OPENAI_MODEL
from .retriever import Hit


def generate_answer(question: str, hits: List[Hit]) -> Optional[str]:
    """Return an LLM-written answer grounded in `hits`, or None if no LLM is configured."""
    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI  # imported lazily: optional dependency

        client = OpenAI(api_key=OPENAI_API_KEY)
        context = "\n\n".join(f"[{h.title}] {h.text}" for h in hits)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": "You are a customer support assistant. "
                 "Answer ONLY using the context. If the context is insufficient, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return resp.choices[0].message.content
    except Exception:
        return None  # any LLM failure -> use extractive fallback
