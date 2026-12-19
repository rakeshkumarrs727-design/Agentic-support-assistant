# Agentic AI Customer Support Assistant

RAG-based support assistant with tool calling and human escalation.
**Stack:** Python, FastAPI, FAISS, scikit-learn (TF-IDF embeddings), optional LLM (OpenAI).

## How it works
1. **Retriever** – knowledge-base passages are embedded (TF-IDF) and stored in a FAISS index; queries use cosine similarity search.
2. **Agent** – routes each message through multi-step logic:
   - asks for a human -> escalate
   - order tracking -> `get_order_status` tool
   - "create a ticket" -> `create_ticket` tool
   - otherwise RAG; if best similarity < threshold -> escalate to a human
3. **LLM (optional)** – set `OPENAI_API_KEY` (and `pip install openai`) for generated answers grounded in retrieved context. Without a key it returns the best retrieved passage, so the project runs fully offline.
4. **Evaluation** – `scripts/evaluate.py` reports retrieval Hit@1 / Hit@3.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs, or:
```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"message":"How long do refunds take?"}'
```
Try: `Where is my order 1001?`, `I want to talk to a human`, `create a ticket for my broken charger`.

## Test & evaluate
```bash
pytest -q
python scripts/evaluate.py
```
