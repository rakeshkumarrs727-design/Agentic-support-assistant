from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel

from .agent import SupportAgent

app = FastAPI(title="Agentic AI Customer Support Assistant", version="1.0.0")
agent = SupportAgent()


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(agent.kb.docs)}


@app.post("/chat")
def chat(req: ChatRequest):
    return asdict(agent.handle(req.message))
