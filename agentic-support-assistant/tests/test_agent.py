import os
import tempfile

os.environ["TICKETS_PATH"] = os.path.join(tempfile.mkdtemp(), "tickets.json")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def chat(msg):
    r = client.post("/chat", json={"message": msg})
    assert r.status_code == 200
    return r.json()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_rag_answer():
    r = chat("How long do refunds take?")
    assert r["action"] == "answer"
    assert "5 to 7" in r["answer"]


def test_order_tool():
    r = chat("Where is my order 1001?")
    assert r["action"] == "tool" and "Shipped" in r["answer"]


def test_unknown_order_escalates():
    assert chat("track order 9999")["action"] == "escalated"


def test_human_request():
    assert chat("I want to talk to a human")["action"] == "escalated"


def test_low_confidence_escalates():
    assert chat("What is the meaning of quantum chromodynamics?")["action"] == "escalated"


def test_create_ticket():
    assert chat("Please create a ticket for my broken charger")["action"] == "tool"


def test_empty_message():
    assert chat("   ")["action"] == "answer"
