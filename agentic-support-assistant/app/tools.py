"""Tools the agent can call."""
import json
import threading
import uuid
from datetime import datetime, timezone

from .config import ORDERS_PATH, TICKETS_PATH

_lock = threading.Lock()


def get_order_status(order_id: str) -> dict:
    with open(ORDERS_PATH, encoding="utf-8") as f:
        orders = json.load(f)
    order = orders.get(str(order_id))
    if not order:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id, **order}


def create_ticket(summary: str, priority: str = "normal") -> dict:
    ticket = {
        "ticket_id": "T-" + uuid.uuid4().hex[:8].upper(),
        "summary": summary,
        "priority": priority,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
    }
    with _lock:
        tickets = []
        if TICKETS_PATH.exists():
            try:
                tickets = json.loads(TICKETS_PATH.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                tickets = []
        tickets.append(ticket)
        TICKETS_PATH.write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return ticket


def escalate_to_human(reason: str, message: str) -> dict:
    ticket = create_ticket(f"[ESCALATED] {message} | reason: {reason}", "high")
    return {"escalated": True, "ticket_id": ticket["ticket_id"], "reason": reason}
