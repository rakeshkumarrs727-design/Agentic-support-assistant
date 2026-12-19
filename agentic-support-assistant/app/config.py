import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KB_PATH = DATA_DIR / "knowledge_base.json"
ORDERS_PATH = DATA_DIR / "orders.json"
TICKETS_PATH = Path(os.getenv("TICKETS_PATH", BASE_DIR / "tickets.json"))

TOP_K = 3
# Minimum cosine similarity needed to trust a retrieved answer.
# Below this the assistant escalates to a human agent.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.15"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
