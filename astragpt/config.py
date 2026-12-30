"""All settings come from environment variables (or a .env file)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR") or ROOT / "data")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

# The first model is the default. Google retires models regularly, so the list
# is configurable: https://ai.google.dev/gemini-api/docs/models
MODELS = [
    m.strip()
    for m in (
        os.getenv("GEMINI_MODELS") or "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-4-argon"
    ).split(",")
    if m.strip()
]

# "local" runs a small model on this machine: free, private, English-focused.
# "gemini" calls Google: multilingual, uses API quota.
EMBEDDINGS = (os.getenv("EMBEDDINGS") or "local").strip().lower()
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001"

# The local model reads 256 tokens at most, which is about 900 characters.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE") or 900)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP") or 150)
TOP_K = int(os.getenv("TOP_K") or 6)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB") or 25)
HISTORY_MESSAGES = int(os.getenv("HISTORY_MESSAGES") or 20)

HOST = os.getenv("HOST") or "127.0.0.1"
PORT = int(os.getenv("PORT") or 8080)
