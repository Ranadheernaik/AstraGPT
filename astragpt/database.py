"""SQLite storage: chats, memories, documents, and the keyword index."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY, content TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
    chunk_count INTEGER NOT NULL, embedded_with TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL, location TEXT NOT NULL, content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id, position);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect():
    """One connection per operation: commits on success, rolls back on error."""
    conn = sqlite3.connect(config.DATA_DIR / "astragpt.db", timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(SCHEMA)


# --- Conversations -----------------------------------------------------------

def add_message(conversation_id: str, role: str, content: str, sources: list | None = None) -> None:
    title = " ".join(content.split())
    title = title[:48] + ("…" if len(title) > 48 else "")
    with connect() as db:
        db.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
            (conversation_id, title, now(), now()),
        )
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, sources, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(sources or []), now()),
        )


def list_conversations() -> list[dict]:
    with connect() as db:
        rows = db.execute("SELECT id, title FROM conversations ORDER BY updated_at DESC")
        return [dict(r) for r in rows]


def get_messages(conversation_id: str, limit: int = -1) -> list[dict]:
    """The newest `limit` messages (all when negative), oldest first."""
    with connect() as db:
        rows = db.execute(
            "SELECT role, content, sources FROM messages WHERE conversation_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"])} for r in reversed(rows)]


def delete_conversation(conversation_id: str) -> None:
    with connect() as db:
        db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


# --- Memories (shared by every chat) -----------------------------------------

def add_memory(content: str) -> None:
    with connect() as db:
        db.execute(
            "INSERT OR IGNORE INTO memories (content, created_at) VALUES (?, ?)", (content, now())
        )


def list_memories() -> list[dict]:
    with connect() as db:
        return [dict(r) for r in db.execute("SELECT id, content FROM memories ORDER BY id")]


def delete_memory(memory_id: int) -> None:
    with connect() as db:
        db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
