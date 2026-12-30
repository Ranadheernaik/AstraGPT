"""Hybrid retrieval: vector search and keyword search, fused into one ranking.

Vectors find passages that mean the same thing in other words. Keywords find
exact names, codes and numbers that vectors blur. Reciprocal rank fusion merges
the two lists by position, so their unrelated scores never have to be compared.
"""
import hashlib
import logging
import re
import threading
import uuid
from functools import lru_cache

import chromadb
from chromadb.config import Settings

from . import config
from .database import connect, now
from .ingest import parse_file

log = logging.getLogger(__name__)

CANDIDATES = 24  # taken from each search before fusion
RRF_K = 60  # the usual constant: damps the lead of the very top ranks
MIN_SIMILARITY = {"local": 0.2, "gemini": 0.5}  # below this, a vector match is noise
STOPWORDS = set(
    "a an and are as at be been but by can could did do does for from had has have how i if in "
    "into is it its me my of on or our should so than that the their them then there these they "
    "this to was we were what when where which who whom why will with would you your about tell "
    "please document documents file uploaded".split()
)

_ingest_lock = threading.Lock()


def embedding_id() -> str:
    return config.GEMINI_EMBEDDING_MODEL if config.EMBEDDINGS == "gemini" else "local-minilm-l6-v2"


@lru_cache(maxsize=1)
def _embedder():
    if config.EMBEDDINGS == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=config.GEMINI_EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY
        )
    if config.EMBEDDINGS != "local":
        raise RuntimeError('EMBEDDINGS must be "local" or "gemini".')
    # Downloads about 80 MB the first time it is used.
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    return DefaultEmbeddingFunction()


def _embed_passages(texts: list[str]) -> list:
    embedder = _embedder()
    return embedder.embed_documents(texts) if config.EMBEDDINGS == "gemini" else embedder(texts)


def _embed_query(text: str) -> list:
    embedder = _embedder()
    return embedder.embed_query(text) if config.EMBEDDINGS == "gemini" else embedder([text])[0]


@lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(
        path=str(config.DATA_DIR / "chroma"), settings=Settings(anonymized_telemetry=False)
    )
    # Vectors from different models can't be compared, so each has a collection.
    return client.get_or_create_collection(
        re.sub(r"[^a-zA-Z0-9._-]", "-", f"chunks-{embedding_id()}"),
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )


# --- Documents ---------------------------------------------------------------

def _embed_chunks(name: str, chunks: list[tuple[str, str]]) -> list:
    """`chunks` are (location, content)."""
    # The file name and section go into the vector, so "refund rules in the
    # handbook" can match a passage that never names the handbook.
    texts = [f"{name}, {location}\n{content}" if location else f"{name}\n{content}"
             for location, content in chunks]
    return [vector for start in range(0, len(texts), 100)
            for vector in _embed_passages(texts[start:start + 100])]


def _store_vectors(document_id: str, chunk_ids: list[int], vectors: list) -> None:
    for start in range(0, len(chunk_ids), 1000):
        ids = chunk_ids[start:start + 1000]
        _collection().upsert(
            ids=[str(chunk_id) for chunk_id in ids],
            embeddings=vectors[start:start + 1000],
            metadatas=[{"document_id": document_id}] * len(ids),
        )


def add_document(name: str, data: bytes) -> dict:
    digest = hashlib.sha256(data).hexdigest()
    with _ingest_lock:
        with connect() as db:
            existing = db.execute(
                "SELECT id, name, chunk_count FROM documents WHERE sha256 = ?", (digest,)
            ).fetchone()
        if existing:
            return {**dict(existing), "duplicate": True}

        chunks = parse_file(name, data)
        # Embedding is slow, so it happens before the transaction locks the database.
        vectors = _embed_chunks(name, [(c.location, c.text) for c in chunks])
        document_id = uuid.uuid4().hex
        try:
            with connect() as db:
                db.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                    (document_id, name, digest, len(chunks), embedding_id(), now()),
                )
                chunk_ids = [
                    db.execute(
                        "INSERT INTO chunks (document_id, position, location, content) "
                        "VALUES (?, ?, ?, ?)",
                        (document_id, position, chunk.location, chunk.text),
                    ).lastrowid
                    for position, chunk in enumerate(chunks)
                ]
                _store_vectors(document_id, chunk_ids, vectors)
        except Exception:
            _delete_vectors(document_id)
            raise
    return {"id": document_id, "name": name, "chunk_count": len(chunks), "duplicate": False}


def list_documents() -> list[dict]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT id, name, chunk_count FROM documents ORDER BY created_at DESC"
        )]


def _delete_vectors(document_id: str) -> None:
    _collection().delete(where={"document_id": document_id})


def delete_document(document_id: str) -> None:
    with _ingest_lock:
        with connect() as db:
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        _delete_vectors(document_id)


def reindex_stale() -> int:
    """Re-embed documents that were indexed with a different embedding model."""
    with connect() as db:
        stale = db.execute(
            "SELECT id, name FROM documents WHERE embedded_with != ?", (embedding_id(),)
        ).fetchall()
    for document in stale:
        log.info("Re-indexing %s with %s", document["name"], embedding_id())
        with connect() as db:
            rows = db.execute(
                "SELECT id, location, content FROM chunks WHERE document_id = ?", (document["id"],)
            ).fetchall()
        vectors = _embed_chunks(document["name"], [(r["location"], r["content"]) for r in rows])
        _store_vectors(document["id"], [r["id"] for r in rows], vectors)
        with connect() as db:
            db.execute("UPDATE documents SET embedded_with = ? WHERE id = ?",
                       (embedding_id(), document["id"]))
    return len(stale)


# --- Search ------------------------------------------------------------------

def _vector_search(query: str, document_ids: list[str]) -> list[int]:
    result = _collection().query(
        query_embeddings=[_embed_query(query)],
        n_results=CANDIDATES,
        where={"document_id": {"$in": document_ids}},
        include=["distances"],
    )
    floor = MIN_SIMILARITY[config.EMBEDDINGS]
    return [int(chunk_id) for chunk_id, distance in zip(result["ids"][0], result["distances"][0])
            if 1 - distance >= floor]


def _keyword_search(query: str, document_ids: list[str]) -> list[int]:
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS]
    if not words:
        return []
    marks = ",".join("?" * len(document_ids))
    with connect() as db:
        rows = db.execute(
            f"SELECT chunks.id FROM chunks_fts JOIN chunks ON chunks.id = chunks_fts.rowid "
            f"WHERE chunks_fts MATCH ? AND chunks.document_id IN ({marks}) "
            f"ORDER BY bm25(chunks_fts) LIMIT {CANDIDATES}",
            (" OR ".join(f'"{w}"' for w in dict.fromkeys(words)), *document_ids),
        )
        return [r["id"] for r in rows]


def _load_chunks(where: str, params: tuple) -> list[dict]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT chunks.id, documents.name AS title, chunks.location, chunks.content "
            f"FROM chunks JOIN documents ON documents.id = chunks.document_id {where}", params
        )]


def _in_scope(document_ids: list[str] | None) -> list[dict]:
    """The library, or the part of it the person selected."""
    return [d for d in list_documents() if not document_ids or d["id"] in document_ids]


def search(query: str, document_ids: list[str] | None = None, k: int | None = None) -> list[dict]:
    scope = [d["id"] for d in _in_scope(document_ids)]
    if not scope or not query.strip():
        return []
    scores: dict[int, float] = {}
    for ranking in (_vector_search(query, scope), _keyword_search(query, scope)):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
    best = sorted(scores, key=scores.get, reverse=True)[: k or config.TOP_K]
    found = _load_chunks(f"WHERE chunks.id IN ({','.join('?' * len(best))})", tuple(best))
    return sorted(found, key=lambda chunk: best.index(chunk["id"]))


def read_document(name: str, part: int = 1, document_ids: list[str] | None = None,
                  per_part: int = 40) -> tuple[list[dict], int]:
    """Consecutive passages of one document, and how many parts it has."""
    scope = _in_scope(document_ids)
    wanted = name.strip().lower()
    match = next((d for d in scope if d["name"].lower() == wanted), None) or next(
        (d for d in scope if wanted and wanted in d["name"].lower()), None
    )
    if not match:
        return [], 0
    parts = -(-match["chunk_count"] // per_part)
    part = min(max(part, 1), parts)
    return _load_chunks(
        "WHERE document_id = ? ORDER BY position LIMIT ? OFFSET ?",
        (match["id"], per_part, (part - 1) * per_part),
    ), parts
