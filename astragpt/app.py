"""The web server: pages, uploads, and the streaming chat endpoint."""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import PurePath

import anyio
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import agent, config, database, retriever
from .ingest import EXTENSIONS, IngestError
from .tools import Turn

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    database.init_db()
    try:
        retriever.reindex_stale()
    except Exception:
        log.exception("Could not re-index documents after the embedding model changed")
    yield


app = FastAPI(title="AstraGPT", lifespan=lifespan)


class ClosingStream(StreamingResponse):
    """Closes its generator as soon as the browser goes away. Otherwise the code
    after Stop is pressed would only run whenever Python collects the garbage."""

    def __init__(self, generator, **kwargs):
        super().__init__(generator, **kwargs)
        self.generator = generator

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.generator.close)


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=20_000)
    model: str | None = None
    document_ids: list[str] = []


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    return {
        "ready": bool(config.GOOGLE_API_KEY),
        "web_search": bool(config.TAVILY_API_KEY),
        "models": config.MODELS,
        "extensions": sorted(EXTENSIONS),
    }


@app.get("/api/documents")
def documents():
    return retriever.list_documents()


@app.post("/api/documents")
def upload(file: UploadFile):
    # Read one byte past the limit: enough to know it is too large.
    data = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Files can be up to {config.MAX_UPLOAD_MB} MB.")
    try:
        return retriever.add_document(PurePath(file.filename or "upload").name, data)
    except IngestError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        log.exception("Indexing failed")
        raise HTTPException(502, "The file was read, but indexing it failed. Check the server "
                                 "log, then try again.") from error


@app.delete("/api/documents/{document_id}", status_code=204)
def remove_document(document_id: str):
    retriever.delete_document(document_id)


@app.get("/api/search")
def search(q: str):
    """What retrieval finds, without the model. Useful for tuning."""
    return retriever.search(q)


@app.get("/api/conversations")
def conversations():
    return database.list_conversations()


@app.get("/api/conversations/{conversation_id}")
def conversation(conversation_id: str):
    return database.get_messages(conversation_id)


@app.delete("/api/conversations/{conversation_id}", status_code=204)
def remove_conversation(conversation_id: str):
    database.delete_conversation(conversation_id)


@app.get("/api/memories")
def memories():
    return database.list_memories()


@app.delete("/api/memories/{memory_id}", status_code=204)
def remove_memory(memory_id: int):
    database.delete_memory(memory_id)


def explain(error: Exception) -> str:
    text = str(error)
    if "API key" in text or "API_KEY" in text:
        return "Google rejected the API key. Check GOOGLE_API_KEY in .env and restart."
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return "The Gemini quota is used up for now. Wait a little, or pick another model."
    if "NOT_FOUND" in text:
        return "Google doesn't offer this model any more. Pick another, or edit GEMINI_MODELS."
    return "The answer could not be completed. The server log has the details."


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.message.strip()
    if not question:
        raise HTTPException(422, "Write a message first.")
    if not config.GOOGLE_API_KEY:
        raise HTTPException(503, "Add GOOGLE_API_KEY to the .env file and restart to chat.")
    model = request.model if request.model in config.MODELS else config.MODELS[0]
    history = database.get_messages(request.conversation_id, config.HISTORY_MESSAGES)
    database.add_message(request.conversation_id, "user", question)
    turn = Turn(document_ids=request.document_ids)

    def events():
        answer = ""

        def sse(payload: dict) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        # Held in a variable on purpose. Closing this stream waits for the model
        # call to end, so it must not happen before the partial answer is saved.
        stream = agent.run(history, question, model, turn)
        try:
            for event in stream:
                answer += event.get("token", "")
                yield sse(event)
            if not answer.strip():
                yield sse({"error": "The model returned an empty answer. Try rephrasing."})
        except Exception as error:
            log.exception("Chat failed")
            yield sse({"error": explain(error)})
        finally:
            # Also runs when the person presses Stop, so a partial answer is kept.
            sources = agent.cited_sources(answer, turn.sources)
            if answer.strip():
                database.add_message(request.conversation_id, "assistant", answer, sources)
        yield sse({"done": True, "sources": sources})

    return ClosingStream(events(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
