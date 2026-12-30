"""End to end through the HTTP API. Retrieval is real; only Gemini is scripted."""
import asyncio
import io
import json

import pytest
from conftest import call
from docx import Document
from langchain_core.messages import AIMessage
from reportlab.pdfgen.canvas import Canvas

from astragpt import config, database, retriever
from astragpt.agent import CITATION
from astragpt.app import app
from astragpt.tools import evaluate

HANDBOOK = b"""# Handbook
## Time off
Employees receive 24 days of paid vacation each year.
## Equipment
Laptops are replaced every three years. Report faults with form QX-7741.
## Travel
Book trains rather than flights for journeys under four hours.
"""
RECIPES = b"Simmer the tomatoes with basil for forty minutes, then season the sauce with salt."


def upload(client, name, data):
    return client.post("/api/documents", files={"file": (name, data)})


def ask(client, message, conversation="c1", **extra):
    response = client.post(
        "/api/chat", json={"conversation_id": conversation, "message": message, **extra}
    )
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def make_pdf(*pages):
    buffer = io.BytesIO()
    canvas = Canvas(buffer)
    for text in pages:
        canvas.drawString(72, 700, text)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


# --- Retrieval ---------------------------------------------------------------

def test_finds_passages_by_meaning_and_by_exact_code(client):
    upload(client, "handbook.md", HANDBOOK)
    upload(client, "recipes.txt", RECIPES)
    # No content word is shared with the passage, so only vectors can find it.
    by_meaning = client.get("/api/search", params={"q": "How much holiday leave do staff get?"}).json()
    assert "24 days" in by_meaning[0]["content"]
    assert by_meaning[0]["location"] == "section Time off"
    by_code = client.get("/api/search", params={"q": "QX-7741"}).json()
    assert "QX-7741" in by_code[0]["content"]


def test_unrelated_question_finds_nothing(client):
    upload(client, "recipes.txt", RECIPES)
    assert client.get("/api/search", params={"q": "quantum chromodynamics lattice"}).json() == []


def test_search_survives_query_syntax(client):
    upload(client, "recipes.txt", RECIPES)
    for query in ['"unbalanced', "a AND (b OR", "NEAR(*)", "???", "-- ; DROP TABLE"]:
        assert client.get("/api/search", params={"q": query}).status_code == 200


def test_pdf_docx_and_csv_keep_their_locations(client):
    upload(client, "report.pdf", make_pdf("Revenue rose in spring.", "The Lisbon office opened in May."))
    assert client.get("/api/search", params={"q": "Lisbon office"}).json()[0]["location"] == "page 2"

    document = Document()
    document.add_heading("Warranty", 1)
    table = document.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Zephyr kettle", "36 months"
    buffer = io.BytesIO()
    document.save(buffer)
    upload(client, "terms.docx", buffer.getvalue())
    found = client.get("/api/search", params={"q": "Zephyr kettle"}).json()[0]
    assert found["location"] == "section Warranty" and "36 months" in found["content"]

    upload(client, "stock.csv", b"item,count\nwidget,5\ngrommet,9\n")
    found = client.get("/api/search", params={"q": "grommet"}).json()[0]
    assert "item: grommet; count: 9" in found["content"]


def test_duplicates_deletion_and_bad_files(client):
    first = upload(client, "a.txt", RECIPES).json()
    again = upload(client, "b.txt", RECIPES).json()
    assert again["duplicate"] and again["id"] == first["id"]
    client.delete(f"/api/documents/{first['id']}")
    assert client.get("/api/documents").json() == []
    assert client.get("/api/search", params={"q": "tomatoes basil"}).json() == []

    assert upload(client, "x.exe", b"MZ").status_code == 422
    assert upload(client, "empty.txt", b"  ").status_code == 422
    assert "damaged" in upload(client, "x.pdf", b"not a pdf").json()["detail"]
    assert "OCR" in upload(client, "scan.pdf", make_pdf("")).json()["detail"]


def test_upload_limit(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert upload(client, "a.txt", b"hello").status_code == 413


def test_failed_indexing_leaves_nothing_behind(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("embedding service down")

    with monkeypatch.context() as patch:
        patch.setattr(retriever, "_store_vectors", fail)
        assert upload(client, "a.txt", RECIPES).status_code == 502
    assert client.get("/api/documents").json() == []
    assert upload(client, "a.txt", RECIPES).json()["duplicate"] is False


def test_changing_the_embedding_model_reindexes(client, monkeypatch):
    upload(client, "recipes.txt", RECIPES)
    monkeypatch.setattr(retriever, "embedding_id", lambda: "another-model")
    retriever._collection.cache_clear()
    assert retriever._vector_search("tomatoes", [client.get("/api/documents").json()[0]["id"]]) == []
    assert retriever.reindex_stale() == 1
    assert retriever._vector_search("tomatoes", [client.get("/api/documents").json()[0]["id"]])
    assert retriever.reindex_stale() == 0


# --- Chat --------------------------------------------------------------------

def test_answer_streams_with_only_the_cited_sources(client, script):
    upload(client, "handbook.md", HANDBOOK)
    model = script(call("search_documents", query="vacation days"), AIMessage("You get 24 days [1]."))
    events = ask(client, "How much vacation do I get?")
    assert events[0]["tool"] == "search_documents" and events[0]["input"] == "vacation days"
    assert events[1] == {"tool_done": "call-search_documents"}
    assert "".join(e.get("token", "") for e in events) == "You get 24 days [1]."
    assert [s["n"] for s in events[-1]["sources"]] == [1]
    assert "24 days" in events[-1]["sources"][0]["content"]
    assert "[1] handbook.md, section Time off" in model.seen[1][-1].content
    saved = client.get("/api/conversations/c1").json()
    assert saved[1]["sources"] == events[-1]["sources"]


def test_selected_documents_limit_search_and_reading(client, script):
    upload(client, "handbook.md", HANDBOOK)
    recipes = upload(client, "recipes.txt", RECIPES).json()
    model = script(
        call("search_documents", query="vacation days QX-7741"),
        call("read_document", name="handbook.md"),
        AIMessage("Not found."),
    )
    ask(client, "Vacation?", document_ids=[recipes["id"]])
    assert "handbook.md" not in model.seen[0][0].content
    assert "24 days" not in model.seen[1][-1].content
    assert model.seen[2][-1].content == "No uploaded document has that name."


def test_read_document_in_parts(client):
    upload(client, "long.txt", "\n\n".join(f"Paragraph {i}. " + "word " * 150 for i in range(12)).encode())
    first, parts = retriever.read_document("LONG", 1, per_part=5)
    last, _ = retriever.read_document("long.txt", 99, per_part=5)
    assert parts == 3 and len(first) == 5
    assert "Paragraph 0" in first[0]["content"] and "Paragraph 11" in last[-1]["content"]


def test_history_is_sent_without_old_citation_numbers(client, script):
    model = script(AIMessage("It is blue [3]."), AIMessage("Yes."))
    ask(client, "What colour?")
    ask(client, "Sure?")
    assert [m.content for m in model.seen[1][1:]] == ["What colour?", "It is blue.", "Sure?"]


def test_memory_is_shared_between_chats(client, script):
    model = script(call("remember", fact="Prefers metric units"), AIMessage("Saved."), AIMessage("Hi."))
    ask(client, "Remember I prefer metric units", "c1")
    ask(client, "Hello", "c2")
    assert "Prefers metric units" in model.seen[2][0].content
    memory = client.get("/api/memories").json()[0]
    client.delete(f"/api/memories/{memory['id']}")
    assert client.get("/api/memories").json() == []


def test_chat_works_again_after_a_failure(client, script):
    script(call("calculator", expression="1+1"), RuntimeError("429 RESOURCE_EXHAUSTED"), AIMessage("Back."))
    events = ask(client, "Add")
    assert "quota" in events[-2]["error"] and events[-1]["done"]
    assert ask(client, "Again")[0]["token"] == "Back."
    assert len(client.get("/api/conversations/c1").json()) == 3


def test_partial_answer_is_kept_when_the_browser_disconnects(client, script):
    script(AIMessage("word " * 500))
    body = json.dumps({"conversation_id": "c1", "message": "Go"}).encode()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "method": "POST",
             "path": "/api/chat", "raw_path": b"/api/chat", "query_string": b"", "http_version": "1.1",
             "headers": [(b"content-type", b"application/json")]}

    async def disconnect_after_five_events():
        received, sent, stopped = False, 0, asyncio.Event()

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            await stopped.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal sent
            sent += 1
            if sent == 5:
                stopped.set()

        await app(scope, receive, send)

    asyncio.run(disconnect_after_five_events())
    saved = database.get_messages("c1")
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert 0 < len(saved[1]["content"].split()) < 500


def test_missing_key_is_explained(client, monkeypatch):
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    response = client.post("/api/chat", json={"conversation_id": "c", "message": "hi"})
    assert response.status_code == 503 and "GOOGLE_API_KEY" in response.json()["detail"]


def test_delete_conversation(client, script):
    script(AIMessage("Hi."))
    ask(client, "Hello")
    client.delete("/api/conversations/c1")
    assert client.get("/api/conversations").json() == []
    assert client.get("/api/conversations/c1").json() == []


# --- Small parts -------------------------------------------------------------

def test_calculator():
    assert evaluate("125 * 48 / 6") == 1000
    assert evaluate("sqrt(16) + 2**3") == 12
    for bad in ("__import__('os').system('id')", "(1).__class__", "9**9**9", "open('x')", "'a'*9"):
        with pytest.raises((ValueError, SyntaxError)):
            evaluate(bad)


def test_citation_pattern():
    assert CITATION.findall("a [1], b [2, 3] c[4] [x] [link](u)") == ["1", "2, 3", "4"]
