# AstraGPT

Chat with your own documents. Every answer links to the exact passages it came from.

AstraGPT is built with FastAPI, LangGraph, Google Gemini, ChromaDB and SQLite. The idea comes
from [DIVYASREE1610/AstraGPT](https://github.com/DIVYASREE1610/AstraGPT). The code here is new.

## Features

- Reads PDF, DOCX, TXT, MD, CSV and PY files, and remembers the page, section or rows of each passage
- Hybrid search: meaning (vectors) and exact words (keywords), merged into one ranking
- Clickable citations that open the source passage
- One document library for all chats, with checkboxes to search only some documents
- An agent that chooses its tools: search, read a whole document, calculate, remember, search the web
- Streaming answers, a Stop button, saved chats, dictation, dark mode and a phone layout

## Run it

You need Python 3.11, 3.12 or 3.13, and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Ranadheernaik/AstraGPT.git
cd AstraGPT
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Put your key in `.env` as `GOOGLE_API_KEY`, then run:

```bash
python run.py
```

Open http://127.0.0.1:8080. The first upload downloads a small embedding model (about 80 MB).
For web search, also set `TAVILY_API_KEY`.

With Docker:

```bash
docker build -t astragpt .
docker run -p 127.0.0.1:8080:8080 --env-file .env -v astragpt-data:/data astragpt
```

## How the RAG works

1. **Parse.** `ingest.py` extracts text and keeps its location. CSV rows repeat their column names.
2. **Chunk.** Text is split into pieces of about 900 characters with some overlap.
3. **Embed.** Each piece becomes a vector, stored in ChromaDB. The file name and section are included.
   The text also goes into an SQLite full-text index.
4. **Retrieve.** A question runs through both indexes. Reciprocal rank fusion merges the two
   rankings, and the best 6 passages go to the model.
5. **Answer.** The model cites passages by number. The app keeps only the numbers that match a
   passage it really retrieved.

To see what retrieval finds without the model, open `/api/search?q=your+question`.

## Settings

All settings are in `.env.example`. The ones that matter most:

| Setting | Default | Use |
|---|---|---|
| `EMBEDDINGS` | `local` | `local` is free, runs on your machine and suits English. `gemini` handles other languages and uses API quota. Documents are re-indexed at the next start. |
| `GEMINI_MODELS` | three models | The model menu. The first is the default. |
| `TOP_K` | `6` | Passages per search. Raise it if answers miss details. |

## Privacy and deployment

Files are parsed and stored on your machine. The passages that are retrieved for a question are sent
to Google so that Gemini can answer.

There is no sign-in: anyone who can open the app can read every chat and document. Keep it on
your own machine, or put it behind a login before you put it online.

## Code

```text
run.py               starts the server
astragpt/app.py       web server and streaming
astragpt/agent.py     LangGraph agent and prompt
astragpt/tools.py     the agent's tools
astragpt/retriever.py indexing and hybrid search
astragpt/ingest.py    file parsing and chunking
astragpt/database.py  SQLite storage
static/index.html    the interface
tests/               run with: pip install -r requirements-dev.txt && python -m pytest
```
