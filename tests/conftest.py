import json
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from astragpt import agent, config, retriever
from astragpt.app import app


class ScriptedModel(BaseChatModel):
    """Stands in for Gemini: returns the scripted replies and records its input."""

    replies: list
    seen: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._generate(messages).generations[0].message
        for call in reply.tool_calls:
            part = {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": 0}
            yield ChatGenerationChunk(message=AIMessageChunk("", tool_call_chunks=[part]))
        for word in re.findall(r"\S+\s*", reply.content):
            chunk = ChatGenerationChunk(message=AIMessageChunk(word))
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk


def call(tool, /, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": f"call-{tool}"}])


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "test")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")
    monkeypatch.setattr(config, "EMBEDDINGS", "local")
    retriever._collection.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    retriever._collection.cache_clear()


@pytest.fixture
def script(monkeypatch):
    def install(*replies):
        model = ScriptedModel(replies=list(replies), seen=[])
        monkeypatch.setattr(agent, "get_llm", lambda name: model)
        return model

    return install
