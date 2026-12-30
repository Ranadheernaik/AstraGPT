"""The tools the agent can call. `Turn` carries what one question needs."""
import ast
import math
import operator
import threading
from dataclasses import dataclass, field

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from . import config, database, retriever

_cite_lock = threading.Lock()


@dataclass
class Turn:
    """State for one question. It is passed to the tools, never kept globally,
    so two chats answering at the same time can't see each other's sources."""

    document_ids: list[str] = field(default_factory=list)  # empty means all
    sources: list[dict] = field(default_factory=list)

    def cite(self, passages: list[dict]) -> str:
        """Number each passage, so that the answer can cite it as [n]."""
        blocks = []
        with _cite_lock:  # tools can run in parallel
            for passage in passages:
                source = next((s for s in self.sources if s["key"] == passage["key"]), None)
                if not source:
                    source = {"n": len(self.sources) + 1, **passage}
                    self.sources.append(source)
                where = f", {source['location']}" if source["location"] else ""
                blocks.append(f"[{source['n']}] {source['title']}{where}\n{source['content']}")
        return "\n\n".join(blocks)


def _from_chunks(chunks: list[dict]) -> list[dict]:
    return [
        {"key": f"chunk:{c['id']}", "kind": "document", "title": c["title"],
         "location": c["location"], "content": c["content"], "url": ""}
        for c in chunks
    ]


@tool
def search_documents(query: str, runtime: ToolRuntime[Turn]) -> str:
    """Search the user's uploaded documents for passages that answer a question.

    Write a specific, standalone query: replace words like "it" with what they
    refer to. Search again with other words if the first passages fall short.
    """
    turn = runtime.context
    chunks = retriever.search(query, turn.document_ids)
    return turn.cite(_from_chunks(chunks)) or "No matching passages in the uploaded documents."


@tool
def read_document(name: str, runtime: ToolRuntime[Turn], part: int = 1) -> str:
    """Read an uploaded document in order. Use this to summarize or review a
    whole document. Long documents have several parts."""
    turn = runtime.context
    chunks, parts = retriever.read_document(name, part, turn.document_ids)
    if not chunks:
        return "No uploaded document has that name."
    return f"Part {min(max(part, 1), parts)} of {parts}\n\n{turn.cite(_from_chunks(chunks))}"


@tool
def web_search(query: str, runtime: ToolRuntime[Turn]) -> str:
    """Search the web for current events, prices, releases or other recent facts."""
    from tavily import TavilyClient

    results = TavilyClient(api_key=config.TAVILY_API_KEY).search(query, max_results=5)["results"]
    return runtime.context.cite([
        {"key": r["url"], "kind": "web", "title": r["title"], "location": "",
         "content": r["content"], "url": r["url"]}
        for r in results
    ]) or "No web results."


@tool
def remember(fact: str) -> str:
    """Save a lasting fact or preference about the user, only when they ask you to."""
    database.add_memory(fact.strip())
    return "Saved."


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCTIONS = {name: getattr(math, name) for name in
              ("sqrt", "sin", "cos", "tan", "log", "log10", "log2", "exp", "floor", "ceil")}
_FUNCTIONS.update(abs=abs, round=round, min=min, max=max)


def evaluate(expression: str) -> float:
    """Arithmetic only. Python's eval() would let a prompt run code here."""

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id in ("pi", "e"):
            return getattr(math, node.id)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6):
                raise ValueError("that power is too large")
            return _OPERATORS[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and not node.keywords):
            return _FUNCTIONS[node.func.id](*[visit(arg) for arg in node.args])
        raise ValueError("only arithmetic is supported")

    if len(expression) > 500:
        raise ValueError("the expression is too long")
    return visit(ast.parse(expression.strip(), mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Work out arithmetic exactly, such as 125 * 48 / 6 or sqrt(2) * 10."""
    try:
        return str(evaluate(expression))
    except (ValueError, SyntaxError, ArithmeticError, TypeError, RecursionError) as error:
        return f"Could not calculate that: {error}"


def available_tools() -> list:
    tools = [search_documents, read_document, calculator, remember]
    return tools + [web_search] if config.TAVILY_API_KEY else tools
