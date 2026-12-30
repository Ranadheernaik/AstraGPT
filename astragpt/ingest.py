"""Turn an uploaded file into chunks that remember where they came from."""
import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as open_docx
from docx.table import Table
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from . import config

EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".py", ".csv"}


class IngestError(ValueError):
    """A problem with the file that the person who uploaded it can act on."""


@dataclass
class Chunk:
    text: str
    location: str  # "page 3", "section Pricing", "rows 1-12", or "" when unknown


def parse_file(name: str, data: bytes) -> list[Chunk]:
    suffix = Path(name).suffix.lower()
    if suffix not in EXTENSIONS:
        raise IngestError(f"Unsupported file type. Use one of: {', '.join(sorted(EXTENSIONS))}.")
    try:
        if suffix == ".pdf":
            sections = _read_pdf(data)
        elif suffix == ".docx":
            sections = _read_docx(data)
        elif suffix == ".md":
            sections = _read_markdown(_decode(data))
        elif suffix == ".csv":
            return _chunk_csv(_decode(data))
        else:
            sections = [("", _decode(data))]
    except IngestError:
        raise
    except Exception as error:
        raise IngestError(f"This {suffix} file could not be read. It may be damaged.") from error

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = [
        Chunk(piece, location)
        for location, text in sections
        for piece in splitter.split_text(text)
        if piece.strip()
    ]
    if not chunks:
        hint = " Scanned PDFs need text recognition (OCR) first." if suffix == ".pdf" else ""
        raise IngestError("No text was found in this file." + hint)
    return chunks


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _read_pdf(data: bytes) -> list[tuple[str, str]]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise IngestError("This PDF is password protected. Remove the password and try again.")
    return [
        (f"page {number}", page.extract_text() or "")
        for number, page in enumerate(reader.pages, start=1)
    ]


def _read_docx(data: bytes) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for block in open_docx(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                sections[-1][1].append(" | ".join(cell.text.strip() for cell in row.cells))
        elif block.text.strip():
            if (block.style.name or "").startswith(("Heading", "Title")):
                sections.append((f"section {block.text.strip()[:80]}", []))
            sections[-1][1].append(block.text)
    return [(location, "\n".join(lines)) for location, lines in sections]


def _read_markdown(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"#{1,6}\s+(.+)", line)
        if heading:
            sections.append((f"section {heading[1].strip('# ')[:80]}", []))
        sections[-1][1].append(line)
    return [(location, "\n".join(lines)) for location, lines in sections]


def _chunk_csv(text: str) -> list[Chunk]:
    """Repeat the column names on every row, so a chunk makes sense by itself."""
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise IngestError("This CSV needs a header row and at least one row of data.")
    header, chunks, lines, size, first = rows[0], [], [], 0, 1

    def flush(last: int) -> None:
        chunks.append(Chunk("\n".join(lines), f"rows {first}-{last}"))

    for number, row in enumerate(rows[1:], start=1):
        line = "; ".join(f"{column}: {value}" for column, value in zip(header, row))
        if lines and size + len(line) > config.CHUNK_SIZE:
            flush(number - 1)
            lines, size, first = [], 0, number
        lines.append(line)
        size += len(line)
    flush(len(rows) - 1)
    return chunks
