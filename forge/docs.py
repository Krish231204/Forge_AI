"""Loading and chunking an arbitrary document folder.

The review condition is a folder nobody on this side has seen, so this layer
is written to degrade rather than crash: an unreadable PDF page, a CSV with a
stray encoding, a stray `.DS_Store` -- none of those should end a run. What it
must never do is silently load *nothing* and let the factory build an agent
over an empty corpus, so `load_folder` raises when it finds no usable text.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
SUPPORTED = TEXT_SUFFIXES | {".pdf", ".csv"}


@dataclass
class Document:
    name: str
    text: str
    kind: str

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    doc_name: str
    index: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_name}#{self.index}"


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pypdf is required to read PDF documents") from exc

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            # One bad page should not lose the other forty.
            parts.append("")
    return "\n\n".join(p for p in parts if p.strip())


def _read_csv(path: Path) -> str:
    """Flatten a CSV to text so it is retrievable alongside prose.

    Each row becomes `col: value; col: value`, which keeps the column name
    attached to the value -- a bare row of numbers retrieves badly against a
    natural-language question, and the column names are usually the words the
    question actually uses.
    """
    rows: list[str] = []
    raw = path.read_bytes().decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    for i, row in enumerate(reader):
        pairs = [f"{k.strip()}: {str(v).strip()}" for k, v in row.items() if k and v]
        if pairs:
            rows.append(f"Row {i + 1} — " + "; ".join(pairs))
    header = ", ".join(reader.fieldnames or [])
    return f"CSV columns: {header}\n\n" + "\n".join(rows)


def load_folder(folder: str | Path) -> list[Document]:
    """Load every supported file in a folder. Raises if nothing usable."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"document folder not found: {root}")

    docs: list[Document] = []
    skipped: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED:
            skipped.append(path.name)
            continue
        try:
            if suffix == ".pdf":
                text, kind = _read_pdf(path), "pdf"
            elif suffix == ".csv":
                text, kind = _read_csv(path), "csv"
            else:
                text, kind = path.read_text(encoding="utf-8", errors="replace"), "text"
        except Exception as exc:
            skipped.append(f"{path.name} ({exc.__class__.__name__})")
            continue

        if text and text.strip():
            docs.append(Document(name=path.name, text=text.strip(), kind=kind))
        else:
            skipped.append(f"{path.name} (no extractable text)")

    if not docs:
        raise ValueError(
            f"no readable documents in {root}. "
            f"Supported: {sorted(SUPPORTED)}. Skipped: {skipped or 'nothing'}"
        )
    return docs


def chunk_documents(
    docs: list[Document], chunk_size: int = 900, overlap: int = 150
) -> list[Chunk]:
    """Split on paragraph boundaries where possible, hard-split where not.

    Character-count chunking that ignores structure cuts sentences in half and
    measurably hurts retrieval on policy prose, which is most of what this
    sees. Paragraphs are packed up to `chunk_size` and only split mid-block
    when a single paragraph is itself oversized.
    """
    if overlap >= chunk_size:
        raise ValueError(f"overlap {overlap} must be smaller than chunk_size {chunk_size}")

    chunks: list[Chunk] = []
    for doc in docs:
        blocks = [b.strip() for b in doc.text.split("\n\n") if b.strip()]
        buf = ""
        idx = 0

        def flush(buffer: str, i: int) -> int:
            if buffer.strip():
                chunks.append(Chunk(doc_name=doc.name, index=i, text=buffer.strip()))
                return i + 1
            return i

        for block in blocks:
            while len(block) > chunk_size:
                idx = flush(buf, idx)
                buf = ""
                chunks.append(Chunk(doc_name=doc.name, index=idx, text=block[:chunk_size]))
                idx += 1
                block = block[chunk_size - overlap :]
            if len(buf) + len(block) + 2 <= chunk_size:
                buf = f"{buf}\n\n{block}" if buf else block
            else:
                idx = flush(buf, idx)
                tail = buf[-overlap:] if overlap and buf else ""
                buf = f"{tail}\n\n{block}".strip() if tail else block
        flush(buf, idx)

    return chunks


def corpus_summary(docs: list[Document], max_chars: int = 4000) -> str:
    """A compact description of the corpus for prompts that must reason about
    coverage (intake, groundability, eval generation) without being handed the
    entire corpus -- which would not fit in a small model's context."""
    lines = [f"{len(docs)} document(s):"]
    budget = max_chars // max(len(docs), 1)
    for d in docs:
        head = " ".join(d.text[: budget].split())
        lines.append(f"\n--- {d.name} ({d.kind}, {d.words} words) ---\n{head}")
    return "\n".join(lines)[:max_chars]
