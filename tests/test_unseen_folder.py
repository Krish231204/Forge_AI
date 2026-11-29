"""Robustness on a document folder nobody has seen.

The spec says the factory is graded on an unseen brief and document folder,
run unattended. So the failure that matters most is not a low score — it is
the build dying on a corpus shape the two demos do not contain. These tests
cover the deterministic half of that: loading, chunking and deriving a
retrieval config from awkward folders, with no model calls.
"""
from pathlib import Path

import pytest

from forge.docs import chunk_documents, corpus_summary, load_folder
from forge.generator import derive_retrieval_config
from forge.retrieval import Retriever


def _write(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


# -- folders that must work ------------------------------------------------

def test_single_short_document(tmp_path):
    """The smallest plausible real corpus."""
    _write(tmp_path, "note.md", "# Policy\n\nAnnual leave is 20 days per year.\n")
    docs = load_folder(tmp_path)
    assert len(docs) == 1
    chunks = chunk_documents(docs, chunk_size=500, overlap=75)
    assert chunks and Retriever(chunks, strategy="bm25")


def test_csv_only_corpus(tmp_path):
    """No prose at all. The retrieval config should notice it is tabular."""
    _write(tmp_path, "parts.csv", "sku,price\nA-1,10.50\nB-2,22.00\n")
    docs = load_folder(tmp_path)
    cfg = derive_retrieval_config(docs)
    assert cfg.chunk_overlap < cfg.chunk_size
    assert cfg.top_k >= 8, "a row-per-answer corpus needs a wider window"


def test_mixed_extensions_and_subdirectories(tmp_path):
    _write(tmp_path, "a.md", "Policy A. " * 50)
    _write(tmp_path, "b.txt", "Policy B. " * 50)
    _write(tmp_path / "nested", "c.md", "Policy C. " * 50)
    names = {d.name for d in load_folder(tmp_path)}
    assert len(names) >= 2


def test_unicode_and_long_lines_survive(tmp_path):
    _write(tmp_path, "u.md", "Allowance is €75 per diem — Mumbai/Singapore. " * 40)
    docs = load_folder(tmp_path)
    assert "€75" in docs[0].text
    assert chunk_documents(docs, chunk_size=300, overlap=50)


def test_unreadable_file_degrades_rather_than_failing(tmp_path):
    """One bad file in an unseen folder must not take the build with it."""
    _write(tmp_path, "good.md", "Annual leave is 20 days. " * 30)
    (tmp_path / "broken.pdf").write_bytes(b"not a real pdf at all")
    docs = load_folder(tmp_path)
    assert any(d.name == "good.md" for d in docs), "the readable file was lost"


# -- folders that must fail loudly ----------------------------------------

def test_empty_folder_raises(tmp_path):
    """Returning zero documents silently would produce an agent with nothing
    to ground on, and a score computed over nothing."""
    (tmp_path / "empty").mkdir()
    with pytest.raises(Exception):
        load_folder(tmp_path / "empty")


def test_missing_folder_raises(tmp_path):
    with pytest.raises(Exception):
        load_folder(tmp_path / "does_not_exist")


def test_folder_of_only_unusable_files_raises(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "y.zip").write_bytes(b"PK\x03\x04nonsense")
    with pytest.raises(Exception):
        load_folder(tmp_path)


def test_retriever_refuses_zero_chunks():
    with pytest.raises(ValueError):
        Retriever([], strategy="bm25")


# -- derived config stays within its own bounds ---------------------------

@pytest.mark.parametrize("paragraph_len", [20, 200, 2000, 20000])
def test_retrieval_config_is_bounded_for_any_prose_shape(tmp_path, paragraph_len):
    """A corpus of one enormous paragraph must not produce a chunk_size the
    schema rejects, or an overlap that is not smaller than the chunk."""
    body = "\n\n".join("word " * (paragraph_len // 5) for _ in range(4))
    _write(tmp_path, "d.md", body)
    cfg = derive_retrieval_config(load_folder(tmp_path))
    assert cfg.chunk_overlap < cfg.chunk_size
    assert cfg.chunk_size >= 1 and cfg.top_k >= 1


def test_corpus_summary_is_capped(tmp_path):
    """It goes into prompts, so an unseen 500-page corpus must not blow the
    context window."""
    _write(tmp_path, "big.md", "Clause text here. " * 20000)
    summary = corpus_summary(load_folder(tmp_path), max_chars=4000)
    assert len(summary) <= 6000, f"summary was {len(summary)} chars"
