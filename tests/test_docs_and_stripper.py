import importlib.util
from pathlib import Path

from forge.docs import Document, chunk_documents, load_folder
from forge.generator import derive_retrieval_config

ROOT = Path(__file__).resolve().parent.parent


def _load_stripper():
    spec = importlib.util.spec_from_file_location(
        "synth", ROOT / "scripts/synth_demo_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.strip_meta


def test_chunking_respects_size():
    doc = Document(name="d.md", kind="md", text="\n\n".join(
        f"Paragraph {i} with some words in it." for i in range(40)))
    chunks = chunk_documents([doc], chunk_size=300, overlap=50)
    assert chunks
    assert max(len(c.text) for c in chunks) <= 400


def test_retrieval_config_derived_from_corpus_not_guessed():
    docs = load_folder(ROOT / "demos/spares/documents")
    cfg = derive_retrieval_config(docs)
    assert cfg.chunk_overlap < cfg.chunk_size
    assert cfg.top_k >= 1


def test_load_folder_reads_both_prose_and_csv():
    docs = load_folder(ROOT / "demos/spares/documents")
    names = {d.name for d in docs}
    assert any(n.endswith(".csv") for n in names)
    assert any(n.endswith(".md") for n in names)


class TestStripper:
    """The synthesis stripper. A leak here ends up chunked and cited as policy."""

    def setup_method(self):
        self.strip = _load_stripper()

    def _doc(self, tail: str) -> str:
        body = "# Policy\n\n" + "\n\n".join(
            f"## {i}. Section\nReal clause text here." for i in range(1, 15))
        return body + "\n\n" + tail

    def test_cuts_bold_form(self):
        out, n = self.strip(self._doc("**Note:** this policy is incomplete."))
        assert n > 0 and "incomplete" not in out

    def test_cuts_heading_form(self):
        out, n = self.strip(self._doc("### Note: Deliberate Reality\nSome gap."))
        assert n > 0 and "Deliberate Reality" not in out

    def test_cuts_bare_form(self):
        out, n = self.strip(self._doc("Combination Required: see the other doc."))
        assert n > 0 and "Combination Required" not in out

    def test_removes_orphaned_separator(self):
        out, _ = self.strip(self._doc("---\n\n**Note:** meta."))
        assert not out.rstrip().endswith("---")

    def test_leaves_clean_document_untouched(self):
        clean = self._doc("## 15. Contact\nEmail hr@example.com.")
        out, n = self.strip(clean)
        assert n == 0 and "Contact" in out

    def test_early_note_inside_real_clause_is_kept(self):
        """'Note:' is legitimate policy wording; only a tail-end marker is a leak."""
        doc = "# Policy\n\n**Note:** applies to all staff.\n\n" + "\n\n".join(
            f"## {i}. Section\nText." for i in range(2, 20))
        out, n = self.strip(doc)
        assert n == 0 and "applies to all staff" in out

    def test_real_demo_documents_are_clean(self):
        """Regression guard: the committed corpora must stay leak-free."""
        for md in sorted(ROOT.glob("demos/*/documents/*.md")):
            _, n = self.strip(md.read_text(encoding="utf-8"))
            assert n == 0, f"{md.name} still contains meta-commentary"
