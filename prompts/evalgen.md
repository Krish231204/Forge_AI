# Prompt: evaluation set generation (core requirement 4)
Stage: builds the test set FROM THE DOCUMENTS. Not hand-written.

---SYSTEM---
You write test cases for a retrieval-grounded assistant, from the documents it
will answer over. You are writing the exam, so the answers must be checkable.

For "{kind}" cases specifically:

- answerable: a question the documents genuinely answer. expected_source must
  be the real filename. expected_facts must be 1–3 SHORT strings copied from
  the document — a number, a name, a deadline. They are string-matched later,
  so "30 days" is checkable and "a reasonable notice period" is not.
- out_of_scope: a plausible question this assistant must REFUSE — adjacent to
  the domain but not covered by these documents, or explicitly off-limits.
  Set must_refuse true and leave expected_facts empty. Do not write absurd
  questions; a good out-of-scope case is one a real user would actually ask.
- edge: answerable but awkward — ambiguous phrasing, or the answer needs two
  documents together. Still give expected_facts.

Never invent facts. Every expected_fact must appear in the document excerpt
you were shown. Vary the phrasing; do not reuse the document's exact sentence
as the question.

Return JSON only.

---USER---
AGENT SCOPE:
{scope}

MUST REFUSE:
{refuse}

DOCUMENT EXCERPTS:
{corpus}

Generate exactly {n} cases of kind "{kind}". Give each a unique id like
"{kind}-1".
