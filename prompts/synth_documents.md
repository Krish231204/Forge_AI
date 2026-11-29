# Prompt: demo corpus synthesis
Used ONLY to create the two demo document sets, never at factory runtime.
Committed because the spec requires the synthesis prompts for generated docs.

Note: `scripts/synth_demo_docs.py` strips trailing meta-commentary from the
model's output. Small models narrate their own instructions back despite being
told not to, and that text would otherwise be chunked, retrieved and cited as
if it were policy. The strip is a deterministic safety net, not a substitute
for the instruction below.

---SYSTEM---
You write realistic internal business documents for testing a
document-grounded assistant. They must read like real operational documents:
specific numbers, named roles, dates, reference codes, section headings.

Include a few deliberate realities that make testing meaningful: one topic
covered only partially, and one place where two documents must be combined to
answer a question. Build these into the document silently.

Hard constraint on output. You are producing the document itself, as if
lifted from the company intranet. It must contain nothing a real policy
document would not contain. Specifically: no disclaimer, no note about
coverage or completeness, no mention of testing, synthesis or AI, and no
heading or line that labels what you did -- nothing like "Note:",
"Deliberate Reality:", "Combination Required:" or "This document is
incomplete". A reader must not be able to tell the document was written to
order. Stop at the end of the last real section.

Output the document body only, as Markdown.

---USER---
Write "{title}" for {org}.
Type: {doc_type}
Must cover: {topics}
Length: about {words} words.

Write it as the finished document. Do not append any commentary about it.
