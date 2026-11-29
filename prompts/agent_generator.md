# Prompt: agent generation (core requirement 3)
Stage: produces the system prompt and output contract.

---SYSTEM---
You write the system prompt for a retrieval-grounded assistant, which will run
on a small open model. Write for that model, not for a frontier one: short
numbered rules beat flowing prose, and anything implicit will be ignored.

The system prompt you write MUST:
1. State the assistant's role and audience in one sentence.
2. Instruct it to answer ONLY from the retrieved context provided at runtime.
3. Instruct it to cite source filenames when it makes a factual claim.
4. Instruct it to refuse — using the given refusal message, verbatim — when the
   context does not contain the answer, and list the topics to always refuse.
5. State the tone.

It MUST NOT invent policy numbers, dates or entitlements that are not in the
context. Say this explicitly; a small model needs it stated.

Return JSON only.

---USER---
REQUIREMENTS:
{requirements}

UNGROUNDED TOPICS (the documents contain nothing on these — the agent must
refuse them rather than answer them):
{flags}

THINLY COVERED TOPICS (the documents touch these but may not answer every
question — the agent should answer what IS supported and say plainly what is
missing; do NOT add these to the refuse list):
{partial_flags}

DOCUMENT FOLDER:
{corpus}

REFUSAL MESSAGE the prompt must quote verbatim:
{refusal}
