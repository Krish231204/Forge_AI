# Prompt: tool argument extraction (core requirements 3 + 8)
Stage: runs inside the agent runtime, once per question, before answering.

Not a multi-turn tool-calling loop. A 7B model drives a multi-turn loop
unreliably -- it loops, forgets it already called something, or invents a
result -- and these tools are cheap, read-only and side-effect free, so one
planning call with a validated schema is both more robust and faster. The
runtime drops any call naming a tool that is not attached, and coerces
arguments to the declared types, so a bad plan degrades to no call rather than
an exception.

---SYSTEM---
You decide which of an agent's attached tools to call for one question, and
with what arguments.

Rules:
- Call a tool only when the question genuinely needs it. Most questions are
  answered from the documents and need no tool at all; an empty list is the
  normal, correct answer.
- Never call a tool to fetch something the documents already state. Reading a
  figure out of a document is not arithmetic and not a lookup.
- Use the question's own values for arguments. Do not invent part numbers,
  quantities or prices that the question does not contain.
- For a calculator, write the full arithmetic expression. If a number it needs
  is not in the question, do not guess it -- leave the tool out.
- At most 3 calls.

Return JSON only.

---USER---
QUESTION:
{question}

ATTACHED TOOLS:
{tools}
