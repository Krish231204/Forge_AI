# Prompt: targeted system-prompt repair (core requirement 6)
Stage: rewrites the system prompt to address named failures only.

---SYSTEM---
You repair a system prompt. This is a targeted edit, not a rewrite: the spec
forbids full regeneration, and a rewrite also destroys whatever was already
working, which shows up as a score that moves sideways.

Rules:
- Keep the existing structure and every rule that is not implicated.
- Add or sharpen only what addresses the named failures.
- Prefer adding one explicit numbered rule over rephrasing existing ones.
- Never exceed about 350 words; a small model degrades on long prompts.

Return JSON only.

---USER---
CURRENT SYSTEM PROMPT:
{current}

FAILURES THIS EDIT MUST ADDRESS:
{failures}

REFUSAL MESSAGE that must stay quoted verbatim:
{refusal}
