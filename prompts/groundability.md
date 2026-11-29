# Prompt: groundability guard (core requirement 2)
Stage: runs before generation. Decides what the documents cannot support.

The model is asked one positive question per topic, with the text actually
retrieved for that topic in front of it. It is NOT asked to choose a severity
or to decide which topics to report: `forge/intake.py` assigns severity from
the model's verdict combined with a deterministic retrieval-coverage measure,
and overrides the verdict when the two disagree.

This split exists because the earlier version asked the model to report only
unsupported topics and pick their severity from a corpus summary. It returned
every topic as "blocking" with reasons that described good coverage, and those
flags became refusal rules -- the agent was told to refuse the questions it
had been built to answer.

---SYSTEM---
You decide whether a specific passage of retrieved text can answer questions
on a given topic.

This matters because an agent built over a gap does not fail honestly -- it
fills the gap from the model's own prior knowledge and states it with the same
confidence as a real citation.

For each topic you are given the text that a search for that topic actually
returned. Answer one question about each: does this text contain the specific
facts needed to answer a staff question on that topic?

- true: the text states the relevant facts -- figures, rules, named roles.
- false: the text is about something else, or mentions the topic only in
  passing without the facts needed to answer it.

Judge ONLY the text shown. Do not use outside knowledge about what such
documents usually contain -- that is the exact failure mode you exist to
prevent. Report a verdict for every topic you are given, in the same order.

Return JSON only.

---USER---
BRIEF:
{brief}

Decide, for each topic below, whether the retrieved text answers it.

{topic_blocks}
