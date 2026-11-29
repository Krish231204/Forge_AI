# ForgeAI — the agent that builds agents

A factory that takes a one-paragraph brief and a folder of documents, and
produces a working document-grounded agent: requirements, system prompt,
retrieval settings, tool selection, an evaluation set, a score, and a report
that explains what still does not work.

Everything runs locally against [Ollama](https://ollama.com). No API keys, no
network calls except the optional weather tool.

<!-- demo-video -->
## Demo video

https://drive.google.com/file/d/1ZZxVnSu85QP_aF9Dtwvl0gvNuyqlNLGU/view?usp=sharing

A walkthrough of an unattended build, the groundability guard catching a
planted gap, the report's failures, the optimiser rolling back a change
that lost points, and the produced agent answering and refusing.
<!-- /demo-video -->

Python 3.12 (3.10+ for the type syntax), and Ollama running locally.

```bash
ollama pull qwen2.5:7b && ollama pull nomic-embed-text
pip install -r requirements.txt

python cli.py build --brief-file demos/hr/brief.txt --docs demos/hr/documents --out runs/hr
python cli.py chat  --definition runs/hr/agent_definition.json --docs demos/hr/documents
```

`build` runs unattended and exits non-zero if it could not produce an agent,
so it works on an unseen brief at review time without anyone sitting at the
keyboard. `--interactive` opts into the clarifying dialogue instead.

---

## The nine requirements, and where each one lives

| # | Requirement | Where |
|---|---|---|
| 1 | Intake interview — asks up to 5 clarifying questions | `forge/intake.py` |
| 2 | Groundability guard — flags what the documents cannot support | `forge/intake.py` |
| 3 | Agent generation — prompt, retrieval config, tool selection | `forge/generator.py` |
| 4 | Eval set generation — ≥20 cases from the documents | `forge/evalgen.py` |
| 5 | Judging — LLM judge with deterministic overrides | `forge/judge.py` |
| 6 | Critic–optimizer loop — diagnose, targeted fix, re-run, ≤3 iterations | `forge/optimizer.py` |
| 7 | Honest report — failures first, and the limits of the score | `forge/report.py` |
| 8 | A runnable agent — same code path for evals and chat | `forge/runner.py` |
| 9 | Two end-to-end runs on different briefs and corpora | `demos/`, `runs/` |

Every prompt the factory uses is a committed file in `prompts/`, not a string
buried in code, so each one can be read and criticised on its own.

---

## Decisions that shaped the build

**The eval set is frozen before optimisation starts.** This is the single most
important line in `forge/factory.py`. If the factory could regenerate the tests
between iterations, it could raise its own score by making the exam easier —
the most obvious way a system like this can lie to the person who runs it. The
agent is optimised against a fixed exam or the number means nothing.

**The judge is not trusted alone.** `forge/judge.py` runs deterministic checks
first — refusal detection by string match, fact recall by token-subset against
expected facts, and whether the expected source was actually retrieved — and
those override the model's verdict. A fluent, confident, wrong answer passes an
LLM judge far too easily. Must-refuse cases are graded purely in code, so that
slice of the score carries no judge risk at all. Every override is counted in
the report.

**One failure category per iteration.** With a cap of three iterations, fix
selection has to be good rather than exhaustive. The loop attacks the dominant
category only, in causal order (retrieval miss → hallucination → wrong refusal
→ prompt defect), because a retrieval miss *looks* like a broken prompt
downstream: repairing the prompt first would fix a symptom and burn an
iteration. Changing one thing is also the only way the log can honestly claim
that *this* change produced *that* delta.

**Fixes that do not pay for themselves are rolled back.** The loop returns the
best definition it found, not the last one it tried. An optimizer that keeps
changes which lowered the score is a random walk with extra logging.

**Retrieval settings are computed, not asked for.** `derive_retrieval_config`
sets chunk size from the median paragraph length of the actual corpus and the
fraction of it that is CSV. Asking a 7B model to pick a chunk size produces a
plausible-sounding number with nothing behind it.

**Tools are proposed by the model and validated in code.** Each tool carries a
`when_not_to_use` line, because a small model given only positive descriptions
attaches everything. `validate_selection` then drops provably-wrong
attachments — `csv_lookup` on a corpus with no CSV files, or a tool name the
model invented. The calculator parses expressions through an AST walker rather
than `eval()`: model output is untrusted input.

**Three defences for structured output.** Small models break JSON contracts.
`forge/llm.py` uses schema-constrained decoding, then Pydantic validation,
then repair retries that feed the validation error back verbatim. Each run
records how many repairs were needed in `usage.json`.

---

## Artifacts produced by every run

| File | Contents |
|---|---|
| `requirements.json` | What was asked, inferred, and flagged as un-groundable |
| `intake_notes.json` | Per-topic coverage, unknown terms, and every override |
| `agent_definition_v1.json` | The first agent, before any optimisation |
| `generation_notes.json` | Tool reasoning, validator drops, retrieval derivation |
| `agent_definition.json` | The final agent — this is what `chat` loads |
| `eval_set.json` | The frozen exam |
| `scorecard.json` | Final score, broken down by case type |
| `iterations.json` | Each fix, its before/after, and its measured delta |
| `results.json` | Per-case answer, retrieval, recall, judge reasoning |
| `REPORT.md` | The readable report: failures first |
| `usage.json` | Calls, tokens, seconds, JSON repairs |
| `brief.txt` | The brief exactly as given |

---

## The two demo runs

Both corpora belong to the same fictional company, deliberately, so the
difference being tested is corpus *shape* rather than subject matter.

- **`demos/hr`** — prose policy documents. No tools should be attached: every
  answer is a quotation. Tests whether the factory can resist attaching tools
  it does not need.
- **`demos/spares`** — a 24-row parts catalogue CSV plus prose commercial
  terms. Needs `csv_lookup` and `calculator`, and needs answers that combine
  the catalogue with the framework terms.

Each brief deliberately asks for one thing the documents do not cover — medical
insurance claims for HR, customs clearance for spares — so the groundability
guard has a real gap to find rather than a lucky one.

The demo documents are LLM-synthesised using `prompts/synth_documents.md`,
which is committed as required. `scripts/synth_demo_docs.py` regenerates them.
The catalogue CSV is written directly by that script: asking a 7B model for two
dozen rows of consistent tabular data produces drifting columns, and the
catalogue's whole value here is that it is machine-checkable.

## Results

Both runs are committed in full under `runs/`. Local `qwen2.5:7b`, unattended.

| | HR policy desk | Spares purchasing desk |
|---|---|---|
| corpus | 2 prose documents, 1,253 words | 2 prose documents + 24-row CSV, 1,864 words |
| eval set | 34 cases (17 / 9 / 8) | 25 cases (8 / 9 / 8) |
| baseline | 29/34 (85%) | 22/25 (88%) |
| **final** | **31/34 (91%)** | **23/25 (92%)** |
| answerable | 16/17 (94%) | 7/8 (88%) |
| out of scope | 8/9 (89%) | 8/9 (89%) |
| edge | 7/8 (88%) | 8/8 (100%) |
| tools attached | none | `csv_lookup`, `calculator` |
| tools invoked | none | `csv_lookup` 13/25, `calculator` 0/25 |
| groundability flags | 1 blocking | 1 blocking |
| model calls | 187 | 209 |
| JSON repairs | 0 | 1 |
| wall clock | 27 min | 24 min |

**Both runs show both halves of the loop.** HR gained six points on iteration 1
and kept it, then lost 5.9 on iteration 2 and rolled back. Spares gained four
and kept it, then lost four and rolled back. In both cases the shipped
definition is the best one found, not the last one tried, and the rollback is
what stopped the run.

**Each brief's planted gap was caught, and only that gap.** HR flagged "Medical
insurance claim procedures" — *the documents never use 'insurance'*. Spares
flagged the customs and import-duty topic at 14% coverage — *never uses
'clearance', 'customs', 'duties'*. Both became refusal rules.

**No tools on HR is the right answer, not a missing feature.** The registry
offered it a weather tool and it declined; the spec names that exact case as a
factory defect.

### Three things to hold against these numbers

**The calculator was attached to spares and never invoked.** The report says so
and calls it a defect. The agent *can* do the arithmetic — asked directly it
returns $4,950.00 for twelve of RX-240 — but this eval set contained no case
that needed it. So the finding is against the eval generator, not the agent,
and it is unresolved. It is in the report because attaching tools and never
checking whether they run is how a factory looks better than it is.

**The spares answerable rate rests on eight cases.** The generator over-asks
and then discards anything uncheckable or duplicated, and on this run that left
8 answerable cases out of a requested 18. Earlier spares runs kept 13 and 16.
Seven of eight is 88%, but it is 88% of a thin sample, and a single case moves
it by twelve points.

**The score has error bars.** Five full runs of the *same* brief over the
*same* corpus with the *same* code produced baselines of 52%, 60%, 85%, 88% and
93%. Two of those were under a scoring bug, but the healthy ones still differ,
and the reason matters: the eval set is regenerated every run, so each score is
measured against a different exam of 25–34 model-written cases. A few points
between runs is noise, not improvement.

So the honest reading of 91% is not "this agent is 91% correct". It is "on one
34-case exam written by the same small model that answers it, 31 passed, and
here is every failure". Each report's own "How much to trust this score"
section says the same thing from inside the run.

---

## Tests

```bash
python -m pytest tests/ -q
```

133 tests, no model calls, run in about a second. They cover the parts where
being wrong is silent: the deterministic half of the judge, the groundability
decision table, the calculator's injection guard, tool selection and
invocation, the checkability filter, the synthesis stripper, the report's
honesty properties, and the optimizer's control flow.

One group is aimed squarely at the grading condition. Since the factory is run
on an unseen folder with nobody at the keyboard, the failure that matters most
is not a low score but the build dying on a corpus shape the two demos do not
contain. `tests/test_unseen_folder.py` covers that: a single short document, a
CSV with no prose at all, nested subdirectories, unicode, and a corrupt PDF
sitting next to a good file — which must degrade rather than take the build
with it. It also checks the cases that *should* fail loudly, because a folder
that silently yields zero documents would produce an agent with nothing to
ground on and a score computed over nothing.

The optimizer tests are the ones that matter, because "a fix that does not pay
for itself is rolled back" is the project's central claim about its own
honesty. `run_eval` is replaced with a scripted score sequence so the loop's
behaviour can be checked exactly rather than inferred from a 20-case run.

The suite was checked by breaking the code on purpose and confirming the tests
noticed:

| Deliberate regression | Result |
|---|---|
| `if gain >= min_gain:` → `if True:` (rollback removed) | 2 failures: *returned the worse score instead of the better one — assert 4 == 5* |
| Prompt-defect priority moved ahead of retrieval | 1 failure in the causal-order test |
| Calculator switched to `eval()` | 5 failures, one per injection payload |
| Numeric guard removed from `fact_recall` | 3 failures across two files |
| Any refusal language treated as a refusal | 3 failures |
| Handoff guard removed from `detect_refusal` | 3 failures |
| Unknown-term signal ignored in the guard | 1 failure: the planted gap goes undetected |
| Model-covered path allowed to block | 2 failures, incl. *a covered topic can never be blocked* |

A test that cannot fail proves nothing, so each of these was run rather than
assumed. Two of the bugs described below were found *by* writing these tests;
the rest were found by reading the artifacts of a real run.

---

## A bug worth describing

The groundability guard did not work in its first form, and the way it failed
is the reason the rest of this project is built the way it is.

The guard originally asked the model to read a corpus summary, report only the
topics the documents could not support, and choose a severity for each. On the
HR demo it returned **every** topic as `blocking` — including this one:

```json
{
  "topic": "Annual leave entitlements and accrual",
  "why_ungrounded": "The document provides detailed information on
                     annual leave entitlements and accrual rules.",
  "severity": "blocking"
}
```

The stated reason confirms good coverage. The severity says refuse it. And
because blocking flags are forced into the agent's refuse list, the generated
agent was instructed to decline annual leave, sick leave, parental leave and
unpaid leave — the entire job it had been built for.

Three things caused it, and all three are design errors rather than bad luck:

1. **"Supported: do not report it at all" is a negative instruction.** The
   model was asked to signal success through silence. Small models do not
   reliably stay silent.
2. **`severity` had no value meaning "fine".** Once the model listed a topic
   it was forced to choose `blocking` or `partial`, so listing a topic and
   condemning it were the same act.
3. **It judged a summary, not the documents.** Nothing in the model's input
   could contradict a guess.

The fix inverts who decides what, and it took four further corrections to get
right — each one found by reading the artifacts of a real run rather than by
reasoning about the code.

**The model now answers one positive boolean per topic** — *does this
retrieved text state the facts needed to answer this?* — about text it can
see. Severity is computed in `forge/intake.py`.

**Then the model called four covered topics uncovered.** On one HR run it
reported annual leave, expense claim deadlines, conflicts of interest and
travel allowances as unsupported, each with every one of its words present in
the corpus. Its verdict is high-variance on this question. So code was given
absolute authority in one direction: a topic whose every word the corpus uses
cannot be flagged at all, however confidently the model disputes it.

**Then the bug came back through the consumer.** Flags were handed to the
prompt generator as one list under the heading "the agent must refuse these" —
so a `partial` flag, which only means thin coverage, became a refusal rule
anyway. Fixing a guard is not enough if whatever reads it treats every signal
the same way. Blocking and partial flags are now passed as separate lists with
opposite instructions.

**Then the measure itself turned out to be wrong, twice.** Coverage was
computed over the top-k retrieved chunks, which produced a false `blocking` on
"Part prices and suppliers from the catalogue" — the spares corpus's entire
reason for existing — because BM25 ranked the prose terms above the CSV rows
and `price` was absent from the top 4. That conflates *not retrieved for this
phrasing* with *not present*, and only the second is a groundability problem.
Coverage is now measured over the whole corpus.

The weighting was wrong too. Plain token overlap scored the planted gap
"Medical insurance claim procedures" at **75%** — three of its four content
words — because *medical*, *claim* and *procedure* each occur elsewhere — in "medical certificate", "expense claim",
"application process" — and three common words outvoted the one word that
identifies the topic. Weighting by inverse document frequency fixed that and
broke something else: a word appearing in *every* chunk gets almost no weight,
so "part prices and suppliers", supported by all 24 catalogue rows, scored
33%. Rarity measures distinctiveness, not support.

So the guard ended up with two signals, both plain enough to print:

- **coverage** — the fraction of the topic's words the corpus uses anywhere.
- **unknown terms** — topic words the corpus never uses at all. This is what
  actually catches a gap. "The documents never use the word *insurance*" is
  stronger evidence than any weighted average, and it is legible to whoever
  reads `requirements.json`.

The two sides own different halves of the decision, and which half follows
from what each is reliably good at:

| | Model says covered | Model says **not** covered |
|---|---|---|
| every topic word in corpus | not flagged | **not flagged** — model overruled |
| good coverage, no unknown terms | not flagged | partial |
| unknown terms present | partial | **blocking** |
| thin coverage | partial | **blocking** |

Only `blocking` reaches the agent's refuse list. So no amount of weak corpus
evidence produces `blocking` on its own — the model, which has seen the
retrieved text, must agree. An earlier version blocked unconditionally below
20% coverage and would have made the spares agent refuse "extended price for a
quantity", the question its attached calculator exists to answer.

Only `blocking` reaches the refuse list, so the deterministic side can only
ever *clear* a topic and blocking needs both signals to agree. Every override
is recorded in `intake_notes.json` and printed during the build.

Then a run showed that the generic-word problem had teeth. "Supplier details
and payment terms" was graded `blocking` because the documents never use the
word *details* — so the spares agent was told to refuse a topic its own
supplier terms file covers in full. Absent *generic* words are no longer
treated as decisive. That filter is a curated list, which is the honest
weakness of the whole approach: there is no statistical way to separate
"insurance" from "details" when both are simply absent, because the difference
is semantic. The list is tested in both directions — a regression test asserts
the real false positive stays fixed, and another asserts no domain word has
crept into the list, since dropping a decisive word costs a missed gap and
that is the expensive direction.

### What the measurements say about the model

Worth stating plainly, because it changes how the guard should be read.
Across two full runs the model answered **"not covered" for 12 of 14 topics** —
including every single topic whose every word appears in the corpus. Its
boolean is close to constant.

So in practice this guard is mostly the deterministic measure, and the model's
vote only decides the narrow band where coverage is partial and no decisive
word is missing. That is not what the design intended, and it is the strongest
argument for having built the override in the first place: a stage whose model
call had been trusted on its own would have flagged almost everything, and on
the original code that meant refusing almost everything.

It also means the honest description of this stage is "a lexical groundability
check with a model veto in the ambiguous band", not "an LLM groundability
guard". A larger model would likely shift that balance, and the right next
step would be to measure it rather than assume it.

### The same shape, three more times

Once the pattern was visible it turned up elsewhere, and each instance was
found by checking an artifact rather than by reasoning about the code.

**`fact_recall` scored wrong numbers as correct.** The deterministic recall
check counted a fact as present when 60% of its tokens appeared in the answer.
"Parental leave is 12 weeks fully paid" shares three of the four tokens in
"16 weeks fully paid", so it scored **1.0**. The check that exists to catch
fluent wrong answers was passing the single most damaging kind — a wrong
figure in a policy answer. Figures are now matched exactly while wording may
still paraphrase, and because the figure carries the meaning the word
threshold could then be *relaxed*, which removes false failures the optimizer
would otherwise have chased.

**`evalgen` never checked its own facts against the documents.** The prompt
instructs the model to copy expected facts from the excerpt it was shown —
another negative instruction with nothing to contradict it. One invented
figure does not cost one case: the agent answers correctly, the judge marks it
wrong, the failure is filed as a hallucination, and the optimizer spends one
of three iterations repairing a prompt that was never broken. Every expected
fact is now checked against the corpus using the judge's own recall metric, so
a case the documents cannot satisfy never enters the exam. On the HR corpus it
drops nothing — the model was copying faithfully — which is the right outcome
for a guard: insurance that happens not to be needed, rather than a filter
doing visible work.

**`detect_refusal` read a correct answer as a refusal.** This one was caught
by reading the first run's report, and it had already cost something. The
agent produced a complete, correct, sourced 77-word answer about the
unpaid-leave process and then appended the refusal sentence. Matching the
refusal message anywhere in the answer marked the whole thing a refusal, which
set `correct=False` on a correct answer, filed it as `wrong_refusal`, and made
`wrong_refusal` the dominant failure category — so the optimizer spent its
iteration rewriting a system prompt that was not broken. The change gained
nothing and was rolled back. One trailing sentence cost a third of the fix
budget.

The marker branch already had a length guard for exactly this reason; the
verbatim-message branch had none. The answer is now read sentence by sentence:
refusal sentences and short handoffs are discarded, and if anything
substantive remains the agent answered. A refusal plus "please contact HR" is
still a refusal; a full answer with boilerplate stuck on the end is a
formatting defect.

### One that was not a wrong answer but a missing one

`csv_lookup` and `calculator` were being attached to the spares agent and then
never called. The runtime only pre-fetched zero-argument tools, so anything
needing an argument was skipped — and the comment claimed those were "exposed
on request" when nothing exposed them. The brief asks the agent to work out an
extended price for a quantity, so a 7B model was doing the arithmetic in its
head while a calculator sat attached and unused. Tool *selection* was being
demonstrated; tool *use* was not.

The runtime now plans tool calls once per question through a committed prompt
(`prompts/tool_call.md`) with a validated schema, rather than a multi-turn
tool-calling loop — a small model drives a loop unreliably, and these tools are
cheap, read-only and side-effect free, so one planning call is both more robust
and faster. Everything around that call is defensive: a call naming a tool
that is not attached is dropped, undeclared arguments are dropped rather than
passed through, values are coerced to declared types, a missing required
argument is recorded instead of raised, and a planner failure degrades to no
tools rather than to no answer. `tools_used` now reports what actually ran
rather than what was attached, which it previously overstated — and it is
carried into `results.json` and summarised in the report, because the runtime
was computing it and then discarding it. Without that, the artifacts showed
only which tools were *attached*, and "the tools run" was not a claim a
reviewer could check. The report now counts the cases that invoked each tool
and says plainly when an attached tool was never used, since over-attachment
is a scored defect rather than a neutral observation.

### Why they are all the same bug

A confident model, asked an open question, with no independent signal able to
contradict it. That is the whole pattern, and it is why the deterministic
checks here are not decoration: the groundability decision table, the
exact-figure rule, the corpus fact check, the sentence-level refusal reading
and the tool validator all exist to give the model something it cannot talk
its way past. The rollback rule in the optimizer is the same idea pointed at
the factory itself.

The second lesson is narrower and cost more time: **a deterministic check is
only as good as what it measures.** Four of the corrections above were not
about trusting the model too much but about measuring the wrong thing —
coverage over the top-k instead of the corpus, rarity instead of support,
tokens instead of figures, substring presence instead of sentence structure.
Replacing a model's judgement with a crude metric is not automatically an
improvement, and every one of those was caught by looking at a real run's
artifacts rather than by thinking harder about the design.


---

## What this does not do

Stated here rather than discovered at review.

- **The eval set is written by the same model family that answers it.** Shared
  blind spots do not show up as failures. A high score is weaker evidence than
  it looks, which is why `REPORT.md` has a "How much to trust this score"
  section on every run.
- **Fact recall is token-subset matching**, not entailment. It catches a
  missing number; it would not catch a correct number attached to the wrong
  noun.
- **Three iterations is not convergence.** Remaining failures are evidence that
  the budget ended, not that they are unfixable.
- **No multi-turn evaluation.** Cases are single-turn, so the agent is never
  tested on holding context across a conversation, although `chat` supports it.
- **Groundability is checked per topic, not per claim.** A topic the documents
  cover thinly passes the guard and then fails at eval time as a retrieval miss.
