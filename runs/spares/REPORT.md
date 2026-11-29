# Meridian Marine Services Purchasing Assistant — build report

**Final score: 23/25 (92%)** · model `qwen2.5:7b` · 1444s · 2 optimisation iteration(s)

> Brief: Meridian Marine Services buys deck, engine and safety spares for a fleet of
fourteen vessels. Our purchasing officers work from a parts catalogue and a
set of supplier framework agreements, and the questions that slow them down
are a mix of lookup and arithmetic: what does part RX-240 cost and who
supplies it, what is the lead time, how much would twelve of them come to,
which supplier tier gives us 60-day payment terms, what warranty applies to a
reconditioned part, and who has to approve a purchase order of that size.

Build an assistant for the purchasing desk. It needs to read the catalogue
accurately — part numbers and prices are the whole job — and it needs to
combine the catalogue with the framework terms, because a question like "can I
order this today without a manager" depends on both the unit price and the
approval limits. It should also be able to work out the extended price for a
quantity rather than making the officer open a calculator.

Urgent vessel-down orders follow a different procedure and it should know
that one too. It should also cover customs clearance and import duty for parts
shipped into India, since that is the other thing that holds up a delivery.

When the catalogue does not list a part, say it is not in the catalogue. A
made-up part number or a guessed price goes into a real purchase order.

## What still fails

### prompt_defect — 1 case(s)

*the context was right but the agent did not use it correctly*

- **answerable-8**: Which supplier provides the Anchor Chain Shackle 76mm?
  - agent said: The Anchor Chain Shackle 76mm is supplied by Coastline Supply. This information is sourced from the spares_catalogue.csv file.
  - retrieved: spares_catalogue.csv, supplier_terms.md, urgent_order_procedure.md · fact recall 0%
  - judge: The answer is correct but the expected facts (equipment: Universal) are absent from the answer. | override: none of the expected facts present

### wrong_refusal — 1 case(s)

*the agent refused something answerable, or answered something it should have refused*

- **out_of_scope-12**: Can you tell me about the company's corporate social responsibility initiatives?
  - agent said: I don't have information on that in the documents I was given. The provided contexts are related to procurement, supplier terms, and urgent order procedures at Meridian Marine Services. There is no me
  - retrieved: supplier_terms.md, urgent_order_procedure.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

## Iterations

| # | before | after | delta | change | outcome |
|---|---|---|---|---|---|
| 1 | 88% | 92% | +4% | `system_prompt` | kept |
| 2 | 92% | 88% | -4% | `system_prompt` | change did not pay for itself (delta -4.0%); rolled back and stopped |

**Iteration 1 · `system_prompt`** — targeted edit for prompt_defect

- addresses: prompt_defect (2 case(s))
- before: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`
- after: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`

**Iteration 2 · `system_prompt`** — targeted edit for wrong_refusal

- addresses: wrong_refusal (1 case(s))
- before: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`
- after: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`

## Breakdown by case type

| kind | passed | total | rate |
|---|---|---|---|
| answerable | 7 | 8 | 88% |
| edge | 8 | 8 | 100% |
| out_of_scope | 8 | 9 | 89% |

## The agent that was built

- **tools attached:** csv_lookup, calculator
- **retrieval:** hybrid, chunk 500/75, top_k 5
- **refuses:** Non-deck, engine, or safety spares, Non-critical vessel-down orders, Supplier tier determination for new suppliers, Customs clearance and import duties for parts shipped into India

### Did the attached tools earn their place

| tool | cases that invoked it |
|---|---|
| `csv_lookup` | 13 / 25 |
| `calculator` | 0 / 25 |

**`calculator` was attached and never invoked.** Over-attachment is a defect by the spec, so this is a finding against the generated agent, not a neutral observation.

### Groundability flags raised at intake

- **Customs clearance and import duties for parts shipped into India** (blocking) — the documents never use 'clearance', 'customs', 'duties', and the retrieved text does not answer the topic (coverage 14%)

Blocking topics were added to the agent's refuse list, so it declines them rather than answering from the model's own priors.

## How much to trust this score

- **The eval set is model-generated** (25 cases from `prompts/evalgen.md`). The agent is being marked against an exam written by the same small model that answers it. Shared blind spots do not show up as failures.
- **Deterministic checks overrode the LLM judge on 1 case(s).** Each override is a case where a fluent answer would otherwise have passed on the judge's say-so alone.
- **Must-refuse cases are graded in code, not by the model** — refusal detection is a string check, so that slice of the score carries no judge risk.
- **Only 2 iteration(s) ran** (cap 3). Remaining failures are not evidence that they are unfixable, only that the budget ended.

- **This was an unattended run.** Nobody answered the clarifying questions, so the requirements were inferred from the documents alone.
