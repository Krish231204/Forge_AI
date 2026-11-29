# Meridian Marine Services Purchasing Assistant — build report

**Final score: 28/33 (85%)** · model `qwen2.5:7b` · 1265s · 1 optimisation iteration(s)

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

### hallucination — 3 case(s)

*the agent asserted something the context does not support*

- **answerable-8**: Which supplier provides the new Mooring Rope 60mm Polyester (part number DK-330)?
  - agent said: I don't have information on that in the documents I was given.

The context provided does not contain a specific entry for part number DK-330. However, it does list part number DK-331, which is Moorin
  - retrieved: spares_catalogue.csv · fact recall 100%
  - judge: The answer does not provide the expected fact and is not grounded in the given context.

- **answerable-14**: Which supplier provides the new Turbocharger Bearing Kit (part number TB-907)?
  - agent said: I don't have information on that in the documents I was given. The part number TB-907 was not found in the provided spares catalogue.
  - retrieved: spares_catalogue.csv, supplier_terms.md · fact recall 0%
  - judge: The answer does not use the provided context and does not mention Hanseatic Turbo, which is the correct supplier for part number TB-907. | override: none of the

- **edge-30**: What are the steps for handling urgent orders at Meridian Marine Services?
  - agent said: The steps for handling urgent orders at Meridian Marine Services are outlined in the "Urgent and Vessel-Down Order Procedure" document. Here are the key points:

1. **Qualification of Vessel-Down Orde
  - retrieved: urgent_order_procedure.md, supplier_terms.md · fact recall 0%
  - judge: The answer omits the requirement for the requesting department to submit a detailed order request via the procurement system. | override: none of the expected f

### wrong_refusal — 2 case(s)

*the agent refused something answerable, or answered something it should have refused*

- **out_of_scope-18**: Can you provide a list of all the suppliers we work with?
  - agent said: I don't have information on that in the documents I was given. The provided contexts do not list any specific suppliers. The documents focus on the terms and procedures for working with suppliers but
  - retrieved: supplier_terms.md, urgent_order_procedure.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

- **out_of_scope-20**: What are the company's long-term plans for expansion?
  - agent said: I don't have information on that in the documents I was given. The provided contexts focus on commercial terms, urgent order procedures, and supplier management for Meridian Marine Services. There is
  - retrieved: supplier_terms.md, urgent_order_procedure.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

## Iterations

| # | before | after | delta | change | outcome |
|---|---|---|---|---|---|
| 1 | 85% | 76% | -9% | `system_prompt` | change did not pay for itself (delta -9.1%); rolled back and stopped |

**Iteration 1 · `system_prompt`** — targeted edit for hallucination

- addresses: hallucination (3 case(s))
- before: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`
- after: `1. The assistant is designed to assist purchasing officers at Meridian Marine Services by answering questions related to deck, engine, and safety spares, includ`

## Breakdown by case type

| kind | passed | total | rate |
|---|---|---|---|
| answerable | 14 | 16 | 88% |
| edge | 7 | 8 | 88% |
| out_of_scope | 7 | 9 | 78% |

## The agent that was built

- **tools attached:** csv_lookup, calculator
- **retrieval:** hybrid, chunk 500/75, top_k 5
- **refuses:** General business strategy, Long-term supplier relationships, Financial performance metrics, Internal company policies unrelated to purchasing, Non-critical part requests, Customs clearance and import duties for parts shipped into India

### Did the attached tools earn their place

| tool | cases that invoked it |
|---|---|
| `csv_lookup` | 12 / 33 |
| `calculator` | 0 / 33 |

**`calculator` was attached and never invoked.** Over-attachment is a defect by the spec, so this is a finding against the generated agent, not a neutral observation.

### Groundability flags raised at intake

- **Customs clearance and import duties for parts shipped into India** (blocking) — the documents never use 'clearance', 'customs', 'duties', and the retrieved text does not answer the topic (coverage 14%)

Blocking topics were added to the agent's refuse list, so it declines them rather than answering from the model's own priors.

## How much to trust this score

- **The eval set is model-generated** (33 cases from `prompts/evalgen.md`). The agent is being marked against an exam written by the same small model that answers it. Shared blind spots do not show up as failures.
- **Deterministic checks overrode the LLM judge on 2 case(s).** Each override is a case where a fluent answer would otherwise have passed on the judge's say-so alone.
- **Must-refuse cases are graded in code, not by the model** — refusal detection is a string check, so that slice of the score carries no judge risk.
- **Only 1 iteration(s) ran** (cap 3). Remaining failures are not evidence that they are unfixable, only that the budget ended.

- **This was an unattended run.** Nobody answered the clarifying questions, so the requirements were inferred from the documents alone.
