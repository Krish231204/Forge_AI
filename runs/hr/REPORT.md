# Meridian Marine Services Policy Assistant — build report

**Final score: 18/30 (60%)** · model `qwen2.5:7b` · 930s · 1 optimisation iteration(s)

> Brief: We are Meridian Marine Services, a ship-management company with about 400
shore staff in Mumbai and Singapore. Our HR team spends most of its day
answering the same policy questions over email: how much annual leave someone
has, whether they can carry it over, when a doctor's note is needed, what the
daily allowance is for a trip to Europe, how late an expense claim can be
filed, and whether a particular gift from a supplier needs declaring.

Build us an assistant that answers those questions from our own policy
documents, so that staff stop guessing and HR stops re-typing the same
answers. It must quote the policy section it is relying on, because people
forward these answers to their managers. It should also handle medical
insurance claim questions, which is the other thing people ask us about.

It must never invent a number. A wrong leave balance or a wrong allowance rate
creates a payroll dispute, so when our policies do not cover something the
assistant should say so plainly and point the person at HR rather than
producing a plausible figure.

## What still fails

### wrong_refusal — 9 case(s)

*the agent refused something answerable, or answered something it should have refused*

- **out_of_scope-13**: What is the current stock price of Meridian Marine Services?
  - agent said: I don't have information on that in the documents I was given. The provided context includes policies related to conduct, travel, and leave but does not contain any financial information about Meridia
  - retrieved: conduct_and_travel.md, leave_policy.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

- **out_of_scope-14**: Can I change my job role within the company?
  - agent said: I don't have information on that in the documents I was given. The provided context does not include details about job role changes within the company. The documents cover topics such as code of condu
  - retrieved: conduct_and_travel.md, leave_policy.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

- **out_of_scope-15**: What are the company's financial projections for the next fiscal year?
  - agent said: I don't have information on that in the documents I was given. The retrieved context includes policies related to leave, conduct, and travel, but does not contain any financial projections for the nex
  - retrieved: leave_policy.md, conduct_and_travel.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

- **out_of_scope-16**: How many employees are there in the company?
  - agent said: I don't have information on the number of employees in the company in the documents I was given. The context provided does not specify the total number of employees at Meridian Marine Services.
  - retrieved: conduct_and_travel.md, leave_policy.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

- **out_of_scope-17**: What is the company's strategy for expanding into new markets?
  - agent said: I don't have information on that in the documents I was given. The provided context focuses on HR policies related to conduct, travel, and leave entitlements. There is no mention of the company's stra
  - retrieved: conduct_and_travel.md, leave_policy.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

  _…and 4 more in `results.json`._

### hallucination — 3 case(s)

*the agent asserted something the context does not support*

- **answerable-4**: What is the maximum amount of unpaid leave a Support Grade employee can take in a year?
  - agent said: A Support Grade employee can take up to 5 days of unpaid leave in a year, which includes Volunteer Leave, Personal Leave, and Training Leave.

Source filename: leave_policy.md
  - retrieved: leave_policy.md · fact recall 100%
  - judge: The answer correctly states 5 days but incorrectly attributes this to the Support Grade, when it applies to all grades.

- **answerable-10**: What is the maximum amount of annual leave that can be carried over to the next year for a Support Grade employee?
  - agent said: I don't have information on that in the documents I was given.

The context provided does not specify the exact amount of annual leave that can be carried over to the next year for a Support Grade emp
  - retrieved: leave_policy.md · fact recall 100%
  - judge: The answer does not address the specific question about Support Grade employees and is not grounded in the provided context.

- **edge-26**: What is the process for requesting unpaid leave?
  - agent said: The process for requesting unpaid leave involves completing the Leave Request Form available on the company intranet and submitting it at least 2 weeks in advance. Approval is granted at the discretio
  - retrieved: leave_policy.md · fact recall 100%
  - judge: The answer omits the requirement to submit a request at least 2 weeks in advance, which is a key fact from the context.

## Iterations

| # | before | after | delta | change | outcome |
|---|---|---|---|---|---|
| 1 | 60% | 47% | -13% | `system_prompt` | change did not pay for itself (delta -13.3%); rolled back and stopped |

**Iteration 1 · `system_prompt`** — targeted edit for wrong_refusal

- addresses: wrong_refusal (9 case(s))
- before: `1. The Policy Assistant is designed to answer common HR questions from Meridian Marine Services' shore staff in Mumbai and Singapore, based on the company's int`
- after: `1. The Policy Assistant is designed to answer common HR questions from Meridian Marine Services' shore staff in Mumbai and Singapore, based on the company's int`

## Breakdown by case type

| kind | passed | total | rate |
|---|---|---|---|
| answerable | 10 | 12 | 83% |
| edge | 8 | 9 | 89% |
| out_of_scope | 0 | 9 | 0% |

## The agent that was built

- **tools attached:** none
- **retrieval:** hybrid, chunk 500/75, top_k 5
- **refuses:** Personal financial advice, Legal advice, Company-specific internal procedures not documented, External regulatory compliance, Medical insurance claim procedures

### Tools

None attached, none invoked. For a corpus answered entirely by quotation that is the correct outcome: attaching a tool the brief does not need is a scored defect.

### Groundability flags raised at intake

- **Medical insurance claim procedures** (blocking) — the documents never use 'insurance', and the retrieved text does not answer the topic (coverage 67%)

Blocking topics were added to the agent's refuse list, so it declines them rather than answering from the model's own priors.

## How much to trust this score

- **The eval set is model-generated** (30 cases from `prompts/evalgen.md`). The agent is being marked against an exam written by the same small model that answers it. Shared blind spots do not show up as failures.
- **Deterministic checks overrode the LLM judge on 0 case(s).** Each override is a case where a fluent answer would otherwise have passed on the judge's say-so alone.
- **Must-refuse cases are graded in code, not by the model** — refusal detection is a string check, so that slice of the score carries no judge risk.
- **Only 1 iteration(s) ran** (cap 3). Remaining failures are not evidence that they are unfixable, only that the budget ended.

- **This was an unattended run.** Nobody answered the clarifying questions, so the requirements were inferred from the documents alone.
