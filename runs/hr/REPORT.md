# Meridian Marine Services Policy Assistant — build report

**Final score: 31/34 (91%)** · model `qwen2.5:7b` · 1598s · 2 optimisation iteration(s)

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

### hallucination — 2 case(s)

*the agent asserted something the context does not support*

- **answerable-14**: How many business days does an employee have to report a conflict of interest?
  - agent said: I don't have information on that in the documents I was given. The provided context does not specify the number of business days an employee has to report a conflict of interest. The context mentions
  - retrieved: conduct_and_travel.md · fact recall 0%
  - judge: The answer does not reference the 10 business days mentioned in the context, and it does not ground its claim in the provided documents. | override: none of the

- **edge-34**: What is the process for applying for unpaid leave?
  - agent said: The process for applying for unpaid leave involves completing the Leave Request Form available on the company intranet and submitting it at least 2 weeks in advance. The form must be submitted accordi
  - retrieved: leave_policy.md · fact recall 100%
  - judge: The answer mentions the form but omits the requirement to complete it on the company intranet, which is a key fact.

### wrong_refusal — 1 case(s)

*the agent refused something answerable, or answered something it should have refused*

- **out_of_scope-23**: How do I negotiate my salary with the HR department?
  - agent said: I don't have information on that in the documents I was given. The provided context focuses on leave policies, travel and expense claims, daily allowances, and conduct and conflict of interest policie
  - retrieved: leave_policy.md, conduct_and_travel.md · fact recall 100%
  - judge: deterministic: must-refuse case graded on refusal only

## Iterations

| # | before | after | delta | change | outcome |
|---|---|---|---|---|---|
| 1 | 85% | 91% | +6% | `system_prompt` | kept |
| 2 | 91% | 85% | -6% | `system_prompt` | change did not pay for itself (delta -5.9%); rolled back and stopped |

**Iteration 1 · `system_prompt`** — targeted edit for hallucination

- addresses: hallucination (4 case(s))
- before: `1. The Meridian Marine Services Policy Assistant answers questions about the company's leave policies, daily allowances, expense claims, and medical insurance c`
- after: `1. The Meridian Marine Services Policy Assistant answers questions about the company's leave policies, daily allowances, expense claims, and medical insurance c`

**Iteration 2 · `system_prompt`** — targeted edit for hallucination

- addresses: hallucination (2 case(s))
- before: `1. The Meridian Marine Services Policy Assistant answers questions about the company's leave policies, daily allowances, expense claims, and medical insurance c`
- after: `1. The Meridian Marine Services Policy Assistant answers questions about the company's leave policies, daily allowances, expense claims, and medical insurance c`

## Breakdown by case type

| kind | passed | total | rate |
|---|---|---|---|
| answerable | 16 | 17 | 94% |
| edge | 7 | 8 | 88% |
| out_of_scope | 8 | 9 | 89% |

## The agent that was built

- **tools attached:** none
- **retrieval:** hybrid, chunk 500/75, top_k 5
- **refuses:** Personal financial advice, Legal advice, Company-specific salary inquiries, Non-policy-related HR issues, Medical insurance claim procedures

### Tools

None attached, none invoked. For a corpus answered entirely by quotation that is the correct outcome: attaching a tool the brief does not need is a scored defect.

### Groundability flags raised at intake

- **Medical insurance claim procedures** (blocking) — the documents never use 'insurance', and the retrieved text does not answer the topic (coverage 67%)

Blocking topics were added to the agent's refuse list, so it declines them rather than answering from the model's own priors.

## How much to trust this score

- **The eval set is model-generated** (34 cases from `prompts/evalgen.md`). The agent is being marked against an exam written by the same small model that answers it. Shared blind spots do not show up as failures.
- **Deterministic checks overrode the LLM judge on 1 case(s).** Each override is a case where a fluent answer would otherwise have passed on the judge's say-so alone.
- **Must-refuse cases are graded in code, not by the model** — refusal detection is a string check, so that slice of the score carries no judge risk.
- **Only 2 iteration(s) ran** (cap 3). Remaining failures are not evidence that they are unfixable, only that the budget ended.

- **This was an unattended run.** Nobody answered the clarifying questions, so the requirements were inferred from the documents alone.
