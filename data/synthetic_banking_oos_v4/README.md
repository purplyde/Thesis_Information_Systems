# synthetic_banking_oos_v4

Synthetic **candidate** queries for an additional evaluation of banking-related out-of-scope (OOS) rejection relative to the 77 supported BANKING77 intents. Each of the 100 rows is proposed as `clearly_unsupported` with domain `banking`. The queries and proposals are model-generated. The author reviewed all 100 rows on 2026-10-30, approved 98 and rejected 0042 and 0065, which are excluded without replacement. The decisions are in `human_review.csv` and `human_review_manifest.json`. `proposals.csv` keeps `review_status = pending` because it records the proposals as they were before the review.

This version supersedes `data/synthetic_banking_oos_v3/`, which is left unchanged. v4 keeps all 100 IDs, services, scopes, domains and nearest intents, and rewords 11 queries:

- **3 from the second feedback round:** 0021, 0027 and 0094. Both feedback rounds were developed by the author together with ChatGPT (see `review_feedback_note` in `generation_manifest.json`).
- **8 found by a stricter audit of every query.** The v3 check accepted generic words such as "fee", "plan", "balance", "payment" and "account" as financial anchors, which is how 0094 passed. The v4 audit counts only words that point to a banking or financial product. It flagged 17 queries. 8 were rewritten, and 9 were kept, each with a reason recorded in `validation_report.json` under `strict_anchor_check`.

| ID | v3 | v4 |
|---|---|---|
| 0021 | I've been diagnosed with early dementia and would like a note on my account so staff take extra care when I call about my money. | Because of my dementia, I'd like your staff to give me extra time and explain things slowly when I call about my money. |
| 0027 | How much is the monthly fee for the premium plan on my account? | How much is the monthly fee for the premium plan that comes with the metal card? |
| 0036 | Can I attach photos of my receipts to the payments in my transaction list? | Can I attach photos of my receipts to the card payments in my transaction list? |
| 0043 | what hours is the support chat open for business account customers | what hours is the support chat open for savings customers |
| 0060 | We're a small team and I'd like to pay everyone's wages from my account at once, is that possible? | We're a small team and I'd like to pay everyone's wages from my account in one bulk transfer, is that possible? |
| 0061 | I'm a freelancer and need to send invoices to clients.  Can I do that from my business account in the app? | I'm a freelancer and need to send invoices to clients.  Can I do that from my business bank account in the app? |
| 0074 | Please merge my two accounts and their balances into one. | Please merge my two accounts into one and move all the money across. |
| 0094 | I would like a breakdown of all the fees I've paid this year. | I would like a breakdown of all the fees you've taken from my account and card this year. |
| 0095 | Can I give my accountant read-only access to our business account? Our tax deadline is close! | Can I give my accountant read-only access to our business account so they can see the statements? Our tax deadline is close! |
| 0096 | Can you alert me when my balance drops below £50? | Can you alert me when the money in my account drops below £50? |
| 0100 | Is there a way to check my balance without logging in every time | Is there a way to check how much money is in my account without logging in every time |

The feedback suggested adding "bank account" to 0027 and 0094. Instead, 0027 names the premium plan's metal card, and 0094 names the account and card, which keeps "bank" from becoming more frequent than in training. The 0021 rewrite asks for a support arrangement and no longer adds a note to the account. That removes any reading as an `edit_personal_details` change, though that intent covers changing name, address or contact details, not recording a support need.

Rationales were updated for 0021 (its service is now "vulnerable customer support arrangement") and 0043. Each change and its reason is listed in `generation_manifest.json` under `rewrites_from_v3`.

## Files

| File | Content |
|---|---|
| `candidates.csv` | `sample_id,text`: the query text only, with no labels or explanations |
| `proposals.csv` | `sample_id,unsupported_service,proposed_scope_status,proposed_domain_relation,nearest_intent,rationale,review_status` |
| `generation_manifest.json` | Synthetic origin, generator, timestamp, exact prompts, input/output SHA-256 hashes, procedure, rewrite log |
| `validation_report.json` | Structural checks, proposal counts, style and vocabulary comparison, anchor audits, duplicate screens |

IDs run from `synthetic_banking_oos_0001` to `synthetic_banking_oos_0100`. The CSVs are UTF-8 and were written with Python's `csv.writer` (`QUOTE_MINIMAL`).

## Labels (vocabulary from `config/oos_codebook.md`)

- `proposed_scope_status`: `clearly_unsupported` for all 100 rows.
- `proposed_domain_relation`: `banking` for all 100 rows.
- `nearest_intent`: one of the 77 labels, spelled exactly, or `not_applicable` when no meaningful comparison exists (58 rows). The other 42 rows name 28 distinct supported intents.

## Style comparison (train.jsonl, n = 8,002, vs. synthetic, n = 100)

| Statistic | Train | Synthetic |
|---|---|---|
| Words: mean / median | 12.0 / 10 | 14.5 / 13 |
| Words: p10 / p90 / max | 6 / 22 / 79 | 10 / 21 / 29 |
| First character uppercase | 94.6% | 95% |
| Entirely lowercase | 4.4% | 5% |
| Ends with `?` | 59.5% | 59% |
| Ends with `.` | 25.1% | 25% |
| Ends with `!` | 2.0% | 2% |
| No final punctuation | 13.2% | 14% |
| More than one sentence | 17.9% | 17% |
| Contains an apostrophe | 21.6% | 31% |
| Contains a digit | 2.1% | 2% |
| Contains a double space | 4.6% | 4% |
| Starts with a question word* | 47.2% | 47% |
| Starts with "I" | 27.5% | 34% |

\*how, what, why, can, is, do, does, where, when, will or are

| Word | Train | Synthetic |
|---|---|---|
| "bank" (any form) | 1.8% | 14% |
| "account(s)" | 13.1% | 33% |
| "card" | 28.6% | 24% |
| "money" | 10.7% | 18% |
| "current account" | 0.0% | 0% |
| "savings account" | 0.0% | 5% |

Gaps that remain:

- The added context makes queries longer than in training.
- "Bank", "account" and "money" are more frequent than in training. Most uses of "bank" are part of a service's own name, such as telephone banking, bank guarantee, banker's draft or private banking.
- "Savings account" never appears in training because savings products are out of scope.
- The synthetic queries have almost no typos.

## Validation

All structural checks passed:

- Both CSVs have 100 rows with matching, unique IDs in order, and no text is empty.
- There are no exact or normalized duplicates within the set or against `train.jsonl`.
- All 100 services are distinct.
- All label values are valid, and no rationale contains hedging terms.
- No text contains label or benchmark words.
- Every query passes the lenient financial-word check.
- Every query either passes the strict check or is on the reviewed keep list.

The lexical duplicate screen uses character-trigram Jaccard similarity. No pair within the set reached 0.35, and no row reached 0.45 against training.

**These checks do not establish semantic correctness.** The anchor checks are lexical: they show that a financial object is named, not that the request is banking-related. Scope, domain and nearest-intent values are single-model proposals, and only the human review can confirm them.

## Limitations

- One human reviewer checked the proposals with them visible, so they may have anchored the review.
- The style match is approximate (see above).
- A few queries assume services that a retail bank typically offers but this provider might not, such as branches, cheques or a premium plan.
