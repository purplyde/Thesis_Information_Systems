# Training-only intent definition review

Codex reviewed all 77 current definitions against the five remaining-training examples per label in the generated codebook (385 examples). No validation or test queries were used for this review. This is an assistant review, not a claim that the thesis author has completed their review.

The current definitions cover the principal service distinctions in the codebook. No wording changes are proposed. Some official training examples are underspecified or overlap neighboring labels; they remain unchanged. In particular:

- card_arrival versus card_delivery_estimate: delayed/missing delivery versus expected delivery duration.
- card_linking versus activate_my_card: app linkage/recovered card versus activation.
- get_physical_card versus order_physical_card: the former codebook emphasizes PIN access, the latter ordering/cost.
- card_not_working versus declined_card_payment, and compromised_card versus card_payment_not_recognised: official examples overlap; retain the existing definitions without inventing a deterministic distinction for every query.
- pending/failed/declined/reverted transfers and top-ups: preserve the stated transaction status distinctions.
- request_refund versus Refund_not_showing_up: initiating a refund versus a refund already requested/issued.
- transfer_timing versus transfer_not_received_by_recipient: general duration versus a sent transfer missing at its recipient.
- verify_my_identity versus unable_to_verify_identity versus why_verify_identity: procedure, failure, and reason for the requirement.

Recommendation: retain current definition text. Author approval is pending; definitions_reviewed remains false until that approval is provided. The complete codebook is data/annotation/intent_codebook.json.

**Approval (added 2026-11-28):** The thesis author later approved retaining all 77 definitions without wording changes, before the protocol freeze on 2026-10-08. The approval is recorded as `definition_review_note` with `definitions_reviewed: true` in `config/local.json` and the frozen `runs/banking77_main_v1/protocol.json`. The sentences above describe the state before that approval.
