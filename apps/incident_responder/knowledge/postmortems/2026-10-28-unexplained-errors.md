---
synthetic: true
cause: unknown
date: 2026-10-28
service: orders
impact: 1.2% of checkouts failed for 25 minutes; cause not determined during the incident
---
# Postmortem: unexplained checkout errors

Cause key: `unknown`. Synthetic example written for training the responder.

## Impact

Checkout availability burned at about 12x for 25 minutes. Errors were spread across every
tier, build and endpoint dimension we record.

## Timeline (UTC)

- 16:40 Slow-burn alert on checkout-availability, then fast burn.
- 16:48 BubbleUp found no dimension with lift above 0.1; deploys, flags, DynamoDB and cold
  starts were all ruled out.
- 16:55 Responders escalated to the on-call engineer instead of guessing an action.
- 17:05 Errors stopped on their own.
- Next day: AWS confirmed a regional networking event affecting outbound calls to the
  payment provider.

## Root cause

A dependency outside the recorded dimensions. Our wide events did not include the payment
provider's response status, so the data could not explain the errors.

## What went well

Nobody rolled back or toggled flags without evidence; an unnecessary rollback would have
added risk without helping.

## Actions

- Add `payment_status` and the downstream dependency name to wide events.
- When the core analysis loop finds no explanation, escalate with the evidence (alarm
  triage runbook): cause `unknown`, no remediation.
