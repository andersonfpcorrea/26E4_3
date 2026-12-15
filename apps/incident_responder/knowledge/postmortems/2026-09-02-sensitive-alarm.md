---
synthetic: true
cause: no-incident
date: 2026-09-02
service: orders
impact: none to customers; one unnecessary page at 03:10
---
# Postmortem: page on a harmless error trickle

Cause key: `no-incident`. Synthetic example written for training the responder.

## Impact

No customer impact. The on-call engineer was paged at night for an alarm that did not meet
the burn-rate policy.

## Timeline (UTC)

- 02:55 Release v38 deployed; unrelated to the alarm.
- 03:10 A legacy threshold alarm on raw 5xx count fired for checkout.
- 03:18 `budget_status` showed burn rate near 3 on the 1 h window and no fast or slow burn.
- 03:25 BubbleUp found a small, scattered set of DynamoDB throttles with no dominant
  dimension; the new build showed no lift.
- 03:30 Closed as no incident; no remediation taken.

## Root cause

The legacy alarm compared a raw error count with a fixed threshold, so normal background
errors at peak traffic crossed it. It predated the multi-window burn-rate alerts.

## Actions

- Delete the raw-count alarm; rely on fast and slow burn alerts only.
- Triage every alarm with `budget_status` first (alarm triage runbook) and take no action
  when no burn alert is active.
- Rolling back v38 would have been wrong: a coincident deploy is not evidence.
